//! Persistent SSD-backed cold tier for immutable PagedAttention prefix blocks.
//!
//! The hot allocator remains authoritative. This module stores only complete,
//! immutable blocks and restores them transactionally: bytes are validated and
//! uploaded into a reserved physical slot before the prefix is published.
//! Every I/O error is a cache miss, never an inference failure.
//!
//! On unix the cache root is held as an `O_DIRECTORY` descriptor acquired by
//! a no-follow component walk, and every mutating filesystem operation is
//! descriptor-relative, so a pathname replaced with a symlink can never
//! redirect cache I/O. Non-unix platforms keep path-based operations behind a
//! static pre-open symlink check (no-follow hardening is unix-only, matching
//! the supported platforms).

use std::collections::{HashMap, HashSet};
use std::fmt;
#[cfg(not(unix))]
use std::fs::OpenOptions;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use safetensors::tensor::{Dtype, TensorView};
use safetensors::{SafeTensors, serialize};
use sha2::{Digest, Sha256};

use crate::{BlockAllocator, LayerKVPool, PhysicalBlock};

mod aligned_io;
mod hybrid;
pub use hybrid::{ColdObject, VerifyLiveOutcome};
mod segment;
pub use segment::{ColdStorageMode, DEFAULT_SEGMENT_BYTES, MIN_SEGMENT_BYTES};
mod source_reader;
pub use source_reader::{ColdSourceEntry, ColdSourceReader};
mod moved;
pub use moved::ColdSourceBlock;

const CACHE_ABI: &str = "mlx-paged-v1";
/// Filename suffix shared by every cold object (KV blocks and sidecars).
const OBJECT_SUFFIX: &str = ".safetensors";
/// How many captured blocks may sit in host memory waiting for the writer.
///
/// This is a MEMORY bound and nothing else: `queue_depth * block_bytes` is the
/// worst-case host footprint of the write-behind queue. It used to double as
/// the per-turn capture rate, because `ColdTierWalk::capture_chain` stopped at
/// the first refusal, so a turn persisted `(Q + 1) / (1 - Tc/Tw)` blocks — a
/// number nobody chose, that moved with the speed of the filesystem, and that
/// went UNBOUNDED on a RAM disk. Capture depth is now bounded explicitly by the
/// caller (`MLX_COLD_CAPTURE_BLOCKS_PER_TURN`), while 8 slots give the
/// background writer enough pipelining slack without inflating staging budgets
/// on large-page models. Models with small pages (e.g., Inkling2's 542 KiB INT8
/// blocks) may request a deeper queue explicitly when opening their tier.
pub const DEFAULT_QUEUE_DEPTH: usize = 8;
const GIB: u64 = 1024 * 1024 * 1024;
const MAX_DEFAULT_QUOTA: u64 = 100 * GIB;
const MIN_FREE_RESERVE: u64 = 5 * GIB;

/// Stable model/cache identity. Callers should hash exact weight shards plus
/// tokenizer/template, quantization, RoPE/MTP, and cache-layout components.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
pub struct ColdCacheFingerprint([u8; 32]);

impl ColdCacheFingerprint {
    /// Domain-separated SHA-256 over length-prefixed components.
    pub fn from_components<'a>(components: impl IntoIterator<Item = &'a [u8]>) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(b"mlx-node:cold-cache-fingerprint:v1\0");
        for component in components {
            hasher.update((component.len() as u64).to_le_bytes());
            hasher.update(component);
        }
        Self(hasher.finalize().into())
    }

    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    pub fn to_hex(self) -> String {
        hex_encode(&self.0)
    }
}

impl fmt::Debug for ColdCacheFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("ColdCacheFingerprint")
            .field(&self.to_hex())
            .finish()
    }
}

/// Cache group a cold object belongs to — the cold-tier analogue of vLLM's
/// `BlockHashWithGroupId` (`vllm/v1/core/kv_cache_utils.py`), which folds a
/// group id into the hash key so blocks of one KV-cache group can never be
/// mistaken for another's. vLLM concatenates a 4-byte group id onto the
/// block hash; a fixed-width 32-byte key cannot grow, so the group is folded
/// in as the hashed domain-separation prefix instead — strictly stronger,
/// since the discriminant is inside the SHA-256 message rather than beside
/// it.
///
/// [`ColdGroup::Kv`] deliberately carries the pre-group domain tag verbatim,
/// so KV keys are byte-identical to the derivation that shipped before groups
/// existed (pinned by `kv_group_key_is_byte_identical_to_pre_group_derivation`).
///
/// Groups are also the on-disk namespace: [`object_file_name`] gives each
/// non-KV group its own filename suffix, so a sidecar can never be opened,
/// decoded, or restored as a KV block even if a key somehow repeated.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ColdGroup {
    /// Paged KV blocks: `1 + 2*num_layers` tensors per 16-token block.
    Kv,
    /// Short-convolution recurrent state at a block boundary (lfm2 /
    /// lfm2_moe), which lives outside the paged full-attention pool.
    ConvState,
    /// Sliding-window (`RotatingKVCache`) state at a block boundary (gemma4),
    /// likewise outside the paged pool.
    SlidingWindow,
    /// One stored state object (Splash `QwenCompositeState` slot): DFlash2
    /// states, byte spans in Splash `stateSpans` order (the GDN cell then the
    /// draft context window), and Flash Next (qwen4_exp) prefix states, one
    /// fixed span. Not a sidecar: it carries its own label and is read
    /// straight into the caller's buffer.
    DFlash2State,
    /// One Flash Next draft pass's K/V and pooled indexer keys, shared by
    /// the states of one lineage.
    HybridDraft,
}

impl ColdGroup {
    /// Every non-KV group, in a stable order. Used by name parsing and by the
    /// dashboard-facing filename contract.
    pub const SIDECAR_GROUPS: [Self; 4] = [
        Self::ConvState,
        Self::SlidingWindow,
        Self::DFlash2State,
        Self::HybridDraft,
    ];

    /// Domain-separation tag hashed as the first component of every key.
    ///
    /// Tags are NUL-terminated and NUL-free, and differ from one another
    /// before their first NUL, so no two groups can produce the same hasher
    /// input for any argument list — group separation does not rely on the
    /// (fixed-width) components that follow.
    const fn domain_tag(self) -> &'static [u8] {
        match self {
            // Byte-identical to the pre-group constant: DO NOT EDIT.
            Self::Kv => b"mlx-node:cold-prefix-block:v1\0",
            Self::ConvState => b"mlx-node:cold-sidecar-conv-state:v1\0",
            Self::SlidingWindow => b"mlx-node:cold-sidecar-sliding-window:v1\0",
            Self::DFlash2State => b"mlx-node:cold-state-dflash2:v1\0",
            Self::HybridDraft => b"mlx-node:cold-sidecar-hybrid-draft:v1\0",
        }
    }

    /// Stable on-disk label: the filename infix for sidecars and the `group`
    /// metadata value. KV keeps the empty label so its canonical filename
    /// stays `<64-hex>.safetensors`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Kv => "kv",
            Self::ConvState => "conv_state",
            Self::SlidingWindow => "sliding_window",
            Self::DFlash2State => "dflash2_state",
            Self::HybridDraft => "hybrid_draft",
        }
    }

    fn from_label(label: &str) -> Option<Self> {
        match label {
            "kv" => Some(Self::Kv),
            "conv_state" => Some(Self::ConvState),
            "sliding_window" => Some(Self::SlidingWindow),
            "dflash2_state" => Some(Self::DFlash2State),
            "hybrid_draft" => Some(Self::HybridDraft),
            _ => None,
        }
    }
}

/// Stable, collision-resistant chained key for one logical prefix block.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
pub struct ColdCacheKey([u8; 32]);

impl ColdCacheKey {
    /// Build a cold-object key within `group`. `parent` is `None` for the
    /// first block and the preceding block key thereafter. Integer encoding
    /// is explicitly LE so the key is stable across processes and Rust
    /// versions.
    ///
    /// `group` is hashed first (as its domain tag), so the same prefix in two
    /// groups yields two unrelated keys; [`ColdGroup::Kv`] reproduces the
    /// pre-group derivation exactly.
    pub fn chain(
        group: ColdGroup,
        fingerprint: ColdCacheFingerprint,
        parent: Option<Self>,
        tokens: &[u32],
        extra_keys: &[u64],
        cache_salt: u64,
        block_index: usize,
    ) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(group.domain_tag());
        hasher.update(fingerprint.as_bytes());
        hasher.update(parent.map_or([0u8; 32], |key| key.0));
        hasher.update((block_index as u64).to_le_bytes());
        hasher.update((tokens.len() as u64).to_le_bytes());
        for token in tokens {
            hasher.update(token.to_le_bytes());
        }
        hasher.update((extra_keys.len() as u64).to_le_bytes());
        for key in extra_keys {
            hasher.update(key.to_le_bytes());
        }
        // Match the hot-cache contract: salt isolates only block zero.
        hasher.update(if block_index == 0 { cache_salt } else { 0 }.to_le_bytes());
        Self(hasher.finalize().into())
    }

    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    pub fn to_hex(self) -> String {
        hex_encode(&self.0)
    }

    fn from_hex(value: &str) -> Option<Self> {
        let bytes = hex_decode_32(value)?;
        Some(Self(bytes))
    }
}

impl fmt::Debug for ColdCacheKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("ColdCacheKey").field(&self.to_hex()).finish()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ColdCacheLayout {
    pub block_size: u32,
    pub num_layers: u32,
    pub num_kv_heads: u32,
    pub head_size: u32,
    pub cache_dtype: String,
    pub key_bytes_per_layer: usize,
    pub value_bytes_per_layer: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ColdLayerBlock {
    pub keys: Vec<u8>,
    pub values: Vec<u8>,
}

/// Owned host representation of one complete physical block across all layers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ColdCacheBlock {
    pub key: ColdCacheKey,
    pub fingerprint: ColdCacheFingerprint,
    pub tokens: Vec<u32>,
    pub layout: ColdCacheLayout,
    pub layers: Vec<ColdLayerBlock>,
}

impl ColdCacheBlock {
    fn validate(&self) -> Result<(), String> {
        if self.tokens.len() != self.layout.block_size as usize {
            return Err("cold cache accepts immutable full blocks only".to_string());
        }
        if self.layers.len() != self.layout.num_layers as usize {
            return Err("cold-cache layer count does not match layout".to_string());
        }
        for layer in &self.layers {
            if layer.keys.len() != self.layout.key_bytes_per_layer
                || layer.values.len() != self.layout.value_bytes_per_layer
            {
                return Err("cold-cache layer byte length does not match layout".to_string());
            }
        }
        Ok(())
    }

    fn encoded_len(&self) -> u64 {
        self.layers
            .iter()
            .map(|layer| (layer.keys.len() + layer.values.len()) as u64)
            .sum::<u64>()
            + (self.tokens.len() * size_of::<u32>()) as u64
            + header_overhead(self.layers.len() as u64)
    }
}

/// Upper bound on [`ColdSidecarLayout::tensors_per_layer`]. Sidecar payloads
/// are a handful of state tensors per layer (e.g. GDN conv + recurrent
/// state); the cap keeps the descriptor count — and so the header bound in
/// [`header_overhead_for_descriptors`] — provably tied to `num_layers`.
const MAX_SIDECAR_TENSORS_PER_LAYER: u32 = 16;

/// Upper bound on [`ColdSidecarLayout::dims`]. `dims` is serialized into the
/// safetensors `__metadata__` object, so it must stay well inside
/// [`HEADER_METADATA_BYTES`]: 8 dims is at most 8*10 digits + 7 separators =
/// 87 bytes on top of the ~450-byte block metadata worst case.
const MAX_SIDECAR_DIMS: usize = 8;

/// Geometry of one persisted sidecar: the non-paged state a hybrid family
/// carries alongside its KV blocks.
///
/// A sidecar is anchored at a BOUNDARY — `boundary_tokens` prefix tokens have
/// been consumed — because recurrent/rotating state is only meaningful at an
/// exact token count. Restore reconciles DOWN to a boundary a sidecar
/// actually backs (vLLM `kv_cache_coordinator.py`: each group may only reduce
/// the candidate length), never up.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ColdSidecarLayout {
    /// Which non-KV group this payload belongs to. Never [`ColdGroup::Kv`].
    pub group: ColdGroup,
    /// Prefix length (in tokens) the state is valid at. Must be a positive
    /// multiple of the KV block size so it names a real block boundary.
    pub boundary_tokens: u32,
    pub num_layers: u32,
    /// Tensors persisted per layer; group-specific (e.g. conv + recurrent).
    pub tensors_per_layer: u32,
    /// Element dtype label of the state tensors, e.g. `"BFloat16"`.
    pub dtype: String,
    /// Group-specific per-tensor geometry (e.g. `[num_heads, head_dim]`).
    pub dims: Vec<u32>,
    /// Byte length of every individual state tensor.
    pub bytes_per_tensor: usize,
}

impl ColdSidecarLayout {
    /// Total tensor count, `None` on overflow.
    pub fn tensor_count(&self) -> Option<usize> {
        (self.num_layers as usize).checked_mul(self.tensors_per_layer as usize)
    }

    /// The invariants that describe GEOMETRY alone — group, layer/tensor
    /// counts, dims, per-tensor byte length — with no reference to a boundary
    /// or to payload bytes.
    ///
    /// [`ColdSidecar::validate`] layers the boundary and payload checks on top,
    /// so a value accepted here still cannot be persisted in a shape the
    /// decoder would reject. [`ColdSidecarPolicy::new`] needs exactly this
    /// half: a policy is a geometry TEMPLATE whose boundary is only known once
    /// a candidate prefix is in hand.
    pub fn validate_geometry(&self) -> Result<(), String> {
        if matches!(self.group, ColdGroup::Kv | ColdGroup::DFlash2State) {
            return Err("cold-cache sidecars must not use the KV or state group".to_string());
        }
        if self.num_layers == 0 || self.tensors_per_layer == 0 {
            return Err("cold-cache sidecar must carry at least one state tensor".to_string());
        }
        if self.tensors_per_layer > MAX_SIDECAR_TENSORS_PER_LAYER {
            return Err("cold-cache sidecar tensors-per-layer exceeds the bound".to_string());
        }
        if self.dims.is_empty() || self.dims.len() > MAX_SIDECAR_DIMS {
            return Err("cold-cache sidecar dims count out of range".to_string());
        }
        if self.dims.contains(&0) {
            return Err("cold-cache sidecar dims must be positive".to_string());
        }
        if self.bytes_per_tensor == 0 {
            return Err("cold-cache sidecar tensors must be non-empty".to_string());
        }
        Ok(())
    }
}

/// What a model family REQUIRES at every prefix boundary it resumes from: one
/// auxiliary (non-KV) group plus the exact geometry a sidecar of that group
/// must have. A family whose whole per-token state lives inside the paged pool
/// (dense `qwen3`) has NO policy; a hybrid family that keeps GDN recurrent or
/// sliding-window state outside the pool has one, and the cold-tier restore
/// walk refuses to hand back any prefix a matching sidecar does not back.
///
/// This is the cold-tier form of vLLM's per-group reconcile-down
/// (`vllm/v1/core/sched/scheduler.py`, `vllm/v1/core/kv_cache_coordinator.py`):
/// every group may only REDUCE the candidate prefix length, never extend it,
/// and the reused prefix is the boundary every group agrees on.
///
/// `boundary_tokens` is deliberately NOT part of a policy — it is the one
/// layout field that varies per candidate — so [`Self::new`] normalizes it to
/// zero and [`Self::expected_at`] stamps the candidate boundary in.
///
/// A boundary may ALSO scale exactly one declared `dims` axis
/// ([`Self::new_boundary_scaled`]), for a family whose payload carries
/// `min(boundary, extent)` rows rather than a fixed count — gemma4's rotating
/// sliding window, which holds `min(offset, window)` tokens. A scaled axis is
/// a PAYLOAD-FORMAT property and NEVER a hit rule: it says how many bytes a
/// sidecar at a given boundary carries, and says nothing about which
/// boundaries are eligible. Eligibility stays entirely with the caller's own
/// representability check and with the restore walk's reconcile-down. That is
/// the separation vLLM keeps in `vllm/v1/core/single_type_kv_cache_manager.py`
/// between `SlidingWindowManager::find_longest_cache_hit` (hit discipline,
/// which explicitly accepts a prefix-anchored sub-window run) and
/// `reachable_block_mask` (retention discipline): neither dictates the other,
/// and neither is inferred from the payload's shape.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ColdSidecarPolicy {
    layout: ColdSidecarLayout,
    /// Index into `layout.dims` whose extent tracks the candidate boundary,
    /// or `None` when the payload is boundary-invariant (every family but
    /// gemma4 today). `Some(axis)` is only ever produced by
    /// [`Self::new_boundary_scaled`], which pre-validates it so
    /// [`Self::expected_at`] cannot fail.
    boundary_scaled_axis: Option<usize>,
}

impl ColdSidecarPolicy {
    /// The geometry template (boundary 0) every sidecar is checked against.
    pub fn layout(&self) -> &ColdSidecarLayout {
        &self.layout
    }

    /// Build a policy from a geometry template. Rejects [`ColdGroup::Kv`] and
    /// any geometry a sidecar could never legally be written with, so an
    /// impossible policy cannot be installed and then silently suppress every
    /// restore forever.
    ///
    /// The resulting policy is boundary-INVARIANT: [`Self::expected_at`]
    /// varies `boundary_tokens` and nothing else.
    pub fn new(layout: ColdSidecarLayout) -> Result<Self, String> {
        layout.validate_geometry()?;
        Ok(Self {
            layout: ColdSidecarLayout {
                boundary_tokens: 0,
                ..layout
            },
            boundary_scaled_axis: None,
        })
    }

    /// Build a policy whose `dims[axis]` — and, proportionally,
    /// `bytes_per_tensor` — follow the candidate boundary, clamped at the
    /// template's own extent.
    ///
    /// Everything [`Self::new`] rejects is rejected here too, plus the three
    /// facts that make [`Self::expected_at`] INFALLIBLE: the axis is in range,
    /// its extent is non-zero, and it divides `bytes_per_tensor` evenly (so
    /// the per-row byte cost is exact and the scaled length can never be a
    /// rounded approximation of the payload a capture would write).
    pub fn new_boundary_scaled(layout: ColdSidecarLayout, axis: usize) -> Result<Self, String> {
        layout.validate_geometry()?;
        let Some(&extent) = layout.dims.get(axis) else {
            return Err(
                "cold-cache sidecar boundary-scaled axis is outside the layout dims".to_string(),
            );
        };
        // `validate_geometry` already refuses a zero dim; restated so the
        // division below stays obviously safe if that ever loosens.
        if extent == 0 {
            return Err("cold-cache sidecar boundary-scaled axis must be positive".to_string());
        }
        if !layout.bytes_per_tensor.is_multiple_of(extent as usize) {
            return Err(
                "cold-cache sidecar boundary-scaled axis must divide bytes_per_tensor".to_string(),
            );
        }
        Ok(Self {
            layout: ColdSidecarLayout {
                boundary_tokens: 0,
                ..layout
            },
            boundary_scaled_axis: Some(axis),
        })
    }

    /// The auxiliary group whose keys this policy probes. Never
    /// [`ColdGroup::Kv`].
    pub fn group(&self) -> ColdGroup {
        self.layout.group
    }

    /// The exact layout a sidecar anchored at `boundary_tokens` must have.
    /// [`ColdCacheManager::load_sidecar`] compares layouts for equality, so a
    /// sidecar recorded at a different boundary, dtype, or tensor shape is a
    /// miss rather than a reinterpretation of its bytes.
    ///
    /// With a boundary-scaled axis the shallow end also shrinks the payload:
    /// `dims[axis] = min(boundary_tokens, template_extent)` and
    /// `bytes_per_tensor` scales with it. At and above the template extent the
    /// rule is the IDENTITY, so a policy that gains a scaled axis keeps
    /// describing every sidecar written before it existed — no fingerprint or
    /// on-disk format change. At `boundary_tokens == 0` it yields a zero-length
    /// payload, which [`ColdSidecar::validate`] already refuses to write and no
    /// stored sidecar can match: the fail-closed direction.
    pub fn expected_at(&self, boundary_tokens: u32) -> ColdSidecarLayout {
        let mut layout = ColdSidecarLayout {
            boundary_tokens,
            ..self.layout.clone()
        };
        if let Some(axis) = self.boundary_scaled_axis {
            // `new_boundary_scaled` pinned the axis in range with a non-zero
            // extent that divides `bytes_per_tensor`, so both operations below
            // are total. `scaled <= extent` keeps the product bounded by
            // `bytes_per_tensor`, so it cannot overflow either.
            let extent = self.layout.dims[axis];
            let scaled = boundary_tokens.min(extent);
            layout.dims[axis] = scaled;
            layout.bytes_per_tensor =
                self.layout.bytes_per_tensor / extent as usize * scaled as usize;
        }
        layout
    }
}

/// Owned host representation of one sidecar object. Stored as its own file
/// under its own group-tagged key, so it is never reachable through the KV
/// block namespace.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ColdSidecar {
    pub key: ColdCacheKey,
    pub fingerprint: ColdCacheFingerprint,
    pub layout: ColdSidecarLayout,
    /// Layer-major: `tensors[layer * tensors_per_layer + slot]`.
    pub tensors: Vec<Vec<u8>>,
}

impl ColdSidecar {
    /// Every structural invariant the decoder also enforces, so a sidecar can
    /// never be written in a shape that would later fail to decode.
    fn validate(&self) -> Result<(), String> {
        self.layout.validate_geometry()?;
        if self.layout.boundary_tokens == 0 {
            return Err("cold-cache sidecar boundary must be a positive token count".to_string());
        }
        if self.layout.tensor_count() != Some(self.tensors.len()) {
            return Err("cold-cache sidecar tensor count does not match layout".to_string());
        }
        if self
            .tensors
            .iter()
            .any(|tensor| tensor.len() != self.layout.bytes_per_tensor)
        {
            return Err("cold-cache sidecar tensor byte length does not match layout".to_string());
        }
        Ok(())
    }
}

/// Most spans one state object may carry (Splash `stateSpans` has two).
const MAX_STATE_SPANS: usize = 8;

/// Longest geometry text a state object records; keeps the header bounded.
const MAX_STATE_GEOMETRY_BYTES: usize = 4096;

/// Header cap for [`ColdCacheManager::state_label`], which reads a header
/// without knowing its layout: 8 hex digits per label token, so this admits
/// labels of several million tokens and no forged length past it.
const STATE_LABEL_HEADER_CAP: u64 = 64 << 20;

/// Shape of one DFlash2 state object: the byte spans in Splash `stateSpans`
/// order (GDN cell, then the draft context window) and the geometry text the
/// reader must match (Splash `QwenStateStorage::adopt` refuses any payload but
/// its own `cachedBytes`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ColdStateLayout {
    /// Prefix tokens the state is valid at; the label carries exactly these.
    pub boundary_tokens: u32,
    pub spans: Vec<u64>,
    pub geometry: String,
}

impl ColdStateLayout {
    /// Sum of the spans: the state's `cachedBytes`. `None` on overflow.
    pub fn payload_bytes(&self) -> Option<u64> {
        self.spans
            .iter()
            .try_fold(0u64, |total, &span| total.checked_add(span))
    }

    fn validate(&self) -> Result<(), String> {
        if self.boundary_tokens == 0 {
            return Err("cold-cache state boundary must be a positive token count".to_string());
        }
        if self.spans.is_empty() || self.spans.len() > MAX_STATE_SPANS {
            return Err("cold-cache state span count out of range".to_string());
        }
        if self.spans.contains(&0) {
            return Err("cold-cache state spans must be non-empty".to_string());
        }
        let total = self
            .payload_bytes()
            .ok_or_else(|| "cold-cache state payload overflows".to_string())?;
        if usize::try_from(total).is_err() {
            return Err("cold-cache state payload exceeds the address space".to_string());
        }
        if self.geometry.len() > MAX_STATE_GEOMETRY_BYTES {
            return Err("cold-cache state geometry text exceeds the bound".to_string());
        }
        Ok(())
    }
}

/// What a persistent tier needs to adopt a state after a restart (Splash
/// `StateLabel`), plus the lineage itself: cold KV keys and allocator hashes
/// derive from the tokens, each block's extra keys (its images: Splash
/// `KvBlockLabel::identity`) and the block-zero salt.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ColdStateLabel {
    pub tokens: Vec<u32>,
    /// Per whole block, from block 0; a block past the end carries none,
    /// and the last one listed carries some.
    pub extra_keys: Vec<Vec<u64>>,
    pub salt: u64,
    pub last_used: u64,
    pub checkpoint: bool,
}

impl ColdStateLabel {
    fn validate(&self) -> Result<(), String> {
        if self.extra_keys.len() > self.tokens.len()
            || self.extra_keys.last().is_some_and(Vec::is_empty)
        {
            return Err("cold-cache state label extra keys are not canonical".to_string());
        }
        Ok(())
    }
}

/// The label layout a state object's header carries; an object of any other
/// is rejected, never read as this one.
const STATE_LABEL_FORMAT: &str = "2";

/// One state write. `payload` is the tier's single staging buffer; the writer
/// hands it back in [`Landed::State`] whatever the outcome.
#[derive(Debug)]
pub struct ColdStateObject {
    pub key: ColdCacheKey,
    pub fingerprint: ColdCacheFingerprint,
    pub layout: ColdStateLayout,
    pub label: ColdStateLabel,
    pub payload: Vec<u8>,
}

impl ColdStateObject {
    fn validate(&self) -> Result<(), String> {
        self.layout.validate()?;
        if self.label.tokens.len() != self.layout.boundary_tokens as usize {
            return Err("cold-cache state label does not carry the boundary tokens".to_string());
        }
        self.label.validate()?;
        if self.layout.payload_bytes() != Some(self.payload.len() as u64) {
            return Err("cold-cache state payload does not match its spans".to_string());
        }
        Ok(())
    }
}

/// Specification for an off-thread state-object label rewrite on the writer
/// thread: validates and copies the existing persisted payload for `key`
/// without blocking the scheduler thread or borrowing the caller's staging
/// buffer, then atomically commits the updated `label` under `room`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ColdStateRelabel {
    pub key: ColdCacheKey,
    pub fingerprint: ColdCacheFingerprint,
    pub layout: ColdStateLayout,
    pub label: ColdStateLabel,
}

impl ColdStateRelabel {
    fn validate(&self) -> Result<(), String> {
        self.layout.validate()?;
        if self.label.tokens.len() != self.layout.boundary_tokens as usize {
            return Err("cold-cache state label does not carry the boundary tokens".to_string());
        }
        self.label.validate()?;
        Ok(())
    }
}

/// Completion of a tracked [`ColdCacheManager::enqueue_state_relabel`], sent
/// on the caller's channel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StateRelabelLanded {
    pub key: ColdCacheKey,
    pub ok: bool,
    pub bytes: u64,
    /// Whether the writer kept a valid committed on-disk state object intact
    /// (`true` on success and on recoverable failures like space/quota refusal
    /// or transient I/O errors; `false` when the source was confirmed
    /// missing/corrupt and pruned, or when commit aborted because the key was
    /// concurrently removed/replaced).
    pub preserved: bool,
    /// Whether commit aborted specifically because the canonical path is now
    /// occupied by a live regular file with a different `FileIdentity` (a
    /// concurrent replacement). Callers must never call `remove(&key)` on this
    /// path when `replaced` is `true`.
    pub replaced: bool,
    /// `FileIdentity` of the newly renamed canonical file whenever this
    /// relabel's atomic `rename` committed on disk — including when a
    /// post-rename directory `fsync` subsequently failed (`ok == false`).
    /// `None` whenever rename did not commit (or on platforms without file
    /// identities).
    pub committed_identity: Option<FileIdentity>,
}

/// Outcome of [`ColdCacheManager::remove_if_identity`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RemoveIdentityOutcome {
    /// Canonical file matched `expected`, was unlinked (or already vanished
    /// between stat and unlink), and `key` was removed from the index.
    Removed,
    /// `key` was no longer indexed, the canonical file was already absent
    /// (`NotFound`, de-indexed if still present), or the canonical path is now
    /// occupied by a different file / non-regular entry (left untouched).
    AlreadyGoneOrReplaced,
    /// A transient OS error (e.g. `PermissionDenied`, `EIO`, `EBUSY`) prevented
    /// verifying or unlinking the canonical file, or the index lock was
    /// poisoned. Neither disk nor index was modified so the caller may retry.
    Failed,
}

/// Test-only guard returned by [`ColdCacheManager::pause_writer_for_test`]:
/// keeps the background writer parked until dropped.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub struct WriterPauseGuard {
    _release: Sender<()>,
}

/// Completion of a tracked write, sent on the caller's channel.
#[derive(Debug)]
pub enum Landed {
    State {
        key: ColdCacheKey,
        ok: bool,
        payload: Vec<u8>,
    },
    Block {
        key: ColdCacheKey,
        ok: bool,
    },
}

/// Whether a tracked write may evict to fit (Splash `startWrite` /
/// `acquireSlot` `makeRoom`; only a persistent tier makes room for
/// write-behind).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MakeRoom {
    Evict,
    Refuse,
}

/// A refused [`ColdCacheManager::enqueue_state`]: `Busy` while a state write
/// is queued, `Gone` once the writer stopped. Both hand the object back.
#[derive(Debug)]
pub enum EnqueueRefused<T> {
    Busy(T),
    Gone(T),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RestorePrefixIdentity {
    pub hot_hash: u64,
    pub tokens: Vec<u32>,
    pub parent_hot_hash: u64,
    pub extra_keys: Vec<u64>,
    pub cache_salt: u64,
    pub block_index: usize,
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static RESTORE_CHUNK_BYTES: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Test-only: the reader chunk size of restores this thread starts.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn set_restore_chunk_bytes_for_test(bytes: Option<u64>) {
    RESTORE_CHUNK_BYTES.with(|cell| cell.set(bytes));
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static FAILED_RESTORE_COMMITS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Test-only: the next `commits` restore batch commits on this thread fail
/// as a failed read does, publishing nothing.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn fail_restore_commits_for_test(commits: u32) {
    FAILED_RESTORE_COMMITS.with(|cell| cell.set(commits));
}

#[cfg(any(test, feature = "test-hooks"))]
fn scripted_commit_failure() -> bool {
    FAILED_RESTORE_COMMITS.with(|cell| {
        let left = cell.get();
        cell.set(left.saturating_sub(1));
        left > 0
    })
}

#[cfg(not(any(test, feature = "test-hooks")))]
const fn scripted_commit_failure() -> bool {
    false
}

/// Reader chunks one scheduler pass uploads, across every restore in flight.
pub const RESTORE_CHUNKS_PER_PASS: usize = 12;

/// Chunks a restore reader may decode ahead of the model thread's uploads.
const RESTORE_READ_AHEAD_CHUNKS: usize = 16;

/// How many ready reader chunks the model thread may still upload in this
/// pass. One budget is shared by every restore polled in the pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RestoreUploadBudget {
    chunks: usize,
}

impl RestoreUploadBudget {
    /// The budget of one scheduler pass.
    pub fn per_pass() -> Self {
        Self::chunks(RESTORE_CHUNKS_PER_PASS)
    }

    pub fn chunks(chunks: usize) -> Self {
        Self { chunks }
    }

    /// Unbounded budget: upload every ready chunk until the batch finishes.
    pub fn unlimited() -> Self {
        Self::chunks(usize::MAX)
    }

    pub fn remaining(&self) -> usize {
        self.chunks
    }
}

/// What one restore job spent so far: the reader's file work (open, read,
/// decode, checksum) and the model thread's uploads.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ColdRestoreJobStats {
    pub read: Duration,
    pub upload: Duration,
    pub polls: u32,
    pub chunks: u32,
    pub uploaded_blocks: usize,
}

/// Background filesystem/decode work for one ordered cold-prefix chain.
///
/// The worker never touches Metal or the block allocator. Those remain on the
/// model thread through chunk upload and final prefix commit.
pub struct ColdRestoreBatchJob {
    receiver: Option<Receiver<ColdRestoreBatch>>,
    expected_blocks: usize,
    started: Instant,
    cancelled: Arc<AtomicBool>,
    collected: Vec<Option<ColdCacheBlock>>,
    decoded_successes: usize,
    uploaded: Option<UploadedRestore>,
    stats: ColdRestoreJobStats,
    #[cfg(all(test, target_os = "macos"))]
    reader_sent: Arc<AtomicUsize>,
    #[cfg(any(test, feature = "test-hooks"))]
    reader_finished: Arc<AtomicBool>,
}

impl Drop for ColdRestoreBatchJob {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }
}

impl ColdRestoreBatchJob {
    /// Non-blocking completion probe. A disconnected worker is converted into
    /// a failed batch so inference can fall back to ordinary prefill.
    pub fn poll(&mut self) -> Option<ColdRestoreBatch> {
        let mut chunk = self.poll_chunk()?;
        if self.uploaded.is_some() {
            return Some(self.fail());
        }
        self.collected.append(&mut chunk.blocks);
        if !chunk.final_chunk && !chunk.worker_failed {
            return None;
        }
        chunk.blocks = std::mem::take(&mut self.collected);
        Some(chunk)
    }

    fn poll_chunk(&mut self) -> Option<ColdRestoreBatch> {
        let receiver = self.receiver.as_ref()?;
        match receiver.try_recv() {
            Ok(mut batch) => {
                self.decoded_successes += batch.blocks.iter().filter(|b| b.is_some()).count();
                batch.decoded_successes = self.decoded_successes;
                self.stats.read = batch.read;
                if batch.final_chunk || batch.worker_failed {
                    self.receiver = None;
                }
                Some(batch)
            }
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => Some(self.fail()),
        }
    }

    fn fail(&mut self) -> ColdRestoreBatch {
        self.cancelled.store(true, Ordering::Relaxed);
        self.receiver = None;
        self.collected.clear();
        self.uploaded = None;
        ColdRestoreBatch {
            blocks: Vec::new(),
            worker_failed: true,
            final_chunk: true,
            uploaded: None,
            decoded_successes: self.decoded_successes,
            read: self.stats.read,
        }
    }

    fn recv_chunk(&mut self) -> Option<ColdRestoreBatch> {
        let receiver = self.receiver.as_ref()?;
        match receiver.recv() {
            Ok(mut batch) => {
                self.decoded_successes += batch.blocks.iter().filter(|b| b.is_some()).count();
                batch.decoded_successes = self.decoded_successes;
                self.stats.read = batch.read;
                if batch.final_chunk || batch.worker_failed {
                    self.receiver = None;
                }
                Some(batch)
            }
            Err(_) => Some(self.fail()),
        }
    }

    /// Blocking counterpart of [`Self::poll_upload`]: waits on the background
    /// reader channel for each chunk and uploads it immediately via
    /// `pool.write_blocks_all_layers`, overlapping disk reads of chunk N+1
    /// with the GPU H2D batch upload of chunk N without busy-spinning.
    pub fn wait_upload(
        &mut self,
        pool: &LayerKVPool,
        reserved: &[Arc<PhysicalBlock>],
        identities: &[RestorePrefixIdentity],
    ) -> ColdRestoreBatch {
        loop {
            self.stats.polls = self.stats.polls.saturating_add(1);
            let Some(chunk) = self.recv_chunk() else {
                return self.fail();
            };
            let started = Instant::now();
            let landed = self.upload_chunk(pool, reserved, identities, chunk);
            self.stats.upload += started.elapsed();
            if let Some(batch) = landed {
                return batch;
            }
        }
    }

    /// Blocking decode-before-reserve counterpart of [`Self::wait_upload`]:
    /// waits for each decoded chunk from the background reader, validates every
    /// block's token identity and pool layout BEFORE reserving destination
    /// blocks from `allocator` (reserving only `chunk.blocks.len()` blocks at a
    /// time, respecting `held`), and uploads the entire chunk in a single
    /// `pool.write_blocks_all_layers` call.
    ///
    /// If chunk 0 fails to open, decode, or validate on disk, ZERO blocks are
    /// reserved and ZERO unrelated hot prefixes are evicted. If a later chunk
    /// fails to decode, validate, reserve, or upload, every block reserved for
    /// earlier chunks is freed immediately and a failed [`ColdRestoreBatch`] is
    /// returned alongside an empty `Vec`.
    pub fn wait_reserve_upload(
        &mut self,
        pool: &LayerKVPool,
        allocator: &Mutex<BlockAllocator>,
        held: u32,
        identities: &[RestorePrefixIdentity],
    ) -> (ColdRestoreBatch, Vec<Arc<PhysicalBlock>>) {
        let mut reserved: Vec<Arc<PhysicalBlock>> = Vec::with_capacity(self.expected_blocks);
        let free_all = |blocks: Vec<Arc<PhysicalBlock>>| {
            if !blocks.is_empty() {
                let mut guard = allocator
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                for block in blocks {
                    guard.free(block);
                }
            }
        };
        if !self.collected.is_empty()
            || self.uploaded.is_some()
            || identities.len() != self.expected_blocks
        {
            return (self.fail(), Vec::new());
        }
        loop {
            self.stats.polls = self.stats.polls.saturating_add(1);
            let Some(chunk) = self.recv_chunk() else {
                free_all(reserved);
                return (self.fail(), Vec::new());
            };
            let started = Instant::now();
            if chunk.worker_failed {
                free_all(reserved);
                self.stats.upload += started.elapsed();
                return (self.fail(), Vec::new());
            }
            let start = reserved.len();
            let chunk_len = chunk.blocks.len();
            let end = start.saturating_add(chunk_len);
            let valid = chunk_len > 0
                && end <= self.expected_blocks
                && (!chunk.final_chunk || end == self.expected_blocks)
                && chunk
                    .blocks
                    .iter()
                    .zip(&identities[start..end])
                    .all(|(block, identity)| {
                        block.as_ref().is_some_and(|block| {
                            block.tokens == identity.tokens
                                && layout_matches_pool(&block.layout, pool)
                        })
                    });
            if !valid {
                free_all(reserved);
                self.stats.upload += started.elapsed();
                return (self.fail(), Vec::new());
            }
            let chunk_reserved = u32::try_from(chunk_len).ok().and_then(|need| {
                allocator
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .reserve(need, held)
                    .ok()
            });
            let Some(chunk_reserved) = chunk_reserved else {
                free_all(reserved);
                self.stats.upload += started.elapsed();
                return (self.fail(), Vec::new());
            };
            self.stats.chunks = self.stats.chunks.saturating_add(1);
            let decoded = chunk.blocks.into_iter().flatten().collect::<Vec<_>>();
            let uploads = decoded
                .iter()
                .zip(&chunk_reserved)
                .map(|(cold, destination)| {
                    (
                        destination.block_id,
                        cold.layers
                            .iter()
                            .map(|layer| (layer.keys.as_slice(), layer.values.as_slice()))
                            .collect(),
                    )
                })
                .collect::<Vec<_>>();
            if pool.write_blocks_all_layers(&uploads).is_err() {
                free_all(chunk_reserved);
                free_all(reserved);
                self.stats.upload += started.elapsed();
                return (self.fail(), Vec::new());
            }
            let chunk_bytes: u64 = decoded.iter().map(ColdCacheBlock::encoded_len).sum();
            let progress = self.uploaded.get_or_insert_with(|| UploadedRestore {
                pool_identity: pool.restore_identity(),
                destinations: Vec::with_capacity(self.expected_blocks),
                identities: identities.to_vec(),
                blocks: 0,
                bytes: 0,
            });
            if !Arc::ptr_eq(&progress.pool_identity, &pool.restore_identity()) {
                free_all(chunk_reserved);
                free_all(reserved);
                self.stats.upload += started.elapsed();
                return (self.fail(), Vec::new());
            }
            progress
                .destinations
                .extend(chunk_reserved.iter().map(|b| b.block_id));
            progress.blocks = end;
            progress.bytes += chunk_bytes;
            reserved.extend(chunk_reserved);
            self.stats.uploaded_blocks = end;
            self.stats.upload += started.elapsed();
            if chunk.final_chunk {
                let batch = ColdRestoreBatch {
                    blocks: Vec::new(),
                    worker_failed: false,
                    final_chunk: true,
                    uploaded: self.uploaded.take(),
                    decoded_successes: self.decoded_successes,
                    read: self.stats.read,
                };
                return (batch, reserved);
            }
        }
    }

    /// Upload every ready reader chunk while `budget` lasts; each upload
    /// takes one chunk of it. Later file reads overlap these transfers and
    /// peer inference. Each transfer completes before returning, so ticket
    /// cancellation can safely release its reserved destinations. Only the
    /// final proof can publish the complete prefix.
    pub fn poll_upload(
        &mut self,
        pool: &LayerKVPool,
        reserved: &[Arc<PhysicalBlock>],
        identities: &[RestorePrefixIdentity],
        budget: &mut RestoreUploadBudget,
    ) -> Option<ColdRestoreBatch> {
        self.stats.polls = self.stats.polls.saturating_add(1);
        loop {
            if budget.chunks == 0 {
                return None;
            }
            let started = Instant::now();
            let chunk = self.poll_chunk()?;
            budget.chunks = budget.chunks.saturating_sub(1);
            let landed = self.upload_chunk(pool, reserved, identities, chunk);
            self.stats.upload += started.elapsed();
            if landed.is_some() {
                return landed;
            }
        }
    }

    fn upload_chunk(
        &mut self,
        pool: &LayerKVPool,
        reserved: &[Arc<PhysicalBlock>],
        identities: &[RestorePrefixIdentity],
        chunk: ColdRestoreBatch,
    ) -> Option<ColdRestoreBatch> {
        if chunk.worker_failed
            || !self.collected.is_empty()
            || reserved.len() != self.expected_blocks
            || identities.len() != self.expected_blocks
        {
            return Some(self.fail());
        }
        self.stats.chunks = self.stats.chunks.saturating_add(1);
        let progress = self.uploaded.get_or_insert_with(|| UploadedRestore {
            pool_identity: pool.restore_identity(),
            destinations: reserved.iter().map(|block| block.block_id).collect(),
            identities: identities.to_vec(),
            blocks: 0,
            bytes: 0,
        });
        let end = progress.blocks.saturating_add(chunk.blocks.len());
        // No pool generation here: grows and shrinks keep every block id and
        // copy every held block (a reserved block is held), so bytes uploaded
        // before one stay in place.
        let valid = end <= reserved.len()
            && Arc::ptr_eq(&progress.pool_identity, &pool.restore_identity())
            && progress.identities == identities
            && progress
                .destinations
                .iter()
                .copied()
                .eq(reserved.iter().map(|b| b.block_id))
            && chunk
                .blocks
                .iter()
                .zip(&identities[progress.blocks.min(identities.len())..])
                .all(|(block, identity)| {
                    block.as_ref().is_some_and(|block| {
                        block.tokens == identity.tokens && layout_matches_pool(&block.layout, pool)
                    })
                });
        if !valid || (chunk.final_chunk && end != self.expected_blocks) {
            return Some(self.fail());
        }
        let decoded = chunk.blocks.into_iter().flatten().collect::<Vec<_>>();
        let uploads = decoded
            .iter()
            .zip(&reserved[progress.blocks..end])
            .map(|(cold, destination)| {
                (
                    destination.block_id,
                    cold.layers
                        .iter()
                        .map(|layer| (layer.keys.as_slice(), layer.values.as_slice()))
                        .collect(),
                )
            })
            .collect::<Vec<_>>();
        if pool.write_blocks_all_layers(&uploads).is_err() {
            return Some(self.fail());
        }
        progress.blocks = end;
        progress.bytes += decoded.iter().map(ColdCacheBlock::encoded_len).sum::<u64>();
        self.stats.uploaded_blocks = end;
        if !chunk.final_chunk {
            return None;
        }
        Some(ColdRestoreBatch {
            blocks: Vec::new(),
            worker_failed: false,
            final_chunk: true,
            uploaded: self.uploaded.take(),
            decoded_successes: self.decoded_successes,
            read: self.stats.read,
        })
    }

    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    pub fn stats(&self) -> ColdRestoreJobStats {
        self.stats
    }

    /// Chunks the reader has handed over so far.
    #[cfg(all(test, target_os = "macos"))]
    fn reader_sent(&self) -> usize {
        self.reader_sent.load(Ordering::Acquire)
    }

    /// Test-only: the reader handed over its last chunk.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn reader_finished_for_test(&self) -> bool {
        self.reader_finished.load(Ordering::Acquire)
    }
}

/// Host-side result of a background restore read. Kept opaque so decoded KV
/// bytes cannot accidentally be published without the model-thread commit.
pub struct ColdRestoreBatch {
    blocks: Vec<Option<ColdCacheBlock>>,
    worker_failed: bool,
    final_chunk: bool,
    decoded_successes: usize,
    uploaded: Option<UploadedRestore>,
    /// The reader's file work up to this chunk.
    read: Duration,
}

/// Completion proof tied to the exact reserved slots, pool and prefix
/// identities whose bytes were uploaded. Never exported to callers.
struct UploadedRestore {
    pool_identity: Arc<()>,
    destinations: Vec<u32>,
    identities: Vec<RestorePrefixIdentity>,
    blocks: usize,
    bytes: u64,
}

/// Objects kept from eviction by [`ColdCacheManager::hold_keys`].
pub struct ColdKeyHold {
    shared: Arc<Shared>,
    keys: Vec<ColdCacheKey>,
}

impl Drop for ColdKeyHold {
    fn drop(&mut self) {
        let mut held = self
            .shared
            .held
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for key in &self.keys {
            if let Some(count) = held.get_mut(key) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    held.remove(key);
                }
            }
        }
    }
}

/// Successful model-thread commit of an asynchronous restore batch.
pub struct ColdRestoreCommit {
    /// The chain the caller now holds, in order: its reserved blocks, and
    /// in an adopted position the block a peer published.
    pub blocks: Vec<Arc<PhysicalBlock>>,
    pub bytes_restored: u64,
    pub wait: Duration,
    /// Positions that took a peer's block.
    pub adopted: usize,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ColdCacheStats {
    pub hits: u64,
    pub misses: u64,
    /// Writes ACCEPTED onto the bounded queue — every object that took a slot,
    /// blocks and family state sidecars alike. Object-scoped on purpose: the
    /// queue is shared, so "is the writer keeping up?" can only be answered by
    /// counting everything that entered it. The sidecar telemetry in
    /// `mlx-core` counts a SUB-set of this, not a disjoint peer — never sum
    /// the two.
    pub enqueued: u64,
    /// Writes REFUSED at admission because the bounded queue was full. Same
    /// object scope as [`Self::enqueued`], and a starved sidecar is the failure
    /// this counter most needs to show: a turn that loses one restores nothing
    /// at all. The
    /// counterpart of [`Self::write_errors`], and deliberately disjoint from
    /// it: this one is the producer's problem (offer rate above writer
    /// throughput), that one is the storage's. A single write can only ever be
    /// one or the other — refused before the queue, or accepted and then
    /// failed — so the two must never be summed into one "lost writes" number.
    /// `write_errors` is a subset of `enqueued`; this is not.
    pub queue_drops: u64,
    /// Bytes that LANDED: credited only after `write_all`, the payload sync,
    /// the commit `renameat` and the directory `fsync` have all returned `Ok`
    /// for one object. Not an enqueue-time estimate — a write that fails at
    /// any of those steps adds nothing here and adds one to
    /// [`Self::write_errors`] instead.
    ///
    /// The one thing it is NOT is synchronous with the caller: the writer
    /// thread credits it, so a reader sampling right after `enqueue` sees the
    /// bytes still in flight. `drain` closes that window; `write_errors` is
    /// what distinguishes "still in flight" from "never going to land".
    pub bytes_written: u64,
    pub bytes_restored: u64,
    pub evictions: u64,
    pub corruptions: u64,
    /// Writes the queue ACCEPTED that never reached disk — a read-only,
    /// full, or unmounted cache root, a quota the object cannot fit, a failed
    /// commit rename, a failed fsync.
    ///
    /// The writer is deliberately fail-open: it swallows every persist error
    /// so a broken cache root cannot alter a single emitted token. Before this
    /// counter that fail-open was also fail-SILENT — an operator whose root
    /// was read-only saw `queue_drops 0`, `corruptions 0`, an empty stderr,
    /// and a dashboard reporting a healthy cache that in fact held nothing.
    pub write_errors: u64,
    /// Restores the walk REFUSED to serve, having found candidates on disk.
    ///
    /// Neither a hit nor a miss, and that is exactly why it is here: those two
    /// count per-BLOCK lookups, while a refusal happens before any block is
    /// looked up. A refused restore therefore reports `0/0` — bit-for-bit the
    /// signature of a turn that never consulted the tier at all, which reads
    /// as "nothing ran" rather than "reuse was refused". Recorded by the
    /// caller through [`ColdCacheManager::record_restore_decline`], since the
    /// refusal is a policy decision the manager itself never sees.
    pub restore_declines: u64,
}

#[derive(Default)]
struct AtomicStats {
    hits: AtomicU64,
    misses: AtomicU64,
    enqueued: AtomicU64,
    queue_drops: AtomicU64,
    bytes_written: AtomicU64,
    bytes_restored: AtomicU64,
    evictions: AtomicU64,
    corruptions: AtomicU64,
    write_errors: AtomicU64,
    restore_declines: AtomicU64,
}

impl AtomicStats {
    fn snapshot(&self) -> ColdCacheStats {
        let load = |value: &AtomicU64| value.load(Ordering::Relaxed);
        ColdCacheStats {
            hits: load(&self.hits),
            misses: load(&self.misses),
            enqueued: load(&self.enqueued),
            queue_drops: load(&self.queue_drops),
            bytes_written: load(&self.bytes_written),
            bytes_restored: load(&self.bytes_restored),
            evictions: load(&self.evictions),
            corruptions: load(&self.corruptions),
            write_errors: load(&self.write_errors),
            restore_declines: load(&self.restore_declines),
        }
    }
}

#[derive(Clone, Debug)]
struct IndexEntry {
    /// Group the on-disk object belongs to. Kept alongside `file_name` so
    /// eviction and quota accounting cover sidecars as well as KV blocks —
    /// an unaccounted sidecar would sit outside the quota forever.
    group: ColdGroup,
    file_name: String,
    /// Present iff this KV block lives inside a coalesced `.coldseg` segment.
    segment: Option<segment::SegmentLocation>,
    size: u64,
    last_access: u128,
}

#[derive(Default)]
struct CacheIndex {
    entries: HashMap<ColdCacheKey, IndexEntry>,
    total_bytes: u64,
    segments: segment::SegmentTable,
    removal_epoch: u64,
}

impl CacheIndex {
    fn bump_removal_epoch(&mut self) {
        self.removal_epoch = self.removal_epoch.wrapping_add(1);
    }

    fn remove_entry(&mut self, key: &ColdCacheKey) -> Option<IndexEntry> {
        let removed = self.entries.remove(key);
        if removed.is_some() {
            self.bump_removal_epoch();
        }
        removed
    }

    fn insert_entry(&mut self, key: ColdCacheKey, entry: IndexEntry) -> Option<IndexEntry> {
        let new_group = entry.group;
        let old = self.entries.insert(key, entry);
        if let Some(ref prev) = old
            && prev.group != new_group
        {
            self.bump_removal_epoch();
        }
        old
    }
}

/// Handle to the cache root directory. On unix it owns the directory file
/// descriptor from the no-follow opener and performs every mutating
/// operation relative to that descriptor (`openat`/`renameat`/`unlinkat`/
/// `fchmod`/`fsync`), so replacing the root pathname after open cannot
/// redirect writes, eviction, or cleanup. Non-unix stores only the path and
/// keeps the previous path-based operations.
struct RootDir {
    path: PathBuf,
    #[cfg(unix)]
    fd: OwnedFd,
}

#[cfg(unix)]
impl RootDir {
    /// Secure opener: absolutize `root`, absolutely open its deepest
    /// existing strict ancestor (the caller-trusted base), then walk every
    /// remaining component with `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`,
    /// creating missing ones with `mkdirat` mode 0700. The final directory
    /// must be owned by the current effective uid. Any symlink at or below
    /// the first walked component is refused.
    fn open_at_path(root: PathBuf) -> Result<Self, String> {
        let absolute =
            std::path::absolute(&root).map_err(|e| format!("resolve cold-cache root: {e}"))?;
        let Some(parent) = absolute.parent() else {
            return Err("cold-cache root must not be a filesystem root".to_string());
        };
        let mut anchor = parent;
        while fs::symlink_metadata(anchor).is_err() {
            anchor = anchor
                .parent()
                .ok_or_else(|| "cold-cache root has no existing ancestor".to_string())?;
        }
        let rel = absolute
            .strip_prefix(anchor)
            .map_err(|_| "cold-cache root escaped its lexical ancestor".to_string())?
            .to_path_buf();
        Self::open_beneath(anchor, &rel, root)
    }

    fn open_beneath(anchor: &Path, rel: &Path, display: PathBuf) -> Result<Self, String> {
        use rustix::fs::{Mode, OFlags, mkdirat, open, openat};
        let dir_flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC;
        let no_follow = dir_flags | OFlags::NOFOLLOW;
        let mut fd = open(anchor, dir_flags, Mode::empty())
            .map_err(|e| format!("open cold-cache ancestor {}: {e}", anchor.display()))?;
        for component in rel.components() {
            let std::path::Component::Normal(name) = component else {
                return Err(format!(
                    "cold-cache root {} has a non-plain path component",
                    display.display()
                ));
            };
            fd = match openat(&fd, name, no_follow, Mode::empty()) {
                Ok(next) => next,
                Err(e) if e == rustix::io::Errno::NOENT => {
                    if let Err(e) = mkdirat(&fd, name, Mode::RWXU)
                        && e != rustix::io::Errno::EXIST
                    {
                        return Err(format!("create cold-cache root: {e}"));
                    }
                    openat(&fd, name, no_follow, Mode::empty())
                        .map_err(|e| format!("open cold-cache root: {e}"))?
                }
                Err(e) => {
                    return Err(format!(
                        "open cold-cache root component {}: {e}",
                        name.to_string_lossy()
                    ));
                }
            };
        }
        let stat = rustix::fs::fstat(&fd).map_err(|e| format!("stat cold-cache root: {e}"))?;
        if !file_type_of(&stat).is_dir() {
            return Err("cold-cache root is not a directory".to_string());
        }
        // SAFETY: geteuid has no preconditions and cannot fail.
        if stat.st_uid != unsafe { libc::geteuid() } {
            return Err("cold-cache root is not owned by the current user".to_string());
        }
        Ok(Self { path: display, fd })
    }

    fn set_root_permissions(&self) -> Result<(), String> {
        rustix::fs::fchmod(&self.fd, rustix::fs::Mode::RWXU)
            .map_err(|e| format!("set cold-cache directory permissions: {e}"))
    }

    /// Opens only regular files. `NONBLOCK` keeps a FIFO swapped in for a
    /// block file from parking the open until a writer appears; the `fstat`
    /// gate then rejects every non-regular type. `O_NONBLOCK` has no effect
    /// on regular-file reads, so the returned `File` needs no flag reset.
    fn open_existing(&self, name: &str) -> std::io::Result<File> {
        use rustix::fs::{Mode, OFlags, openat};
        let flags = OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC | OFlags::NONBLOCK;
        let fd = openat(&self.fd, name, flags, Mode::empty()).map_err(std::io::Error::from)?;
        let stat = rustix::fs::fstat(&fd).map_err(std::io::Error::from)?;
        if !file_type_of(&stat).is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "cold-cache entry is not a regular file",
            ));
        }
        let file = File::from(fd);
        aligned_io::configure_nocache(&file);
        Ok(file)
    }

    /// Opens an existing regular file read-write (no symlink follow, `F_NOCACHE`),
    /// used to update record header metadata in place (e.g. `set_modified`).
    fn open_existing_rw(&self, name: &str) -> std::io::Result<File> {
        use rustix::fs::{Mode, OFlags, openat};
        let flags = OFlags::RDWR | OFlags::NOFOLLOW | OFlags::CLOEXEC | OFlags::NONBLOCK;
        let fd = openat(&self.fd, name, flags, Mode::empty()).map_err(std::io::Error::from)?;
        let stat = rustix::fs::fstat(&fd).map_err(std::io::Error::from)?;
        if !file_type_of(&stat).is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "cold-cache entry is not a regular file",
            ));
        }
        let file = File::from(fd);
        aligned_io::configure_nocache(&file);
        Ok(file)
    }

    fn create_exclusive(&self, name: &str) -> std::io::Result<File> {
        use rustix::fs::{Mode, OFlags, fchmod, openat};
        let flags =
            OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC;
        let mode = Mode::RUSR | Mode::WUSR;
        let fd = openat(&self.fd, name, flags, mode).map_err(std::io::Error::from)?;
        if let Err(err) = fchmod(&fd, mode).map_err(std::io::Error::from) {
            drop(fd);
            let _ = self.unlink(name);
            return Err(err);
        }
        let file = File::from(fd);
        aligned_io::configure_nocache(&file);
        Ok(file)
    }

    /// Create a brand-new read-write `.coldseg` segment file (`O_RDWR | O_CREAT | O_EXCL`)
    /// with `0600` permissions and `F_NOCACHE=1` + `F_RDAHEAD=0`.
    fn create_segment_exclusive(&self, name: &str) -> std::io::Result<File> {
        use rustix::fs::{Mode, OFlags, fchmod, openat};
        let flags =
            OFlags::RDWR | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC;
        let mode = Mode::RUSR | Mode::WUSR;
        let fd = openat(&self.fd, name, flags, mode).map_err(std::io::Error::from)?;
        if let Err(err) = fchmod(&fd, mode).map_err(std::io::Error::from) {
            drop(fd);
            let _ = self.unlink(name);
            return Err(err);
        }
        let file = File::from(fd);
        aligned_io::configure_nocache(&file);
        Ok(file)
    }

    fn rename(&self, from: &str, to: &str) -> std::io::Result<()> {
        rustix::fs::renameat(&self.fd, from, &self.fd, to).map_err(std::io::Error::from)
    }

    /// Atomically publish `from` under `to` ONLY if `to` does not already exist
    /// (`EEXIST` on collision, never clobbering another process's segment).
    fn link_noclobber(&self, from: &str, to: &str) -> std::io::Result<()> {
        rustix::fs::linkat(&self.fd, from, &self.fd, to, rustix::fs::AtFlags::empty())
            .map_err(std::io::Error::from)
    }

    fn unlink(&self, name: &str) -> std::io::Result<()> {
        rustix::fs::unlinkat(&self.fd, name, rustix::fs::AtFlags::empty())
            .map_err(std::io::Error::from)
    }

    fn sync(&self) -> std::io::Result<()> {
        rustix::fs::fsync(&self.fd).map_err(std::io::Error::from)
    }

    fn space(&self) -> Result<(u64, u64), String> {
        let vfs =
            rustix::fs::fstatvfs(&self.fd).map_err(|e| format!("statvfs cold-cache root: {e}"))?;
        Ok((
            vfs.f_blocks.saturating_mul(vfs.f_frsize),
            vfs.f_bavail.saturating_mul(vfs.f_frsize),
        ))
    }

    fn entry_names(&self) -> Result<Vec<String>, String> {
        let dir = rustix::fs::Dir::read_from(&self.fd)
            .map_err(|e| format!("scan cold-cache root: {e}"))?;
        let mut names = Vec::new();
        for entry in dir {
            let Ok(entry) = entry else { continue };
            let Ok(name) = entry.file_name().to_str() else {
                continue;
            };
            if name != "." && name != ".." {
                names.push(name.to_string());
            }
        }
        Ok(names)
    }

    /// Size and mtime of `name` when it is a regular file (never following
    /// symlinks); `None` otherwise, so symlinked entries are never indexed.
    fn stat_file(&self, name: &str) -> Option<(u64, u128)> {
        let stat = self.stat_no_follow(name)?;
        if !file_type_of(&stat).is_file() {
            return None;
        }
        Some((
            u64::try_from(stat.st_size).unwrap_or(0),
            mtime_nanos_of(&stat),
        ))
    }

    /// Identity and concrete type of the current directory entry, never
    /// following symlinks, preserving the OS `std::io::Error` so callers can
    /// distinguish `ErrorKind::NotFound` from transient stat errors (`EACCES`,
    /// `EIO`, `EMFILE`, etc.).
    fn stat_identity_result(&self, name: &str) -> std::io::Result<(FileIdentity, EntryKind)> {
        let stat = rustix::fs::statat(&self.fd, name, rustix::fs::AtFlags::SYMLINK_NOFOLLOW)
            .map_err(std::io::Error::from)?;
        let file_type = file_type_of(&stat);
        let kind = if file_type.is_file() {
            EntryKind::Regular
        } else if file_type.is_dir() {
            EntryKind::Directory
        } else {
            EntryKind::Other
        };
        Ok((identity_of(&stat), kind))
    }

    /// Identity and concrete type of the current directory entry, never
    /// following symlinks; `None` when no entry exists or stat fails.
    fn stat_identity(&self, name: &str) -> Option<(FileIdentity, EntryKind)> {
        self.stat_identity_result(name).ok()
    }

    fn remove_dir_entry(&self, name: &str) -> std::io::Result<()> {
        rustix::fs::unlinkat(&self.fd, name, rustix::fs::AtFlags::REMOVEDIR)
            .map_err(std::io::Error::from)
    }

    fn stat_no_follow(&self, name: &str) -> Option<rustix::fs::Stat> {
        rustix::fs::statat(&self.fd, name, rustix::fs::AtFlags::SYMLINK_NOFOLLOW).ok()
    }
}

// Stat field widths vary across unix targets, so some of these casts are
// identities on one platform and lossless widenings on another.
#[cfg(unix)]
#[allow(clippy::unnecessary_cast)]
fn file_type_of(stat: &rustix::fs::Stat) -> rustix::fs::FileType {
    rustix::fs::FileType::from_raw_mode(stat.st_mode as rustix::fs::RawMode)
}

#[cfg(unix)]
#[allow(clippy::unnecessary_cast)]
fn identity_of(stat: &rustix::fs::Stat) -> FileIdentity {
    FileIdentity {
        device: stat.st_dev as u64,
        inode: stat.st_ino as u64,
    }
}

#[cfg(unix)]
#[allow(clippy::unnecessary_cast)]
fn mtime_nanos_of(stat: &rustix::fs::Stat) -> u128 {
    if stat.st_mtime < 0 {
        return 0;
    }
    (stat.st_mtime as u128) * 1_000_000_000 + (i128::from(stat.st_mtime_nsec).max(0) as u128)
}

#[cfg(not(unix))]
impl RootDir {
    fn open_at_path(root: PathBuf) -> Result<Self, String> {
        #[cfg(windows)]
        {
            match fs::symlink_metadata(&root) {
                Ok(meta) if !crate::win_security::is_plain_dir(&meta) => {
                    return Err("cold-cache root exists but is not a plain directory".to_string());
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    crate::win_security::create_private_dir_all(&root)
                        .map_err(|e| format!("create cold-cache root: {e}"))?;
                }
                Err(err) => {
                    return Err(format!("inspect cold-cache root: {err}"));
                }
                Ok(_) => {}
            }
            crate::win_security::verify_and_tighten_managed_dir(&root)
                .map_err(|e| format!("verify cold-cache root: {e}"))?;
            Ok(Self { path: root })
        }
        #[cfg(not(windows))]
        {
            match fs::symlink_metadata(&root) {
                Ok(meta) if !is_plain_dir_non_unix(&meta) => {
                    return Err("cold-cache root exists but is not a plain directory".to_string());
                }
                _ => {}
            }
            fs::create_dir_all(&root).map_err(|e| format!("create cold-cache root: {e}"))?;
            Ok(Self { path: root })
        }
    }

    fn set_root_permissions(&self) -> Result<(), String> {
        #[cfg(windows)]
        {
            crate::win_security::verify_and_tighten_managed_dir(&self.path)
                .map_err(|e| format!("set cold-cache directory permissions: {e}"))
        }
        #[cfg(not(windows))]
        {
            Ok(())
        }
    }

    fn open_existing(&self, name: &str) -> std::io::Result<File> {
        let path = self.path.join(name);
        let file = {
            #[cfg(windows)]
            {
                open_existing_windows(&path)?
            }
            #[cfg(not(windows))]
            {
                File::open(path)?
            }
        };
        aligned_io::configure_nocache(&file);
        Ok(file)
    }

    fn open_existing_rw(&self, name: &str) -> std::io::Result<File> {
        let path = self.path.join(name);
        let file = {
            #[cfg(windows)]
            {
                open_existing_rw_windows(&path)?
            }
            #[cfg(not(windows))]
            {
                OpenOptions::new().read(true).write(true).open(path)?
            }
        };
        aligned_io::configure_nocache(&file);
        Ok(file)
    }

    fn create_exclusive(&self, name: &str) -> std::io::Result<File> {
        let mut opts = OpenOptions::new();
        opts.create_new(true).write(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            use windows_sys::Win32::Storage::FileSystem::{
                FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
            };
            opts.share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE);
        }
        let file = opts.open(self.path.join(name))?;
        aligned_io::configure_nocache(&file);
        Ok(file)
    }

    fn create_segment_exclusive(&self, name: &str) -> std::io::Result<File> {
        let mut opts = OpenOptions::new();
        opts.create_new(true).read(true).write(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            use windows_sys::Win32::Storage::FileSystem::{
                FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
            };
            opts.share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE);
        }
        let file = opts.open(self.path.join(name))?;
        aligned_io::configure_nocache(&file);
        Ok(file)
    }

    fn rename(&self, from: &str, to: &str) -> std::io::Result<()> {
        let src = self.path.join(from);
        let dst = self.path.join(to);
        #[cfg(windows)]
        {
            rename_replace_windows(&src, &dst)
        }
        #[cfg(not(windows))]
        {
            fs::rename(src, dst)
        }
    }

    fn link_noclobber(&self, from: &str, to: &str) -> std::io::Result<()> {
        fs::hard_link(self.path.join(from), self.path.join(to))
    }

    fn unlink(&self, name: &str) -> std::io::Result<()> {
        let path = self.path.join(name);
        #[cfg(windows)]
        {
            unlink_posix_windows(&path)
        }
        #[cfg(not(windows))]
        {
            fs::remove_file(path)
        }
    }

    fn sync(&self) -> std::io::Result<()> {
        Ok(())
    }

    fn space(&self) -> Result<(u64, u64), String> {
        #[cfg(windows)]
        {
            space_windows(&self.path)
        }
        #[cfg(not(windows))]
        {
            Err("automatic cold-cache quota requires a Unix statvfs implementation".to_string())
        }
    }

    fn entry_names(&self) -> Result<Vec<String>, String> {
        let mut names = Vec::new();
        for entry in fs::read_dir(&self.path).map_err(|e| format!("scan cold-cache root: {e}"))? {
            let Ok(entry) = entry else { continue };
            if let Ok(name) = entry.file_name().into_string() {
                names.push(name);
            }
        }
        Ok(names)
    }

    fn stat_file(&self, name: &str) -> Option<(u64, u128)> {
        let meta = fs::symlink_metadata(self.path.join(name)).ok()?;
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            use windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT;
            if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
                return None;
            }
        }
        if !meta.is_file() {
            return None;
        }
        let mtime = meta
            .modified()
            .ok()
            .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |duration| duration.as_nanos());
        Some((meta.len(), mtime))
    }

    fn stat_identity_result(&self, name: &str) -> std::io::Result<(FileIdentity, EntryKind)> {
        #[cfg(windows)]
        {
            stat_identity_windows_result(&self.path.join(name))
        }
        #[cfg(not(windows))]
        {
            let meta = fs::symlink_metadata(self.path.join(name))?;
            let kind = if meta.file_type().is_symlink() {
                EntryKind::Other
            } else if meta.is_dir() {
                EntryKind::Directory
            } else if meta.is_file() {
                EntryKind::Regular
            } else {
                EntryKind::Other
            };
            Ok((
                FileIdentity {
                    device: 0,
                    inode: 0,
                },
                kind,
            ))
        }
    }

    fn stat_identity(&self, name: &str) -> Option<(FileIdentity, EntryKind)> {
        #[cfg(windows)]
        {
            self.stat_identity_result(name).ok()
        }
        #[cfg(not(windows))]
        {
            let _ = name;
            None
        }
    }

    fn remove_dir_entry(&self, name: &str) -> std::io::Result<()> {
        fs::remove_dir(self.path.join(name))
    }
}

#[cfg(all(not(unix), not(windows)))]
fn is_plain_dir_non_unix(meta: &fs::Metadata) -> bool {
    meta.is_dir() && !meta.file_type().is_symlink()
}

/// The mlx-node cache root, `$HOME/.cache/mlx-node` (Windows: `HOME`, else
/// `USERPROFILE`). Every automatic cache lives in a child of it.
pub fn default_cache_root() -> Result<PathBuf, String> {
    #[cfg(windows)]
    let home = resolve_home_dir(std::env::var_os("HOME"), std::env::var_os("USERPROFILE"))?;
    #[cfg(not(windows))]
    let home = PathBuf::from(
        std::env::var_os("HOME")
            .ok_or_else(|| "HOME is not set; cannot locate the cache".to_string())?,
    );
    Ok(home.join(".cache").join("mlx-node"))
}

#[cfg(windows)]
fn resolve_home_dir(
    home: Option<std::ffi::OsString>,
    userprofile: Option<std::ffi::OsString>,
) -> Result<PathBuf, String> {
    home.filter(|value| !value.is_empty())
        .or_else(|| userprofile.filter(|value| !value.is_empty()))
        .map(PathBuf::from)
        .ok_or_else(|| "neither HOME nor USERPROFILE is set; cannot locate the cache".to_string())
}

#[cfg(windows)]
fn file_info_by_handle(
    file: &File,
) -> Option<windows_sys::Win32::Storage::FileSystem::BY_HANDLE_FILE_INFORMATION> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle,
    };

    let mut info = std::mem::MaybeUninit::<BY_HANDLE_FILE_INFORMATION>::zeroed();
    // SAFETY: `file` owns a valid Windows handle for the duration of the call,
    // and `info` points to writable `BY_HANDLE_FILE_INFORMATION` storage.
    let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle(), info.as_mut_ptr()) };
    if ok == 0 {
        return None;
    }
    // SAFETY: `GetFileInformationByHandle` succeeded and initialized `info`.
    Some(unsafe { info.assume_init() })
}

#[cfg(windows)]
fn identity_from_win_info(
    info: &windows_sys::Win32::Storage::FileSystem::BY_HANDLE_FILE_INFORMATION,
) -> FileIdentity {
    FileIdentity {
        device: u64::from(info.dwVolumeSerialNumber),
        inode: (u64::from(info.nFileIndexHigh) << 32) | u64::from(info.nFileIndexLow),
    }
}

#[cfg(windows)]
fn stat_identity_windows_result(path: &Path) -> std::io::Result<(FileIdentity, EntryKind)> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_BACKUP_SEMANTICS,
        FILE_FLAG_OPEN_REPARSE_POINT, FILE_READ_ATTRIBUTES, FILE_SHARE_DELETE, FILE_SHARE_READ,
        FILE_SHARE_WRITE,
    };

    let share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    let flags = FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT;
    let file = OpenOptions::new()
        .access_mode(FILE_READ_ATTRIBUTES)
        .share_mode(share)
        .custom_flags(flags)
        .open(path)
        .or_else(|_| {
            OpenOptions::new()
                .access_mode(0)
                .share_mode(share)
                .custom_flags(flags)
                .open(path)
        })?;
    let info = file_info_by_handle(&file).ok_or_else(std::io::Error::last_os_error)?;
    let attrs = info.dwFileAttributes;
    let kind = if attrs & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        EntryKind::Other
    } else if attrs & FILE_ATTRIBUTE_DIRECTORY != 0 {
        EntryKind::Directory
    } else {
        EntryKind::Regular
    };
    Ok((identity_from_win_info(&info), kind))
}

#[cfg(windows)]
fn open_existing_windows(path: &Path) -> std::io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_OPEN_REPARSE_POINT,
        FILE_GENERIC_READ, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
        FILE_WRITE_ATTRIBUTES,
    };

    let share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    // Request `FILE_WRITE_ATTRIBUTES` alongside read access so `File::set_times`
    // succeeds on the opened handle for LRU touch and `set_modified`. Fall back
    // to read-only when an ACL denies `FILE_WRITE_ATTRIBUTES`.
    let file = OpenOptions::new()
        .access_mode(FILE_GENERIC_READ | FILE_WRITE_ATTRIBUTES)
        .share_mode(share)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
        .or_else(|err| {
            if err.kind() == std::io::ErrorKind::PermissionDenied {
                OpenOptions::new()
                    .access_mode(FILE_GENERIC_READ)
                    .share_mode(share)
                    .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
                    .open(path)
            } else {
                Err(err)
            }
        })?;
    let info = file_info_by_handle(&file).ok_or_else(std::io::Error::last_os_error)?;
    if info.dwFileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY) != 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "cold-cache entry is not a regular file",
        ));
    }
    Ok(file)
}

#[cfg(windows)]
fn open_existing_rw_windows(path: &Path) -> std::io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_OPEN_REPARSE_POINT,
        FILE_GENERIC_READ, FILE_GENERIC_WRITE, FILE_SHARE_DELETE, FILE_SHARE_READ,
        FILE_SHARE_WRITE,
    };

    let share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    let file = OpenOptions::new()
        .access_mode(FILE_GENERIC_READ | FILE_GENERIC_WRITE)
        .share_mode(share)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)?;
    let info = file_info_by_handle(&file).ok_or_else(std::io::Error::last_os_error)?;
    if info.dwFileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY) != 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "cold-cache entry is not a regular file",
        ));
    }
    Ok(file)
}

#[cfg(windows)]
const WINDOWS_SHARING_RETRY_DELAYS_MS: [u64; 5] = [2, 4, 8, 12, 20];

#[cfg(windows)]
fn is_transient_windows_sharing_error(err: &std::io::Error) -> bool {
    use windows_sys::Win32::Foundation::{
        ERROR_ACCESS_DENIED, ERROR_LOCK_VIOLATION, ERROR_SHARING_VIOLATION,
    };
    err.raw_os_error()
        .and_then(|raw| u32::try_from(raw).ok())
        .is_some_and(|code| {
            matches!(
                code,
                ERROR_ACCESS_DENIED | ERROR_SHARING_VIOLATION | ERROR_LOCK_VIOLATION
            )
        })
}

#[cfg(windows)]
fn retry_windows_sharing<T>(mut op: impl FnMut() -> std::io::Result<T>) -> std::io::Result<T> {
    let mut delays = WINDOWS_SHARING_RETRY_DELAYS_MS.into_iter();
    loop {
        match op() {
            Ok(value) => return Ok(value),
            Err(err) if is_transient_windows_sharing_error(&err) => {
                if let Some(delay_ms) = delays.next() {
                    std::thread::sleep(Duration::from_millis(delay_ms));
                    continue;
                }
                return Err(err);
            }
            Err(err) => return Err(err),
        }
    }
}

#[cfg(windows)]
use crate::win_security::to_verbatim_windows_path;

#[cfg(windows)]
fn space_windows(path: &Path) -> Result<(u64, u64), String> {
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;

    let mut wide =
        to_verbatim_windows_path(path).map_err(|err| format!("statvfs cold-cache root: {err}"))?;
    wide.push(0);
    let mut available = 0u64;
    let mut total = 0u64;
    // SAFETY: `wide` is NUL-terminated UTF-16 and `available`/`total` are valid
    // writable `u64` storage.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut available,
            &mut total,
            std::ptr::null_mut(),
        )
    };
    if ok == 0 {
        return Err(format!(
            "GetDiskFreeSpaceExW cold-cache root: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok((total, available))
}

#[cfg(windows)]
fn rename_replace_windows(src: &Path, dst: &Path) -> std::io::Result<()> {
    rename_replace_windows_inner(src, dst, false)
}

#[cfg(windows)]
fn rename_replace_windows_inner(
    src: &Path,
    dst: &Path,
    src_known_file: bool,
) -> std::io::Result<()> {
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        DELETE, FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_REPARSE_POINT,
        FILE_FLAG_OPEN_REPARSE_POINT, FILE_RENAME_INFO, FILE_SHARE_DELETE, FILE_SHARE_READ,
        FILE_SHARE_WRITE, FileRenameInfoEx, MOVEFILE_REPLACE_EXISTING, MoveFileExW,
        SetFileInformationByHandle,
    };

    const FILE_RENAME_FLAG_REPLACE_IF_EXISTS: u32 = 1;
    const FILE_RENAME_FLAG_POSIX_SEMANTICS: u32 = 2;

    let dst_wide = to_verbatim_windows_path(dst)?;
    let src_is_dir = if src_known_file {
        false
    } else {
        fs::symlink_metadata(src)
            .map(|meta| {
                let attrs = meta.file_attributes();
                attrs & FILE_ATTRIBUTE_DIRECTORY != 0 && attrs & FILE_ATTRIBUTE_REPARSE_POINT == 0
            })
            .unwrap_or(false)
    };

    // Pre-build the `FILE_RENAME_INFO` payload once when `src` is a file so
    // retries on transient AV/indexer sharing violations reuse the buffer.
    let rename_payload = if !src_is_dir {
        let header_size = std::mem::offset_of!(FILE_RENAME_INFO, FileName);
        let name_bytes = dst_wide
            .len()
            .checked_mul(size_of::<u16>())
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "destination path too long",
                )
            })?;
        let total_bytes = header_size
            .checked_add(name_bytes)
            .and_then(|n| n.checked_add(size_of::<u16>()))
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "destination path too long",
                )
            })?
            .max(size_of::<FILE_RENAME_INFO>());
        let words = total_bytes.div_ceil(size_of::<usize>());
        let mut buffer = vec![0usize; words];
        let base = buffer.as_mut_ptr().cast::<u8>();
        let file_name_len = u32::try_from(name_bytes).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "destination path exceeds Win32 limit",
            )
        })?;
        let buf_len = u32::try_from(total_bytes).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "rename buffer exceeds Win32 limit",
            )
        })?;
        // SAFETY: `buffer` is aligned to `align_of::<usize>()` (>= `align_of::<FILE_RENAME_INFO>()`)
        // and holds at least `total_bytes` zeroed bytes, covering the `FILE_RENAME_INFO`
        // header, `dst_wide` UTF-16 code units, and a trailing NUL `u16`.
        unsafe {
            let info = base.cast::<FILE_RENAME_INFO>();
            (*info).Anonymous.Flags =
                FILE_RENAME_FLAG_REPLACE_IF_EXISTS | FILE_RENAME_FLAG_POSIX_SEMANTICS;
            (*info).RootDirectory = std::ptr::null_mut();
            (*info).FileNameLength = file_name_len;
            std::ptr::copy_nonoverlapping(
                dst_wide.as_ptr(),
                base.add(header_size).cast::<u16>(),
                dst_wide.len(),
            );
        }
        Some((buffer, buf_len))
    } else {
        None
    };

    let mut src_wide_nul: Option<Vec<u16>> = None;
    let mut dst_wide_nul: Option<Vec<u16>> = None;
    let mut try_posix = !src_is_dir;

    retry_windows_sharing(|| {
        if try_posix && let Some((buffer, buf_len)) = rename_payload.as_ref() {
            // Prefer NTFS atomic POSIX replace (`FileRenameInfoEx` with
            // `REPLACE_IF_EXISTS | POSIX_SEMANTICS`), which replaces `dst` even
            // while concurrent readers hold open handles to `dst` (`FILE_SHARE_DELETE`).
            match OpenOptions::new()
                .access_mode(DELETE)
                .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
                .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
                .open(src)
            {
                Ok(handle) => {
                    // SAFETY: `handle` is an open handle with `DELETE` access and `buffer` holds
                    // a valid `FILE_RENAME_INFO` payload of `buf_len` bytes.
                    let ok = unsafe {
                        SetFileInformationByHandle(
                            handle.as_raw_handle(),
                            FileRenameInfoEx,
                            buffer.as_ptr().cast(),
                            *buf_len,
                        )
                    };
                    if ok != 0 {
                        return Ok(());
                    }
                    let err = std::io::Error::last_os_error();
                    drop(handle);
                    // Fall back to `MoveFileExW` immediately only when the filesystem
                    // does not support `FileRenameInfoEx` / POSIX rename semantics
                    // (e.g. FAT32/exFAT/SMB). Transient sharing errors retry POSIX.
                    if matches!(err.raw_os_error(), Some(1 | 50 | 87 | 120)) {
                        try_posix = false;
                    } else {
                        return Err(err);
                    }
                }
                Err(err) if is_transient_windows_sharing_error(&err) => return Err(err),
                Err(_) => {
                    try_posix = false;
                }
            }
        }

        let src_nul = match &mut src_wide_nul {
            Some(buf) => buf.as_slice(),
            slot @ None => {
                let mut wide = to_verbatim_windows_path(src)?;
                wide.push(0);
                slot.insert(wide).as_slice()
            }
        };
        let dst_nul = dst_wide_nul.get_or_insert_with(|| {
            let mut wide = dst_wide.clone();
            wide.push(0);
            wide
        });
        // `MoveFileExW` refuses `MOVEFILE_REPLACE_EXISTING` on directories.
        let flags = if src_is_dir {
            0
        } else {
            MOVEFILE_REPLACE_EXISTING
        };
        // SAFETY: both paths are NUL-terminated verbatim UTF-16 strings.
        let ok = unsafe { MoveFileExW(src_nul.as_ptr(), dst_nul.as_ptr(), flags) };
        if ok != 0 {
            Ok(())
        } else {
            Err(std::io::Error::last_os_error())
        }
    })
}

#[cfg(windows)]
fn unlink_posix_windows(path: &Path) -> std::io::Result<()> {
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        DELETE, FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_REPARSE_POINT,
        FILE_DISPOSITION_FLAG_DELETE, FILE_DISPOSITION_FLAG_POSIX_SEMANTICS,
        FILE_DISPOSITION_INFO_EX, FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_DELETE, FILE_SHARE_READ,
        FILE_SHARE_WRITE, FileDispositionInfoEx, SetFileInformationByHandle,
    };

    let mut try_posix = true;
    retry_windows_sharing(|| {
        if try_posix {
            match OpenOptions::new()
                .access_mode(DELETE)
                .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
                .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
                .open(path)
            {
                Ok(handle) => {
                    let info = FILE_DISPOSITION_INFO_EX {
                        Flags: FILE_DISPOSITION_FLAG_DELETE | FILE_DISPOSITION_FLAG_POSIX_SEMANTICS,
                    };
                    // SAFETY: `handle` is an open handle with `DELETE` access and `info` is
                    // a valid `FILE_DISPOSITION_INFO_EX`.
                    let ok = unsafe {
                        SetFileInformationByHandle(
                            handle.as_raw_handle(),
                            FileDispositionInfoEx,
                            (&raw const info).cast(),
                            size_of::<FILE_DISPOSITION_INFO_EX>() as u32,
                        )
                    };
                    if ok != 0 {
                        drop(handle);
                        return Ok(());
                    }
                    let err = std::io::Error::last_os_error();
                    drop(handle);
                    if matches!(err.raw_os_error(), Some(1 | 50 | 87 | 120)) {
                        try_posix = false;
                        return fs::remove_file(path);
                    }
                    return Err(err);
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Err(err),
                Err(err) if is_transient_windows_sharing_error(&err) => {
                    if let Ok(meta) = fs::symlink_metadata(path)
                        && meta.file_attributes()
                            & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY)
                            == (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY)
                    {
                        try_posix = false;
                        return fs::remove_dir(path);
                    }
                    return Err(err);
                }
                Err(_) => {
                    try_posix = false;
                }
            }
        }
        if let Ok(meta) = fs::symlink_metadata(path)
            && meta.file_attributes() & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY)
                == (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY)
        {
            fs::remove_dir(path)
        } else {
            fs::remove_file(path)
        }
    })
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub type SpaceOverrideHook = Box<dyn Fn() -> Result<(u64, u64), String> + Send>;

#[cfg(any(test, feature = "test-hooks"))]
type TestSpaceOverride = Mutex<Option<SpaceOverrideHook>>;

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub type DirSyncOverrideHook = Box<dyn Fn() -> std::io::Result<()> + Send>;

#[cfg(any(test, feature = "test-hooks"))]
type TestSyncOverride = Mutex<Option<DirSyncOverrideHook>>;

#[cfg(test)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RelabelSourceFaultStage {
    Open,
    Header,
    Payload,
    Tail,
}

#[cfg(test)]
type RelabelSourceFaultHook =
    Mutex<Option<Box<dyn FnMut(RelabelSourceFaultStage) -> std::io::Result<()> + Send>>>;

#[cfg(test)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum LoadFaultStage {
    Open,
    Header,
    Payload,
    Tail,
    Metadata,
}

#[cfg(test)]
type LoadFaultHook = Mutex<Option<Box<dyn FnMut(LoadFaultStage) -> std::io::Result<()> + Send>>>;

#[cfg(test)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PersistFaultStage {
    CreateTemp,
    SyncPayload,
    Rename,
    SyncDir,
}

#[cfg(test)]
type PersistFaultHook =
    Mutex<Option<Box<dyn FnMut(PersistFaultStage) -> std::io::Result<()> + Send>>>;

#[cfg(test)]
type SegmentUnlinkFaultHook = Mutex<Option<Box<dyn Fn(&str) -> bool + Send>>>;

struct Shared {
    root: RootDir,
    quota_bytes: u64,
    reserve_bytes: u64,
    index: Mutex<CacheIndex>,
    stats: AtomicStats,
    /// Invoked between a failed read and its cleanup so tests can commit a
    /// writer replacement at exactly that interleaving point.
    #[cfg(test)]
    failed_load_cleanup_hook: Mutex<Option<Box<dyn Fn() + Send>>>,
    /// Invoked between a failed open and its identity snapshot so tests can
    /// race a writer commit into exactly that window.
    #[cfg(test)]
    failed_open_identity_hook: Mutex<Option<Box<dyn Fn() + Send>>>,
    /// Injects transient source open/read I/O errors during `relabel_state`
    /// so tests can verify the existing SSD file is preserved and not pruned.
    #[cfg(test)]
    relabel_source_fault_hook: RelabelSourceFaultHook,
    /// Invoked during `relabel_state` immediately after the source file is
    /// opened (and its `FileIdentity` recorded) and before header/checksum
    /// validation runs — so tests can swap a replacement file onto the
    /// canonical path while a corrupt source is being validated.
    #[cfg(any(test, feature = "test-hooks"))]
    relabel_after_open_hook: Mutex<Option<Box<dyn Fn() + Send>>>,
    /// Invoked during `relabel_state` after the source file has been opened,
    /// streamed, and synced to the replacement temp file, and right before
    /// acquiring `shared.index.lock()` to verify & rename over the canonical
    /// path — so tests can race `remove(&key)` / `discard_state` or canonical
    /// file replacement into that exact window.
    #[cfg(any(test, feature = "test-hooks"))]
    relabel_before_commit_hook: Mutex<Option<Box<dyn Fn() + Send>>>,
    /// Invoked during `remove` / `clear_key` / `clear_segment` immediately
    /// after an on-disk unlink succeeds and BEFORE `index.remove_entry` /
    /// unlock runs, so tests can pause eviction right in that window and
    /// verify `removal_epoch()` blocks until de-indexing finishes.
    #[cfg(any(test, feature = "test-hooks"))]
    after_unlink_before_deindex_hook: Mutex<Option<Box<dyn Fn() + Send>>>,
    /// Injects transient open/read/metadata I/O errors during `load_object_with`,
    /// `load_state`, `state_label`, and `load_object_bounded`.
    #[cfg(test)]
    load_fault_hook: LoadFaultHook,
    /// Injects OS I/O errors (such as `ENOSPC`/`EDQUOT`) into `persist_with`
    /// stages after the room pre-check passes.
    #[cfg(test)]
    persist_fault_hook: PersistFaultHook,
    /// Replaces filesystem space probes so reserve-floor decisions are
    /// deterministic under test.
    #[cfg(any(test, feature = "test-hooks"))]
    space_override: TestSpaceOverride,
    /// Forces the writer commit's directory fsync to fail so tests can drive
    /// a post-rename dir-sync error and assert index accounting stays
    /// consistent with the on-disk canonical file.
    #[cfg(any(test, feature = "test-hooks"))]
    dir_sync_override: TestSyncOverride,
    /// Commit order of every object the writer renamed into place.
    #[cfg(test)]
    commit_log: Mutex<Vec<ColdCacheKey>>,
    /// Block snapshot reads started by the capture paths.
    #[cfg(test)]
    capture_reads: AtomicU64,
    /// Last extent size requested via `preallocate_segment_range` when staging
    /// a new `.coldseg` file (asserted by reserve/headroom regression tests).
    #[cfg(test)]
    last_segment_prealloc_bytes: AtomicU64,
    /// When set and returning `true` for a segment filename, simulates a
    /// transient unlink failure in `try_unlink_verified_segment` / `clear_segment`
    /// so tests can verify dead-segment reaping preserves covering tombstones.
    #[cfg(test)]
    segment_unlink_fault_hook: SegmentUnlinkFaultHook,
    /// Invoked during `remove()`'s active-segment tombstone append right after
    /// dropping `index` (while `seg_append_mu` is held and `active_seg_busy` is
    /// true) and before `pwrite_all`/`fsync`, so tests can deterministically
    /// race `close()` against an in-flight tombstone write.
    #[cfg(test)]
    remove_tombstone_io_hook: Mutex<Option<Box<dyn Fn() + Send>>>,
    /// Live data jobs (`Block`, `Tracked`, `Sidecar`) occupying the staging
    /// cap (`queue_depth`). Control jobs (`Barrier`, `PauseForTest`) do not
    /// carry host staging buffers and bypass this counter.
    queued_blocks: AtomicUsize,
    queue_depth: usize,
    /// Separate monotonic epochs for channel-slot frees (writer `recv`) and
    /// staging-slot frees (`QueuedSlotGuard::drop` / data-job rollback) under
    /// one leaf condvar so `drain()` can never busy-spin and data producers
    /// can never miss a staging-slot release.
    slot_freed_cv: (Mutex<SlotEpochs>, Condvar),
    /// Storage mode for KV blocks (`PerObject` vs `Segmented`).
    storage_mode: ColdStorageMode,
    /// Serializes active-segment appends / staging between the writer thread
    /// (`persist_segment_batch`) and caller-thread durable tombstone writes
    /// (`remove`). Canonical lock order: `seg_append_mu -> index -> held`.
    seg_append_mu: Mutex<()>,
    /// Set by [`ColdCacheManager::close`]; the writer stops and every later
    /// admission is refused as gone.
    stopped: AtomicBool,
    /// A tracked write failed for anything but room (Splash `SlotFile::stop`:
    /// the file takes no more writes after one failed): every later tracked
    /// job is refused.
    tracked_failed: AtomicBool,
    /// Called after every tracked job (state or tracked block) lands.
    landing_wake: Mutex<Option<LandingWake>>,
    /// Dropped only once the writer has returned (Splash `~SlotFile` joins
    /// its worker before `~CacheDirectory` closes the lock).
    keep: Mutex<Option<Box<dyn Send>>>,
    /// Flipped to `true` by the writer thread's exit guard after dropping
    /// `keep` (and joining any Windows flush workers), so [`ColdCacheManager::close`]
    /// can wait up to its remaining timeout budget for the lock guard to close
    /// before returning.
    writer_exited: (Mutex<bool>, Condvar),
    /// DFlash2 state objects a quota or room eviction cleared, oldest
    /// first, until [`ColdCacheManager::take_evicted`].
    evicted: Mutex<Vec<ColdCacheKey>>,
    /// Objects a restore in flight still reads: no eviction takes them.
    /// Taken after `index` when both are held.
    held: Mutex<HashMap<ColdCacheKey, usize>>,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct SlotEpochs {
    channel: u64,
    staging: u64,
}

enum BlockLaneSendErr {
    StagingFull(WriteJob),
    ChannelFull(WriteJob),
    Disconnected(#[cfg_attr(not(test), allow(dead_code))] WriteJob),
}

fn is_block_lane_data_job(job: &WriteJob) -> bool {
    matches!(
        job,
        WriteJob::Block(_) | WriteJob::Tracked(_) | WriteJob::Sidecar(_)
    )
}

/// Handle to a single in-flight writer drain barrier returned by
/// [`ColdCacheManager::begin_drain`]. Callers can poll [`Self::wait_timeout`]
/// in short slices (for example to service unrelated work during a slow drain)
/// without submitting extra barriers onto the writer channel.
pub struct DrainBarrier {
    rx: Option<mpsc::Receiver<bool>>,
}

impl DrainBarrier {
    /// Wait up to `timeout` for the barrier ack.
    ///
    /// - `Some(true)`: every write admitted before the barrier persisted (or
    ///   the writer had already stopped when the barrier was created).
    /// - `Some(false)`: a covered write failed or the writer exited before
    ///   acking the barrier.
    /// - `None`: `timeout` elapsed and the barrier is still in flight.
    pub fn wait_timeout(&self, timeout: Duration) -> Option<bool> {
        let Some(rx) = self.rx.as_ref() else {
            return Some(true);
        };
        match rx.recv_timeout(timeout) {
            Ok(ok) => Some(ok),
            Err(mpsc::RecvTimeoutError::Timeout) => None,
            Err(mpsc::RecvTimeoutError::Disconnected) => Some(false),
        }
    }
}

type LandingWake = Arc<dyn Fn() + Send + Sync>;

impl Shared {
    /// Filesystem `(total, available)` bytes backing eviction decisions.
    fn space(&self) -> Result<(u64, u64), String> {
        #[cfg(any(test, feature = "test-hooks"))]
        if let Ok(hook) = self.space_override.lock()
            && let Some(hook) = hook.as_ref()
        {
            return hook();
        }
        self.root.space()
    }

    /// Directory fsync backing the writer commit's durability barrier.
    fn sync(&self) -> std::io::Result<()> {
        #[cfg(any(test, feature = "test-hooks"))]
        if let Ok(hook) = self.dir_sync_override.lock()
            && let Some(hook) = hook.as_ref()
        {
            return hook();
        }
        self.root.sync()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    fn run_after_unlink_before_deindex_hook(&self) {
        if let Ok(hook) = self.after_unlink_before_deindex_hook.lock()
            && let Some(hook) = hook.as_ref()
        {
            hook();
        }
    }

    /// Snapshot the current block-lane `(channel, staging)` epochs before
    /// probing a full queue so waiters can never miss a wakeup.
    fn slot_epochs(&self) -> SlotEpochs {
        let (lock, _) = &self.slot_freed_cv;
        *lock.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Advance the channel-slot epoch (called when the writer dequeues a job).
    fn notify_channel_freed(&self) {
        let (lock, cv) = &self.slot_freed_cv;
        let mut epochs = lock.lock().unwrap_or_else(|e| e.into_inner());
        epochs.channel = epochs.channel.wrapping_add(1);
        cv.notify_all();
    }

    /// Advance the staging-slot epoch (called when a charged data job releases
    /// `queued_blocks` on drop or failed-send rollback).
    fn notify_staging_freed(&self) {
        let (lock, cv) = &self.slot_freed_cv;
        let mut epochs = lock.lock().unwrap_or_else(|e| e.into_inner());
        epochs.staging = epochs.staging.wrapping_add(1);
        cv.notify_all();
    }

    /// Advance both epochs and wake every blocked producer / drain (shutdown).
    fn notify_all_slot_waiters(&self) {
        let (lock, cv) = &self.slot_freed_cv;
        let mut epochs = lock.lock().unwrap_or_else(|e| e.into_inner());
        epochs.channel = epochs.channel.wrapping_add(1);
        epochs.staging = epochs.staging.wrapping_add(1);
        cv.notify_all();
    }

    fn wait_channel_freed_since(&self, seen: SlotEpochs, deadline: Instant) -> bool {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return false;
        }
        let (lock, cv) = &self.slot_freed_cv;
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if guard.channel != seen.channel || self.stopped.load(Ordering::Acquire) {
            return true;
        }
        let _ = cv.wait_timeout_while(guard, remaining, |epochs| {
            epochs.channel == seen.channel && !self.stopped.load(Ordering::Acquire)
        });
        true
    }

    fn wait_staging_freed_since(&self, seen: SlotEpochs, deadline: Instant) -> bool {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return false;
        }
        let (lock, cv) = &self.slot_freed_cv;
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if guard.staging != seen.staging || self.stopped.load(Ordering::Acquire) {
            return true;
        }
        let _ = cv.wait_timeout_while(guard, remaining, |epochs| {
            epochs.staging == seen.staging && !self.stopped.load(Ordering::Acquire)
        });
        true
    }
    #[cfg(test)]
    fn maybe_fail_relabel_source(&self, stage: RelabelSourceFaultStage) -> std::io::Result<()> {
        if let Ok(mut hook) = self.relabel_source_fault_hook.lock()
            && let Some(hook) = hook.as_mut()
        {
            return hook(stage);
        }
        Ok(())
    }

    #[cfg(test)]
    fn maybe_fail_load(&self, stage: LoadFaultStage) -> std::io::Result<()> {
        if let Ok(mut hook) = self.load_fault_hook.lock()
            && let Some(hook) = hook.as_mut()
        {
            return hook(stage);
        }
        Ok(())
    }

    #[cfg(test)]
    fn maybe_fail_persist(&self, stage: PersistFaultStage) -> std::io::Result<()> {
        if let Ok(mut hook) = self.persist_fault_hook.lock()
            && let Some(hook) = hook.as_mut()
        {
            return hook(stage);
        }
        Ok(())
    }
}

#[cfg(test)]
struct FaultingSourceReader<'a> {
    inner: &'a mut File,
    shared: &'a Shared,
    stage: RelabelSourceFaultStage,
}

#[cfg(test)]
impl Read for FaultingSourceReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.shared.maybe_fail_relabel_source(self.stage)?;
        self.inner.read(buf)
    }
}

#[cfg(test)]
struct FaultingLoadReader<'a> {
    inner: &'a mut File,
    shared: &'a Shared,
    stage: LoadFaultStage,
}

#[cfg(test)]
impl Read for FaultingLoadReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.shared.maybe_fail_load(self.stage)?;
        self.inner.read(buf)
    }
}

/// A unit of work for the single background writer thread. FIFO delivery on
/// the bounded channel means a `Barrier` enqueued after a run of `Block`s is
/// processed only once every one of those blocks has been fully persisted —
/// the property [`ColdCacheManager::drain`] relies on for a shutdown flush.
enum WriteJob {
    Block(ColdCacheBlock),
    /// A block whose landing the caller follows ([`Landed::Block`]).
    Tracked(Box<TrackedBlock>),
    /// A non-KV state sidecar. Persisted through the same durable path and
    /// covered by the same barrier semantics as `Block`.
    Sidecar(Box<ColdSidecar>),
    /// Drain marker: after every earlier `Block` has been persisted the writer
    /// acks it (unblocking `drain`) with whether all of those blocks since the
    /// previous barrier persisted successfully — `true` only when none failed.
    /// A dropped `rx` makes the ack a harmless no-op.
    Barrier(SyncSender<bool>),
    /// Test-only: parks the writer until `release` disconnects without
    /// writing any file or altering quota/stats.
    #[cfg(any(test, feature = "test-hooks"))]
    PauseForTest {
        entered: SyncSender<()>,
        release: Receiver<()>,
    },
}

struct TrackedBlock {
    block: ColdCacheBlock,
    room: MakeRoom,
    done: Sender<Landed>,
}

/// The state lane's one job. The writer takes it before the next block-lane
/// job, so a state never waits behind a queued KV chain.
enum StateJob {
    Write {
        object: Box<ColdStateObject>,
        room: MakeRoom,
        done: Sender<Landed>,
    },
    Relabel {
        relabel: Box<ColdStateRelabel>,
        room: MakeRoom,
        done: Sender<StateRelabelLanded>,
    },
}

/// Bounded background SSD cache. Clones share one queue/index.
#[derive(Clone)]
pub struct ColdCacheManager {
    shared: Arc<Shared>,
    sender: SyncSender<WriteJob>,
    state_sender: SyncSender<StateJob>,
    /// One token wakes the writer to scan both lanes; a full slot means a
    /// wake is already pending.
    wake: SyncSender<()>,
}

impl ColdCacheManager {
    /// Open the automatic cache root (`~/.cache/mlx-node/paged/v1`) with a
    /// quota of 10% of filesystem capacity, capped at 100 GiB. At least 5%
    /// or 5 GiB (whichever is larger) remains reserved for the filesystem.
    pub fn open_default() -> Result<Self, String> {
        Self::open_default_at(default_cache_root()?.join("paged").join("v1"))
    }

    /// Open a custom root with the same automatic quota policy as
    /// [`Self::open_default`]: 10% of filesystem capacity capped at 100 GiB,
    /// a 5%-or-5-GiB free reserve, the default queue depth, and coalesced
    /// `F_NOCACHE` segmented KV storage (override via `MLX_COLD_CACHE_MODE`
    /// and `MLX_COLD_CACHE_SEGMENT_BYTES`).
    pub fn open_default_at(root: PathBuf) -> Result<Self, String> {
        let root = RootDir::open_at_path(root)?;
        let (total, _) = root.space()?;
        let quota = (total / 10).min(MAX_DEFAULT_QUOTA);
        let reserve = (total / 20).max(MIN_FREE_RESERVE);
        Self::open_prepared(
            root,
            quota,
            reserve,
            DEFAULT_QUEUE_DEPTH,
            ColdStorageMode::from_env_default(),
        )
    }

    /// Explicit constructor used by tests and embedders with custom policy.
    /// Defaults to [`ColdStorageMode::PerObject`] (with `F_NOCACHE` + aligned
    /// I/O) to preserve canonical per-block `.safetensors` filenames for tests
    /// and direct-file callers; use [`Self::open_at_with_mode`] or
    /// [`Self::open_default`] for coalesced `.coldseg` segments.
    pub fn open_at(
        root: PathBuf,
        quota_bytes: u64,
        reserve_bytes: u64,
        queue_depth: usize,
    ) -> Result<Self, String> {
        Self::open_at_with_mode(
            root,
            quota_bytes,
            reserve_bytes,
            queue_depth,
            ColdStorageMode::PerObject,
        )
    }

    /// Explicit constructor with selectable KV storage mode (`PerObject` vs
    /// `Segmented { segment_bytes }`).
    pub fn open_at_with_mode(
        root: PathBuf,
        quota_bytes: u64,
        reserve_bytes: u64,
        queue_depth: usize,
        storage_mode: ColdStorageMode,
    ) -> Result<Self, String> {
        Self::open_prepared(
            RootDir::open_at_path(root)?,
            quota_bytes,
            reserve_bytes,
            queue_depth,
            storage_mode,
        )
    }

    fn open_prepared(
        root: RootDir,
        quota_bytes: u64,
        reserve_bytes: u64,
        queue_depth: usize,
        storage_mode: ColdStorageMode,
    ) -> Result<Self, String> {
        if quota_bytes == 0 || queue_depth == 0 {
            return Err("cold-cache quota and queue depth must be non-zero".to_string());
        }
        let storage_mode = match storage_mode {
            ColdStorageMode::PerObject => ColdStorageMode::PerObject,
            ColdStorageMode::Segmented { segment_bytes } => ColdStorageMode::Segmented {
                segment_bytes: segment_bytes.max(MIN_SEGMENT_BYTES),
            },
        };
        root.set_root_permissions()?;
        let mut index = rebuild_index(&root)?;
        index.removal_epoch = 0;
        let shared = Arc::new(Shared {
            root,
            quota_bytes,
            reserve_bytes,
            index: Mutex::new(index),
            stats: AtomicStats::default(),
            #[cfg(test)]
            failed_load_cleanup_hook: Mutex::new(None),
            #[cfg(test)]
            failed_open_identity_hook: Mutex::new(None),
            #[cfg(test)]
            relabel_source_fault_hook: Mutex::new(None),
            #[cfg(any(test, feature = "test-hooks"))]
            relabel_after_open_hook: Mutex::new(None),
            #[cfg(any(test, feature = "test-hooks"))]
            relabel_before_commit_hook: Mutex::new(None),
            #[cfg(any(test, feature = "test-hooks"))]
            after_unlink_before_deindex_hook: Mutex::new(None),
            #[cfg(test)]
            load_fault_hook: Mutex::new(None),
            #[cfg(test)]
            persist_fault_hook: Mutex::new(None),
            #[cfg(any(test, feature = "test-hooks"))]
            space_override: Mutex::new(None),
            #[cfg(any(test, feature = "test-hooks"))]
            dir_sync_override: Mutex::new(None),
            #[cfg(test)]
            commit_log: Mutex::new(Vec::new()),
            #[cfg(test)]
            capture_reads: AtomicU64::new(0),
            #[cfg(test)]
            last_segment_prealloc_bytes: AtomicU64::new(0),
            #[cfg(test)]
            segment_unlink_fault_hook: Mutex::new(None),
            #[cfg(test)]
            remove_tombstone_io_hook: Mutex::new(None),
            queued_blocks: AtomicUsize::new(0),
            queue_depth,
            slot_freed_cv: (Mutex::new(SlotEpochs::default()), Condvar::new()),
            storage_mode,
            seg_append_mu: Mutex::new(()),
            stopped: AtomicBool::new(false),
            tracked_failed: AtomicBool::new(false),
            landing_wake: Mutex::new(None),
            keep: Mutex::new(None),
            writer_exited: (Mutex::new(false), Condvar::new()),
            evicted: Mutex::new(Vec::new()),
            held: Mutex::new(HashMap::new()),
        });
        let (sender, receiver) = mpsc::sync_channel::<WriteJob>(queue_depth);
        let (state_sender, state_receiver) = mpsc::sync_channel::<StateJob>(1);
        let (wake, wake_receiver) = mpsc::sync_channel::<()>(1);
        let worker_shared = Arc::clone(&shared);
        std::thread::Builder::new()
            .name("mlx-paged-ssd-writer".to_string())
            .spawn(move || writer_loop(&worker_shared, &receiver, &state_receiver, &wake_receiver))
            .map_err(|e| format!("spawn cold-cache writer: {e}"))?;
        Ok(Self {
            shared,
            sender,
            state_sender,
            wake,
        })
    }

    pub fn root(&self) -> &Path {
        &self.shared.root.path
    }

    pub fn quota_bytes(&self) -> u64 {
        self.shared.quota_bytes
    }

    /// Record one restore this tier held candidates for and the caller refused
    /// to serve — see [`ColdCacheStats::restore_declines`].
    ///
    /// Recorded by the caller because the refusal is decided outside this
    /// crate: the restore walk lives in `mlx-core`, reaches its verdict from
    /// side-effect-free `contains` / `contains_in` probes, and returns without
    /// ever asking the manager to load anything. So the manager sees no
    /// lookup, counts no hit and no miss, and the refusal is invisible unless
    /// the walk says so here.
    ///
    /// Deliberately a counter and not a log line: a decline is a steady-state
    /// event on the first turn of any prompt, so it must be cheap and
    /// aggregatable, and the diagnosis (which boundary, which ceiling) belongs
    /// in the walk's `MLX_TRACE` line where the numbers still have context.
    pub fn record_restore_decline(&self) {
        self.shared
            .stats
            .restore_declines
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn stats(&self) -> ColdCacheStats {
        self.shared.stats.snapshot()
    }

    /// Whether a persisted block for `key` is present in the in-memory
    /// index. No filesystem I/O and no stats side effects, so callers can
    /// probe before deciding to capture without inflating hit/miss counts.
    /// A file deleted externally leaves a stale `true` only until the next
    /// `load` for that key misses and prunes the entry.
    pub fn contains(&self, key: &ColdCacheKey) -> bool {
        self.contains_in(key, ColdGroup::Kv)
    }

    /// [`Self::contains`] restricted to one group: true only when the indexed
    /// object for `key` was written in `group`. Keys are already
    /// group-derived, so this can only differ from `contains` if a key ever
    /// repeated across groups — in which case the group-specific answer is
    /// the safe one, since it matches the file the loader would open.
    pub fn contains_in(&self, key: &ColdCacheKey, group: ColdGroup) -> bool {
        self.shared
            .index
            .lock()
            .map(|index| {
                index
                    .entries
                    .get(key)
                    .is_some_and(|entry| entry.group == group)
            })
            .unwrap_or(false)
    }

    /// Single-lock batch equivalent of calling [`Self::contains_in`] on every
    /// key in `keys` under `group`, returning `Some((present, removal_epoch))`
    /// observed atomically under the same index lock acquisition, or `None` if
    /// the index lock is poisoned.
    pub fn contains_many_in(
        &self,
        group: ColdGroup,
        keys: &[ColdCacheKey],
    ) -> Option<(Vec<bool>, u64)> {
        self.shared.index.lock().ok().map(|index| {
            let present = keys
                .iter()
                .map(|key| {
                    index
                        .entries
                        .get(key)
                        .is_some_and(|entry| entry.group == group)
                })
                .collect();
            (present, index.removal_epoch)
        })
    }

    /// Monotonic counter incremented whenever any entry is removed from the
    /// in-memory index (or replaced under a different [`ColdGroup`]).
    ///
    /// Acquires `self.shared.index` so callers serialize behind any in-progress
    /// unlink/eviction holding the index lock (never observing a pre-unlink
    /// epoch after the file has already been unlinked on disk). Returns `None`
    /// if the index lock is poisoned.
    pub fn removal_epoch(&self) -> Option<u64> {
        self.shared
            .index
            .lock()
            .ok()
            .map(|index| index.removal_epoch)
    }

    /// Single-lock batch equivalent of calling [`Self::contains_in`] on every
    /// `(group, keys)` pair, returning `Some((first_missing, removal_epoch))`
    /// observed atomically under the same index lock acquisition, or `None` if
    /// the index lock is poisoned.
    ///
    /// When `first_missing` is `None`, every key in every group is present;
    /// when `Some((group, key))`, that pair is the exact first missing witness.
    pub fn contains_all_groups_witness(
        &self,
        groups: &[(ColdGroup, &[ColdCacheKey])],
    ) -> Option<(Option<(ColdGroup, ColdCacheKey)>, u64)> {
        self.shared.index.lock().ok().map(|index| {
            let mut first_missing = None;
            'outer: for &(group, keys) in groups {
                for &key in keys {
                    if !index
                        .entries
                        .get(&key)
                        .is_some_and(|entry| entry.group == group)
                    {
                        first_missing = Some((group, key));
                        break 'outer;
                    }
                }
            }
            (first_missing, index.removal_epoch)
        })
    }

    /// Single-lock batch equivalent of calling [`Self::contains_in`] on every
    /// `(group, keys)` pair, returning `Some((all_present, removal_epoch))`
    /// observed atomically under the same index lock acquisition, or `None` if
    /// the index lock is poisoned.
    pub fn contains_all_groups(
        &self,
        groups: &[(ColdGroup, &[ColdCacheKey])],
    ) -> Option<(bool, u64)> {
        self.contains_all_groups_witness(groups)
            .map(|(missing, epoch)| (missing.is_none(), epoch))
    }

    /// Capture one pinned physical block from Metal, then enqueue only the
    /// owned host bytes. The caller must complete prior GPU writes before
    /// capture. The writer never calls MLX/Metal or holds the allocator lock.
    ///
    /// Non-blocking admission: a full queue drops the write. Callers that
    /// would rather wait a bounded time for a slot than lose the block use
    /// [`Self::capture_and_enqueue_before`].
    pub fn capture_and_enqueue(
        &self,
        pool: &LayerKVPool,
        block: &Arc<PhysicalBlock>,
        key: ColdCacheKey,
        fingerprint: ColdCacheFingerprint,
        tokens: &[u32],
    ) -> Result<bool, String> {
        self.capture_and_enqueue_before(pool, block, key, fingerprint, tokens, Instant::now())
    }

    /// [`Self::capture_and_enqueue`] with a bounded wait for a queue slot.
    ///
    /// The snapshot copy happens first while the block is pinned, using CPU
    /// access to shared storage or a completed Metal blit for private storage.
    /// The owned bytes are then offered to the writer until `deadline`. A caller
    /// walking a chain passes the SAME deadline for every block, so the wait
    /// is a budget over the whole walk, not per block.
    pub fn capture_and_enqueue_before(
        &self,
        pool: &LayerKVPool,
        block: &Arc<PhysicalBlock>,
        key: ColdCacheKey,
        fingerprint: ColdCacheFingerprint,
        tokens: &[u32],
        deadline: Instant,
    ) -> Result<bool, String> {
        let captured = self.capture_block(pool, block, key, fingerprint, tokens)?;
        self.send_before(WriteJob::Block(captured), deadline)
    }

    /// [`Self::capture_and_enqueue_before`] for a write the caller follows:
    /// the writer reports it as [`Landed::Block`] on `done` and calls the
    /// landing wake. Room in the queue is checked BEFORE the snapshot, so a
    /// queue still full at `deadline` costs no blit; that refusal is
    /// `Ok(false)` and a `queue_drops`. `room` decides whether the write may
    /// evict to fit under the quota.
    #[allow(clippy::too_many_arguments)]
    pub fn capture_and_enqueue_tracked(
        &self,
        pool: &LayerKVPool,
        block: &Arc<PhysicalBlock>,
        key: ColdCacheKey,
        fingerprint: ColdCacheFingerprint,
        tokens: &[u32],
        deadline: Instant,
        room: MakeRoom,
        done: Sender<Landed>,
    ) -> Result<bool, String> {
        if !self.takes_tracked_writes() {
            return Err("cold-cache tracked writes stopped after a failed write".to_string());
        }
        if !self.wait_block_room(deadline)? {
            self.shared
                .stats
                .queue_drops
                .fetch_add(1, Ordering::Relaxed);
            return Ok(false);
        }
        let captured = self.capture_block(pool, block, key, fingerprint, tokens)?;
        self.send_before(
            WriteJob::Tracked(Box::new(TrackedBlock {
                block: captured,
                room,
                done,
            })),
            deadline,
        )
    }

    /// Wait until the block lane has a free slot or `deadline` passes.
    fn wait_block_room(&self, deadline: Instant) -> Result<bool, String> {
        if self.shared.stopped.load(Ordering::Acquire) {
            return Err("cold-cache writer stopped".to_string());
        }
        if self.has_block_room() {
            return Ok(true);
        }
        loop {
            let seen = self.shared.slot_epochs();
            if self.shared.stopped.load(Ordering::Acquire) {
                return Err("cold-cache writer stopped".to_string());
            }
            if self.has_block_room() {
                return Ok(true);
            }
            if !self.shared.wait_staging_freed_since(seen, deadline) {
                return Ok(false);
            }
        }
    }

    /// The writer takes tracked writes: it is not closed, and none failed
    /// for anything but room.
    pub fn takes_tracked_writes(&self) -> bool {
        !self.shared.stopped.load(Ordering::Acquire)
            && !self.shared.tracked_failed.load(Ordering::Acquire)
    }

    /// The free bytes of the volume above the writer's reserve, as a write
    /// that makes room would find them now; `None` when the volume cannot
    /// be measured.
    pub fn room_above_reserve(&self) -> Option<u64> {
        let (_, available) = self.shared.space().ok()?;
        Some(available.saturating_sub(self.shared.reserve_bytes))
    }

    /// Takes the least recently used objects until the index fits the quota
    /// (Splash `Cache::fitDiskLimit` at adoption: a lower limit than the
    /// earlier process had takes the oldest copies). Returns how many went.
    pub fn fit_quota(&self) -> usize {
        let Ok(mut index) = self.shared.index.lock() else {
            return 0;
        };
        let mut unclearable = held_keys(&self.shared);
        let mut unclearable_segs = HashSet::new();
        let mut evicted = 0;
        while index.total_bytes > self.shared.quota_bytes {
            match clear_oldest_victim(
                &self.shared,
                &mut index,
                &mut unclearable,
                &mut unclearable_segs,
                None,
            ) {
                Some(true) => evicted += 1,
                Some(false) => {}
                None => break,
            }
        }
        evicted
    }

    /// Whether the block lane has a free slot right now.
    pub fn has_block_room(&self) -> bool {
        self.shared.queued_blocks.load(Ordering::Acquire) < self.shared.queue_depth
    }

    /// Snapshot one pinned full block into owned host bytes.
    fn capture_block(
        &self,
        pool: &LayerKVPool,
        block: &Arc<PhysicalBlock>,
        key: ColdCacheKey,
        fingerprint: ColdCacheFingerprint,
        tokens: &[u32],
    ) -> Result<ColdCacheBlock, String> {
        if tokens.len() != pool.block_size() as usize {
            return Err("cold cache captures full blocks only".to_string());
        }
        #[cfg(test)]
        self.shared.capture_reads.fetch_add(1, Ordering::Relaxed);

        // Logical pin prevents allocator eviction/reuse during the snapshot.
        block.incref();
        let captured: Result<ColdCacheBlock, String> = (|| {
            // Capture every layer before admission. On failure the `decref`
            // below still runs; no partial snapshot can reach the writer.
            let layers: Vec<ColdLayerBlock> = pool
                .read_block_all_layers(block.block_id)?
                .into_iter()
                .map(|(keys, values)| ColdLayerBlock { keys, values })
                .collect();
            let first = layers
                .first()
                .ok_or_else(|| "cannot persist a pool with zero layers".to_string())?;
            let layout = ColdCacheLayout {
                block_size: pool.block_size(),
                num_layers: pool.num_layers() as u32,
                num_kv_heads: pool.config().num_kv_heads,
                head_size: pool.config().head_size,
                cache_dtype: format!("{:?}", pool.cache_dtype()),
                key_bytes_per_layer: first.keys.len(),
                value_bytes_per_layer: first.values.len(),
            };
            Ok(ColdCacheBlock {
                key,
                fingerprint,
                tokens: tokens.to_vec(),
                layout,
                layers,
            })
        })();
        let _ = block.decref();
        let captured = captured?;
        captured.validate()?;
        Ok(captured)
    }

    /// Offer `job` to the bounded writer queue, retrying until a slot frees or
    /// `deadline` passes.
    ///
    /// `deadline <= now` degenerates to exactly one `try_send`, which is the
    /// historical non-blocking contract of [`Self::enqueue`] /
    /// [`Self::enqueue_sidecar`] — the retry loop below cannot sleep, because
    /// the deadline check runs before the sleep. That degeneracy is what lets
    /// this be the single admission implementation for every caller.
    ///
    /// `Ok(true)` accepted, `Ok(false)` refused within the deadline (the
    /// caller decides whether that is a `queue_drops`), `Err` writer gone.
    fn send_before(&self, job: WriteJob, deadline: Instant) -> Result<bool, String> {
        let mut job = match self
            .try_send_block_lane_detailed(job)
            .map_err(|refused| *refused)
        {
            Ok(()) => {
                self.shared.stats.enqueued.fetch_add(1, Ordering::Relaxed);
                return Ok(true);
            }
            Err(BlockLaneSendErr::Disconnected(_)) => {
                return Err("cold-cache writer stopped".to_string());
            }
            Err(
                BlockLaneSendErr::StagingFull(returned) | BlockLaneSendErr::ChannelFull(returned),
            ) => {
                if deadline.saturating_duration_since(Instant::now()).is_zero() {
                    self.shared
                        .stats
                        .queue_drops
                        .fetch_add(1, Ordering::Relaxed);
                    return Ok(false);
                }
                returned
            }
        };
        loop {
            let seen = self.shared.slot_epochs();
            match self
                .try_send_block_lane_detailed(job)
                .map_err(|refused| *refused)
            {
                Ok(()) => {
                    self.shared.stats.enqueued.fetch_add(1, Ordering::Relaxed);
                    return Ok(true);
                }
                Err(BlockLaneSendErr::Disconnected(_)) => {
                    return Err("cold-cache writer stopped".to_string());
                }
                Err(BlockLaneSendErr::StagingFull(returned)) => {
                    if !self.shared.wait_staging_freed_since(seen, deadline) {
                        self.shared
                            .stats
                            .queue_drops
                            .fetch_add(1, Ordering::Relaxed);
                        return Ok(false);
                    }
                    job = returned;
                }
                Err(BlockLaneSendErr::ChannelFull(returned)) => {
                    if !self.shared.wait_channel_freed_since(seen, deadline) {
                        self.shared
                            .stats
                            .queue_drops
                            .fetch_add(1, Ordering::Relaxed);
                        return Ok(false);
                    }
                    job = returned;
                }
            }
        }
    }

    /// One `try_send` onto the block lane, enforcing the staging cap on data
    /// jobs and distinguishing staging-cap fullness from channel fullness so
    /// each caller sleeps on the exact epoch that unblocks it.
    fn try_send_block_lane_detailed(&self, job: WriteJob) -> Result<(), Box<BlockLaneSendErr>> {
        if self.shared.stopped.load(Ordering::Acquire) {
            return Err(Box::new(BlockLaneSendErr::Disconnected(job)));
        }
        let is_data_job = is_block_lane_data_job(&job);
        if is_data_job {
            let mut cur = self.shared.queued_blocks.load(Ordering::Acquire);
            loop {
                if cur >= self.shared.queue_depth {
                    return Err(Box::new(BlockLaneSendErr::StagingFull(job)));
                }
                match self.shared.queued_blocks.compare_exchange_weak(
                    cur,
                    cur + 1,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => break,
                    Err(actual) => cur = actual,
                }
            }
        }
        match self.sender.try_send(job) {
            Ok(()) => {
                let _ = self.wake.try_send(());
                Ok(())
            }
            Err(TrySendError::Full(returned)) => {
                if is_data_job {
                    self.shared.queued_blocks.fetch_sub(1, Ordering::AcqRel);
                    // Wake any data producer waiting on `staging` cap; does
                    // NOT advance `channel`, so neither this caller nor any
                    // `drain()` waiting on `channel` can busy-spin.
                    self.shared.notify_staging_freed();
                }
                Err(Box::new(BlockLaneSendErr::ChannelFull(returned)))
            }
            Err(TrySendError::Disconnected(returned)) => {
                if is_data_job {
                    self.shared.queued_blocks.fetch_sub(1, Ordering::AcqRel);
                    self.shared.notify_staging_freed();
                }
                Err(Box::new(BlockLaneSendErr::Disconnected(returned)))
            }
        }
    }

    #[cfg(test)]
    fn try_send_block_lane(&self, job: WriteJob) -> Result<(), Box<TrySendError<WriteJob>>> {
        self.try_send_block_lane_detailed(job).map_err(|err| {
            Box::new(match *err {
                BlockLaneSendErr::StagingFull(job) | BlockLaneSendErr::ChannelFull(job) => {
                    TrySendError::Full(job)
                }
                BlockLaneSendErr::Disconnected(job) => TrySendError::Disconnected(job),
            })
        })
    }

    /// Offer one state write to the state lane (one slot: the tier has one
    /// staging buffer, Splash `QwenStateStorage::staging_`). The writer takes
    /// it before any queued block job, persists it in Splash `stateSpans`
    /// order, and sends [`Landed::State`] with the payload back on `done`.
    /// `Busy`: a state write is still queued; `Gone`: the writer stopped.
    pub fn enqueue_state(
        &self,
        object: ColdStateObject,
        room: MakeRoom,
        done: Sender<Landed>,
    ) -> Result<(), EnqueueRefused<Box<ColdStateObject>>> {
        if !self.takes_tracked_writes() {
            return Err(EnqueueRefused::Gone(Box::new(object)));
        }
        let object = Box::new(object);
        match self
            .state_sender
            .try_send(StateJob::Write { object, room, done })
        {
            Ok(()) => {
                self.shared.stats.enqueued.fetch_add(1, Ordering::Relaxed);
                let _ = self.wake.try_send(());
                Ok(())
            }
            Err(TrySendError::Full(StateJob::Write { object, .. })) => {
                Err(EnqueueRefused::Busy(object))
            }
            Err(TrySendError::Disconnected(StateJob::Write { object, .. })) => {
                Err(EnqueueRefused::Gone(object))
            }
            Err(
                TrySendError::Full(StateJob::Relabel { .. })
                | TrySendError::Disconnected(StateJob::Relabel { .. }),
            ) => unreachable!(),
        }
    }

    /// Offer an off-thread state relabel to the state lane. The writer
    /// validates the existing persisted object for `relabel.key`, streams its
    /// payload into a temp file with the updated `ColdStateLabel`, and commits
    /// atomically under `room` without blocking the caller thread or borrowing
    /// a host staging buffer. While in flight — and on any refusal or failure
    /// — the old committed file stays intact and readable until the atomic
    /// commit rename succeeds (or until a corrupt source is pruned).
    pub fn enqueue_state_relabel(
        &self,
        relabel: ColdStateRelabel,
        room: MakeRoom,
        done: Sender<StateRelabelLanded>,
    ) -> Result<(), EnqueueRefused<Box<ColdStateRelabel>>> {
        if !self.takes_tracked_writes() {
            return Err(EnqueueRefused::Gone(Box::new(relabel)));
        }
        let relabel = Box::new(relabel);
        match self.state_sender.try_send(StateJob::Relabel {
            relabel,
            room,
            done,
        }) {
            Ok(()) => {
                self.shared.stats.enqueued.fetch_add(1, Ordering::Relaxed);
                let _ = self.wake.try_send(());
                Ok(())
            }
            Err(TrySendError::Full(StateJob::Relabel { relabel, .. })) => {
                Err(EnqueueRefused::Busy(relabel))
            }
            Err(TrySendError::Disconnected(StateJob::Relabel { relabel, .. })) => {
                Err(EnqueueRefused::Gone(relabel))
            }
            Err(
                TrySendError::Full(StateJob::Write { .. })
                | TrySendError::Disconnected(StateJob::Write { .. }),
            ) => unreachable!(),
        }
    }

    /// Test-only: park the background writer thread until the returned guard
    /// drops, without writing any file or altering cache quota/stats.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn pause_writer_for_test(&self) -> Result<WriterPauseGuard, String> {
        let (entered_tx, entered_rx) = mpsc::sync_channel::<()>(1);
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut job = WriteJob::PauseForTest {
            entered: entered_tx,
            release: release_rx,
        };
        loop {
            let seen = self.shared.slot_epochs();
            match self
                .try_send_block_lane_detailed(job)
                .map_err(|refused| *refused)
            {
                Ok(()) => break,
                Err(BlockLaneSendErr::Disconnected(_)) => {
                    return Err("cold-cache writer stopped".to_string());
                }
                Err(
                    BlockLaneSendErr::StagingFull(returned)
                    | BlockLaneSendErr::ChannelFull(returned),
                ) => {
                    if !self.shared.wait_channel_freed_since(seen, deadline) {
                        return Err("timed out enqueuing writer pause".to_string());
                    }
                    job = returned;
                }
            }
        }
        entered_rx
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .map_err(|_| "cold-cache writer did not enter pause".to_string())?;
        Ok(WriterPauseGuard {
            _release: release_tx,
        })
    }

    /// Install (or clear) the call the writer makes after every tracked job
    /// lands, so a sleeping model thread learns about progress.
    pub fn set_landing_wake(&self, wake: Option<Arc<dyn Fn() + Send + Sync>>) {
        if let Ok(mut slot) = self.shared.landing_wake.lock() {
            *slot = wake;
        }
    }

    /// Keeps `guard` alive until the writer thread returns, however long the
    /// write it is in takes after [`Self::close`].
    pub fn hold_until_writer_exits(&self, guard: Box<dyn Send>) {
        if let Ok(mut slot) = self.shared.keep.lock() {
            *slot = Some(guard);
        }
        // If the writer already exited and drained `keep`, drop `guard` now so
        // it never outlives `close()` on a closed manager.
        let (lock, _) = &self.shared.writer_exited;
        if *lock.lock().unwrap_or_else(|e| e.into_inner()) {
            let kept = self
                .shared
                .keep
                .lock()
                .ok()
                .and_then(|mut slot| slot.take());
            drop(kept);
        }
    }

    /// The DFlash2 state objects evictions cleared since the last call
    /// (Splash `Cache::freeDiskSpace` evicts the state with its copy).
    pub fn take_evicted(&self) -> Vec<ColdCacheKey> {
        self.shared
            .evicted
            .lock()
            .map(|mut evicted| std::mem::take(&mut *evicted))
            .unwrap_or_default()
    }

    /// Drain for at most `timeout`, then stop the writer: every later
    /// admission is refused as gone, and jobs still queued land as failed.
    /// Returns the drain's verdict.
    pub fn close(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let flushed = self.drain(timeout);
        self.shared.stopped.store(true, Ordering::Release);
        self.shared.notify_all_slot_waiters();
        let _ = self.wake.try_send(());
        let remaining = deadline.saturating_duration_since(Instant::now());
        if !remaining.is_zero() {
            let (lock, cvar) = &self.shared.writer_exited;
            let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            let _ = cvar.wait_timeout_while(guard, remaining, |exited| !*exited);
        }
        flushed
    }

    /// Keep `keys`' objects from every room or quota eviction until the
    /// returned hold drops (Splash keeps a restore's extent while it is in
    /// flight). [`Self::remove`] still clears a held object.
    pub fn hold_keys(&self, keys: Vec<ColdCacheKey>) -> ColdKeyHold {
        let mut held = self
            .shared
            .held
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for key in &keys {
            *held.entry(*key).or_insert(0) += 1;
        }
        drop(held);
        ColdKeyHold {
            shared: Arc::clone(&self.shared),
            keys,
        }
    }

    /// Whether any active [`ColdKeyHold`] currently pins `key`'s object.
    pub fn is_held(&self, key: &ColdCacheKey) -> bool {
        self.shared
            .held
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .contains_key(key)
    }

    /// Test-only: a hold keeps `key`'s object.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn is_held_for_test(&self, key: &ColdCacheKey) -> bool {
        self.is_held(key)
    }

    /// Test-only: replace filesystem space probes so reserve-headroom drops between
    /// staging and writer execution are deterministic under test.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn set_space_override_for_test(&self, hook: Option<SpaceOverrideHook>) {
        if let Ok(mut slot) = self.shared.space_override.lock() {
            *slot = hook;
        }
    }

    /// Test-only: override directory `fsync` after commit rename so tests can
    /// drive post-rename `sync_dir` failures deterministically.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn set_dir_sync_override_for_test(&self, hook: Option<DirSyncOverrideHook>) {
        if let Ok(mut slot) = self.shared.dir_sync_override.lock() {
            *slot = hook;
        }
    }

    /// Test-only: inspect the current on-disk `FileIdentity` of `(key, group)`.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn file_identity_for_test(
        &self,
        key: &ColdCacheKey,
        group: ColdGroup,
    ) -> Option<FileIdentity> {
        let name = object_file_name(key, group);
        self.shared.root.stat_identity(&name).map(|(id, _)| id)
    }

    /// Test-only: invoke `hook` on the writer thread during an in-flight
    /// state relabel immediately after the source file has been opened (and its
    /// `FileIdentity` recorded) and before header/checksum validation finishes.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn set_relabel_after_open_hook_for_test(&self, hook: Option<Box<dyn Fn() + Send>>) {
        if let Ok(mut slot) = self.shared.relabel_after_open_hook.lock() {
            *slot = hook;
        }
    }

    /// Test-only: invoke `hook` on the writer thread during an in-flight
    /// state relabel after the source has been opened and copied to the temp
    /// file, right before acquiring `index.lock()` for commit verification and
    /// rename.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn set_relabel_before_commit_hook_for_test(&self, hook: Option<Box<dyn Fn() + Send>>) {
        if let Ok(mut slot) = self.shared.relabel_before_commit_hook.lock() {
            *slot = hook;
        }
    }

    /// Test-only: invoke `hook` inside `remove` / `clear_key` / `clear_segment`
    /// immediately after unlinking the on-disk file and before
    /// `index.remove_entry` runs (while `shared.index` is still held).
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn set_after_unlink_before_deindex_hook_for_test(
        &self,
        hook: Option<Box<dyn Fn() + Send>>,
    ) {
        if let Ok(mut slot) = self.shared.after_unlink_before_deindex_hook.lock() {
            *slot = hook;
        }
    }

    /// Drops `key`'s object from the index and the disk (Splash
    /// `StateCache::discardDisk` with its slot). False when it is not indexed
    /// or its name/tombstone could not be persisted within quota and reserve.
    pub fn remove(&self, key: &ColdCacheKey) -> bool {
        // Fast path ONLY for pure standalone per-object files with NO surviving
        // `.coldseg` physical copies anywhere on disk. Any segmented entry OR
        // standalone file shadowing an older `.coldseg` copy MUST serialize
        // under `seg_append_mu` so concurrent segment appends/tombstones cannot
        // race and older segment copies can never resurrect across restarts.
        {
            let Ok(mut index) = self.shared.index.lock() else {
                return false;
            };
            let Some((name, is_standalone)) = index
                .entries
                .get(key)
                .map(|entry| (entry.file_name.clone(), entry.segment.is_none()))
            else {
                return false;
            };
            if is_standalone && !index.segments.has_any_data_seg(key) {
                let cleared = match self.shared.root.stat_identity(&name) {
                    Some((_, kind)) => clear_entry(&self.shared.root, &name, kind),
                    None => entry_gone(self.shared.root.unlink(&name)),
                };
                if !cleared {
                    return false;
                }
                #[cfg(any(test, feature = "test-hooks"))]
                self.shared.run_after_unlink_before_deindex_hook();
                if let Some(entry) = index.remove_entry(key) {
                    index.total_bytes = index.total_bytes.saturating_sub(entry.size);
                }
                return true;
            }
        }

        // Shared, busy, externally-locked, stale-grown, or predecessor-shadowing
        // entries serialize under `seg_append_mu`.
        // Canonical lock order: `seg_append_mu -> index -> held`.
        let Ok(_append_guard) = self.shared.seg_append_mu.lock() else {
            return false;
        };
        let seg_target_bytes = match self.shared.storage_mode {
            ColdStorageMode::Segmented { segment_bytes } => segment_bytes,
            ColdStorageMode::PerObject => DEFAULT_SEGMENT_BYTES,
        };

        enum RemoveDecision {
            Done(bool),
            NeedTombstone {
                old_ts: u128,
                try_active_append: bool,
            },
        }

        let inspect_or_resolve = |index: &mut CacheIndex,
                                  allow_missing_if_no_data_seg: bool,
                                  fallback_ts: u128|
         -> RemoveDecision {
            let entry_info = index
                .entries
                .get(key)
                .map(|e| (e.file_name.clone(), e.segment, e.last_access));

            // 1. No surviving `.coldseg` holds any physical copy of `key`.
            if !index.segments.has_any_data_seg(key) {
                return match entry_info {
                    None => RemoveDecision::Done(allow_missing_if_no_data_seg),
                    Some((name, None, _)) => {
                        let cleared = match self.shared.root.stat_identity(&name) {
                            Some((_, kind)) => clear_entry(&self.shared.root, &name, kind),
                            None => entry_gone(self.shared.root.unlink(&name)),
                        };
                        if !cleared {
                            return RemoveDecision::Done(false);
                        }
                        #[cfg(any(test, feature = "test-hooks"))]
                        self.shared.run_after_unlink_before_deindex_hook();
                        if let Some(entry) = index.remove_entry(key) {
                            index.total_bytes = index.total_bytes.saturating_sub(entry.size);
                        }
                        RemoveDecision::Done(true)
                    }
                    Some((_, Some(_), _)) => {
                        index.remove_entry(key);
                        RemoveDecision::Done(true)
                    }
                };
            }

            // 2. If `key` was absent even before any quota eviction, nothing to remove.
            let old_ts = match entry_info {
                Some((_, _, ts)) => ts,
                None if !allow_missing_if_no_data_seg => return RemoveDecision::Done(false),
                None => fallback_ts,
            };

            // 3. Direct-unlink fast path (serialized under `seg_append_mu`):
            //    ONLY when `key` is the sole live key in `loc.seg_id`, no other
            //    surviving segment carries an older physical copy of `key`,
            //    `loc.seg_id` has no live tombstone deps and is not busy, AND
            //    `try_unlink_verified_segment` confirms lock + canonical inode +
            //    no appended tail records + on-disk unlink!
            if let Some((_, Some(loc), _)) = entry_info {
                let can_unlink_structurally = index
                    .segments
                    .tombstone_deps_for_key(key, loc.seg_id)
                    .is_empty()
                    && index.segments.segments.get(&loc.seg_id).is_some_and(|seg| {
                        seg.live_keys.len() == 1
                            && seg.live_keys.contains(key)
                            && !index.segments.is_busy_active(loc.seg_id)
                            && !seg.has_live_tombstone_deps(&index.segments.segments)
                    });
                if can_unlink_structurally
                    && index
                        .segments
                        .segments
                        .get_mut(&loc.seg_id)
                        .is_some_and(|seg| {
                            try_unlink_verified_segment(Some(&self.shared), &self.shared.root, seg)
                        })
                {
                    #[cfg(any(test, feature = "test-hooks"))]
                    self.shared.run_after_unlink_before_deindex_hook();
                    index.remove_entry(key);
                    if let Some(removed_seg) = index.segments.segments.remove(&loc.seg_id) {
                        if index.segments.active_seg_id == Some(loc.seg_id) {
                            index.segments.active_seg_id = None;
                        }
                        index.segments.on_segment_removed(loc.seg_id);
                        index.total_bytes =
                            index.total_bytes.saturating_sub(removed_seg.write_cursor);
                    }
                    let reclaimed = index.segments.reap_dead_segments(|seg| {
                        try_unlink_verified_segment(Some(&self.shared), &self.shared.root, seg)
                    });
                    index.total_bytes = index.total_bytes.saturating_sub(reclaimed);
                    return RemoveDecision::Done(true);
                }
            }

            // 4. Check whether the current active segment can fit a 16 KiB
            //    tombstone append (and is still intact on disk).
            let try_active_append = if let Some(aid) = index.segments.active_seg_id {
                let target = index.segments.segments.get(&aid).and_then(|seg| {
                    if !seg.sealed
                        && seg
                            .write_cursor
                            .saturating_add(segment::TOMBSTONE_SLOT_BYTES)
                            <= seg_target_bytes
                    {
                        Some((seg.file_name.clone(), Arc::clone(&seg.file)))
                    } else {
                        None
                    }
                });
                match target {
                    Some((file_name, file))
                        if active_segment_is_intact(&self.shared, &file_name, &file) =>
                    {
                        true
                    }
                    Some(_) => {
                        abandon_unlinked_active_segment(index, aid);
                        false
                    }
                    None => false,
                }
            } else {
                false
            };

            RemoveDecision::NeedTombstone {
                old_ts,
                try_active_append,
            }
        };

        let (mut old_ts, mut try_active_append) = {
            let Ok(mut index) = self.shared.index.lock() else {
                return false;
            };
            match inspect_or_resolve(&mut index, false, 0) {
                RemoveDecision::Done(res) => return res,
                RemoveDecision::NeedTombstone {
                    old_ts,
                    try_active_append,
                } => (old_ts, try_active_append),
            }
        };

        // Phase A: If an active-segment 16 KiB tombstone append is feasible,
        // admit 16 KiB against quota & reserve BEFORE writing, then re-verify
        // under `index` lock and pin `active_seg_busy` via `ActiveSegBusyGuard`
        // so no concurrent path can reap/evict the segment while I/O runs.
        let mut active_append_target = None;
        if try_active_append {
            if evict_for_write_for(&self.shared, None, segment::TOMBSTONE_SLOT_BYTES).is_err() {
                return false;
            }
            let Ok(mut index) = self.shared.index.lock() else {
                return false;
            };
            match inspect_or_resolve(&mut index, true, old_ts) {
                RemoveDecision::Done(res) => return res,
                RemoveDecision::NeedTombstone {
                    old_ts: updated_ts,
                    try_active_append: still_active,
                } => {
                    old_ts = old_ts.max(updated_ts);
                    try_active_append = still_active;
                }
            }
            if try_active_append
                && let Some(aid) = index.segments.active_seg_id
                && let Some((file, cursor)) = index
                    .segments
                    .segments
                    .get(&aid)
                    .filter(|seg| {
                        !seg.sealed
                            && seg
                                .write_cursor
                                .saturating_add(segment::TOMBSTONE_SLOT_BYTES)
                                <= seg_target_bytes
                    })
                    .map(|seg| (Arc::clone(&seg.file), seg.write_cursor))
            {
                let busy_guard = ActiveSegBusyGuard::new(&self.shared, &mut index);
                active_append_target = Some((aid, file, cursor, busy_guard));
            }
        }

        // Finalize in-memory index removal (standalone OR segmented) and reap
        // any dead segments once the durable tombstone is on disk & accounted.
        let finalize_removed_key = |index: &mut CacheIndex| -> bool {
            let mut removed_ok = true;
            let current_entry = index
                .entries
                .get(key)
                .map(|e| (e.file_name.clone(), e.segment, e.size));
            match current_entry {
                Some((name, None, size)) => {
                    let cleared = match self.shared.root.stat_identity(&name) {
                        Some((_, kind)) => clear_entry(&self.shared.root, &name, kind),
                        None => entry_gone(self.shared.root.unlink(&name)),
                    };
                    if cleared {
                        #[cfg(any(test, feature = "test-hooks"))]
                        self.shared.run_after_unlink_before_deindex_hook();
                        index.remove_entry(key);
                        index.total_bytes = index.total_bytes.saturating_sub(size);
                    } else {
                        removed_ok = false;
                    }
                }
                Some((_, Some(cur_loc), _)) => {
                    #[cfg(any(test, feature = "test-hooks"))]
                    self.shared.run_after_unlink_before_deindex_hook();
                    index.remove_entry(key);
                    if let Some(seg) = index.segments.segments.get_mut(&cur_loc.seg_id) {
                        seg.live_keys.remove(key);
                    }
                }
                None => {}
            }
            let reclaimed = index.segments.reap_dead_segments(|seg| {
                try_unlink_verified_segment(Some(&self.shared), &self.shared.root, seg)
            });
            index.total_bytes = index.total_bytes.saturating_sub(reclaimed);
            removed_ok
        };

        if let Some((aid, seg_file, start_cursor, busy_guard)) = active_append_target {
            let deleted_at = now_tick().max(old_ts.saturating_add(1));
            let Ok(tomb_buf) = segment::encode_tombstone_aligned(*key, deleted_at) else {
                drop(busy_guard);
                return false;
            };
            #[cfg(test)]
            if let Ok(hook) = self.shared.remove_tombstone_io_hook.lock()
                && let Some(hook) = hook.as_ref()
            {
                hook();
            }
            aligned_io::preallocate_segment_range(
                &seg_file,
                start_cursor,
                segment::TOMBSTONE_SLOT_BYTES,
            );
            if aligned_io::pwrite_all(&seg_file, start_cursor, tomb_buf.as_slice()).is_err()
                || sync_payload(&seg_file).is_err()
            {
                let _ = seg_file.set_len(start_cursor);
                drop(seg_file);
                if let Ok(mut index) = self.shared.index.lock() {
                    busy_guard.clear_with_index(&mut index);
                    if let Some(seg) = index.segments.segments.get_mut(&aid) {
                        seg.seal();
                    }
                    if index.segments.active_seg_id == Some(aid) {
                        index.segments.active_seg_id = None;
                    }
                    let reclaimed = index.segments.reap_dead_segments(|seg| {
                        try_unlink_verified_segment(Some(&self.shared), &self.shared.root, seg)
                    });
                    index.total_bytes = index.total_bytes.saturating_sub(reclaimed);
                }
                return false;
            }
            aligned_io::fadvise_dontneed(&seg_file, start_cursor, segment::TOMBSTONE_SLOT_BYTES);
            let Ok(mut index) = self.shared.index.lock() else {
                return false;
            };
            busy_guard.clear_with_index(&mut index);
            let new_cursor = start_cursor.saturating_add(segment::TOMBSTONE_SLOT_BYTES);
            // Pin this tombstone segment ONLY to surviving segments that
            // actually hold an on-disk data record for `key`.
            let dep_seg_ids = index.segments.tombstone_deps_for_key(key, aid);
            if let Some(seg) = index.segments.segments.get_mut(&aid) {
                seg.write_cursor = new_cursor;
                if deleted_at > seg.max_last_access {
                    seg.max_last_access = deleted_at;
                }
                for dep in dep_seg_ids {
                    seg.tombstone_deps.insert(dep);
                }
                seg.record_tombstone(*key, deleted_at);
                if new_cursor >= seg_target_bytes {
                    seg.seal();
                }
            }
            if new_cursor >= seg_target_bytes && index.segments.active_seg_id == Some(aid) {
                index.segments.active_seg_id = None;
            }
            index.total_bytes = index
                .total_bytes
                .saturating_add(segment::TOMBSTONE_SLOT_BYTES);
            return finalize_removed_key(&mut index);
        }

        // Phase B: No active segment with room — admit a new 32 KiB tombstone
        // segment (Page 0 + 16 KiB tombstone) against quota & reserve BEFORE
        // staging or sealing.
        let needed = segment::SEGMENT_HEADER_BYTES.saturating_add(segment::TOMBSTONE_SLOT_BYTES);
        if evict_for_write_for(&self.shared, None, needed).is_err() {
            return false;
        }
        {
            let Ok(mut index) = self.shared.index.lock() else {
                return false;
            };
            match inspect_or_resolve(&mut index, true, old_ts) {
                RemoveDecision::Done(res) => return res,
                RemoveDecision::NeedTombstone {
                    old_ts: updated_ts, ..
                } => {
                    old_ts = old_ts.max(updated_ts);
                }
            }
            if let Some(old_id) = index.segments.active_seg_id.take()
                && let Some(old_seg) = index.segments.segments.get_mut(&old_id)
            {
                old_seg.seal();
            }
        }

        let deleted_at = now_tick().max(old_ts.saturating_add(1));
        let Ok(tomb_buf) = segment::encode_tombstone_aligned(*key, deleted_at) else {
            return false;
        };
        let slices = [tomb_buf.as_slice()];
        let Ok((new_seg_id, file_name, file, created_ns, holds_lock)) = stage_and_publish_segment(
            &self.shared,
            needed,
            &slices,
            segment::TOMBSTONE_SLOT_BYTES,
            false,
        ) else {
            return false;
        };
        let Ok(mut index) = self.shared.index.lock() else {
            if holds_lock {
                aligned_io::unlock_segment(&file);
            }
            return false;
        };
        let dep_seg_ids: HashSet<u64> = index
            .segments
            .tombstone_deps_for_key(key, new_seg_id)
            .into_iter()
            .collect();
        // In `PerObject` mode or after `close()`, seal the tombstone segment
        // immediately so it never stays locked as an unused active writer segment.
        let sealed = needed >= seg_target_bytes
            || matches!(self.shared.storage_mode, ColdStorageMode::PerObject)
            || self.shared.stopped.load(Ordering::Acquire);
        if sealed && holds_lock {
            aligned_io::unlock_segment(&file);
        }
        index.segments.segments.insert(
            new_seg_id,
            segment::SegmentMeta {
                id: new_seg_id,
                file_name,
                file: Arc::new(file),
                write_cursor: needed,
                sealed,
                holds_lock: holds_lock && !sealed,
                max_last_access: created_ns.max(deleted_at),
                live_keys: HashSet::new(),
                tombstone_deps: dep_seg_ids,
                tombstone_ts: HashMap::from([(*key, deleted_at)]),
                duplicate_data_keys: HashSet::new(),
            },
        );
        if !sealed {
            index.segments.active_seg_id = Some(new_seg_id);
        }
        index.total_bytes = index.total_bytes.saturating_add(needed);
        finalize_removed_key(&mut index)
    }

    /// Drops `key`'s object from disk and the index ONLY when the canonical
    /// path is still occupied by a regular file carrying `expected`.
    ///
    /// - If `key` is no longer indexed or the path now holds a different
    ///   `FileIdentity` (a concurrent replacement) or non-regular entry, leaves
    ///   disk and index untouched and returns
    ///   [`RemoveIdentityOutcome::AlreadyGoneOrReplaced`].
    /// - If `stat` confirms `ErrorKind::NotFound`, de-indexes `key` and returns
    ///   [`RemoveIdentityOutcome::AlreadyGoneOrReplaced`].
    /// - If `stat` or `unlink` hits a transient OS error (e.g.
    ///   `PermissionDenied`, `EIO`, `EBUSY`), preserves both file and index and
    ///   returns [`RemoveIdentityOutcome::Failed`] so the caller can retry.
    pub fn remove_if_identity(
        &self,
        key: &ColdCacheKey,
        expected: FileIdentity,
    ) -> RemoveIdentityOutcome {
        let Ok(mut index) = self.shared.index.lock() else {
            return RemoveIdentityOutcome::Failed;
        };
        let Some(name) = index.entries.get(key).map(|entry| entry.file_name.clone()) else {
            return RemoveIdentityOutcome::AlreadyGoneOrReplaced;
        };
        match self.shared.root.stat_identity_result(&name) {
            Ok((cur, EntryKind::Regular)) if cur == expected => {
                if entry_gone(self.shared.root.unlink(&name)) {
                    if let Some(entry) = index.remove_entry(key) {
                        index.total_bytes = index.total_bytes.saturating_sub(entry.size);
                    }
                    RemoveIdentityOutcome::Removed
                } else {
                    RemoveIdentityOutcome::Failed
                }
            }
            Ok(_) => RemoveIdentityOutcome::AlreadyGoneOrReplaced,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                if let Some(entry) = index.remove_entry(key) {
                    index.total_bytes = index.total_bytes.saturating_sub(entry.size);
                }
                RemoveIdentityOutcome::AlreadyGoneOrReplaced
            }
            Err(_) => RemoveIdentityOutcome::Failed,
        }
    }

    /// Bytes the index charges right now (every group, landed objects only).
    pub fn total_bytes(&self) -> u64 {
        self.shared
            .index
            .lock()
            .map(|index| index.total_bytes)
            .unwrap_or(0)
    }

    /// Keys of every indexed object in `group`.
    pub fn keys_in(&self, group: ColdGroup) -> Vec<ColdCacheKey> {
        self.shared
            .index
            .lock()
            .map(|index| {
                index
                    .entries
                    .iter()
                    .filter(|(_, entry)| entry.group == group)
                    .map(|(key, _)| *key)
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Read the state object for `key` straight into `into`, which must be
    /// exactly `expected`'s payload. A sound object whose spans, geometry,
    /// boundary or block extra keys differ from `expected` and `extra_keys`
    /// is a miss that stays on disk (Splash
    /// `QwenStateStorage::adopt`: the payload must be `cachedBytes`); a
    /// damaged one is a miss, a corruption, and is pruned. On `None` the
    /// contents of `into` are unspecified.
    pub fn load_state(
        &self,
        key: ColdCacheKey,
        fingerprint: ColdCacheFingerprint,
        expected: &ColdStateLayout,
        extra_keys: &[Vec<u64>],
        into: &mut [u8],
    ) -> Option<ColdStateLabel> {
        if expected.validate().is_err() || expected.payload_bytes() != Some(into.len() as u64) {
            self.shared.stats.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let cap = state_header_bound(expected, extra_keys);
        self.load_object_with(key, ColdGroup::DFlash2State, true, |file| {
            let header_res = {
                #[cfg(test)]
                {
                    let mut reader = FaultingLoadReader {
                        inner: file,
                        shared: &self.shared,
                        stage: LoadFaultStage::Header,
                    };
                    read_state_header(&mut reader, key, fingerprint, cap)
                }
                #[cfg(not(test))]
                {
                    read_state_header(file, key, fingerprint, cap)
                }
            };
            let header = match header_res {
                Ok(header) => header,
                Err(StateHeaderError::Corrupt) => return ObjectRead::Corrupt,
                Err(StateHeaderError::Io) => return ObjectRead::Io,
            };
            if header.layout.boundary_tokens != expected.boundary_tokens
                || header.layout.geometry != expected.geometry
                || header.layout.spans != expected.spans
                || header.label.extra_keys != extra_keys
            {
                return ObjectRead::Mismatch;
            }
            let Some(payload) = header
                .layout
                .payload_bytes()
                .and_then(|bytes| usize::try_from(bytes).ok())
                .filter(|&bytes| bytes <= into.len())
            else {
                return ObjectRead::Corrupt;
            };
            let target = &mut into[..payload];
            let payload_res = {
                #[cfg(test)]
                {
                    let mut reader = FaultingLoadReader {
                        inner: file,
                        shared: &self.shared,
                        stage: LoadFaultStage::Payload,
                    };
                    reader.read_exact(target)
                }
                #[cfg(not(test))]
                {
                    file.read_exact(target)
                }
            };
            if let Err(err) = payload_res {
                return if err.kind() == std::io::ErrorKind::UnexpectedEof {
                    ObjectRead::Corrupt
                } else {
                    ObjectRead::Io
                };
            }
            let mut tail = [0u8; 1];
            loop {
                let tail_res = {
                    #[cfg(test)]
                    {
                        let mut reader = FaultingLoadReader {
                            inner: file,
                            shared: &self.shared,
                            stage: LoadFaultStage::Tail,
                        };
                        reader.read(&mut tail)
                    }
                    #[cfg(not(test))]
                    {
                        file.read(&mut tail)
                    }
                };
                match tail_res {
                    Ok(0) => break,
                    Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                    Ok(_) => return ObjectRead::Corrupt,
                    Err(_) => return ObjectRead::Io,
                }
            }
            let mut hasher = state_checksum_prefix(&header.layout, &header.label);
            hasher.update(&*target);
            if hex_encode(&hasher.finalize()) != header.checksum {
                return ObjectRead::Corrupt;
            }
            ObjectRead::Ok(header.label)
        })
    }

    /// The layout and label of the state object for `key`, from its header
    /// alone (no payload read, no checksum, recency untouched). The file's
    /// size must be exactly header + spans.
    pub fn state_label(
        &self,
        key: ColdCacheKey,
        fingerprint: ColdCacheFingerprint,
    ) -> Option<(ColdStateLayout, ColdStateLabel)> {
        self.load_object_with(key, ColdGroup::DFlash2State, false, |file| {
            let header_res = {
                #[cfg(test)]
                {
                    let mut reader = FaultingLoadReader {
                        inner: file,
                        shared: &self.shared,
                        stage: LoadFaultStage::Header,
                    };
                    read_state_header(&mut reader, key, fingerprint, STATE_LABEL_HEADER_CAP)
                }
                #[cfg(not(test))]
                {
                    read_state_header(file, key, fingerprint, STATE_LABEL_HEADER_CAP)
                }
            };
            let header = match header_res {
                Ok(header) => header,
                Err(StateHeaderError::Corrupt) => return ObjectRead::Corrupt,
                Err(StateHeaderError::Io) => return ObjectRead::Io,
            };
            let Some(expected) = header
                .layout
                .payload_bytes()
                .and_then(|payload| payload.checked_add(header.header_len))
            else {
                return ObjectRead::Corrupt;
            };
            let meta_res = {
                #[cfg(test)]
                let injected = self.shared.maybe_fail_load(LoadFaultStage::Metadata);
                #[cfg(not(test))]
                let injected: std::io::Result<()> = Ok(());
                injected.and_then(|()| file.metadata())
            };
            match meta_res {
                Ok(meta) if meta.len() == expected => ObjectRead::Ok((header.layout, header.label)),
                Ok(_) => ObjectRead::Corrupt,
                Err(_) => ObjectRead::Io,
            }
        })
    }

    /// Non-blocking enqueue. A saturated queue deliberately drops the cold
    /// write so host buffers cannot grow without bound.
    pub fn enqueue(&self, block: ColdCacheBlock) -> Result<bool, String> {
        block.validate()?;
        self.send_before(WriteJob::Block(block), Instant::now())
    }

    /// Non-blocking enqueue of a state sidecar, with the same bounded-queue
    /// drop policy as [`Self::enqueue`]. A dropped sidecar is not a
    /// correctness problem: without it the next restore simply reconciles the
    /// candidate prefix down past that boundary and recomputes.
    pub fn enqueue_sidecar(&self, sidecar: ColdSidecar) -> Result<bool, String> {
        self.enqueue_sidecar_before(sidecar, Instant::now())
    }

    /// [`Self::enqueue_sidecar`] with a bounded wait for a queue slot.
    ///
    /// Every hybrid family offers its sidecar MICROSECONDS after its K/V
    /// capture walk returns, and that walk stops precisely when the queue is
    /// saturated — so a non-blocking sidecar enqueue is offered to a queue the
    /// walk just filled, and loses. A dropped sidecar is worse than a dropped
    /// block: without it the whole restore reconciles down to nothing
    /// (`ColdRestore::miss()`), so the turn's entire persisted chain is
    /// unusable. Families therefore wait out the same walk budget here.
    pub fn enqueue_sidecar_before(
        &self,
        sidecar: ColdSidecar,
        deadline: Instant,
    ) -> Result<bool, String> {
        sidecar.validate()?;
        self.send_before(WriteJob::Sidecar(Box::new(sidecar)), deadline)
    }

    /// Block until every write accepted before this call has been committed
    /// (payload [`sync_payload`] + rename + directory fsync), or `timeout`
    /// elapses.
    ///
    /// "Committed" is exactly what [`sync_payload`] provides: the object
    /// survives process death and kernel panic, but NOT a sudden power loss,
    /// which can leave a renamed object whose payload extents never reached
    /// the drive. Such an object fails its payload checksum on the next read
    /// and is pruned as a miss.
    ///
    /// The WHOLE drain is bounded by `timeout`: a deadline is computed up front
    /// and bounds BOTH barrier admission and the ack wait. `std::sync::mpsc`'s
    /// `SyncSender` has no timed `send`, so a blocking `send` onto a full queue
    /// behind a stuck fsync could exceed the timeout or hang process exit;
    /// instead the barrier is admitted with `try_send` retried until a slot
    /// frees or the deadline passes, then the ack is awaited for the remaining
    /// time. FIFO ordering on the single-consumer writer guarantees the ack
    /// lands only after every earlier `Block`'s `persist_block` has returned,
    /// and the ack is `true` only when all of those blocks persisted — so
    /// `drain` returns `true` iff every `enqueue` that returned `Ok(true)`
    /// before this call is on disk. Returns `false` when the barrier cannot be
    /// admitted or acked within the deadline (a stuck fsync cannot hang exit)
    /// or when a covered block failed to persist, and `true` immediately when
    /// the writer is already gone (tier disabled/torn down: nothing to flush).
    /// Admit a single drain barrier onto the writer lane within `timeout`
    /// without blocking for its completion. Returns `Some(DrainBarrier)` once
    /// admitted (or immediately satisfied when the writer is already gone), or
    /// `None` if no channel slot freed before `timeout`.
    pub fn begin_drain(&self, timeout: Duration) -> Option<DrainBarrier> {
        let deadline = Instant::now() + timeout;
        let (tx, rx) = mpsc::sync_channel::<bool>(1);
        // Deadline-bounded admission: retry `try_send` (recovering the barrier
        // job on each `Full`) until a queue slot frees or the deadline passes.
        //
        // Deliberately NOT [`Self::send_before`], despite the identical shape.
        // A barrier is not a write: admitting one must not bump `enqueued`,
        // failing to admit one must not bump `queue_drops`, and a disconnected
        // writer means the drain is already satisfied (`true`) rather than an
        // error. Sharing the loop would have to thread all three differences
        // through as flags, which is more code than the loop.
        let mut job = match self
            .try_send_block_lane_detailed(WriteJob::Barrier(tx))
            .map_err(|refused| *refused)
        {
            Ok(()) => None,
            // Writer thread absent/stopped: no queued block can still be in
            // flight, so the drain is trivially satisfied.
            Err(BlockLaneSendErr::Disconnected(_)) => return Some(DrainBarrier { rx: None }),
            Err(
                BlockLaneSendErr::StagingFull(returned) | BlockLaneSendErr::ChannelFull(returned),
            ) => {
                if deadline.saturating_duration_since(Instant::now()).is_zero() {
                    return None;
                }
                Some(returned)
            }
        };
        while let Some(pending) = job.take() {
            let seen = self.shared.slot_epochs();
            match self
                .try_send_block_lane_detailed(pending)
                .map_err(|refused| *refused)
            {
                Ok(()) => break,
                Err(BlockLaneSendErr::Disconnected(_)) => return Some(DrainBarrier { rx: None }),
                Err(
                    BlockLaneSendErr::StagingFull(returned)
                    | BlockLaneSendErr::ChannelFull(returned),
                ) => {
                    if !self.shared.wait_channel_freed_since(seen, deadline) {
                        // Could not even admit the barrier within the timeout.
                        return None;
                    }
                    job = Some(returned);
                }
            }
        }
        Some(DrainBarrier { rx: Some(rx) })
    }

    pub fn drain(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let Some(barrier) = self.begin_drain(timeout) else {
            return false;
        };
        // Success only on an honest `true` ack within the remaining time; a
        // timeout or a persist-failure ack (`false`) is a failed drain.
        matches!(
            barrier.wait_timeout(deadline.saturating_duration_since(Instant::now())),
            Some(true)
        )
    }

    /// Load and validate a block, bounding the restore read by the manager's
    /// quota — no single persisted entry can exceed it, since the writer
    /// evicts to keep the whole index within quota. The geometry-aware restore
    /// path ([`Self::restore_block`]) instead passes a tighter, pool-derived
    /// cap via [`Self::load_bounded`]. See [`Self::load_bounded`] for the full
    /// failure/pruning contract.
    pub fn load(
        &self,
        key: ColdCacheKey,
        fingerprint: ColdCacheFingerprint,
    ) -> Option<ColdCacheBlock> {
        let block = self.load_bounded(key, fingerprint, self.shared.quota_bytes)?;
        // Decode-level hit: this API hands back the decoded block directly, so a
        // successful load IS the realized outcome here (unlike `restore_block`,
        // which counts only after its transactional publish commits).
        self.shared.stats.hits.fetch_add(1, Ordering::Relaxed);
        self.shared
            .stats
            .bytes_restored
            .fetch_add(block.encoded_len(), Ordering::Relaxed);
        Some(block)
    }

    /// Load and validate the sidecar for `key`, which must be a key derived
    /// in `expected.group`. The read is bounded by `expected`'s own geometry,
    /// and the decoded layout must equal `expected` exactly — a sidecar
    /// recorded under a different dtype, layer count, tensor count, or
    /// boundary is a miss, never a reinterpretation of its bytes.
    ///
    /// `None` covers absent, unreadable, malformed, over-sized, and
    /// mismatched sidecars alike. Callers reconcile DOWN on `None`: drop the
    /// candidate prefix back to the last boundary a sidecar does back
    /// (vLLM `kv_cache_coordinator.py`), never restore an attention-only
    /// prefix whose recurrent state is missing.
    ///
    /// No `hits`/`bytes_restored` bump: a sidecar is a precondition for reuse,
    /// not reuse itself, and realized reuse is counted once by
    /// [`Self::restore_block`] per KV block actually published.
    pub fn load_sidecar(
        &self,
        key: ColdCacheKey,
        fingerprint: ColdCacheFingerprint,
        expected: &ColdSidecarLayout,
    ) -> Option<ColdSidecar> {
        if expected.group == ColdGroup::Kv {
            return None;
        }
        let max_encoded = max_encoded_len_for_sidecar(expected)?;
        let sidecar = self.load_object_bounded(key, expected.group, max_encoded, |bytes| {
            decode_sidecar(bytes, key, fingerprint, expected.group)
        })?;
        if &sidecar.layout != expected {
            // A structurally valid sidecar for a different geometry is a
            // fall-back to recompute, exactly like a layout-mismatched block
            // in `restore_block`, and is counted the same way.
            self.shared.stats.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        Some(sidecar)
    }

    /// Load and validate a block, reading at most `max_encoded` bytes so a
    /// corrupt/tampered oversized entry (possibly a sparse regular file whose
    /// `st_size` reports gigabytes) can never drive an unbounded allocation:
    /// the read streams through `take(max_encoded + 1)` and an entry longer
    /// than `max_encoded` is treated as corruption (miss + `corruptions`
    /// bump + prune), identical to any decode failure — fail-open.
    ///
    /// Every failed read is a miss; a payload that existed but failed
    /// validation additionally counts as a corruption (an entry that could
    /// not be opened never does). Failure cleanup runs under the same index
    /// lock the writer holds across [rename + index publish];
    /// [`prune_failed_load`] clears the canonical name only when the entry
    /// there is the one observed to fail (dev+inode) or is a non-regular type
    /// that can never be a writer commit, so an in-process writer's freshly
    /// committed replacement is never deleted or de-indexed; the failed-open
    /// identity snapshot is itself taken under that lock, so the writer can
    /// never publish between a failed open and the snapshot. Coordination is
    /// in-process only: a concurrent *process* mutating the same root stays
    /// fail-open — the worst case is a stale index entry, one recomputed
    /// prefix, or one lost persist (an external actor swapping the entry
    /// inside the stat window right after a failed open).
    ///
    /// The byte quota is therefore a per-process *best-effort* cap, not a
    /// strict cross-process invariant: each process admits blocks against its
    /// own startup-scan view, so N processes that each start on the same root
    /// before either writes may transiently hold up to ~N×quota on disk. This
    /// self-corrects — the next process whose [`rebuild_index`] scan sees the
    /// combined on-disk total evicts LRU down to the quota on its first write.
    /// The free-space floor, by contrast, is checked against a live `statvfs`
    /// re-sampled after every eviction, so the only cross-process slack there
    /// is the handful of in-flight block writes, far below the reserve. The
    /// strict-quota fix (an interprocess lock spanning scan→evict→reserve→
    /// rename→publish) would invert this deliberately lock-free design and is
    /// out of scope for the v1 best-effort cache.
    fn load_bounded(
        &self,
        key: ColdCacheKey,
        fingerprint: ColdCacheFingerprint,
        max_encoded: u64,
    ) -> Option<ColdCacheBlock> {
        let seg_lookup = self.shared.index.lock().ok().and_then(|index| {
            let entry = index.entries.get(&key)?;
            if entry.group != ColdGroup::Kv {
                return None;
            }
            let loc = entry.segment?;
            let seg = index.segments.segments.get(&loc.seg_id)?;
            Some((loc, Arc::clone(&seg.file)))
        });
        if let Some((loc, seg_file)) = seg_lookup {
            return self.load_from_segment(key, fingerprint, max_encoded, loc, &seg_file);
        }
        self.load_object_bounded(key, ColdGroup::Kv, max_encoded, |bytes| {
            decode_block(bytes, key, fingerprint)
        })
    }

    /// Read, verify, and decode a single KV block from a coalesced `.coldseg`
    /// segment using a 16 KiB-aligned `F_NOCACHE` `pread`.
    fn load_from_segment(
        &self,
        key: ColdCacheKey,
        fingerprint: ColdCacheFingerprint,
        max_encoded: u64,
        loc: segment::SegmentLocation,
        seg_file: &File,
    ) -> Option<ColdCacheBlock> {
        if loc.payload_len > max_encoded {
            self.shared.stats.misses.fetch_add(1, Ordering::Relaxed);
            self.shared
                .stats
                .corruptions
                .fetch_add(1, Ordering::Relaxed);
            self.prune_corrupt_segment_key(key, loc);
            return None;
        }
        let Ok(slot_usize) = usize::try_from(loc.slot_bytes) else {
            self.shared.stats.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let Ok(mut buf) = aligned_io::AlignedIoBuf::new(slot_usize) else {
            self.shared.stats.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let read_res =
            aligned_io::pread_exact(seg_file, loc.offset, &mut buf.as_mut_slice()[..slot_usize]);
        aligned_io::fadvise_dontneed(seg_file, loc.offset, loc.slot_bytes);
        if read_res.is_err() {
            self.shared.stats.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let slice = &buf.as_slice()[..slot_usize];
        let decoded =
            decode_segment_record(slice, key, fingerprint, loc.payload_len, loc.slot_bytes).ok();

        match decoded {
            Some(block) => {
                let touched = now_tick();
                if let Ok(mut index) = self.shared.index.lock() {
                    if let Some(entry) = index.entries.get_mut(&key)
                        && entry.segment == Some(loc)
                    {
                        entry.last_access = touched;
                    }
                    index.segments.touch_segment(loc.seg_id, touched);
                }
                Some(block)
            }
            None => {
                self.shared.stats.misses.fetch_add(1, Ordering::Relaxed);
                self.shared
                    .stats
                    .corruptions
                    .fetch_add(1, Ordering::Relaxed);
                self.prune_corrupt_segment_key(key, loc);
                None
            }
        }
    }

    fn prune_corrupt_segment_key(&self, key: ColdCacheKey, loc: segment::SegmentLocation) {
        if let Ok(mut index) = self.shared.index.lock()
            && index
                .entries
                .get(&key)
                .is_some_and(|entry| entry.segment == Some(loc))
        {
            index.remove_entry(&key);
            let reclaimed = index
                .segments
                .remove_live_key_and_reap_dead(loc.seg_id, &key, |seg| {
                    try_unlink_verified_segment(Some(&self.shared), &self.shared.root, seg)
                });
            index.total_bytes = index.total_bytes.saturating_sub(reclaimed);
        }
    }

    /// Coalesce a leading contiguous same-segment run from `keys` into a single
    /// 16 KiB-aligned `preadv` call when at least 2 consecutive keys live
    /// adjacently in the same `.coldseg` segment; otherwise fall back to
    /// [`Self::load_bounded`] for `keys[0]`.
    fn load_restore_run(
        &self,
        keys: &[ColdCacheKey],
        fingerprint: ColdCacheFingerprint,
        max_encoded: u64,
        read_chunk_bytes: u64,
    ) -> Vec<Option<ColdCacheBlock>> {
        let Some(&first_key) = keys.first() else {
            return Vec::new();
        };
        let planned = self.shared.index.lock().ok().and_then(|index| {
            let first = index.entries.get(&first_key)?;
            if first.group != ColdGroup::Kv {
                return None;
            }
            let first_loc = first.segment?;
            if first_loc.payload_len > max_encoded {
                return None;
            }
            let seg = index.segments.segments.get(&first_loc.seg_id)?;
            let mut run = vec![(first_key, first_loc)];
            let mut next_off = first_loc.offset.checked_add(first_loc.slot_bytes)?;
            let mut total_slots = first_loc.slot_bytes;
            let mut total_payload = first_loc.payload_len;
            let payload_cap = read_chunk_bytes.max(first_loc.payload_len);

            for &k in &keys[1..] {
                let Some(entry) = index.entries.get(&k) else {
                    break;
                };
                if entry.group != ColdGroup::Kv {
                    break;
                }
                let Some(loc) = entry.segment else {
                    break;
                };
                if loc.seg_id != first_loc.seg_id
                    || loc.offset != next_off
                    || loc.payload_len > max_encoded
                {
                    break;
                }
                let Some(cand_slots) = total_slots.checked_add(loc.slot_bytes) else {
                    break;
                };
                let Some(cand_payload) = total_payload.checked_add(loc.payload_len) else {
                    break;
                };
                if cand_slots > segment::MAX_RESTORE_COALESCE_BYTES || cand_payload > payload_cap {
                    break;
                }
                let Some(after) = loc.offset.checked_add(loc.slot_bytes) else {
                    break;
                };
                run.push((k, loc));
                next_off = after;
                total_slots = cand_slots;
                total_payload = cand_payload;
            }
            if run.len() < 2 {
                return None;
            }
            Some((
                Arc::clone(&seg.file),
                first_loc.seg_id,
                first_loc.offset,
                total_slots,
                run,
            ))
        });

        let Some((seg_file, seg_id, start_off, total_slots, run)) = planned else {
            return vec![self.load_bounded(first_key, fingerprint, max_encoded)];
        };

        let Ok(total_slots_usize) = usize::try_from(total_slots) else {
            return vec![self.load_bounded(first_key, fingerprint, max_encoded)];
        };
        let Ok(mut buf) = aligned_io::AlignedIoBuf::new(total_slots_usize) else {
            return vec![self.load_bounded(first_key, fingerprint, max_encoded)];
        };

        let read_ok = aligned_io::pread_exact(
            &seg_file,
            start_off,
            &mut buf.as_mut_slice()[..total_slots_usize],
        )
        .is_ok();
        aligned_io::fadvise_dontneed(&seg_file, start_off, total_slots);

        if !read_ok {
            return vec![self.load_bounded(first_key, fingerprint, max_encoded)];
        }

        let mut out = Vec::with_capacity(run.len());
        let mut touched_keys = Vec::with_capacity(run.len());
        let mut rel_off = 0usize;
        let full_slice = &buf.as_slice()[..total_slots_usize];
        for (key, loc) in run {
            let Ok(slot_len) = usize::try_from(loc.slot_bytes) else {
                out.push(self.load_bounded(key, fingerprint, max_encoded));
                break;
            };
            let slice = &full_slice[rel_off..rel_off + slot_len];
            rel_off += slot_len;
            match decode_segment_record(slice, key, fingerprint, loc.payload_len, loc.slot_bytes) {
                Ok(block) => {
                    touched_keys.push((key, loc));
                    out.push(Some(block));
                }
                Err(_) => {
                    // Fall back to single-key load for exact miss/corruption accounting.
                    out.push(self.load_bounded(key, fingerprint, max_encoded));
                    break;
                }
            }
        }

        if !touched_keys.is_empty() {
            let touched = now_tick();
            if let Ok(mut index) = self.shared.index.lock() {
                for (key, loc) in touched_keys {
                    if let Some(entry) = index.entries.get_mut(&key)
                        && entry.segment == Some(loc)
                    {
                        entry.last_access = touched;
                    }
                }
                index.segments.touch_segment(seg_id, touched);
            }
        }
        out
    }

    /// Group-generic body of [`Self::load_bounded`]: open the canonical name
    /// for `(key, group)`, slurp at most `max_encoded` bytes, and hand them to
    /// `decode`. The open/prune/touch/statistics contract documented on
    /// [`Self::load_bounded`] applies verbatim to every group — only the
    /// decoder differs, so a sidecar can never be decoded by the block
    /// decoder (or vice versa) and every malformed payload is a graceful miss.
    fn load_object_bounded<T>(
        &self,
        key: ColdCacheKey,
        group: ColdGroup,
        max_encoded: u64,
        decode: impl FnOnce(&[u8]) -> Result<T, String>,
    ) -> Option<T> {
        self.load_object_with(key, group, true, |file| {
            // Bounded slurp: cap the read at the caller's geometry-derived
            // maximum (+1 so an over-cap file is detectable). On macOS,
            // `read_bounded_aligned` issues 16 KiB-aligned `pread`s so
            // `F_NOCACHE` stays active even on PerObject files.
            #[cfg(target_os = "macos")]
            let read_res = aligned_io::read_bounded_aligned(file, max_encoded, || {
                #[cfg(test)]
                {
                    self.shared.maybe_fail_load(LoadFaultStage::Payload)
                }
                #[cfg(not(test))]
                {
                    Ok(())
                }
            });
            #[cfg(not(target_os = "macos"))]
            let read_res = {
                let mut bytes = Vec::new();
                let res = {
                    #[cfg(test)]
                    {
                        let reader = FaultingLoadReader {
                            inner: file,
                            shared: &self.shared,
                            stage: LoadFaultStage::Payload,
                        };
                        reader
                            .take(max_encoded.saturating_add(1))
                            .read_to_end(&mut bytes)
                    }
                    #[cfg(not(test))]
                    {
                        file.take(max_encoded.saturating_add(1))
                            .read_to_end(&mut bytes)
                    }
                };
                res.map(|_| {
                    if bytes.len() as u64 > max_encoded {
                        None
                    } else {
                        Some(bytes)
                    }
                })
            };
            let bytes = match read_res {
                Err(_) => return ObjectRead::Io,
                Ok(None) => return ObjectRead::Corrupt,
                Ok(Some(bytes)) => bytes,
            };
            decode(&bytes).map_or(ObjectRead::Corrupt, ObjectRead::Ok)
        })
    }

    /// The open / prune / touch / statistics contract of
    /// [`Self::load_bounded`] around a caller-supplied `read` of the opened
    /// file. `ObjectRead::Mismatch` (a sound object of another shape) and
    /// `ObjectRead::Io` (a transient OS I/O error) are misses that keep the
    /// object; `touch` false leaves recency alone (a header scan is not a
    /// use).
    fn load_object_with<T>(
        &self,
        key: ColdCacheKey,
        group: ColdGroup,
        touch: bool,
        read: impl FnOnce(&mut File) -> ObjectRead<T>,
    ) -> Option<T> {
        let name = object_file_name(&key, group);
        let mut observed_entry = None;
        let mut observed_identity = None;
        let mut opened_file = None;
        // The index lock spans [open → failed-open identity snapshot]: the
        // writer publishes replacements under the same lock, so an identity
        // captured here is genuinely the entry that failed, never a
        // replacement renamed in between the failed open and the stat.
        // Released before any read/decode work; a successful open needs no
        // exclusion because its identity comes from the descriptor itself.
        let open_result = {
            let _index_guard = self.shared.index.lock().ok();
            let result = {
                #[cfg(test)]
                let injected = self.shared.maybe_fail_load(LoadFaultStage::Open);
                #[cfg(not(test))]
                let injected: std::io::Result<()> = Ok(());
                injected.and_then(|()| self.shared.root.open_existing(&name))
            };
            if let Err(e) = &result
                && e.kind() != std::io::ErrorKind::NotFound
            {
                #[cfg(test)]
                if let Ok(hook) = self.shared.failed_open_identity_hook.lock()
                    && let Some(hook) = hook.as_ref()
                {
                    hook();
                }
                // Capture the identity and concrete type of the entry that
                // made the open fail so pruning can distinguish it from a
                // later writer replacement and preserve a valid regular file
                // on transient OS open errors (EIO, EMFILE, etc.). Skipped
                // for NotFound: an entry committed after a plain miss must
                // never be mistaken for the one that failed.
                observed_entry = self.shared.root.stat_identity(&name);
                observed_identity = observed_entry.map(|(identity, _)| identity);
            }
            result
        };
        let result = match open_result {
            Ok(mut file) => {
                observed_identity = open_identity(&file);
                let outcome = read(&mut file);
                opened_file = Some(file);
                outcome
            }
            // Missing entry: prune stale index record (no corruption bump
            // because `opened_file` is `None`).
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => ObjectRead::Corrupt,
            // Confirmed non-regular obstruction (symlink, FIFO, directory):
            // clear the canonical name and de-index (no corruption bump).
            Err(_)
                if matches!(
                    observed_entry,
                    Some((_, EntryKind::Directory | EntryKind::Other))
                ) =>
            {
                ObjectRead::Corrupt
            }
            // Permanently unreadable regular file (e.g. mode 000): clear the
            // unopenable entry and de-index so future writes can recover.
            // On unix and windows, require `observed_entry.is_some()` so an
            // unreadable root directory (where `stat_identity` also fails with
            // EACCES / ERROR_ACCESS_DENIED) stays non-pruning rather than
            // looking missing.
            Err(err)
                if err.kind() == std::io::ErrorKind::PermissionDenied
                    && (cfg!(not(any(unix, windows))) || observed_entry.is_some()) =>
            {
                ObjectRead::Corrupt
            }
            // Transient OS open error (EIO, EMFILE, ENFILE, ENOMEM, EINTR,
            // etc.): preserve the file and index without pruning.
            Err(_) => ObjectRead::Io,
        };
        match result {
            ObjectRead::Mismatch | ObjectRead::Io => {
                self.shared.stats.misses.fetch_add(1, Ordering::Relaxed);
                None
            }
            ObjectRead::Ok(decoded) if !touch => Some(decoded),
            ObjectRead::Ok(decoded) => {
                // NOTE: the `hits` / `bytes_restored` reuse counters are NOT
                // bumped here. A successful decode is not yet realized reuse —
                // `restore_block` still has to validate layout, allocate a
                // physical block, upload to the GPU, and publish the prefix,
                // any of which can fail and fall back to prefill. The counters
                // are incremented at each caller's true success boundary: the
                // public `load` (decode-level API) below, and `restore_block`
                // only after `publish_restored_prefix` commits.
                //
                // Startup rebuild derives recency from file mtime. Persist
                // every validated hit (on the descriptor that was read, so a
                // swapped pathname is never touched) so a process restart
                // preserves the same LRU order instead of reverting to
                // original write age. Touch failure is deliberately
                // fail-open: the block is already validated and useful to
                // inference; only future eviction precision is affected.
                let touched_at = SystemTime::now();
                if let Some(file) = &opened_file {
                    let _ = file.set_times(std::fs::FileTimes::new().set_modified(touched_at));
                }
                let touched_tick = touched_at
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos();
                if let Ok(mut index) = self.shared.index.lock()
                    && let Some(entry) = index.entries.get_mut(&key)
                {
                    entry.last_access = touched_tick;
                }
                Some(decoded)
            }
            ObjectRead::Corrupt => {
                self.shared.stats.misses.fetch_add(1, Ordering::Relaxed);
                // Close the opened handle before running cleanup hooks or
                // unlinking on disk so Windows never holds a self-inflicted
                // open handle to the corrupt entry being replaced or pruned.
                let was_opened = opened_file.take().is_some();
                if was_opened {
                    self.shared
                        .stats
                        .corruptions
                        .fetch_add(1, Ordering::Relaxed);
                }
                #[cfg(test)]
                if let Ok(hook) = self.shared.failed_load_cleanup_hook.lock()
                    && let Some(hook) = hook.as_ref()
                {
                    hook();
                }
                prune_failed_load(&self.shared, key, &name, observed_identity);
                None
            }
        }
    }

    /// Start an ordered cold-prefix read on a background filesystem thread.
    ///
    /// Only file I/O, safetensors decode, checksum, and identity validation run
    /// there. Destination blocks must already be reserved by the caller. The
    /// model thread uploads bounded chunks via [`ColdRestoreBatchJob::poll_upload`]
    /// and publishes the complete prefix via [`Self::commit_restore_batch`].
    pub fn begin_restore_batch(
        &self,
        pool: &LayerKVPool,
        keys: Vec<ColdCacheKey>,
        fingerprint: ColdCacheFingerprint,
    ) -> Result<ColdRestoreBatchJob, String> {
        self.begin_restore_batch_chunked(pool, keys, fingerprint, usize::MAX)
    }

    /// Like [`Self::begin_restore_batch`], also capping each emitted reader
    /// chunk to at most `max_chunk_blocks` blocks (clamped to `>= 1`) so
    /// callers using [`ColdRestoreBatchJob::wait_reserve_upload`] validate and
    /// reserve destination blocks in bounded chunks.
    pub fn begin_restore_batch_chunked(
        &self,
        pool: &LayerKVPool,
        keys: Vec<ColdCacheKey>,
        fingerprint: ColdCacheFingerprint,
        max_chunk_blocks: usize,
    ) -> Result<ColdRestoreBatchJob, String> {
        let max_chunk_blocks = max_chunk_blocks.max(1);
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(bytes) = RESTORE_CHUNK_BYTES.with(std::cell::Cell::get) {
            return self.begin_restore_batch_with_limits(
                pool,
                keys,
                fingerprint,
                bytes,
                max_chunk_blocks,
            );
        }
        self.begin_restore_batch_with_limits(pool, keys, fingerprint, 16 << 20, max_chunk_blocks)
    }

    #[cfg(test)]
    #[allow(dead_code)]
    fn begin_restore_batch_with_chunk_bytes(
        &self,
        pool: &LayerKVPool,
        keys: Vec<ColdCacheKey>,
        fingerprint: ColdCacheFingerprint,
        read_chunk_bytes: u64,
    ) -> Result<ColdRestoreBatchJob, String> {
        self.begin_restore_batch_with_limits(pool, keys, fingerprint, read_chunk_bytes, usize::MAX)
    }

    fn begin_restore_batch_with_limits(
        &self,
        pool: &LayerKVPool,
        keys: Vec<ColdCacheKey>,
        fingerprint: ColdCacheFingerprint,
        read_chunk_bytes: u64,
        max_chunk_blocks: usize,
    ) -> Result<ColdRestoreBatchJob, String> {
        if keys.is_empty() {
            return Err("cannot start an empty cold restore batch".to_string());
        }
        let expected_blocks = keys.len();
        let max_encoded = max_encoded_len_for_pool(pool);
        let manager = self.clone();
        let (sender, receiver) = mpsc::sync_channel(RESTORE_READ_AHEAD_CHUNKS);
        let started = Instant::now();
        let cancelled = Arc::new(AtomicBool::new(false));
        let worker_cancelled = Arc::clone(&cancelled);
        #[cfg(all(test, target_os = "macos"))]
        let reader_sent = Arc::new(AtomicUsize::new(0));
        #[cfg(all(test, target_os = "macos"))]
        let worker_sent = Arc::clone(&reader_sent);
        #[cfg(any(test, feature = "test-hooks"))]
        let reader_finished = Arc::new(AtomicBool::new(false));
        #[cfg(any(test, feature = "test-hooks"))]
        let worker_finished = Arc::clone(&reader_finished);
        std::thread::Builder::new()
            .name("mlx-paged-ssd-reader".to_string())
            .spawn(move || {
                // The queued chunks plus the worker's current chunk bound
                // duplicate host payloads independently of prefix length.
                let mut blocks = Vec::new();
                let mut bytes = 0u64;
                let mut read = Duration::ZERO;
                let mut cursor = 0usize;
                while cursor < expected_blocks {
                    if worker_cancelled.load(Ordering::Relaxed) {
                        return;
                    }
                    // Coalesce consecutive keys residing contiguously in the same
                    // `.coldseg` segment into a single 16 KiB-aligned `preadv`.
                    let run_end = cursor.saturating_add(max_chunk_blocks).min(expected_blocks);
                    let loading = Instant::now();
                    let run_results = manager.load_restore_run(
                        &keys[cursor..run_end],
                        fingerprint,
                        max_encoded,
                        read_chunk_bytes,
                    );
                    read += loading.elapsed();
                    for block in run_results {
                        let index = cursor;
                        cursor += 1;
                        let size = block.as_ref().map_or(0, ColdCacheBlock::encoded_len);
                        if !blocks.is_empty()
                            && (blocks.len() >= max_chunk_blocks
                                || bytes.saturating_add(size) > read_chunk_bytes)
                        {
                            if sender
                                .send(ColdRestoreBatch {
                                    blocks: std::mem::take(&mut blocks),
                                    worker_failed: false,
                                    final_chunk: false,
                                    uploaded: None,
                                    decoded_successes: 0,
                                    read,
                                })
                                .is_err()
                            {
                                return;
                            }
                            #[cfg(all(test, target_os = "macos"))]
                            worker_sent.fetch_add(1, Ordering::AcqRel);
                            bytes = 0;
                        }
                        let failed = block.is_none();
                        blocks.push(block);
                        bytes = bytes.saturating_add(size);
                        if failed || index + 1 == expected_blocks {
                            let _ = sender.send(ColdRestoreBatch {
                                blocks,
                                worker_failed: failed,
                                final_chunk: true,
                                uploaded: None,
                                decoded_successes: 0,
                                read,
                            });
                            #[cfg(all(test, target_os = "macos"))]
                            worker_sent.fetch_add(1, Ordering::AcqRel);
                            #[cfg(any(test, feature = "test-hooks"))]
                            worker_finished.store(true, Ordering::Release);
                            return;
                        }
                    }
                }
            })
            .map_err(|error| format!("start cold-cache restore reader: {error}"))?;
        Ok(ColdRestoreBatchJob {
            receiver: Some(receiver),
            expected_blocks,
            started,
            cancelled,
            collected: Vec::new(),
            decoded_successes: 0,
            uploaded: None,
            stats: ColdRestoreJobStats::default(),
            #[cfg(all(test, target_os = "macos"))]
            reader_sent,
            #[cfg(any(test, feature = "test-hooks"))]
            reader_finished,
        })
    }

    /// Upload and atomically publish a completed background restore batch.
    ///
    /// Any missing/corrupt block, layout mismatch, upload error, or prefix
    /// collision releases every reserved destination and publishes nothing.
    /// This method must run on the model thread because it touches Metal.
    pub fn commit_restore_batch(
        &self,
        pool: &LayerKVPool,
        allocator: &Mutex<BlockAllocator>,
        batch: ColdRestoreBatch,
        reserved: Vec<Arc<PhysicalBlock>>,
        identities: &[RestorePrefixIdentity],
        wait: Duration,
    ) -> Option<ColdRestoreCommit> {
        let decoded_successes = batch.decoded_successes;
        let valid_shape = !batch.worker_failed
            && batch.final_chunk
            && reserved.len() == identities.len()
            && match &batch.uploaded {
                Some(proof) => {
                    batch.blocks.is_empty()
                        && proof.blocks == reserved.len()
                        && Arc::ptr_eq(&proof.pool_identity, &pool.restore_identity())
                        && proof.identities == identities
                        && proof
                            .destinations
                            .iter()
                            .copied()
                            .eq(reserved.iter().map(|b| b.block_id))
                }
                None => {
                    batch.blocks.len() == reserved.len()
                        && batch
                            .blocks
                            .iter()
                            .zip(identities)
                            .all(|(block, identity)| {
                                block.as_ref().is_some_and(|block| {
                                    block.tokens == identity.tokens
                                        && layout_matches_pool(&block.layout, pool)
                                })
                            })
                }
            };
        if !valid_shape || scripted_commit_failure() {
            self.shared
                .stats
                .misses
                .fetch_add(decoded_successes as u64, Ordering::Relaxed);
            let mut guard = allocator
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for block in reserved {
                guard.free(block);
            }
            return None;
        }

        let decoded: Vec<ColdCacheBlock> = batch.blocks.into_iter().flatten().collect();
        let uploads = decoded
            .iter()
            .zip(&reserved)
            .map(|(cold, destination)| {
                let layer_bytes = cold
                    .layers
                    .iter()
                    .map(|layer| (layer.keys.as_slice(), layer.values.as_slice()))
                    .collect();
                (destination.block_id, layer_bytes)
            })
            .collect::<Vec<_>>();
        if batch.uploaded.is_none() && pool.write_blocks_all_layers(&uploads).is_err() {
            self.shared
                .stats
                .misses
                .fetch_add(decoded_successes as u64, Ordering::Relaxed);
            let mut guard = allocator
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for block in reserved {
                guard.free(block);
            }
            return None;
        }

        let published = {
            let mut guard = allocator
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let registrations: Vec<crate::RestoredPrefixRegistration<'_>> = reserved
                .iter()
                .zip(identities)
                .map(|(block, identity)| crate::RestoredPrefixRegistration {
                    block: Arc::clone(block),
                    hash: identity.hot_hash,
                    token_ids: &identity.tokens,
                    parent_hash: identity.parent_hot_hash,
                    extra_keys: &identity.extra_keys,
                    cache_salt: identity.cache_salt,
                    block_index: identity.block_index,
                })
                .collect();
            guard.publish_restored_prefix_batch(&registrations)
        };
        let Ok(Some(held)) = published else {
            self.shared
                .stats
                .misses
                .fetch_add(decoded_successes as u64, Ordering::Relaxed);
            let mut guard = allocator
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for block in reserved {
                guard.free(block);
            }
            return None;
        };
        let adopted = held
            .iter()
            .zip(&reserved)
            .filter(|(held, reserved)| held.block_id != reserved.block_id)
            .count();

        let bytes_restored = batch.uploaded.as_ref().map_or_else(
            || decoded.iter().map(ColdCacheBlock::encoded_len).sum::<u64>(),
            |proof| proof.bytes,
        );
        self.shared
            .stats
            .hits
            .fetch_add(decoded_successes as u64, Ordering::Relaxed);
        self.shared
            .stats
            .bytes_restored
            .fetch_add(bytes_restored, Ordering::Relaxed);
        Some(ColdRestoreCommit {
            blocks: held,
            bytes_restored,
            wait,
            adopted,
        })
    }

    /// Restore one block transactionally. Returns `None` on every cold-tier
    /// failure so the caller can perform ordinary prefill.
    pub fn restore_block(
        &self,
        pool: &LayerKVPool,
        allocator: &Mutex<BlockAllocator>,
        key: ColdCacheKey,
        fingerprint: ColdCacheFingerprint,
        identity: &RestorePrefixIdentity,
    ) -> Option<Arc<PhysicalBlock>> {
        // Bound the restore read by the exact pool geometry this block's layout
        // is validated against just below, so a tampered oversized entry at the
        // canonical name is a bounded miss, never a gigabyte allocation.
        let cold = self.load_bounded(key, fingerprint, max_encoded_len_for_pool(pool))?;
        // Each post-decode failure below is a real fall-back to ordinary prefill,
        // so it must count exactly one miss. The decode itself counted neither
        // hit nor miss (`load_bounded` bumps `misses` only for a failed decode in
        // its `Err` arm), and each path here is reached only after `load_bounded`
        // returned `Some`, so there is no double-count with that decode-level miss.
        if cold.tokens != identity.tokens || !layout_matches_pool(&cold.layout, pool) {
            self.shared.stats.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let block = match allocator
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .allocate()
        {
            Some(block) => block,
            None => {
                self.shared.stats.misses.fetch_add(1, Ordering::Relaxed);
                return None;
            }
        };

        // Validate every layer before the first CPU copy or fallback GPU blit.
        // Validation failure leaves the destination untouched; a GPU command
        // abort may leave partial bytes, but is still reported before publish.
        //
        // Both are safe for the same reason, and it is not "nothing was
        // written": `BlockAllocator::allocate` never zeroes, so every freshly
        // handed-out block already holds a previous owner's bytes. The
        // invariant restore depends on is that the block is never PUBLISHED —
        // freeing it here without reaching `publish_restored_prefix` leaves it
        // unreachable through the prefix cache, and its slots are only ever
        // read again after `reshape_and_cache` rewrites them.
        let layer_bytes: Vec<(&[u8], &[u8])> = cold
            .layers
            .iter()
            .map(|layer| (layer.keys.as_slice(), layer.values.as_slice()))
            .collect();
        if pool
            .write_block_all_layers(block.block_id, &layer_bytes)
            .is_err()
        {
            allocator
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .free(Arc::clone(&block));
            self.shared.stats.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }

        let published = allocator
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .publish_restored_prefix(
                Arc::clone(&block),
                identity.hot_hash,
                &identity.tokens,
                identity.parent_hot_hash,
                &identity.extra_keys,
                identity.cache_salt,
                identity.block_index,
            );
        match published {
            Ok(true) => {
                // Realized reuse: the decoded prefix is now allocated, uploaded,
                // and published into the pool. Count the hit and restored bytes
                // only here so the dashboard/trace never report reuse for a
                // block that decoded but fell back to prefill (layout mismatch,
                // allocation exhaustion, upload error, or a lost publish race).
                self.shared.stats.hits.fetch_add(1, Ordering::Relaxed);
                self.shared
                    .stats
                    .bytes_restored
                    .fetch_add(cold.encoded_len(), Ordering::Relaxed);
                Some(block)
            }
            _ => {
                allocator
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .free(block);
                self.shared.stats.misses.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    /// Synchronously restore a leading contiguous run of KV blocks from
    /// `keys` / `identities` using coalesced segment I/O
    /// ([`Self::load_restore_run`], up to 4 MiB per read), batched pool upload
    /// ([`LayerKVPool::write_blocks_all_layers`]), and batched prefix
    /// publication ([`BlockAllocator::publish_restored_prefix_batch`]).
    ///
    /// Returns `(restored_blocks, stopped)` where:
    /// - `restored_blocks` is the contiguous leading prefix that was decoded,
    ///   validated, uploaded, and published;
    /// - `stopped` is `true` if a miss, corruption, token/layout mismatch,
    ///   allocation exhaustion, upload error, or publish collision ended the
    ///   chain, or `false` when the entire coalesced run succeeded.
    ///
    /// Preserves exact single-block [`Self::restore_block`] partial-hit and
    /// telemetry semantics.
    pub fn restore_blocks_run(
        &self,
        pool: &LayerKVPool,
        allocator: &Mutex<BlockAllocator>,
        keys: &[ColdCacheKey],
        fingerprint: ColdCacheFingerprint,
        identities: &[RestorePrefixIdentity],
    ) -> (Vec<Arc<PhysicalBlock>>, bool) {
        let len = keys.len().min(identities.len());
        if len == 0 {
            return (Vec::new(), true);
        }
        // Cap the coalesced read window to the allocator's currently available
        // (free + evictable) block capacity (minimum 1 so the first block
        // matches single-block `restore_block` miss/corruption semantics).
        // Prevents decoding/pruning later blocks or double-counting misses
        // when the pool runs out of capacity mid-run.
        let avail = {
            let guard = allocator
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard
                .num_free_blocks()
                .saturating_add(guard.reusable_and_evictable_blocks().1) as usize
        };
        let read_len = len.min(avail.max(1));
        let max_encoded = max_encoded_len_for_pool(pool);
        let run = self.load_restore_run(
            &keys[..read_len],
            fingerprint,
            max_encoded,
            segment::MAX_RESTORE_COALESCE_BYTES,
        );
        let mut valid_blocks: Vec<ColdCacheBlock> = Vec::with_capacity(run.len());
        let mut stopped = false;
        for (block_opt, identity) in run.into_iter().zip(&identities[..read_len]) {
            let Some(cold) = block_opt else {
                // `load_restore_run` / `load_bounded` already bumped `misses`
                // (and `corruptions` + prune when corrupt) for this block.
                stopped = true;
                break;
            };
            if cold.tokens != identity.tokens || !layout_matches_pool(&cold.layout, pool) {
                self.shared.stats.misses.fetch_add(1, Ordering::Relaxed);
                stopped = true;
                break;
            }
            valid_blocks.push(cold);
        }
        if valid_blocks.is_empty() {
            return (Vec::new(), true);
        }

        // On `StorageModeShared` (`is_all_shared() == true`),
        // `write_blocks_all_layers` is a direct host memcpy that cannot
        // staging-OOM or GPU-abort once validated, so batch-allocating and
        // uploading all `valid_blocks` is safe and fastest. On private /
        // discrete pools (`!is_all_shared()`), allocate and upload one block
        // at a time from the already-coalesced `load_restore_run` disk read so
        // a failing upload can never speculatively evict N hot prefixes (while
        // still batch-publishing the succeeded prefix below).
        let mut allocated: Vec<Arc<PhysicalBlock>> = Vec::with_capacity(valid_blocks.len());
        if pool.is_all_shared() {
            {
                let mut guard = allocator
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                for _ in 0..valid_blocks.len() {
                    match guard.allocate() {
                        Some(block) => allocated.push(block),
                        None => {
                            if !stopped {
                                self.shared.stats.misses.fetch_add(1, Ordering::Relaxed);
                                stopped = true;
                            }
                            break;
                        }
                    }
                }
            }
            if allocated.is_empty() {
                return (Vec::new(), true);
            }
            valid_blocks.truncate(allocated.len());

            let uploads: Vec<_> = valid_blocks
                .iter()
                .zip(&allocated)
                .map(|(cold, destination)| {
                    let layer_bytes: Vec<(&[u8], &[u8])> = cold
                        .layers
                        .iter()
                        .map(|layer| (layer.keys.as_slice(), layer.values.as_slice()))
                        .collect();
                    (destination.block_id, layer_bytes)
                })
                .collect();
            if pool.write_blocks_all_layers(&uploads).is_err() {
                let mut guard = allocator
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                for block in allocated {
                    guard.free(block);
                }
                if !stopped {
                    self.shared.stats.misses.fetch_add(1, Ordering::Relaxed);
                }
                return (Vec::new(), true);
            }
        } else {
            for cold in &valid_blocks {
                let block = {
                    let mut guard = allocator
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    guard.allocate()
                };
                let Some(block) = block else {
                    if !stopped {
                        self.shared.stats.misses.fetch_add(1, Ordering::Relaxed);
                        stopped = true;
                    }
                    break;
                };
                let layer_bytes: Vec<(&[u8], &[u8])> = cold
                    .layers
                    .iter()
                    .map(|layer| (layer.keys.as_slice(), layer.values.as_slice()))
                    .collect();
                if pool
                    .write_block_all_layers(block.block_id, &layer_bytes)
                    .is_err()
                {
                    allocator
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .free(block);
                    if !stopped {
                        self.shared.stats.misses.fetch_add(1, Ordering::Relaxed);
                        stopped = true;
                    }
                    break;
                }
                allocated.push(block);
            }
            if allocated.is_empty() {
                return (Vec::new(), true);
            }
            valid_blocks.truncate(allocated.len());
        }
        let count = allocated.len();

        let publish_res = {
            let mut guard = allocator
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let registrations: Vec<crate::RestoredPrefixRegistration<'_>> = allocated
                .iter()
                .zip(&identities[..count])
                .map(|(block, identity)| crate::RestoredPrefixRegistration {
                    block: Arc::clone(block),
                    hash: identity.hot_hash,
                    token_ids: &identity.tokens,
                    parent_hash: identity.parent_hot_hash,
                    extra_keys: &identity.extra_keys,
                    cache_salt: identity.cache_salt,
                    block_index: identity.block_index,
                })
                .collect();
            match guard.publish_restored_prefix_batch(&registrations) {
                Ok(Some(held)) => Ok(held),
                Ok(None) | Err(_) => {
                    // Rare collision / duplicate hash inside this run: publish
                    // the leading valid prefix one block at a time so
                    // partial-hit semantics match `restore_block`.
                    let mut partial = Vec::with_capacity(count);
                    let mut hit_collision = false;
                    for (block, identity) in allocated.into_iter().zip(&identities[..count]) {
                        if hit_collision {
                            guard.free(block);
                            continue;
                        }
                        match guard.publish_restored_prefix(
                            Arc::clone(&block),
                            identity.hot_hash,
                            &identity.tokens,
                            identity.parent_hot_hash,
                            &identity.extra_keys,
                            identity.cache_salt,
                            identity.block_index,
                        ) {
                            Ok(true) => partial.push(block),
                            _ => {
                                guard.free(block);
                                hit_collision = true;
                            }
                        }
                    }
                    Err((partial, hit_collision))
                }
            }
        };

        match publish_res {
            Ok(held) => {
                let bytes: u64 = valid_blocks.iter().map(ColdCacheBlock::encoded_len).sum();
                self.shared
                    .stats
                    .hits
                    .fetch_add(held.len() as u64, Ordering::Relaxed);
                self.shared
                    .stats
                    .bytes_restored
                    .fetch_add(bytes, Ordering::Relaxed);
                (held, stopped)
            }
            Err((partial, hit_collision)) => {
                let n = partial.len();
                let bytes: u64 = valid_blocks[..n]
                    .iter()
                    .map(ColdCacheBlock::encoded_len)
                    .sum();
                if n > 0 {
                    self.shared
                        .stats
                        .hits
                        .fetch_add(n as u64, Ordering::Relaxed);
                    self.shared
                        .stats
                        .bytes_restored
                        .fetch_add(bytes, Ordering::Relaxed);
                }
                if hit_collision {
                    self.shared.stats.misses.fetch_add(1, Ordering::Relaxed);
                }
                (partial, true)
            }
        }
    }
}

/// Per-tensor safetensors descriptor allowance. `encode_block`'s longest
/// descriptor is
/// `"layer.<i>.value":{"dtype":"U8","shape":[N],"data_offsets":[A,B]}` plus a
/// separating comma: 60 bytes of fixed punctuation/keywords, at most
/// `digits(i)` index digits, and three integer fields (one shape, two offsets),
/// each a payload offset and so at most 20 decimal digits (`u64`). That caps
/// any real descriptor at 60 + 20 + 3*20 = 140 bytes; 256 leaves generous
/// headroom for every layer count.
const HEADER_BYTES_PER_DESCRIPTOR: u64 = 256;

/// Fixed allowance for the `__metadata__` object: `abi` +
/// `key`/`fingerprint`/`checksum` (three 64-char hex strings) + the numeric
/// layout fields + JSON syntax (~450 bytes worst case).
const HEADER_METADATA_BYTES: u64 = 1024;

/// safetensors framing: the 8-byte little-endian header-length prefix plus up
/// to 7 bytes of padding that 8-byte-aligns the JSON header.
const HEADER_FRAMING_BYTES: u64 = 8 + 7;

/// Upper bound on the safetensors header + framing `encode_block` wraps around
/// the raw K/V/token payload. The container is `[8-byte header length][JSON
/// header, 8-byte aligned][payload]`, and the JSON header carries
/// `1 + 2*num_layers` tensor descriptors (`tokens` plus each layer's
/// key/value) and one `__metadata__` object, so the overhead grows with layer
/// count — a flat constant cannot cover deep models. Shared by
/// [`ColdCacheBlock::encoded_len`] and [`max_encoded_len_for_pool`] so the two
/// bounds can never drift.
fn header_overhead(num_layers: u64) -> u64 {
    header_overhead_for_descriptors(num_layers.saturating_mul(2).saturating_add(1))
}

/// [`header_overhead`] for an arbitrary descriptor count — the sidecar
/// encoder writes `num_layers * tensors_per_layer` descriptors and no
/// `tokens` tensor, so it cannot use the block formula. The per-descriptor
/// and metadata allowances are shared, and a sidecar's longest descriptor
/// name (`layer.<i>.state.<j>`, at most 25 chars for `u32` indices) stays
/// well inside [`HEADER_BYTES_PER_DESCRIPTOR`].
fn header_overhead_for_descriptors(descriptors: u64) -> u64 {
    descriptors
        .saturating_mul(HEADER_BYTES_PER_DESCRIPTOR)
        .saturating_add(HEADER_METADATA_BYTES)
        .saturating_add(HEADER_FRAMING_BYTES)
}

/// Upper bound on a legitimately-encoded block for `pool`, mirroring
/// [`ColdCacheBlock::encoded_len`]: all layers' K+V bytes (via
/// [`crate::profile::bytes_per_block`], which is exactly
/// `num_layers * (key_bytes_per_layer + value_bytes_per_layer)`), the block's
/// per-token `u32` ids, and the encoder's header/framing overhead
/// ([`header_overhead`], which scales with the `1 + 2*num_layers` safetensors
/// descriptor count). A degenerate (zero-factor) geometry yields the
/// overhead-only floor, which fails closed by rejecting every real block — the
/// pool would fail [`layout_matches_pool`] anyway.
fn max_encoded_len_for_pool(pool: &LayerKVPool) -> u64 {
    let kv_bytes = crate::profile::bytes_per_block(
        pool.num_layers() as u32,
        pool.config().num_kv_heads,
        pool.config().head_size,
        pool.block_size(),
        pool.cache_dtype(),
    )
    .unwrap_or(0);
    let token_bytes = pool.block_size() as u64 * size_of::<u32>() as u64;
    let index_bytes = pool
        .layout()
        .index_bytes_for(pool.index_dtype())
        .saturating_mul(pool.num_layers() as u64);
    kv_bytes
        .saturating_add(index_bytes)
        .saturating_add(token_bytes)
        .saturating_add(header_overhead(pool.num_layers() as u64))
}

/// Upper bound on a legitimately-encoded sidecar with `layout`: every state
/// tensor's bytes (`num_layers * tensors_per_layer * bytes_per_tensor`, all
/// pinned by [`ColdSidecar::validate`]) plus the encoder's header/framing
/// overhead for that many descriptors. `None` when the layout's own counts
/// overflow or exceed the structural caps, which fails the read closed (no
/// bound, no load).
fn max_encoded_len_for_sidecar(layout: &ColdSidecarLayout) -> Option<u64> {
    if layout.tensors_per_layer > MAX_SIDECAR_TENSORS_PER_LAYER {
        return None;
    }
    let tensors = layout.tensor_count()? as u64;
    let payload = tensors.checked_mul(layout.bytes_per_tensor as u64)?;
    payload.checked_add(header_overhead_for_descriptors(tensors))
}

/// Whether a decoded block's layout is exactly this pool's geometry.
///
/// The per-layer byte lengths are compared here, not left to
/// `write_blocks_from_host`: a block that agrees on
/// `(block_size, num_layers, num_kv_heads, head_size, cache_dtype)` but not
/// on the packed K/V byte lengths — a different kernel pack factor `x`, or a
/// `head_size` not divisible by `x` — would otherwise pass validation and be
/// caught only mid-upload, after a physical block had been allocated and
/// earlier layers already written into the pool.
fn layout_matches_pool(layout: &ColdCacheLayout, pool: &LayerKVPool) -> bool {
    let Ok((key_bytes, value_bytes)) = pool.block_blob_bytes() else {
        return false;
    };
    layout.block_size == pool.block_size()
        && layout.num_layers as usize == pool.num_layers()
        && layout.num_kv_heads == pool.config().num_kv_heads
        && layout.head_size == pool.config().head_size
        && layout.cache_dtype == format!("{:?}", pool.cache_dtype())
        && layout.key_bytes_per_layer as u64 == key_bytes
        && layout.value_bytes_per_layer as u64 == value_bytes
}

fn persist_block(shared: &Shared, block: &ColdCacheBlock) -> Result<(), String> {
    Ok(persist_block_in(shared, block, MakeRoom::Evict)?)
}

fn persist_block_in(
    shared: &Shared,
    block: &ColdCacheBlock,
    room: MakeRoom,
) -> Result<(), PersistError> {
    block.validate()?;
    let bytes = encode_block(block)?;
    persist_encoded(shared, block.key, ColdGroup::Kv, &bytes, room)
}

/// Sidecars go through the identical durable path as blocks — evict to
/// quota, write to a writer temp, `fsync`, `renameat`, publish under the
/// index lock, `fsync` the directory — only the encoder and the canonical
/// name differ.
fn persist_sidecar(shared: &Shared, sidecar: &ColdSidecar) -> Result<(), String> {
    sidecar.validate()?;
    let bytes = encode_sidecar(sidecar)?;
    Ok(persist_encoded(
        shared,
        sidecar.key,
        sidecar.layout.group,
        &bytes,
        MakeRoom::Evict,
    )?)
}

/// Reusable 16 KiB-aligned bounce buffer size for streaming state objects to
/// `F_NOCACHE` files on macOS.
#[cfg(any(target_os = "macos", test))]
const STATE_ALIGNED_CHUNK_BYTES: usize = 2 * 1024 * 1024;

#[cfg(any(target_os = "macos", test))]
fn copy_from_pair(first: &[u8], second: &[u8], stream_off: usize, dst: &mut [u8]) {
    if stream_off >= first.len() {
        let second_off = stream_off - first.len();
        dst.copy_from_slice(&second[second_off..second_off + dst.len()]);
    } else {
        let from_first = (first.len() - stream_off).min(dst.len());
        dst[..from_first].copy_from_slice(&first[stream_off..stream_off + from_first]);
        let from_second = dst.len() - from_first;
        if from_second > 0 {
            dst[from_first..].copy_from_slice(&second[..from_second]);
        }
    }
}

/// Streams `first` immediately followed by `second` through a reusable
/// 16 KiB-aligned bounce buffer so `F_NOCACHE` writes keep 16 KiB-aligned file
/// offsets, buffer addresses, and transfer lengths while preserving the exact
/// `first || second` on-disk byte sequence and `st_size == first.len() + second.len()`.
#[cfg(any(target_os = "macos", test))]
fn write_pair_aligned_chunks_with_buf(
    file: &mut File,
    first: &[u8],
    second: &[u8],
    scratch: &mut Option<aligned_io::AlignedIoBuf>,
) -> std::io::Result<()> {
    let total = first.len().checked_add(second.len()).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "state object write size overflow",
        )
    })?;
    if total == 0 {
        return Ok(());
    }
    let aligned_prefix = total & !(aligned_io::IO_ALIGN - 1);
    if aligned_prefix == 0 {
        if !first.is_empty() {
            file.write_all(first)?;
        }
        if !second.is_empty() {
            file.write_all(second)?;
        }
        return Ok(());
    }
    let want_buf = aligned_prefix.min(STATE_ALIGNED_CHUNK_BYTES);
    if scratch.as_ref().is_none_or(|buf| buf.len() < want_buf) {
        *scratch = Some(aligned_io::AlignedIoBuf::new(want_buf)?);
    }
    let buf = scratch
        .as_mut()
        .ok_or_else(|| std::io::Error::other("missing aligned state scratch buffer"))?;
    let mut off = 0usize;
    while off < aligned_prefix {
        let take = (aligned_prefix - off).min(buf.len());
        copy_from_pair(first, second, off, &mut buf.as_mut_slice()[..take]);
        file.write_all(&buf.as_slice()[..take])?;
        off += take;
    }
    let tail = total - aligned_prefix;
    if tail > 0 {
        copy_from_pair(
            first,
            second,
            aligned_prefix,
            &mut buf.as_mut_slice()[..tail],
        );
        file.write_all(&buf.as_slice()[..tail])?;
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn write_pair_aligned_chunks(
    file: &mut File,
    first: &[u8],
    second: &[u8],
    scratch: &mut Option<aligned_io::AlignedIoBuf>,
) -> std::io::Result<()> {
    write_pair_aligned_chunks_with_buf(file, first, second, scratch)
}

#[cfg(not(target_os = "macos"))]
fn write_pair_aligned_chunks(
    file: &mut File,
    first: &[u8],
    second: &[u8],
    _scratch: &mut Option<aligned_io::AlignedIoBuf>,
) -> std::io::Result<()> {
    file.write_all(first).and_then(|()| file.write_all(second))
}

/// A state object streams to disk: its header, then the staging buffer as it
/// is (no second payload buffer). The quota is charged the file's own size,
/// payload + header (Splash `SlotFile::write` charges `slotBytesFor(payload)`,
/// never a padded maximum).
#[cfg_attr(not(test), allow(dead_code))]
fn persist_state(
    shared: &Shared,
    object: &ColdStateObject,
    room: MakeRoom,
) -> Result<(), PersistError> {
    persist_state_with_scratch(shared, object, room, &mut None)
}

fn persist_state_with_scratch(
    shared: &Shared,
    object: &ColdStateObject,
    room: MakeRoom,
    scratch: &mut Option<aligned_io::AlignedIoBuf>,
) -> Result<(), PersistError> {
    object.validate()?;
    let mut hasher = state_checksum_prefix(&object.layout, &object.label);
    hasher.update(&object.payload);
    let checksum = hex_encode(&hasher.finalize());
    let header = state_header(
        object.key,
        object.fingerprint,
        &object.layout,
        &object.label,
        &checksum,
    );
    let size = (header.len() as u64).saturating_add(object.payload.len() as u64);
    persist_with(
        shared,
        object.key,
        ColdGroup::DFlash2State,
        size,
        room,
        |file| write_pair_aligned_chunks(file, &header, &object.payload, scratch),
    )
}

/// Outcome of [`relabel_state`]: a confirmed missing/corrupt source object or
/// concurrent removal abort (`SourceUnavailable`, `preserved: false`,
/// `replaced: false`), a concurrent replacement with a different live
/// `FileIdentity` (`SourceReplaced`, `preserved: false`, `replaced: true`), a
/// non-pruning header/layout mismatch (`SourceMismatch`, `preserved: true`), or
/// a transient OS I/O error reading/stat'ing the source (`SourceIo`,
/// `preserved: true`) fails only this relabel without tripping
/// `shared.tracked_failed`, whereas a persist error follows the standard
/// tracked-write rule while keeping the committed file preserved on disk.
enum RelabelError {
    SourceUnavailable,
    SourceReplaced,
    SourceMismatch,
    SourceIo,
    Persist {
        error: PersistError,
        committed_identity: Option<FileIdentity>,
    },
}

/// Source-side failure observed inside `persist_with_checked`'s write closure
/// during [`relabel_state`]. Distinguishes confirmed on-disk corruption (which
/// must prune the damaged file and bump `corruptions`) from a transient OS I/O
/// error (which must preserve the landed file and leave `corruptions` alone).
enum RelabelSourceFailure {
    Corrupt,
    Io,
}

/// Reason a [`PersistCommitGuard::RequireLiveSource`] check aborted commit
/// under `shared.index.lock()` right before renaming the replacement temp file.
enum RelabelCommitAbort {
    /// Key left `index.entries` or disappeared / turned non-regular on disk.
    SourceGone,
    /// Canonical path is now occupied by a live regular file with a different
    /// `FileIdentity` (a concurrent replacement).
    SourceReplaced,
    /// Transient OS error while stat'ing the canonical path before rename.
    TransientIo,
}

/// Pre-commit verification policy for [`persist_with_checked`].
enum PersistCommitGuard {
    /// Unconditional publish (ordinary block, sidecar, and state writes).
    Always,
    /// In-place state relabel: under `shared.index.lock()` right before rename,
    /// verify `key` is STILL indexed at `destination` AND (when
    /// `expected_identity` is known) the live canonical file still carries the
    /// exact same `FileIdentity` as the opened source file.
    RequireLiveSource {
        expected_identity: Option<FileIdentity>,
    },
}

/// Off-thread state relabel: validates the existing on-disk state header for
/// `relabel.key`, checks room via [`persist_with_checked`] before reading the
/// payload, streams the payload in fixed-size chunks while verifying the old
/// SHA-256 checksum and computing the new one, patches the fixed-length header
/// at offset 0, verifies under `shared.index.lock()` that `relabel.key` is
/// still live with the same `FileIdentity`, and atomically renames over the
/// existing file.
fn relabel_state(
    shared: &Shared,
    relabel: &ColdStateRelabel,
    room: MakeRoom,
) -> Result<(u64, Option<FileIdentity>), RelabelError> {
    if relabel.validate().is_err() {
        return Err(RelabelError::SourceMismatch);
    }
    let Some(payload_bytes) = relabel
        .layout
        .payload_bytes()
        .and_then(|bytes| usize::try_from(bytes).ok())
    else {
        return Err(RelabelError::SourceMismatch);
    };
    let cap = state_header_bound(&relabel.layout, &relabel.label.extra_keys);
    let name = object_file_name(&relabel.key, ColdGroup::DFlash2State);
    let mut observed_entry = None;
    let mut indexed_at_open = true;
    let open_result = {
        let index_guard = shared.index.lock().ok();
        if let Some(index) = index_guard.as_ref() {
            indexed_at_open = index
                .entries
                .get(&relabel.key)
                .is_some_and(|entry| entry.file_name == name);
        }
        if !indexed_at_open {
            None
        } else {
            let result = {
                #[cfg(test)]
                let injected = shared.maybe_fail_relabel_source(RelabelSourceFaultStage::Open);
                #[cfg(not(test))]
                let injected: std::io::Result<()> = Ok(());
                injected.and_then(|()| shared.root.open_existing(&name))
            };
            if let Err(e) = &result
                && e.kind() != std::io::ErrorKind::NotFound
            {
                #[cfg(test)]
                if let Ok(hook) = shared.failed_open_identity_hook.lock()
                    && let Some(hook) = hook.as_ref()
                {
                    hook();
                }
                observed_entry = shared.root.stat_identity(&name);
            }
            Some(result)
        }
    };
    let Some(open_result) = open_result else {
        return Err(RelabelError::SourceUnavailable);
    };
    let mut old_file = match open_result {
        Ok(file) => file,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            shared.stats.misses.fetch_add(1, Ordering::Relaxed);
            if matches!(
                prune_failed_load_outcome(shared, relabel.key, &name, None),
                PruneOutcome::Replaced
            ) {
                return Err(RelabelError::SourceReplaced);
            }
            return Err(RelabelError::SourceUnavailable);
        }
        Err(_)
            if matches!(
                observed_entry,
                Some((_, EntryKind::Directory | EntryKind::Other))
            ) =>
        {
            let identity = observed_entry.map(|(identity, _)| identity);
            shared.stats.misses.fetch_add(1, Ordering::Relaxed);
            if matches!(
                prune_failed_load_outcome(shared, relabel.key, &name, identity),
                PruneOutcome::Replaced
            ) {
                return Err(RelabelError::SourceReplaced);
            }
            return Err(RelabelError::SourceUnavailable);
        }
        Err(_) => {
            // Transient OS open error (EIO, EMFILE, EACCES, etc.) on a regular
            // file: preserve the landed file on disk without pruning or
            // counting corruption.
            return Err(RelabelError::SourceIo);
        }
    };
    let observed_identity = open_identity(&old_file);
    #[cfg(any(test, feature = "test-hooks"))]
    if let Ok(hook) = shared.relabel_after_open_hook.lock()
        && let Some(hook) = hook.as_ref()
    {
        hook();
    }
    let header_res = {
        let source = &mut old_file;
        #[cfg(test)]
        {
            let mut reader = FaultingSourceReader {
                inner: source,
                shared,
                stage: RelabelSourceFaultStage::Header,
            };
            read_state_header(&mut reader, relabel.key, relabel.fingerprint, cap)
        }
        #[cfg(not(test))]
        {
            read_state_header(source, relabel.key, relabel.fingerprint, cap)
        }
    };
    let header = match header_res {
        Ok(header) => header,
        Err(StateHeaderError::Corrupt) => {
            drop(old_file);
            shared.stats.misses.fetch_add(1, Ordering::Relaxed);
            shared.stats.corruptions.fetch_add(1, Ordering::Relaxed);
            if matches!(
                prune_failed_load_outcome(shared, relabel.key, &name, observed_identity),
                PruneOutcome::Replaced
            ) {
                return Err(RelabelError::SourceReplaced);
            }
            return Err(RelabelError::SourceUnavailable);
        }
        Err(StateHeaderError::Io) => {
            return Err(RelabelError::SourceIo);
        }
    };
    if header.layout.boundary_tokens != relabel.layout.boundary_tokens
        || header.layout.geometry != relabel.layout.geometry
        || header.layout.spans != relabel.layout.spans
        || header.label.tokens != relabel.label.tokens
        || header.label.extra_keys != relabel.label.extra_keys
        || header.label.salt != relabel.label.salt
    {
        shared.stats.misses.fetch_add(1, Ordering::Relaxed);
        return Err(RelabelError::SourceMismatch);
    }
    let placeholder_checksum = hex_encode(&[0u8; 32]);
    let placeholder_header = state_header(
        relabel.key,
        relabel.fingerprint,
        &relabel.layout,
        &relabel.label,
        &placeholder_checksum,
    );
    let new_size = state_object_bytes(&relabel.layout, &relabel.label);
    let mut source_failure = None;
    let mut commit_abort = None;
    let mut committed_identity = None;
    let mut old_file = Some(old_file);
    let persist_res = persist_with_checked(
        shared,
        relabel.key,
        ColdGroup::DFlash2State,
        new_size,
        room,
        PersistCommitGuard::RequireLiveSource {
            expected_identity: observed_identity,
        },
        Some(&mut commit_abort),
        Some(&mut committed_identity),
        |out_file| {
            // Take ownership of `old_file` so its handle is always closed once
            // streaming finishes (or errors) and BEFORE `persist_with_checked`
            // renames `&temp` over `&destination` (critical on Windows).
            let Some(mut source) = old_file.take() else {
                return Err(std::io::Error::other(
                    "relabel source handle already consumed",
                ));
            };
            out_file.write_all(&placeholder_header)?;
            let mut old_hasher = state_checksum_prefix(&header.layout, &header.label);
            let mut new_hasher = state_checksum_prefix(&relabel.layout, &relabel.label);
            let chunk_cap = payload_bytes.clamp(1, 256 * 1024);
            let mut chunk = vec![0u8; chunk_cap];
            let mut remaining = payload_bytes;
            while remaining > 0 {
                let want = remaining.min(chunk.len());
                let slice = &mut chunk[..want];
                let read_res = {
                    #[cfg(test)]
                    {
                        let mut reader = FaultingSourceReader {
                            inner: &mut source,
                            shared,
                            stage: RelabelSourceFaultStage::Payload,
                        };
                        reader.read_exact(slice)
                    }
                    #[cfg(not(test))]
                    {
                        source.read_exact(slice)
                    }
                };
                if let Err(err) = read_res {
                    source_failure = Some(if err.kind() == std::io::ErrorKind::UnexpectedEof {
                        RelabelSourceFailure::Corrupt
                    } else {
                        RelabelSourceFailure::Io
                    });
                    return Err(err);
                }
                old_hasher.update(&*slice);
                new_hasher.update(&*slice);
                out_file.write_all(slice)?;
                remaining -= want;
            }
            let mut tail = [0u8; 1];
            loop {
                let tail_res = {
                    #[cfg(test)]
                    {
                        let mut reader = FaultingSourceReader {
                            inner: &mut source,
                            shared,
                            stage: RelabelSourceFaultStage::Tail,
                        };
                        reader.read(&mut tail)
                    }
                    #[cfg(not(test))]
                    {
                        source.read(&mut tail)
                    }
                };
                match tail_res {
                    Ok(0) => break,
                    Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                    Ok(_) => {
                        source_failure = Some(RelabelSourceFailure::Corrupt);
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "cold-cache state object has trailing bytes",
                        ));
                    }
                    Err(err) => {
                        source_failure = Some(RelabelSourceFailure::Io);
                        return Err(err);
                    }
                }
            }
            drop(source);
            if hex_encode(&old_hasher.finalize()) != header.checksum {
                source_failure = Some(RelabelSourceFailure::Corrupt);
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "cold-cache state payload checksum mismatch",
                ));
            }
            let new_checksum = hex_encode(&new_hasher.finalize());
            let real_header = state_header(
                relabel.key,
                relabel.fingerprint,
                &relabel.layout,
                &relabel.label,
                &new_checksum,
            );
            if real_header.len() != placeholder_header.len() {
                return Err(std::io::Error::other(
                    "cold-cache relabeled state header length mismatch",
                ));
            }
            out_file.seek(SeekFrom::Start(0))?;
            out_file.write_all(&real_header)?;
            Ok(())
        },
    );
    match persist_res {
        Ok(()) => Ok((new_size, committed_identity)),
        Err(error) => match (source_failure, commit_abort) {
            (Some(RelabelSourceFailure::Corrupt), _) => {
                drop(old_file.take());
                shared.stats.misses.fetch_add(1, Ordering::Relaxed);
                shared.stats.corruptions.fetch_add(1, Ordering::Relaxed);
                if matches!(
                    prune_failed_load_outcome(shared, relabel.key, &name, observed_identity),
                    PruneOutcome::Replaced
                ) {
                    Err(RelabelError::SourceReplaced)
                } else {
                    Err(RelabelError::SourceUnavailable)
                }
            }
            (Some(RelabelSourceFailure::Io), _) => Err(RelabelError::SourceIo),
            (None, Some(RelabelCommitAbort::SourceGone)) => Err(RelabelError::SourceUnavailable),
            (None, Some(RelabelCommitAbort::SourceReplaced)) => Err(RelabelError::SourceReplaced),
            (None, Some(RelabelCommitAbort::TransientIo)) => Err(RelabelError::SourceIo),
            (None, None) => Err(RelabelError::Persist {
                error,
                committed_identity,
            }),
        },
    }
}

fn persist_encoded(
    shared: &Shared,
    key: ColdCacheKey,
    group: ColdGroup,
    bytes: &[u8],
    room: MakeRoom,
) -> Result<(), PersistError> {
    persist_with(shared, key, group, bytes.len() as u64, room, |file| {
        aligned_io::write_all_aligned_chunks(file, bytes)
    })
}

fn is_space_io_error(error: &std::io::Error) -> bool {
    if error.kind() == std::io::ErrorKind::StorageFull {
        return true;
    }
    #[cfg(unix)]
    {
        let raw = error.raw_os_error();
        raw == Some(rustix::io::Errno::NOSPC.raw_os_error())
            || raw == Some(rustix::io::Errno::DQUOT.raw_os_error())
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::{
            ERROR_DISK_FULL, ERROR_DISK_QUOTA_EXCEEDED, ERROR_HANDLE_DISK_FULL,
        };
        error
            .raw_os_error()
            .and_then(|raw| u32::try_from(raw).ok())
            .is_some_and(|code| {
                matches!(
                    code,
                    ERROR_HANDLE_DISK_FULL | ERROR_DISK_FULL | ERROR_DISK_QUOTA_EXCEEDED
                )
            })
    }
    #[cfg(all(not(unix), not(windows)))]
    {
        false
    }
}

/// Why a persist failed: the room the write needs (Splash
/// `DiskBudget::reportFull`: the volume's, and the file goes on) or anything
/// else (Splash `SlotFile::stop`).
#[derive(Debug)]
struct PersistError {
    space: bool,
    message: String,
}

impl PersistError {
    fn space(message: String) -> Self {
        Self {
            space: true,
            message,
        }
    }

    fn io(context: &str, error: std::io::Error) -> Self {
        Self {
            space: is_space_io_error(&error),
            message: format!("{context}: {error}"),
        }
    }
}

impl From<String> for PersistError {
    fn from(message: String) -> Self {
        Self {
            space: false,
            message,
        }
    }
}

impl From<PersistError> for String {
    fn from(error: PersistError) -> Self {
        error.message
    }
}

/// The durable commit every object takes: make room for `size` bytes, write
/// a writer temp through `write`, check it is exactly `size` bytes, sync,
/// rename into place, publish to the index, sync the directory.
fn persist_with(
    shared: &Shared,
    key: ColdCacheKey,
    group: ColdGroup,
    size: u64,
    room: MakeRoom,
    write: impl FnOnce(&mut File) -> std::io::Result<()>,
) -> Result<(), PersistError> {
    persist_with_checked(
        shared,
        key,
        group,
        size,
        room,
        PersistCommitGuard::Always,
        None,
        None,
        write,
    )
}

#[allow(clippy::too_many_arguments)]
fn persist_with_checked(
    shared: &Shared,
    key: ColdCacheKey,
    group: ColdGroup,
    size: u64,
    room: MakeRoom,
    guard: PersistCommitGuard,
    mut commit_abort: Option<&mut Option<RelabelCommitAbort>>,
    mut committed_identity: Option<&mut Option<FileIdentity>>,
    write: impl FnOnce(&mut File) -> std::io::Result<()>,
) -> Result<(), PersistError> {
    let destination = object_file_name(&key, group);
    let mut record_abort = |abort: RelabelCommitAbort| {
        if let Some(slot) = commit_abort.as_mut() {
            **slot = Some(abort);
        }
    };
    let path_has_replacement = |expected_identity: Option<FileIdentity>| {
        expected_identity.is_some_and(|expected| {
            matches!(
                shared.root.stat_identity_result(&destination),
                Ok((live_id, EntryKind::Regular)) if live_id != expected
            )
        })
    };
    if let PersistCommitGuard::RequireLiveSource { expected_identity } = guard {
        let index = shared
            .index
            .lock()
            .map_err(|_| "cold-cache index mutex poisoned".to_string())?;
        if !index
            .entries
            .get(&key)
            .is_some_and(|entry| entry.file_name == destination)
        {
            record_abort(if path_has_replacement(expected_identity) {
                RelabelCommitAbort::SourceReplaced
            } else {
                RelabelCommitAbort::SourceGone
            });
            return Err("relabel source removed before room reservation"
                .to_string()
                .into());
        }
    }
    match room {
        MakeRoom::Evict => {
            evict_for_write_for(shared, Some(key), size).map_err(PersistError::space)?
        }
        MakeRoom::Refuse => {
            refuse_unless_room_for(shared, Some(key), size).map_err(PersistError::space)?
        }
    }
    let temp = format!(
        ".{}.{}.{}.tmp",
        key.to_hex(),
        std::process::id(),
        now_tick()
    );
    let file = {
        #[cfg(test)]
        let injected = shared.maybe_fail_persist(PersistFaultStage::CreateTemp);
        #[cfg(not(test))]
        let injected: std::io::Result<()> = Ok(());
        injected
            .and_then(|()| shared.root.create_exclusive(&temp))
            .map_err(|e| PersistError::io("create cold-cache temp file", e))?
    };
    if let Err(error) = (|| -> Result<(), PersistError> {
        let temp_identity = {
            // Scope `file` so its OS handle is always closed after `sync_payload`
            // (and on any write/stat/sync error) BEFORE `rename(&temp, &destination)`
            // or error-path `unlink(&temp)` runs — preventing Windows sharing errors
            // or delete-pending temp leftovers.
            let mut file = file;
            write(&mut file).map_err(|e| PersistError::io("write cold-cache file", e))?;
            let written = file
                .metadata()
                .map_err(|e| PersistError::io("stat cold-cache file", e))?
                .len();
            if written != size {
                return Err(format!("cold-cache object is {written} bytes, charged {size}").into());
            }
            {
                #[cfg(test)]
                let injected = shared.maybe_fail_persist(PersistFaultStage::SyncPayload);
                #[cfg(not(test))]
                let injected: std::io::Result<()> = Ok(());
                injected
                    .and_then(|()| sync_payload(&file))
                    .map_err(|e| PersistError::io("sync cold-cache file", e))?;
            }
            open_identity(&file)
        };
        #[cfg(any(test, feature = "test-hooks"))]
        if matches!(guard, PersistCommitGuard::RequireLiveSource { .. })
            && let Ok(hook) = shared.relabel_before_commit_hook.lock()
            && let Some(hook) = hook.as_ref()
        {
            hook();
        }
        // The index lock spans [pre-commit guard + rename + index publish] so a
        // concurrent `remove(&key)` / `discard_state` or failed-load cleanup can
        // never race with the relabel commit or observe a renamed file without
        // its index entry.
        let mut index = shared
            .index
            .lock()
            .map_err(|_| "cold-cache index mutex poisoned".to_string())?;
        if let PersistCommitGuard::RequireLiveSource { expected_identity } = guard {
            let still_indexed = index
                .entries
                .get(&key)
                .is_some_and(|entry| entry.file_name == destination);
            if !still_indexed {
                record_abort(if path_has_replacement(expected_identity) {
                    RelabelCommitAbort::SourceReplaced
                } else {
                    RelabelCommitAbort::SourceGone
                });
                return Err("relabel source was removed before commit"
                    .to_string()
                    .into());
            }
            match shared.root.stat_identity_result(&destination) {
                Ok((live_id, EntryKind::Regular)) => {
                    if let Some(expected) = expected_identity
                        && live_id != expected
                    {
                        record_abort(RelabelCommitAbort::SourceReplaced);
                        return Err("relabel source identity changed before commit"
                            .to_string()
                            .into());
                    }
                }
                Err(err) if err.kind() != std::io::ErrorKind::NotFound => {
                    record_abort(RelabelCommitAbort::TransientIo);
                    return Err(PersistError::io("verify relabel source before commit", err));
                }
                Ok((_, kind)) => {
                    if clear_entry(&shared.root, &destination, kind)
                        && index
                            .entries
                            .get(&key)
                            .is_some_and(|entry| entry.file_name == destination)
                        && let Some(entry) = index.remove_entry(&key)
                    {
                        index.total_bytes = index.total_bytes.saturating_sub(entry.size);
                    }
                    record_abort(RelabelCommitAbort::SourceGone);
                    return Err("relabel source turned non-regular before commit"
                        .to_string()
                        .into());
                }
                Err(_) => {
                    if index
                        .entries
                        .get(&key)
                        .is_some_and(|entry| entry.file_name == destination)
                        && let Some(entry) = index.remove_entry(&key)
                    {
                        index.total_bytes = index.total_bytes.saturating_sub(entry.size);
                    }
                    record_abort(RelabelCommitAbort::SourceGone);
                    return Err("relabel source vanished before commit".to_string().into());
                }
            }
        }
        // A failed commit rename is a write the queue ACCEPTED and could not
        // land, so it is a `write_errors` — counted by the worker loop, which
        // sees this `Err` along with every other way a persist can fail. It
        // used to be counted here as a `queue_drops` because no write-error
        // counter existed; that made one event move a counter named after a
        // completely different cause (a full queue at admission) and left the
        // other failure modes — a read-only root, a full disk, a failed fsync
        // — with no counter at all.
        {
            #[cfg(test)]
            let injected = shared.maybe_fail_persist(PersistFaultStage::Rename);
            #[cfg(not(test))]
            let injected: std::io::Result<()> = Ok(());
            injected
                .and_then(|()| shared.root.rename(&temp, &destination))
                .map_err(|e| PersistError::io("commit cold-cache file", e))?;
        }
        if let Some(slot) = committed_identity.as_mut() {
            **slot =
                temp_identity.or_else(|| shared.root.stat_identity(&destination).map(|(id, _)| id));
        }
        #[cfg(test)]
        if let Ok(mut log) = shared.commit_log.lock() {
            log.push(key);
        }
        if let Some(old) = index.insert_entry(
            key,
            IndexEntry {
                group,
                file_name: destination.clone(),
                segment: None,
                size,
                last_access: now_tick(),
            },
        ) {
            if let Some(old_loc) = old.segment {
                let reclaimed =
                    index
                        .segments
                        .remove_live_key_and_reap_dead(old_loc.seg_id, &key, |seg| {
                            try_unlink_verified_segment(Some(shared), &shared.root, seg)
                        });
                index.total_bytes = index.total_bytes.saturating_sub(reclaimed);
            } else {
                index.total_bytes = index.total_bytes.saturating_sub(old.size);
            }
        }
        index.total_bytes = index.total_bytes.saturating_add(size);
        drop(index);
        {
            #[cfg(test)]
            let injected = shared.maybe_fail_persist(PersistFaultStage::SyncDir);
            #[cfg(not(test))]
            let injected: std::io::Result<()> = Ok(());
            injected
                .and_then(|()| shared.sync())
                .map_err(|e| PersistError::io("sync cold-cache directory", e))?;
        }
        Ok(())
    })() {
        let _ = shared.root.unlink(&temp);
        return Err(error);
    }
    shared
        .stats
        .bytes_written
        .fetch_add(size, Ordering::Relaxed);
    Ok(())
}

/// [`MakeRoom::Refuse`]: the write fits under the quota and above the free
/// reserve as things stand, or it fails without evicting anything.
///
/// When `replace_key` is already indexed, only the net delta against its
/// existing indexed size is charged against `quota_bytes`.
fn refuse_unless_room_for(
    shared: &Shared,
    replace_key: Option<ColdCacheKey>,
    incoming: u64,
) -> Result<(), String> {
    refuse_unless_room_with_reserved(shared, replace_key, incoming, &[])
}

fn refuse_unless_room_with_reserved(
    shared: &Shared,
    replace_key: Option<ColdCacheKey>,
    incoming: u64,
    batch_reserved: &[(ColdCacheKey, u64)],
) -> Result<(), String> {
    let (_, available) = shared.space()?;
    let index = shared
        .index
        .lock()
        .map_err(|_| "cold-cache index mutex poisoned".to_string())?;
    let self_existing = replace_key
        .and_then(|key| index.entries.get(&key))
        .filter(|entry| entry.segment.is_none())
        .map_or(0, |entry| entry.size);
    let mut reserved_growth = 0u64;
    let mut incoming_total = incoming;
    for &(pk, psize) in batch_reserved {
        let existing = index
            .entries
            .get(&pk)
            .filter(|entry| entry.segment.is_none())
            .map_or(0, |entry| entry.size);
        // Reserve only positive quota growth from earlier uncommitted
        // replacements: if a shrinking replacement fails in Phase 2/3, the
        // larger old file stays indexed and any later write admitted on its
        // paper savings would push `total_bytes` past `quota_bytes`.
        reserved_growth = reserved_growth.saturating_add(psize.saturating_sub(existing));
        incoming_total = incoming_total.saturating_add(psize);
    }
    let projected = index
        .total_bytes
        .saturating_sub(self_existing)
        .saturating_add(incoming)
        .saturating_add(reserved_growth);
    if projected > shared.quota_bytes
        || available < shared.reserve_bytes.saturating_add(incoming_total)
    {
        return Err(format!(
            "cold-cache write of {incoming} bytes does not fit and may not make room"
        ));
    }
    Ok(())
}

/// RAII charge holding one slot in `Shared::queued_blocks` while a popped
/// block-lane job's host staging memory (raw `ColdCacheBlock` or encoded
/// buffer) is still live. Dropping releases the slot exactly once, preventing
/// leaks or underflow on any error/stop/early-return path.
struct QueuedSlotGuard {
    shared: Arc<Shared>,
    charged: bool,
}

impl QueuedSlotGuard {
    fn new(shared: Arc<Shared>, charged: bool) -> Self {
        Self { shared, charged }
    }
}

impl Drop for QueuedSlotGuard {
    fn drop(&mut self) {
        if self.charged {
            self.shared.queued_blocks.fetch_sub(1, Ordering::AcqRel);
            self.shared.notify_staging_freed();
        }
    }
}

enum NextJob {
    State(StateJob),
    Lane(WriteJob, QueuedSlotGuard),
}

/// Peeked jobs held back by a batch collector so neither a state job nor a
/// non-batchable block-lane job (Barrier, Sidecar, PauseForTest, duplicate
/// key, or `MakeRoom::Refuse`) is ever reordered, lost, or miscounted in
/// `queued_blocks`.
#[derive(Default)]
struct PendingJobs {
    state: Option<StateJob>,
    lane: Option<(WriteJob, QueuedSlotGuard)>,
}

impl PendingJobs {
    fn take_state(&mut self) -> Option<StateJob> {
        self.state.take()
    }

    fn take_lane(&mut self) -> Option<(WriteJob, QueuedSlotGuard)> {
        self.lane.take()
    }
}

/// Single dequeue site for the block lane, transferring ownership of the job's
/// `queued_blocks` charge into a [`QueuedSlotGuard`] so batched jobs keep their
/// staging slot charged until their host buffers are released.
fn recv_block_lane_guarded(
    shared: &Arc<Shared>,
    blocks: &Receiver<WriteJob>,
) -> Option<(WriteJob, QueuedSlotGuard)> {
    let job = blocks.try_recv().ok()?;
    let charged = is_block_lane_data_job(&job);
    // Channel capacity freed immediately even while `QueuedSlotGuard` holds the
    // staging charge, waking `drain()` / channel-blocked callers without delay.
    shared.notify_channel_freed();
    Some((job, QueuedSlotGuard::new(Arc::clone(shared), charged)))
}

/// The state lane first: a queued state never waits behind a queued KV
/// chain (Splash keeps the state write ahead of its chain, `Cache::persist`).
fn next_job(
    shared: &Arc<Shared>,
    blocks: &Receiver<WriteJob>,
    states: &Receiver<StateJob>,
    pending: &mut PendingJobs,
) -> Option<NextJob> {
    if let Some(job) = pending.take_state() {
        return Some(NextJob::State(job));
    }
    if let Ok(job) = states.try_recv() {
        return Some(NextJob::State(job));
    }
    if let Some((job, slot)) = pending.take_lane() {
        return Some(NextJob::Lane(job, slot));
    }
    let (job, slot) = recv_block_lane_guarded(shared, blocks)?;
    Some(NextJob::Lane(job, slot))
}

#[cfg(windows)]
const WINDOWS_FLUSH_BATCH: usize = 16;

/// Cancel-safe barrier that aligns a batch's workers right before calling
/// `FlushFileBuffers` so NTFS/NVMe group-commit flushes all files together.
/// Calling [`Self::abort`] immediately releases any waiting workers if task
/// dispatch fails unexpectedly, making deadlock impossible.
#[cfg(windows)]
struct SyncGroupGate {
    state: Mutex<(usize, bool)>,
    cv: std::sync::Condvar,
}

#[cfg(windows)]
impl SyncGroupGate {
    fn new(count: usize) -> Self {
        Self {
            state: Mutex::new((count, false)),
            cv: std::sync::Condvar::new(),
        }
    }

    fn arrive_and_wait(&self) {
        let Ok(mut guard) = self.state.lock() else {
            return;
        };
        guard.0 = guard.0.saturating_sub(1);
        if guard.0 == 0 {
            self.cv.notify_all();
            return;
        }
        while guard.0 > 0 && !guard.1 {
            let Ok(next) = self.cv.wait(guard) else {
                return;
            };
            guard = next;
        }
    }

    fn abort(&self) {
        if let Ok(mut guard) = self.state.lock() {
            guard.1 = true;
            self.cv.notify_all();
        }
    }
}

#[cfg(windows)]
enum WindowsPoolTask {
    Encode {
        index: usize,
        meta: BatchJobMeta,
        block: ColdCacheBlock,
        done: SyncSender<(usize, BatchJobMeta, Result<Vec<u8>, String>)>,
    },
    WriteAndSync {
        index: usize,
        temp_path: PathBuf,
        bytes: Vec<u8>,
        size: u64,
        sync_gate: Option<Arc<SyncGroupGate>>,
        #[cfg(test)]
        sync_fault: std::io::Result<()>,
        done: SyncSender<(usize, Result<(), PersistError>)>,
    },
}

#[cfg(windows)]
fn create_exclusive_windows_path(path: &Path) -> std::io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
    };
    let mut opts = OpenOptions::new();
    opts.create_new(true).write(true);
    opts.share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE);
    opts.open(path)
}

#[cfg(windows)]
fn create_write_and_sync_temp(
    temp_path: PathBuf,
    bytes: Vec<u8>,
    size: u64,
    sync_gate: Option<Arc<SyncGroupGate>>,
    #[cfg(test)] sync_fault: std::io::Result<()>,
) -> Result<(), PersistError> {
    let prep: Result<File, PersistError> = (|| {
        let mut file = create_exclusive_windows_path(&temp_path)
            .map_err(|e| PersistError::io("create cold-cache temp file", e))?;
        file.write_all(&bytes)
            .map_err(|e| PersistError::io("write cold-cache file", e))?;
        let written = file
            .metadata()
            .map_err(|e| PersistError::io("stat cold-cache file", e))?
            .len();
        if written != size {
            return Err(format!("cold-cache object is {written} bytes, charged {size}").into());
        }
        Ok(file)
    })();
    // Release the encoded staging buffer as soon as `write_all` finishes,
    // before waiting on sibling threads or calling `FlushFileBuffers`.
    drop(bytes);
    // Always participate in the gate even on prep error so sibling threads
    // in the batch never block waiting on us.
    if let Some(gate) = sync_gate {
        gate.arrive_and_wait();
    }
    let file = prep?;
    #[cfg(test)]
    if let Err(e) = sync_fault {
        drop(file);
        return Err(PersistError::io("sync cold-cache file", e));
    }
    let res = sync_payload(&file).map_err(|e| PersistError::io("sync cold-cache file", e));
    // Close the Win32 HANDLE before signaling Phase 3 so rename/unlink never
    // encounters a sharing violation.
    drop(file);
    res
}

/// Persistent worker pool used on Windows to parallelize CPU block encoding
/// (safetensors + SHA-256 checksum) and `CreateFileW` + `WriteFile` +
/// `FlushFileBuffers` (`sync_payload`) across a batch of temp files without
/// spawning OS threads per batch. Dropped (and joined) before `ReleaseOnExit`
/// releases `shared.keep`.
#[cfg(windows)]
struct WindowsFlushPool {
    workers: Vec<SyncSender<WindowsPoolTask>>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

#[cfg(windows)]
impl WindowsFlushPool {
    fn new(worker_count: usize) -> Self {
        let mut workers = Vec::with_capacity(worker_count);
        let mut handles = Vec::with_capacity(worker_count);
        for i in 0..worker_count {
            let (tx, rx) = mpsc::sync_channel::<WindowsPoolTask>(WINDOWS_FLUSH_BATCH);
            match std::thread::Builder::new()
                .name(format!("mlx-cold-flush-{i}"))
                .spawn(move || {
                    while let Ok(task) = rx.recv() {
                        match task {
                            WindowsPoolTask::Encode {
                                index,
                                meta,
                                block,
                                done,
                            } => {
                                let res = block.validate().and_then(|()| encode_block(&block));
                                // Drop the raw `ColdCacheBlock` immediately so
                                // raw + encoded buffers are never retained
                                // together across the batch.
                                drop(block);
                                let _ = done.send((index, meta, res));
                            }
                            WindowsPoolTask::WriteAndSync {
                                index,
                                temp_path,
                                bytes,
                                size,
                                sync_gate,
                                #[cfg(test)]
                                sync_fault,
                                done,
                            } => {
                                let res = create_write_and_sync_temp(
                                    temp_path,
                                    bytes,
                                    size,
                                    sync_gate,
                                    #[cfg(test)]
                                    sync_fault,
                                );
                                let _ = done.send((index, res));
                            }
                        }
                    }
                }) {
                Ok(handle) => {
                    workers.push(tx);
                    handles.push(handle);
                }
                Err(_) => break,
            }
        }
        Self { workers, handles }
    }

    fn encode_all(
        &self,
        items: Vec<(usize, BatchJobMeta, ColdCacheBlock)>,
    ) -> Vec<(usize, BatchJobMeta, Result<Vec<u8>, String>)> {
        let total = items.len();
        if total == 0 {
            return Vec::new();
        }
        if total == 1 || self.workers.is_empty() {
            return items
                .into_iter()
                .map(|(index, meta, block)| {
                    let res = block.validate().and_then(|()| encode_block(&block));
                    drop(block);
                    (index, meta, res)
                })
                .collect();
        }
        let (done_tx, done_rx) =
            mpsc::sync_channel::<(usize, BatchJobMeta, Result<Vec<u8>, String>)>(total);
        let mut iter = items.into_iter();
        let first = iter.next();
        let mut dispatched = 0usize;
        let mut inline = Vec::new();
        for (slot, (index, meta, block)) in iter.enumerate() {
            let worker = &self.workers[slot % self.workers.len()];
            let task = WindowsPoolTask::Encode {
                index,
                meta,
                block,
                done: done_tx.clone(),
            };
            match worker.send(task) {
                Ok(()) => dispatched += 1,
                Err(mpsc::SendError(WindowsPoolTask::Encode {
                    index, meta, block, ..
                })) => {
                    inline.push((index, meta, block));
                }
                Err(_) => unreachable!(),
            }
        }
        drop(done_tx);

        let mut results = Vec::with_capacity(total);
        if let Some((index, meta, block)) = first {
            let res = block.validate().and_then(|()| encode_block(&block));
            drop(block);
            results.push((index, meta, res));
        }
        for (index, meta, block) in inline {
            let res = block.validate().and_then(|()| encode_block(&block));
            drop(block);
            results.push((index, meta, res));
        }
        for _ in 0..dispatched {
            if let Ok(item) = done_rx.recv() {
                results.push(item);
            }
        }
        results
    }

    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    fn write_and_sync_all(
        &self,
        items: Vec<(usize, PathBuf, Vec<u8>, u64, std::io::Result<()>)>,
    ) -> Vec<(usize, Result<(), PersistError>)> {
        let total = items.len();
        if total == 0 {
            return Vec::new();
        }
        if total == 1 || self.workers.is_empty() {
            return items
                .into_iter()
                .map(|(index, temp_path, bytes, size, sync_fault)| {
                    (
                        index,
                        create_write_and_sync_temp(temp_path, bytes, size, None, sync_fault),
                    )
                })
                .collect();
        }
        // Only install the group-commit gate when every item has its own
        // dedicated thread (1 writer + `self.workers.len()` workers >= `total`)
        // so one worker can never wait on a second item queued behind itself.
        let gate = (total <= self.workers.len() + 1).then(|| Arc::new(SyncGroupGate::new(total)));
        let (done_tx, done_rx) = mpsc::sync_channel::<(usize, Result<(), PersistError>)>(total);
        let mut iter = items.into_iter();
        let first = iter.next();
        let mut dispatched = 0usize;
        let mut inline = Vec::new();
        for (slot, (index, temp_path, bytes, size, sync_fault)) in iter.enumerate() {
            let worker = &self.workers[slot % self.workers.len()];
            let task = WindowsPoolTask::WriteAndSync {
                index,
                temp_path,
                bytes,
                size,
                sync_gate: gate.clone(),
                sync_fault,
                done: done_tx.clone(),
            };
            match worker.send(task) {
                Ok(()) => dispatched += 1,
                Err(mpsc::SendError(WindowsPoolTask::WriteAndSync {
                    index,
                    temp_path,
                    bytes,
                    size,
                    sync_fault,
                    ..
                })) => {
                    if let Some(g) = &gate {
                        g.abort();
                    }
                    inline.push((index, temp_path, bytes, size, sync_fault));
                }
                Err(_) => unreachable!(),
            }
        }
        drop(done_tx);

        let mut results = Vec::with_capacity(total);
        if let Some((index, temp_path, bytes, size, sync_fault)) = first {
            let g = if inline.is_empty() { gate } else { None };
            results.push((
                index,
                create_write_and_sync_temp(temp_path, bytes, size, g, sync_fault),
            ));
        }
        for (index, temp_path, bytes, size, sync_fault) in inline {
            results.push((
                index,
                create_write_and_sync_temp(temp_path, bytes, size, None, sync_fault),
            ));
        }
        for _ in 0..dispatched {
            if let Ok(item) = done_rx.recv() {
                results.push(item);
            }
        }
        results
    }

    #[cfg(not(test))]
    fn write_and_sync_all(
        &self,
        items: Vec<(usize, PathBuf, Vec<u8>, u64)>,
    ) -> Vec<(usize, Result<(), PersistError>)> {
        let total = items.len();
        if total == 0 {
            return Vec::new();
        }
        if total == 1 || self.workers.is_empty() {
            return items
                .into_iter()
                .map(|(index, temp_path, bytes, size)| {
                    (
                        index,
                        create_write_and_sync_temp(temp_path, bytes, size, None),
                    )
                })
                .collect();
        }
        let gate = (total <= self.workers.len() + 1).then(|| Arc::new(SyncGroupGate::new(total)));
        let (done_tx, done_rx) = mpsc::sync_channel::<(usize, Result<(), PersistError>)>(total);
        let mut iter = items.into_iter();
        let first = iter.next();
        let mut dispatched = 0usize;
        let mut inline = Vec::new();
        for (slot, (index, temp_path, bytes, size)) in iter.enumerate() {
            let worker = &self.workers[slot % self.workers.len()];
            let task = WindowsPoolTask::WriteAndSync {
                index,
                temp_path,
                bytes,
                size,
                sync_gate: gate.clone(),
                done: done_tx.clone(),
            };
            match worker.send(task) {
                Ok(()) => dispatched += 1,
                Err(mpsc::SendError(WindowsPoolTask::WriteAndSync {
                    index,
                    temp_path,
                    bytes,
                    size,
                    ..
                })) => {
                    if let Some(g) = &gate {
                        g.abort();
                    }
                    inline.push((index, temp_path, bytes, size));
                }
                Err(_) => unreachable!(),
            }
        }
        drop(done_tx);

        let mut results = Vec::with_capacity(total);
        if let Some((index, temp_path, bytes, size)) = first {
            let g = if inline.is_empty() { gate } else { None };
            results.push((index, create_write_and_sync_temp(temp_path, bytes, size, g)));
        }
        for (index, temp_path, bytes, size) in inline {
            results.push((
                index,
                create_write_and_sync_temp(temp_path, bytes, size, None),
            ));
        }
        for _ in 0..dispatched {
            if let Ok(item) = done_rx.recv() {
                results.push(item);
            }
        }
        results
    }
}

#[cfg(windows)]
impl Drop for WindowsFlushPool {
    fn drop(&mut self) {
        self.workers.clear();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

#[cfg(windows)]
struct BatchJobMeta {
    key: ColdCacheKey,
    room: MakeRoom,
    tracked_done: Option<Sender<Landed>>,
    slot: Option<QueuedSlotGuard>,
}

#[cfg(windows)]
impl BatchJobMeta {
    fn key(&self) -> ColdCacheKey {
        self.key
    }

    fn room(&self) -> MakeRoom {
        self.room
    }

    fn is_tracked(&self) -> bool {
        self.tracked_done.is_some()
    }

    fn release_slot(&mut self) {
        self.slot.take();
    }

    fn finish_tracked(mut self, ok: bool) -> bool {
        self.release_slot();
        match self.tracked_done.take() {
            None => false,
            Some(done) => {
                let _ = done.send(Landed::Block { key: self.key, ok });
                true
            }
        }
    }
}

#[cfg(windows)]
enum BatchBlockJob {
    Untracked {
        block: ColdCacheBlock,
        slot: QueuedSlotGuard,
    },
    Tracked {
        job: Box<TrackedBlock>,
        slot: QueuedSlotGuard,
    },
}

#[cfg(windows)]
impl BatchBlockJob {
    fn key(&self) -> ColdCacheKey {
        match self {
            Self::Untracked { block, .. } => block.key,
            Self::Tracked { job, .. } => job.block.key,
        }
    }

    fn is_tracked(&self) -> bool {
        matches!(self, Self::Tracked { .. })
    }

    fn into_parts(self) -> (BatchJobMeta, ColdCacheBlock) {
        match self {
            Self::Untracked { block, slot } => (
                BatchJobMeta {
                    key: block.key,
                    room: MakeRoom::Evict,
                    tracked_done: None,
                    slot: Some(slot),
                },
                block,
            ),
            Self::Tracked { job, slot } => {
                let TrackedBlock { block, room, done } = *job;
                (
                    BatchJobMeta {
                        key: block.key,
                        room,
                        tracked_done: Some(done),
                        slot: Some(slot),
                    },
                    block,
                )
            }
        }
    }
}

#[cfg(windows)]
fn commit_synced_temp(
    shared: &Shared,
    key: ColdCacheKey,
    group: ColdGroup,
    temp: &str,
    destination: &str,
    size: u64,
) -> Result<(), PersistError> {
    let mut index = shared
        .index
        .lock()
        .map_err(|_| "cold-cache index mutex poisoned".to_string())?;
    {
        #[cfg(test)]
        let injected = shared.maybe_fail_persist(PersistFaultStage::Rename);
        #[cfg(not(test))]
        let injected: std::io::Result<()> = Ok(());
        injected
            .and_then(|()| {
                rename_replace_windows_inner(
                    &shared.root.path.join(temp),
                    &shared.root.path.join(destination),
                    true,
                )
            })
            .map_err(|e| PersistError::io("commit cold-cache file", e))?;
    }
    #[cfg(test)]
    if let Ok(mut log) = shared.commit_log.lock() {
        log.push(key);
    }
    if let Some(old) = index.insert_entry(
        key,
        IndexEntry {
            group,
            file_name: destination.to_string(),
            segment: None,
            size,
            last_access: now_tick(),
        },
    ) {
        index.total_bytes = index.total_bytes.saturating_sub(old.size);
    }
    index.total_bytes = index.total_bytes.saturating_add(size);
    drop(index);
    {
        #[cfg(test)]
        let injected = shared.maybe_fail_persist(PersistFaultStage::SyncDir);
        #[cfg(not(test))]
        let injected: std::io::Result<()> = Ok(());
        injected
            .and_then(|()| shared.sync())
            .map_err(|e| PersistError::io("sync cold-cache directory", e))?;
    }
    shared
        .stats
        .bytes_written
        .fetch_add(size, Ordering::Relaxed);
    Ok(())
}

/// On Windows, greedily batch contiguous distinct-key `Block`/`Tracked` jobs
/// already sitting in `blocks` (up to [`WINDOWS_FLUSH_BATCH`]), encode and
/// immediately drop raw `ColdCacheBlock`s in Phase 0, reserve room/temps in
/// Phase 1, run `CreateFileW` + `WriteFile` + `FlushFileBuffers` (`sync_payload`)
/// in parallel across [`WindowsFlushPool`] in Phase 2 (closing every handle
/// before returning), and commit (rename + index publish + ack) in exact FIFO
/// order in Phase 3. Every batched job keeps its `queued_blocks` slot charged
/// via [`QueuedSlotGuard`] until its staging buffer is released, bounding live
/// host staging memory to `queue_depth` blocks. Single-item batches run the
/// existing single-job path directly.
#[cfg(windows)]
fn persist_block_or_batch_windows(
    shared: &Arc<Shared>,
    blocks: &Receiver<WriteJob>,
    states: &Receiver<StateJob>,
    pending: &mut PendingJobs,
    flush_pool: &mut Option<WindowsFlushPool>,
    first: BatchBlockJob,
    failed: &mut bool,
) {
    use std::collections::VecDeque;

    debug_assert!(pending.state.is_none() && pending.lane.is_none());

    let mut seen_keys = HashSet::with_capacity(WINDOWS_FLUSH_BATCH);
    seen_keys.insert(first.key());
    let mut jobs = VecDeque::with_capacity(WINDOWS_FLUSH_BATCH);
    jobs.push_back(first);

    while jobs.len() < WINDOWS_FLUSH_BATCH {
        if shared.stopped.load(Ordering::Acquire) {
            break;
        }
        if let Ok(state_job) = states.try_recv() {
            pending.state = Some(state_job);
            break;
        }
        let Some((next, slot)) = recv_block_lane_guarded(shared, blocks) else {
            break;
        };
        match next {
            WriteJob::Block(block) if seen_keys.insert(block.key) => {
                jobs.push_back(BatchBlockJob::Untracked { block, slot });
            }
            WriteJob::Tracked(job) if seen_keys.insert(job.block.key) => {
                jobs.push_back(BatchBlockJob::Tracked { job, slot });
            }
            other => {
                pending.lane = Some((other, slot));
                break;
            }
        }
    }

    if jobs.len() == 1 {
        let Some(job) = jobs.pop_front() else {
            return;
        };
        match job {
            BatchBlockJob::Untracked { block, slot } => {
                // Single-job path matches Unix/macOS dequeue semantics before
                // persisting the one block.
                drop(slot);
                if persist_block(shared, &block).is_err() {
                    shared.stats.write_errors.fetch_add(1, Ordering::Relaxed);
                    *failed = true;
                }
            }
            BatchBlockJob::Tracked { job, slot } => {
                drop(slot);
                let ok = persist_tracked(shared, || persist_block_in(shared, &job.block, job.room));
                if !ok {
                    shared.stats.write_errors.fetch_add(1, Ordering::Relaxed);
                    *failed = true;
                }
                let _ = job.done.send(Landed::Block {
                    key: job.block.key,
                    ok,
                });
                wake_after_landing(shared);
            }
        }
        return;
    }

    struct EncodedBatchJob {
        meta: BatchJobMeta,
        encoded: Option<Result<Vec<u8>, String>>,
    }

    // Phase 0 (parallel CPU validate + safetensors/SHA-256 encode on the
    // worker pool): pure host computation with zero disk or index access.
    // Raw `ColdCacheBlock` payloads are dropped immediately after encoding so
    // raw and encoded buffers are never retained together.
    let initial_tracked_failed = shared.tracked_failed.load(Ordering::Acquire);
    let total_jobs = jobs.len();
    let mut encoded_slots: Vec<Option<EncodedBatchJob>> = (0..total_jobs).map(|_| None).collect();
    let mut to_encode: Vec<(usize, BatchJobMeta, ColdCacheBlock)> = Vec::with_capacity(total_jobs);
    for (idx, job) in jobs.into_iter().enumerate() {
        let is_tracked = job.is_tracked();
        let (mut meta, block) = job.into_parts();
        if is_tracked && initial_tracked_failed {
            drop(block);
            meta.release_slot();
            encoded_slots[idx] = Some(EncodedBatchJob {
                meta,
                encoded: None,
            });
        } else {
            to_encode.push((idx, meta, block));
        }
    }
    let pool_workers = shared
        .queue_depth
        .min(WINDOWS_FLUSH_BATCH)
        .saturating_sub(1);
    if !to_encode.is_empty() {
        let pool = flush_pool.get_or_insert_with(|| WindowsFlushPool::new(pool_workers));
        for (idx, meta, res) in pool.encode_all(to_encode) {
            encoded_slots[idx] = Some(EncodedBatchJob {
                meta,
                encoded: Some(res),
            });
        }
    }
    let mut encoded_jobs: VecDeque<EncodedBatchJob> = encoded_slots.into_iter().flatten().collect();

    enum Phase1Item {
        Prepared {
            meta: BatchJobMeta,
            temp: String,
            destination: String,
            size: u64,
            payload: Option<(PathBuf, Vec<u8>)>,
            sync_result: Result<(), PersistError>,
        },
        Failed {
            meta: BatchJobMeta,
            poison_tracked: bool,
        },
    }

    while !encoded_jobs.is_empty() {
        // Phase 1 (sequential, writer thread): check room/evict across
        // uncommitted temps and reserve temp filenames in exact FIFO order.
        // Track `batch_tracked_failed` locally so a Phase-1 failure on a LATER
        // tracked job never poisons an EARLIER tracked job in the same
        // sub-batch before Phase 3 commits FIFO.
        let mut sub_batch: Vec<Phase1Item> = Vec::with_capacity(encoded_jobs.len());
        let mut batch_reserved: Vec<(ColdCacheKey, u64)> = Vec::with_capacity(encoded_jobs.len());
        let mut batch_tracked_failed = shared.tracked_failed.load(Ordering::Acquire);

        while let Some(EncodedBatchJob {
            mut meta,
            encoded: pre_encoded,
        }) = encoded_jobs.pop_front()
        {
            if meta.is_tracked() && batch_tracked_failed {
                drop(pre_encoded);
                meta.release_slot();
                sub_batch.push(Phase1Item::Failed {
                    meta,
                    poison_tracked: false,
                });
                continue;
            }
            let encoded = pre_encoded
                .unwrap_or_else(|| Err("skipped tracked block after earlier failure".to_string()));
            let bytes = match encoded {
                Ok(bytes) => bytes,
                Err(_) => {
                    let poison = meta.is_tracked();
                    if poison {
                        batch_tracked_failed = true;
                    }
                    meta.release_slot();
                    sub_batch.push(Phase1Item::Failed {
                        meta,
                        poison_tracked: poison,
                    });
                    continue;
                }
            };
            let key = meta.key();
            let size = bytes.len() as u64;
            let mut ran_eviction = false;
            let room_res = match meta.room() {
                MakeRoom::Evict => {
                    // Only batch writes that already fit without eviction. If
                    // this write needs eviction:
                    //  - When earlier uncommitted items are already in
                    //    `sub_batch`, defer this write so the preceding batch
                    //    settles (syncs, commits, and updates
                    //    `shared.tracked_failed`) before any eviction runs.
                    //  - Otherwise (`batch_reserved.is_empty()`), run eviction
                    //    and execute this write solo so a failed tracked write
                    //    never causes evictions for later discarded writes.
                    if refuse_unless_room_with_reserved(shared, Some(key), size, &batch_reserved)
                        .is_ok()
                    {
                        Ok(())
                    } else if !batch_reserved.is_empty() {
                        encoded_jobs.push_front(EncodedBatchJob {
                            meta,
                            encoded: Some(Ok(bytes)),
                        });
                        break;
                    } else {
                        ran_eviction = true;
                        evict_for_write_for(shared, Some(key), size).map_err(PersistError::space)
                    }
                }
                MakeRoom::Refuse => {
                    refuse_unless_room_with_reserved(shared, Some(key), size, &batch_reserved)
                        .map_err(PersistError::space)
                }
            };
            if room_res.is_err() {
                if !batch_reserved.is_empty() {
                    // Uncommitted earlier items in this sub-batch consumed
                    // quota/reserve headroom; flush & commit them first, then
                    // retry this job with zero batch overhead (reusing its
                    // encoded buffer).
                    encoded_jobs.push_front(EncodedBatchJob {
                        meta,
                        encoded: Some(Ok(bytes)),
                    });
                    break;
                }
                // Genuine space/quota refusal on the first item (`space == true`,
                // so never poisons `tracked_failed`).
                drop(bytes);
                meta.release_slot();
                sub_batch.push(Phase1Item::Failed {
                    meta,
                    poison_tracked: false,
                });
                continue;
            }

            let destination = object_file_name(&key, ColdGroup::Kv);
            let temp = format!(
                ".{}.{}.{}.tmp",
                key.to_hex(),
                std::process::id(),
                now_tick()
            );
            #[cfg(test)]
            if let Err(err) = shared.maybe_fail_persist(PersistFaultStage::CreateTemp) {
                let error = PersistError::io("create cold-cache temp file", err);
                let poison = meta.is_tracked() && !error.space;
                if poison {
                    batch_tracked_failed = true;
                }
                drop(bytes);
                meta.release_slot();
                sub_batch.push(Phase1Item::Failed {
                    meta,
                    poison_tracked: poison,
                });
                continue;
            }

            let temp_path = shared.root.path.join(&temp);
            batch_reserved.push((key, size));
            sub_batch.push(Phase1Item::Prepared {
                meta,
                temp,
                destination,
                size,
                payload: Some((temp_path, bytes)),
                sync_result: Err(PersistError::from(
                    "flush worker exited before completing sync".to_string(),
                )),
            });
            if ran_eviction {
                // Execute an evicting write solo through Phase 2 & Phase 3 so
                // `shared.tracked_failed` is settled before any subsequent
                // write is checked or allowed to evict.
                break;
            }
        }

        // Phase 2 (parallel `create_exclusive` + `write_all` + `stat` +
        // `FlushFileBuffers` across `WindowsFlushPool`): evaluate test
        // `SyncPayload` fault hooks in deterministic FIFO order up front, then
        // create, write, sync, and close every Win32 file handle concurrently
        // before entering Phase 3.
        #[cfg(test)]
        let flush_results = {
            let mut to_write = Vec::with_capacity(sub_batch.len());
            for (idx, item) in sub_batch.iter_mut().enumerate() {
                if let Phase1Item::Prepared { payload, size, .. } = item {
                    let sync_fault = shared.maybe_fail_persist(PersistFaultStage::SyncPayload);
                    if let Some((temp_path, bytes)) = payload.take() {
                        to_write.push((idx, temp_path, bytes, *size, sync_fault));
                    }
                }
            }
            if to_write.len() >= 2 {
                let pool = flush_pool.get_or_insert_with(|| WindowsFlushPool::new(pool_workers));
                pool.write_and_sync_all(to_write)
            } else {
                to_write
                    .into_iter()
                    .map(|(idx, temp_path, bytes, size, sync_fault)| {
                        (
                            idx,
                            create_write_and_sync_temp(temp_path, bytes, size, None, sync_fault),
                        )
                    })
                    .collect()
            }
        };
        #[cfg(not(test))]
        let flush_results = {
            let mut to_write = Vec::with_capacity(sub_batch.len());
            for (idx, item) in sub_batch.iter_mut().enumerate() {
                if let Phase1Item::Prepared { payload, size, .. } = item
                    && let Some((temp_path, bytes)) = payload.take()
                {
                    to_write.push((idx, temp_path, bytes, *size));
                }
            }
            if to_write.len() >= 2 {
                let pool = flush_pool.get_or_insert_with(|| WindowsFlushPool::new(pool_workers));
                pool.write_and_sync_all(to_write)
            } else {
                to_write
                    .into_iter()
                    .map(|(idx, temp_path, bytes, size)| {
                        (
                            idx,
                            create_write_and_sync_temp(temp_path, bytes, size, None),
                        )
                    })
                    .collect()
            }
        };
        for (idx, res) in flush_results {
            if let Some(Phase1Item::Prepared { sync_result, .. }) = sub_batch.get_mut(idx) {
                *sync_result = res;
            }
        }

        // Phase 3 (sequential, writer thread, exact FIFO order):
        // Rename + publish synced temps, unlink failed/poisoned temps, update
        // `write_errors` / `failed` / `tracked_failed`, release each item's
        // staging slot guard, and send `Landed` acks.
        let mut any_tracked = false;
        for item in sub_batch {
            match item {
                Phase1Item::Failed {
                    meta,
                    poison_tracked,
                } => {
                    if poison_tracked {
                        shared.tracked_failed.store(true, Ordering::Release);
                    }
                    shared.stats.write_errors.fetch_add(1, Ordering::Relaxed);
                    *failed = true;
                    any_tracked |= meta.finish_tracked(false);
                }
                Phase1Item::Prepared {
                    meta,
                    temp,
                    destination,
                    size,
                    sync_result,
                    ..
                } => match sync_result {
                    Err(error) => {
                        let _ = shared.root.unlink(&temp);
                        if meta.is_tracked() && !error.space {
                            shared.tracked_failed.store(true, Ordering::Release);
                        }
                        shared.stats.write_errors.fetch_add(1, Ordering::Relaxed);
                        *failed = true;
                        any_tracked |= meta.finish_tracked(false);
                    }
                    Ok(())
                        if meta.is_tracked() && shared.tracked_failed.load(Ordering::Acquire) =>
                    {
                        let _ = shared.root.unlink(&temp);
                        shared.stats.write_errors.fetch_add(1, Ordering::Relaxed);
                        *failed = true;
                        any_tracked |= meta.finish_tracked(false);
                    }
                    Ok(()) => {
                        let key = meta.key();
                        match commit_synced_temp(
                            shared,
                            key,
                            ColdGroup::Kv,
                            &temp,
                            &destination,
                            size,
                        ) {
                            Ok(()) => {
                                any_tracked |= meta.finish_tracked(true);
                            }
                            Err(error) => {
                                let _ = shared.root.unlink(&temp);
                                if meta.is_tracked() && !error.space {
                                    shared.tracked_failed.store(true, Ordering::Release);
                                }
                                shared.stats.write_errors.fetch_add(1, Ordering::Relaxed);
                                *failed = true;
                                any_tracked |= meta.finish_tracked(false);
                            }
                        }
                    }
                },
            }
        }
        if any_tracked {
            wake_after_landing(shared);
        }

        if !encoded_jobs.is_empty() && shared.stopped.load(Ordering::Acquire) {
            let mut refused_tracked = false;
            while let Some(EncodedBatchJob { meta, encoded }) = encoded_jobs.pop_front() {
                drop(encoded);
                refused_tracked |= meta.finish_tracked(false);
            }
            if refused_tracked {
                wake_after_landing(shared);
            }
            return;
        }
    }
}

fn wake_after_landing(shared: &Shared) {
    let wake = shared
        .landing_wake
        .lock()
        .ok()
        .and_then(|slot| slot.clone());
    if let Some(wake) = wake {
        wake();
    }
}

enum SegmentBatchJob {
    Untracked {
        block: ColdCacheBlock,
        slot: QueuedSlotGuard,
    },
    Tracked {
        job: Box<TrackedBlock>,
        slot: QueuedSlotGuard,
    },
}

impl SegmentBatchJob {
    fn key(&self) -> ColdCacheKey {
        match self {
            Self::Untracked { block, .. } => block.key,
            Self::Tracked { job, .. } => job.block.key,
        }
    }

    fn room(&self) -> MakeRoom {
        match self {
            Self::Untracked { .. } => MakeRoom::Evict,
            Self::Tracked { job, .. } => job.room,
        }
    }

    fn est_slot_bytes(&self) -> u64 {
        let enc = match self {
            Self::Untracked { block, .. } => block.encoded_len(),
            Self::Tracked { job, .. } => job.block.encoded_len(),
        };
        usize::try_from(enc)
            .ok()
            .and_then(segment::record_slot_bytes)
            .unwrap_or(u64::MAX)
    }
}

struct PreparedSegmentRecord {
    key: ColdCacheKey,
    payload_len: u64,
    slot_bytes: u64,
    last_access: u128,
    buf: aligned_io::AlignedIoBuf,
    tracked_done: Option<Sender<Landed>>,
    slot: QueuedSlotGuard,
}

/// RAII guard keeping `index.segments.active_seg_busy = true` across
/// lock-dropped active-segment I/O (`pwritev` / `pwrite` + `fsync`),
/// guaranteeing the flag is always cleared on normal completion, early return,
/// or panic unwind.
struct ActiveSegBusyGuard<'a> {
    shared: &'a Shared,
    active: bool,
}

impl<'a> ActiveSegBusyGuard<'a> {
    fn new(shared: &'a Shared, index: &mut CacheIndex) -> Self {
        index.segments.active_seg_busy = true;
        Self {
            shared,
            active: true,
        }
    }

    fn clear_with_index(mut self, index: &mut CacheIndex) {
        index.segments.active_seg_busy = false;
        self.active = false;
    }
}

impl Drop for ActiveSegBusyGuard<'_> {
    fn drop(&mut self) {
        if self.active
            && let Ok(mut index) = self.shared.index.lock()
        {
            index.segments.active_seg_busy = false;
        }
    }
}

/// Verifies that an active segment handle is still linked at its expected
/// canonical name in `root` (protecting against appending into an externally
/// unlinked or replaced inode).
fn active_segment_is_intact_in(root: &RootDir, file_name: &str, file: &File) -> bool {
    if !aligned_io::file_is_still_linked(file) {
        return false;
    }
    match (open_identity(file), root.stat_identity(file_name)) {
        (Some(open_id), Some((path_id, EntryKind::Regular))) => open_id == path_id,
        (None, _) => true,
        (Some(_), _) => false,
    }
}

fn active_segment_is_intact(shared: &Shared, file_name: &str, file: &File) -> bool {
    active_segment_is_intact_in(&shared.root, file_name, file)
}

/// Safely unlink a `.coldseg` segment ONLY after verifying:
/// 1. We hold the per-open-file-description exclusive lock (`flock`/`LockFileEx`),
/// 2. If the file is already absent (`ErrorKind::NotFound`), treat as cleared,
/// 3. Otherwise, the canonical path still names our exact open inode AND no
///    committed record was appended past `seg.write_cursor` by another manager,
/// 4. The on-disk unlink actually succeeds (`clear_entry`) BEFORE releasing
///    the lock or returning `true`.
///
/// On failure (`false`), any lock newly acquired by this call is released so
/// sealed segments stay unlocked while active segments retain their lock.
fn try_unlink_verified_segment(
    shared_opt: Option<&Shared>,
    root: &RootDir,
    seg: &mut segment::SegmentMeta,
) -> bool {
    let had_lock = seg.holds_lock;
    if !seg.try_acquire_exclusive_lock() {
        return false;
    }
    let release_if_acquired = |seg: &mut segment::SegmentMeta| {
        if !had_lock {
            seg.release_exclusive_lock();
        }
    };

    let kind = match root.stat_identity_result(&seg.file_name) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            seg.seal();
            return true;
        }
        Err(_) => {
            release_if_acquired(seg);
            return false;
        }
        Ok((path_id, EntryKind::Regular)) => {
            if !aligned_io::file_is_still_linked(&seg.file)
                || open_identity(&seg.file).is_some_and(|open_id| open_id != path_id)
            {
                release_if_acquired(seg);
                return false;
            }
            EntryKind::Regular
        }
        Ok(_) => {
            release_if_acquired(seg);
            return false;
        }
    };

    let Ok(meta) = seg.file.metadata() else {
        release_if_acquired(seg);
        return false;
    };
    if !segment::tail_has_no_committed_record(&seg.file, seg.write_cursor, meta.len()) {
        release_if_acquired(seg);
        return false;
    }

    #[cfg(test)]
    if let Some(shared) = shared_opt
        && let Ok(hook) = shared.segment_unlink_fault_hook.lock()
        && let Some(hook) = hook.as_ref()
        && hook(&seg.file_name)
    {
        release_if_acquired(seg);
        return false;
    }
    #[cfg(not(test))]
    let _ = shared_opt;

    if !clear_entry(root, &seg.file_name, kind) {
        release_if_acquired(seg);
        return false;
    }
    seg.seal();
    true
}

/// Drops an externally unlinked/replaced segment from the in-memory index,
/// subtracting its `write_cursor` from `total_bytes`, pruning all entries
/// pointing to `seg_id`, and clearing `active_seg_id` / `active_seg_busy` ONLY
/// when `seg_id` was the active segment.
fn drop_missing_segment(index: &mut CacheIndex, seg_id: u64) {
    if index.segments.active_seg_id == Some(seg_id) {
        index.segments.active_seg_id = None;
        index.segments.active_seg_busy = false;
    }
    if let Some(mut seg) = index.segments.segments.remove(&seg_id) {
        seg.seal();
        index.total_bytes = index.total_bytes.saturating_sub(seg.write_cursor);
        for key in &seg.live_keys {
            if index
                .entries
                .get(key)
                .is_some_and(|e| e.segment.is_some_and(|loc| loc.seg_id == seg_id))
            {
                index.remove_entry(key);
            }
        }
        index.segments.on_segment_removed(seg_id);
    }
}

/// Drops an externally unlinked/replaced active segment from the in-memory
/// index so subsequent writes rotate cleanly to a fresh linked segment.
fn abandon_unlinked_active_segment(index: &mut CacheIndex, seg_id: u64) {
    drop_missing_segment(index, seg_id);
}

/// Stage Page 0 (`MLXCSEG1`) + the initial record slices into a private
/// `.seg-{id}.{pid}.{nonce}.tmp` file (`F_NOCACHE` + `F_RDAHEAD=0`), acquire a
/// non-blocking exclusive active-writer `flock` BEFORE publishing, `fsync` it,
/// and atomically publish it under its final `seg-{id:016x}.coldseg` name via
/// `link_noclobber` + `unlink(temp)` + directory `fsync`.
///
/// The returned `File` STILL holds the exclusive active-writer lock; the caller
/// must release it via [`segment::SegmentMeta::seal`] / [`aligned_io::unlock_segment`]
/// once the segment is sealed or full.
///
/// `prealloc_bytes` MUST be bounded to the already-admitted extent (`header +
/// payload_slot_bytes`) so preallocation can never breach `quota_bytes` or
/// `reserve_bytes`.
fn stage_and_publish_segment_inner(
    shared_opt: Option<&Shared>,
    root: &RootDir,
    mut alloc_id_nonce: impl FnMut(u128) -> Result<(u64, u64), PersistError>,
    prealloc_bytes: u64,
    record_slices: &[&[u8]],
    payload_slot_bytes: u64,
    #[allow(unused_variables)] fire_sync_hook: bool,
) -> Result<(u64, String, File, u128, bool), PersistError> {
    let created_ns = now_tick();
    let (mut seg_id, nonce) = alloc_id_nonce(created_ns)?;
    let pid = std::process::id();
    let temp_name = segment::segment_temp_file_name(seg_id, pid, nonce);
    let file = root
        .create_segment_exclusive(&temp_name)
        .map_err(|e| PersistError::io("create staged cold-cache segment", e))?;

    // Acquire exclusive per-open-file-description lock BEFORE publishing
    // under `.coldseg` so no concurrent manager/process can ever evict this
    // segment while we remain its active writer.
    let holds_lock = aligned_io::try_lock_segment_exclusive(&file);

    let publish_res: Result<(u64, String), PersistError> = (|| {
        #[cfg(test)]
        if let Some(shared) = shared_opt {
            shared
                .last_segment_prealloc_bytes
                .store(prealloc_bytes, Ordering::Relaxed);
        }
        aligned_io::preallocate_segment_range(&file, 0, prealloc_bytes);
        let header = segment::encode_segment_header(seg_id, created_ns)
            .map_err(|e| PersistError::io("encode cold-cache segment header", e))?;
        let mut all_slices: Vec<&[u8]> = Vec::with_capacity(1 + record_slices.len());
        all_slices.push(header.as_slice());
        all_slices.extend_from_slice(record_slices);
        aligned_io::pwritev_all(&file, 0, &all_slices)
            .map_err(|e| PersistError::io("write staged cold-cache segment", e))?;
        #[cfg(test)]
        if fire_sync_hook && let Some(shared) = shared_opt {
            shared
                .maybe_fail_persist(PersistFaultStage::SyncPayload)
                .map_err(|e| PersistError::io("sync staged cold-cache segment", e))?;
        }
        sync_payload(&file).map_err(|e| PersistError::io("sync staged cold-cache segment", e))?;

        let mut published_name = None;
        for _ in 0..8 {
            let final_name = segment::segment_file_name(seg_id);
            match root.link_noclobber(&temp_name, &final_name) {
                Ok(()) => {
                    published_name = Some(final_name);
                    break;
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                    // Cross-process `seg_id` collision: pick a fresh ID,
                    // rewrite Page 0 header so header `seg_id` matches filename,
                    // re-sync, and retry.
                    let next_ns = now_tick();
                    seg_id = alloc_id_nonce(next_ns)?.0;
                    let new_header = segment::encode_segment_header(seg_id, created_ns)
                        .map_err(|e| PersistError::io("re-encode cold-cache segment header", e))?;
                    aligned_io::pwrite_all(&file, 0, new_header.as_slice())
                        .map_err(|e| PersistError::io("rewrite cold-cache segment header", e))?;
                    sync_payload(&file)
                        .map_err(|e| PersistError::io("resync cold-cache segment header", e))?;
                }
                Err(err) => {
                    return Err(PersistError::io("publish cold-cache segment", err));
                }
            }
        }
        let Some(final_name) = published_name else {
            return Err("exhausted segment ID retries on publish collision"
                .to_string()
                .into());
        };
        let _ = root.unlink(&temp_name);
        let dir_sync_res = {
            #[cfg(test)]
            let injected = if fire_sync_hook && let Some(shared) = shared_opt {
                shared.maybe_fail_persist(PersistFaultStage::SyncDir)
            } else {
                Ok(())
            };
            #[cfg(not(test))]
            let injected: std::io::Result<()> = Ok(());
            injected.and_then(|()| shared_opt.map_or_else(|| root.sync(), Shared::sync))
        };
        if let Err(err) = dir_sync_res {
            // Roll back the published `.coldseg` name while we still hold the
            // exclusive lock on `file`, so a failed directory sync never leaves
            // an unindexed segment behind on disk to reappear on restart.
            let _ = root.unlink(&final_name);
            return Err(PersistError::io(
                "sync cold-cache directory for segment",
                err,
            ));
        }
        aligned_io::fadvise_dontneed(
            &file,
            0,
            segment::SEGMENT_HEADER_BYTES.saturating_add(payload_slot_bytes),
        );
        Ok((seg_id, final_name))
    })();

    match publish_res {
        Ok((final_id, final_name)) => Ok((final_id, final_name, file, created_ns, holds_lock)),
        Err(err) => {
            if holds_lock {
                aligned_io::unlock_segment(&file);
            }
            drop(file);
            let _ = root.unlink(&temp_name);
            Err(err)
        }
    }
}

fn stage_and_publish_segment(
    shared: &Shared,
    prealloc_bytes: u64,
    record_slices: &[&[u8]],
    payload_slot_bytes: u64,
    fire_sync_hook: bool,
) -> Result<(u64, String, File, u128, bool), PersistError> {
    stage_and_publish_segment_inner(
        Some(shared),
        &shared.root,
        |ns| {
            let mut index = shared
                .index
                .lock()
                .map_err(|_| "cold-cache index mutex poisoned".to_string())?;
            let id = index.segments.allocate_unique_seg_id(ns);
            let nonce = index.segments.next_temp_nonce();
            Ok((id, nonce))
        },
        prealloc_bytes,
        record_slices,
        payload_slot_bytes,
        fire_sync_hook,
    )
}

fn stage_and_publish_segment_locked(
    shared_opt: Option<&Shared>,
    root: &RootDir,
    table: &mut segment::SegmentTable,
    prealloc_bytes: u64,
    record_slices: &[&[u8]],
    payload_slot_bytes: u64,
) -> Result<(u64, String, File, u128, bool), PersistError> {
    stage_and_publish_segment_inner(
        shared_opt,
        root,
        |ns| {
            let id = table.allocate_unique_seg_id(ns);
            let nonce = table.next_temp_nonce();
            Ok((id, nonce))
        },
        prealloc_bytes,
        record_slices,
        payload_slot_bytes,
        false,
    )
}

/// Crash-safely reclaims a closed sink cycle (`|cycle_ids| >= 2`) of `.coldseg`
/// segments whose mutual `tombstone_deps` prevent acyclic reaping/eviction:
///
/// 1. Acquires `LOCK_EX` and validates canonical inode + unchanged tail for
///    EVERY segment in `cycle_ids` upfront (aborting with all newly acquired
///    locks released if any segment is active/grown/locked elsewhere).
/// 2. When `suppressed_keys` (dead keys with data records inside `cycle_ids`)
///    is non-empty, stages + `fsync`s + atomically publishes a temporary
///    covering tombstone segment `S_cover` BEFORE unlinking any segment in
///    `cycle_ids`, so a crash mid-unlink can never revive a deleted key.
/// 3. Unlinks every segment in `cycle_ids` (under `index -> held` when running
///    live eviction so held keys can never be evicted).
/// 4. If all segments in `cycle_ids` were unlinked: syncs the directory before
///    unlinking `S_cover`. On partial unlink or sync failure, keeps `S_cover`
///    indexed (sealed, unlocked) with accurate `tombstone_deps` on surviving
///    members, breaking the cycle into an acyclic DAG with zero resurrection.
#[allow(clippy::too_many_arguments)]
fn reclaim_segment_cycle(
    shared_opt: Option<&Shared>,
    root: &RootDir,
    index: &mut CacheIndex,
    mut unclearable: Option<&mut HashSet<ColdCacheKey>>,
    unclearable_segs: &mut HashSet<u64>,
    cycle_ids: &[u64],
    update_total_bytes: bool,
    reserve_headroom: Option<u64>,
) -> bool {
    if cycle_ids.len() < 2 {
        return false;
    }

    // Step 1: Lock and verify every segment in the cycle upfront.
    struct VerifiedMember {
        id: u64,
        file_name: String,
        kind: Option<EntryKind>,
        had_lock: bool,
    }
    let mut verified: Vec<VerifiedMember> = Vec::with_capacity(cycle_ids.len());
    let release_new_locks = |index: &mut CacheIndex, members: &[VerifiedMember]| {
        for m in members {
            if !m.had_lock
                && let Some(seg) = index.segments.segments.get_mut(&m.id)
            {
                seg.release_exclusive_lock();
            }
        }
    };

    for &id in cycle_ids {
        if index.segments.is_busy_active(id) || unclearable_segs.contains(&id) {
            release_new_locks(index, &verified);
            unclearable_segs.insert(id);
            return false;
        }
        let Some(seg) = index.segments.segments.get_mut(&id) else {
            release_new_locks(index, &verified);
            return false;
        };
        let had_lock = seg.holds_lock;
        if !seg.try_acquire_exclusive_lock() {
            release_new_locks(index, &verified);
            unclearable_segs.insert(id);
            return false;
        }
        let kind = match root.stat_identity_result(&seg.file_name) {
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
            Err(_) => {
                if !had_lock {
                    seg.release_exclusive_lock();
                }
                release_new_locks(index, &verified);
                unclearable_segs.insert(id);
                return false;
            }
            Ok((path_id, EntryKind::Regular)) => {
                let intact = aligned_io::file_is_still_linked(&seg.file)
                    && open_identity(&seg.file).is_none_or(|open_id| open_id == path_id);
                let tail_ok = intact
                    && seg.file.metadata().ok().is_some_and(|meta| {
                        segment::tail_has_no_committed_record(
                            &seg.file,
                            seg.write_cursor,
                            meta.len(),
                        )
                    });
                if !tail_ok {
                    if !had_lock {
                        seg.release_exclusive_lock();
                    }
                    release_new_locks(index, &verified);
                    unclearable_segs.insert(id);
                    return false;
                }
                Some(EntryKind::Regular)
            }
            Ok(_) => {
                if !had_lock {
                    seg.release_exclusive_lock();
                }
                release_new_locks(index, &verified);
                unclearable_segs.insert(id);
                return false;
            }
        };
        let file_name = seg.file_name.clone();
        verified.push(VerifiedMember {
            id,
            file_name,
            kind,
            had_lock,
        });
    }

    // Step 2: Early hold check before doing any covering-segment I/O.
    if let Some(shared) = shared_opt {
        let held = shared
            .held
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut any_held = false;
        for &id in cycle_ids {
            if let Some(seg) = index.segments.segments.get(&id) {
                for &key in &seg.live_keys {
                    if held.contains_key(&key) {
                        if let Some(unclear) = unclearable.as_deref_mut() {
                            unclear.insert(key);
                        }
                        unclearable_segs.insert(id);
                        any_held = true;
                    }
                }
            }
        }
        drop(held);
        if any_held {
            release_new_locks(index, &verified);
            return false;
        }
    }

    // Step 3: Collect original tombstones from the cycle whose target keys
    // still have on-disk data records inside the cycle and are NOT currently
    // live outside the cycle (carrying forward tombstones even when a key's
    // latest live reinsertion sits inside a cycle member that is itself being
    // evicted). Preserve each tombstone's exact original causal timestamp so
    // LRU read touches or unrelated later writes can never overshadow a newer
    // external reinsertion.
    let cycle_set: HashSet<u64> = cycle_ids.iter().copied().collect();
    let mut cover_map: HashMap<ColdCacheKey, u128> = HashMap::new();
    for &id in cycle_ids {
        if let Some(seg) = index.segments.segments.get(&id) {
            for (&key, &ts) in &seg.tombstone_ts {
                let live_outside_cycle = index
                    .entries
                    .get(&key)
                    .is_some_and(|e| e.segment.is_none_or(|loc| !cycle_set.contains(&loc.seg_id)));
                let has_data_in_cycle = index
                    .segments
                    .data_segs_by_key
                    .get(&key)
                    .is_some_and(|segs| segs.iter().any(|sid| cycle_set.contains(sid)));
                if !live_outside_cycle && has_data_in_cycle {
                    cover_map
                        .entry(key)
                        .and_modify(|prev| {
                            if ts > *prev {
                                *prev = ts;
                            }
                        })
                        .or_insert(ts);
                }
            }
        }
    }
    let mut cover_tombstones: Vec<(ColdCacheKey, u128)> = cover_map.into_iter().collect();
    cover_tombstones.sort_unstable_by_key(|(k, _)| k.0);
    let max_cover_ts = cover_tombstones
        .iter()
        .map(|(_, ts)| *ts)
        .max()
        .unwrap_or(0);

    struct PublishedCover {
        id: u64,
        file_name: String,
        file: File,
        created_ns: u128,
        bytes: u64,
        holds_lock: bool,
    }

    let published_cover: Option<PublishedCover> = if cover_tombstones.is_empty() {
        None
    } else {
        let payload_slot_bytes =
            (cover_tombstones.len() as u64).saturating_mul(segment::TOMBSTONE_SLOT_BYTES);
        let cover_bytes = segment::SEGMENT_HEADER_BYTES.saturating_add(payload_slot_bytes);
        if reserve_headroom.is_some_and(|headroom| headroom < cover_bytes) {
            release_new_locks(index, &verified);
            for &id in cycle_ids {
                unclearable_segs.insert(id);
            }
            return false;
        }
        let mut tomb_bufs = Vec::with_capacity(cover_tombstones.len());
        for &(key, tomb_ts) in &cover_tombstones {
            let Ok(buf) = segment::encode_tombstone_aligned(key, tomb_ts) else {
                release_new_locks(index, &verified);
                for &id in cycle_ids {
                    unclearable_segs.insert(id);
                }
                return false;
            };
            tomb_bufs.push(buf);
        }
        let slices: Vec<&[u8]> = tomb_bufs.iter().map(|b| b.as_slice()).collect();
        let Ok((id, file_name, file, created_ns, holds_lock)) = stage_and_publish_segment_locked(
            shared_opt,
            root,
            &mut index.segments,
            cover_bytes,
            &slices,
            payload_slot_bytes,
        ) else {
            release_new_locks(index, &verified);
            for &id in cycle_ids {
                unclearable_segs.insert(id);
            }
            return false;
        };
        Some(PublishedCover {
            id,
            file_name,
            file,
            created_ns,
            bytes: cover_bytes,
            holds_lock,
        })
    };

    let register_cover = |index: &mut CacheIndex,
                          cover: PublishedCover,
                          suppressed: &[(ColdCacheKey, u128)],
                          max_ts: u128,
                          update_total_bytes: bool| {
        if cover.holds_lock {
            aligned_io::unlock_segment(&cover.file);
        }
        let mut deps = HashSet::new();
        let mut tomb_ts_map = HashMap::with_capacity(suppressed.len());
        for &(key, ts) in suppressed {
            tomb_ts_map.insert(key, ts);
            for dep in index.segments.tombstone_deps_for_key(&key, cover.id) {
                deps.insert(dep);
            }
        }
        index.segments.segments.insert(
            cover.id,
            segment::SegmentMeta {
                id: cover.id,
                file_name: cover.file_name,
                file: Arc::new(cover.file),
                write_cursor: cover.bytes,
                sealed: true,
                holds_lock: false,
                max_last_access: cover.created_ns.max(max_ts),
                live_keys: HashSet::new(),
                tombstone_deps: deps,
                tombstone_ts: tomb_ts_map,
                duplicate_data_keys: HashSet::new(),
            },
        );
        if update_total_bytes {
            index.total_bytes = index.total_bytes.saturating_add(cover.bytes);
        }
    };

    // Step 4: Re-verify `shared.held` (holding `held` across all unlinks +
    // index removals under canonical `index -> held` order) and unlink each
    // segment in the cycle.
    let held_guard = shared_opt.map(|shared| {
        shared
            .held
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    });
    if let Some(held) = held_guard.as_ref() {
        let mut any_held = false;
        for &id in cycle_ids {
            if let Some(seg) = index.segments.segments.get(&id) {
                for &key in &seg.live_keys {
                    if held.contains_key(&key) {
                        if let Some(unclear) = unclearable.as_deref_mut() {
                            unclear.insert(key);
                        }
                        unclearable_segs.insert(id);
                        any_held = true;
                    }
                }
            }
        }
        if any_held {
            drop(held_guard);
            release_new_locks(index, &verified);
            if let Some(cover) = published_cover {
                if clear_entry(root, &cover.file_name, EntryKind::Regular) {
                    if cover.holds_lock {
                        aligned_io::unlock_segment(&cover.file);
                    }
                    drop(cover.file);
                } else {
                    register_cover(
                        index,
                        cover,
                        &cover_tombstones,
                        max_cover_ts,
                        update_total_bytes,
                    );
                }
            }
            return false;
        }
    }

    let mut unlinked_count = 0usize;
    let mut removed_live = 0u64;
    let mut remaining_count = 0usize;
    for member in &verified {
        #[cfg(test)]
        let fault_injected = shared_opt.is_some_and(|shared| {
            shared
                .segment_unlink_fault_hook
                .lock()
                .ok()
                .and_then(|hook| hook.as_ref().map(|f| f(&member.file_name)))
                .unwrap_or(false)
        });
        #[cfg(not(test))]
        let fault_injected = false;

        let cleared = match member.kind {
            None => true,
            Some(kind) => !fault_injected && clear_entry(root, &member.file_name, kind),
        };
        if cleared {
            unlinked_count += 1;
            let removed_seg = index.segments.segments.remove(&member.id);
            if index.segments.active_seg_id == Some(member.id) {
                index.segments.active_seg_id = None;
            }
            index.segments.on_segment_removed(member.id);
            if let Some(mut seg) = removed_seg {
                seg.seal();
                if update_total_bytes {
                    index.total_bytes = index.total_bytes.saturating_sub(seg.write_cursor);
                }
                for key in &seg.live_keys {
                    if index
                        .entries
                        .get(key)
                        .is_some_and(|e| e.segment.is_some_and(|loc| loc.seg_id == member.id))
                    {
                        index.remove_entry(key);
                        removed_live += 1;
                    }
                }
            }
        } else {
            remaining_count += 1;
            if !member.had_lock
                && let Some(seg) = index.segments.segments.get_mut(&member.id)
            {
                seg.release_exclusive_lock();
            }
            unclearable_segs.insert(member.id);
        }
    }
    drop(held_guard);
    if removed_live > 0
        && let Some(shared) = shared_opt
    {
        shared
            .stats
            .evictions
            .fetch_add(removed_live, Ordering::Relaxed);
    }

    // Step 5: Clean up `S_cover` once all cycle unlinks are durably synced on
    // disk (or if zero segments in the cycle were unlinked so `C` is untouched);
    // otherwise retain `S_cover` in `index.segments` covering any surviving
    // cycle members so the cycle is broken into an acyclic DAG.
    if let Some(cover) = published_cover {
        let should_unlink_cover = if unlinked_count == 0 {
            true
        } else if remaining_count == 0 {
            shared_opt.map_or_else(|| root.sync(), Shared::sync).is_ok()
        } else {
            false
        };
        let cover_unlinked =
            should_unlink_cover && clear_entry(root, &cover.file_name, EntryKind::Regular);
        if cover_unlinked {
            if cover.holds_lock {
                aligned_io::unlock_segment(&cover.file);
            }
            drop(cover.file);
        } else {
            register_cover(
                index,
                cover,
                &cover_tombstones,
                max_cover_ts,
                update_total_bytes,
            );
        }
    }

    unlinked_count > 0
}

/// Reap all dead (0-live-key) segments including closed mutual tombstone cycles
/// (`S1 <-> S2`) produced by overlapping cross-manager active segments, looping
/// until fixed point.
fn reap_dead_tombstone_cycles(
    shared_opt: Option<&Shared>,
    root: &RootDir,
    index: &mut CacheIndex,
    update_total_bytes: bool,
) {
    let mut unclearable_segs: HashSet<u64> = HashSet::new();
    loop {
        let has_blocked_dead = index.segments.segments.values().any(|seg| {
            seg.live_keys.is_empty()
                && !unclearable_segs.contains(&seg.id)
                && !index.segments.is_busy_active(seg.id)
                && seg.has_live_tombstone_deps(&index.segments.segments)
        });
        if !has_blocked_dead {
            break;
        }
        let dead_cycle = index
            .segments
            .find_sink_tombstone_cycles()
            .into_iter()
            .find(|comp| {
                comp.iter().all(|id| {
                    !unclearable_segs.contains(id)
                        && !index.segments.is_busy_active(*id)
                        && index
                            .segments
                            .segments
                            .get(id)
                            .is_some_and(|seg| seg.live_keys.is_empty())
                })
            });
        let Some(cycle_ids) = dead_cycle else {
            break;
        };
        if !reclaim_segment_cycle(
            shared_opt,
            root,
            index,
            None,
            &mut unclearable_segs,
            &cycle_ids,
            update_total_bytes,
            None,
        ) {
            for id in cycle_ids {
                unclearable_segs.insert(id);
            }
            continue;
        }
        let reclaimed = index
            .segments
            .reap_dead_segments(|seg| try_unlink_verified_segment(shared_opt, root, seg));
        if update_total_bytes {
            index.total_bytes = index.total_bytes.saturating_sub(reclaimed);
        }
    }
}

/// Coalesced `F_NOCACHE` append-only segment writer for [`ColdStorageMode::Segmented`].
///
/// Greedily drains up to [`segment::MAX_SEGMENT_WRITE_BATCH`] queued KV blocks,
/// encodes them into 16 KiB-aligned `MLXCREC1` buffers (dropping raw blocks
/// immediately while holding [`QueuedSlotGuard`] so live host staging stays
/// bounded to `queue_depth`), issues a single `pwritev` + single `fsync`, and
/// commits all entries under one `index` lock acquisition.
fn persist_segment_batch(
    shared: &Arc<Shared>,
    blocks: &Receiver<WriteJob>,
    states: &Receiver<StateJob>,
    pending: &mut PendingJobs,
    segment_bytes: u64,
    first: SegmentBatchJob,
    failed: &mut bool,
) {
    let batch_room = first.room();
    let max_batch_bytes = segment::MAX_SEGMENT_BATCH_BYTES
        .min(
            segment_bytes
                .saturating_sub(segment::SEGMENT_HEADER_BYTES)
                .max(aligned_io::IO_ALIGN as u64),
        )
        .min(
            shared
                .quota_bytes
                .saturating_sub(segment::SEGMENT_HEADER_BYTES)
                .max(aligned_io::IO_ALIGN as u64),
        );

    let mut seen_keys = HashSet::new();
    seen_keys.insert(first.key());
    let mut est_bytes = first.est_slot_bytes();
    let mut jobs = Vec::with_capacity(segment::MAX_SEGMENT_WRITE_BATCH);
    jobs.push(first);

    // Only coalesce `MakeRoom::Evict` jobs together so `MakeRoom::Refuse`
    // tracked writes retain exact per-write admission/refusal semantics.
    if batch_room == MakeRoom::Evict {
        while jobs.len() < segment::MAX_SEGMENT_WRITE_BATCH && est_bytes < max_batch_bytes {
            if shared.stopped.load(Ordering::Acquire) {
                break;
            }
            if pending.state.is_none()
                && let Ok(st) = states.try_recv()
            {
                pending.state = Some(st);
                break;
            }
            let next = pending
                .take_lane()
                .or_else(|| recv_block_lane_guarded(shared, blocks));
            let Some((job, slot)) = next else {
                break;
            };
            match job {
                WriteJob::Block(block) => {
                    let item = SegmentBatchJob::Untracked { block, slot };
                    let item_est = item.est_slot_bytes();
                    if !seen_keys.contains(&item.key())
                        && est_bytes.saturating_add(item_est) <= max_batch_bytes
                    {
                        seen_keys.insert(item.key());
                        est_bytes = est_bytes.saturating_add(item_est);
                        jobs.push(item);
                    } else if let SegmentBatchJob::Untracked { block, slot } = item {
                        pending.lane = Some((WriteJob::Block(block), slot));
                        break;
                    }
                }
                WriteJob::Tracked(tjob) if tjob.room == MakeRoom::Evict => {
                    let item = SegmentBatchJob::Tracked { job: tjob, slot };
                    let item_est = item.est_slot_bytes();
                    if !seen_keys.contains(&item.key())
                        && est_bytes.saturating_add(item_est) <= max_batch_bytes
                    {
                        seen_keys.insert(item.key());
                        est_bytes = est_bytes.saturating_add(item_est);
                        jobs.push(item);
                    } else if let SegmentBatchJob::Tracked { job: tjob, slot } = item {
                        pending.lane = Some((WriteJob::Tracked(tjob), slot));
                        break;
                    }
                }
                other => {
                    pending.lane = Some((other, slot));
                    break;
                }
            }
        }
    }

    // Phase 1: validate and encode into 16 KiB-aligned buffers; drop raw
    // `ColdCacheBlock`s right away while keeping each `QueuedSlotGuard` alive.
    let mut prepared = Vec::with_capacity(jobs.len());
    let mut any_early_tracked_fail = false;
    for item in jobs {
        let (block, tracked_done, slot) = match item {
            SegmentBatchJob::Untracked { block, slot } => (block, None, slot),
            SegmentBatchJob::Tracked { job, slot } => {
                if shared.tracked_failed.load(Ordering::Acquire) {
                    shared.stats.write_errors.fetch_add(1, Ordering::Relaxed);
                    *failed = true;
                    drop(slot);
                    let _ = job.done.send(Landed::Block {
                        key: job.block.key,
                        ok: false,
                    });
                    any_early_tracked_fail = true;
                    continue;
                }
                (job.block, Some(job.done), slot)
            }
        };
        let key = block.key;
        let last_access = now_tick();
        let encoded_res = block
            .validate()
            .and_then(|()| encode_block_into_segment_record(&block, last_access));
        drop(block);
        match encoded_res {
            Ok((buf, payload_len, slot_bytes)) => {
                prepared.push(PreparedSegmentRecord {
                    key,
                    payload_len,
                    slot_bytes,
                    last_access,
                    buf,
                    tracked_done,
                    slot,
                });
            }
            Err(_) => {
                shared.stats.write_errors.fetch_add(1, Ordering::Relaxed);
                *failed = true;
                if let Some(done) = tracked_done {
                    shared.tracked_failed.store(true, Ordering::Release);
                    drop(slot);
                    let _ = done.send(Landed::Block { key, ok: false });
                    any_early_tracked_fail = true;
                } else {
                    drop(slot);
                }
            }
        }
    }
    if any_early_tracked_fail {
        wake_after_landing(shared);
    }
    if prepared.is_empty() {
        return;
    }

    let fail_prepared =
        |prepared: Vec<PreparedSegmentRecord>, is_space_err: bool, failed: &mut bool| {
            let mut tracked_notified = false;
            let mut notifications = Vec::new();
            for rec in prepared {
                shared.stats.write_errors.fetch_add(1, Ordering::Relaxed);
                *failed = true;
                if let Some(done) = rec.tracked_done {
                    if !is_space_err {
                        shared.tracked_failed.store(true, Ordering::Release);
                    }
                    notifications.push((rec.key, done));
                }
                drop(rec.buf);
                drop(rec.slot);
            }
            for (key, done) in notifications {
                let _ = done.send(Landed::Block { key, ok: false });
                tracked_notified = true;
            }
            if tracked_notified {
                wake_after_landing(shared);
            }
        };

    let batch_bytes: u64 = prepared
        .iter()
        .fold(0u64, |acc, r| acc.saturating_add(r.slot_bytes));

    let slices: Vec<&[u8]> = prepared
        .iter()
        .filter_map(|r| {
            let len = usize::try_from(r.slot_bytes).ok()?;
            Some(&r.buf.as_slice()[..len])
        })
        .collect();
    if slices.len() != prepared.len() {
        fail_prepared(prepared, false, failed);
        return;
    }

    // Serialize active-segment appends/rotations against caller-thread
    // tombstone writes (`remove`). Canonical lock order: `seg_append_mu -> index -> held`.
    let Ok(_append_guard) = shared.seg_append_mu.lock() else {
        fail_prepared(prepared, false, failed);
        return;
    };

    // Phase 2: decide whether to append to the active segment or stage+publish
    // a brand-new segment containing Page 0 + this entire batch atomically.
    let active_fits = shared
        .index
        .lock()
        .ok()
        .and_then(|index| {
            let id = index.segments.active_seg_id?;
            let seg = index.segments.segments.get(&id)?;
            Some(!seg.sealed && seg.write_cursor.saturating_add(batch_bytes) <= segment_bytes)
        })
        .unwrap_or(false);

    let mut use_existing_active = false;
    if active_fits {
        let room_res = match batch_room {
            MakeRoom::Evict => evict_for_write_for(shared, None, batch_bytes),
            MakeRoom::Refuse => refuse_unless_room_for(shared, None, batch_bytes),
        };
        if room_res.is_err() {
            fail_prepared(prepared, true, failed);
            return;
        }
        // Tight-quota Pass 3 eviction may have reclaimed the active segment, or
        // an external actor may have unlinked it; verify the link/identity
        // before committing to an in-place append.
        if let Ok(mut index) = shared.index.lock()
            && let Some(aid) = index.segments.active_seg_id
            && let Some((file_name, file)) = index
                .segments
                .segments
                .get(&aid)
                .map(|s| (s.file_name.clone(), Arc::clone(&s.file)))
        {
            if active_segment_is_intact(shared, &file_name, &file) {
                use_existing_active = true;
            } else {
                abandon_unlinked_active_segment(&mut index, aid);
            }
        }
    }

    let (seg_id, seg_file_name, start_cursor, newly_created, active_busy_guard) =
        if use_existing_active {
            let target = shared.index.lock().ok().and_then(|mut index| {
                let seg_id = index.segments.active_seg_id?;
                let (file_name, file, cursor) = {
                    let seg = index.segments.segments.get(&seg_id)?;
                    (
                        seg.file_name.clone(),
                        Arc::clone(&seg.file),
                        seg.write_cursor,
                    )
                };
                let busy_guard = ActiveSegBusyGuard::new(shared, &mut index);
                Some((seg_id, file_name, file, cursor, busy_guard))
            });
            let Some((seg_id, seg_file_name, seg_file, start_cursor, busy_guard)) = target else {
                fail_prepared(prepared, false, failed);
                return;
            };

            let io_res: std::io::Result<()> = (|| {
                // Preallocate ONLY the admitted `batch_bytes` extent right before writing.
                aligned_io::preallocate_segment_range(&seg_file, start_cursor, batch_bytes);
                aligned_io::pwritev_all(&seg_file, start_cursor, &slices)?;
                {
                    #[cfg(test)]
                    shared.maybe_fail_persist(PersistFaultStage::SyncPayload)?;
                }
                sync_payload(&seg_file)?;
                aligned_io::fadvise_dontneed(&seg_file, start_cursor, batch_bytes);
                Ok(())
            })();

            if let Err(err) = io_res {
                let _ = seg_file.set_len(start_cursor);
                drop(seg_file);
                if let Ok(mut index) = shared.index.lock() {
                    busy_guard.clear_with_index(&mut index);
                    if index.segments.active_seg_id == Some(seg_id) {
                        index.segments.active_seg_id = None;
                    }
                    if let Some(seg) = index.segments.segments.get_mut(&seg_id) {
                        seg.seal();
                    }
                    let reclaimed = index.segments.reap_dead_segments(|seg| {
                        try_unlink_verified_segment(Some(shared), &shared.root, seg)
                    });
                    index.total_bytes = index.total_bytes.saturating_sub(reclaimed);
                }
                fail_prepared(prepared, is_space_io_error(&err), failed);
                return;
            }
            (seg_id, seg_file_name, start_cursor, None, Some(busy_guard))
        } else {
            if let Ok(mut index) = shared.index.lock()
                && let Some(old_id) = index.segments.active_seg_id.take()
                && let Some(old_seg) = index.segments.segments.get_mut(&old_id)
            {
                old_seg.seal();
            }
            let needed = segment::SEGMENT_HEADER_BYTES.saturating_add(batch_bytes);
            let room_res = match batch_room {
                MakeRoom::Evict => evict_for_write_for(shared, None, needed),
                MakeRoom::Refuse => refuse_unless_room_for(shared, None, needed),
            };
            if room_res.is_err() {
                fail_prepared(prepared, true, failed);
                return;
            }
            // Preallocate ONLY `needed` (the exact bytes admitted above quota & reserve),
            // never an uncharged full `segment_bytes` (e.g. 256 MiB) extent!
            match stage_and_publish_segment(shared, needed, &slices, batch_bytes, true) {
                Ok((seg_id, file_name, file, created_ns, holds_lock)) => (
                    seg_id,
                    file_name,
                    segment::SEGMENT_HEADER_BYTES,
                    Some((file, created_ns, holds_lock)),
                    None,
                ),
                Err(err) => {
                    fail_prepared(prepared, err.space, failed);
                    return;
                }
            }
        };

    let mut files_to_unlink: Vec<String> = Vec::new();
    let mut tracked_acks: Vec<(ColdCacheKey, Sender<Landed>)> = Vec::new();
    let mut total_payload_written = 0u64;
    let mut committed = false;

    if let Ok(mut index) = shared.index.lock() {
        let new_cursor = start_cursor.saturating_add(batch_bytes);
        if let Some(guard) = active_busy_guard {
            guard.clear_with_index(&mut index);
        }
        let mut segment_ready = true;
        if let Some((file, created_ns, holds_lock)) = newly_created {
            let sealed = new_cursor >= segment_bytes;
            if sealed && holds_lock {
                aligned_io::unlock_segment(&file);
            }
            index.segments.segments.insert(
                seg_id,
                segment::SegmentMeta {
                    id: seg_id,
                    file_name: seg_file_name.clone(),
                    file: Arc::new(file),
                    write_cursor: new_cursor,
                    sealed,
                    holds_lock: holds_lock && !sealed,
                    max_last_access: created_ns,
                    live_keys: HashSet::new(),
                    tombstone_deps: HashSet::new(),
                    tombstone_ts: HashMap::new(),
                    duplicate_data_keys: HashSet::new(),
                },
            );
            if !sealed {
                index.segments.active_seg_id = Some(seg_id);
            }
            index.total_bytes = index.total_bytes.saturating_add(new_cursor);
        } else {
            let seg_intact = index
                .segments
                .segments
                .get(&seg_id)
                .map(|s| (s.file_name.clone(), Arc::clone(&s.file)))
                .is_some_and(|(name, file)| active_segment_is_intact(shared, &name, &file));
            if !seg_intact {
                abandon_unlinked_active_segment(&mut index, seg_id);
                segment_ready = false;
            } else {
                if let Some(seg) = index.segments.segments.get_mut(&seg_id) {
                    seg.write_cursor = new_cursor;
                }
                index.total_bytes = index.total_bytes.saturating_add(batch_bytes);
            }
        }

        if segment_ready {
            let mut rec_offset = start_cursor;
            for rec in &prepared {
                let loc = segment::SegmentLocation {
                    seg_id,
                    offset: rec_offset,
                    payload_len: rec.payload_len,
                    slot_bytes: rec.slot_bytes,
                };
                let old = index.insert_entry(
                    rec.key,
                    IndexEntry {
                        group: ColdGroup::Kv,
                        file_name: seg_file_name.clone(),
                        segment: Some(loc),
                        size: rec.slot_bytes,
                        last_access: rec.last_access,
                    },
                );
                index
                    .segments
                    .record_live_key(seg_id, rec.key, rec.last_access);
                if let Some(old_entry) = old {
                    match old_entry.segment {
                        None => {
                            index.total_bytes = index.total_bytes.saturating_sub(old_entry.size);
                            files_to_unlink.push(old_entry.file_name);
                        }
                        Some(old_loc) if old_loc.seg_id != seg_id => {
                            let reclaimed = index.segments.remove_live_key_and_reap_dead(
                                old_loc.seg_id,
                                &rec.key,
                                |seg| try_unlink_verified_segment(Some(shared), &shared.root, seg),
                            );
                            index.total_bytes = index.total_bytes.saturating_sub(reclaimed);
                        }
                        Some(_) => {}
                    }
                }
                #[cfg(test)]
                if let Ok(mut log) = shared.commit_log.lock() {
                    log.push(rec.key);
                }
                total_payload_written = total_payload_written.saturating_add(rec.payload_len);
                rec_offset = rec_offset.saturating_add(rec.slot_bytes);
            }

            if new_cursor >= segment_bytes {
                if let Some(seg) = index.segments.segments.get_mut(&seg_id) {
                    seg.seal();
                }
                if index.segments.active_seg_id == Some(seg_id) {
                    index.segments.active_seg_id = None;
                }
            }
            committed = true;
        }
    }

    if !committed {
        fail_prepared(prepared, false, failed);
        return;
    }

    shared
        .stats
        .bytes_written
        .fetch_add(total_payload_written, Ordering::Relaxed);

    for name in files_to_unlink {
        let _ = shared.root.unlink(&name);
    }

    // Drop aligned buffers + `QueuedSlotGuard`s BEFORE sending tracked acks so
    // callers immediately observe freed queue slots.
    for rec in prepared {
        if let Some(done) = rec.tracked_done {
            tracked_acks.push((rec.key, done));
        }
        drop(rec.buf);
        drop(rec.slot);
    }
    let any_tracked = !tracked_acks.is_empty();
    for (key, done) in tracked_acks {
        let _ = done.send(Landed::Block { key, ok: true });
    }
    if any_tracked {
        wake_after_landing(shared);
    }
}

/// The single writer thread. It sleeps on the wake channel while both lanes
/// are empty, and stops once [`ColdCacheManager::close`] set `stopped` or
/// every manager is gone (after finishing what was queued).
///
/// Fail-open: inference already holds valid state, so a persist error only
/// means the next process recomputes. Every failure is still counted once in
/// `write_errors` (the only thing between a fail-open writer and a
/// fail-silent one), fails a covering drain barrier, and reaches a tracked
/// job's caller as `ok: false`.
fn writer_loop(
    shared: &Arc<Shared>,
    blocks: &Receiver<WriteJob>,
    states: &Receiver<StateJob>,
    wake: &Receiver<()>,
) {
    struct ReleaseOnExit<'a>(&'a Shared);
    impl Drop for ReleaseOnExit<'_> {
        fn drop(&mut self) {
            // Serialize with any in-flight `remove()` tombstone append before
            // sealing & releasing the active segment's exclusive `flock`.
            // Canonical lock order: `seg_append_mu -> index -> held`.
            let append_guard = self
                .0
                .seg_append_mu
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Ok(mut index) = self.0.index.lock()
                && let Some(active_id) = index.segments.active_seg_id.take()
                && let Some(seg) = index.segments.segments.get_mut(&active_id)
            {
                seg.seal();
            }
            drop(append_guard);
            let kept = self.0.keep.lock().ok().and_then(|mut slot| slot.take());
            drop(kept);
            let (lock, cvar) = &self.0.writer_exited;
            let mut exited = lock.lock().unwrap_or_else(|e| e.into_inner());
            *exited = true;
            cvar.notify_all();
            drop(exited);
            self.0.notify_all_slot_waiters();
        }
    }
    let _release = ReleaseOnExit(shared);
    // Declared AFTER `_release` so on writer exit `flush_pool` is dropped
    // (stopping and joining all flush workers) strictly BEFORE `ReleaseOnExit`
    // drops `shared.keep`.
    #[cfg(windows)]
    let mut flush_pool: Option<WindowsFlushPool> = None;
    let mut pending = PendingJobs::default();
    let mut state_io_scratch: Option<aligned_io::AlignedIoBuf> = None;
    // Whether any write since the last barrier failed to persist; reset after
    // each barrier so every drain reports only on its own window.
    let mut failed = false;
    let mut disconnected = false;
    let record = |ok: bool, failed: &mut bool| {
        if !ok {
            shared.stats.write_errors.fetch_add(1, Ordering::Relaxed);
            *failed = true;
        }
    };
    loop {
        if shared.stopped.load(Ordering::Acquire) {
            refuse_queued(shared, blocks, states, &mut pending);
            return;
        }
        match next_job(shared, blocks, states, &mut pending) {
            Some(NextJob::State(StateJob::Write { object, room, done })) => {
                let object = *object;
                let ok = persist_tracked(shared, || {
                    persist_state_with_scratch(shared, &object, room, &mut state_io_scratch)
                });
                record(ok, &mut failed);
                let _ = done.send(Landed::State {
                    key: object.key,
                    ok,
                    payload: object.payload,
                });
                wake_after_landing(shared);
            }
            Some(NextJob::State(StateJob::Relabel {
                relabel,
                room,
                done,
            })) => {
                let key = relabel.key;
                let (ok, bytes, preserved, replaced, committed_identity) =
                    if shared.tracked_failed.load(Ordering::Acquire) {
                        (false, 0, true, false, None)
                    } else {
                        match relabel_state(shared, &relabel, room) {
                            Ok((bytes, committed_identity)) => {
                                (true, bytes, true, false, committed_identity)
                            }
                            Err(RelabelError::SourceUnavailable) => (false, 0, false, false, None),
                            Err(RelabelError::SourceReplaced) => (false, 0, false, true, None),
                            Err(RelabelError::SourceMismatch | RelabelError::SourceIo) => {
                                (false, 0, true, false, None)
                            }
                            Err(RelabelError::Persist {
                                error,
                                committed_identity,
                            }) => {
                                if !error.space {
                                    shared.tracked_failed.store(true, Ordering::Release);
                                }
                                (false, 0, true, false, committed_identity)
                            }
                        }
                    };
                record(ok, &mut failed);
                let _ = done.send(StateRelabelLanded {
                    key,
                    ok,
                    bytes,
                    preserved,
                    replaced,
                    committed_identity,
                });
                wake_after_landing(shared);
            }
            Some(NextJob::Lane(lane_job, slot)) => match lane_job {
                WriteJob::Block(block) => match shared.storage_mode {
                    ColdStorageMode::Segmented { segment_bytes } => {
                        persist_segment_batch(
                            shared,
                            blocks,
                            states,
                            &mut pending,
                            segment_bytes,
                            SegmentBatchJob::Untracked { block, slot },
                            &mut failed,
                        );
                    }
                    ColdStorageMode::PerObject => {
                        #[cfg(windows)]
                        {
                            persist_block_or_batch_windows(
                                shared,
                                blocks,
                                states,
                                &mut pending,
                                &mut flush_pool,
                                BatchBlockJob::Untracked { block, slot },
                                &mut failed,
                            );
                        }
                        #[cfg(not(windows))]
                        {
                            drop(slot);
                            record(persist_block(shared, &block).is_ok(), &mut failed);
                        }
                    }
                },
                WriteJob::Tracked(job) => match shared.storage_mode {
                    ColdStorageMode::Segmented { segment_bytes } => {
                        persist_segment_batch(
                            shared,
                            blocks,
                            states,
                            &mut pending,
                            segment_bytes,
                            SegmentBatchJob::Tracked { job, slot },
                            &mut failed,
                        );
                    }
                    ColdStorageMode::PerObject => {
                        #[cfg(windows)]
                        {
                            persist_block_or_batch_windows(
                                shared,
                                blocks,
                                states,
                                &mut pending,
                                &mut flush_pool,
                                BatchBlockJob::Tracked { job, slot },
                                &mut failed,
                            );
                        }
                        #[cfg(not(windows))]
                        {
                            drop(slot);
                            let ok = persist_tracked(shared, || {
                                persist_block_in(shared, &job.block, job.room)
                            });
                            record(ok, &mut failed);
                            let _ = job.done.send(Landed::Block {
                                key: job.block.key,
                                ok,
                            });
                            wake_after_landing(shared);
                        }
                    }
                },
                WriteJob::Sidecar(sidecar) => {
                    record(persist_sidecar(shared, &sidecar).is_ok(), &mut failed);
                    drop(slot);
                }
                // Every earlier job has already been persisted (FIFO lane, state
                // lane first, single consumer), so the ack reports whether all of
                // them succeeded. Drop the slot guard BEFORE acking so `drain()`
                // observers immediately see `queued_blocks == 0`.
                WriteJob::Barrier(ack) => {
                    drop(slot);
                    let _ = ack.send(!failed);
                    failed = false;
                }
                #[cfg(any(test, feature = "test-hooks"))]
                WriteJob::PauseForTest { entered, release } => {
                    drop(slot);
                    let _ = entered.send(());
                    let _ = release.recv();
                }
            },
            None if disconnected => return,
            None => disconnected = wake.recv().is_err(),
        }
    }
}

/// A tracked write runs while no earlier one failed for anything but room;
/// one that does fails every later one (Splash `SlotFile::store`: a full
/// volume only refuses that write, any other error stops the file).
fn persist_tracked(shared: &Shared, persist: impl FnOnce() -> Result<(), PersistError>) -> bool {
    if shared.tracked_failed.load(Ordering::Acquire) {
        return false;
    }
    match persist() {
        Ok(()) => true,
        Err(error) => {
            if !error.space {
                shared.tracked_failed.store(true, Ordering::Release);
            }
            false
        }
    }
}

/// A stopped writer lands every queued tracked job as failed (a state hands
/// its payload back) and fails every queued barrier.
fn refuse_queued(
    shared: &Arc<Shared>,
    blocks: &Receiver<WriteJob>,
    states: &Receiver<StateJob>,
    pending: &mut PendingJobs,
) {
    let mut landed = false;
    while let Some(job) = next_job(shared, blocks, states, pending) {
        match job {
            NextJob::State(StateJob::Write { object, done, .. }) => {
                let _ = done.send(Landed::State {
                    key: object.key,
                    ok: false,
                    payload: object.payload,
                });
                landed = true;
            }
            NextJob::State(StateJob::Relabel { relabel, done, .. }) => {
                let _ = done.send(StateRelabelLanded {
                    key: relabel.key,
                    ok: false,
                    bytes: 0,
                    preserved: true,
                    replaced: false,
                    committed_identity: None,
                });
                landed = true;
            }
            NextJob::Lane(lane_job, slot) => {
                drop(slot);
                match lane_job {
                    WriteJob::Tracked(job) => {
                        let _ = job.done.send(Landed::Block {
                            key: job.block.key,
                            ok: false,
                        });
                        landed = true;
                    }
                    WriteJob::Barrier(ack) => {
                        let _ = ack.send(false);
                    }
                    WriteJob::Block(_) | WriteJob::Sidecar(_) => {}
                    #[cfg(any(test, feature = "test-hooks"))]
                    WriteJob::PauseForTest { .. } => {}
                }
            }
        }
    }
    if landed {
        wake_after_landing(shared);
    }
}

/// How a caller-supplied read of an opened object ended.
enum ObjectRead<T> {
    Ok(T),
    /// A sound object of another shape: a miss that stays on disk.
    Mismatch,
    /// Transient OS I/O error: a miss that keeps the file and index without
    /// counting a corruption.
    Io,
    /// Unreadable or damaged: a miss, a corruption (when opened), and a prune.
    Corrupt,
}

/// What a state object's header says about it.
struct StateHeader {
    layout: ColdStateLayout,
    label: ColdStateLabel,
    checksum: String,
    /// Bytes before the payload: the length prefix plus the JSON header.
    header_len: u64,
}

const STATE_SPAN_PREFIX: &str = "span.";

fn push_json_string(out: &mut String, value: &str) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            control if (control as u32) < 0x20 => {
                let code = control as u32 as usize;
                out.push_str("\\u00");
                out.push(HEX[code >> 4] as char);
                out.push(HEX[code & 0x0f] as char);
            }
            other => out.push(other),
        }
    }
    out.push('"');
}

fn json_string_len(value: &str) -> u64 {
    let mut len = 2u64;
    for ch in value.chars() {
        len = len.saturating_add(match ch {
            '"' | '\\' => 2,
            control if (control as u32) < 0x20 => 6,
            other => other.len_utf8() as u64,
        });
    }
    len
}

fn decimal_digits_u64(value: u64) -> u64 {
    if value == 0 {
        1
    } else {
        u64::from(value.ilog10()) + 1
    }
}

fn tokens_hex(tokens: &[u32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(tokens.len().saturating_mul(8));
    for token in tokens {
        for byte in token.to_le_bytes() {
            output.push(HEX[(byte >> 4) as usize] as char);
            output.push(HEX[(byte & 0x0f) as usize] as char);
        }
    }
    output
}

fn tokens_from_hex(value: &str) -> Option<Vec<u32>> {
    let bytes = value.as_bytes();
    if !bytes.len().is_multiple_of(8) {
        return None;
    }
    let nibble = |byte: u8| match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        _ => None,
    };
    let mut tokens = Vec::with_capacity(bytes.len() / 8);
    for chunk in bytes.as_chunks::<8>().0 {
        let mut le = [0u8; 4];
        for (slot, pair) in le.iter_mut().zip(chunk.as_chunks::<2>().0) {
            *slot = nibble(pair[0])? << 4 | nibble(pair[1])?;
        }
        tokens.push(u32::from_le_bytes(le));
    }
    Some(tokens)
}

/// Each block's extra keys as 16 hex digits apiece (little-endian bytes),
/// blocks separated by `;`.
fn extra_keys_hex(blocks: &[Vec<u64>]) -> String {
    let mut out = String::new();
    for (index, keys) in blocks.iter().enumerate() {
        if index > 0 {
            out.push(';');
        }
        for key in keys {
            out.push_str(&hex_encode(&key.to_le_bytes()));
        }
    }
    out
}

fn extra_keys_from_hex(value: &str) -> Option<Vec<Vec<u64>>> {
    if value.is_empty() {
        return Some(Vec::new());
    }
    let nibble = |byte: u8| match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        _ => None,
    };
    let mut blocks = Vec::new();
    for block in value.split(';') {
        let bytes = block.as_bytes();
        if !bytes.len().is_multiple_of(16) {
            return None;
        }
        let mut keys = Vec::with_capacity(bytes.len() / 16);
        for chunk in bytes.as_chunks::<16>().0 {
            let mut le = [0u8; 8];
            for (slot, pair) in le.iter_mut().zip(chunk.as_chunks::<2>().0) {
                *slot = nibble(pair[0])? << 4 | nibble(pair[1])?;
            }
            keys.push(u64::from_le_bytes(le));
        }
        blocks.push(keys);
    }
    Some(blocks)
}

/// The safetensors container of a state object: the 8-byte length, then the
/// JSON header (written here in a fixed order, so its length depends on the
/// layout and label alone), space-padded to 8 bytes. One `U8` tensor per
/// span, back to back.
fn state_header(
    key: ColdCacheKey,
    fingerprint: ColdCacheFingerprint,
    layout: &ColdStateLayout,
    label: &ColdStateLabel,
    checksum: &str,
) -> Vec<u8> {
    let spans = layout
        .spans
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let fields: [(&str, String); 14] = [
        ("abi", CACHE_ABI.to_string()),
        ("label_format", STATE_LABEL_FORMAT.to_string()),
        ("group", ColdGroup::DFlash2State.label().to_string()),
        ("key", key.to_hex()),
        ("fingerprint", fingerprint.to_hex()),
        ("checksum", checksum.to_string()),
        ("boundary", layout.boundary_tokens.to_string()),
        ("spans", spans),
        ("geometry", layout.geometry.clone()),
        ("tokens", tokens_hex(&label.tokens)),
        ("extra_keys", extra_keys_hex(&label.extra_keys)),
        ("salt", label.salt.to_string()),
        ("last_used", label.last_used.to_string()),
        ("checkpoint", label.checkpoint.to_string()),
    ];
    let est_json = usize::try_from(state_header_len(layout, label))
        .unwrap_or(0)
        .saturating_sub(8);
    let mut json = String::with_capacity(est_json);
    json.push_str("{\"__metadata__\":{");
    for (index, (name, value)) in fields.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        push_json_string(&mut json, name);
        json.push(':');
        push_json_string(&mut json, value);
    }
    json.push('}');
    let mut offset = 0u64;
    for (index, span) in layout.spans.iter().enumerate() {
        let end = offset.saturating_add(*span);
        json.push_str(&format!(
            ",\"{STATE_SPAN_PREFIX}{index}\":{{\"dtype\":\"U8\",\"shape\":[{span}],\"data_offsets\":[{offset},{end}]}}"
        ));
        offset = end;
    }
    json.push('}');
    let padded = json.len().next_multiple_of(8);
    let mut header = Vec::with_capacity(8 + padded);
    header.extend_from_slice(&(padded as u64).to_le_bytes());
    header.extend_from_slice(json.as_bytes());
    header.resize(8 + padded, b' ');
    header
}

fn state_header_len_parts(
    layout: &ColdStateLayout,
    token_count: usize,
    extra_keys: &[Vec<u64>],
    salt: u64,
    last_used: u64,
    checkpoint: bool,
) -> u64 {
    const METADATA_FIELD_NAMES: [&str; 14] = [
        "abi",
        "label_format",
        "group",
        "key",
        "fingerprint",
        "checksum",
        "boundary",
        "spans",
        "geometry",
        "tokens",
        "extra_keys",
        "salt",
        "last_used",
        "checkpoint",
    ];
    const SPAN_FIXED_LEN: u64 = (",\"".len()
        + STATE_SPAN_PREFIX.len()
        + "\":{\"dtype\":\"U8\",\"shape\":[".len()
        + "],\"data_offsets\":[".len()
        + ",".len()
        + "]}".len()) as u64;

    let mut json_len = "{\"__metadata__\":{".len() as u64;
    // 13 commas between the 14 metadata fields + 14 colons after field names.
    json_len = json_len.saturating_add(13 + 14);
    for name in METADATA_FIELD_NAMES {
        json_len = json_len.saturating_add(json_string_len(name));
    }

    json_len = json_len.saturating_add(json_string_len(CACHE_ABI));
    json_len = json_len.saturating_add(json_string_len(STATE_LABEL_FORMAT));
    json_len = json_len.saturating_add(json_string_len(ColdGroup::DFlash2State.label()));
    // `key`, `fingerprint`, and `checksum` are each 64 hex chars inside quotes.
    json_len = json_len.saturating_add(3 * (2 + 64));
    json_len = json_len
        .saturating_add(2u64.saturating_add(decimal_digits_u64(u64::from(layout.boundary_tokens))));

    let mut spans_text_len = layout.spans.len().saturating_sub(1) as u64;
    for &span in &layout.spans {
        spans_text_len = spans_text_len.saturating_add(decimal_digits_u64(span));
    }
    json_len = json_len.saturating_add(2u64.saturating_add(spans_text_len));

    json_len = json_len.saturating_add(json_string_len(&layout.geometry));

    let tokens_text_len = (token_count as u64).saturating_mul(8);
    json_len = json_len.saturating_add(2u64.saturating_add(tokens_text_len));

    let mut extra_text_len = extra_keys.len().saturating_sub(1) as u64;
    for block in extra_keys {
        extra_text_len = extra_text_len.saturating_add((block.len() as u64).saturating_mul(16));
    }
    json_len = json_len.saturating_add(2u64.saturating_add(extra_text_len));

    json_len = json_len.saturating_add(2u64.saturating_add(decimal_digits_u64(salt)));
    json_len = json_len.saturating_add(2u64.saturating_add(decimal_digits_u64(last_used)));
    json_len = json_len.saturating_add(2u64.saturating_add(if checkpoint { 4 } else { 5 }));

    // Closing `}` of `__metadata__`.
    json_len = json_len.saturating_add(1);

    let mut offset = 0u64;
    for (index, &span) in layout.spans.iter().enumerate() {
        let end = offset.saturating_add(span);
        json_len = json_len
            .saturating_add(SPAN_FIXED_LEN)
            .saturating_add(decimal_digits_u64(index as u64))
            .saturating_add(decimal_digits_u64(span))
            .saturating_add(decimal_digits_u64(offset))
            .saturating_add(decimal_digits_u64(end));
        offset = end;
    }

    // Closing `}` of the top-level JSON object.
    json_len = json_len.saturating_add(1);

    let padded = json_len.checked_next_multiple_of(8).unwrap_or(u64::MAX);
    8u64.saturating_add(padded)
}

/// Bytes before the payload of a state object with this layout and label.
fn state_header_len(layout: &ColdStateLayout, label: &ColdStateLabel) -> u64 {
    state_header_len_parts(
        layout,
        label.tokens.len(),
        &label.extra_keys,
        label.salt,
        label.last_used,
        label.checkpoint,
    )
}

/// The file size of a state object, and what the quota is charged for it:
/// its payload plus its header (K8).
pub fn state_object_bytes(layout: &ColdStateLayout, label: &ColdStateLabel) -> u64 {
    layout
        .payload_bytes()
        .unwrap_or(u64::MAX)
        .saturating_add(state_header_len(layout, label))
}

/// The most a KV block object of `pool` takes on disk, header included:
/// what a state's chain is sized by before its blocks are written.
pub fn block_object_bytes(pool: &LayerKVPool) -> u64 {
    max_encoded_len_for_pool(pool)
}

/// The longest header any label of `layout` whose blocks carry
/// `extra_keys` can have: the read bound, with the payload, of
/// [`ColdCacheManager::load_state`].
fn state_header_bound(layout: &ColdStateLayout, extra_keys: &[Vec<u64>]) -> u64 {
    state_header_len_parts(
        layout,
        layout.boundary_tokens as usize,
        extra_keys,
        u64::MAX,
        u64::MAX,
        false,
    )
}

/// Domain, layout and label go into the checksum ahead of the payload, so a
/// label that no longer matches its payload is damage, not a different state.
fn state_checksum_prefix(layout: &ColdStateLayout, label: &ColdStateLabel) -> Sha256 {
    let mut hasher = Sha256::new();
    hasher.update(b"mlx-node:cold-state-payload:v2\0");
    hasher.update(layout.boundary_tokens.to_le_bytes());
    hasher.update((layout.spans.len() as u64).to_le_bytes());
    for span in &layout.spans {
        hasher.update(span.to_le_bytes());
    }
    hasher.update((layout.geometry.len() as u64).to_le_bytes());
    hasher.update(layout.geometry.as_bytes());
    hasher.update((label.tokens.len() as u64).to_le_bytes());
    for token in &label.tokens {
        hasher.update(token.to_le_bytes());
    }
    hasher.update((label.extra_keys.len() as u64).to_le_bytes());
    for keys in &label.extra_keys {
        hasher.update((keys.len() as u64).to_le_bytes());
        for key in keys {
            hasher.update(key.to_le_bytes());
        }
    }
    hasher.update(label.salt.to_le_bytes());
    hasher.update(label.last_used.to_le_bytes());
    hasher.update([u8::from(label.checkpoint)]);
    hasher
}

/// Why [`read_state_header`] failed: confirmed header corruption/truncation vs
/// a transient OS I/O error reading the header bytes.
enum StateHeaderError {
    Corrupt,
    Io,
}

impl From<String> for StateHeaderError {
    fn from(_: String) -> Self {
        Self::Corrupt
    }
}

fn classify_header_read(res: std::io::Result<()>) -> Result<(), StateHeaderError> {
    match res {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => {
            Err(StateHeaderError::Corrupt)
        }
        Err(_) => Err(StateHeaderError::Io),
    }
}

/// Read and check a state object's header, leaving `file` at the payload.
/// `cap` bounds the header (length prefix included) before it is allocated.
fn read_state_header(
    file: &mut impl Read,
    key: ColdCacheKey,
    fingerprint: ColdCacheFingerprint,
    cap: u64,
) -> Result<StateHeader, StateHeaderError> {
    let mut prefix = [0u8; 8];
    classify_header_read(file.read_exact(&mut prefix))?;
    let json_len = u64::from_le_bytes(prefix);
    let header_len = json_len
        .checked_add(8)
        .filter(|&len| len <= cap)
        .ok_or(StateHeaderError::Corrupt)?;
    let json_len = usize::try_from(json_len).map_err(|_| StateHeaderError::Corrupt)?;
    let mut json = vec![0u8; json_len];
    classify_header_read(file.read_exact(&mut json))?;
    let parsed: safetensors::tensor::Metadata =
        serde_json::from_slice(&json).map_err(|_| StateHeaderError::Corrupt)?;
    let metadata = parsed
        .metadata()
        .as_ref()
        .ok_or(StateHeaderError::Corrupt)?;
    let get = |name: &str| {
        metadata
            .get(name)
            .map(String::as_str)
            .ok_or(StateHeaderError::Corrupt)
    };
    if get("abi")? != CACHE_ABI
        || get("label_format")? != STATE_LABEL_FORMAT
        || get("group")? != ColdGroup::DFlash2State.label()
        || get("key")? != key.to_hex()
        || get("fingerprint")? != fingerprint.to_hex()
    {
        return Err(StateHeaderError::Corrupt);
    }
    let mut spans = Vec::new();
    for part in get("spans")?.split(',') {
        if spans.len() == MAX_STATE_SPANS {
            return Err(StateHeaderError::Corrupt);
        }
        spans.push(part.parse::<u64>().map_err(|_| StateHeaderError::Corrupt)?);
    }
    let layout = ColdStateLayout {
        boundary_tokens: get("boundary")?
            .parse::<u32>()
            .map_err(|_| StateHeaderError::Corrupt)?,
        spans,
        geometry: get("geometry")?.to_string(),
    };
    layout.validate()?;
    let label = ColdStateLabel {
        tokens: tokens_from_hex(get("tokens")?).ok_or(StateHeaderError::Corrupt)?,
        extra_keys: extra_keys_from_hex(get("extra_keys")?).ok_or(StateHeaderError::Corrupt)?,
        salt: get("salt")?
            .parse::<u64>()
            .map_err(|_| StateHeaderError::Corrupt)?,
        last_used: get("last_used")?
            .parse::<u64>()
            .map_err(|_| StateHeaderError::Corrupt)?,
        checkpoint: match get("checkpoint")? {
            "true" => true,
            "false" => false,
            _ => return Err(StateHeaderError::Corrupt),
        },
    };
    if label.tokens.len() != layout.boundary_tokens as usize {
        return Err(StateHeaderError::Corrupt);
    }
    label.validate()?;
    if parsed.tensors().len() != layout.spans.len() {
        return Err(StateHeaderError::Corrupt);
    }
    let mut offset = 0usize;
    for (index, &span) in layout.spans.iter().enumerate() {
        let span = usize::try_from(span).map_err(|_| StateHeaderError::Corrupt)?;
        let info = parsed
            .info(&format!("{STATE_SPAN_PREFIX}{index}"))
            .ok_or(StateHeaderError::Corrupt)?;
        let end = offset.checked_add(span).ok_or(StateHeaderError::Corrupt)?;
        if info.dtype != Dtype::U8 || info.shape != [span] || info.data_offsets != (offset, end) {
            return Err(StateHeaderError::Corrupt);
        }
        offset = end;
    }
    Ok(StateHeader {
        layout,
        label,
        checksum: get("checksum")?.to_string(),
        header_len,
    })
}

/// Evict least-recently-used entries until `incoming` fits both the
/// logical quota and the physical free-space reserve. Clearing goes
/// through the same type-safe [`clear_entry`] path as failed-load pruning,
/// and an entry is de-indexed (bytes debited, eviction counted) only once
/// its canonical name is actually clear — quarantining an obstructing
/// directory counts, since the name becomes writable again. A name that
/// cannot be cleared keeps its index entry and is skipped for the rest of
/// this pass, so one stuck entry can neither spin the loop nor falsify
/// accounting. The reserve check never trusts logical index sizes:
/// availability is re-sampled (statvfs) after every clearing, so entries
/// that free no bytes — already missing, or quarantined rather than
/// deleted — can never admit a write that would breach the reserve floor.
#[cfg(test)]
#[cfg_attr(not(unix), allow(dead_code))]
fn evict_for_write(shared: &Shared, incoming: u64) -> Result<(), String> {
    evict_for_write_for(shared, None, incoming)
}

fn evict_for_write_for(
    shared: &Shared,
    replace_key: Option<ColdCacheKey>,
    incoming: u64,
) -> Result<(), String> {
    let (_, mut available) = shared.space()?;
    let mut index = shared
        .index
        .lock()
        .map_err(|_| "cold-cache index mutex poisoned".to_string())?;
    // Refuse an impossible write BEFORE evicting anything. Both loop
    // conditions below are insensitive to how much has already been reclaimed
    // once `incoming` alone cannot fit: `total_bytes + incoming > quota` stays
    // true at `total_bytes == 0`, and the free-space branch stays true even
    // after every entry is gone. The loop would then evict the ENTIRE cache
    // one LRU entry at a time and still return the same error, so a single
    // oversized object (a gemma4 sliding sidecar runs to hundreds of MiB)
    // against a small quota — or any write on a nearly-full disk — silently
    // wipes a cache it was never able to join.
    if incoming > shared.quota_bytes {
        return Err(format!(
            "cold-cache write of {incoming} bytes exceeds the {} byte quota",
            shared.quota_bytes
        ));
    }
    // When overwriting an existing per-object key, charge only the net delta
    // against the logical quota and never evict `replace_key` itself: its old
    // file stays intact on disk until the replacement temp file atomically
    // renames over it, and replacing an identical-size state blob evicts zero
    // objects even at full quota. (Segment overwrites append to a segment and
    // do not reclaim the old segment in place, so only non-segment entries get
    // an in-place credit.)
    let mut existing_size = replace_key
        .and_then(|key| index.entries.get(&key))
        .filter(|entry| entry.segment.is_none())
        .map_or(0, |entry| entry.size);
    let mut unclearable = held_keys(shared);
    if let Some(key) = replace_key {
        unclearable.insert(key);
    }
    let mut unclearable_segs: HashSet<u64> = HashSet::new();
    let compute_reclaimable = |index: &CacheIndex,
                               unclearable: &HashSet<ColdCacheKey>,
                               unclearable_segs: &HashSet<u64>| {
        if index.segments.segments.is_empty() {
            return index.total_bytes.saturating_sub(
                unclearable
                    .iter()
                    .filter_map(|key| index.entries.get(key))
                    .map(|entry| entry.size)
                    .sum::<u64>(),
            );
        }
        let legacy_reclaimable: u64 = index
            .entries
            .iter()
            .filter(|&(key, entry)| entry.segment.is_none() && !unclearable.contains(key))
            .map(|(_, entry)| entry.size)
            .sum();
        let mut pinned_segs: HashSet<u64> = index
            .segments
            .segments
            .values()
            .filter(|seg| {
                unclearable_segs.contains(&seg.id)
                    || index.segments.is_busy_active(seg.id)
                    || !seg.live_keys.is_disjoint(unclearable)
            })
            .map(|seg| seg.id)
            .collect();
        // Propagate pinning across `tombstone_deps`: a tombstone segment cannot
        // be reclaimed while an older pinned segment it covers must survive.
        loop {
            let mut grew = false;
            for seg in index.segments.segments.values() {
                if !pinned_segs.contains(&seg.id)
                    && seg
                        .tombstone_deps
                        .iter()
                        .any(|dep| pinned_segs.contains(dep))
                {
                    pinned_segs.insert(seg.id);
                    grew = true;
                }
            }
            if !grew {
                break;
            }
        }
        let seg_reclaimable: u64 = index
            .segments
            .segments
            .values()
            .filter(|seg| !pinned_segs.contains(&seg.id))
            .map(|seg| seg.write_cursor)
            .sum();
        legacy_reclaimable.saturating_add(seg_reclaimable)
    };
    let mut reclaimable = compute_reclaimable(&index, &unclearable, &unclearable_segs);
    while index
        .total_bytes
        .saturating_sub(existing_size)
        .saturating_add(incoming)
        > shared.quota_bytes
        || available < shared.reserve_bytes.saturating_add(incoming)
    {
        // Re-sync any keys newly pinned via `hold_keys` since the initial
        // snapshot or previous iteration (`index` -> `held` lock order) before
        // checking quota/free-space feasibility or picking the next victim.
        {
            let held = shared
                .held
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let mut added_any = false;
            for &key in held.keys() {
                if unclearable.insert(key) {
                    added_any = true;
                }
            }
            if added_any {
                reclaimable = compute_reclaimable(&index, &unclearable, &unclearable_segs);
            }
        }
        // Refuse before destroying one more live entry for a write the
        // survivors can no longer make room for on either axis (quota or
        // free disk space).
        if index
            .total_bytes
            .saturating_sub(existing_size)
            .saturating_sub(reclaimable)
            .saturating_add(incoming)
            > shared.quota_bytes
        {
            return Err("insufficient cold-cache quota for write".to_string());
        }
        if available.saturating_add(reclaimable) < shared.reserve_bytes.saturating_add(incoming) {
            return Err("insufficient disk space for cold-cache write".to_string());
        }
        match clear_oldest_victim(
            shared,
            &mut index,
            &mut unclearable,
            &mut unclearable_segs,
            Some(available.saturating_sub(shared.reserve_bytes)),
        ) {
            None => return Err("insufficient disk space for cold-cache write".to_string()),
            Some(false) => {
                reclaimable = compute_reclaimable(&index, &unclearable, &unclearable_segs);
                continue;
            }
            Some(true) => {}
        }
        // Release `shared.index` across `shared.space()` so concurrent index
        // readers (e.g. `contains_in`) never block behind `statvfs` and test
        // space hooks cannot invert lock order with `shared.index`.
        drop(index);
        let (_, resampled) = shared.space()?;
        available = resampled;
        index = shared
            .index
            .lock()
            .map_err(|_| "cold-cache index mutex poisoned".to_string())?;
        existing_size = replace_key
            .and_then(|key| index.entries.get(&key))
            .filter(|entry| entry.segment.is_none())
            .map_or(0, |entry| entry.size);
        reclaimable = compute_reclaimable(&index, &unclearable, &unclearable_segs);
    }
    Ok(())
}

/// The objects a restore or spill in flight holds, to start an eviction's skip set.
fn held_keys(shared: &Shared) -> HashSet<ColdCacheKey> {
    shared
        .held
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .keys()
        .copied()
        .collect()
}

/// Clears `key` from the disk and the index: `true` once cleared, `false` when
/// its name could not be cleared or `key` became held after the pass began (it
/// joins `unclearable`).
fn clear_key(
    shared: &Shared,
    index: &mut CacheIndex,
    unclearable: &mut HashSet<ColdCacheKey>,
    key: ColdCacheKey,
) -> bool {
    let Some(name) = index.entries.get(&key).map(|entry| entry.file_name.clone()) else {
        return false;
    };
    // Keep `shared.held` locked under the already-held `shared.index` lock
    // (canonical lock order: `index -> held`) across the hold check, unlink,
    // and index removal so `hold_keys` and eviction are strictly mutually
    // ordered with zero TOCTOU window: either `hold_keys` wins and eviction
    // skips `key`, or `clear_key` finishes unlinking AND removing `key` from
    // `index` before `hold_keys` returns (so the caller's subsequent index
    // check observes `key` already gone).
    let held = shared
        .held
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if held.contains_key(&key) {
        drop(held);
        unclearable.insert(key);
        return false;
    }
    let cleared = match shared.root.stat_identity(&name) {
        Some((_, kind)) => clear_entry(&shared.root, &name, kind),
        // Either the entry already vanished (the unlink then observes
        // NotFound) or this platform reports no identities and the plain
        // unlink decides.
        None => entry_gone(shared.root.unlink(&name)),
    };
    if !cleared {
        drop(held);
        unclearable.insert(key);
        return false;
    }
    #[cfg(any(test, feature = "test-hooks"))]
    shared.run_after_unlink_before_deindex_hook();
    let removed = index.remove_entry(&key);
    if let Some(entry) = &removed {
        index.total_bytes = index.total_bytes.saturating_sub(entry.size);
    }
    drop(held);
    if let Some(entry) = removed {
        shared.stats.evictions.fetch_add(1, Ordering::Relaxed);
        if entry.group == ColdGroup::DFlash2State
            && let Ok(mut evicted) = shared.evicted.lock()
        {
            evicted.push(key);
        }
    }
    true
}

/// Evicts one `.coldseg` segment under the canonical `index -> held` lock
/// order. Never unlinks a segment containing any held key or currently active
/// `pwritev` batch. Open readers holding `Arc<File>` stay valid on Unix until
/// their read finishes.
fn clear_segment(
    shared: &Shared,
    index: &mut CacheIndex,
    unclearable: &mut HashSet<ColdCacheKey>,
    unclearable_segs: &mut HashSet<u64>,
    seg_id: u64,
) -> bool {
    if index.segments.is_busy_active(seg_id) {
        unclearable_segs.insert(seg_id);
        return false;
    }
    let Some((file_name, had_lock)) = index
        .segments
        .segments
        .get(&seg_id)
        .map(|seg| (seg.file_name.clone(), seg.holds_lock))
    else {
        return false;
    };
    // Acquire a non-blocking exclusive per-open-file-description lock before
    // unlinking so we NEVER evict a `.coldseg` that another manager/process
    // still owns as its active append target! `try_acquire_exclusive_lock`
    // is idempotent when this manager already holds the active lock (required
    // on Windows where `LockFileEx` is non-reentrant on the same handle).
    if !index
        .segments
        .segments
        .get_mut(&seg_id)
        .is_some_and(segment::SegmentMeta::try_acquire_exclusive_lock)
    {
        unclearable_segs.insert(seg_id);
        return false;
    }
    // Under LOCK_EX, confirm no sibling manager appended committed blocks or
    // tombstones past our indexed `write_cursor` (preventing stale managers
    // from silently deleting unseen committed records or covering tombstones).
    let tail_unchanged = index.segments.segments.get(&seg_id).is_some_and(|seg| {
        seg.file.metadata().ok().is_some_and(|meta| {
            segment::tail_has_no_committed_record(&seg.file, seg.write_cursor, meta.len())
        })
    });
    if !tail_unchanged {
        if !had_lock && let Some(seg) = index.segments.segments.get_mut(&seg_id) {
            seg.release_exclusive_lock();
        }
        unclearable_segs.insert(seg_id);
        return false;
    }
    let held = shared
        .held
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(seg) = index.segments.segments.get(&seg_id) {
        let mut any_held = false;
        for &key in &seg.live_keys {
            if held.contains_key(&key) {
                unclearable.insert(key);
                any_held = true;
            }
        }
        if any_held {
            drop(held);
            if !had_lock && let Some(seg) = index.segments.segments.get_mut(&seg_id) {
                seg.release_exclusive_lock();
            }
            unclearable_segs.insert(seg_id);
            return false;
        }
    }
    #[cfg(test)]
    if let Ok(hook) = shared.segment_unlink_fault_hook.lock()
        && let Some(hook) = hook.as_ref()
        && hook(&file_name)
    {
        drop(held);
        if !had_lock && let Some(seg) = index.segments.segments.get_mut(&seg_id) {
            seg.release_exclusive_lock();
        }
        unclearable_segs.insert(seg_id);
        return false;
    }
    let cleared = match shared.root.stat_identity(&file_name) {
        Some((_, kind)) => clear_entry(&shared.root, &file_name, kind),
        None => entry_gone(shared.root.unlink(&file_name)),
    };
    if !cleared {
        drop(held);
        if !had_lock && let Some(seg) = index.segments.segments.get_mut(&seg_id) {
            seg.release_exclusive_lock();
        }
        unclearable_segs.insert(seg_id);
        return false;
    }
    #[cfg(any(test, feature = "test-hooks"))]
    shared.run_after_unlink_before_deindex_hook();
    let removed_seg = index.segments.segments.remove(&seg_id);
    if index.segments.active_seg_id == Some(seg_id) {
        index.segments.active_seg_id = None;
    }
    index.segments.on_segment_removed(seg_id);
    let mut removed_live = 0u64;
    if let Some(mut seg) = removed_seg {
        seg.seal();
        index.total_bytes = index.total_bytes.saturating_sub(seg.write_cursor);
        for key in &seg.live_keys {
            if index
                .entries
                .get(key)
                .is_some_and(|e| e.segment.is_some_and(|loc| loc.seg_id == seg_id))
            {
                index.remove_entry(key);
                removed_live += 1;
            }
        }
    }
    drop(held);
    if removed_live > 0 {
        shared
            .stats
            .evictions
            .fetch_add(removed_live, Ordering::Relaxed);
    }
    true
}

/// Clears the next eviction victim across both per-object files and `.coldseg`
/// segments:
/// 1. Dead (0-live-key) non-busy acyclic segments first (zero live data lost).
/// 2. Oldest unheld victim comparing per-object files vs sealed acyclic segments.
/// 3. Tight-quota fallback: active non-busy acyclic segment if unheld.
/// 4. Sink SCC cycle fallback: crash-safely reclaims an unheld closed mutual
///    tombstone cycle (`S1 <-> S2`) produced by overlapping sibling managers.
fn clear_oldest_victim(
    shared: &Shared,
    index: &mut CacheIndex,
    unclearable: &mut HashSet<ColdCacheKey>,
    unclearable_segs: &mut HashSet<u64>,
    reserve_headroom: Option<u64>,
) -> Option<bool> {
    if index.segments.segments.is_empty() {
        let &key = index
            .entries
            .iter()
            .filter(|&(key, _)| !unclearable.contains(key))
            .min_by_key(|(_, entry)| entry.last_access)
            .map(|(key, _)| key)?;
        return Some(clear_key(shared, index, unclearable, key));
    }

    // Pass 1: dead segments (0 live keys, no live tombstone deps, not actively writing).
    if let Some(dead_id) = index
        .segments
        .segments
        .values()
        .find(|seg| {
            seg.live_keys.is_empty()
                && !unclearable_segs.contains(&seg.id)
                && !index.segments.is_busy_active(seg.id)
                && !seg.has_live_tombstone_deps(&index.segments.segments)
        })
        .map(|seg| seg.id)
    {
        return Some(clear_segment(
            shared,
            index,
            unclearable,
            unclearable_segs,
            dead_id,
        ));
    }

    // Pass 2: oldest unheld legacy/state file vs oldest unheld sealed segment
    // (skipping segments that still carry tombstones for surviving older segments
    // so older segments are always evicted first).
    let oldest_legacy = index
        .entries
        .iter()
        .filter(|&(key, entry)| entry.segment.is_none() && !unclearable.contains(key))
        .min_by_key(|(_, entry)| entry.last_access)
        .map(|(&key, entry)| (key, entry.last_access));

    let oldest_sealed_seg = index
        .segments
        .segments
        .values()
        .filter(|seg| {
            seg.sealed
                && !unclearable_segs.contains(&seg.id)
                && !index.segments.is_busy_active(seg.id)
                && seg.live_keys.is_disjoint(unclearable)
                && !seg.has_live_tombstone_deps(&index.segments.segments)
        })
        .min_by_key(|seg| seg.max_last_access)
        .map(|seg| (seg.id, seg.max_last_access));

    match (oldest_legacy, oldest_sealed_seg) {
        (Some((key, leg_ts)), Some((seg_id, seg_ts))) => {
            if leg_ts <= seg_ts {
                Some(clear_key(shared, index, unclearable, key))
            } else {
                Some(clear_segment(
                    shared,
                    index,
                    unclearable,
                    unclearable_segs,
                    seg_id,
                ))
            }
        }
        (Some((key, _)), None) => Some(clear_key(shared, index, unclearable, key)),
        (None, Some((seg_id, _))) => Some(clear_segment(
            shared,
            index,
            unclearable,
            unclearable_segs,
            seg_id,
        )),
        (None, None) => {
            // Pass 3: tight-quota fallback — seal and reclaim the active segment
            // if it is not busy, has no held/protected keys, and carries no
            // tombstones needed by surviving older segments.
            if let Some(active_id) = index.segments.active_seg_id {
                let can_reclaim = index.segments.segments.get(&active_id).is_some_and(|seg| {
                    !unclearable_segs.contains(&seg.id)
                        && !index.segments.is_busy_active(seg.id)
                        && seg.live_keys.is_disjoint(unclearable)
                        && !seg.has_live_tombstone_deps(&index.segments.segments)
                });
                if can_reclaim {
                    return Some(clear_segment(
                        shared,
                        index,
                        unclearable,
                        unclearable_segs,
                        active_id,
                    ));
                }
            }

            // Pass 4: crash-safe sink SCC cycle eviction fallback when every
            // remaining evictable segment is locked in a mutual tombstone cycle
            // (preferring dead cycles first, then oldest max_last_access).
            let chosen_cycle = index
                .segments
                .find_sink_tombstone_cycles()
                .into_iter()
                .filter(|comp| {
                    comp.iter().all(|id| {
                        !unclearable_segs.contains(id)
                            && !index.segments.is_busy_active(*id)
                            && index
                                .segments
                                .segments
                                .get(id)
                                .is_some_and(|seg| seg.live_keys.is_disjoint(unclearable))
                    })
                })
                .min_by_key(|comp| {
                    let all_dead = comp.iter().all(|id| {
                        index
                            .segments
                            .segments
                            .get(id)
                            .is_some_and(|seg| seg.live_keys.is_empty())
                    });
                    let max_ts = comp
                        .iter()
                        .filter_map(|id| index.segments.segments.get(id))
                        .map(|seg| seg.max_last_access)
                        .max()
                        .unwrap_or(0);
                    (!all_dead, max_ts)
                })?;

            Some(reclaim_segment_cycle(
                Some(shared),
                &shared.root,
                index,
                Some(unclearable),
                unclearable_segs,
                &chosen_cycle,
                true,
                reserve_headroom,
            ))
        }
    }
}

/// Clears the least recently used object not in `unclearable` from the disk
/// and the index: `None` when there is none, `Some(false)` when its name
/// could not be cleared (it joins `unclearable`).
#[cfg(test)]
#[allow(dead_code)]
fn clear_oldest(
    shared: &Shared,
    index: &mut CacheIndex,
    unclearable: &mut HashSet<ColdCacheKey>,
) -> Option<bool> {
    let mut unclearable_segs = HashSet::new();
    clear_oldest_victim(shared, index, unclearable, &mut unclearable_segs, None)
}

/// Cleanup after a failed load, under the same index lock the writer holds
/// across [rename + index publish]. The key is de-indexed only once the
/// canonical name is actually clear, so a de-indexed key can never leave
/// behind an obstruction that fails every later writer commit rename.
///
/// `observed_identity` identifies the entry that produced the failure:
/// `fstat` of the descriptor when the open succeeded, else a no-follow
/// stat taken right after a non-NotFound open failure, under the index
/// lock, so it can never be a writer replacement. A regular file at
/// the name is preserved (with its index entry) only on positive
/// replacement evidence — it carries a different identity than the
/// observed one, or it appeared where the failed open found nothing —
/// because only then can it be a writer's freshly renamed-in commit.
/// Without such evidence the entry can only fail again (corrupt payload,
/// or unopenable, e.g. mode 000), and a non-regular entry can never be a
/// writer commit nor be opened at all (`open_existing` rejects every
/// non-regular type after `fstat`), so both are cleared via
/// [`clear_entry`] and then de-indexed. When clearing fails the index
/// entry stays, and the next load miss for the key retries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PruneOutcome {
    /// Corrupt/missing/obstructing entry was cleared (or already absent) and
    /// de-indexed.
    Cleared,
    /// A live regular file with a different `FileIdentity` now occupies `name`;
    /// left untouched on disk and in the index.
    Replaced,
    /// Failed to clear the observed entry (e.g. transient unlink error); index
    /// entry kept so a later access can retry.
    Retained,
}

fn prune_failed_load(
    shared: &Shared,
    key: ColdCacheKey,
    name: &str,
    observed_identity: Option<FileIdentity>,
) {
    let _ = prune_failed_load_outcome(shared, key, name, observed_identity);
}

fn prune_failed_load_outcome(
    shared: &Shared,
    key: ColdCacheKey,
    name: &str,
    observed_identity: Option<FileIdentity>,
) -> PruneOutcome {
    let Ok(mut index) = shared.index.lock() else {
        return PruneOutcome::Retained;
    };
    let outcome = match shared.root.stat_identity(name) {
        Some((current, EntryKind::Regular)) if observed_identity != Some(current) => {
            PruneOutcome::Replaced
        }
        Some((_, kind)) => {
            if clear_entry(&shared.root, name, kind) {
                PruneOutcome::Cleared
            } else {
                PruneOutcome::Retained
            }
        }
        None => PruneOutcome::Cleared,
    };
    // De-index only the entry that actually names the file just cleared. The
    // group is part of the key derivation, so a sidecar and a block can never
    // share a key in the first place; checking the name keeps that a local,
    // checkable property instead of a cross-module assumption.
    if matches!(outcome, PruneOutcome::Cleared)
        && index
            .entries
            .get(&key)
            .is_some_and(|entry| entry.file_name == name)
        && let Some(entry) = index.remove_entry(&key)
    {
        index.total_bytes = index.total_bytes.saturating_sub(entry.size);
    }
    outcome
}

/// Clear whatever entry currently occupies canonical `name`, by observed
/// type — the single clearing path shared by eviction and failed-load
/// pruning. Regular and other non-directory entries have their directory
/// entry unlinked (`unlinkat` removes the entry itself, never a symlink's
/// target). An empty directory is removed with `unlinkat(REMOVEDIR)`; a
/// non-empty one is renamed aside to a quarantine name — unknown content
/// is never deleted — that the index scanner and startup cleanup ignore.
/// Returns whether the canonical name is clear afterwards (an entry that
/// vanished concurrently counts as cleared).
fn clear_entry(root: &RootDir, name: &str, kind: EntryKind) -> bool {
    match kind {
        EntryKind::Regular | EntryKind::Other => entry_gone(root.unlink(name)),
        EntryKind::Directory => match root.remove_dir_entry(name) {
            Ok(()) => true,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => true,
            Err(_) => root.rename(name, &quarantine_name(name)).is_ok(),
        },
    }
}

fn entry_gone(result: std::io::Result<()>) -> bool {
    match result {
        Ok(()) => true,
        Err(e) => e.kind() == std::io::ErrorKind::NotFound,
    }
}

/// Quarantine name for a directory obstructing a canonical block name.
/// Shaped like the writer temp convention (leading dot, pid + tick for
/// uniqueness) but matches neither `*.safetensors` nor
/// [`is_cold_cache_temp_file`], so quarantined directories are never
/// indexed and never deleted by startup cleanup.
fn quarantine_name(name: &str) -> String {
    format!(".blocked.{name}.{}.{}", std::process::id(), now_tick())
}

#[cfg_attr(not(any(unix, windows)), allow(dead_code))]
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
enum EntryKind {
    Regular,
    Directory,
    Other,
}

/// Stable on-disk identity of a regular file (device + inode on Unix, volume
/// serial + file index on Windows), preserved across atomic renames.
#[derive(Debug, Clone, Copy, Eq, Hash, PartialEq)]
pub struct FileIdentity {
    device: u64,
    inode: u64,
}

#[cfg(unix)]
fn open_identity(file: &File) -> Option<FileIdentity> {
    use std::os::unix::fs::MetadataExt;
    file.metadata().ok().map(|metadata| FileIdentity {
        device: metadata.dev(),
        inode: metadata.ino(),
    })
}

#[cfg(windows)]
fn open_identity(file: &File) -> Option<FileIdentity> {
    file_info_by_handle(file).map(|info| identity_from_win_info(&info))
}

#[cfg(not(any(unix, windows)))]
fn open_identity(_file: &File) -> Option<FileIdentity> {
    None
}

/// Push one cold object's bytes toward the storage device before the rename
/// that commits it.
///
/// Deliberately NOT [`File::sync_all`]: on Apple targets that is
/// `fcntl(F_FULLFSYNC)`, which flushes the drive's own volatile write cache
/// and is device-wide. Measured by `bench_write_path_phase_decomposition` on
/// a qwen3_5 dense block, the flush was 3.876 ms of a 4.267 ms per-object
/// service time; `fsync(2)` costs 0.089 ms of 0.432 ms in the same harness.
/// Because the writer is a single thread, every queued block waits behind that
/// drive round trip, so `Tw` is what a capture walk's per-block wait converges
/// to once its budget outruns the queue. Under `F_FULLFSYNC` that wait pinned
/// the persisted chain at exactly 9 blocks per turn no matter how fast the
/// producer ran (`bench_chain_advance_per_turn`); the walk no longer stops at a
/// refusal, so `Tw` now sets how long a budgeted walk TAKES rather than how far
/// it REACHES.
///
/// The guarantee that is dropped is power-loss durability, and only that:
/// `fsync(2)` still hands the bytes to the kernel's device queue, so process
/// death and kernel panic are unaffected. It also drops the implicit device
/// ordering barrier, so after a hard power cut the (journalled) rename may be
/// present while the payload extents are not.
///
/// That is affordable here because this is a cache whose every read
/// re-derives [`payload_checksum`] over the tensor payload and compares it
/// against the value recorded at write time ([`decode_block`],
/// [`decode_sidecar`]). A mismatch is an `Err`, and `load_object_bounded`
/// turns `Err` into a miss plus a prune, so a torn object costs one
/// recomputed prefix and can never be handed to inference as data.
#[cfg(unix)]
fn sync_payload(file: &File) -> std::io::Result<()> {
    rustix::fs::fsync(file).map_err(std::io::Error::from)
}

/// On Windows, [`File::sync_all`] issues Win32 `FlushFileBuffers` so committed
/// payloads leave the OS file cache before rename, preserving `drain()`'s
/// durability guarantee and surfacing flush errors. Sequential per-file flushes
/// cap throughput around ~205-257 blks/s on NVMe, so [`writer_loop`] batches
/// queued KV blocks on Windows and runs `sync_payload` concurrently across a
/// small persistent worker pool before FIFO atomic rename and index publish.
#[cfg(windows)]
fn sync_payload(file: &File) -> std::io::Result<()> {
    file.sync_all()
}

/// Other non-unix platforms keep `sync_all`.
#[cfg(not(any(unix, windows)))]
fn sync_payload(file: &File) -> std::io::Result<()> {
    file.sync_all()
}

/// Canonical filename for a cold object. KV keeps the historical
/// `<64-hex>.safetensors`; every other group gets its label as an infix
/// (`<64-hex>.conv_state.safetensors`), so the two namespaces are disjoint on
/// disk as well as in the key derivation, and the dashboard can account them
/// separately (packages/dashboard/src/cache.ts).
fn object_file_name(key: &ColdCacheKey, group: ColdGroup) -> String {
    match group {
        ColdGroup::Kv => format!("{}{OBJECT_SUFFIX}", key.to_hex()),
        other => format!("{}.{}{OBJECT_SUFFIX}", key.to_hex(), other.label()),
    }
}

/// Inverse of [`object_file_name`]. `None` for anything that is not a
/// canonical cold object (writer temps, quarantined obstructions, foreign
/// files), so the index scanner never adopts a name it could not later
/// resolve back to the same file.
fn parse_object_name(name: &str) -> Option<(ColdCacheKey, ColdGroup)> {
    let stem = name.strip_suffix(OBJECT_SUFFIX)?;
    if let Some(key) = ColdCacheKey::from_hex(stem) {
        return Some((key, ColdGroup::Kv));
    }
    let (hex, label) = stem.split_once('.')?;
    let key = ColdCacheKey::from_hex(hex)?;
    let group = ColdGroup::from_label(label)?;
    // `kv` as an infix would name a second file for a KV key; only the bare
    // hex form is canonical for that group.
    (group != ColdGroup::Kv).then_some((key, group))
}

fn encode_block(block: &ColdCacheBlock) -> Result<Vec<u8>, String> {
    let token_bytes: Vec<u8> = block.tokens.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut owned: Vec<(String, &[u8])> = Vec::with_capacity(1 + block.layers.len() * 2);
    owned.push(("tokens".to_string(), &token_bytes));
    for (i, layer) in block.layers.iter().enumerate() {
        owned.push((format!("layer.{i}.key"), &layer.keys));
        owned.push((format!("layer.{i}.value"), &layer.values));
    }
    let checksum = payload_checksum(&owned);
    let views: Result<Vec<_>, _> = owned
        .iter()
        .map(|(name, data)| {
            TensorView::new(Dtype::U8, vec![data.len()], data).map(|view| (name.as_str(), view))
        })
        .collect();
    let mut metadata = HashMap::new();
    metadata.insert("abi".to_string(), CACHE_ABI.to_string());
    metadata.insert("key".to_string(), block.key.to_hex());
    metadata.insert("fingerprint".to_string(), block.fingerprint.to_hex());
    metadata.insert("checksum".to_string(), checksum);
    metadata.insert(
        "block_size".to_string(),
        block.layout.block_size.to_string(),
    );
    metadata.insert(
        "num_layers".to_string(),
        block.layout.num_layers.to_string(),
    );
    metadata.insert(
        "num_kv_heads".to_string(),
        block.layout.num_kv_heads.to_string(),
    );
    metadata.insert("head_size".to_string(), block.layout.head_size.to_string());
    metadata.insert("cache_dtype".to_string(), block.layout.cache_dtype.clone());
    metadata.insert(
        "key_bytes".to_string(),
        block.layout.key_bytes_per_layer.to_string(),
    );
    metadata.insert(
        "value_bytes".to_string(),
        block.layout.value_bytes_per_layer.to_string(),
    );
    serialize(views.map_err(|e| e.to_string())?, Some(metadata)).map_err(|e| e.to_string())
}

/// Streaming `payload_checksum` directly over a [`ColdCacheBlock`] with zero
/// intermediate `token_bytes` or descriptor `Vec` allocations. Produces the
/// exact byte-for-byte digest expected by [`decode_block`] and older binaries.
fn block_payload_checksum(block: &ColdCacheBlock) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"mlx-node:cold-cache-payload:v1\0");
    hasher.update((6u64).to_le_bytes());
    hasher.update(b"tokens");
    hasher.update(((block.tokens.len() * size_of::<u32>()) as u64).to_le_bytes());
    for &tok in &block.tokens {
        hasher.update(tok.to_le_bytes());
    }
    for (i, layer) in block.layers.iter().enumerate() {
        let kname = format!("layer.{i}.key");
        hasher.update((kname.len() as u64).to_le_bytes());
        hasher.update(kname.as_bytes());
        hasher.update((layer.keys.len() as u64).to_le_bytes());
        hasher.update(&layer.keys);

        let vname = format!("layer.{i}.value");
        hasher.update((vname.len() as u64).to_le_bytes());
        hasher.update(vname.as_bytes());
        hasher.update((layer.values.len() as u64).to_le_bytes());
        hasher.update(&layer.values);
    }
    hex_encode(&hasher.finalize())
}

/// Serialize a validated KV block directly into a 16 KiB-aligned v1 segment
/// record (`REC_FLAG_DATA = 0`, 128-byte header) with zero intermediate
/// payload allocation and a single data copy, preserving 100% rollback
/// compatibility with older binaries.
fn encode_block_into_segment_record(
    block: &ColdCacheBlock,
    last_access: u128,
) -> Result<(aligned_io::AlignedIoBuf, u64, u64), String> {
    let token_bytes_len = block
        .tokens
        .len()
        .checked_mul(size_of::<u32>())
        .ok_or_else(|| "cold-cache token byte length overflow".to_string())?;
    let mut tensor_bytes = token_bytes_len;
    for layer in &block.layers {
        tensor_bytes = tensor_bytes
            .checked_add(layer.keys.len())
            .and_then(|n| n.checked_add(layer.values.len()))
            .ok_or_else(|| "cold-cache block tensor byte length overflow".to_string())?;
    }

    let checksum = block_payload_checksum(block);
    let fields: [(&str, String); 11] = [
        ("abi", CACHE_ABI.to_string()),
        ("key", block.key.to_hex()),
        ("fingerprint", block.fingerprint.to_hex()),
        ("checksum", checksum),
        ("block_size", block.layout.block_size.to_string()),
        ("num_layers", block.layout.num_layers.to_string()),
        ("num_kv_heads", block.layout.num_kv_heads.to_string()),
        ("head_size", block.layout.head_size.to_string()),
        ("cache_dtype", block.layout.cache_dtype.clone()),
        ("key_bytes", block.layout.key_bytes_per_layer.to_string()),
        (
            "value_bytes",
            block.layout.value_bytes_per_layer.to_string(),
        ),
    ];
    let mut json = String::with_capacity(640 + block.layers.len() * 140);
    json.push_str("{\"__metadata__\":{");
    for (index, (name, value)) in fields.iter().enumerate() {
        if index > 0 {
            json.push(',');
        }
        push_json_string(&mut json, name);
        json.push(':');
        push_json_string(&mut json, value);
    }
    json.push('}');

    let mut offset = 0usize;
    let push_tensor = |json: &mut String, name: &str, len: usize, offset: &mut usize| {
        let start = *offset;
        let end = start + len;
        json.push_str(",\"");
        json.push_str(name);
        json.push_str("\":{\"dtype\":\"U8\",\"shape\":[");
        json.push_str(&len.to_string());
        json.push_str("],\"data_offsets\":[");
        json.push_str(&start.to_string());
        json.push(',');
        json.push_str(&end.to_string());
        json.push_str("]}");
        *offset = end;
    };
    push_tensor(&mut json, "tokens", token_bytes_len, &mut offset);
    for (i, layer) in block.layers.iter().enumerate() {
        push_tensor(
            &mut json,
            &format!("layer.{i}.key"),
            layer.keys.len(),
            &mut offset,
        );
        push_tensor(
            &mut json,
            &format!("layer.{i}.value"),
            layer.values.len(),
            &mut offset,
        );
    }
    json.push('}');
    debug_assert_eq!(offset, tensor_bytes);

    let padded_json = json.len().next_multiple_of(8);
    let payload_len = 8usize
        .checked_add(padded_json)
        .and_then(|n| n.checked_add(tensor_bytes))
        .ok_or_else(|| "cold-cache segment payload size overflow".to_string())?;

    let (buf, slot_bytes) = segment::encode_record_aligned_in_place(
        block.key,
        block.fingerprint,
        last_access,
        payload_len,
        |dst| {
            let mut cursor = 0usize;
            dst[cursor..cursor + 8].copy_from_slice(&(padded_json as u64).to_le_bytes());
            cursor += 8;
            dst[cursor..cursor + json.len()].copy_from_slice(json.as_bytes());
            cursor += json.len();
            let pad = padded_json - json.len();
            if pad > 0 {
                dst[cursor..cursor + pad].fill(b' ');
                cursor += pad;
            }
            for &tok in &block.tokens {
                dst[cursor..cursor + 4].copy_from_slice(&tok.to_le_bytes());
                cursor += 4;
            }
            for layer in &block.layers {
                let klen = layer.keys.len();
                dst[cursor..cursor + klen].copy_from_slice(&layer.keys);
                cursor += klen;
                let vlen = layer.values.len();
                dst[cursor..cursor + vlen].copy_from_slice(&layer.values);
                cursor += vlen;
            }
            debug_assert_eq!(cursor, payload_len);
        },
    )
    .map_err(|e| format!("encode segment record: {e}"))?;

    Ok((buf, payload_len as u64, slot_bytes))
}

/// Parse, verify (single contiguous SHA-256 pass over the full SafeTensors
/// payload in [`segment::verify_record_payload`]), and decode one v1
/// `.coldseg` KV data record slice without running a redundant second
/// per-tensor SHA-256 loop.
fn decode_segment_record(
    slice: &[u8],
    key: ColdCacheKey,
    fingerprint: ColdCacheFingerprint,
    expected_payload_len: u64,
    expected_slot_bytes: u64,
) -> Result<ColdCacheBlock, String> {
    let hdr = segment::parse_record_header(slice)
        .filter(|hdr| {
            !hdr.is_tombstone
                && hdr.key == key
                && hdr.fingerprint == fingerprint
                && hdr.payload_len == expected_payload_len
                && hdr.slot_bytes == expected_slot_bytes
        })
        .ok_or_else(|| "cold-cache segment record header mismatch".to_string())?;
    let payload = segment::verify_record_payload(&hdr, slice)
        .ok_or_else(|| "cold-cache segment record payload digest mismatch".to_string())?;
    decode_block_inner(payload, key, fingerprint, false)
}

fn decode_block(
    bytes: &[u8],
    expected_key: ColdCacheKey,
    expected_fingerprint: ColdCacheFingerprint,
) -> Result<ColdCacheBlock, String> {
    decode_block_inner(bytes, expected_key, expected_fingerprint, true)
}

fn decode_block_inner(
    bytes: &[u8],
    expected_key: ColdCacheKey,
    expected_fingerprint: ColdCacheFingerprint,
    verify_inner_checksum: bool,
) -> Result<ColdCacheBlock, String> {
    let (_, header) = SafeTensors::read_metadata(bytes).map_err(|e| e.to_string())?;
    let metadata = header
        .metadata()
        .as_ref()
        .ok_or_else(|| "cold-cache metadata missing".to_string())?;
    let tensors = SafeTensors::deserialize(bytes).map_err(|e| e.to_string())?;
    let get = |name: &str| {
        metadata
            .get(name)
            .cloned()
            .ok_or_else(|| format!("cold-cache metadata `{name}` missing"))
    };
    if get("abi")? != CACHE_ABI
        || get("key")? != expected_key.to_hex()
        || get("fingerprint")? != expected_fingerprint.to_hex()
    {
        return Err("cold-cache identity/ABI mismatch".to_string());
    }
    let parse = |name: &str| -> Result<u32, String> {
        get(name)?
            .parse::<u32>()
            .map_err(|_| format!("invalid cold-cache metadata `{name}`"))
    };
    let parse_usize = |name: &str| -> Result<usize, String> {
        get(name)?
            .parse::<usize>()
            .map_err(|_| format!("invalid cold-cache metadata `{name}`"))
    };
    let layout = ColdCacheLayout {
        block_size: parse("block_size")?,
        num_layers: parse("num_layers")?,
        num_kv_heads: parse("num_kv_heads")?,
        head_size: parse("head_size")?,
        cache_dtype: get("cache_dtype")?,
        key_bytes_per_layer: parse_usize("key_bytes")?,
        value_bytes_per_layer: parse_usize("value_bytes")?,
    };
    let token_data = tensors.tensor("tokens").map_err(|e| e.to_string())?;
    let token_bytes = token_data.data();
    if token_bytes.len() % 4 != 0 {
        return Err("cold-cache tokens have invalid byte length".to_string());
    }
    let tokens = token_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| u32::from_le_bytes(*chunk))
        .collect();
    // `num_layers` comes from untrusted metadata; a valid block has exactly
    // `1 + 2*num_layers` tensors (`tokens` plus each layer's key/value).
    // Checking it against the actually-deserialized tensor count (itself
    // bounded by the byte-capped read) keeps the `Vec::with_capacity` below
    // from being sized by a forged huge value.
    if (layout.num_layers as usize)
        .checked_mul(2)
        .and_then(|n| n.checked_add(1))
        != Some(tensors.len())
    {
        return Err("cold-cache tensor count does not match num_layers".to_string());
    }
    let mut layers = Vec::with_capacity(layout.num_layers as usize);
    for i in 0..layout.num_layers as usize {
        layers.push(ColdLayerBlock {
            keys: tensors
                .tensor(&format!("layer.{i}.key"))
                .map_err(|e| e.to_string())?
                .data()
                .to_vec(),
            values: tensors
                .tensor(&format!("layer.{i}.value"))
                .map_err(|e| e.to_string())?
                .data()
                .to_vec(),
        });
    }
    let block = ColdCacheBlock {
        key: expected_key,
        fingerprint: expected_fingerprint,
        tokens,
        layout,
        layers,
    };
    block.validate()?;

    let expected_checksum = get("checksum")?;
    if expected_checksum.len() != 64 || !expected_checksum.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("cold-cache payload checksum metadata invalid".to_string());
    }
    if verify_inner_checksum {
        let mut owned: Vec<(String, &[u8])> = Vec::with_capacity(1 + block.layers.len() * 2);
        owned.push(("tokens".to_string(), token_bytes));
        for (i, layer) in block.layers.iter().enumerate() {
            owned.push((format!("layer.{i}.key"), &layer.keys));
            owned.push((format!("layer.{i}.value"), &layer.values));
        }
        if payload_checksum(&owned) != expected_checksum {
            return Err("cold-cache payload checksum mismatch".to_string());
        }
    }
    Ok(block)
}

fn sidecar_tensor_name(layer: usize, slot: usize) -> String {
    format!("layer.{layer}.state.{slot}")
}

/// Serialize a sidecar into its own safetensors object. The container shape
/// is deliberately NOT the block shape — no `tokens` tensor, `state`-named
/// descriptors, and a `group` metadata field — so the two object types can
/// never be confused even before their disjoint keys and filenames are
/// considered.
fn encode_sidecar(sidecar: &ColdSidecar) -> Result<Vec<u8>, String> {
    sidecar.validate()?;
    let per_layer = sidecar.layout.tensors_per_layer as usize;
    let mut owned: Vec<(String, &[u8])> = Vec::with_capacity(sidecar.tensors.len());
    for (index, tensor) in sidecar.tensors.iter().enumerate() {
        owned.push((
            sidecar_tensor_name(index / per_layer, index % per_layer),
            tensor.as_slice(),
        ));
    }
    let checksum = payload_checksum(&owned);
    let views: Result<Vec<_>, _> = owned
        .iter()
        .map(|(name, data)| {
            TensorView::new(Dtype::U8, vec![data.len()], data).map(|view| (name.as_str(), view))
        })
        .collect();
    let mut metadata = HashMap::new();
    metadata.insert("abi".to_string(), CACHE_ABI.to_string());
    metadata.insert(
        "group".to_string(),
        sidecar.layout.group.label().to_string(),
    );
    metadata.insert("key".to_string(), sidecar.key.to_hex());
    metadata.insert("fingerprint".to_string(), sidecar.fingerprint.to_hex());
    metadata.insert("checksum".to_string(), checksum);
    metadata.insert(
        "boundary_tokens".to_string(),
        sidecar.layout.boundary_tokens.to_string(),
    );
    metadata.insert(
        "num_layers".to_string(),
        sidecar.layout.num_layers.to_string(),
    );
    metadata.insert(
        "tensors_per_layer".to_string(),
        sidecar.layout.tensors_per_layer.to_string(),
    );
    metadata.insert("dtype".to_string(), sidecar.layout.dtype.clone());
    metadata.insert(
        "dims".to_string(),
        sidecar
            .layout
            .dims
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(","),
    );
    metadata.insert(
        "bytes_per_tensor".to_string(),
        sidecar.layout.bytes_per_tensor.to_string(),
    );
    serialize(views.map_err(|e| e.to_string())?, Some(metadata)).map_err(|e| e.to_string())
}

/// Inverse of [`encode_sidecar`], fail-closed at every step: a missing or
/// unparsable field, a `group`/`key`/`fingerprint`/`abi` that does not match
/// what the caller asked for, a tensor count that disagrees with
/// `num_layers * tensors_per_layer`, a tensor of the wrong byte length, or a
/// payload checksum mismatch all return `Err` — which the loader turns into a
/// miss plus a corruption bump plus a prune. Nothing here can panic or
/// allocate from an untrusted count: the `Vec` is reserved only after the
/// metadata counts have been checked against the deserialized tensor count,
/// which is itself bounded by the byte-capped read.
fn decode_sidecar(
    bytes: &[u8],
    expected_key: ColdCacheKey,
    expected_fingerprint: ColdCacheFingerprint,
    expected_group: ColdGroup,
) -> Result<ColdSidecar, String> {
    if expected_group == ColdGroup::Kv {
        return Err("cold-cache sidecars must not use the KV group".to_string());
    }
    let (_, header) = SafeTensors::read_metadata(bytes).map_err(|e| e.to_string())?;
    let metadata = header
        .metadata()
        .as_ref()
        .ok_or_else(|| "cold-cache sidecar metadata missing".to_string())?;
    let tensors = SafeTensors::deserialize(bytes).map_err(|e| e.to_string())?;
    let get = |name: &str| {
        metadata
            .get(name)
            .cloned()
            .ok_or_else(|| format!("cold-cache sidecar metadata `{name}` missing"))
    };
    if get("abi")? != CACHE_ABI
        || get("group")? != expected_group.label()
        || get("key")? != expected_key.to_hex()
        || get("fingerprint")? != expected_fingerprint.to_hex()
    {
        return Err("cold-cache sidecar identity/ABI mismatch".to_string());
    }
    let parse = |name: &str| -> Result<u32, String> {
        get(name)?
            .parse::<u32>()
            .map_err(|_| format!("invalid cold-cache sidecar metadata `{name}`"))
    };
    let dims_field = get("dims")?;
    let mut dims = Vec::new();
    for part in dims_field.split(',') {
        if dims.len() == MAX_SIDECAR_DIMS {
            return Err("cold-cache sidecar dims count out of range".to_string());
        }
        dims.push(
            part.parse::<u32>()
                .map_err(|_| "invalid cold-cache sidecar metadata `dims`".to_string())?,
        );
    }
    let layout = ColdSidecarLayout {
        group: expected_group,
        boundary_tokens: parse("boundary_tokens")?,
        num_layers: parse("num_layers")?,
        tensors_per_layer: parse("tensors_per_layer")?,
        dtype: get("dtype")?,
        dims,
        bytes_per_tensor: get("bytes_per_tensor")?
            .parse::<usize>()
            .map_err(|_| "invalid cold-cache sidecar metadata `bytes_per_tensor`".to_string())?,
    };
    // `num_layers`/`tensors_per_layer` are untrusted metadata; a valid
    // sidecar has exactly their product of tensors. Checking that against the
    // actually-deserialized tensor count (bounded by the byte-capped read)
    // keeps the reservation below from being sized by a forged value.
    if layout.tensors_per_layer > MAX_SIDECAR_TENSORS_PER_LAYER
        || layout.tensor_count() != Some(tensors.len())
    {
        return Err("cold-cache sidecar tensor count does not match layout".to_string());
    }
    let per_layer = layout.tensors_per_layer as usize;
    let mut state = Vec::with_capacity(tensors.len());
    for index in 0..tensors.len() {
        state.push(
            tensors
                .tensor(&sidecar_tensor_name(index / per_layer, index % per_layer))
                .map_err(|e| e.to_string())?
                .data()
                .to_vec(),
        );
    }
    let sidecar = ColdSidecar {
        key: expected_key,
        fingerprint: expected_fingerprint,
        layout,
        tensors: state,
    };
    // Structural validation (including per-tensor byte lengths) before the
    // checksum, so a forged header can never make the checksum the only gate.
    sidecar.validate()?;

    let mut owned = Vec::with_capacity(sidecar.tensors.len());
    for (index, tensor) in sidecar.tensors.iter().enumerate() {
        owned.push((
            sidecar_tensor_name(index / per_layer, index % per_layer),
            tensor.as_slice(),
        ));
    }
    if payload_checksum(&owned) != get("checksum")? {
        return Err("cold-cache sidecar payload checksum mismatch".to_string());
    }
    Ok(sidecar)
}

fn payload_checksum<T: AsRef<[u8]>>(tensors: &[(String, T)]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"mlx-node:cold-cache-payload:v1\0");
    for (name, data) in tensors {
        let data = data.as_ref();
        hasher.update((name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update((data.len() as u64).to_le_bytes());
        hasher.update(data);
    }
    hex_encode(&hasher.finalize())
}

/// Minimum age before `rebuild_index` may unlink a corrupt/empty `.coldseg`
/// file so a concurrently starting external writer can never lose its file.
const STALE_CORRUPT_SEGMENT_AGE: Duration = Duration::from_secs(60);

fn rebuild_index(root: &RootDir) -> Result<CacheIndex, String> {
    let mut index = CacheIndex::default();
    let mut segment_files: Vec<(u64, String)> = Vec::new();
    for name in root.entry_names()? {
        if let Some(seg_id) = segment::parse_segment_file_name(&name) {
            segment_files.push((seg_id, name));
            continue;
        }
        let Some((key, group)) = parse_object_name(&name) else {
            if is_cold_cache_temp_file(&name)
                || is_dead_segment_temp_file(&name)
                || is_retired_gdn_sidecar(&name)
            {
                let _ = root.unlink(&name);
            }
            continue;
        };
        let Some((size, last_access)) = root.stat_file(&name) else {
            continue;
        };
        index.entries.insert(
            key,
            IndexEntry {
                group,
                file_name: name,
                segment: None,
                size,
                last_access,
            },
        );
        index.total_bytes = index.total_bytes.saturating_add(size);
    }

    // Scan `.coldseg` files and collect all data + tombstone records for
    // causal replay ordered by `(last_access, seg_id, offset)`.
    segment_files.sort_by_key(|(id, _)| *id);
    let mut max_seg_id = 0u64;
    let mut events: Vec<(u128, u64, u64, String, segment::RecoveredRecord)> = Vec::new();
    let now = SystemTime::now();

    for (seg_id, name) in segment_files {
        max_seg_id = max_seg_id.max(seg_id);
        let Ok(file) = root.open_existing(&name) else {
            continue;
        };
        let Ok(meta) = file.metadata() else {
            continue;
        };
        let file_len = meta.len();
        let is_fresh = meta
            .modified()
            .ok()
            .and_then(|mtime| now.duration_since(mtime).ok())
            .is_none_or(|age| age < STALE_CORRUPT_SEGMENT_AGE);
        let Some((created_ns, clean_cursor, records)) =
            segment::scan_segment_for_recovery(&file, seg_id, file_len)
        else {
            if !is_fresh && aligned_io::try_lock_segment_exclusive(&file) {
                aligned_io::unlock_segment(&file);
                drop(file);
                let _ = root.unlink(&name);
            }
            continue;
        };
        if records.is_empty() {
            if !is_fresh && aligned_io::try_lock_segment_exclusive(&file) {
                aligned_io::unlock_segment(&file);
                drop(file);
                let _ = root.unlink(&name);
            }
            continue;
        }
        index.segments.segments.insert(
            seg_id,
            segment::SegmentMeta {
                id: seg_id,
                file_name: name.clone(),
                file: Arc::new(file),
                write_cursor: clean_cursor,
                sealed: true,
                holds_lock: false,
                max_last_access: created_ns,
                live_keys: HashSet::new(),
                tombstone_deps: HashSet::new(),
                tombstone_ts: HashMap::new(),
                duplicate_data_keys: HashSet::new(),
            },
        );
        for rec in records {
            events.push((rec.last_access, seg_id, rec.offset, name.clone(), rec));
        }
    }

    // Seed causal timestamp map with any legacy `.safetensors` files already indexed.
    let mut latest_ts: HashMap<ColdCacheKey, u128> = index
        .entries
        .iter()
        .map(|(&k, e)| (k, e.last_access))
        .collect();

    // Build `tombstone_deps` incrementally in strict `(ts, seg_id, offset)`
    // causal order so a tombstone only depends on segments that carried data
    // records for `key` STRICTLY BEFORE the tombstone — never later
    // reinsertions (preventing tombstone dependency cycles across restarts).
    let mut seen_data_segs_by_key: HashMap<ColdCacheKey, HashSet<u64>> = HashMap::new();

    events.sort_by_key(|(ts, seg_id, offset, _, _)| (*ts, *seg_id, *offset));
    for (ts, seg_id, _offset, name, rec) in events {
        if !rec.is_tombstone {
            index.segments.record_data_key(seg_id, rec.key);
            seen_data_segs_by_key
                .entry(rec.key)
                .or_default()
                .insert(seg_id);
        } else if let Some(tomb_seg) = index.segments.segments.get_mut(&seg_id) {
            tomb_seg.record_tombstone(rec.key, ts);
            if let Some(holder_segs) = seen_data_segs_by_key.get(&rec.key) {
                for &dep_id in holder_segs {
                    if dep_id != seg_id {
                        tomb_seg.tombstone_deps.insert(dep_id);
                    }
                }
            }
        }
        if latest_ts.get(&rec.key).is_some_and(|&prev| ts < prev) {
            continue;
        }
        latest_ts.insert(rec.key, ts);
        index.segments.touch_segment(seg_id, ts);

        if rec.is_tombstone {
            // Suppress any older indexed copy (legacy or segment).
            if let Some(old) = index.entries.remove(&rec.key) {
                match old.segment {
                    None => {
                        index.total_bytes = index.total_bytes.saturating_sub(old.size);
                        let _ = root.unlink(&old.file_name);
                    }
                    Some(old_loc) => {
                        if let Some(old_seg) = index.segments.segments.get_mut(&old_loc.seg_id) {
                            old_seg.live_keys.remove(&rec.key);
                        }
                    }
                }
            }
        } else {
            let loc = segment::SegmentLocation {
                seg_id,
                offset: rec.offset,
                payload_len: rec.payload_len,
                slot_bytes: rec.slot_bytes,
            };
            if let Some(old) = index.entries.insert(
                rec.key,
                IndexEntry {
                    group: ColdGroup::Kv,
                    file_name: name,
                    segment: Some(loc),
                    size: rec.slot_bytes,
                    last_access: rec.last_access,
                },
            ) {
                match old.segment {
                    None => {
                        index.total_bytes = index.total_bytes.saturating_sub(old.size);
                        let _ = root.unlink(&old.file_name);
                    }
                    Some(old_loc) if old_loc.seg_id != seg_id => {
                        if let Some(old_seg) = index.segments.segments.get_mut(&old_loc.seg_id) {
                            old_seg.live_keys.remove(&rec.key);
                        }
                    }
                    Some(_) => {}
                }
            }
            index
                .segments
                .mark_live_key(seg_id, rec.key, rec.last_access);
        }
    }

    // Set `last_seg_id` before cycle compaction so any temporary covering
    // tombstone segment receives an ID strictly greater than every recovered ID.
    index.segments.last_seg_id = max_seg_id;

    // Reap genuinely dead recovered segments (0 live keys, 0 surviving
    // tombstone deps, unlocked, and unchanged on disk), confirming each unlink
    // before cascading, then crash-safely compact any closed dead mutual
    // tombstone cycles (`S1 <-> S2`) produced by overlapping sibling managers.
    let _ = index
        .segments
        .reap_dead_segments(|seg| try_unlink_verified_segment(None, root, seg));
    reap_dead_tombstone_cycles(None, root, &mut index, false);
    for seg in index.segments.segments.values() {
        index.total_bytes = index.total_bytes.saturating_add(seg.write_cursor);
    }

    Ok(index)
}

/// Returns `true` ONLY for a staged segment temp file (`.seg-{hex}.{pid}.{nonce}.tmp`)
/// whose owning process is confirmed dead (`ESRCH`) and is NOT the current
/// process — so concurrent processes and in-process sibling managers never
/// unlink each other's staged segments during startup.
fn is_dead_segment_temp_file(name: &str) -> bool {
    let Some(pid) = segment::parse_segment_temp_pid(name) else {
        return false;
    };
    if pid == std::process::id() {
        return false;
    }
    #[cfg(unix)]
    {
        // SAFETY: `kill(pid, 0)` probes process existence without sending a signal.
        let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
        rc == -1 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
    }
    #[cfg(not(unix))]
    {
        false
    }
}

/// Matches exactly the temp-file names `persist_block` creates
/// (`.{64-hex key}.{pid}.{tick}.tmp`) so startup cleanup can never remove
/// foreign files from a directory it was mistakenly pointed at.
fn is_cold_cache_temp_file(name: &str) -> bool {
    let Some(body) = name
        .strip_prefix('.')
        .and_then(|rest| rest.strip_suffix(".tmp"))
    else {
        return false;
    };
    let mut parts = body.split('.');
    let (Some(key), Some(pid), Some(tick), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    let is_digits = |value: &str| !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit());
    hex_decode_32(key).is_some() && is_digits(pid) && is_digits(tick)
}

/// Exact `<64-hex>.gdn_state.safetensors` only, so foreign files survive.
fn is_retired_gdn_sidecar(name: &str) -> bool {
    name.strip_suffix(".gdn_state.safetensors")
        .and_then(hex_decode_32)
        .is_some()
}

fn now_tick() -> u128 {
    static LAST: Mutex<u128> = Mutex::new(0);
    let wall = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let next = wall.max(last.saturating_add(1));
    *last = next;
    next
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        output.push(HEX[(byte >> 4) as usize] as char);
        output.push(HEX[(byte & 0x0f) as usize] as char);
    }
    output
}

fn hex_decode_32(value: &str) -> Option<[u8; 32]> {
    if value.len() != 64 {
        return None;
    }
    fn nibble(value: u8) -> Option<u8> {
        match value {
            b'0'..=b'9' => Some(value - b'0'),
            b'a'..=b'f' => Some(value - b'a' + 10),
            b'A'..=b'F' => Some(value - b'A' + 10),
            _ => None,
        }
    }
    let mut output = [0u8; 32];
    for (i, pair) in value.as_bytes().as_chunks::<2>().0.iter().enumerate() {
        output[i] = nibble(pair[0])? << 4 | nibble(pair[1])?;
    }
    Some(output)
}

#[cfg(all(test, target_os = "macos"))]
mod restore_decomposition_bench {
    //! Measurement-only harness (temporary, `#[ignore]`d, not part of any gate).
    //! Decomposes the per-block cold-tier restore cost into named phases using
    //! the real `qwen3-0.6b-mlx-bf16` pool geometry.
    use super::tests::{fingerprint, temp_root};
    use super::*;
    use crate::metal::MetalDtype;
    use crate::{PagedAttentionConfig, hash_tokens};

    const BENCH_LAYERS: u32 = 28;
    const BENCH_KV_HEADS: u32 = 8;
    const BENCH_HEAD_SIZE: u32 = 128;
    const BENCH_BLOCK_SIZE: u32 = 16;
    const BENCH_BLOCKS: usize = 64;

    fn ms(d: Duration) -> f64 {
        d.as_secs_f64() * 1e3
    }

    fn pct(part: f64, whole: f64) -> f64 {
        if whole <= 0.0 {
            0.0
        } else {
            part / whole * 100.0
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "measurement harness; run explicitly with --ignored"]
    fn bench_restore_block_phase_decomposition() {
        let config = PagedAttentionConfig {
            block_size: BENCH_BLOCK_SIZE,
            gpu_memory_mb: 4096,
            head_size: BENCH_HEAD_SIZE,
            num_kv_heads: BENCH_KV_HEADS,
            num_layers: BENCH_LAYERS,
            max_seq_len: Some(4096),
            max_batch_size: Some(1),
        };
        let total_blocks = (BENCH_BLOCKS * 2 + 4) as u32;
        let pool = match LayerKVPool::new(config, total_blocks, total_blocks, MetalDtype::BFloat16)
        {
            Ok(pool) => pool,
            Err(e) => {
                eprintln!("skipping bench: {e}");
                return;
            }
        };
        let per_side = (BENCH_KV_HEADS * BENCH_HEAD_SIZE * BENCH_BLOCK_SIZE * 2) as usize;
        let payload_bytes = per_side * 2 * BENCH_LAYERS as usize;
        eprintln!(
            "geometry: {BENCH_LAYERS} layers x {BENCH_KV_HEADS} kv-heads x {BENCH_HEAD_SIZE} dim \
             x {BENCH_BLOCK_SIZE} tok bf16 = {payload_bytes} B/block ({:.2} MB)",
            payload_bytes as f64 / 1e6
        );

        let allocator = Mutex::new(BlockAllocator::new(
            total_blocks,
            total_blocks,
            BENCH_BLOCK_SIZE,
        ));
        let root = temp_root("bench-restore");
        let manager = ColdCacheManager::open_at(root.clone(), 8 * GIB, 0, 32).unwrap();

        // ---- populate: capture BENCH_BLOCKS real objects through the real writer.
        let source = allocator.lock().unwrap().allocate().unwrap();
        let keys: Vec<u8> = (0..per_side).map(|i| (i % 251) as u8).collect();
        let values: Vec<u8> = (0..per_side).map(|i| (250 - (i % 251)) as u8).collect();
        let mut capture_perlayer = Duration::ZERO;
        let t = Instant::now();
        for layer in 0..BENCH_LAYERS {
            pool.write_blocks_from_host(layer, &[source.block_id], &keys, &values)
                .unwrap();
        }
        capture_perlayer += t.elapsed();
        eprintln!(
            "seed upload of 1 block ({BENCH_LAYERS} write_blocks_from_host calls): {:.3} ms",
            ms(capture_perlayer)
        );

        let mut all_keys = Vec::new();
        let mut parent = None;
        // Capture is ~20x faster now that a block is one command buffer, so the
        // producer readily outruns the writer and `capture_and_enqueue` starts
        // returning `Ok(false)` (bounded-queue drop). The measurement needs all
        // BENCH_BLOCKS objects on disk, so back off and retry; `queue_full`
        // counts how often the frontier was hit.
        let mut queue_full = 0usize;
        for i in 0..BENCH_BLOCKS {
            let toks: Vec<u32> = (0..BENCH_BLOCK_SIZE)
                .map(|t| (i as u32) * 1000 + t)
                .collect();
            let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), parent, &toks, &[], 0, i);
            while !manager
                .capture_and_enqueue(&pool, &source, key, fingerprint(), &toks)
                .unwrap()
            {
                queue_full += 1;
                assert!(
                    manager.drain(Duration::from_secs(120)),
                    "writer must drain when the queue is full"
                );
            }
            parent = Some(key);
            all_keys.push((key, toks));
        }
        eprintln!(
            "populate: {BENCH_BLOCKS} blocks captured, write queue hit its bound {queue_full} \
             time(s)"
        );
        assert!(
            manager.drain(Duration::from_secs(120)),
            "writer must drain before measuring reads"
        );
        allocator.lock().unwrap().free(source);

        // ---- phase A: raw file read only (open + read syscalls, no decode).
        let mut raw_read = Duration::ZERO;
        let mut raw_bytes = 0usize;
        for (key, _) in &all_keys {
            let path = root.join(object_file_name(key, ColdGroup::Kv));
            let t = Instant::now();
            let bytes = fs::read(&path).unwrap();
            raw_read += t.elapsed();
            raw_bytes += bytes.len();
        }
        eprintln!(
            "[A] raw fs::read x{BENCH_BLOCKS} ({} B total): {:.3} ms total, {:.4} ms/block",
            raw_bytes,
            ms(raw_read),
            ms(raw_read) / BENCH_BLOCKS as f64
        );

        // ---- phase A2: same read again (page cache now warm) for cold-vs-warm split.
        let mut raw_read_warm = Duration::ZERO;
        for (key, _) in &all_keys {
            let path = root.join(object_file_name(key, ColdGroup::Kv));
            let t = Instant::now();
            let _ = fs::read(&path).unwrap();
            raw_read_warm += t.elapsed();
        }
        eprintln!(
            "[A2] raw fs::read again (warm page cache): {:.3} ms total, {:.4} ms/block",
            ms(raw_read_warm),
            ms(raw_read_warm) / BENCH_BLOCKS as f64
        );

        // ---- phase A3: TRUE cold read. `sudo purge` needs a password, so instead
        //      bypass the unified buffer cache per-descriptor with F_NOCACHE, which
        //      forces every read to reach the device.
        let mut nocache_read = Duration::ZERO;
        for (key, _) in &all_keys {
            let path = root.join(object_file_name(key, ColdGroup::Kv));
            let t = Instant::now();
            let f = File::open(&path).unwrap();
            unsafe {
                use std::os::fd::AsRawFd;
                assert_eq!(libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1), 0);
            }
            let mut buf = Vec::new();
            let mut f = f;
            f.read_to_end(&mut buf).unwrap();
            nocache_read += t.elapsed();
            assert_eq!(buf.len(), raw_bytes / BENCH_BLOCKS);
        }
        eprintln!(
            "[A3] fs read with F_NOCACHE (page cache bypassed, true device read): {:.3} ms total, \
             {:.4} ms/block",
            ms(nocache_read),
            ms(nocache_read) / BENCH_BLOCKS as f64
        );

        // ---- phase B: decode + checksum (load_bounded minus the raw read).
        let max_encoded = max_encoded_len_for_pool(&pool);
        let mut load_total = Duration::ZERO;
        for (key, _) in &all_keys {
            let t = Instant::now();
            let got = manager.load_bounded(*key, fingerprint(), max_encoded);
            load_total += t.elapsed();
            assert!(got.is_some(), "bench object must decode");
        }
        eprintln!(
            "[B] load_bounded (open+read+decode+sha256+touch) x{BENCH_BLOCKS}: {:.3} ms total, \
             {:.4} ms/block",
            ms(load_total),
            ms(load_total) / BENCH_BLOCKS as f64
        );

        // ---- phase C: sha256 alone over one payload, to size the checksum term.
        let sample = manager
            .load_bounded(all_keys[0].0, fingerprint(), max_encoded)
            .unwrap();
        let mut owned = Vec::with_capacity(1 + sample.layers.len() * 2);
        owned.push((
            "tokens".to_string(),
            sample.tokens.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ));
        for (i, layer) in sample.layers.iter().enumerate() {
            owned.push((format!("layer.{i}.key"), layer.keys.clone()));
            owned.push((format!("layer.{i}.value"), layer.values.clone()));
        }
        let t = Instant::now();
        for _ in 0..BENCH_BLOCKS {
            let _ = payload_checksum(&owned);
        }
        let sha_total = t.elapsed();
        eprintln!(
            "[C] payload_checksum (sha256 over {} B) x{BENCH_BLOCKS}: {:.4} ms/block",
            payload_bytes,
            ms(sha_total) / BENCH_BLOCKS as f64
        );

        // ---- phase C2: the extra clone decode_block makes just to feed the checksum.
        let t = Instant::now();
        for _ in 0..BENCH_BLOCKS {
            let mut o = Vec::with_capacity(1 + sample.layers.len() * 2);
            o.push((
                "tokens".to_string(),
                sample.tokens.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ));
            for (i, layer) in sample.layers.iter().enumerate() {
                o.push((format!("layer.{i}.key"), layer.keys.clone()));
                o.push((format!("layer.{i}.value"), layer.values.clone()));
            }
            std::hint::black_box(&o);
        }
        let clone_total = t.elapsed();
        eprintln!(
            "[C2] decode_block's checksum-only payload clone x{BENCH_BLOCKS}: {:.4} ms/block",
            ms(clone_total) / BENCH_BLOCKS as f64
        );

        // ---- phase D: device upload, exactly as restore_block issues it
        //      (one write_blocks_from_host per layer => per-layer commit+wait).
        let scratch = allocator.lock().unwrap().allocate().unwrap();
        let mut upload_total = Duration::ZERO;
        for _ in 0..BENCH_BLOCKS {
            let t = Instant::now();
            for (layer_idx, layer) in sample.layers.iter().enumerate() {
                pool.write_blocks_from_host(
                    layer_idx as u32,
                    &[scratch.block_id],
                    &layer.keys,
                    &layer.values,
                )
                .unwrap();
            }
            upload_total += t.elapsed();
        }
        eprintln!(
            "[D] device upload, {BENCH_LAYERS} x write_blocks_from_host (per-layer commit+wait) \
             x{BENCH_BLOCKS}: {:.3} ms total, {:.4} ms/block",
            ms(upload_total),
            ms(upload_total) / BENCH_BLOCKS as f64
        );

        // ---- phase D2: the same upload as restore_block issues it TODAY —
        //      one write_block_all_layers => a single commit+wait per block.
        let borrowed: Vec<(&[u8], &[u8])> = sample
            .layers
            .iter()
            .map(|layer| (layer.keys.as_slice(), layer.values.as_slice()))
            .collect();
        let mut upload_batched = Duration::ZERO;
        for _ in 0..BENCH_BLOCKS {
            let t = Instant::now();
            pool.write_block_all_layers(scratch.block_id, &borrowed)
                .unwrap();
            upload_batched += t.elapsed();
        }
        eprintln!(
            "[D2] device upload, 1 x write_block_all_layers (single commit+wait) x{BENCH_BLOCKS}: \
             {:.3} ms total, {:.4} ms/block  ({:.2}x faster than [D])",
            ms(upload_batched),
            ms(upload_batched) / BENCH_BLOCKS as f64,
            ms(upload_total) / ms(upload_batched)
        );

        // ---- phase G: the CAPTURE direction, which runs on the inference
        //      thread on every turn that captures — not just on restore turns.
        //      G is the old per-layer readback shape, G2 the batched one that
        //      capture_and_enqueue uses now.
        let mut capture_per_layer = Duration::ZERO;
        for _ in 0..BENCH_BLOCKS {
            let t = Instant::now();
            let mut layers = Vec::with_capacity(BENCH_LAYERS as usize);
            for layer in 0..BENCH_LAYERS {
                layers.push(
                    pool.read_blocks_to_host(layer, &[scratch.block_id])
                        .unwrap(),
                );
            }
            capture_per_layer += t.elapsed();
            std::hint::black_box(&layers);
        }
        let mut capture_batched = Duration::ZERO;
        for _ in 0..BENCH_BLOCKS {
            let t = Instant::now();
            let layers = pool.read_block_all_layers(scratch.block_id).unwrap();
            capture_batched += t.elapsed();
            std::hint::black_box(&layers);
        }
        eprintln!(
            "[G] capture readback, {BENCH_LAYERS} x read_blocks_to_host (per-layer commit+wait) \
             x{BENCH_BLOCKS}: {:.3} ms total, {:.4} ms/block",
            ms(capture_per_layer),
            ms(capture_per_layer) / BENCH_BLOCKS as f64
        );
        eprintln!(
            "[G2] capture readback, 1 x read_block_all_layers (single commit+wait) \
             x{BENCH_BLOCKS}: {:.3} ms total, {:.4} ms/block  ({:.2}x faster than [G])",
            ms(capture_batched),
            ms(capture_batched) / BENCH_BLOCKS as f64,
            ms(capture_per_layer) / ms(capture_batched)
        );
        allocator.lock().unwrap().free(scratch);

        // ---- phase E: full restore_block, production path, as ground truth.
        let mut restore_total = Duration::ZERO;
        let mut restored_blocks = Vec::new();
        let mut parent_ok = 0usize;
        for (i, (key, toks)) in all_keys.iter().enumerate() {
            let identity = RestorePrefixIdentity {
                hot_hash: hash_tokens(toks, if i == 0 { 0 } else { parent_ok as u64 }, &[]),
                tokens: toks.clone(),
                parent_hot_hash: 0,
                extra_keys: vec![],
                cache_salt: 0,
                block_index: i,
            };
            let t = Instant::now();
            let got = manager.restore_block(&pool, &allocator, *key, fingerprint(), &identity);
            restore_total += t.elapsed();
            if let Some(b) = got {
                restored_blocks.push(b);
                parent_ok += 1;
            }
        }
        eprintln!(
            "[E] restore_block end-to-end x{BENCH_BLOCKS} ({} succeeded): {:.3} ms total, {:.4} \
             ms/block",
            restored_blocks.len(),
            ms(restore_total),
            ms(restore_total) / BENCH_BLOCKS as f64
        );

        let n = BENCH_BLOCKS as f64;
        let e2e = ms(restore_total) / n;
        let a = ms(raw_read_warm) / n;
        let b = ms(load_total) / n;
        // `restore_block` uploads through the batched path now, so the
        // decomposition of the measured [E] must use [D2], not [D].
        let d = ms(upload_batched) / n;
        eprintln!("\n=== per-block decomposition (ms, % of restore_block e2e) ===");
        eprintln!("  open+read (warm)        {:8.3}  {:5.1}%", a, pct(a, e2e));
        eprintln!(
            "  decode+sha256 (B - A)   {:8.3}  {:5.1}%",
            b - a,
            pct(b - a, e2e)
        );
        eprintln!(
            "    of which sha256       {:8.3}  {:5.1}%",
            ms(sha_total) / n,
            pct(ms(sha_total) / n, e2e)
        );
        eprintln!(
            "    of which extra clone  {:8.3}  {:5.1}%",
            ms(clone_total) / n,
            pct(ms(clone_total) / n, e2e)
        );
        eprintln!("  device upload (batched) {:8.3}  {:5.1}%", d, pct(d, e2e));
        eprintln!(
            "  bookkeeping (E-B-D2)    {:8.3}  {:5.1}%",
            e2e - b - d,
            pct(e2e - b - d, e2e)
        );
        eprintln!("  ------------------------------------------");
        eprintln!("  restore_block e2e       {:8.3}  100.0%", e2e);
        eprintln!(
            "  (upload before batching was {:.3} ms/block; the old e2e would be {:.3} ms)",
            ms(upload_total) / n,
            e2e - d + ms(upload_total) / n
        );

        {
            let mut g = allocator.lock().unwrap();
            for blk in restored_blocks {
                g.free(blk);
            }
        }

        // ---- phase F: CONTENDED load. The reader's `openat` sits inside the same
        //      index mutex the writer holds across `renameat` + the index publish
        //      (cold_cache.rs:1727-1758), and nothing drains the write queue before
        //      a restore. Reproduce that overlap: keep the writer committing while
        //      the same objects are loaded.
        // A CPU-only clone of one captured block; `enqueue` needs no GPU, so the
        // writer thread can drive real commits (encode + fsync + rename + dir
        // fsync) without touching the pool.
        let template = sample.clone();
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_w = Arc::clone(&stop);
        let mgr2 = Arc::new(ColdCacheManager::open_at(root.clone(), 8 * GIB, 0, 8).unwrap());
        let mgr2_w = Arc::clone(&mgr2);
        let writer = std::thread::spawn(move || {
            let mut accepted = 0usize;
            let mut i = 1_000_000usize;
            while !stop_w.load(Ordering::Relaxed) {
                let toks: Vec<u32> = (0..BENCH_BLOCK_SIZE).map(|t| i as u32 * 31 + t).collect();
                let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &toks, &[], 0, 0);
                let mut b = template.clone();
                b.key = key;
                b.tokens = toks;
                if matches!(mgr2_w.enqueue(b), Ok(true)) {
                    accepted += 1;
                }
                i += 1;
            }
            accepted
        });
        std::thread::sleep(Duration::from_millis(500));
        let mut load_contended = Duration::ZERO;
        for (key, _) in &all_keys {
            let t = Instant::now();
            let _ = manager.load_bounded(*key, fingerprint(), max_encoded);
            load_contended += t.elapsed();
        }
        stop.store(true, Ordering::Relaxed);
        let writes = writer.join().unwrap();
        eprintln!(
            "\n[F] load_bounded while a writer commits concurrently ({writes} writes accepted): \
             {:.3} ms total, {:.4} ms/block  ({:.2}x the quiet {:.4} ms/block)",
            ms(load_contended),
            ms(load_contended) / n,
            (ms(load_contended) / n) / (ms(load_total) / n),
            ms(load_total) / n
        );

        drop(mgr2);
        drop(manager);
        let _ = fs::remove_dir_all(&root);
    }
}

#[cfg(all(test, target_os = "macos"))]
mod write_decomposition_bench {
    //! Measurement-only harness (temporary, `#[ignore]`d, not part of any
    //! gate). Decomposes the writer thread's per-object service time `Tw` —
    //! which is exactly [`persist_block`]: `validate` + [`encode_block`] +
    //! [`persist_encoded`] — into named phases, then re-measures the same
    //! phases with the payload `fsync` swapped for cheaper barriers.
    //!
    //! Nothing here touches Metal. The writer thread only ever sees owned host
    //! bytes, so the payload is synthesised on the host at the real
    //! `qwen3-0.6b-mlx-bf16` geometry (28 layers x 8 KV heads x 128 head dim x
    //! 16 tokens, bf16 = 1,835,008 payload bytes per block).
    //!
    //! Sampling is ROUND-ROBIN across the sync variants, rotated one position
    //! per round, because this machine is not guaranteed quiet. Block
    //! structured sampling ("run 128 of variant A, then 128 of variant B")
    //! attributes any drift in background load to whichever variant happened
    //! to be running during it; round-robin spreads that drift across all
    //! variants, and the rotation stops any variant from permanently owning
    //! the first (cache-cold) or last position within a round. Each round is
    //! labelled with whether a `rustc`/`cargo` was running immediately before
    //! AND immediately after it, so a quiet-only subset can be reported
    //! alongside the full set.
    //!
    //! The variants exist to separate three different costs that
    //! `File::sync_all` conflates on macOS:
    //! - `sync_all` — what production did before [`sync_payload`], kept as the
    //!   speedup baseline.
    //! - plain `fsync(2)` — the POSIX flush, which on APFS does NOT push the
    //!   drive's own write cache. Comparing it against `sync_all` is the
    //!   direct in-process test of whether `sync_all` really issues
    //!   `F_FULLFSYNC` on this platform. This is what production calls now.
    //! - `F_BARRIERFSYNC` — an I/O ordering barrier with no device flush.
    //! - nothing at all — the floor.
    use super::tests::{fingerprint, temp_root};
    use super::*;
    use crate::PagedAttentionConfig;
    use crate::metal::MetalDtype;
    use std::os::fd::AsRawFd;

    const BENCH_BLOCK_SIZE: usize = 16;
    /// bf16.
    const BENCH_ELEMENT: usize = 2;

    /// One family's paged-KV block shape. Only full-attention layers hold
    /// paged KV, so `layers` is the full-attention layer count, not the
    /// model's depth.
    #[derive(Clone, Copy)]
    struct Geometry {
        label: &'static str,
        layers: usize,
        kv_heads: usize,
        head_size: usize,
        /// Object size this shape is chosen to stand in for. Checked (to 1%)
        /// against what the production encoder actually emits before any
        /// timing runs, so a later edit to the numbers above cannot silently
        /// move the bench onto a payload no family writes.
        object_bytes: usize,
        /// Producer cost `Tc` for this shape, from
        /// [`bench_capture_cost_per_geometry`] on an M5 Max. The frontier `N`
        /// is steep in it, so it is per-geometry rather than one constant:
        /// a smaller block moves less data over the same GPU round trip.
        capture_ms: f64,
    }

    impl Geometry {
        /// K (and, identically, V) bytes for one layer of one block.
        const fn per_side(&self) -> usize {
            self.kv_heads * self.head_size * BENCH_BLOCK_SIZE * BENCH_ELEMENT
        }

        const fn payload_bytes(&self) -> usize {
            self.per_side() * 2 * self.layers
        }
    }

    /// The bench originally measured only the first of these. It is ~9x
    /// larger than the block the hybrid families actually persist, which
    /// inflates every payload-proportional phase (host clone, checksum,
    /// `write_all`) against the fixed per-object syscall costs — so `Tw`, and
    /// with it the frontier `N`, does not transfer between them.
    ///
    /// The two hybrid entries are shapes CHOSEN to land on the measured
    /// per-block object sizes (198,072 B dense, 329,760 B MoE); only
    /// full-attention layers hold paged KV, which is why their layer counts
    /// are far below model depth. They are not claimed to be those models'
    /// exact `(layers, kv_heads, head_size)` — what the writer's cost depends
    /// on is bytes per object and descriptor count, and both are matched to
    /// well under 1%.
    const GEOMETRIES: [Geometry; 3] = [
        Geometry {
            label: "qwen3-0.6b block  28 attn layers x 8 kv x 128",
            layers: 28,
            kv_heads: 8,
            head_size: 128,
            object_bytes: 1_839_952,
            capture_ms: 0.394,
        },
        Geometry {
            label: "qwen3_5 dense block  12 attn layers x 2 kv x 128",
            layers: 12,
            kv_heads: 2,
            head_size: 128,
            object_bytes: 198_072,
            capture_ms: 0.215,
        },
        Geometry {
            label: "qwen3_5 MoE block  20 attn layers x 2 kv x 128",
            layers: 20,
            kv_heads: 2,
            head_size: 128,
            object_bytes: 329_760,
            capture_ms: 0.201,
        },
    ];

    /// Measured rounds. One round writes one object per variant.
    const ROUNDS: usize = 128;
    /// Discarded rounds up front (first-touch page faults, directory growth,
    /// allocator warm-up).
    const WARMUP_ROUNDS: usize = 8;

    /// [`DEFAULT_QUEUE_DEPTH`].
    const QUEUE_DEPTH: f64 = DEFAULT_QUEUE_DEPTH as f64;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum SyncMode {
        /// `File::sync_all` — what production did before [`sync_payload`],
        /// kept as the speedup baseline.
        SyncAll,
        /// Production: POSIX `fsync(2)` via [`sync_payload`], no
        /// `F_FULLFSYNC`. Calling the production helper rather than
        /// re-implementing it makes the `(PRODUCTION)` label below a
        /// compile-time fact: reverting `sync_payload` to `sync_all` collapses
        /// this variant onto the baseline and the speedup column reads 1.00x.
        PlainFsync,
        /// `fcntl(F_BARRIERFSYNC)`: ordering barrier, no device flush.
        Barrier,
        /// No durability call at all.
        NoSync,
    }

    impl SyncMode {
        const ALL: [SyncMode; 4] = [
            SyncMode::SyncAll,
            SyncMode::PlainFsync,
            SyncMode::Barrier,
            SyncMode::NoSync,
        ];

        fn label(self) -> &'static str {
            match self {
                SyncMode::SyncAll => "sync_all (was production)",
                SyncMode::PlainFsync => "fsync(2) (PRODUCTION)",
                SyncMode::Barrier => "F_BARRIERFSYNC",
                SyncMode::NoSync => "none",
            }
        }

        fn slug(self) -> &'static str {
            match self {
                SyncMode::SyncAll => "syncall",
                SyncMode::PlainFsync => "fsync",
                SyncMode::Barrier => "barrier",
                SyncMode::NoSync => "nosync",
            }
        }

        fn apply(self, file: &File) -> Result<(), String> {
            match self {
                SyncMode::SyncAll => file
                    .sync_all()
                    .map_err(|e| format!("sync cold-cache file: {e}")),
                SyncMode::PlainFsync => {
                    sync_payload(file).map_err(|e| format!("sync cold-cache file: {e}"))
                }
                SyncMode::Barrier => {
                    // SAFETY: `F_BARRIERFSYNC` takes no third argument and the
                    // descriptor is an open, writable regular file owned by
                    // `file` for the whole call.
                    let rc = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_BARRIERFSYNC) };
                    if rc == -1 {
                        return Err(format!(
                            "F_BARRIERFSYNC cold-cache file: {}",
                            std::io::Error::last_os_error()
                        ));
                    }
                    Ok(())
                }
                SyncMode::NoSync => Ok(()),
            }
        }
    }

    /// Display order. The three `of which` rows sit INSIDE `encode_block`, so
    /// the percentage column deliberately sums to more than 100%.
    const PHASE_NAMES: [&str; 10] = [
        "encode_block+checksum",
        "  of which host clone",
        "  of which payload_checksum",
        "  of which serialize",
        "evict_for_write",
        "create_exclusive",
        "write_all",
        "file sync",
        "renameat+index publish",
        "directory fsync",
    ];

    #[derive(Clone, Copy, Default)]
    struct Phases {
        encode: f64,
        encode_clone: f64,
        encode_checksum: f64,
        encode_serialize: f64,
        evict: f64,
        create: f64,
        write: f64,
        sync: f64,
        commit: f64,
        dir_fsync: f64,
        total: f64,
    }

    impl Phases {
        fn phase(&self, index: usize) -> f64 {
            match index {
                0 => self.encode,
                1 => self.encode_clone,
                2 => self.encode_checksum,
                3 => self.encode_serialize,
                4 => self.evict,
                5 => self.create,
                6 => self.write,
                7 => self.sync,
                8 => self.commit,
                9 => self.dir_fsync,
                _ => unreachable!("phase index out of range"),
            }
        }
    }

    fn ms(d: Duration) -> f64 {
        d.as_secs_f64() * 1e3
    }

    fn pct(part: f64, whole: f64) -> f64 {
        if whole <= 0.0 {
            0.0
        } else {
            part / whole * 100.0
        }
    }

    /// Nearest-rank percentile over an already-sorted slice.
    fn percentile(sorted: &[f64], p: f64) -> f64 {
        if sorted.is_empty() {
            return f64::NAN;
        }
        let rank = (p * sorted.len() as f64).ceil().max(1.0) as usize;
        sorted[rank.min(sorted.len()) - 1]
    }

    fn summarize(values: &[f64]) -> (f64, f64, f64) {
        if values.is_empty() {
            return (f64::NAN, f64::NAN, f64::NAN);
        }
        let mut sorted = values.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).expect("durations are never NaN"));
        let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;
        (percentile(&sorted, 0.5), percentile(&sorted, 0.9), mean)
    }

    /// Whether a compile is running right now. Recorded as a per-round LABEL,
    /// not used as a gate: the background build belongs to another worktree
    /// and may outlive this run.
    fn compiler_running() -> bool {
        ["rustc", "cargo"].iter().any(|name| {
            std::process::Command::new("/usr/bin/pgrep")
                .args(["-x", name])
                .output()
                .map(|out| out.status.success())
                .unwrap_or(false)
        })
    }

    /// A block at one family's real geometry. Layer bytes differ per layer
    /// so no encoder or checksum can collapse them.
    fn bench_block(geometry: &Geometry, key: ColdCacheKey, tokens: Vec<u32>) -> ColdCacheBlock {
        let per_side = geometry.per_side();
        let layers = (0..geometry.layers)
            .map(|layer| ColdLayerBlock {
                keys: (0..per_side).map(|i| ((i + layer) % 251) as u8).collect(),
                values: (0..per_side)
                    .map(|i| (250 - ((i + layer) % 251)) as u8)
                    .collect(),
            })
            .collect();
        ColdCacheBlock {
            key,
            fingerprint: fingerprint(),
            tokens,
            layout: ColdCacheLayout {
                block_size: BENCH_BLOCK_SIZE as u32,
                num_layers: geometry.layers as u32,
                num_kv_heads: geometry.kv_heads as u32,
                head_size: geometry.head_size as u32,
                cache_dtype: "BFloat16".to_string(),
                key_bytes_per_layer: per_side,
                value_bytes_per_layer: per_side,
            },
            layers,
        }
    }

    /// Instrumented clone of [`encode_block`] (cold_cache.rs:2008-2051),
    /// split into the three costs it hides: the host clone that materialises
    /// every layer's K/V bytes into an owned `Vec` per tensor, the SHA-256
    /// over that payload, and the safetensors `serialize` that concatenates
    /// it all into the final buffer. Byte-for-byte identical output.
    fn encode_block_instrumented(
        block: &ColdCacheBlock,
        phases: &mut Phases,
    ) -> Result<Vec<u8>, String> {
        let t = Instant::now();
        let token_bytes: Vec<u8> = block.tokens.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut owned: Vec<(String, Vec<u8>)> = Vec::with_capacity(1 + block.layers.len() * 2);
        owned.push(("tokens".to_string(), token_bytes));
        for (i, layer) in block.layers.iter().enumerate() {
            owned.push((format!("layer.{i}.key"), layer.keys.clone()));
            owned.push((format!("layer.{i}.value"), layer.values.clone()));
        }
        phases.encode_clone = ms(t.elapsed());

        let t = Instant::now();
        let checksum = payload_checksum(&owned);
        phases.encode_checksum = ms(t.elapsed());

        let t = Instant::now();
        let views: Result<Vec<_>, _> = owned
            .iter()
            .map(|(name, data)| {
                TensorView::new(Dtype::U8, vec![data.len()], data).map(|view| (name.as_str(), view))
            })
            .collect();
        let mut metadata = HashMap::new();
        metadata.insert("abi".to_string(), CACHE_ABI.to_string());
        metadata.insert("key".to_string(), block.key.to_hex());
        metadata.insert("fingerprint".to_string(), block.fingerprint.to_hex());
        metadata.insert("checksum".to_string(), checksum);
        metadata.insert(
            "block_size".to_string(),
            block.layout.block_size.to_string(),
        );
        metadata.insert(
            "num_layers".to_string(),
            block.layout.num_layers.to_string(),
        );
        metadata.insert(
            "num_kv_heads".to_string(),
            block.layout.num_kv_heads.to_string(),
        );
        metadata.insert("head_size".to_string(), block.layout.head_size.to_string());
        metadata.insert("cache_dtype".to_string(), block.layout.cache_dtype.clone());
        metadata.insert(
            "key_bytes".to_string(),
            block.layout.key_bytes_per_layer.to_string(),
        );
        metadata.insert(
            "value_bytes".to_string(),
            block.layout.value_bytes_per_layer.to_string(),
        );
        let bytes =
            serialize(views.map_err(|e| e.to_string())?, Some(metadata)).map_err(|e| e.to_string());
        phases.encode_serialize = ms(t.elapsed());
        bytes
    }

    /// Instrumented clone of [`persist_block`] + [`persist_encoded`]
    /// (cold_cache.rs:1695-1776). Phase boundaries and lock scopes match the
    /// production body exactly — in particular the index guard spans
    /// `renameat` and the index publish, and the directory fsync runs after
    /// it — with only the payload-durability call parameterised. Production
    /// is untouched.
    fn persist_instrumented(
        shared: &Shared,
        block: &ColdCacheBlock,
        mode: SyncMode,
    ) -> Result<Phases, String> {
        let mut phases = Phases::default();
        let started = Instant::now();

        let t = Instant::now();
        block.validate()?;
        let bytes = encode_block_instrumented(block, &mut phases)?;
        phases.encode = ms(t.elapsed());

        let key = block.key;
        let group = ColdGroup::Kv;
        let size = bytes.len() as u64;

        let t = Instant::now();
        evict_for_write_for(shared, Some(key), size)?;
        phases.evict = ms(t.elapsed());

        let destination = object_file_name(&key, group);
        let temp = format!(
            ".{}.{}.{}.tmp",
            key.to_hex(),
            std::process::id(),
            now_tick()
        );

        let t = Instant::now();
        let mut file = shared
            .root
            .create_exclusive(&temp)
            .map_err(|e| format!("create cold-cache temp file: {e}"))?;
        phases.create = ms(t.elapsed());

        let outcome = (|| -> Result<(), String> {
            let t = Instant::now();
            file.write_all(&bytes)
                .map_err(|e| format!("write cold-cache file: {e}"))?;
            phases.write = ms(t.elapsed());

            let t = Instant::now();
            mode.apply(&file)?;
            phases.sync = ms(t.elapsed());

            let t = Instant::now();
            let mut index = shared
                .index
                .lock()
                .map_err(|_| "cold-cache index mutex poisoned".to_string())?;
            // No stats bump on the rename error: this harness calls the persist
            // body directly instead of going through the writer loop, and the
            // loop is where `write_errors` is counted. Matching production here
            // would count an error production counts elsewhere.
            shared
                .root
                .rename(&temp, &destination)
                .map_err(|e| format!("commit cold-cache file: {e}"))?;
            if let Some(old) = index.insert_entry(
                key,
                IndexEntry {
                    group,
                    file_name: destination.clone(),
                    segment: None,
                    size,
                    last_access: now_tick(),
                },
            ) {
                index.total_bytes = index.total_bytes.saturating_sub(old.size);
            }
            index.total_bytes = index.total_bytes.saturating_add(size);
            drop(index);
            phases.commit = ms(t.elapsed());

            let t = Instant::now();
            shared
                .sync()
                .map_err(|e| format!("sync cold-cache directory: {e}"))?;
            phases.dir_fsync = ms(t.elapsed());
            Ok(())
        })();
        if let Err(error) = outcome {
            let _ = shared.root.unlink(&temp);
            return Err(error);
        }
        shared
            .stats
            .bytes_written
            .fetch_add(size, Ordering::Relaxed);
        phases.total = ms(started.elapsed());
        Ok(phases)
    }

    fn report_variant(mode: SyncMode, samples: &[Phases], label: &str) {
        if samples.is_empty() {
            eprintln!("\n=== {} [{label}] === no samples", mode.label());
            return;
        }
        let totals: Vec<f64> = samples.iter().map(|s| s.total).collect();
        let (median_total, p90_total, mean_total) = summarize(&totals);
        eprintln!(
            "\n=== {} [{label}] === n={}   Tw median {:.3} ms  p90 {:.3} ms  mean {:.3} ms",
            mode.label(),
            samples.len(),
            median_total,
            p90_total,
            mean_total
        );
        eprintln!("  phase                     median      p90     mean   %of median Tw");
        for (index, name) in PHASE_NAMES.iter().enumerate() {
            let values: Vec<f64> = samples.iter().map(|s| s.phase(index)).collect();
            let (median, p90, mean) = summarize(&values);
            eprintln!(
                "  {name:<24}{median:8.3} {p90:8.3} {mean:8.3}   {:5.1}%",
                pct(median, median_total)
            );
        }
        eprintln!("  ---------------------------------------------------------------");
        eprintln!(
            "  {:<24}{:8.3} {:8.3} {:8.3}   100.0%",
            "Tw (total)", median_total, p90_total, mean_total
        );
    }

    /// Frontier fixed point `N = (Q+1)/(1 - Tc/Tw)`: how many blocks a
    /// back-to-back producer can enqueue before the bounded queue drops one.
    /// `None` once the writer is at least as fast as the producer, where the
    /// backlog never grows and no drop is reachable.
    fn frontier(tc: f64, tw: f64, q: f64) -> Option<f64> {
        let slack = 1.0 - tc / tw;
        (slack > 0.0).then(|| (q + 1.0) / slack)
    }

    /// Inverse of [`frontier`]: the queue depth that pushes the first drop out
    /// past `n` blocks. `None` when no depth is needed.
    fn required_depth(tc: f64, tw: f64, n: f64) -> Option<f64> {
        let slack = 1.0 - tc / tw;
        (slack > 0.0).then(|| (n * slack - 1.0).max(0.0))
    }

    #[test]
    #[ignore = "measurement harness; run explicitly with --ignored"]
    fn bench_write_path_phase_decomposition() {
        eprintln!(
            "sampling: {ROUNDS} measured rounds (+{WARMUP_ROUNDS} warmup) per geometry, \
             round-robin over {} variants, order rotated one position per round; one dedicated \
             cache root per variant so directory size and index size stay identical across them",
            SyncMode::ALL.len()
        );
        for geometry in &GEOMETRIES {
            measure_geometry(geometry);
        }
    }

    fn measure_geometry(geometry: &Geometry) {
        let payload_bytes = geometry.payload_bytes();
        eprintln!(
            "\n\n############ geometry: {} x {BENCH_BLOCK_SIZE} tok bf16 = {payload_bytes} B \
             payload/block ({:.3} MB), {} B encoded ############",
            geometry.label,
            payload_bytes as f64 / 1e6,
            geometry.object_bytes
        );

        // Fidelity gate: if the instrumented encoder does not produce the
        // object the production encoder produces, every number below is
        // measuring the wrong work. Compared through `decode_block` rather
        // than byte-wise because safetensors emits `__metadata__` in
        // `HashMap` iteration order, which differs between two calls.
        {
            let probe_tokens: Vec<u32> = (0..BENCH_BLOCK_SIZE as u32).collect();
            let probe_key =
                ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &probe_tokens, &[], 0, 0);
            let probe = bench_block(geometry, probe_key, probe_tokens);
            let mut scratch = Phases::default();
            let instrumented = encode_block_instrumented(&probe, &mut scratch).unwrap();
            let production = encode_block(&probe).unwrap();
            assert_eq!(
                instrumented.len(),
                production.len(),
                "instrumented encoder must match encode_block's byte length"
            );
            let drift = (production.len() as f64 - geometry.object_bytes as f64).abs()
                / geometry.object_bytes as f64;
            assert!(
                drift < 0.01,
                "{} encodes to {} B but stands in for a {} B object ({:.2}% off)",
                geometry.label,
                production.len(),
                geometry.object_bytes,
                drift * 100.0
            );
            assert_eq!(
                decode_block(&instrumented, probe_key, fingerprint()).unwrap(),
                decode_block(&production, probe_key, fingerprint()).unwrap(),
                "instrumented encoder must round-trip identically to encode_block"
            );
        }

        // One root per variant. Sharing a root would make the directory (and
        // so the directory fsync, and the index) 4x larger than production for
        // the same per-variant sample count, and would let one variant's
        // eviction pressure land on another's measurement.
        let roots: Vec<PathBuf> = SyncMode::ALL
            .iter()
            .map(|mode| temp_root(&format!("bench-write-{}-{}", geometry.layers, mode.slug())))
            .collect();
        // 8 GiB quota against ~235 MB written per root: eviction never fires,
        // so `evict_for_write` here is its steady-state no-evict cost
        // (fstatvfs + index mutex), which is what the writer pays on every
        // object until the cache is actually full.
        let managers: Vec<ColdCacheManager> = roots
            .iter()
            .map(|root| ColdCacheManager::open_at(root.clone(), 8 * GIB, 0, 8).unwrap())
            .collect();

        let mut samples: Vec<Vec<Phases>> = vec![Vec::new(); SyncMode::ALL.len()];
        let mut quiet_samples: Vec<Vec<Phases>> = vec![Vec::new(); SyncMode::ALL.len()];
        let mut quiet_rounds = 0usize;
        let mut serial = 0usize;

        for round in 0..(WARMUP_ROUNDS + ROUNDS) {
            let measured = round >= WARMUP_ROUNDS;
            let busy_before = compiler_running();
            for step in 0..SyncMode::ALL.len() {
                // Rotate so every variant occupies every position in the round
                // an equal number of times.
                let slot = (round + step) % SyncMode::ALL.len();
                let mode = SyncMode::ALL[slot];
                let tokens: Vec<u32> = (0..BENCH_BLOCK_SIZE)
                    .map(|t| (serial as u32) * 1000 + t as u32)
                    .collect();
                let key = ColdCacheKey::chain(
                    ColdGroup::Kv,
                    fingerprint(),
                    None,
                    &tokens,
                    &[],
                    0,
                    serial,
                );
                serial += 1;
                let block = bench_block(geometry, key, tokens);
                let phases = persist_instrumented(&managers[slot].shared, &block, mode)
                    .expect("bench write must persist");
                if measured {
                    samples[slot].push(phases);
                }
            }
            let quiet = !busy_before && !compiler_running();
            if measured && quiet {
                quiet_rounds += 1;
                for (slot, per_mode) in quiet_samples.iter_mut().enumerate() {
                    per_mode.push(*samples[slot].last().expect("round pushed a sample"));
                }
            }
        }

        eprintln!(
            "\nbackground load: {quiet_rounds}/{ROUNDS} measured rounds had NO rustc/cargo running \
             both immediately before and immediately after the round"
        );

        for (slot, mode) in SyncMode::ALL.iter().enumerate() {
            report_variant(*mode, &samples[slot], "all samples");
        }
        if quiet_rounds > 0 && quiet_rounds < ROUNDS {
            for (slot, mode) in SyncMode::ALL.iter().enumerate() {
                report_variant(*mode, &quiet_samples[slot], "quiet subset");
            }
        }

        for (set_label, set) in [("all samples", &samples), ("quiet subset", &quiet_samples)] {
            if set.iter().all(|s| s.is_empty()) {
                continue;
            }
            eprintln!(
                "\n=== Tw summary + frontier N, {set_label} (Tc = {} ms) ===",
                geometry.capture_ms
            );
            eprintln!(
                "  variant                  Tw med   Tw p90   speedup   N@Q=8   N@Q=8 (p90)   \
                 Q for N=128   Q for N=512"
            );
            let baseline = {
                let totals: Vec<f64> = set[0].iter().map(|s| s.total).collect();
                summarize(&totals).0
            };
            for (slot, mode) in SyncMode::ALL.iter().enumerate() {
                let totals: Vec<f64> = set[slot].iter().map(|s| s.total).collect();
                if totals.is_empty() {
                    continue;
                }
                let (median, p90, _) = summarize(&totals);
                let render = |value: Option<f64>| match value {
                    Some(v) => format!("{v:.1}"),
                    None => "never".to_string(),
                };
                eprintln!(
                    "  {:<22}{:8.3} {:8.3}   {:6.2}x  {:>7} {:>13} {:>13} {:>13}",
                    mode.label(),
                    median,
                    p90,
                    baseline / median,
                    render(frontier(geometry.capture_ms, median, QUEUE_DEPTH)),
                    render(frontier(geometry.capture_ms, p90, QUEUE_DEPTH)),
                    render(required_depth(geometry.capture_ms, median, 128.0)),
                    render(required_depth(geometry.capture_ms, median, 512.0)),
                );
            }
            eprintln!(
                "  N is the number of consecutive captured blocks before the bounded queue drops \
                 one. A 2048-token prompt at block_size 16 is 128 blocks, 8192 tokens is 512."
            );

            // Every variant above is still dominated by SHA-256 once the
            // device flush is gone. Subtracting the MEASURED per-sample
            // checksum time bounds what any checksum change could ever buy:
            // no cheaper hash can beat a free one. This is a bound derived
            // from measured data, not a measurement of a real implementation.
            eprintln!(
                "\n  projection: same samples with the measured payload_checksum time subtracted \
                 (upper bound on any checksum optimisation, e.g. a non-cryptographic hash)"
            );
            eprintln!(
                "  variant                 Tw' med  Tw' p90             N@Q=8   N@Q=8 (p90)   \
                 Q for N=128   Q for N=512"
            );
            for (slot, mode) in SyncMode::ALL.iter().enumerate() {
                let totals: Vec<f64> = set[slot]
                    .iter()
                    .map(|s| (s.total - s.encode_checksum).max(1e-6))
                    .collect();
                if totals.is_empty() {
                    continue;
                }
                let (median, p90, _) = summarize(&totals);
                let render = |value: Option<f64>| match value {
                    Some(v) => format!("{v:.1}"),
                    None => "never".to_string(),
                };
                eprintln!(
                    "  {:<22}{:8.3} {:8.3}            {:>7} {:>13} {:>13} {:>13}",
                    mode.label(),
                    median,
                    p90,
                    render(frontier(geometry.capture_ms, median, QUEUE_DEPTH)),
                    render(frontier(geometry.capture_ms, p90, QUEUE_DEPTH)),
                    render(required_depth(geometry.capture_ms, median, 128.0)),
                    render(required_depth(geometry.capture_ms, median, 512.0)),
                );
            }
            eprintln!(
                "  \"never\" means Tw <= Tc: the writer keeps up with the producer, the backlog \
                 never grows, and no queue depth is needed at all."
            );
        }

        drop(managers);
        for root in &roots {
            let _ = fs::remove_dir_all(root);
        }
    }

    /// Producer intervals to sweep in [`bench_chain_advance_per_turn`].
    /// Brackets every geometry's measured `Geometry::capture_ms`, because the
    /// frontier `N` is steep in `Tc` and a single point would hide that.
    const PRODUCER_INTERVALS_MS: [f64; 5] = [0.10, 0.20, 0.32, 0.50, 1.00];

    /// Cap on host bytes held as pre-built blocks in one trial.
    const CHAIN_TRIAL_BYTES: usize = 256 * 1024 * 1024;

    /// OBSERVED per-turn chain advance: how many consecutive blocks
    /// `ColdTierWalk::capture_chain` gets to persist before the bounded queue
    /// refuses one and the walk breaks.
    ///
    /// Everything reported about the chain so far has been arithmetic on the
    /// frontier `N = (Q+1)/(1 - Tc/Tw)`. This drives the real
    /// [`ColdCacheManager::enqueue`] against the real writer thread at a fixed
    /// producer interval and counts the accepted prefix directly, so the model
    /// can be checked rather than assumed. No Metal and no weights: the writer
    /// only ever sees owned host bytes, and the capture cost it is racing is
    /// reproduced by the interval.
    ///
    /// This is a measurement, NOT a gate. The separation between `sync_all`
    /// and `fsync(2)` here is a wall-clock effect of a few blocks on a shared
    /// machine, and asserting on it would be a flaky test dressed up as a
    /// guarantee. The defence against someone quietly restoring `sync_all` is
    /// [`sync_payload`]'s doc, the note in `docs/paged-cache.md`, and
    /// `SyncMode::PlainFsync` calling the production helper — not an
    /// assertion here.
    #[test]
    #[ignore = "measurement harness; run explicitly with --ignored"]
    fn bench_chain_advance_per_turn() {
        eprintln!(
            "observed chain advance: blocks accepted by enqueue() before the first Ok(false), \
             driving the real writer thread at queue depth {DEFAULT_QUEUE_DEPTH}"
        );
        for geometry in &GEOMETRIES {
            let cap = (CHAIN_TRIAL_BYTES / geometry.object_bytes).min(600);
            eprintln!(
                "\n=== {} ({} B/object, cap {cap} blocks/trial) ===",
                geometry.label, geometry.object_bytes
            );
            eprintln!(
                "  producer Tc     accepted   elapsed   implied Tw   tokens/turn   \
                 turns to 8192 tok"
            );
            for interval_ms in PRODUCER_INTERVALS_MS {
                let (accepted, elapsed_ms, hit_cap) =
                    chain_advance_trial(geometry, interval_ms, cap);
                // From the frontier relation, the Tw that would produce this
                // observed N: Tw = Tc / (1 - (Q+1)/N).
                let implied_tw = {
                    let slack = 1.0 - (QUEUE_DEPTH + 1.0) / accepted as f64;
                    if slack > 0.0 {
                        format!("{:8.3}", interval_ms / slack)
                    } else {
                        "       -".to_string()
                    }
                };
                let tokens = accepted * BENCH_BLOCK_SIZE;
                eprintln!(
                    "  {interval_ms:8.2} ms {:10}{}{elapsed_ms:9.1} ms {implied_tw}   \
                     {tokens:11}   {:16.1}",
                    accepted,
                    if hit_cap { "+" } else { " " },
                    512.0 / accepted as f64,
                );
            }
        }
        eprintln!(
            "\n  `+` marks a trial that hit the block cap without ever being refused. \
             8192 tokens at block_size {BENCH_BLOCK_SIZE} is 512 blocks."
        );
    }

    /// The producer cost `Tc` that [`bench_chain_advance_per_turn`] can only
    /// sweep: one `read_block_all_layers` round trip, which is exactly what
    /// [`ColdCacheManager::capture_and_enqueue`] pays on the inference thread
    /// per block. Source of every `Geometry::capture_ms`.
    ///
    /// `Tc` had only ever been measured at the qwen3-0.6b geometry, and the
    /// frontier `N` is steep in it, so the two shipping block sizes were the
    /// biggest unknown in every chain-advance number. Needs Metal; skips
    /// itself when a pool cannot be built.
    #[test]
    #[ignore = "measurement harness; run explicitly with --ignored"]
    fn bench_capture_cost_per_geometry() {
        eprintln!(
            "Tc: one read_block_all_layers round trip per block ({ROUNDS} rounds, \
             +{WARMUP_ROUNDS} warmup)"
        );
        for geometry in &GEOMETRIES {
            let total_blocks = 32u32;
            let config = PagedAttentionConfig {
                block_size: BENCH_BLOCK_SIZE as u32,
                gpu_memory_mb: 4096,
                head_size: geometry.head_size as u32,
                num_kv_heads: geometry.kv_heads as u32,
                num_layers: geometry.layers as u32,
                max_seq_len: Some(4096),
                max_batch_size: Some(1),
            };
            let pool =
                match LayerKVPool::new(config, total_blocks, total_blocks, MetalDtype::BFloat16) {
                    Ok(pool) => pool,
                    Err(e) => {
                        eprintln!("  {}: skipped ({e})", geometry.label);
                        continue;
                    }
                };
            let allocator = Mutex::new(BlockAllocator::new(
                total_blocks,
                total_blocks,
                BENCH_BLOCK_SIZE as u32,
            ));
            let Some(block) = allocator.lock().unwrap().allocate() else {
                eprintln!("  {}: skipped (no free block)", geometry.label);
                continue;
            };

            // Seed every layer so the readback moves real bytes rather than
            // whatever an untouched buffer holds.
            let per_side = geometry.per_side();
            let keys: Vec<u8> = (0..per_side).map(|i| (i % 251) as u8).collect();
            let values: Vec<u8> = (0..per_side).map(|i| (250 - (i % 251)) as u8).collect();
            for layer in 0..geometry.layers as u32 {
                pool.write_blocks_from_host(layer, &[block.block_id], &keys, &values)
                    .unwrap();
            }

            let mut samples = Vec::with_capacity(ROUNDS);
            for round in 0..(WARMUP_ROUNDS + ROUNDS) {
                let started = Instant::now();
                let read = pool.read_block_all_layers(block.block_id).unwrap();
                let elapsed = ms(started.elapsed());
                assert_eq!(
                    read.len(),
                    geometry.layers,
                    "readback must cover every layer"
                );
                if round >= WARMUP_ROUNDS {
                    samples.push(elapsed);
                }
            }
            let (median, p90, mean) = summarize(&samples);
            eprintln!(
                "  {:<52} Tc median {median:.3} ms  p90 {p90:.3} ms  mean {mean:.3} ms",
                geometry.label
            );
        }
    }

    /// One trial: feed pre-built blocks to `enqueue` exactly `interval_ms`
    /// apart and return `(accepted, elapsed_ms, hit_cap)`.
    ///
    /// Blocks are built up front so allocation never counts against the
    /// producer interval, and the pacing is a spin rather than a sleep
    /// because `thread::sleep` cannot resolve 0.1 ms on macOS.
    fn chain_advance_trial(
        geometry: &Geometry,
        interval_ms: f64,
        cap: usize,
    ) -> (usize, f64, bool) {
        let mut blocks: Vec<ColdCacheBlock> = Vec::with_capacity(cap);
        for serial in 0..cap {
            let tokens: Vec<u32> = (0..BENCH_BLOCK_SIZE)
                .map(|t| (serial as u32) * 1000 + t as u32)
                .collect();
            let key =
                ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &tokens, &[], 0, serial);
            blocks.push(bench_block(geometry, key, tokens));
        }

        let root = temp_root(&format!(
            "bench-chain-{}-{}",
            geometry.layers,
            (interval_ms * 100.0) as u64
        ));
        let manager = ColdCacheManager::open_at(root.clone(), 8 * GIB, 0, DEFAULT_QUEUE_DEPTH)
            .expect("open bench cache");

        let interval = Duration::from_secs_f64(interval_ms / 1000.0);
        let started = Instant::now();
        let mut accepted = 0usize;
        let mut hit_cap = true;
        for (index, block) in blocks.into_iter().enumerate() {
            let due = started + interval.saturating_mul(index as u32);
            while Instant::now() < due {
                std::hint::spin_loop();
            }
            match manager.enqueue(block).expect("writer must stay alive") {
                true => accepted += 1,
                false => {
                    hit_cap = false;
                    break;
                }
            }
        }
        let elapsed_ms = ms(started.elapsed());

        // Let the writer finish so the next trial starts from an idle drive
        // rather than inheriting this one's backlog.
        manager.drain(Duration::from_secs(60));
        drop(manager);
        let _ = fs::remove_dir_all(&root);
        (accepted, elapsed_ms, hit_cap)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn fingerprint() -> ColdCacheFingerprint {
        ColdCacheFingerprint::from_components([b"model".as_slice(), b"tokenizer".as_slice()])
    }

    fn block(key: ColdCacheKey) -> ColdCacheBlock {
        ColdCacheBlock {
            key,
            fingerprint: fingerprint(),
            tokens: vec![1, 2, 3, 4],
            layout: ColdCacheLayout {
                block_size: 4,
                num_layers: 2,
                num_kv_heads: 1,
                head_size: 2,
                cache_dtype: "BFloat16".to_string(),
                key_bytes_per_layer: 4,
                value_bytes_per_layer: 4,
            },
            layers: vec![
                ColdLayerBlock {
                    keys: vec![1, 2, 3, 4],
                    values: vec![5, 6, 7, 8],
                },
                ColdLayerBlock {
                    keys: vec![9, 10, 11, 12],
                    values: vec![13, 14, 15, 16],
                },
            ],
        }
    }

    pub(super) fn temp_root(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "mlx-paged-cold-cache-{name}-{}-{}",
            std::process::id(),
            now_tick()
        ))
    }

    fn sidecar_layout(group: ColdGroup) -> ColdSidecarLayout {
        ColdSidecarLayout {
            group,
            boundary_tokens: 16,
            num_layers: 2,
            tensors_per_layer: 2,
            dtype: "BFloat16".to_string(),
            dims: vec![4, 8, 2],
            bytes_per_tensor: 6,
        }
    }

    fn sidecar(key: ColdCacheKey, group: ColdGroup) -> ColdSidecar {
        let layout = sidecar_layout(group);
        let count = layout.tensor_count().unwrap();
        ColdSidecar {
            key,
            fingerprint: fingerprint(),
            layout,
            // Distinct per-tensor content so a decoder that reorders or
            // aliases tensors cannot round-trip.
            tensors: (0..count)
                .map(|i| (0..6u8).map(|b| i as u8 * 16 + b).collect())
                .collect(),
        }
    }

    /// Byte-for-byte reimplementation of the key derivation as it existed
    /// before [`ColdGroup`] — the reference the KV group must still match.
    fn pre_group_chain(
        fingerprint: ColdCacheFingerprint,
        parent: Option<ColdCacheKey>,
        tokens: &[u32],
        extra_keys: &[u64],
        cache_salt: u64,
        block_index: usize,
    ) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(b"mlx-node:cold-prefix-block:v1\0");
        hasher.update(fingerprint.as_bytes());
        hasher.update(parent.map_or([0u8; 32], |key| *key.as_bytes()));
        hasher.update((block_index as u64).to_le_bytes());
        hasher.update((tokens.len() as u64).to_le_bytes());
        for token in tokens {
            hasher.update(token.to_le_bytes());
        }
        hasher.update((extra_keys.len() as u64).to_le_bytes());
        for key in extra_keys {
            hasher.update(key.to_le_bytes());
        }
        hasher.update(if block_index == 0 { cache_salt } else { 0 }.to_le_bytes());
        hasher.finalize().into()
    }

    /// Adding the group discriminant must not move a single KV key: an
    /// existing chain on disk (and the hot-chain contract the adapter mirrors)
    /// still derives to exactly the same bytes.
    #[test]
    fn kv_group_key_is_byte_identical_to_pre_group_derivation() {
        let fp = fingerprint();
        // Frozen golden value for the canonical first block, so a future edit
        // to the hashed component order fails here even if the reference
        // implementation below were edited alongside it.
        assert_eq!(
            ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[], 0, 0).to_hex(),
            "150ac769fca99a77c26a4b3776143c1912d837c90fad2889719e83ef7896a6d7",
            "the KV key derivation is a persisted on-disk contract"
        );

        let parent = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[], 7, 0);
        for (parent, tokens, extra, salt, index) in [
            (None, vec![1u32, 2, 3, 4], vec![], 0u64, 0usize),
            (None, vec![1, 2, 3, 4], vec![9u64], 7, 0),
            (Some(parent), vec![5, 6, 7, 8], vec![9, 10], 7, 1),
            (Some(parent), vec![], vec![], u64::MAX, 3),
        ] {
            assert_eq!(
                ColdCacheKey::chain(ColdGroup::Kv, fp, parent, &tokens, &extra, salt, index)
                    .as_bytes(),
                &pre_group_chain(fp, parent, &tokens, &extra, salt, index),
                "ColdGroup::Kv must reproduce the pre-group derivation exactly"
            );
        }
    }

    /// vLLM folds the cache-group id into the block hash key
    /// (`BlockHashWithGroupId`) precisely so one group's entry can never be
    /// served for another's. Same inputs, different group ⇒ different key.
    #[test]
    fn groups_never_collide_for_identical_inputs() {
        let fp = fingerprint();
        let groups = [
            ColdGroup::Kv,
            ColdGroup::ConvState,
            ColdGroup::SlidingWindow,
            ColdGroup::DFlash2State,
        ];
        let parent = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[], 0, 0);
        for (parent, tokens, extra, salt, index) in [
            (None, vec![1u32, 2, 3, 4], vec![], 0u64, 0usize),
            (Some(parent), vec![5, 6, 7, 8], vec![11u64], 3, 1),
        ] {
            let keys: Vec<ColdCacheKey> = groups
                .iter()
                .map(|&group| ColdCacheKey::chain(group, fp, parent, &tokens, &extra, salt, index))
                .collect();
            for i in 0..keys.len() {
                for j in (i + 1)..keys.len() {
                    assert_ne!(
                        keys[i], keys[j],
                        "{:?} and {:?} must not share a key",
                        groups[i], groups[j]
                    );
                }
            }
        }
        // Domain tags must also stay pairwise distinct as literals, since key
        // separation rests entirely on them.
        let tags: Vec<&[u8]> = groups.iter().map(|g| g.domain_tag()).collect();
        for i in 0..tags.len() {
            for j in (i + 1)..tags.len() {
                assert_ne!(tags[i], tags[j]);
            }
        }
    }

    /// A sidecar lives in its own filename namespace, so it can never be
    /// opened — let alone decoded — through the KV block path.
    #[test]
    fn sidecar_names_are_disjoint_from_block_names() {
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);
        let kv_name = object_file_name(&key, ColdGroup::Kv);
        assert_eq!(kv_name, format!("{}.safetensors", key.to_hex()));
        assert_eq!(parse_object_name(&kv_name), Some((key, ColdGroup::Kv)));

        for group in ColdGroup::SIDECAR_GROUPS {
            let name = object_file_name(&key, group);
            assert_ne!(name, kv_name);
            assert_eq!(
                name,
                format!("{}.{}.safetensors", key.to_hex(), group.label())
            );
            assert_eq!(parse_object_name(&name), Some((key, group)));
        }

        // Non-canonical shapes are never adopted by the index scanner.
        assert_eq!(
            parse_object_name(&format!("{}.kv.safetensors", key.to_hex())),
            None
        );
        assert_eq!(
            parse_object_name(&format!("{}.bogus.safetensors", key.to_hex())),
            None
        );
        assert_eq!(
            parse_object_name(&format!("{}.safetensors.tmp", key.to_hex())),
            None
        );
        assert_eq!(parse_object_name("not-a-key.gdn_state.safetensors"), None);
    }

    #[test]
    fn sidecar_roundtrip_preserves_dtype_and_dims() {
        let fp = fingerprint();
        let key = ColdCacheKey::chain(ColdGroup::ConvState, fp, None, &[1, 2, 3, 4], &[], 0, 0);
        let original = sidecar(key, ColdGroup::ConvState);
        let encoded = encode_sidecar(&original).unwrap();
        assert!(
            encoded.len() as u64 <= max_encoded_len_for_sidecar(&original.layout).unwrap(),
            "the read bound must be a true upper bound on the encoder output"
        );

        let decoded = decode_sidecar(&encoded, key, fp, ColdGroup::ConvState).unwrap();
        assert_eq!(decoded, original);
        assert_eq!(decoded.layout.dtype, "BFloat16");
        assert_eq!(decoded.layout.dims, vec![4, 8, 2]);
        assert_eq!(decoded.layout.boundary_tokens, 16);
        assert_eq!(decoded.layout.tensors_per_layer, 2);

        // Wrong group, wrong key, wrong fingerprint: all refused.
        assert!(decode_sidecar(&encoded, key, fp, ColdGroup::SlidingWindow).is_err());
        assert!(decode_sidecar(&encoded, key, fp, ColdGroup::Kv).is_err());
        let other = ColdCacheKey::chain(ColdGroup::ConvState, fp, None, &[9, 9, 9, 9], &[], 0, 0);
        assert!(decode_sidecar(&encoded, other, fp, ColdGroup::ConvState).is_err());
        let other_fp = ColdCacheFingerprint::from_components([b"other".as_slice()]);
        assert!(decode_sidecar(&encoded, key, other_fp, ColdGroup::ConvState).is_err());

        // A corrupt payload byte fails the checksum.
        let mut corrupt = encoded.clone();
        *corrupt.last_mut().unwrap() ^= 0xff;
        assert!(decode_sidecar(&corrupt, key, fp, ColdGroup::ConvState).is_err());

        // The two object types are mutually undecodable even with matching
        // identity metadata: neither decoder can be fed the other's bytes.
        assert!(decode_block(&encoded, key, fp).is_err());
        let kv_key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[], 0, 0);
        let block_bytes = encode_block(&block(kv_key)).unwrap();
        assert!(decode_sidecar(&block_bytes, kv_key, fp, ColdGroup::ConvState).is_err());
    }

    #[test]
    fn sidecar_rejects_out_of_range_geometry() {
        let key = ColdCacheKey::chain(ColdGroup::ConvState, fingerprint(), None, &[1], &[], 0, 0);
        let mut kv_group = sidecar(key, ColdGroup::ConvState);
        kv_group.layout.group = ColdGroup::Kv;
        assert!(
            kv_group.validate().is_err(),
            "sidecars must not use the KV group"
        );

        let mut zero_boundary = sidecar(key, ColdGroup::ConvState);
        zero_boundary.layout.boundary_tokens = 0;
        assert!(zero_boundary.validate().is_err());

        let mut too_many = sidecar(key, ColdGroup::ConvState);
        too_many.layout.tensors_per_layer = MAX_SIDECAR_TENSORS_PER_LAYER + 1;
        assert!(too_many.validate().is_err());
        assert_eq!(max_encoded_len_for_sidecar(&too_many.layout), None);

        let mut too_many_dims = sidecar(key, ColdGroup::ConvState);
        too_many_dims.layout.dims = vec![1; MAX_SIDECAR_DIMS + 1];
        assert!(too_many_dims.validate().is_err());

        let mut short_tensor = sidecar(key, ColdGroup::ConvState);
        short_tensor.tensors[1].pop();
        assert!(short_tensor.validate().is_err());

        let mut missing_tensor = sidecar(key, ColdGroup::ConvState);
        missing_tensor.tensors.pop();
        assert!(missing_tensor.validate().is_err());
    }

    /// A policy is a geometry TEMPLATE, not a boundary: the boundary is the one
    /// layout field that varies per candidate prefix, so the constructor drops
    /// whatever was passed and `expected_at` stamps in the candidate's own. Any
    /// geometry a sidecar could never legally be written with is refused up
    /// front, so an impossible policy cannot be installed and then silently
    /// suppress every restore forever.
    #[test]
    fn sidecar_policy_is_a_boundary_free_geometry_template() {
        let policy = ColdSidecarPolicy::new(ColdSidecarLayout {
            boundary_tokens: 4096,
            ..sidecar_layout(ColdGroup::ConvState)
        })
        .expect("a legal geometry must build a policy");
        assert_eq!(policy.group(), ColdGroup::ConvState);
        assert_eq!(
            policy.expected_at(32),
            ColdSidecarLayout {
                boundary_tokens: 32,
                ..sidecar_layout(ColdGroup::ConvState)
            },
            "the constructor's boundary must be dropped and the candidate's used"
        );

        // KV is not an auxiliary group: a policy in it would mint keys that
        // collide with the block namespace.
        assert!(ColdSidecarPolicy::new(sidecar_layout(ColdGroup::Kv)).is_err());
        // Every geometry bound `ColdSidecar::validate` enforces applies here.
        assert!(
            ColdSidecarPolicy::new(ColdSidecarLayout {
                tensors_per_layer: MAX_SIDECAR_TENSORS_PER_LAYER + 1,
                ..sidecar_layout(ColdGroup::ConvState)
            })
            .is_err()
        );
        assert!(
            ColdSidecarPolicy::new(ColdSidecarLayout {
                dims: Vec::new(),
                ..sidecar_layout(ColdGroup::ConvState)
            })
            .is_err()
        );
        assert!(
            ColdSidecarPolicy::new(ColdSidecarLayout {
                bytes_per_tensor: 0,
                ..sidecar_layout(ColdGroup::ConvState)
            })
            .is_err()
        );
        assert!(
            ColdSidecarPolicy::new(ColdSidecarLayout {
                num_layers: 0,
                ..sidecar_layout(ColdGroup::ConvState)
            })
            .is_err()
        );
    }

    /// CONTROL for the boundary-scaled axis, and the `qwen3_5` /
    /// `qwen3_5_moe` no-change proof: those families build their policy with
    /// [`ColdSidecarPolicy::new`], whose `expected_at` stamps the candidate
    /// boundary and NOTHING else. `dims` and `bytes_per_tensor` stay frozen at
    /// the template's values at every boundary, shallow or deep, so their
    /// restore walk keeps probing exactly the layouts it probes today.
    ///
    /// This test must be green both BEFORE and AFTER a scaled axis exists.
    #[test]
    fn unscaled_policy_stamps_the_boundary_and_nothing_else() {
        let template = sidecar_layout(ColdGroup::ConvState);
        let policy =
            ColdSidecarPolicy::new(template.clone()).expect("a legal geometry must build a policy");
        for boundary in [1u32, 16, 17, 32, 512, 4096, u32::MAX] {
            let expected = policy.expected_at(boundary);
            assert_eq!(
                expected,
                ColdSidecarLayout {
                    boundary_tokens: boundary,
                    ..template.clone()
                },
                "an unscaled policy must vary only `boundary_tokens` (at {boundary})"
            );
            assert_eq!(expected.dims, template.dims);
            assert_eq!(expected.bytes_per_tensor, template.bytes_per_tensor);
        }
    }

    /// A rotating-window-shaped template: `[batch, kv_heads, window, head_dim]`
    /// with the token axis at index 2, sized so `bytes_per_tensor` is the exact
    /// bf16 byte count.
    fn scaled_sidecar_layout() -> ColdSidecarLayout {
        ColdSidecarLayout {
            group: ColdGroup::SlidingWindow,
            boundary_tokens: 0,
            num_layers: 4,
            tensors_per_layer: 2,
            dtype: "BFloat16".to_string(),
            dims: vec![1, 2, 1024, 4],
            bytes_per_tensor: 2 * 1024 * 4 * 2,
        }
    }

    /// BACKWARD-COMPAT PROOF, and the reason a scaled axis needs no
    /// fingerprint or on-disk format bump: at and above the template extent
    /// `min(b, extent) == extent`, so a scaled policy stamps byte-for-byte
    /// what the unscaled one stamps, and every sidecar already on disk still
    /// compares equal. Only BELOW the extent does anything move — and there,
    /// nothing was ever written.
    #[test]
    fn boundary_scaled_policy_is_the_identity_at_and_above_the_template_extent() {
        let template = scaled_sidecar_layout();
        let scaled = ColdSidecarPolicy::new_boundary_scaled(template.clone(), 2)
            .expect("a legal geometry with an in-range axis must build a policy");
        let unscaled =
            ColdSidecarPolicy::new(template.clone()).expect("the same geometry, unscaled");

        for boundary in [1024u32, 1040, 2048, 65536, u32::MAX] {
            assert_eq!(
                scaled.expected_at(boundary),
                unscaled.expected_at(boundary),
                "scaling must be the identity at boundary {boundary}"
            );
            assert_eq!(scaled.expected_at(boundary).dims, template.dims);
            assert_eq!(
                scaled.expected_at(boundary).bytes_per_tensor,
                template.bytes_per_tensor
            );
        }

        // Below the extent exactly one axis moves, and the byte length moves
        // with it — proportionally, never rounded.
        let half = scaled.expected_at(512);
        assert_eq!(half.boundary_tokens, 512);
        assert_eq!(half.dims, vec![1, 2, 512, 4]);
        assert_eq!(half.bytes_per_tensor, template.bytes_per_tensor / 2);
        let quarter = scaled.expected_at(256);
        assert_eq!(quarter.dims, vec![1, 2, 256, 4]);
        assert_eq!(quarter.bytes_per_tensor, template.bytes_per_tensor / 4);
        // Everything that is not the scaled axis stays geometry.
        assert_eq!(half.group, template.group);
        assert_eq!(half.num_layers, template.num_layers);
        assert_eq!(half.tensors_per_layer, template.tensors_per_layer);
        assert_eq!(half.dtype, template.dtype);

        // A zero boundary yields an empty payload — refused by
        // `ColdSidecar::validate`, and matched by no stored sidecar.
        assert_eq!(scaled.expected_at(0).bytes_per_tensor, 0);
    }

    /// The three facts that make `expected_at` infallible are checked up
    /// front, so an unusable scaled policy can never be installed and then
    /// silently mis-size every probe.
    #[test]
    fn boundary_scaled_policy_refuses_an_unusable_axis() {
        // Out of range: `dims` has 4 entries.
        assert!(ColdSidecarPolicy::new_boundary_scaled(scaled_sidecar_layout(), 4).is_err());
        assert!(
            ColdSidecarPolicy::new_boundary_scaled(scaled_sidecar_layout(), usize::MAX).is_err()
        );
        // The extent must divide `bytes_per_tensor`, or the per-row cost —
        // and so every scaled length — would be a rounded lie.
        assert!(
            ColdSidecarPolicy::new_boundary_scaled(
                ColdSidecarLayout {
                    bytes_per_tensor: 2 * 1024 * 4 * 2 + 1,
                    ..scaled_sidecar_layout()
                },
                2,
            )
            .is_err()
        );
        // Every geometry bound `new` enforces still applies.
        assert!(
            ColdSidecarPolicy::new_boundary_scaled(
                ColdSidecarLayout {
                    group: ColdGroup::Kv,
                    ..scaled_sidecar_layout()
                },
                2,
            )
            .is_err()
        );
        assert!(
            ColdSidecarPolicy::new_boundary_scaled(
                ColdSidecarLayout {
                    dims: vec![1, 2, 0, 4],
                    ..scaled_sidecar_layout()
                },
                2,
            )
            .is_err()
        );
    }

    /// A forged sidecar header must never size an allocation: the tensor
    /// count is checked against what actually deserialized, exactly as the
    /// block decoder checks `1 + 2*num_layers`. The test returning at all
    /// proves no multi-GB reservation happened.
    #[test]
    fn sidecar_decode_rejects_forged_counts() {
        let key = ColdCacheKey::chain(ColdGroup::ConvState, fingerprint(), None, &[1], &[], 0, 0);
        let payload: Vec<u8> = vec![7; 6];
        let view = TensorView::new(Dtype::U8, vec![payload.len()], &payload).unwrap();
        let forged = |num_layers: &str, per_layer: &str| {
            let mut metadata = HashMap::new();
            metadata.insert("abi".to_string(), CACHE_ABI.to_string());
            metadata.insert(
                "group".to_string(),
                ColdGroup::ConvState.label().to_string(),
            );
            metadata.insert("key".to_string(), key.to_hex());
            metadata.insert("fingerprint".to_string(), fingerprint().to_hex());
            metadata.insert("checksum".to_string(), "unused".to_string());
            metadata.insert("boundary_tokens".to_string(), "16".to_string());
            metadata.insert("num_layers".to_string(), num_layers.to_string());
            metadata.insert("tensors_per_layer".to_string(), per_layer.to_string());
            metadata.insert("dtype".to_string(), "BFloat16".to_string());
            metadata.insert("dims".to_string(), "4,8,2".to_string());
            metadata.insert("bytes_per_tensor".to_string(), "6".to_string());
            serialize(
                vec![(sidecar_tensor_name(0, 0).as_str(), view.clone())],
                Some(metadata),
            )
            .unwrap()
        };

        for (layers, per_layer) in [
            (u32::MAX.to_string(), "16".to_string()),
            (u32::MAX.to_string(), u32::MAX.to_string()),
            ("1".to_string(), "0".to_string()),
            ("2".to_string(), "1".to_string()),
        ] {
            assert!(
                decode_sidecar(
                    &forged(&layers, &per_layer),
                    key,
                    fingerprint(),
                    ColdGroup::ConvState
                )
                .is_err(),
                "forged counts ({layers}, {per_layer}) must be rejected before allocating"
            );
        }
    }

    /// End-to-end fail-closed contract: a sidecar that lands on disk and is
    /// then truncated must MISS, count exactly one corruption, and have its
    /// file pruned — never panic, and never hand back partial state.
    #[test]
    fn truncated_sidecar_is_a_graceful_miss_that_prunes_and_counts_corruption() {
        let root = temp_root("sidecar-truncated");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let fp = fingerprint();
        let key = ColdCacheKey::chain(ColdGroup::ConvState, fp, None, &[1, 2, 3, 4], &[], 0, 0);
        let expected = sidecar(key, ColdGroup::ConvState);

        assert!(manager.enqueue_sidecar(expected.clone()).unwrap());
        assert!(manager.drain(Duration::from_secs(5)));

        let path = root.join(object_file_name(&key, ColdGroup::ConvState));
        assert!(path.exists(), "the sidecar must land under its own name");
        assert!(
            !root.join(format!("{}.safetensors", key.to_hex())).exists(),
            "a sidecar must never occupy the KV block name"
        );
        assert!(manager.contains_in(&key, ColdGroup::ConvState));
        assert!(!manager.contains(&key), "a sidecar is not a KV block");
        assert_eq!(
            manager.load_sidecar(key, fp, &sidecar_layout(ColdGroup::ConvState)),
            Some(expected.clone())
        );

        // Truncate in place (same inode), so pruning sees the very entry that
        // failed and is allowed to clear it.
        let bytes = fs::read(&path).unwrap();
        fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();

        let before = manager.stats();
        assert_eq!(
            manager.load_sidecar(key, fp, &sidecar_layout(ColdGroup::ConvState)),
            None,
            "a truncated sidecar must miss, not panic or return partial state"
        );
        let after = manager.stats();
        assert_eq!(after.corruptions, before.corruptions + 1);
        assert_eq!(after.misses, before.misses + 1);
        assert!(!path.exists(), "the corrupt sidecar file must be pruned");
        assert!(!manager.contains_in(&key, ColdGroup::ConvState));

        // A sidecar asked for under the wrong group, or with a layout that
        // does not match what was written, is likewise a miss.
        assert_eq!(
            manager.load_sidecar(key, fp, &sidecar_layout(ColdGroup::Kv)),
            None
        );

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    /// The failure mode [`sync_payload`] deliberately admits: a KV block whose
    /// bytes on disk are not the bytes we wrote, while its length, its
    /// safetensors framing and every metadata field are still intact. Only
    /// the payload checksum can tell, so this is the end-to-end proof that a
    /// torn object is a MISS that prunes — never partial KV handed to
    /// inference.
    ///
    /// Blocks had no such test. `corrupt_file_fails_open_and_is_removed`
    /// writes non-safetensors bytes (rejected by the parser) and
    /// `decode_rejects_forged_huge_num_layers` trips the tensor-count guard;
    /// neither reaches the checksum comparison.
    #[test]
    fn a_bit_flipped_block_is_a_miss_that_prunes_and_counts_corruption() {
        let root = temp_root("block-bitflip");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);
        let expected = block(key);

        assert!(manager.enqueue(expected.clone()).unwrap());
        assert!(manager.drain(Duration::from_secs(5)));
        let path = root.join(format!("{}.safetensors", key.to_hex()));
        assert_eq!(
            manager.load(key, fingerprint()),
            Some(expected),
            "the fixture must be live before it is damaged"
        );

        // Flip one payload byte in place: same inode (so pruning may clear the
        // very entry that failed) and same length, so the safetensors header,
        // the `1 + 2*num_layers` tensor-count check and `validate()` all still
        // pass. The checksum is the only gate this flip can trip, which is
        // what stops the test going green for some other reason.
        let mut bytes = fs::read(&path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        fs::write(&path, &bytes).unwrap();

        let before = manager.stats();
        assert_eq!(
            manager.load(key, fingerprint()),
            None,
            "a torn block must miss, not hand back the wrong KV bytes"
        );
        let after = manager.stats();
        assert_eq!(after.corruptions, before.corruptions + 1);
        assert_eq!(after.misses, before.misses + 1);
        assert!(!path.exists(), "the torn block must be pruned");
        assert!(!manager.contains(&key));

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    /// An object that predates the payload checksum must be refused, not
    /// trusted. The whole reason `sync_payload` is affordable is that every
    /// read re-derives the checksum, so a decoder that verified only when the
    /// field happened to be present would silently reopen the hole for every
    /// object written before it existed.
    #[test]
    fn a_block_without_a_payload_checksum_is_refused() {
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);
        let source = block(key);

        // Everything `encode_block` writes except the `checksum` entry, so the
        // object is well-formed on every other axis and the missing field is
        // the only thing that can reject it.
        let token_bytes: Vec<u8> = source.tokens.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut owned: Vec<(String, Vec<u8>)> = vec![("tokens".to_string(), token_bytes)];
        for (i, layer) in source.layers.iter().enumerate() {
            owned.push((format!("layer.{i}.key"), layer.keys.clone()));
            owned.push((format!("layer.{i}.value"), layer.values.clone()));
        }
        let views: Vec<_> = owned
            .iter()
            .map(|(name, data)| {
                (
                    name.as_str(),
                    TensorView::new(Dtype::U8, vec![data.len()], data).unwrap(),
                )
            })
            .collect();
        let mut metadata = HashMap::new();
        metadata.insert("abi".to_string(), CACHE_ABI.to_string());
        metadata.insert("key".to_string(), key.to_hex());
        metadata.insert("fingerprint".to_string(), fingerprint().to_hex());
        metadata.insert(
            "block_size".to_string(),
            source.layout.block_size.to_string(),
        );
        metadata.insert(
            "num_layers".to_string(),
            source.layout.num_layers.to_string(),
        );
        metadata.insert(
            "num_kv_heads".to_string(),
            source.layout.num_kv_heads.to_string(),
        );
        metadata.insert("head_size".to_string(), source.layout.head_size.to_string());
        metadata.insert("cache_dtype".to_string(), source.layout.cache_dtype.clone());
        metadata.insert(
            "key_bytes".to_string(),
            source.layout.key_bytes_per_layer.to_string(),
        );
        metadata.insert(
            "value_bytes".to_string(),
            source.layout.value_bytes_per_layer.to_string(),
        );
        let bytes = serialize(views, Some(metadata)).unwrap();

        assert!(
            decode_block(&bytes, key, fingerprint()).is_err(),
            "a block carrying no payload checksum must not decode"
        );

        // And through the public loader: a miss that is counted and pruned,
        // exactly like a damaged object, so an unverifiable generation cannot
        // linger in the cache.
        let root = temp_root("block-no-checksum");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let path = root.join(format!("{}.safetensors", key.to_hex()));
        fs::write(&path, &bytes).unwrap();
        assert_eq!(
            manager.load(key, fingerprint()),
            None,
            "an unchecksummed object must never be read as if it had one"
        );
        assert_eq!(manager.stats().corruptions, 1);
        assert!(!path.exists(), "the unverifiable object must be pruned");

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    /// A sidecar whose on-disk geometry differs from what the caller expects
    /// is a miss, not a reinterpretation — the sidecar analogue of
    /// `layout_matches_pool`.
    #[test]
    fn sidecar_layout_mismatch_is_a_miss() {
        let root = temp_root("sidecar-layout-mismatch");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let fp = fingerprint();
        let key = ColdCacheKey::chain(ColdGroup::ConvState, fp, None, &[1, 2, 3, 4], &[], 0, 0);
        assert!(
            manager
                .enqueue_sidecar(sidecar(key, ColdGroup::ConvState))
                .unwrap()
        );
        assert!(manager.drain(Duration::from_secs(5)));

        let mut wrong_dtype = sidecar_layout(ColdGroup::ConvState);
        wrong_dtype.dtype = "Float16".to_string();
        assert_eq!(manager.load_sidecar(key, fp, &wrong_dtype), None);

        let mut wrong_dims = sidecar_layout(ColdGroup::ConvState);
        wrong_dims.dims = vec![4, 8, 3];
        assert_eq!(manager.load_sidecar(key, fp, &wrong_dims), None);

        let mut wrong_boundary = sidecar_layout(ColdGroup::ConvState);
        wrong_boundary.boundary_tokens = 32;
        assert_eq!(manager.load_sidecar(key, fp, &wrong_boundary), None);

        // The file survives every mismatch: it is valid, just not what this
        // caller asked for.
        assert!(
            root.join(object_file_name(&key, ColdGroup::ConvState))
                .exists()
        );
        assert_eq!(
            manager.load_sidecar(key, fp, &sidecar_layout(ColdGroup::ConvState)),
            Some(sidecar(key, ColdGroup::ConvState))
        );

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    /// `layout_matches_pool` must reject a block whose per-layer K/V byte
    /// lengths disagree with the pool, instead of leaving it to
    /// `write_blocks_from_host` — by then a physical block is allocated and
    /// earlier layers are already uploaded.
    #[cfg(target_os = "macos")]
    #[test]
    fn layout_mismatch_on_layer_bytes_is_rejected_at_validation() {
        use crate::PagedAttentionConfig;
        use crate::metal::MetalDtype;

        let config = PagedAttentionConfig {
            block_size: 8,
            gpu_memory_mb: 256,
            head_size: 64,
            num_kv_heads: 1,
            num_layers: 1,
            max_seq_len: Some(32),
            max_batch_size: Some(1),
        };
        let pool = match LayerKVPool::new(config, 2, 2, MetalDtype::BFloat16) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping layout_mismatch_on_layer_bytes_is_rejected_at_validation: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };

        // The pool's own per-layer byte lengths, cross-checked against what
        // `read_blocks_to_host` actually produces.
        let (key_bytes, value_bytes) = pool.block_blob_bytes().unwrap();
        let (key_bytes, value_bytes) = (key_bytes as usize, value_bytes as usize);
        let (keys, values) = pool.read_blocks_to_host(0, &[0]).unwrap();
        assert_eq!((keys.len(), values.len()), (key_bytes, value_bytes));

        let matching = ColdCacheLayout {
            block_size: pool.block_size(),
            num_layers: pool.num_layers() as u32,
            num_kv_heads: pool.config().num_kv_heads,
            head_size: pool.config().head_size,
            cache_dtype: format!("{:?}", pool.cache_dtype()),
            key_bytes_per_layer: key_bytes,
            value_bytes_per_layer: value_bytes,
        };
        assert!(layout_matches_pool(&matching, &pool));

        let mut wrong_keys = matching.clone();
        wrong_keys.key_bytes_per_layer = key_bytes / 2;
        assert!(
            !layout_matches_pool(&wrong_keys, &pool),
            "a key_bytes mismatch must fail validation, not the upload"
        );

        let mut wrong_values = matching.clone();
        wrong_values.value_bytes_per_layer = value_bytes + 2;
        assert!(
            !layout_matches_pool(&wrong_values, &pool),
            "a value_bytes mismatch must fail validation, not the upload"
        );
    }

    /// `layout_matches_pool` keys on per-layer geometry only — a layout never
    /// encodes the pool's block count, so two pools that agree on every
    /// geometry field but differ in `num_blocks` must both accept the same
    /// layout. This keeps cold restores transparent to the grow-on-demand
    /// pool: a block written by a small initial pool must restore into the
    /// grown pool (and vice versa).
    #[cfg(target_os = "macos")]
    #[test]
    fn layout_is_transparent_to_pool_block_count() {
        use crate::PagedAttentionConfig;
        use crate::metal::MetalDtype;

        let config = PagedAttentionConfig {
            block_size: 8,
            gpu_memory_mb: 256,
            head_size: 64,
            num_kv_heads: 1,
            num_layers: 1,
            max_seq_len: Some(32),
            max_batch_size: Some(1),
        };
        let small = match LayerKVPool::new(config.clone(), 2, 2, MetalDtype::BFloat16) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping layout_is_transparent_to_pool_block_count: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let large = match LayerKVPool::new(config, 6, 6, MetalDtype::BFloat16) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping layout_is_transparent_to_pool_block_count: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        assert_ne!(
            small.num_blocks(),
            large.num_blocks(),
            "the fixture must actually differ in block count"
        );

        let (key_bytes, value_bytes) = small.block_blob_bytes().unwrap();
        let (key_bytes, value_bytes) = (key_bytes as usize, value_bytes as usize);
        let layout = ColdCacheLayout {
            block_size: small.block_size(),
            num_layers: small.num_layers() as u32,
            num_kv_heads: small.config().num_kv_heads,
            head_size: small.config().head_size,
            cache_dtype: format!("{:?}", small.cache_dtype()),
            key_bytes_per_layer: key_bytes,
            value_bytes_per_layer: value_bytes,
        };
        assert!(layout_matches_pool(&layout, &small));
        assert!(layout_matches_pool(&layout, &large));
    }

    /// Sidecars occupy quota like any other object, so the startup scan must
    /// index them — an unaccounted file would sit outside eviction forever.
    #[test]
    fn sidecars_are_indexed_and_accounted_across_restart() {
        let root = temp_root("sidecar-accounting");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let fp = fingerprint();
        let kv_key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[], 0, 0);
        let side_key =
            ColdCacheKey::chain(ColdGroup::ConvState, fp, None, &[1, 2, 3, 4], &[], 0, 0);
        assert!(manager.enqueue(block(kv_key)).unwrap());
        assert!(
            manager
                .enqueue_sidecar(sidecar(side_key, ColdGroup::ConvState))
                .unwrap()
        );
        assert!(manager.drain(Duration::from_secs(5)));
        drop(manager);

        let reopened = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let index = reopened.shared.index.lock().unwrap();
        assert_eq!(index.entries.len(), 2, "both objects must be indexed");
        assert_eq!(index.entries[&kv_key].group, ColdGroup::Kv);
        assert_eq!(index.entries[&side_key].group, ColdGroup::ConvState);
        let on_disk: u64 = [kv_key, side_key]
            .iter()
            .map(|key| index.entries[key].size)
            .sum();
        assert_eq!(index.total_bytes, on_disk);
        drop(index);
        drop(reopened);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn stable_chain_is_parent_and_fingerprint_sensitive() {
        let fp = fingerprint();
        let first = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[], 0, 0);
        assert_eq!(
            first,
            ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[], 0, 0)
        );
        assert_ne!(
            first,
            ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 5], &[], 0, 0)
        );
        assert_ne!(
            ColdCacheKey::chain(ColdGroup::Kv, fp, Some(first), &[5, 6, 7, 8], &[], 0, 1),
            ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[5, 6, 7, 8], &[], 0, 1)
        );
    }

    #[test]
    fn safetensors_roundtrip_and_checksum() {
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);
        let original = block(key);
        let encoded = encode_block(&original).unwrap();
        let decoded = decode_block(&encoded, key, fingerprint()).unwrap();
        assert_eq!(decoded, original);

        let mut corrupt = encoded;
        *corrupt.last_mut().unwrap() ^= 0xff;
        assert!(decode_block(&corrupt, key, fingerprint()).is_err());
    }

    #[test]
    fn full_blocks_only() {
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);
        let mut partial = block(key);
        partial.tokens.pop();
        assert!(partial.validate().is_err());
    }

    #[test]
    fn writer_is_atomic_and_index_rebuilds() {
        let root = temp_root("roundtrip");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);
        let expected = block(key);
        assert!(manager.enqueue(expected.clone()).unwrap());

        let path = root.join(format!("{}.safetensors", key.to_hex()));
        for _ in 0..100 {
            if path.exists() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(manager.load(key, fingerprint()), Some(expected));
        drop(manager);

        let reopened = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        assert!(reopened.load(key, fingerprint()).is_some());
        assert_eq!(reopened.shared.index.lock().unwrap().entries.len(), 1);
        drop(reopened);
        let _ = fs::remove_dir_all(root);
    }

    // A shutdown drain must guarantee every ACCEPTED (`Ok(true)`) block is on
    // disk before it returns, even when more blocks were pushed than the queue
    // depth so the barrier has to wait behind in-flight writes. `persist_block`
    // is filesystem-only, so this exercises the full FIFO ordering contract
    // without Metal.
    #[test]
    fn drain_flushes_accepted_blocks_before_returning() {
        let root = temp_root("drain-accepted");
        // Queue depth 2 with 8 rapid enqueues forces the barrier to sit behind
        // blocks the writer has not yet persisted.
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let mut accepted = Vec::new();
        for i in 0..8u32 {
            let toks = vec![i, i + 100, i + 200, i + 300];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            // Non-blocking enqueue may drop under a momentarily full queue; only
            // ACCEPTED blocks carry the drain durability guarantee.
            if manager.enqueue(candidate).unwrap() {
                accepted.push(key);
            }
        }

        assert!(
            manager.drain(Duration::from_secs(5)),
            "drain must ack within the timeout"
        );
        for key in &accepted {
            let path = root.join(format!("{}.safetensors", key.to_hex()));
            assert!(
                path.exists(),
                "every accepted block must be fsynced to disk before drain returns"
            );
        }
        // The barrier is one-shot: a second drain over a now-idle writer also
        // returns true.
        assert!(manager.drain(Duration::from_secs(5)));
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn drain_returns_true_when_empty() {
        let root = temp_root("drain-empty");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        assert!(
            manager.drain(Duration::from_secs(5)),
            "an empty tier drains immediately"
        );
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    // A drain must report durability HONESTLY: if any block it covers failed
    // to persist, the barrier ack is `false`, so `drain` returns `false`
    // rather than falsely reporting the write as durable. The dir-fsync
    // override forces `persist_block` to return `Err` after the rename, the
    // same failure seam the post-rename test uses.
    #[test]
    fn drain_reports_false_when_a_covered_block_fails_to_persist() {
        let root = temp_root("drain-persist-fail");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        *manager.shared.dir_sync_override.lock().unwrap() = Some(Box::new(|| {
            Err(std::io::Error::other("injected dir fsync failure"))
        }));

        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);
        assert!(
            manager.enqueue(block(key)).unwrap(),
            "the block must be accepted so the barrier covers it"
        );

        assert!(
            !manager.drain(Duration::from_secs(5)),
            "a covered block that failed to persist must make drain report false"
        );

        *manager.shared.dir_sync_override.lock().unwrap() = None;
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    // The WHOLE drain must stay bounded by `timeout` even when the bounded
    // queue is full and the writer is stuck mid-persist: barrier admission is
    // deadline-aware `try_send`, not a blocking `send` that could outlast the
    // timeout or hang exit. A safety timer releases the writer well after the
    // short timeout so a regression (blocking admission) terminates instead of
    // hanging the suite.
    #[test]
    fn drain_is_bounded_by_timeout_under_a_saturated_queue() {
        use std::sync::atomic::AtomicBool;

        let root = temp_root("drain-bounded");
        let depth = 2usize;
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, depth).unwrap();

        // Park the writer inside `persist_block`'s dir fsync so it consumes
        // exactly one block and then stops draining the queue.
        let release = Arc::new(AtomicBool::new(false));
        let release_writer = Arc::clone(&release);
        *manager.shared.dir_sync_override.lock().unwrap() = Some(Box::new(move || {
            while !release_writer.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(5));
            }
            Ok(())
        }));

        let make_block = |i: u32| {
            let toks = vec![i, i + 100, i + 200, i + 300];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            candidate
        };

        // First block is dequeued by the writer, which then parks in the
        // fsync override; give it a moment to get there.
        assert!(manager.enqueue(make_block(0)).unwrap());
        std::thread::sleep(Duration::from_millis(100));

        // Fill the bounded buffer until enqueue starts dropping — a drop proves
        // the queue is saturated behind the parked writer.
        let mut saturated = false;
        for i in 1..(depth as u32 + 6) {
            if !manager.enqueue(make_block(i)).unwrap() {
                saturated = true;
                break;
            }
        }
        assert!(saturated, "the bounded queue must be full before draining");

        // Safety net: releases the writer long after the short drain timeout,
        // so even a regressed blocking drain unblocks rather than hanging.
        let release_timer = Arc::clone(&release);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs(3));
            release_timer.store(true, Ordering::Relaxed);
        });

        let timeout = Duration::from_millis(200);
        let start = Instant::now();
        let drained = manager.drain(timeout);
        let elapsed = start.elapsed();

        assert!(
            !drained,
            "a saturated queue behind a stuck writer cannot drain within the timeout"
        );
        assert!(
            elapsed < timeout + Duration::from_millis(500),
            "drain must stay bounded by the timeout, took {elapsed:?}"
        );

        // Release the writer so teardown drains cleanly.
        release.store(true, Ordering::Relaxed);
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    /// A reader of the index never waits for the writer's directory fsync:
    /// with the writer parked inside it, the object it just renamed in is
    /// indexed and `contains` answers at once.
    /// Mutation: the index lock spans the directory fsync → red.
    #[test]
    fn the_index_is_free_during_the_directory_fsync() {
        let root = temp_root("fsync-unlocked");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let release = slow_writer(&manager, 10_000);
        let toks = vec![u32::MAX, u32::MAX - 1, u32::MAX - 2, u32::MAX - 3];
        let wedge = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &toks, &[], 0, 0);
        let (answered_tx, answered) = std::sync::mpsc::channel();
        let reader = {
            let manager = Arc::new(manager);
            let reader_manager = Arc::clone(&manager);
            let handle = std::thread::spawn(move || {
                let _ = answered_tx.send(reader_manager.contains(&wedge));
            });
            (manager, handle)
        };
        let seen = answered.recv_timeout(Duration::from_secs(2));
        release.store(true, Ordering::Relaxed);
        reader.1.join().unwrap();
        drop(reader.0);
        let _ = fs::remove_dir_all(root);
        assert_eq!(
            seen,
            Ok(true),
            "a reader of the index waited for the directory fsync"
        );
    }

    /// Park the writer inside its post-rename directory fsync for `commit_ms`
    /// per object, so the queue drains at a known, slow, controllable rate.
    /// Returns the flag that releases it; hold it alive for the test's body.
    ///
    /// Returns only once the writer is PROVABLY parked. Installing the hook
    /// alone does not park anything — the hook runs on the writer's first
    /// commit, and until then the writer is sitting in `recv` popping whatever
    /// `saturate` sends. A caller that raced that lost roughly one run in
    /// three: `saturate` filled the two-slot channel before the writer popped
    /// anything, the writer then popped one and freed a slot, and the refusal
    /// the test exists to pin never happened. So a wedge job is pushed here and
    /// waited on until the hook reports it has been entered; from that point the
    /// writer cannot pop, and a full queue stays full.
    fn slow_writer(
        manager: &ColdCacheManager,
        commit_ms: u64,
    ) -> Arc<std::sync::atomic::AtomicBool> {
        let release = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let parked = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let for_writer = Arc::clone(&release);
        let parked_by_writer = Arc::clone(&parked);
        *manager.shared.dir_sync_override.lock().unwrap() = Some(Box::new(move || {
            parked_by_writer.store(true, Ordering::Relaxed);
            let until = Instant::now() + Duration::from_millis(commit_ms);
            while Instant::now() < until && !for_writer.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(1));
            }
            Ok(())
        }));

        // The wedge. Sent on the raw channel for the same reason `saturate`
        // bypasses the public API: what these tests measure IS the public
        // admission path, so the fixture must not consume any of its budget.
        let toks = vec![u32::MAX, u32::MAX - 1, u32::MAX - 2, u32::MAX - 3];
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &toks, &[], 0, 0);
        let mut wedge = block(key);
        wedge.tokens = toks;
        assert!(
            manager.try_send_block_lane(WriteJob::Block(wedge)).is_ok(),
            "the wedge job must fit an empty queue"
        );
        let deadline = Instant::now() + Duration::from_secs(10);
        while !parked.load(Ordering::Relaxed) {
            assert!(
                Instant::now() < deadline,
                "the writer never reached the commit dir-sync the wedge installs"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        release
    }

    /// Fill the queue until the RAW channel refuses, proving it is full behind
    /// the parked writer. Returns how many were accepted.
    ///
    /// Deliberately bypasses `enqueue`: every test below exists to pin some
    /// property of `send_before`, and a fixture that reached saturation THROUGH
    /// `send_before` would be defeated by the very mutations it must catch —
    /// the helper would block or over-accept and panic before the test's own
    /// assertion ever ran.
    fn saturate(manager: &ColdCacheManager, depth: usize) -> usize {
        let mut accepted = 0usize;
        for i in 0..(depth as u32 + 8) {
            let toks = vec![i, i + 100, i + 200, i + 300];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            match manager
                .try_send_block_lane(WriteJob::Block(candidate))
                .map_err(|refused| *refused)
            {
                Ok(()) => accepted += 1,
                Err(TrySendError::Full(_)) => return accepted,
                Err(TrySendError::Disconnected(_)) => panic!("writer thread is gone"),
            }
        }
        panic!("the bounded queue never refused a block");
    }

    // `enqueue` is the non-blocking admission API and MUST stay that way. The
    // deadline-aware `send_before` it now delegates to degenerates to exactly
    // one `try_send` when the deadline is already past, so a full queue behind
    // a stuck writer is refused promptly and counted as a drop.
    //
    // Without this, a refactor that gave `enqueue` a non-zero default deadline
    // would turn every existing caller blocking behind the writer's back —
    // silently, since the return value would still be `Ok(true)`. The wedge is
    // short for the same reason as in `a_wedged_writer_cannot_hang_a_bounded_enqueue`:
    // under that mutation `saturate` itself starts blocking, and it must reach
    // a verdict rather than stall the suite.
    #[test]
    fn enqueue_keeps_its_non_blocking_contract() {
        let root = temp_root("enqueue-nonblocking");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let release = slow_writer(&manager, 400);
        saturate(&manager, 2);

        let before = manager.stats().queue_drops;
        let toks = vec![9u32, 8, 7, 6];
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &toks, &[], 0, 0);
        let mut candidate = block(key);
        candidate.tokens = toks;

        let start = Instant::now();
        let accepted = manager.enqueue(candidate).unwrap();
        let elapsed = start.elapsed();

        assert!(!accepted, "a full queue must refuse a non-blocking enqueue");
        assert!(
            elapsed < Duration::from_millis(50),
            "enqueue must not wait for a slot, took {elapsed:?}"
        );
        assert_eq!(
            manager.stats().queue_drops - before,
            1,
            "the refusal must be counted"
        );

        release.store(true, Ordering::Relaxed);
        *manager.shared.dir_sync_override.lock().unwrap() = None;
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    // A saturated queue must not cost a family its state sidecar.
    //
    // Every hybrid family offers its sidecar microseconds after its K/V
    // capture walk returns, and that walk now SPENDS its budget filling the
    // queue — so a non-blocking sidecar offer is guaranteed to arrive at a full
    // queue. A dropped sidecar is worse than a dropped block: the restore
    // reconciles down to the deepest boundary a validated sidecar backs, so
    // losing it makes the turn's whole persisted chain unusable.
    #[test]
    fn a_saturated_queue_still_admits_the_family_sidecar() {
        let root = temp_root("sidecar-admit");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        // 30 ms per commit: the queue only frees a slot by draining, so an
        // admission that does not wait cannot possibly succeed here.
        let release = slow_writer(&manager, 30);
        saturate(&manager, 2);

        let key = ColdCacheKey::chain(
            ColdGroup::ConvState,
            fingerprint(),
            None,
            &[1, 2, 3, 4],
            &[],
            0,
            0,
        );
        let start = Instant::now();
        let accepted = manager
            .enqueue_sidecar_before(
                sidecar(key, ColdGroup::ConvState),
                Instant::now() + Duration::from_millis(2_000),
            )
            .unwrap();

        assert!(
            accepted,
            "the sidecar must wait out a slot rather than be dropped ({:?})",
            start.elapsed()
        );

        release.store(true, Ordering::Relaxed);
        *manager.shared.dir_sync_override.lock().unwrap() = None;
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    // The bounded wait must be BOUNDED. A writer wedged for far longer than the
    // deadline must yield a refusal at the deadline — this is what keeps a
    // stalled storage device from turning a capture walk into unbounded turn
    // tail (`docs/paged-cache.md`).
    //
    // The wedge is 2 s rather than "forever" on purpose: a walk that lost its
    // deadline check would HANG on a forever-wedge, and a hung suite is a much
    // worse signal than a failed assert. At 2 s the unbounded version instead
    // succeeds ~20x past the deadline and both asserts below fire.
    #[test]
    fn a_wedged_writer_cannot_hang_a_bounded_enqueue() {
        let root = temp_root("wedged-writer");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let release = slow_writer(&manager, 2_000);
        // Exactly the depth, which is only true because `slow_writer` returned
        // with the writer already parked. A writer still popping absorbs one of
        // these and leaves a slot free behind the "full" queue, and the refusal
        // below then never happens.
        assert_eq!(
            saturate(&manager, 2),
            2,
            "the queue must be full at its depth before the deadline is measured"
        );

        let deadline_ms = 100u64;
        let key = ColdCacheKey::chain(
            ColdGroup::ConvState,
            fingerprint(),
            None,
            &[5, 6, 7, 8],
            &[],
            0,
            0,
        );
        let start = Instant::now();
        let accepted = manager
            .enqueue_sidecar_before(
                sidecar(key, ColdGroup::ConvState),
                Instant::now() + Duration::from_millis(deadline_ms),
            )
            .unwrap();
        let elapsed = start.elapsed();

        assert!(
            !accepted,
            "a writer wedged past the deadline must produce a refusal"
        );
        assert!(
            elapsed >= Duration::from_millis(deadline_ms),
            "the wait must actually run to the deadline, took {elapsed:?}"
        );
        assert!(
            elapsed < Duration::from_millis(deadline_ms) + Duration::from_millis(400),
            "the wait must STOP at the deadline, took {elapsed:?}"
        );

        release.store(true, Ordering::Relaxed);
        *manager.shared.dir_sync_override.lock().unwrap() = None;
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    // A refused sidecar is a queue drop. `queue_drops` answers "did the write
    // queue refuse work?", and the queue is shared: a sidecar occupies a slot
    // exactly as a block does.
    //
    // Scoping this counter to blocks would read like a tightening and would
    // instead hide the failure this whole bounded-wait path exists to prevent.
    // `ColdSidecarTelemetry.queue_drops` is not among the sidecar fields the
    // dashboard stores, so a run whose capture walk fills the queue and starves
    // the sidecar every turn — the chain then restores nothing — would report a
    // perfectly healthy queue and leave the drop alarm silent.
    //
    // `saturate` fills the queue through the raw sender rather than `enqueue`,
    // so the counters below see the sidecar and nothing else.
    #[test]
    fn a_refused_sidecar_is_counted_as_a_queue_drop() {
        let root = temp_root("sidecar-queue-drop");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let release = slow_writer(&manager, 2_000);
        assert_eq!(
            saturate(&manager, 2),
            2,
            "the queue must be full before the refusal is measured"
        );

        let key = ColdCacheKey::chain(
            ColdGroup::ConvState,
            fingerprint(),
            None,
            &[4, 3, 2, 1],
            &[],
            0,
            0,
        );
        assert!(
            !manager
                .enqueue_sidecar(sidecar(key, ColdGroup::ConvState))
                .unwrap(),
            "a full queue refuses the non-blocking sidecar offer"
        );

        let stats = manager.stats();
        assert_eq!(
            stats.queue_drops, 1,
            "the refused sidecar is the queue's refusal to count"
        );
        assert_eq!(
            stats.enqueued, 0,
            "nothing was admitted through `send_before`"
        );

        release.store(true, Ordering::Relaxed);
        *manager.shared.dir_sync_override.lock().unwrap() = None;
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    // A post-rename directory fsync failure must leave in-process accounting
    // consistent with the on-disk canonical file: the rename is the true
    // commit point (the payload was already `sync_all`'d), so the index entry
    // and its byte credit belong to a renamed block even when the durability
    // barrier afterwards fails. Otherwise the file is orphaned outside the
    // quota until the next `rebuild_index` re-credits it on restart.
    #[test]
    fn post_rename_dir_sync_failure_keeps_index_consistent() {
        let root = temp_root("dir-sync-fail");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);
        let expected = block(key);
        // The index credits the actual encoded byte length, matching
        // `persist_block`'s `size = bytes.len()` (not the `encoded_len`
        // upper bound used for read-time allocation caps).
        let size = encode_block(&expected).unwrap().len() as u64;

        *manager.shared.dir_sync_override.lock().unwrap() = Some(Box::new(|| {
            Err(std::io::Error::other("injected dir fsync failure"))
        }));

        let result = persist_block(&manager.shared, &expected);
        assert!(
            result.is_err(),
            "the injected dir fsync error must surface to the fail-open worker"
        );

        let path = root.join(format!("{}.safetensors", key.to_hex()));
        assert!(
            path.exists(),
            "the renamed canonical file survives a post-rename fsync failure"
        );

        let index = manager.shared.index.lock().unwrap();
        assert!(
            index.entries.contains_key(&key),
            "the index entry must be published for the renamed canonical file"
        );
        assert_eq!(
            index.total_bytes, size,
            "the renamed block must be credited so it stays inside the quota"
        );
        drop(index);

        *manager.shared.dir_sync_override.lock().unwrap() = None;
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn restart_lru_uses_persisted_read_recency() {
        fn wait_for(path: &Path) {
            for _ in 0..200 {
                if path.exists() {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            panic!("timed out waiting for {}", path.display());
        }

        let root = temp_root("restart-lru");
        let fp = fingerprint();
        let key_a = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[1], 0, 0);
        let key_b = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[2], 0, 0);
        let key_c = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[3], 0, 0);
        let path_a = root.join(format!("{}.safetensors", key_a.to_hex()));
        let path_b = root.join(format!("{}.safetensors", key_b.to_hex()));
        let path_c = root.join(format!("{}.safetensors", key_c.to_hex()));

        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        manager.enqueue(block(key_a)).unwrap();
        wait_for(&path_a);
        // Keep write mtimes strictly ordered even on coarse filesystems.
        std::thread::sleep(std::time::Duration::from_millis(20));
        manager.enqueue(block(key_b)).unwrap();
        wait_for(&path_b);
        std::thread::sleep(std::time::Duration::from_millis(20));

        // A was written first but read last. The hit must persist that fact
        // in mtime so a new manager evicts B before A.
        assert!(manager.load(key_a, fp).is_some());
        let size_a = fs::metadata(&path_a).unwrap().len();
        let size_b = fs::metadata(&path_b).unwrap().len();
        drop(manager);
        std::thread::sleep(std::time::Duration::from_millis(10));

        let reopened = ColdCacheManager::open_at(root.clone(), size_a + size_b, 0, 1).unwrap();
        reopened.enqueue(block(key_c)).unwrap();
        wait_for(&path_c);
        // The writer updates the index immediately after rename; wait for the
        // old-file removal/index commit to be visible too.
        for _ in 0..200 {
            if path_a.exists() && !path_b.exists() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(path_a.exists(), "recently read A must survive restart LRU");
        assert!(
            !path_b.exists(),
            "older unread B must be evicted after restart"
        );
        assert!(path_c.exists());

        drop(reopened);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn contains_checks_index_without_stats_side_effects() {
        let root = temp_root("contains");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);
        assert!(!manager.contains(&key));
        assert!(manager.enqueue(block(key)).unwrap());
        for _ in 0..200 {
            if manager.contains(&key) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(manager.contains(&key));
        let stats = manager.stats();
        assert_eq!(stats.hits, 0, "contains must not count as a hit");
        assert_eq!(stats.misses, 0, "contains must not count as a miss");
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn removal_epoch_starts_at_zero_ignores_inserts_and_bumps_on_remove_and_evict() {
        let root = temp_root("removal-epoch");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 4).unwrap();
        let fp = fingerprint();
        let k1 = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[], 0, 0);
        let k2 = ColdCacheKey::chain(ColdGroup::Kv, fp, Some(k1), &[5, 6, 7, 8], &[], 0, 1);

        assert_eq!(manager.removal_epoch(), Some(0));
        assert!(manager.enqueue(block(k1)).unwrap());
        assert!(manager.enqueue(block(k2)).unwrap());
        assert!(manager.drain(Duration::from_secs(5)));
        assert_eq!(
            manager.removal_epoch(),
            Some(0),
            "pure inserts of new keys must not advance removal_epoch"
        );

        assert!(manager.remove(&k1));
        assert_eq!(
            manager.removal_epoch(),
            Some(1),
            "removing an indexed key must advance removal_epoch"
        );
        assert!(!manager.remove(&k1));
        assert_eq!(
            manager.removal_epoch(),
            Some(1),
            "removing an absent key must not advance removal_epoch"
        );

        let one_block_bytes = manager.total_bytes();
        assert!(one_block_bytes > 0);
        drop(manager);
        let _ = fs::remove_dir_all(&root);

        // Tight quota: inserting a second block evicts the first and bumps removal_epoch.
        let evict_root = temp_root("removal-epoch-evict");
        let evict_mgr =
            ColdCacheManager::open_at(evict_root.clone(), one_block_bytes, 0, 4).unwrap();
        assert_eq!(evict_mgr.removal_epoch(), Some(0));
        assert!(evict_mgr.enqueue(block(k1)).unwrap());
        assert!(evict_mgr.drain(Duration::from_secs(5)));
        assert!(evict_mgr.contains(&k1));
        assert_eq!(evict_mgr.removal_epoch(), Some(0));

        assert!(evict_mgr.enqueue(block(k2)).unwrap());
        assert!(evict_mgr.drain(Duration::from_secs(5)));
        assert!(!evict_mgr.contains(&k1));
        assert!(evict_mgr.contains(&k2));
        assert!(
            evict_mgr.removal_epoch().is_some_and(|e| e >= 1),
            "quota eviction must advance removal_epoch"
        );
        drop(evict_mgr);
        let _ = fs::remove_dir_all(evict_root);
    }

    #[test]
    fn contains_all_groups_checks_every_group_and_tracks_removal_epoch() {
        let root = temp_root("contains-all-groups");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 4).unwrap();
        let fp = fingerprint();
        let state_key =
            ColdCacheKey::chain(ColdGroup::DFlash2State, fp, None, &[1, 2, 3, 4], &[], 0, 0);
        let kv1 = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[], 0, 0);
        let kv2 = ColdCacheKey::chain(ColdGroup::Kv, fp, Some(kv1), &[5, 6, 7, 8], &[], 0, 1);
        let draft_key =
            ColdCacheKey::chain(ColdGroup::HybridDraft, fp, None, &[1, 2, 3, 4], &[], 0, 0);
        let missing_key =
            ColdCacheKey::chain(ColdGroup::Kv, fp, Some(kv2), &[9, 10, 11, 12], &[], 0, 2);

        let (tx, rx) = mpsc::channel();
        manager
            .enqueue_state(state_object(state_key, vec![16]), MakeRoom::Evict, tx)
            .unwrap();
        assert!(matches!(
            landed(&rx),
            Landed::State { key, ok: true, .. } if key == state_key
        ));
        assert!(manager.enqueue(block(kv1)).unwrap());
        assert!(manager.enqueue(block(kv2)).unwrap());
        assert!(
            manager
                .enqueue_sidecar(sidecar(draft_key, ColdGroup::HybridDraft))
                .unwrap()
        );
        assert!(manager.drain(Duration::from_secs(5)));

        assert_eq!(
            manager.contains_all_groups(&[
                (ColdGroup::DFlash2State, &[state_key][..]),
                (ColdGroup::Kv, &[kv1, kv2][..]),
                (ColdGroup::HybridDraft, &[draft_key][..]),
            ]),
            Some((true, 0))
        );
        assert_eq!(
            manager.contains_all_groups(&[
                (ColdGroup::DFlash2State, &[state_key][..]),
                (ColdGroup::Kv, &[kv1, kv2][..]),
                (ColdGroup::HybridDraft, &[][..]),
            ]),
            Some((true, 0))
        );
        // Wrong group must fail even though the key exists in another group.
        assert_eq!(
            manager.contains_all_groups(&[
                (ColdGroup::DFlash2State, &[state_key][..]),
                (ColdGroup::Kv, &[draft_key][..]),
            ]),
            Some((false, 0))
        );
        assert_eq!(
            manager.contains_all_groups(&[
                (ColdGroup::DFlash2State, &[state_key][..]),
                (ColdGroup::Kv, &[kv1, kv2, missing_key][..]),
            ]),
            Some((false, 0))
        );

        assert!(manager.remove(&kv2));
        assert_eq!(manager.removal_epoch(), Some(1));
        assert_eq!(
            manager.contains_all_groups(&[
                (ColdGroup::DFlash2State, &[state_key][..]),
                (ColdGroup::Kv, &[kv1, kv2][..]),
                (ColdGroup::HybridDraft, &[draft_key][..]),
            ]),
            Some((false, 1))
        );
        assert_eq!(
            manager.contains_all_groups(&[
                (ColdGroup::DFlash2State, &[state_key][..]),
                (ColdGroup::Kv, &[kv1][..]),
                (ColdGroup::HybridDraft, &[draft_key][..]),
            ]),
            Some((true, 1))
        );

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn contains_all_groups_witness_and_contains_many_in_check_groups_atomically() {
        let root = temp_root("contains-witness-many");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 4).unwrap();
        let fp = fingerprint();
        let state_key =
            ColdCacheKey::chain(ColdGroup::DFlash2State, fp, None, &[1, 2, 3, 4], &[], 0, 0);
        let kv1 = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[], 0, 0);
        let kv2 = ColdCacheKey::chain(ColdGroup::Kv, fp, Some(kv1), &[5, 6, 7, 8], &[], 0, 1);
        let missing_kv =
            ColdCacheKey::chain(ColdGroup::Kv, fp, Some(kv2), &[9, 10, 11, 12], &[], 0, 2);
        let draft_key =
            ColdCacheKey::chain(ColdGroup::HybridDraft, fp, None, &[1, 2, 3, 4], &[], 0, 0);

        let (tx, rx) = mpsc::channel();
        manager
            .enqueue_state(state_object(state_key, vec![16]), MakeRoom::Evict, tx)
            .unwrap();
        assert!(matches!(
            landed(&rx),
            Landed::State { key, ok: true, .. } if key == state_key
        ));
        assert!(manager.enqueue(block(kv1)).unwrap());
        assert!(manager.enqueue(block(kv2)).unwrap());
        assert!(
            manager
                .enqueue_sidecar(sidecar(draft_key, ColdGroup::HybridDraft))
                .unwrap()
        );
        assert!(manager.drain(Duration::from_secs(5)));

        // All present -> witness is None.
        assert_eq!(
            manager.contains_all_groups_witness(&[
                (ColdGroup::DFlash2State, &[state_key][..]),
                (ColdGroup::Kv, &[kv1, kv2][..]),
                (ColdGroup::HybridDraft, &[draft_key][..]),
            ]),
            Some((None, 0))
        );
        // Wrong group must report exact (group, key) witness even though key exists elsewhere.
        assert_eq!(
            manager.contains_all_groups_witness(&[
                (ColdGroup::DFlash2State, &[state_key][..]),
                (ColdGroup::Kv, &[kv1, draft_key, missing_kv][..]),
            ]),
            Some((Some((ColdGroup::Kv, draft_key)), 0))
        );
        // First missing key in order is reported as witness.
        assert_eq!(
            manager.contains_all_groups_witness(&[
                (ColdGroup::DFlash2State, &[state_key][..]),
                (ColdGroup::Kv, &[kv1, missing_kv, kv2][..]),
            ]),
            Some((Some((ColdGroup::Kv, missing_kv)), 0))
        );

        // `contains_many_in` returns per-key booleans respecting group isolation
        // alongside the index `removal_epoch` observed under the same lock.
        assert_eq!(
            manager.contains_many_in(ColdGroup::Kv, &[kv1, missing_kv, kv2, draft_key]),
            Some((vec![true, false, true, false], 0))
        );
        assert_eq!(
            manager.contains_many_in(ColdGroup::HybridDraft, &[draft_key, kv1]),
            Some((vec![true, false], 0))
        );
        assert_eq!(
            manager.contains_many_in(ColdGroup::Kv, &[]),
            Some((vec![], 0))
        );

        // Removal advances removal_epoch and surfaces removed key as witness.
        assert!(manager.remove(&kv2));
        assert_eq!(
            manager.contains_all_groups_witness(&[
                (ColdGroup::DFlash2State, &[state_key][..]),
                (ColdGroup::Kv, &[kv1, kv2][..]),
                (ColdGroup::HybridDraft, &[draft_key][..]),
            ]),
            Some((Some((ColdGroup::Kv, kv2)), 1))
        );
        assert_eq!(
            manager.contains_many_in(ColdGroup::Kv, &[kv1, kv2]),
            Some((vec![true, false], 1))
        );

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn load_miss_after_external_delete_prunes_index() {
        let root = temp_root("external-delete");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);
        assert!(manager.enqueue(block(key)).unwrap());
        for _ in 0..200 {
            if manager.contains(&key) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(manager.contains(&key));

        let path = root.join(format!("{}.safetensors", key.to_hex()));
        fs::remove_file(&path).unwrap();
        assert!(manager.load(key, fingerprint()).is_none());
        assert!(
            !manager.contains(&key),
            "externally deleted entry must leave the index on the next load miss"
        );
        let stats = manager.stats();
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.corruptions, 0, "a missing file is not a corruption");
        assert_eq!(manager.shared.index.lock().unwrap().total_bytes, 0);
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn load_miss_after_symlink_swap_prunes_index_and_spares_target() {
        let base = temp_root("symlink-swap-entry");
        let root = base.join("root");
        let victim = base.join("victim.bin");
        fs::create_dir_all(&base).unwrap();
        fs::write(&victim, b"victim payload").unwrap();

        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);
        assert!(manager.enqueue(block(key)).unwrap());
        for _ in 0..200 {
            if manager.contains(&key) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(manager.contains(&key));

        let path = root.join(format!("{}.safetensors", key.to_hex()));
        fs::remove_file(&path).unwrap();
        std::os::unix::fs::symlink(&victim, &path).unwrap();

        assert!(manager.load(key, fingerprint()).is_none());
        assert!(
            !manager.contains(&key),
            "an entry replaced by a symlink must leave the index on the next load miss"
        );
        assert_eq!(manager.shared.index.lock().unwrap().total_bytes, 0);
        assert!(
            fs::symlink_metadata(&path).is_err(),
            "the dead symlink directory entry itself must be unlinked"
        );
        assert_eq!(
            fs::read(&victim).unwrap(),
            b"victim payload",
            "the symlink target must never be followed or unlinked"
        );
        let stats = manager.stats();
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.corruptions, 0, "nothing was opened, nothing was read");

        assert!(
            manager.enqueue(block(key)).unwrap(),
            "pruning must unblock re-persisting the same key"
        );
        for _ in 0..200 {
            if manager.contains(&key) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(manager.load(key, fingerprint()), Some(block(key)));
        drop(manager);
        let _ = fs::remove_dir_all(base);
    }

    #[cfg(unix)]
    #[test]
    fn load_returns_promptly_when_entry_replaced_by_fifo() {
        use std::os::unix::ffi::OsStrExt;

        let root = temp_root("fifo-swap");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);
        assert!(manager.enqueue(block(key)).unwrap());
        for _ in 0..200 {
            if manager.contains(&key) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(manager.contains(&key));

        let path = root.join(format!("{}.safetensors", key.to_hex()));
        fs::remove_file(&path).unwrap();
        let c_path = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        // SAFETY: c_path is a valid NUL-terminated path for the whole call.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);

        // A blocking read-only open of a writerless FIFO parks forever, so a
        // regression must fail this timeout instead of hanging the suite.
        let manager = Arc::new(manager);
        let (done, loaded) = std::sync::mpsc::channel();
        let loader = Arc::clone(&manager);
        std::thread::spawn(move || {
            let _ = done.send(loader.load(key, fingerprint()));
        });
        let result = loaded
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("load of a FIFO-swapped entry must return promptly, not block for a writer");
        assert!(result.is_none());

        assert!(
            !manager.contains(&key),
            "an entry replaced by a FIFO must leave the index on the load miss"
        );
        assert_eq!(manager.shared.index.lock().unwrap().total_bytes, 0);
        assert!(
            fs::symlink_metadata(&path).is_err(),
            "the dead FIFO directory entry itself must be unlinked"
        );
        let stats = manager.stats();
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.corruptions, 0, "a type mismatch is not a corruption");

        assert!(
            manager.enqueue(block(key)).unwrap(),
            "pruning must unblock re-persisting the same key"
        );
        for _ in 0..200 {
            if manager.contains(&key) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(manager.load(key, fingerprint()), Some(block(key)));
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn load_miss_after_empty_dir_swap_removes_dir_and_unblocks_key() {
        let root = temp_root("empty-dir-swap");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);
        assert!(manager.enqueue(block(key)).unwrap());
        for _ in 0..200 {
            if manager.contains(&key) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(manager.contains(&key));

        let path = root.join(format!("{}.safetensors", key.to_hex()));
        fs::remove_file(&path).unwrap();
        fs::create_dir(&path).unwrap();

        assert!(manager.load(key, fingerprint()).is_none());
        assert!(
            fs::symlink_metadata(&path).is_err(),
            "an empty directory swapped onto the canonical name must be removed"
        );
        assert!(
            !manager.contains(&key),
            "the cleared entry must leave the index on the load miss"
        );
        assert_eq!(manager.shared.index.lock().unwrap().total_bytes, 0);
        let stats = manager.stats();
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.corruptions, 0, "nothing was opened, nothing was read");

        assert!(
            manager.enqueue(block(key)).unwrap(),
            "removing the directory must unblock re-persisting the same key"
        );
        for _ in 0..200 {
            if manager.contains(&key) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(manager.load(key, fingerprint()), Some(block(key)));
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn load_miss_after_nonempty_dir_swap_quarantines_without_deleting_content() {
        let root = temp_root("nonempty-dir-swap");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);
        assert!(manager.enqueue(block(key)).unwrap());
        for _ in 0..200 {
            if manager.contains(&key) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(manager.contains(&key));

        let name = format!("{}.safetensors", key.to_hex());
        let path = root.join(&name);
        fs::remove_file(&path).unwrap();
        fs::create_dir(&path).unwrap();
        fs::write(path.join("marker.txt"), b"marker").unwrap();

        assert!(manager.load(key, fingerprint()).is_none());
        assert!(
            fs::symlink_metadata(&path).is_err(),
            "the canonical name must be freed on the load miss"
        );
        assert!(!manager.contains(&key));
        assert_eq!(manager.shared.index.lock().unwrap().total_bytes, 0);

        let quarantine_prefix = format!(".blocked.{name}.");
        let quarantined: Vec<PathBuf> = fs::read_dir(&root)
            .unwrap()
            .filter_map(|entry| entry.ok())
            .filter(|entry| {
                entry
                    .file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with(&quarantine_prefix))
            })
            .map(|entry| entry.path())
            .collect();
        assert_eq!(
            quarantined.len(),
            1,
            "the obstructing directory must be renamed aside, not deleted"
        );
        assert_eq!(
            fs::read(quarantined[0].join("marker.txt")).unwrap(),
            b"marker",
            "quarantine must preserve the directory's content"
        );

        assert!(
            manager.enqueue(block(key)).unwrap(),
            "quarantining must unblock re-persisting the same key"
        );
        for _ in 0..200 {
            if manager.contains(&key) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(manager.load(key, fingerprint()), Some(block(key)));
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn load_miss_after_unreadable_entry_clears_index_and_name() {
        use std::os::unix::fs::PermissionsExt;

        let root = temp_root("unreadable-entry");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);
        persist_block(&manager.shared, &block(key)).unwrap();
        assert!(manager.contains(&key));

        let path = root.join(format!("{}.safetensors", key.to_hex()));
        fs::set_permissions(&path, fs::Permissions::from_mode(0o000)).unwrap();

        assert!(manager.load(key, fingerprint()).is_none());
        assert!(
            !manager.contains(&key),
            "an unopenable entry must leave the index on the load miss"
        );
        assert!(
            fs::symlink_metadata(&path).is_err(),
            "the unopenable file must be unlinked from the canonical name"
        );
        assert_eq!(manager.shared.index.lock().unwrap().total_bytes, 0);
        let stats = manager.stats();
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.corruptions, 0, "nothing was opened, nothing was read");

        persist_block(&manager.shared, &block(key))
            .expect("clearing must unblock re-persisting the same key");
        assert_eq!(manager.load(key, fingerprint()), Some(block(key)));
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn load_bounded_rejects_oversized_entry_without_unbounded_alloc() {
        let root = temp_root("bounded-oversized");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);
        let good = block(key);
        // Tight, geometry-derived cap: the legit entry's encoded upper bound.
        let max_encoded = good.encoded_len();
        persist_block(&manager.shared, &good).unwrap();
        assert!(manager.contains(&key));
        assert_eq!(
            manager.load_bounded(key, fingerprint(), max_encoded),
            Some(good.clone()),
            "the legitimate entry must still load within its own encoded bound"
        );

        // Replace the committed entry with a huge SPARSE regular file:
        // `st_size` reports gigabytes but no data blocks are allocated. An
        // unbounded `read_to_end` would try to allocate that many bytes; the
        // bounded read must cap the allocation and treat it as corruption.
        let path = root.join(format!("{}.safetensors", key.to_hex()));
        fs::remove_file(&path).unwrap();
        let huge = fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&path)
            .unwrap();
        huge.set_len(8 * GIB).unwrap();
        drop(huge);

        let before = manager.stats().corruptions;
        assert!(
            manager
                .load_bounded(key, fingerprint(), max_encoded)
                .is_none(),
            "an entry exceeding the geometry bound must miss, not slurp gigabytes"
        );
        let after = manager.stats();
        assert_eq!(
            after.corruptions,
            before + 1,
            "an oversized entry counts as a corruption, like any decode failure"
        );
        assert_eq!(after.misses, 1);
        assert!(
            !manager.contains(&key),
            "the oversized entry must be pruned from the index on the miss"
        );
        assert!(
            fs::symlink_metadata(&path).is_err(),
            "the oversized file must be cleared from the canonical name"
        );

        // Pruning must unblock re-persisting the same key, which then loads
        // back cleanly through the geometry-free public wrapper.
        persist_block(&manager.shared, &good)
            .expect("clearing must unblock re-persisting the same key");
        assert_eq!(manager.load(key, fingerprint()), Some(good));
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn eviction_quarantines_directory_swapped_onto_lru_entry() {
        let root = temp_root("evict-dir-swap");
        let fp = fingerprint();
        let key_a = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[1], 0, 0);
        let key_b = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[2], 0, 0);
        let one = encode_block(&block(key_a)).unwrap().len() as u64;
        let manager = ColdCacheManager::open_at(root.clone(), one + one / 2, 0, 2).unwrap();

        persist_block(&manager.shared, &block(key_a)).unwrap();
        assert!(manager.contains(&key_a));

        let name_a = format!("{}.safetensors", key_a.to_hex());
        let path_a = root.join(&name_a);
        fs::remove_file(&path_a).unwrap();
        fs::create_dir(&path_a).unwrap();
        fs::write(path_a.join("marker.txt"), b"marker").unwrap();

        persist_block(&manager.shared, &block(key_b))
            .expect("eviction must clear the obstructed LRU name and let the write proceed");
        assert!(manager.contains(&key_b));
        assert!(!manager.contains(&key_a));
        assert!(
            fs::symlink_metadata(&path_a).is_err(),
            "the canonical name must actually be clear after the eviction pass"
        );

        let quarantine_prefix = format!(".blocked.{name_a}.");
        let quarantined: Vec<PathBuf> = fs::read_dir(&root)
            .unwrap()
            .filter_map(|entry| entry.ok())
            .filter(|entry| {
                entry
                    .file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with(&quarantine_prefix))
            })
            .map(|entry| entry.path())
            .collect();
        assert_eq!(
            quarantined.len(),
            1,
            "the obstructing directory must be quarantined, not deleted or left in place"
        );
        assert_eq!(
            fs::read(quarantined[0].join("marker.txt")).unwrap(),
            b"marker",
            "quarantine must preserve the directory's content"
        );

        let stats = manager.stats();
        assert_eq!(
            stats.evictions, 1,
            "only the actually-cleared entry may count as an eviction"
        );
        assert_eq!(
            manager.shared.index.lock().unwrap().total_bytes,
            one,
            "byte accounting must reflect exactly the surviving entry"
        );

        persist_block(&manager.shared, &block(key_a))
            .expect("subsequent writes to the freed key must succeed");
        assert_eq!(manager.load(key_a, fp), Some(block(key_a)));
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn eviction_retains_unclearable_entry_and_terminates() {
        use std::os::unix::fs::PermissionsExt;

        let root = temp_root("evict-unclearable");
        let fp = fingerprint();
        let key_a = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[1], 0, 0);
        let key_b = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[2], 0, 0);
        let one = encode_block(&block(key_a)).unwrap().len() as u64;
        let manager = ColdCacheManager::open_at(root.clone(), one + one / 2, 0, 2).unwrap();

        persist_block(&manager.shared, &block(key_a)).unwrap();
        assert!(manager.contains(&key_a));

        // A write-protected root makes every unlink fail: the pass must
        // skip the entry (keeping it indexed and counted) and end in an
        // error instead of spinning or falsifying accounting.
        fs::set_permissions(&root, fs::Permissions::from_mode(0o500)).unwrap();
        assert!(
            persist_block(&manager.shared, &block(key_b)).is_err(),
            "an eviction pass with no clearable candidate must fail the write"
        );
        fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();

        assert!(
            manager.contains(&key_a),
            "an entry whose name could not be cleared must stay indexed"
        );
        assert_eq!(manager.shared.index.lock().unwrap().total_bytes, one);
        assert_eq!(
            manager.stats().evictions,
            0,
            "a failed clearing must not count as an eviction"
        );
        assert_eq!(manager.load(key_a, fp), Some(block(key_a)));
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn failed_open_identity_snapshot_excludes_concurrent_writer() {
        use std::os::unix::fs::PermissionsExt;
        use std::time::Duration;

        let root = temp_root("failed-open-writer-race");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);
        persist_block(&manager.shared, &block(key)).unwrap();
        let size = encode_block(&block(key)).unwrap().len() as u64;

        let path = root.join(format!("{}.safetensors", key.to_hex()));
        fs::set_permissions(&path, fs::Permissions::from_mode(0o000)).unwrap();

        let (start_tx, start_rx) = mpsc::channel::<()>();
        let (published_tx, published_rx) = mpsc::channel::<()>();
        let writer_shared = Arc::clone(&manager.shared);
        let replacement = block(key);
        let writer = std::thread::spawn(move || {
            start_rx.recv().unwrap();
            persist_block(&writer_shared, &replacement).unwrap();
            let _ = published_tx.send(());
        });
        *manager.shared.failed_open_identity_hook.lock().unwrap() = Some(Box::new(move || {
            let _ = start_tx.send(());
            // Unfixed, the writer publishes its replacement inside this
            // window and the recv succeeds; fixed, the writer blocks on the
            // index lock until the snapshot is done and the wait expires.
            let _ = published_rx.recv_timeout(Duration::from_secs(1));
        }));

        assert!(manager.load(key, fingerprint()).is_none());
        writer.join().unwrap();
        *manager.shared.failed_open_identity_hook.lock().unwrap() = None;

        assert!(
            manager.contains(&key),
            "the writer's replacement index entry must survive failed-load pruning"
        );
        assert!(
            path.exists(),
            "the writer's replacement file must survive failed-load pruning"
        );
        assert_eq!(
            manager.load(key, fingerprint()),
            Some(block(key)),
            "the surviving replacement must be loadable"
        );
        let stats = manager.stats();
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.corruptions, 0, "nothing was opened, nothing was read");
        assert_eq!(
            stats.bytes_written,
            size * 2,
            "both persisted generations must stay accounted"
        );
        assert_eq!(manager.shared.index.lock().unwrap().total_bytes, size);
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    fn dir_regular_bytes(dir: &Path) -> u64 {
        let Ok(entries) = fs::read_dir(dir) else {
            return 0;
        };
        let mut total = 0;
        for entry in entries.flatten() {
            let Ok(meta) = fs::symlink_metadata(entry.path()) else {
                continue;
            };
            if meta.is_file() {
                total += meta.len();
            } else if meta.is_dir() {
                total += dir_regular_bytes(&entry.path());
            }
        }
        total
    }

    /// Emulates a filesystem whose free space is `base` minus the regular
    /// bytes physically present under `root`: unlinking a file frees its
    /// size, quarantining a directory frees nothing, and an already-missing
    /// entry is already reflected — exactly the physics the reserve floor
    /// must respect.
    #[cfg(unix)]
    fn install_space_override(manager: &ColdCacheManager, root: &Path, base: &Arc<AtomicU64>) {
        let root = root.to_path_buf();
        let base = Arc::clone(base);
        *manager.shared.space_override.lock().unwrap() = Some(Box::new(move || {
            Ok((
                u64::MAX,
                base.load(Ordering::Relaxed)
                    .saturating_sub(dir_regular_bytes(&root)),
            ))
        }));
    }

    #[cfg(unix)]
    #[test]
    fn eviction_of_missing_entry_frees_nothing_and_keeps_reserve() {
        let root = temp_root("evict-missing-reserve");
        let fp = fingerprint();
        let key_a = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[1], 0, 0);
        let key_b = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[2], 0, 0);
        let one = encode_block(&block(key_a)).unwrap().len() as u64;
        let reserve = 5 * one;
        let manager = ColdCacheManager::open_at(root.clone(), GIB, reserve, 2).unwrap();
        let base = Arc::new(AtomicU64::new(reserve + 2 * one));
        install_space_override(&manager, &root, &base);

        persist_block(&manager.shared, &block(key_a)).unwrap();
        assert!(manager.contains(&key_a));
        fs::remove_file(root.join(format!("{}.safetensors", key_a.to_hex()))).unwrap();

        // Available space is now exactly the reserve: clearing the
        // already-missing LRU entry frees zero bytes, so the write must be
        // refused instead of dipping below the floor.
        base.store(reserve, Ordering::Relaxed);
        assert!(
            persist_block(&manager.shared, &block(key_b)).is_err(),
            "clearing an already-missing entry must not admit a write below the reserve"
        );
        assert!(
            !root
                .join(format!("{}.safetensors", key_b.to_hex()))
                .exists(),
            "the refused write must not land on disk"
        );
        assert!(
            !manager.contains(&key_a),
            "the dead index entry must still be pruned by the pass"
        );
        assert!(!manager.contains(&key_b));
        assert_eq!(manager.shared.index.lock().unwrap().total_bytes, 0);
        assert_eq!(manager.stats().evictions, 1);

        base.store(reserve + 2 * one, Ordering::Relaxed);
        persist_block(&manager.shared, &block(key_b))
            .expect("restored headroom must admit the write again");
        assert_eq!(manager.load(key_b, fp), Some(block(key_b)));
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    /// A stale index entry must not cost a LIVE one its place.
    ///
    /// The up-front feasibility estimate counts every indexed byte as
    /// reclaimable, which an entry another process already deleted is not: it
    /// frees zero. With that entry at the LRU head the estimate clears the bar,
    /// the pass prunes it, and the real reclaim then falls short — so a
    /// single-shot check would keep going and evict the valid entry behind it,
    /// destroying warm cache for a write that fails anyway.
    ///
    /// Sized so the distinction is the whole test: `available + A + B` exactly
    /// meets `reserve + incoming`, and `available + B` alone is one block
    /// short.
    #[cfg(unix)]
    #[test]
    fn a_stale_entry_does_not_drag_a_valid_one_down_with_it() {
        let root = temp_root("evict-stale-spares-valid");
        let fp = fingerprint();
        let key_a = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[1], 0, 0);
        let key_b = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[2], 0, 0);
        let key_c = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[3], 0, 0);
        let one = encode_block(&block(key_a)).unwrap().len() as u64;
        let reserve = 5 * one;

        // Quota is roomy, so only the free-space axis is under test.
        let manager = ColdCacheManager::open_at(root.clone(), GIB, reserve, 2).unwrap();
        let base = Arc::new(AtomicU64::new(GIB));
        install_space_override(&manager, &root, &base);

        // A first, so it is the LRU head; B is the valid entry behind it.
        persist_block(&manager.shared, &block(key_a)).unwrap();
        persist_block(&manager.shared, &block(key_b)).unwrap();
        assert!(manager.contains(&key_a) && manager.contains(&key_b));

        // Another process removed A's payload; the index still carries it.
        fs::remove_file(root.join(format!("{}.safetensors", key_a.to_hex()))).unwrap();

        // Only B's bytes remain on disk, so `available` settles at 4 blocks:
        //   4 + (A 1 + B 1) == reserve 5 + incoming 1   -> first check passes
        //   4 +        (B 1) <  reserve 5 + incoming 1   -> second must refuse
        base.store(5 * one, Ordering::Relaxed);
        assert!(
            persist_block(&manager.shared, &block(key_c)).is_err(),
            "a write the survivors cannot make room for must be refused"
        );

        assert!(
            manager.contains(&key_b),
            "the valid entry must survive: clearing it could never have admitted the write"
        );
        assert_eq!(
            manager.load(key_b, fp),
            Some(block(key_b)),
            "and it must still be readable, not merely indexed"
        );
        assert!(
            !manager.contains(&key_a),
            "the dead index entry is still pruned by the pass"
        );
        assert!(!manager.contains(&key_c));
        assert_eq!(
            manager.stats().evictions,
            1,
            "exactly one eviction: the stale entry, and nothing beyond it"
        );

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn eviction_quarantine_frees_nothing_and_keeps_reserve() {
        let root = temp_root("evict-quarantine-reserve");
        let fp = fingerprint();
        let key_a = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[1], 0, 0);
        let key_b = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[2], 0, 0);
        let one = encode_block(&block(key_a)).unwrap().len() as u64;
        let reserve = 5 * one;
        let marker = b"marker";
        let manager = ColdCacheManager::open_at(root.clone(), GIB, reserve, 2).unwrap();
        let base = Arc::new(AtomicU64::new(reserve + 2 * one));
        install_space_override(&manager, &root, &base);

        persist_block(&manager.shared, &block(key_a)).unwrap();
        let name_a = format!("{}.safetensors", key_a.to_hex());
        let path_a = root.join(&name_a);
        fs::remove_file(&path_a).unwrap();
        fs::create_dir(&path_a).unwrap();
        fs::write(path_a.join("marker.txt"), marker).unwrap();

        // Quarantining the obstructing directory renames it aside without
        // freeing a byte, so the reserve floor must still refuse the write.
        base.store(reserve + marker.len() as u64, Ordering::Relaxed);
        assert!(
            persist_block(&manager.shared, &block(key_b)).is_err(),
            "a quarantine that frees no bytes must not admit a write below the reserve"
        );
        assert!(
            !root
                .join(format!("{}.safetensors", key_b.to_hex()))
                .exists(),
            "the refused write must not land on disk"
        );
        assert!(
            fs::symlink_metadata(&path_a).is_err(),
            "the canonical name must still be cleared by the pass"
        );
        assert!(!manager.contains(&key_a));
        assert_eq!(manager.shared.index.lock().unwrap().total_bytes, 0);
        assert_eq!(manager.stats().evictions, 1);
        let quarantine_prefix = format!(".blocked.{name_a}.");
        let quarantined: Vec<PathBuf> = fs::read_dir(&root)
            .unwrap()
            .filter_map(|entry| entry.ok())
            .filter(|entry| {
                entry
                    .file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with(&quarantine_prefix))
            })
            .map(|entry| entry.path())
            .collect();
        assert_eq!(quarantined.len(), 1);
        assert_eq!(fs::read(quarantined[0].join("marker.txt")).unwrap(), marker);

        base.store(reserve + marker.len() as u64 + 2 * one, Ordering::Relaxed);
        persist_block(&manager.shared, &block(key_b))
            .expect("restored headroom must admit the write again");
        assert_eq!(manager.load(key_b, fp), Some(block(key_b)));
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn eviction_of_regular_file_frees_space_and_admits_write() {
        let root = temp_root("evict-regular-reserve");
        let fp = fingerprint();
        let key_a = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[1], 0, 0);
        let key_b = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[2], 0, 0);
        let one = encode_block(&block(key_a)).unwrap().len() as u64;
        let reserve = 5 * one;
        let manager = ColdCacheManager::open_at(root.clone(), GIB, reserve, 2).unwrap();
        let base = Arc::new(AtomicU64::new(reserve + 2 * one));
        install_space_override(&manager, &root, &base);

        persist_block(&manager.shared, &block(key_a)).unwrap();

        // Unlinking the LRU file genuinely frees its bytes, which is
        // exactly enough to clear the reserve floor for the incoming write.
        base.store(reserve + one, Ordering::Relaxed);
        persist_block(&manager.shared, &block(key_b))
            .expect("a genuine regular-file eviction must still admit the write");
        assert!(!manager.contains(&key_a));
        assert!(manager.contains(&key_b));
        assert_eq!(manager.stats().evictions, 1);
        assert_eq!(manager.shared.index.lock().unwrap().total_bytes, one);
        assert_eq!(manager.load(key_b, fp), Some(block(key_b)));
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    /// A restore in flight holds its objects: a write that must make room
    /// takes the next oldest, and once the hold drops the held one goes
    /// first again.
    #[cfg(unix)]
    #[test]
    fn a_held_object_survives_a_room_eviction() {
        let root = temp_root("evict-held");
        let fp = fingerprint();
        let key = |extra: u64| {
            ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[extra], 0, 0)
        };
        let one = encode_block(&block(key(1))).unwrap().len() as u64;
        let manager = ColdCacheManager::open_at(root.clone(), 2 * one, 0, 2).unwrap();
        let base = Arc::new(AtomicU64::new(GIB));
        install_space_override(&manager, &root, &base);
        persist_block(&manager.shared, &block(key(1))).unwrap();
        std::thread::sleep(Duration::from_millis(2));
        persist_block(&manager.shared, &block(key(2))).unwrap();
        std::thread::sleep(Duration::from_millis(2));

        let hold = manager.hold_keys(vec![key(1)]);
        persist_block(&manager.shared, &block(key(3))).unwrap();
        assert!(manager.contains(&key(1)), "the held oldest object stays");
        assert!(!manager.contains(&key(2)), "the next oldest went");
        assert!(manager.contains(&key(3)));
        drop(hold);
        assert!(manager.shared.held.lock().unwrap().is_empty());
        std::thread::sleep(Duration::from_millis(2));
        persist_block(&manager.shared, &block(key(4))).unwrap();
        assert!(
            !manager.contains(&key(1)),
            "released, the oldest goes first"
        );
        assert!(manager.contains(&key(3)) && manager.contains(&key(4)));

        let all = manager.hold_keys(vec![key(3), key(4)]);
        assert!(
            persist_block(&manager.shared, &block(key(5))).is_err(),
            "nothing but held objects: the write is refused, nothing goes"
        );
        assert!(manager.contains(&key(3)) && manager.contains(&key(4)));
        drop(all);
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    /// An object that cannot fit the quota at all must be refused BEFORE the
    /// LRU loop runs. Otherwise both loop conditions stay true no matter how
    /// much is reclaimed, so the write evicts every entry in turn and then
    /// fails anyway — destroying a warm cache on behalf of a write that could
    /// never have joined it.
    #[cfg(unix)]
    #[test]
    fn oversized_write_is_refused_without_evicting_anything() {
        let root = temp_root("evict-oversized-refused");
        let fp = fingerprint();
        let key_a = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[1], 0, 0);
        let one = encode_block(&block(key_a)).unwrap().len() as u64;

        // Quota admits the resident entry but is smaller than a second object,
        // so `incoming` alone can never fit.
        let manager = ColdCacheManager::open_at(root.clone(), one + one / 2, 0, 2).unwrap();
        let base = Arc::new(AtomicU64::new(GIB));
        install_space_override(&manager, &root, &base);

        persist_block(&manager.shared, &block(key_a)).unwrap();
        assert!(manager.contains(&key_a));

        assert!(
            evict_for_write(&manager.shared, one * 4).is_err(),
            "a write larger than the whole quota must be refused"
        );
        assert!(
            manager.contains(&key_a),
            "the resident entry must survive a write that could never fit"
        );
        assert_eq!(manager.stats().evictions, 0);
        assert_eq!(manager.shared.index.lock().unwrap().total_bytes, one);

        // Same guarantee on the disk-space axis: reclaiming everything indexed
        // still cannot clear the reserve floor, so nothing is evicted.
        let space_root = temp_root("evict-oversized-space");
        let roomy = ColdCacheManager::open_at(space_root.clone(), GIB, GIB, 2).unwrap();
        let space = Arc::new(AtomicU64::new(0));
        install_space_override(&roomy, &space_root, &space);
        assert!(
            evict_for_write(&roomy.shared, one).is_err(),
            "a hopeless free-space request must be refused up front"
        );
        assert_eq!(roomy.stats().evictions, 0);

        drop(roomy);
        drop(manager);
        let _ = fs::remove_dir_all(space_root);
        let _ = fs::remove_dir_all(root);
    }

    /// Round-10 Finding 2 regression:
    /// When `ColdKeyHold` pins enough bytes that even evicting every unheld
    /// entry cannot make `incoming` fit `quota_bytes`, `evict_for_write_for`
    /// must refuse UP FRONT with zero evictions — leaving unrelated unheld
    /// prefixes intact and readable, without tripping `tracked_failed` — while
    /// replacement writes whose net delta fits still succeed.
    #[cfg(unix)]
    #[test]
    fn quota_blocked_write_with_held_keys_refuses_without_evicting_unrelated_entries() {
        let root = temp_root("evict-quota-blocked-held");
        let fp = fingerprint();
        let skey = |extra: u64| {
            ColdCacheKey::chain(
                ColdGroup::DFlash2State,
                fp,
                None,
                &[1, 2, 3, 4],
                &[extra],
                0,
                0,
            )
        };

        let held_a = state_object(skey(1), vec![2048]);
        let held_a_size = state_object_bytes(&held_a.layout, &held_a.label);
        let held_b = state_object(skey(2), vec![1024]);
        let held_b_size = state_object_bytes(&held_b.layout, &held_b.label);
        let unheld_obj = state_object(skey(3), vec![256]);
        let unheld_size = state_object_bytes(&unheld_obj.layout, &unheld_obj.label);
        let blocked_obj = state_object(skey(4), vec![1024]);
        let blocked_size = state_object_bytes(&blocked_obj.layout, &blocked_obj.label);
        assert!(
            blocked_size > unheld_size,
            "blocked write ({blocked_size}) must exceed reclaimable unheld entry ({unheld_size})"
        );

        // Quota fits `held_a + held_b + unheld_obj` exactly, so holding `held_a` and `held_b`
        // leaves only `unheld_size` reclaimable — never enough for `blocked_size`.
        let quota = held_a_size + held_b_size + unheld_size;
        assert!(
            blocked_size <= quota,
            "blocked write must pass the `incoming <= quota` check and hit the held-key quota guard"
        );
        let manager = ColdCacheManager::open_at(root.clone(), quota, 0, 2).unwrap();
        let base = Arc::new(AtomicU64::new(GIB));
        install_space_override(&manager, &root, &base);

        assert!(persist_tracked(&manager.shared, || persist_state(
            &manager.shared,
            &held_a,
            MakeRoom::Evict
        )));
        std::thread::sleep(Duration::from_millis(2));
        assert!(persist_tracked(&manager.shared, || persist_state(
            &manager.shared,
            &held_b,
            MakeRoom::Evict
        )));
        std::thread::sleep(Duration::from_millis(2));
        assert!(persist_tracked(&manager.shared, || persist_state(
            &manager.shared,
            &unheld_obj,
            MakeRoom::Evict
        )));
        assert_eq!(manager.total_bytes(), quota);

        let hold = manager.hold_keys(vec![held_a.key, held_b.key]);

        // 1. Quota-blocked new write must fail cleanly as a space refusal (NOT a
        //    terminal writer I/O error) and evict ZERO unrelated entries.
        let ok = persist_tracked(&manager.shared, || {
            persist_state(&manager.shared, &blocked_obj, MakeRoom::Evict)
        });
        assert!(!ok, "quota-blocked write under ColdKeyHold must be refused");
        assert!(
            manager.takes_tracked_writes(),
            "quota refusal must NOT trip tracked_failed"
        );
        assert_eq!(
            manager.stats().evictions,
            0,
            "quota-blocked write must perform zero evictions"
        );
        assert!(
            manager.contains_in(&held_a.key, ColdGroup::DFlash2State)
                && manager.contains_in(&held_b.key, ColdGroup::DFlash2State),
            "held entries must survive"
        );
        assert!(
            manager.contains_in(&unheld_obj.key, ColdGroup::DFlash2State),
            "unheld unrelated entry must survive when even evicting it cannot fit quota"
        );
        let mut readback = vec![0u8; unheld_obj.payload.len()];
        assert!(
            manager
                .load_state(unheld_obj.key, fp, &unheld_obj.layout, &[], &mut readback)
                .is_some(),
            "unheld unrelated entry must remain readable on disk"
        );
        assert_eq!(readback, unheld_obj.payload);

        // 2. Replacement write on `held_b` (`replace_key == Some(held_b.key)`) that fits
        //    alone under `quota` yet whose net delta exceeds `unheld_size` (so even evicting
        //    `unheld_obj` leaves `held_a_size + replace_size > quota`) must refuse with ZERO
        //    evictions!
        let oversized_replace = state_object(held_b.key, vec![1024 + unheld_size + 512]);
        let oversized_replace_size =
            state_object_bytes(&oversized_replace.layout, &oversized_replace.label);
        assert!(
            oversized_replace_size <= quota && held_a_size + oversized_replace_size > quota,
            "replacement must test held-key net-delta quota floor (rep={oversized_replace_size}, held_a={held_a_size}, quota={quota})"
        );
        let ok_big_rep = persist_tracked(&manager.shared, || {
            persist_state(&manager.shared, &oversized_replace, MakeRoom::Evict)
        });
        assert!(!ok_big_rep);
        assert!(manager.takes_tracked_writes());
        assert_eq!(manager.stats().evictions, 0);
        assert!(manager.contains_in(&unheld_obj.key, ColdGroup::DFlash2State));

        // 3. Same-size replacement write on `held_b` fits via net-delta (0 evictions!).
        let same_size_replace = state_object(held_b.key, vec![1024]);
        assert!(
            persist_tracked(&manager.shared, || persist_state(
                &manager.shared,
                &same_size_replace,
                MakeRoom::Evict
            )),
            "same-size replacement of held key must succeed with zero evictions"
        );
        assert_eq!(manager.stats().evictions, 0);
        assert!(manager.contains_in(&unheld_obj.key, ColdGroup::DFlash2State));

        // 4. Slightly larger replacement on `held_b` whose net delta fits by evicting
        //    `unheld_obj` still succeeds cleanly!
        let grow_replace = state_object(held_b.key, vec![1024 + 128]);
        let grow_replace_size = state_object_bytes(&grow_replace.layout, &grow_replace.label);
        assert!(
            grow_replace_size > held_b_size && held_a_size + grow_replace_size <= quota,
            "replacement net delta must fit after evicting unheld_obj"
        );
        assert!(
            persist_tracked(&manager.shared, || persist_state(
                &manager.shared,
                &grow_replace,
                MakeRoom::Evict
            )),
            "replacement write whose net delta fits after evicting unheld entry must succeed"
        );
        assert_eq!(manager.stats().evictions, 1);
        assert!(
            manager.contains_in(&held_a.key, ColdGroup::DFlash2State)
                && manager.contains_in(&held_b.key, ColdGroup::DFlash2State)
        );
        assert!(!manager.contains_in(&unheld_obj.key, ColdGroup::DFlash2State));

        // 5. After dropping the hold, a previously blocked write succeeds (confirming
        //    writer stayed healthy).
        drop(hold);
        assert!(
            persist_tracked(&manager.shared, || persist_state(
                &manager.shared,
                &blocked_obj,
                MakeRoom::Evict
            )),
            "write must succeed once hold drops"
        );
        assert!(manager.contains_in(&blocked_obj.key, ColdGroup::DFlash2State));

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    /// Codex Round 11 Finding 2 regression (`cold_cache.rs`):
    /// `evict_for_write_for` (re-syncing `shared.held` at the top of each
    /// iteration) and `clear_key` (holding `shared.held` across the hold check,
    /// unlink, and index removal) must honor keys pinned via `hold_keys` AFTER
    /// `evict_for_write_for` already snapshotted `held_keys(shared)`:
    /// 1. Direct `clear_key` with a stale empty `unclearable` set sees the hold,
    ///    inserts `key` into `unclearable`, returns `false`, and leaves disk,
    ///    index, and eviction stats untouched.
    /// 2. `evict_for_write_for` when `key(2)` becomes held via `hold_keys`
    ///    inside the post-`key(1)` `space()` callback refuses cleanly without
    ///    evicting `key(2)`.
    /// 3. `evict_for_write_for` when `key(2)` becomes held mid-loop while an
    ///    unheld `key(3)` can still make room skips `key(2)` and evicts `key(3)`
    ///    instead.
    /// 4. `evict_for_write_for` when `key(3)` and `key(4)` become held mid-loop
    ///    so the write can no longer fit quota refuses BEFORE evicting an
    ///    unrelated unheld `key(2)`.
    #[cfg(unix)]
    #[test]
    fn clear_key_and_evict_for_write_respect_keys_held_after_snapshot() {
        let fp = fingerprint();
        let key = |extra: u64| {
            ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[extra], 0, 0)
        };
        let one = encode_block(&block(key(1))).unwrap().len() as u64;
        let t_ns = |step: u128| 1_700_000_000_000_000_000u128 + step * 1_000_000_000u128;

        // 1. Direct `clear_key` check with a stale empty `unclearable` set.
        {
            let root = temp_root("clear-key-late-hold-direct");
            let manager = ColdCacheManager::open_at(root.clone(), 2 * one, 0, 2).unwrap();
            let base = Arc::new(AtomicU64::new(GIB));
            install_space_override(&manager, &root, &base);
            persist_block(&manager.shared, &block(key(1))).unwrap();

            let hold = manager.hold_keys(vec![key(1)]);
            let mut unclearable = HashSet::new();
            {
                let mut index = manager.shared.index.lock().unwrap();
                assert!(
                    !clear_key(&manager.shared, &mut index, &mut unclearable, key(1)),
                    "clear_key must refuse to unlink a held key even if missing from initial snapshot"
                );
                assert!(
                    unclearable.contains(&key(1)),
                    "clear_key must add the newly held key to unclearable"
                );
                assert!(index.entries.contains_key(&key(1)));
                assert_eq!(index.total_bytes, one);
            }
            assert_eq!(manager.stats().evictions, 0);
            assert!(manager.contains(&key(1)));
            let file_name = object_file_name(&key(1), ColdGroup::Kv);
            assert!(
                manager.shared.root.stat_identity(&file_name).is_some(),
                "held key's backing file must stay intact on disk"
            );
            drop(hold);
            drop(manager);
            let _ = fs::remove_dir_all(root);
        }

        // 2. `evict_for_write_for` mid-loop `hold_keys` blocks quota fit -> refuses
        //    cleanly without evicting newly held `key(2)`.
        {
            let root = temp_root("evict-late-hold-refuse");
            let manager = Arc::new(ColdCacheManager::open_at(root.clone(), 2 * one, 0, 2).unwrap());
            let base = Arc::new(AtomicU64::new(GIB));
            install_space_override(&manager, &root, &base);
            persist_block(&manager.shared, &block(key(1))).unwrap();
            persist_block(&manager.shared, &block(key(2))).unwrap();
            assert!(manager.set_modified(&key(1), t_ns(1)));
            assert!(manager.set_modified(&key(2), t_ns(2)));

            let calls = Arc::new(AtomicUsize::new(0));
            let late_hold: Arc<Mutex<Option<ColdKeyHold>>> = Arc::new(Mutex::new(None));
            let weak_mgr = Arc::downgrade(&manager);
            let calls_for_hook = Arc::clone(&calls);
            let hold_for_hook = Arc::clone(&late_hold);
            let target = key(2);
            manager.set_space_override_for_test(Some(Box::new(move || {
                let n = calls_for_hook.fetch_add(1, Ordering::SeqCst);
                if n == 1
                    && let Some(mgr) = weak_mgr.upgrade()
                {
                    // Fires inside `evict_for_write_for` AFTER `held_keys(shared)`
                    // ran and AFTER `key(1)` was evicted, right before iteration 2
                    // would pick `key(2)`.
                    *hold_for_hook.lock().unwrap() = Some(mgr.hold_keys(vec![target]));
                }
                Ok((GIB, GIB))
            })));

            let res = evict_for_write_for(&manager.shared, None, 2 * one);
            assert!(
                res.is_err(),
                "evict_for_write_for must refuse once mid-loop hold prevents fitting quota"
            );
            assert_eq!(calls.load(Ordering::SeqCst), 2);
            assert!(
                !manager.contains(&key(1)),
                "unheld key(1) was evicted first"
            );
            assert!(
                manager.contains(&key(2)),
                "newly held key(2) must survive mid-loop eviction"
            );
            let file_name = object_file_name(&key(2), ColdGroup::Kv);
            assert!(
                manager.shared.root.stat_identity(&file_name).is_some(),
                "newly held key(2)'s file must stay on disk"
            );
            assert_eq!(
                manager.stats().evictions,
                1,
                "evictions must count only key(1), not the skipped held key(2)"
            );
            assert_eq!(manager.shared.index.lock().unwrap().total_bytes, one);

            manager.set_space_override_for_test(None);
            drop(late_hold.lock().unwrap().take());
            drop(manager);
            let _ = fs::remove_dir_all(root);
        }

        // 3. `evict_for_write_for` mid-loop `hold_keys` skips newly held `key(2)`
        //    and evicts unheld `key(3)` to satisfy the write cleanly.
        {
            let root = temp_root("evict-late-hold-skip");
            let manager = Arc::new(ColdCacheManager::open_at(root.clone(), 3 * one, 0, 2).unwrap());
            let base = Arc::new(AtomicU64::new(GIB));
            install_space_override(&manager, &root, &base);
            persist_block(&manager.shared, &block(key(1))).unwrap();
            persist_block(&manager.shared, &block(key(2))).unwrap();
            persist_block(&manager.shared, &block(key(3))).unwrap();
            assert!(manager.set_modified(&key(1), t_ns(1)));
            assert!(manager.set_modified(&key(2), t_ns(2)));
            assert!(manager.set_modified(&key(3), t_ns(3)));

            let calls = Arc::new(AtomicUsize::new(0));
            let late_hold: Arc<Mutex<Option<ColdKeyHold>>> = Arc::new(Mutex::new(None));
            let weak_mgr = Arc::downgrade(&manager);
            let calls_for_hook = Arc::clone(&calls);
            let hold_for_hook = Arc::clone(&late_hold);
            let target = key(2);
            manager.set_space_override_for_test(Some(Box::new(move || {
                let n = calls_for_hook.fetch_add(1, Ordering::SeqCst);
                if n == 1
                    && let Some(mgr) = weak_mgr.upgrade()
                {
                    *hold_for_hook.lock().unwrap() = Some(mgr.hold_keys(vec![target]));
                }
                Ok((GIB, GIB))
            })));

            assert!(
                evict_for_write_for(&manager.shared, None, 2 * one).is_ok(),
                "evict_for_write_for must skip newly held key(2) and evict unheld key(3)"
            );
            assert!(!manager.contains(&key(1)));
            assert!(
                manager.contains(&key(2)),
                "newly held key(2) must stay intact"
            );
            assert!(
                !manager.contains(&key(3)),
                "unheld key(3) must be evicted in place of newly held key(2)"
            );
            assert_eq!(manager.stats().evictions, 2);
            assert_eq!(manager.shared.index.lock().unwrap().total_bytes, one);

            manager.set_space_override_for_test(None);
            drop(late_hold.lock().unwrap().take());
            drop(manager);
            let _ = fs::remove_dir_all(root);
        }

        // 4. `evict_for_write_for` top-of-loop `shared.held` sync deducts newly
        //    held keys from `reclaimable` BEFORE picking the next victim, so an
        //    impossible write refuses without evicting unrelated unheld `key(2)`.
        {
            let root = temp_root("evict-late-hold-spares-unrelated");
            let manager = Arc::new(ColdCacheManager::open_at(root.clone(), 4 * one, 0, 2).unwrap());
            let base = Arc::new(AtomicU64::new(GIB));
            install_space_override(&manager, &root, &base);
            persist_block(&manager.shared, &block(key(1))).unwrap();
            persist_block(&manager.shared, &block(key(2))).unwrap();
            persist_block(&manager.shared, &block(key(3))).unwrap();
            persist_block(&manager.shared, &block(key(4))).unwrap();
            assert!(manager.set_modified(&key(1), t_ns(1)));
            assert!(manager.set_modified(&key(2), t_ns(2)));
            assert!(manager.set_modified(&key(3), t_ns(3)));
            assert!(manager.set_modified(&key(4), t_ns(4)));

            let calls = Arc::new(AtomicUsize::new(0));
            let late_hold: Arc<Mutex<Option<ColdKeyHold>>> = Arc::new(Mutex::new(None));
            let weak_mgr = Arc::downgrade(&manager);
            let calls_for_hook = Arc::clone(&calls);
            let hold_for_hook = Arc::clone(&late_hold);
            let targets = vec![key(3), key(4)];
            manager.set_space_override_for_test(Some(Box::new(move || {
                let n = calls_for_hook.fetch_add(1, Ordering::SeqCst);
                if n == 1
                    && let Some(mgr) = weak_mgr.upgrade()
                {
                    *hold_for_hook.lock().unwrap() = Some(mgr.hold_keys(targets.clone()));
                }
                Ok((GIB, GIB))
            })));

            let res = evict_for_write_for(&manager.shared, None, 3 * one);
            assert!(
                res.is_err(),
                "write requiring 3 slots must fail once key(3)+key(4) become held"
            );
            assert_eq!(calls.load(Ordering::SeqCst), 2);
            assert!(!manager.contains(&key(1)), "key(1) was evicted first");
            assert!(
                manager.contains(&key(2)),
                "unrelated unheld key(2) must be spared once newly held keys make the write impossible"
            );
            assert!(
                manager.contains(&key(3)) && manager.contains(&key(4)),
                "newly held key(3) and key(4) must survive"
            );
            assert_eq!(manager.stats().evictions, 1);
            assert_eq!(manager.shared.index.lock().unwrap().total_bytes, 3 * one);

            manager.set_space_override_for_test(None);
            drop(late_hold.lock().unwrap().take());
            drop(manager);
            let _ = fs::remove_dir_all(root);
        }
    }

    #[test]
    fn startup_rebuild_ignores_quarantined_directories() {
        let root = temp_root("quarantine-rebuild");
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);
        let quarantined = root.join(format!(".blocked.{}.safetensors.4242.7", key.to_hex()));
        fs::create_dir_all(&quarantined).unwrap();
        let marker = quarantined.join("marker.txt");
        fs::write(&marker, b"marker").unwrap();

        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 1).unwrap();
        assert!(
            quarantined.is_dir() && marker.exists(),
            "startup cleanup must never delete quarantined directories"
        );
        assert_eq!(
            manager.shared.index.lock().unwrap().entries.len(),
            0,
            "quarantined names must never be indexed"
        );
        assert!(!is_cold_cache_temp_file(
            quarantined.file_name().unwrap().to_str().unwrap()
        ));
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn writer_commit_rename_failure_counts_write_error_and_removes_temp() {
        let root = temp_root("commit-rename-failure");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);
        let path = root.join(format!("{}.safetensors", key.to_hex()));
        fs::create_dir(&path).unwrap();
        fs::write(path.join("marker.txt"), b"marker").unwrap();

        assert!(manager.enqueue(block(key)).unwrap());
        for _ in 0..200 {
            if manager.stats().write_errors >= 1 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let stats = manager.stats();
        assert_eq!(
            stats.write_errors, 1,
            "a failed commit rename must be counted, not silently discarded"
        );
        assert_eq!(
            stats.queue_drops, 0,
            "the queue accepted this write, so it is not a queue drop: \
             `queue_drops` is admission refusals only"
        );
        assert_eq!(stats.bytes_written, 0);
        assert!(!manager.contains(&key));
        assert!(
            !fs::read_dir(&root).unwrap().any(|entry| {
                entry
                    .unwrap()
                    .file_name()
                    .to_str()
                    .is_some_and(|n| n.ends_with(".tmp"))
            }),
            "the orphaned temp file must be removed after a failed commit"
        );
        assert!(path.is_dir() && path.join("marker.txt").exists());
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    /// A cache root the process cannot write to must be VISIBLE, not merely
    /// survivable.
    ///
    /// The failure is induced for real — the root is chmod'ed 0500 after the
    /// manager has opened it, so the writer's `openat(O_CREAT)` returns EACCES
    /// from the kernel — rather than simulated through a hook, because the
    /// thing under test is precisely that a genuine storage refusal reaches a
    /// counter.
    ///
    /// Every other counter is asserted to stay at zero on purpose: that
    /// all-zeros row IS the reported bug. An operator whose root was read-only
    /// saw `queue_drops 0`, `corruptions 0`, `bytes_written 0`, an empty
    /// stderr and a successful turn, which is indistinguishable from a healthy
    /// cache that had nothing to write.
    #[cfg(unix)]
    #[test]
    fn a_read_only_root_counts_write_errors_instead_of_failing_silently() {
        use std::os::unix::fs::PermissionsExt;

        let root = temp_root("read-only-root");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 4).unwrap();
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);

        // Revoke write permission on the root the manager already holds open.
        fs::set_permissions(&root, fs::Permissions::from_mode(0o500)).unwrap();

        let accepted = manager.enqueue(block(key)).unwrap();
        let durable = manager.drain(std::time::Duration::from_secs(10));

        let stats = manager.stats();
        // Every observation is taken above and every assertion below, so that
        // restoring write permission here cannot be unwound past by a failing
        // assertion — that would leave an undeletable directory behind.
        fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();

        assert!(
            accepted,
            "the queue accepts the write; only the disk refuses it"
        );
        assert!(
            !durable,
            "a drain covering a failed write must report the failure"
        );
        assert_eq!(
            stats.write_errors, 1,
            "a write the disk refused must be counted exactly once"
        );
        assert_eq!(
            stats.bytes_written, 0,
            "no bytes landed, so no bytes may be credited"
        );
        assert_eq!(stats.enqueued, 1, "the queue did accept it");
        assert_eq!(
            stats.queue_drops, 0,
            "the queue had room; this was not an admission refusal"
        );
        assert_eq!(stats.corruptions, 0, "nothing was written, nothing to read");
        assert!(
            !manager.contains(&key),
            "a write that never landed must not be indexed as present"
        );
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    /// The reported operator scenario, reproduced: the cache root is removed
    /// out from under a running process, and the next turn writes a sidecar.
    ///
    /// This is the test that settles what `bytes_written` means. It is
    /// credited only after `write_all` + payload sync + commit rename +
    /// directory fsync all return `Ok` (`persist_encoded`), so a root that no
    /// longer exists produces zero bytes written and one write error — not,
    /// as an enqueue-time estimate would, a healthy-looking byte total for
    /// data that never reached the disk.
    ///
    /// Uses a sidecar rather than a block so the sidecar arm of the writer
    /// loop is covered too; its `persist_sidecar` is a separate call site and
    /// would otherwise be counted only by inspection.
    #[cfg(unix)]
    #[test]
    fn a_deleted_root_counts_write_errors_and_credits_no_bytes() {
        let root = temp_root("deleted-root");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 4).unwrap();
        let key = ColdCacheKey::chain(
            ColdGroup::ConvState,
            fingerprint(),
            None,
            &[9, 9, 9, 9],
            &[],
            0,
            0,
        );

        fs::remove_dir_all(&root).unwrap();
        assert!(
            !root.exists(),
            "the root is gone before the write is offered"
        );

        assert!(
            manager
                .enqueue_sidecar(sidecar(key, ColdGroup::ConvState))
                .unwrap()
        );
        assert!(
            !manager.drain(std::time::Duration::from_secs(10)),
            "a drain covering a failed sidecar write must report the failure"
        );

        let stats = manager.stats();
        assert_eq!(stats.write_errors, 1, "the write had nowhere to land");
        assert_eq!(
            stats.bytes_written, 0,
            "`bytes_written` is landed bytes: a deleted root must credit none"
        );
        // `write_errors` is documented as a SUBSET of `enqueued`, and this row is
        // the only one where the subset is non-trivial: the object that failed is
        // a sidecar. Counting admissions per block kind would leave `enqueued` at
        // 0 beside a `write_errors` of 1 and break the invariant here.
        assert_eq!(
            stats.enqueued, 1,
            "a sidecar took a queue slot, so it is an admission"
        );
        assert!(
            stats.write_errors <= stats.enqueued,
            "`write_errors` must stay a subset of `enqueued` ({} > {})",
            stats.write_errors,
            stats.enqueued
        );
        assert_eq!(stats.queue_drops, 0, "the queue was never full");
        assert_eq!(stats.corruptions, 0);
        assert!(!root.exists(), "nothing may recreate the root behind us");
        drop(manager);
    }

    #[test]
    fn failed_load_cleanup_spares_concurrent_writer_replacement() {
        let root = temp_root("replace-race");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);
        let path = root.join(format!("{}.safetensors", key.to_hex()));
        fs::write(&path, b"corrupt generation").unwrap();

        let shared = Arc::clone(&manager.shared);
        let replacement = block(key);
        let commit = replacement.clone();
        *manager.shared.failed_load_cleanup_hook.lock().unwrap() = Some(Box::new(move || {
            persist_block(&shared, &commit).unwrap();
        }));

        assert!(manager.load(key, fingerprint()).is_none());
        assert!(
            path.exists(),
            "cleanup must not delete the writer's renamed-in replacement"
        );
        assert!(
            manager.contains(&key),
            "the writer's index publish must survive failed-load cleanup"
        );
        let stats = manager.stats();
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.corruptions, 1, "the generation read was corrupt");

        *manager.shared.failed_load_cleanup_hook.lock().unwrap() = None;
        assert_eq!(manager.load(key, fingerprint()), Some(replacement));
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn startup_cleanup_removes_only_writer_temp_files() {
        let root = temp_root("tmp-cleanup");
        fs::create_dir_all(&root).unwrap();
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);
        let stale_writer_tmp = root.join(format!(".{}.{}.{}.tmp", key.to_hex(), 4242, 7));
        let foreign_tmp = root.join("foo.tmp");
        let foreign_data = root.join("data.txt");
        fs::write(&stale_writer_tmp, b"stale").unwrap();
        fs::write(&foreign_tmp, b"foreign").unwrap();
        fs::write(&foreign_data, b"data").unwrap();

        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 1).unwrap();
        assert!(
            !stale_writer_tmp.exists(),
            "leftover writer temp files must be cleaned at startup"
        );
        assert!(foreign_tmp.exists(), "unrelated *.tmp files must survive");
        assert!(foreign_data.exists());
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn startup_cleanup_removes_retired_gdn_sidecars() {
        let root = temp_root("gdn-sidecar-cleanup");
        fs::create_dir_all(&root).unwrap();
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);
        let retired = root.join(format!("{}.gdn_state.safetensors", key.to_hex()));
        let foreign_sidecar = root.join("foo.gdn_state.safetensors");
        let foreign_data = root.join("data.txt");
        fs::write(&retired, b"retired gdn sidecar").unwrap();
        fs::write(&foreign_sidecar, b"foreign").unwrap();
        fs::write(&foreign_data, b"data").unwrap();

        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 1).unwrap();
        assert!(
            !retired.exists(),
            "a retired GDN sidecar must be deleted at startup"
        );
        assert!(
            foreign_sidecar.exists(),
            "a non-hex *.gdn_state.safetensors must survive"
        );
        assert!(foreign_data.exists());
        assert_eq!(manager.total_bytes(), 0);
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn default_shape_symlink_child_is_refused() {
        use std::os::unix::fs::PermissionsExt;
        let base = temp_root("default-symlink");
        let victim = base.join("victim");
        fs::create_dir_all(&victim).unwrap();
        let marker = victim.join("marker.txt");
        fs::write(&marker, b"marker").unwrap();
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);
        let victim_tmp = victim.join(format!(".{}.{}.{}.tmp", key.to_hex(), 4242, 7));
        fs::write(&victim_tmp, b"stale").unwrap();
        let victim_mode = fs::metadata(&victim).unwrap().permissions().mode() & 0o7777;

        let parent = base.join("home/.cache/mlx-node/paged");
        fs::create_dir_all(&parent).unwrap();
        std::os::unix::fs::symlink(&victim, parent.join("v1")).unwrap();
        assert!(
            ColdCacheManager::open_default_at(parent.join("v1")).is_err(),
            "a symlinked default root must be refused, not followed"
        );
        assert!(marker.exists());
        assert!(
            victim_tmp.exists(),
            "refusal must precede writer-temp cleanup through the link"
        );
        assert_eq!(
            fs::metadata(&victim).unwrap().permissions().mode() & 0o7777,
            victim_mode,
            "refusal must precede any chmod through the link"
        );

        let fresh = base.join("home2/.cache/mlx-node/paged/v1");
        let manager = ColdCacheManager::open_default_at(fresh.clone()).unwrap();
        assert_eq!(manager.root(), fresh.as_path());
        assert!(fresh.is_dir());
        drop(manager);
        let _ = fs::remove_dir_all(base);
    }

    #[cfg(unix)]
    #[test]
    fn post_open_symlink_swap_cannot_redirect_io() {
        use std::os::unix::fs::PermissionsExt;
        let base = temp_root("swap");
        let root = base.join("root");
        let moved = base.join("moved");
        let victim = base.join("victim");
        fs::create_dir_all(&victim).unwrap();
        let marker = victim.join("marker.txt");
        fs::write(&marker, b"marker").unwrap();
        let victim_mode = fs::metadata(&victim).unwrap().permissions().mode() & 0o7777;

        let fp = fingerprint();
        let key_a = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[1], 0, 0);
        let key_b = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[2], 0, 0);
        let one = encode_block(&block(key_a)).unwrap().len() as u64;
        let manager = ColdCacheManager::open_at(root.clone(), one + one / 2, 0, 2).unwrap();

        assert!(manager.enqueue(block(key_a)).unwrap());
        for _ in 0..200 {
            if manager.contains(&key_a) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(manager.contains(&key_a));

        fs::rename(&root, &moved).unwrap();
        std::os::unix::fs::symlink(&victim, &root).unwrap();

        assert!(manager.enqueue(block(key_b)).unwrap());
        for _ in 0..200 {
            if manager.contains(&key_b) && !manager.contains(&key_a) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let name_a = format!("{}.safetensors", key_a.to_hex());
        let name_b = format!("{}.safetensors", key_b.to_hex());
        assert!(
            moved.join(&name_b).exists(),
            "persist must land via the dirfd in the original directory"
        );
        assert!(
            !moved.join(&name_a).exists(),
            "eviction must unlink via the dirfd in the original directory"
        );
        assert!(
            !victim.join(&name_a).exists() && !victim.join(&name_b).exists(),
            "victim behind the swapped-in symlink must never receive cache I/O"
        );
        assert_eq!(manager.stats().evictions, 1);
        assert_eq!(
            manager.load(key_b, fp),
            Some(block(key_b)),
            "load must read via the dirfd, not the swapped pathname"
        );
        assert!(marker.exists());
        assert_eq!(
            fs::metadata(&victim).unwrap().permissions().mode() & 0o7777,
            victim_mode
        );
        assert_eq!(
            fs::read_dir(&victim).unwrap().count(),
            1,
            "victim must contain exactly its own marker file"
        );
        drop(manager);
        let _ = fs::remove_dir_all(base);
    }

    #[test]
    fn open_default_at_applies_auto_quota_policy() {
        let root = temp_root("default-at");
        let manager = ColdCacheManager::open_default_at(root.clone()).unwrap();
        assert_eq!(manager.root(), root.as_path());
        assert!(manager.quota_bytes() > 0);
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn corrupt_file_fails_open_and_is_removed() {
        let root = temp_root("corrupt");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 1).unwrap();
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);
        let path = root.join(format!("{}.safetensors", key.to_hex()));
        fs::write(&path, b"not a safetensors file").unwrap();
        assert!(manager.load(key, fingerprint()).is_none());
        assert!(!path.exists());
        assert_eq!(manager.stats().corruptions, 1);
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn transactional_restore_uploads_then_publishes() {
        use crate::metal::MetalDtype;
        use crate::{PagedAttentionConfig, hash_tokens};

        let config = PagedAttentionConfig {
            block_size: 8,
            gpu_memory_mb: 256,
            head_size: 64,
            num_kv_heads: 1,
            num_layers: 1,
            max_seq_len: Some(32),
            max_batch_size: Some(1),
        };
        let pool = match LayerKVPool::new(config, 2, 2, MetalDtype::BFloat16) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping transactional_restore_uploads_then_publishes: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let allocator = Mutex::new(BlockAllocator::new(2, 2, 8));
        let source = allocator.lock().unwrap().allocate().unwrap();
        let bytes_per_side = 64 * 8 * 2;
        let keys: Vec<u8> = (0..bytes_per_side).map(|i| (i % 251) as u8).collect();
        let values: Vec<u8> = (0..bytes_per_side)
            .map(|i| (250 - (i % 251)) as u8)
            .collect();
        pool.write_blocks_from_host(0, &[source.block_id], &keys, &values)
            .unwrap();

        let root = temp_root("restore");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let tokens = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &tokens, &[], 0, 0);
        assert!(
            manager
                .capture_and_enqueue(&pool, &source, key, fingerprint(), &tokens)
                .unwrap()
        );
        let path = root.join(format!("{}.safetensors", key.to_hex()));
        for _ in 0..100 {
            if path.exists() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        allocator.lock().unwrap().free(source);

        let identity = RestorePrefixIdentity {
            hot_hash: hash_tokens(&tokens, 0, &[]),
            tokens: tokens.clone(),
            parent_hot_hash: 0,
            extra_keys: vec![],
            cache_salt: 0,
            block_index: 0,
        };
        let restored = manager
            .restore_block(&pool, &allocator, key, fingerprint(), &identity)
            .expect("cold block restore");
        let (restored_keys, restored_values) =
            pool.read_blocks_to_host(0, &[restored.block_id]).unwrap();
        assert_eq!(restored_keys, keys);
        assert_eq!(restored_values, values);

        let (hits, hit_tokens) =
            allocator
                .lock()
                .unwrap()
                .find_longest_cache_hit(&tokens, 8, &[], 0);
        assert_eq!(hit_tokens, 8, "publish must happen after complete upload");
        assert_eq!(hits[0].block_id, restored.block_id);
        {
            let mut allocator = allocator.lock().unwrap();
            allocator.free(restored);
            for hit in hits {
                allocator.free(hit);
            }
        }
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    /// Int8 blocks round-trip the cold tier byte for byte, scale planes
    /// included: each blob is the layer's K | Ks and V | Vs (Splash
    /// `PageStorage::layerSpans` order, the version-0 slot), on a Shared and a
    /// Private pool, through the single-block restore and the background
    /// batch restore. A layout without the scale bytes, or of another dtype,
    /// does not match the pool.
    ///
    /// Mutation C1: the capture read zeroes the scale tails → the restored
    /// scales differ → red.
    #[cfg(target_os = "macos")]
    #[test]
    fn int8_blocks_round_trip_the_cold_tier_on_every_restore_path() {
        use crate::metal::MetalDtype;
        use crate::{PagedAttentionConfig, hash_tokens};

        const LAYERS: u32 = 2;
        let config = PagedAttentionConfig {
            block_size: 16,
            gpu_memory_mb: 256,
            head_size: 256,
            num_kv_heads: 4,
            num_layers: LAYERS,
            max_seq_len: Some(32),
            max_batch_size: Some(1),
        };
        let data = 4 * 256 * 16;
        let scales = 16 * 4 * 4;
        let blob = data + scales;
        // Distinct per layer and side; the scale tail is not a continuation
        // of the data pattern.
        let blob_of = |layer: usize, side: usize| -> Vec<u8> {
            (0..blob)
                .map(|i| {
                    if i < data {
                        ((i * (7 + 2 * side) + 31 * layer) % 251) as u8
                    } else {
                        ((i * 13 + 97 * layer + 53 * side + 5) % 241) as u8
                    }
                })
                .collect()
        };
        let pools = [
            (
                "shared",
                LayerKVPool::new(config.clone(), 4, 4, MetalDtype::Int8),
            ),
            (
                "private",
                LayerKVPool::new_private_for_test(config, 4, 4, MetalDtype::Int8),
            ),
        ];
        for (name, pool) in pools {
            let pool = match pool {
                Ok(pool) => pool,
                Err(e) if e.contains("No Metal device found") => return,
                Err(e) => panic!("unexpected LayerKVPool failure ({name}): {e}"),
            };
            assert_eq!(
                pool.block_blob_bytes().unwrap(),
                (blob as u64, blob as u64),
                "{name}"
            );
            let allocator = Mutex::new(BlockAllocator::new(4, 4, 16));
            let source = allocator.lock().unwrap().allocate().unwrap();
            for layer in 0..LAYERS as usize {
                pool.write_blocks_from_host(
                    layer as u32,
                    &[source.block_id],
                    &blob_of(layer, 0),
                    &blob_of(layer, 1),
                )
                .unwrap();
            }
            let read_back = |block_id: u32| -> Vec<(Vec<u8>, Vec<u8>)> {
                (0..LAYERS as usize)
                    .map(|layer| pool.read_blocks_to_host(layer as u32, &[block_id]).unwrap())
                    .collect()
            };
            let written: Vec<_> = (0..LAYERS as usize)
                .map(|layer| (blob_of(layer, 0), blob_of(layer, 1)))
                .collect();
            assert_eq!(read_back(source.block_id), written, "{name}: host write");

            let root = temp_root(&format!("int8-restore-{name}"));
            let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
            let tokens: Vec<u32> = (1..=16).collect();
            let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &tokens, &[], 0, 0);
            assert!(
                manager
                    .capture_and_enqueue(&pool, &source, key, fingerprint(), &tokens)
                    .unwrap(),
                "{name}: capture"
            );
            let path = root.join(format!("{}.safetensors", key.to_hex()));
            for _ in 0..200 {
                if path.exists() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(path.exists(), "{name}: the block must reach the disk");
            allocator.lock().unwrap().free(source);
            let identity = RestorePrefixIdentity {
                hot_hash: hash_tokens(&tokens, 0, &[]),
                tokens: tokens.clone(),
                parent_hot_hash: 0,
                extra_keys: vec![],
                cache_salt: 0,
                block_index: 0,
            };

            let restored = manager
                .restore_block(&pool, &allocator, key, fingerprint(), &identity)
                .expect("int8 cold block restore");
            assert_eq!(
                read_back(restored.block_id),
                written,
                "{name}: restore_block is byte-exact with scales"
            );
            allocator.lock().unwrap().free(restored);

            let batch_allocator = Mutex::new(BlockAllocator::new(4, 4, 16));
            let reserved = vec![batch_allocator.lock().unwrap().allocate().unwrap()];
            let destination = reserved[0].block_id;
            let identities = vec![identity.clone()];
            let mut job = manager
                .begin_restore_batch(&pool, vec![key], fingerprint())
                .expect("start the batch restore");
            let batch = (0..400)
                .find_map(|_| {
                    let batch = job.poll_upload(
                        &pool,
                        &reserved,
                        &identities,
                        &mut RestoreUploadBudget::per_pass(),
                    );
                    if batch.is_none() {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    batch
                })
                .expect("the batch restore must finish");
            let commit = manager
                .commit_restore_batch(
                    &pool,
                    &batch_allocator,
                    batch,
                    reserved,
                    &identities,
                    job.elapsed(),
                )
                .expect("int8 batch restore commits");
            assert_eq!(
                read_back(destination),
                written,
                "{name}: the batch restore is byte-exact with scales"
            );
            {
                let mut allocator = batch_allocator.lock().unwrap();
                for block in commit.blocks {
                    allocator.free(block);
                }
            }

            let layout = ColdCacheLayout {
                block_size: 16,
                num_layers: LAYERS,
                num_kv_heads: 4,
                head_size: 256,
                cache_dtype: "Int8".to_string(),
                key_bytes_per_layer: blob,
                value_bytes_per_layer: blob,
            };
            assert!(layout_matches_pool(&layout, &pool), "{name}");
            let mut data_only = layout.clone();
            data_only.key_bytes_per_layer = data;
            data_only.value_bytes_per_layer = data;
            assert!(!layout_matches_pool(&data_only, &pool), "{name}");
            let mut bf16 = layout.clone();
            bf16.cache_dtype = "BFloat16".to_string();
            assert!(!layout_matches_pool(&bf16, &pool), "{name}");
            drop(manager);
            let _ = fs::remove_dir_all(root);
        }
    }

    /// A block that decodes cleanly but then fails a post-decode restore step is
    /// a real fall-back to ordinary prefill, so it must count exactly one miss
    /// and zero hits — the hit/bytes_restored accounting is reserved for a fully
    /// published prefix. The token-mismatch guard is the deterministic
    /// post-decode failure: the stored block decodes against its own
    /// key/fingerprint, but the caller's `identity.tokens` differ, so
    /// `restore_block` bails before allocating a physical block.
    #[cfg(target_os = "macos")]
    #[test]
    fn post_decode_restore_failure_counts_one_miss() {
        use crate::metal::MetalDtype;
        use crate::{PagedAttentionConfig, hash_tokens};

        let config = PagedAttentionConfig {
            block_size: 8,
            gpu_memory_mb: 256,
            head_size: 64,
            num_kv_heads: 1,
            num_layers: 1,
            max_seq_len: Some(32),
            max_batch_size: Some(1),
        };
        let pool = match LayerKVPool::new(config, 2, 2, MetalDtype::BFloat16) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping post_decode_restore_failure_counts_one_miss: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let allocator = Mutex::new(BlockAllocator::new(2, 2, 8));
        let source = allocator.lock().unwrap().allocate().unwrap();
        let bytes_per_side = 64 * 8 * 2;
        let keys: Vec<u8> = (0..bytes_per_side).map(|i| (i % 251) as u8).collect();
        let values: Vec<u8> = (0..bytes_per_side)
            .map(|i| (250 - (i % 251)) as u8)
            .collect();
        pool.write_blocks_from_host(0, &[source.block_id], &keys, &values)
            .unwrap();

        let root = temp_root("restore-miss");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let tokens = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &tokens, &[], 0, 0);
        assert!(
            manager
                .capture_and_enqueue(&pool, &source, key, fingerprint(), &tokens)
                .unwrap()
        );
        let path = root.join(format!("{}.safetensors", key.to_hex()));
        for _ in 0..100 {
            if path.exists() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        allocator.lock().unwrap().free(source);

        // Same key + fingerprint, so `load_bounded` decodes the stored block
        // successfully (the decode itself counts neither hit nor miss). But the
        // caller's prefix tokens differ from the stored block's, so the
        // token-mismatch guard rejects the restore — the deterministic
        // post-decode failure this test targets.
        let mismatched_tokens = vec![9, 10, 11, 12, 13, 14, 15, 16];
        let identity = RestorePrefixIdentity {
            hot_hash: hash_tokens(&mismatched_tokens, 0, &[]),
            tokens: mismatched_tokens,
            parent_hot_hash: 0,
            extra_keys: vec![],
            cache_salt: 0,
            block_index: 0,
        };
        let restored = manager.restore_block(&pool, &allocator, key, fingerprint(), &identity);
        assert!(
            restored.is_none(),
            "a token mismatch must abort the restore (fall back to prefill)"
        );

        let stats = manager.stats();
        assert_eq!(
            stats.misses, 1,
            "a decoded-then-rejected block must count exactly one miss"
        );
        assert_eq!(stats.hits, 0, "no prefix was published, so no hit");
        assert_eq!(
            stats.bytes_restored, 0,
            "nothing was restored into the pool"
        );

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    /// A capture whose GPU read aborts must not enqueue anything and must
    /// still release the pin it took, otherwise the block is leaked as
    /// permanently referenced and a half-read block reaches disk as valid
    /// cold data for a later process to restore.
    ///
    /// Scope: the armed seam substitutes for reading the command buffer's
    /// status. A real device fault is NOT covered — see
    /// `crate::metal::command_buffer::arm_failure`.
    #[cfg(target_os = "macos")]
    #[test]
    fn capture_command_buffer_failure_enqueues_nothing_and_unpins() {
        use crate::PagedAttentionConfig;
        use crate::metal::MetalDtype;
        use crate::metal::command_buffer::arm_failure;

        let config = PagedAttentionConfig {
            block_size: 8,
            gpu_memory_mb: 256,
            head_size: 64,
            num_kv_heads: 1,
            num_layers: 1,
            max_seq_len: Some(32),
            max_batch_size: Some(1),
        };
        let pool = match LayerKVPool::new_private_for_test(config, 2, 2, MetalDtype::BFloat16) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!(
                    "skipping capture_command_buffer_failure_enqueues_nothing_and_unpins: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let allocator = Mutex::new(BlockAllocator::new(2, 2, 8));
        let source = allocator.lock().unwrap().allocate().unwrap();

        let root = temp_root("capture-cb-fail");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let tokens = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &tokens, &[], 0, 0);

        let refs_before = source.get_ref_count();
        let armed = arm_failure("LayerKVPool::read_block_all_layers");
        let captured = manager.capture_and_enqueue(&pool, &source, key, fingerprint(), &tokens);
        drop(armed);

        // Checked before the error is unwrapped, so a regression that lets the
        // capture succeed on an aborted read is caught here rather than
        // hidden behind an earlier `expect_err` panic.
        let stats = manager.stats();
        assert_eq!(
            stats.enqueued, 0,
            "a half-read block must never reach the writer queue"
        );
        assert_eq!(stats.queue_drops, 0, "the queue was never offered anything");
        assert_eq!(
            source.get_ref_count(),
            refs_before,
            "the capture pin must be released on the failure path too"
        );

        let err = captured.expect_err("an aborted GPU read must fail the capture");
        assert!(
            err.contains("LayerKVPool::read_block_all_layers"),
            "the capture must surface which submission failed: {err}"
        );
        assert!(
            manager.drain(Duration::from_secs(5)),
            "the writer queue must drain within the timeout"
        );
        assert!(
            !manager.contains(&key),
            "nothing must be persisted for a failed capture"
        );

        allocator.lock().unwrap().free(source);
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    /// A restore whose GPU upload aborts must free the block it allocated,
    /// count exactly one miss, and never publish the prefix. Publishing would
    /// make a block the GPU may have written only partially reachable through
    /// the prefix cache, which decodes to wrong tokens with no error anywhere.
    ///
    /// Scope: the armed seam substitutes for reading the command buffer's
    /// status. A real device fault is NOT covered — see
    /// `crate::metal::command_buffer::arm_failure`. The sibling test
    /// `restore_post_allocate_upload_error_frees_block_and_counts_one_miss`
    /// drives the same arm through a real, unseamed `Err`.
    #[cfg(target_os = "macos")]
    #[test]
    fn restore_command_buffer_failure_frees_block_and_counts_one_miss() {
        use crate::metal::MetalDtype;
        use crate::metal::command_buffer::arm_failure;
        use crate::{PagedAttentionConfig, hash_tokens};

        let config = PagedAttentionConfig {
            block_size: 8,
            gpu_memory_mb: 256,
            head_size: 64,
            num_kv_heads: 1,
            num_layers: 1,
            max_seq_len: Some(32),
            max_batch_size: Some(1),
        };
        let pool = match LayerKVPool::new_private_for_test(config, 2, 2, MetalDtype::BFloat16) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!(
                    "skipping restore_command_buffer_failure_frees_block_and_counts_one_miss: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let allocator = Mutex::new(BlockAllocator::new(2, 2, 8));
        let source = allocator.lock().unwrap().allocate().unwrap();
        let bytes_per_side = 64 * 8 * 2;
        let keys: Vec<u8> = (0..bytes_per_side).map(|i| (i % 251) as u8).collect();
        let values: Vec<u8> = (0..bytes_per_side)
            .map(|i| (250 - (i % 251)) as u8)
            .collect();
        pool.write_blocks_from_host(0, &[source.block_id], &keys, &values)
            .unwrap();

        let root = temp_root("restore-cb-fail");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let tokens = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &tokens, &[], 0, 0);
        assert!(
            manager
                .capture_and_enqueue(&pool, &source, key, fingerprint(), &tokens)
                .unwrap()
        );
        assert!(
            manager.drain(Duration::from_secs(5)),
            "the captured block must be durable before the restore"
        );
        allocator.lock().unwrap().free(source);

        let identity = RestorePrefixIdentity {
            hot_hash: hash_tokens(&tokens, 0, &[]),
            tokens: tokens.clone(),
            parent_hot_hash: 0,
            extra_keys: vec![],
            cache_salt: 0,
            block_index: 0,
        };
        let free_before = allocator.lock().unwrap().num_free_blocks();
        let misses_before = manager.stats().misses;

        let armed = arm_failure("LayerKVPool::write_block_all_layers");
        let restored = manager.restore_block(&pool, &allocator, key, fingerprint(), &identity);
        drop(armed);

        assert!(
            restored.is_none(),
            "an aborted upload must fall back to prefill"
        );
        let stats = manager.stats();
        assert_eq!(
            stats.misses - misses_before,
            1,
            "a failed upload is exactly one fall-back to prefill, counted once"
        );
        assert_eq!(stats.hits, 0, "no prefix was published, so no hit");
        assert_eq!(stats.bytes_restored, 0, "nothing landed in the pool");
        // Checked before the free-block count: "never published" is the
        // invariant the restore actually depends on, and a failure arm that
        // published would still be caught here even if the block were also
        // handed back to the free pool.
        let (hits, hit_tokens) =
            allocator
                .lock()
                .unwrap()
                .find_longest_cache_hit(&tokens, 8, &[], 0);
        assert_eq!(
            hit_tokens, 0,
            "a block whose upload aborted must never become reachable through the prefix cache"
        );
        assert!(hits.is_empty());

        assert_eq!(
            allocator.lock().unwrap().num_free_blocks(),
            free_before,
            "the block allocated for the restore must be freed again"
        );

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    /// The same cleanup arm as the test above, reached by a REAL `Err` from
    /// `write_block_all_layers` with no seam involved: the allocator owns one
    /// more block than the pool, so the block handed to the restore is out of
    /// the pool's range and the upload is rejected AFTER the allocation.
    ///
    /// Every earlier guard (`layout_matches_pool`, the token comparison) runs
    /// before `allocate`, so this is the only way to reach the free-the-block
    /// branch without a test hook — which makes it the evidence that the
    /// branch is not seam-dependent.
    #[cfg(target_os = "macos")]
    #[test]
    fn restore_post_allocate_upload_error_frees_block_and_counts_one_miss() {
        use crate::metal::MetalDtype;
        use crate::{PagedAttentionConfig, hash_tokens};

        let config = PagedAttentionConfig {
            block_size: 8,
            gpu_memory_mb: 256,
            head_size: 64,
            num_kv_heads: 1,
            num_layers: 1,
            max_seq_len: Some(32),
            max_batch_size: Some(1),
        };
        let pool = match LayerKVPool::new(config, 2, 2, MetalDtype::BFloat16) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!(
                    "skipping restore_post_allocate_upload_error_frees_block_and_counts_one_miss: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        // Three allocator blocks against a two-block pool: ids 0 and 1 are
        // valid pool blocks, id 2 is not.
        let allocator = Mutex::new(BlockAllocator::new(3, 3, 8));
        let source = allocator.lock().unwrap().allocate().unwrap();
        let held = allocator.lock().unwrap().allocate().unwrap();
        assert_eq!(source.block_id, 0);
        assert_eq!(held.block_id, 1);

        let bytes_per_side = 64 * 8 * 2;
        let keys: Vec<u8> = (0..bytes_per_side).map(|i| (i % 251) as u8).collect();
        let values: Vec<u8> = (0..bytes_per_side)
            .map(|i| (250 - (i % 251)) as u8)
            .collect();
        pool.write_blocks_from_host(0, &[source.block_id], &keys, &values)
            .unwrap();

        let root = temp_root("restore-oob-upload");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let tokens = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &tokens, &[], 0, 0);
        assert!(
            manager
                .capture_and_enqueue(&pool, &source, key, fingerprint(), &tokens)
                .unwrap()
        );
        assert!(
            manager.drain(Duration::from_secs(5)),
            "the captured block must be durable before the restore"
        );

        // `source` and `held` stay alive, so the restore's `allocate` draws
        // block id 2 — past the end of the pool.
        let identity = RestorePrefixIdentity {
            hot_hash: hash_tokens(&tokens, 0, &[]),
            tokens: tokens.clone(),
            parent_hot_hash: 0,
            extra_keys: vec![],
            cache_salt: 0,
            block_index: 0,
        };
        let free_before = allocator.lock().unwrap().num_free_blocks();
        assert_eq!(free_before, 1, "only block 2 is left for the restore");
        let misses_before = manager.stats().misses;

        let restored = manager.restore_block(&pool, &allocator, key, fingerprint(), &identity);
        assert!(
            restored.is_none(),
            "an upload the pool rejects must fall back to prefill"
        );
        let stats = manager.stats();
        assert_eq!(
            stats.misses - misses_before,
            1,
            "a rejected upload is exactly one fall-back to prefill, counted once"
        );
        assert_eq!(stats.hits, 0, "no prefix was published, so no hit");
        assert_eq!(stats.bytes_restored, 0, "nothing landed in the pool");
        // Checked before the free-block count: "never published" is the
        // invariant the restore actually depends on, and a failure arm that
        // published would still be caught here even if the block were also
        // handed back to the free pool.
        let (hits, hit_tokens) =
            allocator
                .lock()
                .unwrap()
                .find_longest_cache_hit(&tokens, 8, &[], 0);
        assert_eq!(
            hit_tokens, 0,
            "a block whose upload failed must never become reachable through the prefix cache"
        );
        assert!(hits.is_empty());

        assert_eq!(
            allocator.lock().unwrap().num_free_blocks(),
            free_before,
            "the block allocated for the restore must be freed again"
        );

        {
            let mut allocator = allocator.lock().unwrap();
            allocator.free(source);
            allocator.free(held);
        }
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    /// End-to-end multi-block restart: capture a two-block prefix, drop the
    /// manager, reopen the cache from disk (index rebuilt), and restore both
    /// blocks into a FRESH allocator + pool by mirroring the exact chain the
    /// restore hook uses — hot hashes from [`chain_hashes`], cold keys from
    /// [`ColdCacheKey::chain`]. Each restored block must be byte-identical to
    /// the captured source, and the fresh hot cache must then serve the whole
    /// prefix. This is the cold_cache-level proof for Task A4's restore loop.
    #[cfg(target_os = "macos")]
    #[test]
    fn multi_block_prefix_restores_after_restart() {
        use crate::metal::MetalDtype;
        use crate::{PagedAttentionConfig, chain_hashes};

        let config = PagedAttentionConfig {
            block_size: 8,
            gpu_memory_mb: 256,
            head_size: 64,
            num_kv_heads: 1,
            num_layers: 1,
            max_seq_len: Some(64),
            max_batch_size: Some(1),
        };
        // Separate capture and restore pools so a byte match can only come
        // from the cold tier, never from source bytes lingering in a shared
        // physical block (a genuine restart discards the GPU buffers).
        let pool_src = match LayerKVPool::new(config.clone(), 4, 4, MetalDtype::BFloat16) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping multi_block_prefix_restores_after_restart: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let pool_dst = LayerKVPool::new(config, 4, 4, MetalDtype::BFloat16).unwrap();

        let bytes_per_side = 64 * 8 * 2usize;
        let pattern = |seed: usize| -> (Vec<u8>, Vec<u8>) {
            let keys = (0..bytes_per_side)
                .map(|i| ((i + seed * 7) % 251) as u8)
                .collect();
            let values = (0..bytes_per_side)
                .map(|i| ((i * 3 + seed * 13) % 251) as u8)
                .collect();
            (keys, values)
        };
        let (k0, v0) = pattern(1);
        let (k1, v1) = pattern(2);

        let capture_alloc = Mutex::new(BlockAllocator::new(4, 4, 8));
        let src0 = capture_alloc.lock().unwrap().allocate().unwrap();
        let src1 = capture_alloc.lock().unwrap().allocate().unwrap();
        pool_src
            .write_blocks_from_host(0, &[src0.block_id], &k0, &v0)
            .unwrap();
        pool_src
            .write_blocks_from_host(0, &[src1.block_id], &k1, &v1)
            .unwrap();

        let tokens: Vec<u32> = (1..=16).collect();
        let extra_keys: &[u64] = &[];
        let cache_salt = 0u64;
        let fp = fingerprint();
        let key0 = ColdCacheKey::chain(
            ColdGroup::Kv,
            fp,
            None,
            &tokens[0..8],
            extra_keys,
            cache_salt,
            0,
        );
        let key1 = ColdCacheKey::chain(
            ColdGroup::Kv,
            fp,
            Some(key0),
            &tokens[8..16],
            extra_keys,
            cache_salt,
            1,
        );

        let root = temp_root("multi-restore");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 4).unwrap();
        assert!(
            manager
                .capture_and_enqueue(&pool_src, &src0, key0, fp, &tokens[0..8])
                .unwrap()
        );
        assert!(
            manager
                .capture_and_enqueue(&pool_src, &src1, key1, fp, &tokens[8..16])
                .unwrap()
        );

        let path0 = root.join(format!("{}.safetensors", key0.to_hex()));
        let path1 = root.join(format!("{}.safetensors", key1.to_hex()));
        for _ in 0..200 {
            if path0.exists() && path1.exists() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(path0.exists() && path1.exists(), "both blocks must persist");

        // Simulate a process restart: release the source handles, tear down
        // the manager, reopen the cache from disk with a fresh allocator.
        capture_alloc.lock().unwrap().free(src0);
        capture_alloc.lock().unwrap().free(src1);
        drop(manager);

        let reopened = ColdCacheManager::open_at(root.clone(), GIB, 0, 4).unwrap();
        let fresh_alloc = Mutex::new(BlockAllocator::new(4, 4, 8));

        let hot = chain_hashes(&tokens, 8, extra_keys, cache_salt);
        assert_eq!(hot.len(), 2);
        let mut parent_key: Option<ColdCacheKey> = None;
        let mut keys = Vec::new();
        let mut identities = Vec::new();
        for idx in 0..2usize {
            let toks = &tokens[idx * 8..(idx + 1) * 8];
            let key = ColdCacheKey::chain(
                ColdGroup::Kv,
                fp,
                parent_key,
                toks,
                extra_keys,
                cache_salt,
                idx,
            );
            identities.push(RestorePrefixIdentity {
                hot_hash: hot[idx],
                tokens: toks.to_vec(),
                parent_hot_hash: if idx == 0 { 0 } else { hot[idx - 1] },
                extra_keys: extra_keys.to_vec(),
                cache_salt,
                block_index: idx,
            });
            keys.push(key);
            parent_key = Some(key);
        }
        let reserved: Vec<_> = (0..keys.len())
            .map(|_| fresh_alloc.lock().unwrap().allocate().unwrap())
            .collect();
        let mut job = reopened
            .begin_restore_batch_with_chunk_bytes(&pool_dst, keys.clone(), fp, 1)
            .expect("start asynchronous restore");
        let batch = (0..200)
            .find_map(|_| {
                let ready = job.poll_upload(
                    &pool_dst,
                    &reserved,
                    &identities,
                    &mut RestoreUploadBudget::per_pass(),
                );
                if ready.is_none() {
                    std::thread::sleep(Duration::from_millis(5));
                }
                ready
            })
            .expect("asynchronous restore must finish");
        let commit = reopened
            .commit_restore_batch(
                &pool_dst,
                &fresh_alloc,
                batch,
                reserved,
                &identities,
                job.elapsed(),
            )
            .expect("atomic cold-prefix commit");
        assert!(commit.bytes_restored > 0);
        let restored = commit.blocks;
        for (idx, block) in restored.iter().enumerate() {
            let (rk, rv) = pool_dst.read_blocks_to_host(0, &[block.block_id]).unwrap();
            let (ek, ev) = if idx == 0 { (&k0, &v0) } else { (&k1, &v1) };
            assert_eq!(&rk, ek, "restored keys must match captured block {idx}");
            assert_eq!(&rv, ev, "restored values must match captured block {idx}");
        }

        // The fresh hot cache now serves the entire two-block prefix.
        let (hits, hit_tokens) = fresh_alloc
            .lock()
            .unwrap()
            .find_longest_cache_hit(&tokens, 8, extra_keys, cache_salt);
        assert_eq!(hit_tokens, 16, "restored prefix must be fully hot-hittable");
        assert_eq!(hits.len(), 2);

        {
            let mut allocator = fresh_alloc.lock().unwrap();
            for block in restored {
                allocator.free(block);
            }
            for hit in hits {
                allocator.free(hit);
            }
        }

        // Chunk completion is not publication. A proof is bound to its pool,
        // and disconnection after a completed chunk must retain miss accounting.
        for disconnect in [false, true] {
            let failed_alloc = Mutex::new(BlockAllocator::new(4, 4, 8));
            let failed_reserved: Vec<_> = (0..2)
                .map(|_| failed_alloc.lock().unwrap().allocate().unwrap())
                .collect();
            let misses_before = reopened.stats().misses;
            let mut failed_job = reopened
                .begin_restore_batch_with_chunk_bytes(&pool_dst, keys.clone(), fp, 1)
                .unwrap();
            for _ in 0..200 {
                assert!(
                    failed_job
                        .poll_upload(
                            &pool_dst,
                            &failed_reserved,
                            &identities,
                            &mut RestoreUploadBudget::chunks(1),
                        )
                        .is_none()
                );
                if failed_job.uploaded.as_ref().is_some_and(|p| p.blocks == 1) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            assert_eq!(failed_job.uploaded.as_ref().unwrap().blocks, 1);
            assert_eq!(
                failed_alloc
                    .lock()
                    .unwrap()
                    .find_longest_cache_hit(&tokens, 8, extra_keys, cache_salt)
                    .1,
                0
            );
            if disconnect {
                let (sender, receiver) = mpsc::sync_channel(1);
                drop(sender);
                failed_job.receiver = Some(receiver);
            }
            let failed_batch = (0..200)
                .find_map(|_| {
                    let batch = failed_job.poll_upload(
                        &pool_dst,
                        &failed_reserved,
                        &identities,
                        &mut RestoreUploadBudget::per_pass(),
                    );
                    if batch.is_none() {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    batch
                })
                .unwrap();
            // pool_src has exactly the same layout and generation as pool_dst.
            let commit_pool = if disconnect { &pool_dst } else { &pool_src };
            assert!(
                reopened
                    .commit_restore_batch(
                        commit_pool,
                        &failed_alloc,
                        failed_batch,
                        failed_reserved,
                        &identities,
                        failed_job.elapsed(),
                    )
                    .is_none()
            );
            assert_eq!(
                reopened.stats().misses - misses_before,
                if disconnect { 1 } else { 2 }
            );
            assert_eq!(failed_alloc.lock().unwrap().num_free_blocks(), 4);
            assert_eq!(
                failed_alloc
                    .lock()
                    .unwrap()
                    .find_longest_cache_hit(&tokens, 8, extra_keys, cache_salt)
                    .1,
                0
            );
        }

        // A partial background read is an all-or-nothing miss: neither the
        // successfully decoded head nor the missing tail may become hot, and
        // every destination reservation must return to the allocator.
        let partial_alloc = Mutex::new(BlockAllocator::new(2, 2, 8));
        let partial_reserved: Vec<_> = (0..2)
            .map(|_| partial_alloc.lock().unwrap().allocate().unwrap())
            .collect();
        let missing_tokens: Vec<u32> = (17..=24).collect();
        let missing_key = ColdCacheKey::chain(
            ColdGroup::Kv,
            fp,
            Some(key0),
            &missing_tokens,
            extra_keys,
            cache_salt,
            1,
        );
        let partial_identities = vec![
            identities[0].clone(),
            RestorePrefixIdentity {
                hot_hash: 0xDEAD_BEEF,
                tokens: missing_tokens,
                parent_hot_hash: hot[0],
                extra_keys: Vec::new(),
                cache_salt,
                block_index: 1,
            },
        ];
        let misses_before = reopened.stats().misses;
        let mut partial_job = reopened
            .begin_restore_batch(&pool_dst, vec![key0, missing_key], fp)
            .expect("start partial asynchronous restore");
        let partial_batch = (0..200)
            .find_map(|_| {
                let ready = partial_job.poll_upload(
                    &pool_dst,
                    &partial_reserved,
                    &partial_identities,
                    &mut RestoreUploadBudget::per_pass(),
                );
                if ready.is_none() {
                    std::thread::sleep(Duration::from_millis(5));
                }
                ready
            })
            .expect("partial asynchronous restore must finish");
        assert!(
            reopened
                .commit_restore_batch(
                    &pool_dst,
                    &partial_alloc,
                    partial_batch,
                    partial_reserved,
                    &partial_identities,
                    partial_job.elapsed(),
                )
                .is_none()
        );
        assert_eq!(
            reopened.stats().misses - misses_before,
            2,
            "both decoded head and missing tail count as misses"
        );
        let mut partial_guard = partial_alloc.lock().unwrap();
        assert_eq!(partial_guard.num_free_blocks(), 2);
        assert_eq!(
            partial_guard
                .find_longest_cache_hit(&tokens[0..8], 8, extra_keys, cache_salt)
                .1,
            0,
            "partial restore must publish no head prefix"
        );
        drop(reopened);
        let _ = fs::remove_dir_all(root);
    }

    /// A KV chain of `blocks` 8-token blocks on disk under `root`, and what
    /// a restore of it needs.
    #[cfg(target_os = "macos")]
    struct PersistedChain {
        root: PathBuf,
        config: crate::PagedAttentionConfig,
        tokens: Vec<u32>,
        keys: Vec<ColdCacheKey>,
        identities: Vec<RestorePrefixIdentity>,
        patterns: Vec<(Vec<u8>, Vec<u8>)>,
    }

    #[cfg(target_os = "macos")]
    fn persisted_chain(name: &str, blocks: usize) -> Option<PersistedChain> {
        use crate::metal::MetalDtype;

        let config = crate::PagedAttentionConfig {
            block_size: 8,
            gpu_memory_mb: 256,
            head_size: 64,
            num_kv_heads: 1,
            num_layers: 1,
            max_seq_len: Some(128),
            max_batch_size: Some(1),
        };
        let pool = match LayerKVPool::new(
            config.clone(),
            blocks as u32,
            blocks as u32,
            MetalDtype::BFloat16,
        ) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => return None,
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let side = 64 * 8 * 2usize;
        let patterns: Vec<(Vec<u8>, Vec<u8>)> = (0..blocks)
            .map(|seed| {
                (
                    (0..side)
                        .map(|i| ((i + seed * 7 + 1) % 251) as u8)
                        .collect(),
                    (0..side)
                        .map(|i| ((i * 3 + seed * 13 + 2) % 251) as u8)
                        .collect(),
                )
            })
            .collect();
        let tokens: Vec<u32> = (0..(blocks * 8) as u32).map(|i| 500 + i * 3).collect();
        let hot = crate::chain_hashes(&tokens, 8, &[], 0);
        let root = temp_root(name);
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 4).unwrap();
        let allocator = Mutex::new(BlockAllocator::new(blocks as u32, blocks as u32, 8));
        let mut keys = Vec::new();
        let mut identities = Vec::new();
        let mut parent = None;
        for (index, (k, v)) in patterns.iter().enumerate() {
            let source = allocator.lock().unwrap().allocate().unwrap();
            pool.write_blocks_from_host(0, &[source.block_id], k, v)
                .unwrap();
            let block_tokens = &tokens[index * 8..(index + 1) * 8];
            let key = ColdCacheKey::chain(
                ColdGroup::Kv,
                fingerprint(),
                parent,
                block_tokens,
                &[],
                0,
                index,
            );
            assert!(
                manager
                    .capture_and_enqueue(&pool, &source, key, fingerprint(), block_tokens)
                    .unwrap()
            );
            keys.push(key);
            identities.push(RestorePrefixIdentity {
                hot_hash: hot[index],
                tokens: block_tokens.to_vec(),
                parent_hot_hash: if index == 0 { 0 } else { hot[index - 1] },
                extra_keys: Vec::new(),
                cache_salt: 0,
                block_index: index,
            });
            parent = Some(key);
        }
        assert!(
            manager.drain(Duration::from_secs(10)),
            "the chain reaches the disk"
        );
        drop(manager);
        Some(PersistedChain {
            root,
            config,
            tokens,
            keys,
            identities,
            patterns,
        })
    }

    #[cfg(target_os = "macos")]
    fn wait_for_reader(job: &ColdRestoreBatchJob, chunks: usize) {
        for _ in 0..1000 {
            if job.reader_sent() >= chunks {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("the reader did not hand over {chunks} chunks");
    }

    #[cfg(target_os = "macos")]
    fn assert_chain_bytes(
        pool: &LayerKVPool,
        blocks: &[Arc<PhysicalBlock>],
        chain: &PersistedChain,
    ) {
        assert_eq!(blocks.len(), chain.patterns.len());
        for (index, block) in blocks.iter().enumerate() {
            let (keys, values) = pool.read_blocks_to_host(0, &[block.block_id]).unwrap();
            assert_eq!(keys, chain.patterns[index].0, "keys of block {index}");
            assert_eq!(values, chain.patterns[index].1, "values of block {index}");
        }
    }

    /// With nothing capping it one poll uploads every chunk the reader
    /// has ready; a cap of one uploads exactly one, and a spent cap none.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_restore_uploads_every_ready_chunk_until_the_cap() {
        use crate::metal::MetalDtype;

        let Some(chain) = persisted_chain("upload-cap", 4) else {
            return;
        };
        let manager = ColdCacheManager::open_at(chain.root.clone(), GIB, 0, 4).unwrap();
        let pool = LayerKVPool::new(chain.config.clone(), 4, 4, MetalDtype::BFloat16).unwrap();
        for capped in [false, true] {
            let allocator = Mutex::new(BlockAllocator::new(4, 4, 8));
            let reserved = allocator.lock().unwrap().reserve(4, 0).unwrap();
            let mut job = manager
                .begin_restore_batch_with_chunk_bytes(&pool, chain.keys.clone(), fingerprint(), 1)
                .unwrap();
            wait_for_reader(&job, 4);
            let batch = if capped {
                let mut budget = RestoreUploadBudget::chunks(1);
                assert!(
                    job.poll_upload(&pool, &reserved, &chain.identities, &mut budget)
                        .is_none(),
                    "a cap of one chunk uploads one of four"
                );
                assert_eq!(budget.remaining(), 0);
                assert_eq!(job.stats().uploaded_blocks, 1);
                assert!(
                    job.poll_upload(
                        &pool,
                        &reserved,
                        &chain.identities,
                        &mut RestoreUploadBudget::chunks(0)
                    )
                    .is_none()
                );
                assert_eq!(
                    job.stats().uploaded_blocks,
                    1,
                    "a spent cap uploads nothing"
                );
                let mut landed = None;
                for poll in 0..3 {
                    landed = job.poll_upload(
                        &pool,
                        &reserved,
                        &chain.identities,
                        &mut RestoreUploadBudget::chunks(1),
                    );
                    assert_eq!(landed.is_some(), poll == 2);
                    assert_eq!(job.stats().uploaded_blocks, poll + 2);
                }
                landed.unwrap()
            } else {
                let batch = job
                    .poll_upload(
                        &pool,
                        &reserved,
                        &chain.identities,
                        &mut RestoreUploadBudget::chunks(usize::MAX),
                    )
                    .expect("every ready chunk lands in one poll");
                assert_eq!(job.stats().chunks, 4);
                assert_eq!(job.stats().polls, 1);
                batch
            };
            let commit = manager
                .commit_restore_batch(
                    &pool,
                    &allocator,
                    batch,
                    reserved,
                    &chain.identities,
                    job.elapsed(),
                )
                .expect("the chain commits");
            assert_eq!(commit.adopted, 0);
            assert_chain_bytes(&pool, &commit.blocks, &chain);
            let mut guard = allocator.lock().unwrap();
            for block in commit.blocks {
                guard.free(block);
            }
        }
        drop(manager);
        let _ = fs::remove_dir_all(&chain.root);
    }

    /// A pool grow between two uploads keeps the first chunk's bytes, so
    /// the restore lands whole.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_restore_that_crosses_a_pool_grow_lands_whole() {
        use crate::metal::MetalDtype;

        let Some(chain) = persisted_chain("upload-grow", 4) else {
            return;
        };
        let manager = ColdCacheManager::open_at(chain.root.clone(), GIB, 0, 4).unwrap();
        let pool = LayerKVPool::new(chain.config.clone(), 4, 8, MetalDtype::BFloat16).unwrap();
        let allocator = Mutex::new(BlockAllocator::new(4, 8, 8));
        let reserved = allocator.lock().unwrap().reserve(4, 0).unwrap();
        let mut job = manager
            .begin_restore_batch_with_chunk_bytes(&pool, chain.keys.clone(), fingerprint(), 1)
            .unwrap();
        wait_for_reader(&job, 4);
        assert!(
            job.poll_upload(
                &pool,
                &reserved,
                &chain.identities,
                &mut RestoreUploadBudget::chunks(1)
            )
            .is_none()
        );
        let generation = pool.generation();
        assert!(pool.grow_to(8).unwrap(), "the pool grows");
        assert_eq!(allocator.lock().unwrap().grow_by(4), 4);
        assert_ne!(pool.generation(), generation);
        let batch = job
            .poll_upload(
                &pool,
                &reserved,
                &chain.identities,
                &mut RestoreUploadBudget::per_pass(),
            )
            .expect("the rest uploads after the grow");
        let commit = manager
            .commit_restore_batch(
                &pool,
                &allocator,
                batch,
                reserved,
                &chain.identities,
                job.elapsed(),
            )
            .expect("a restore across a grow commits");
        assert_chain_bytes(&pool, &commit.blocks, &chain);
        let (hits, cached) =
            allocator
                .lock()
                .unwrap()
                .find_longest_cache_hit(&chain.tokens, 8, &[], 0);
        assert_eq!(cached, 32, "the whole chain is hot");
        let mut guard = allocator.lock().unwrap();
        for block in commit.blocks.into_iter().chain(hits) {
            guard.free(block);
        }
        drop(guard);
        drop(manager);
        let _ = fs::remove_dir_all(&chain.root);
    }

    /// Commit adoption through the tier: a peer published the chain's first
    /// block while the read ran; the batch lands with the peer's block in
    /// that position and its own duplicate freed.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_restore_commit_adopts_a_block_a_peer_published() {
        use crate::metal::MetalDtype;

        let Some(chain) = persisted_chain("upload-adopt", 2) else {
            return;
        };
        let manager = ColdCacheManager::open_at(chain.root.clone(), GIB, 0, 4).unwrap();
        let pool = LayerKVPool::new(chain.config.clone(), 4, 4, MetalDtype::BFloat16).unwrap();
        let allocator = Mutex::new(BlockAllocator::new(4, 4, 8));
        let reserved = allocator.lock().unwrap().reserve(2, 0).unwrap();
        let mut job = manager
            .begin_restore_batch(&pool, chain.keys.clone(), fingerprint())
            .unwrap();
        let peer = allocator.lock().unwrap().allocate().unwrap();
        pool.write_blocks_from_host(
            0,
            &[peer.block_id],
            &chain.patterns[0].0,
            &chain.patterns[0].1,
        )
        .unwrap();
        assert_eq!(
            allocator
                .lock()
                .unwrap()
                .cache_full_blocks(&chain.tokens[..8], std::slice::from_ref(&peer), 8, &[], 0)
                .unwrap(),
            1
        );
        let batch = (0..400)
            .find_map(|_| {
                let batch = job.poll_upload(
                    &pool,
                    &reserved,
                    &chain.identities,
                    &mut RestoreUploadBudget::per_pass(),
                );
                if batch.is_none() {
                    std::thread::sleep(Duration::from_millis(5));
                }
                batch
            })
            .expect("the read finishes");
        let free_before = allocator.lock().unwrap().num_free_blocks();
        let commit = manager
            .commit_restore_batch(
                &pool,
                &allocator,
                batch,
                reserved,
                &chain.identities,
                job.elapsed(),
            )
            .expect("a block a peer published with the same identity is adopted");
        assert_eq!(commit.adopted, 1);
        assert_eq!(commit.blocks[0].block_id, peer.block_id);
        assert_eq!(
            allocator.lock().unwrap().num_free_blocks(),
            free_before + 1,
            "the duplicate went back"
        );
        assert_chain_bytes(&pool, &commit.blocks, &chain);
        let mut guard = allocator.lock().unwrap();
        for block in commit.blocks {
            guard.free(block);
        }
        guard.free(peer);
        drop(guard);
        drop(manager);
        let _ = fs::remove_dir_all(&chain.root);
    }

    /// Production Qwen3 KV geometry (block_size=16, num_kv_heads=8,
    /// head_size=128, bf16) at an arbitrary layer count, so the fixture
    /// exercises the O(num_layers) safetensors header the flat `+4096` bound
    /// underestimated.
    fn deep_block(key: ColdCacheKey, num_layers: u32) -> ColdCacheBlock {
        let block_size = 16u32;
        let num_kv_heads = 8u32;
        let head_size = 128u32;
        let dtype_bytes = 2usize; // bf16
        let side_bytes =
            num_kv_heads as usize * head_size as usize * block_size as usize * dtype_bytes;
        let tokens: Vec<u32> = (0..block_size).collect();
        let layers = (0..num_layers as usize)
            .map(|i| ColdLayerBlock {
                keys: (0..side_bytes).map(|b| ((b + i) % 251) as u8).collect(),
                values: (0..side_bytes)
                    .map(|b| ((b * 3 + i * 7) % 251) as u8)
                    .collect(),
            })
            .collect();
        ColdCacheBlock {
            key,
            fingerprint: fingerprint(),
            tokens,
            layout: ColdCacheLayout {
                block_size,
                num_layers,
                num_kv_heads,
                head_size,
                cache_dtype: "BFloat16".to_string(),
                key_bytes_per_layer: side_bytes,
                value_bytes_per_layer: side_bytes,
            },
            layers,
        }
    }

    #[test]
    fn deep_blocks_persist_and_load_within_geometry_bound() {
        // Regression: the O(num_layers) safetensors header overruns a flat
        // +4096 allowance at real Qwen3 depths, so every persisted block was
        // rejected as corruption on restart. Each depth must round-trip within
        // its own encoded bound (numerically the max_encoded_len_for_pool the
        // matching pool would derive — both use header_overhead with equal
        // payload terms).
        for &num_layers in &[28u32, 32, 64] {
            let root = temp_root(&format!("deep-roundtrip-{num_layers}"));
            let manager = ColdCacheManager::open_at(root.clone(), 8 * GIB, 0, 2).unwrap();
            let key = ColdCacheKey::chain(
                ColdGroup::Kv,
                fingerprint(),
                None,
                &[1, 2, 3, 4],
                &[num_layers as u64],
                0,
                0,
            );
            let original = deep_block(key, num_layers);
            let bound = original.encoded_len();
            assert!(
                encode_block(&original).unwrap().len() as u64 <= bound,
                "L={num_layers}: encoded block must fit within its own geometry bound"
            );
            persist_block(&manager.shared, &original).unwrap();
            assert_eq!(
                manager.load_bounded(key, fingerprint(), bound),
                Some(original),
                "L={num_layers}: a legitimate deep block must load within the bound, not miss"
            );
            drop(manager);
            let _ = fs::remove_dir_all(root);
        }
    }

    #[test]
    fn encoded_len_mirrors_pool_bound_and_upper_bounds_encoder() {
        for &num_layers in &[1u32, 28, 32, 64, 80] {
            let key = ColdCacheKey::chain(
                ColdGroup::Kv,
                fingerprint(),
                None,
                &[1, 2, 3, 4],
                &[num_layers as u64],
                0,
                0,
            );
            let block = deep_block(key, num_layers);
            // encoded_len must equal the geometry-only max_encoded_len_for_pool
            // arithmetic (kv payload + tokens + header_overhead), proving the
            // two bounds stay mirrored without constructing a GPU pool.
            let kv_bytes = crate::profile::bytes_per_block(
                num_layers,
                8,
                128,
                16,
                crate::metal::MetalDtype::BFloat16,
            )
            .unwrap();
            let token_bytes = 16u64 * size_of::<u32>() as u64;
            let pool_bound = kv_bytes + token_bytes + header_overhead(num_layers as u64);
            assert_eq!(
                block.encoded_len(),
                pool_bound,
                "L={num_layers}: encoded_len must mirror max_encoded_len_for_pool arithmetic"
            );
            assert!(
                encode_block(&block).unwrap().len() as u64 <= block.encoded_len(),
                "L={num_layers}: the bound must be a true upper bound on the encoder output"
            );
        }
    }

    #[test]
    fn decode_rejects_forged_huge_num_layers() {
        // A tiny file with correct abi/key/fingerprint but a forged
        // num_layers=u32::MAX and only a `tokens` tensor. Before the guard the
        // decoder ran `Vec::with_capacity(u32::MAX)` (~206 GB) and aborted; the
        // tensor-count check now rejects it. The test returning at all proves
        // no multi-GB allocation happened.
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &[1, 2, 3, 4], &[], 0, 0);
        let fp = fingerprint();
        let token_bytes: Vec<u8> = vec![1, 0, 0, 0]; // one u32
        let view = TensorView::new(Dtype::U8, vec![token_bytes.len()], &token_bytes).unwrap();
        let mut metadata = HashMap::new();
        metadata.insert("abi".to_string(), CACHE_ABI.to_string());
        metadata.insert("key".to_string(), key.to_hex());
        metadata.insert("fingerprint".to_string(), fp.to_hex());
        metadata.insert("checksum".to_string(), "unused".to_string());
        metadata.insert("block_size".to_string(), "1".to_string());
        metadata.insert("num_layers".to_string(), u32::MAX.to_string());
        metadata.insert("num_kv_heads".to_string(), "1".to_string());
        metadata.insert("head_size".to_string(), "1".to_string());
        metadata.insert("cache_dtype".to_string(), "BFloat16".to_string());
        metadata.insert("key_bytes".to_string(), "0".to_string());
        metadata.insert("value_bytes".to_string(), "0".to_string());
        let bytes = serialize(vec![("tokens", view)], Some(metadata)).unwrap();

        assert!(
            decode_block(&bytes, key, fp).is_err(),
            "a forged num_layers must be rejected before allocating layer storage"
        );

        // Delivered through the public load path, the same file must miss and
        // count as a corruption — never abort.
        let root = temp_root("forged-num-layers");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let path = root.join(format!("{}.safetensors", key.to_hex()));
        fs::write(&path, &bytes).unwrap();
        assert!(
            manager.load(key, fp).is_none(),
            "the forged entry must miss, not abort"
        );
        assert_eq!(manager.stats().corruptions, 1);
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    fn state_layout(spans: Vec<u64>) -> ColdStateLayout {
        ColdStateLayout {
            boundary_tokens: 4,
            spans,
            geometry: "gdn 2 3 4 1 2 2\ndraft 1 1 2 8\ncontext 16 q4 64".to_string(),
        }
    }

    fn state_label() -> ColdStateLabel {
        ColdStateLabel {
            tokens: vec![1, 2, 3, 4],
            extra_keys: Vec::new(),
            salt: 7,
            last_used: 42,
            checkpoint: true,
        }
    }

    fn state_key(seed: u32) -> ColdCacheKey {
        ColdCacheKey::chain(
            ColdGroup::DFlash2State,
            fingerprint(),
            None,
            &[seed, 2, 3, 4],
            &[],
            7,
            0,
        )
    }

    fn state_object(key: ColdCacheKey, spans: Vec<u64>) -> ColdStateObject {
        let layout = state_layout(spans);
        let total = layout.payload_bytes().unwrap() as usize;
        ColdStateObject {
            key,
            fingerprint: fingerprint(),
            layout,
            label: state_label(),
            payload: (0..total).map(|i| (i * 7 % 251) as u8).collect(),
        }
    }

    fn landed(rx: &Receiver<Landed>) -> Landed {
        rx.recv_timeout(Duration::from_secs(10))
            .expect("the writer must report the tracked job")
    }

    /// Park the writer inside its next commit until the returned sender is
    /// used (or dropped): installs a one-shot dir-sync gate, pushes a wedge
    /// block, and returns once the writer is inside the gate.
    fn park_writer(manager: &ColdCacheManager) -> mpsc::Sender<()> {
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let (parked_tx, parked_rx) = mpsc::channel::<()>();
        let gate = Mutex::new(Some((release_rx, parked_tx)));
        *manager.shared.dir_sync_override.lock().unwrap() = Some(Box::new(move || {
            let taken = gate.lock().unwrap().take();
            if let Some((release, parked)) = taken {
                let _ = parked.send(());
                let _ = release.recv();
            }
            Ok(())
        }));
        let toks = vec![u32::MAX, u32::MAX - 1, u32::MAX - 2, u32::MAX - 3];
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &toks, &[], 0, 0);
        let mut wedge = block(key);
        wedge.tokens = toks;
        assert!(manager.try_send_block_lane(WriteJob::Block(wedge)).is_ok());
        parked_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("the writer never reached the gate");
        release_tx
    }

    // Splash `~SlotFile` joins its worker before `~CacheDirectory` closes the
    // lock: a close whose drain timed out keeps the guard while the writer is
    // still inside a commit, and lets it go once the writer returned.
    // Mutation LK1 (the guard drops at once) → red.
    #[cfg(unix)]
    #[test]
    fn close_keeps_the_guard_until_the_writer_exits() {
        use std::os::fd::AsRawFd;
        let root = temp_root("close-guard");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let lock_path = root.join("guard.lock");
        let lock = fs::File::create(&lock_path).unwrap();
        assert_eq!(
            unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
            0
        );
        let release = park_writer(&manager);
        manager.hold_until_writer_exits(Box::new(lock));
        assert!(!manager.close(Duration::ZERO), "the writer is parked");
        let probe = fs::File::open(&lock_path).unwrap();
        let free = || unsafe { libc::flock(probe.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0;
        assert!(
            !free(),
            "the guard outlives a close while the writer writes"
        );
        drop(release);
        let deadline = Instant::now() + Duration::from_secs(10);
        while !free() {
            assert!(
                Instant::now() < deadline,
                "the guard goes once the writer exits"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    // K8: a state object costs the quota its file size, payload + header,
    // never the read bound or a padded slot.
    #[test]
    fn state_object_charges_its_payload() {
        let root = temp_root("state-charge");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let key = state_key(1);
        let object = state_object(key, vec![96, 64]);
        let (layout, label) = (object.layout.clone(), object.label.clone());
        let before = manager.total_bytes();
        let (tx, rx) = mpsc::channel();
        manager.enqueue_state(object, MakeRoom::Evict, tx).unwrap();
        assert!(matches!(landed(&rx), Landed::State { ok: true, .. }));

        let file = fs::metadata(root.join(object_file_name(&key, ColdGroup::DFlash2State)))
            .unwrap()
            .len();
        let indexed = manager.shared.index.lock().unwrap().entries[&key].size;
        assert_eq!(indexed, file, "the index charges the file's own size");
        assert_eq!(file, 160 + state_header_len(&layout, &label));
        assert_eq!(state_object_bytes(&layout, &label), file);
        assert_eq!(manager.total_bytes() - before, file);

        let big = ColdStateLayout {
            boundary_tokens: 30_000,
            spans: vec![153_944_064, 5_898_240],
            geometry: layout.geometry.clone(),
        };
        let big_label = ColdStateLabel {
            tokens: (0..30_000).collect(),
            ..label
        };
        assert_eq!(
            state_object_bytes(&big, &big_label),
            159_842_304 + state_header_len(&big, &big_label)
        );
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn state_header_len_matches_state_header_exact() {
        let key = state_key(99);
        let fp = fingerprint();
        let checksum = hex_encode(&[0xab; 32]);
        let cases: Vec<(ColdStateLayout, ColdStateLabel)> = vec![
            // Empty tokens, empty spans, empty geometry, empty extra_keys, zeros.
            (
                ColdStateLayout {
                    boundary_tokens: 0,
                    spans: Vec::new(),
                    geometry: String::new(),
                },
                ColdStateLabel {
                    tokens: Vec::new(),
                    extra_keys: Vec::new(),
                    salt: 0,
                    last_used: 0,
                    checkpoint: false,
                },
            ),
            // Special-character, control-character, and multi-byte UTF-8 geometry,
            // multi-span layout, nested extra_keys with empty middle blocks, u64::MAX edges.
            (
                ColdStateLayout {
                    boundary_tokens: 10,
                    spans: vec![1, 9, 10, 99, 100, 153_944_064, 5_898_240, 16, 32, 64, 128],
                    geometry: "gdn \"quoted\" \\slash\\\n\t\r\x00\x1f日本語🚀".to_string(),
                },
                ColdStateLabel {
                    tokens: (0..10).collect(),
                    extra_keys: vec![vec![], vec![0, u64::MAX], vec![], vec![42]],
                    salt: u64::MAX,
                    last_used: 9_999_999_999,
                    checkpoint: true,
                },
            ),
            // Large 30k-token prompt (typical live Portato context).
            (
                ColdStateLayout {
                    boundary_tokens: 30_000,
                    spans: vec![153_944_064, 5_898_240],
                    geometry: "gdn 2 3 4 1 2 2\ndraft 1 1 2 8\ncontext 16 q4 64".to_string(),
                },
                ColdStateLabel {
                    tokens: (0..30_000).collect(),
                    extra_keys: vec![vec![1, 2], vec![], vec![3]],
                    salt: 12_345_678,
                    last_used: 0,
                    checkpoint: false,
                },
            ),
            // Saturating span offset sum near u64::MAX.
            (
                ColdStateLayout {
                    boundary_tokens: 1,
                    spans: vec![u64::MAX - 5, 100],
                    geometry: "edge".to_string(),
                },
                ColdStateLabel {
                    tokens: vec![u32::MAX],
                    extra_keys: vec![vec![]],
                    salt: 9,
                    last_used: 10,
                    checkpoint: true,
                },
            ),
        ];

        for (idx, (layout, label)) in cases.iter().enumerate() {
            let built = state_header(key, fp, layout, label, &checksum);
            assert_eq!(
                state_header_len(layout, label),
                built.len() as u64,
                "case {idx}: arithmetic state_header_len must match state_header().len() byte-for-byte"
            );
        }

        // Sweep every 8-byte padding residue (0..8) by varying geometry length.
        for pad in 0..8usize {
            let layout = ColdStateLayout {
                boundary_tokens: 4,
                spans: vec![96, 64],
                geometry: "x".repeat(pad),
            };
            for checkpoint in [false, true] {
                let label = ColdStateLabel {
                    tokens: vec![1, 2, 3, 4],
                    extra_keys: vec![vec![7]],
                    salt: 10u64.pow(pad as u32),
                    last_used: 10u64.pow(pad as u32).saturating_sub(1),
                    checkpoint,
                };
                let built = state_header(key, fp, &layout, &label, &checksum);
                assert_eq!(
                    state_header_len(&layout, &label),
                    built.len() as u64,
                    "pad={pad} checkpoint={checkpoint}"
                );
                let bound = state_header_bound(&layout, &label.extra_keys);
                let widest = ColdStateLabel {
                    tokens: vec![u32::MAX; layout.boundary_tokens as usize],
                    extra_keys: label.extra_keys.clone(),
                    salt: u64::MAX,
                    last_used: u64::MAX,
                    checkpoint: false,
                };
                assert_eq!(
                    bound,
                    state_header(key, fp, &layout, &widest, &checksum).len() as u64,
                    "state_header_bound mismatch for pad={pad}"
                );
            }
        }
    }

    #[test]
    fn persist_state_aligned_chunks_byte_identical_across_sizes() {
        let pair_root = temp_root("state-aligned-pairs");
        fs::create_dir_all(&pair_root).unwrap();
        let align = aligned_io::IO_ALIGN;
        let mut scratch: Option<aligned_io::AlignedIoBuf> = None;

        // Exercise <16 KiB, exact 16 KiB, 16 KiB + odd tail, header > 16 KiB
        // spanning into payload, and >2 MiB multi-chunk with odd tail while
        // reusing `scratch` across writes.
        let pair_cases: &[(usize, usize)] = &[
            (0, 0),
            (512, 160),
            (align, 0),
            (0, align),
            (align - 37, 37),
            (align - 37, align + 123),
            (align + 511, 4096),
            (STATE_ALIGNED_CHUNK_BYTES + 17, 65_539),
            (240_008, STATE_ALIGNED_CHUNK_BYTES + 33_333),
        ];
        for (idx, &(first_len, second_len)) in pair_cases.iter().enumerate() {
            let first: Vec<u8> = (0..first_len)
                .map(|i| ((i * 31 + idx) % 251) as u8)
                .collect();
            let second: Vec<u8> = (0..second_len)
                .map(|i| ((i * 17 + idx + 7) % 241) as u8)
                .collect();
            let path = pair_root.join(format!("pair-{idx}.bin"));
            {
                let mut file = File::create(&path).unwrap();
                write_pair_aligned_chunks_with_buf(&mut file, &first, &second, &mut scratch)
                    .unwrap();
            }
            let on_disk = fs::read(&path).unwrap();
            let mut expected = Vec::with_capacity(first_len + second_len);
            expected.extend_from_slice(&first);
            expected.extend_from_slice(&second);
            assert_eq!(
                on_disk.len(),
                expected.len(),
                "pair case {idx}: exact st_size"
            );
            assert_eq!(
                on_disk, expected,
                "pair case {idx}: exact byte-for-byte parity"
            );
        }
        let _ = fs::remove_dir_all(pair_root);

        // Full writer-thread round-trip with >16 KiB header + >64 KiB payload.
        let root = temp_root("state-aligned-io");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let key = state_key(123);
        let tokens: Vec<u32> = (0..3_000).collect(); // 24 KB tokens_hex -> >24 KiB header
        let layout = ColdStateLayout {
            boundary_tokens: tokens.len() as u32,
            spans: vec![48_000, 19_123],
            geometry: "gdn 2 3 4 1 2 2\ndraft 1 1 2 8".to_string(),
        };
        let label = ColdStateLabel {
            tokens,
            extra_keys: vec![vec![11, 22], vec![], vec![33]],
            salt: 77,
            last_used: 99,
            checkpoint: false,
        };
        let payload: Vec<u8> = (0..67_123).map(|i| ((i * 13 + 3) % 251) as u8).collect();
        let expected_header = {
            let mut hasher = state_checksum_prefix(&layout, &label);
            hasher.update(&payload);
            let checksum = hex_encode(&hasher.finalize());
            state_header(key, fingerprint(), &layout, &label, &checksum)
        };
        let object = ColdStateObject {
            key,
            fingerprint: fingerprint(),
            layout: layout.clone(),
            label: label.clone(),
            payload: payload.clone(),
        };
        let (tx, rx) = mpsc::channel();
        manager.enqueue_state(object, MakeRoom::Evict, tx).unwrap();
        assert!(matches!(landed(&rx), Landed::State { ok: true, .. }));

        let disk_bytes =
            fs::read(root.join(object_file_name(&key, ColdGroup::DFlash2State))).unwrap();
        assert_eq!(disk_bytes.len() as u64, state_object_bytes(&layout, &label));
        assert_eq!(
            &disk_bytes[..expected_header.len()],
            expected_header.as_slice()
        );
        assert_eq!(&disk_bytes[expected_header.len()..], payload.as_slice());

        let mut loaded = vec![0u8; payload.len()];
        assert_eq!(
            manager.load_state(key, fingerprint(), &layout, &label.extra_keys, &mut loaded),
            Some(label)
        );
        assert_eq!(loaded, payload);

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    // Splash `QwenStateStorage::adopt`: a payload of other spans or another
    // geometry is refused, and the object stays.
    #[test]
    fn state_read_refuses_another_payload() {
        let root = temp_root("state-payload");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let key = state_key(2);
        let object = state_object(key, vec![96, 64]);
        let (layout, label, payload) = (
            object.layout.clone(),
            object.label.clone(),
            object.payload.clone(),
        );
        let (tx, rx) = mpsc::channel();
        manager.enqueue_state(object, MakeRoom::Evict, tx).unwrap();
        assert!(matches!(landed(&rx), Landed::State { ok: true, .. }));

        let mut into = vec![0u8; 160];
        assert_eq!(
            manager.load_state(key, fingerprint(), &layout, &[], &mut into),
            Some(label.clone())
        );
        assert_eq!(into, payload);
        assert_eq!(
            manager.state_label(key, fingerprint()),
            Some((layout.clone(), label))
        );
        assert_eq!(manager.keys_in(ColdGroup::DFlash2State), vec![key]);

        let misses = manager.stats().misses;
        let wider = state_layout(vec![96, 65]);
        let mut wider_into = vec![0u8; 161];
        assert_eq!(
            manager.load_state(key, fingerprint(), &wider, &[], &mut wider_into),
            None
        );
        assert_eq!(manager.stats().misses, misses + 1);
        let other = ColdStateLayout {
            geometry: "gdn 2 3 4 1 2 2 bf16".to_string(),
            ..layout.clone()
        };
        assert_eq!(
            manager.load_state(key, fingerprint(), &other, &[], &mut into),
            None
        );
        assert_eq!(manager.stats().misses, misses + 2);
        assert_eq!(manager.stats().corruptions, 0);
        assert!(manager.contains_in(&key, ColdGroup::DFlash2State));
        assert!(
            root.join(object_file_name(&key, ColdGroup::DFlash2State))
                .exists()
        );
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    // A state's label carries its blocks' image keys (Splash `KvBlockLabel`
    // keeps a block's identity): they come back with the header, a read
    // expecting other keys is a miss that leaves the object, and an object
    // whose label layout is not this build's is rejected, not read as one.
    // Mutation LF1 (the reader skips the label format) → red.
    #[test]
    fn state_label_carries_image_keys_and_rejects_another_format() {
        let root = temp_root("state-image-keys");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let key = state_key(3);
        let mut object = state_object(key, vec![96, 64]);
        object.label.extra_keys = vec![Vec::new(), vec![5, u64::MAX]];
        let (layout, label, payload) = (
            object.layout.clone(),
            object.label.clone(),
            object.payload.clone(),
        );
        let (tx, rx) = mpsc::channel();
        manager.enqueue_state(object, MakeRoom::Evict, tx).unwrap();
        assert!(matches!(landed(&rx), Landed::State { ok: true, .. }));
        assert_eq!(
            manager.state_label(key, fingerprint()),
            Some((layout.clone(), label.clone()))
        );
        let mut into = vec![0u8; 160];
        let keys = label.extra_keys.clone();
        assert_eq!(
            manager.load_state(key, fingerprint(), &layout, &keys, &mut into),
            Some(label.clone())
        );
        assert_eq!(into, payload);
        assert_eq!(
            manager.load_state(key, fingerprint(), &layout, &[vec![5]], &mut into),
            None,
            "another image's keys do not read this state"
        );
        assert!(manager.contains_in(&key, ColdGroup::DFlash2State));
        assert_eq!(manager.stats().corruptions, 0);

        let path = root.join(object_file_name(&key, ColdGroup::DFlash2State));
        let mut bytes = fs::read(&path).unwrap();
        let field = b"\"label_format\":\"2\"";
        let at = bytes
            .windows(field.len())
            .position(|window| window == field)
            .expect("the header names its label format");
        bytes[at + field.len() - 2] = b'1';
        fs::write(&path, &bytes).unwrap();
        assert_eq!(manager.state_label(key, fingerprint()), None);
        assert_eq!(manager.stats().corruptions, 1, "an older label is rejected");
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    // The state lane goes ahead of queued blocks; the staging buffer always
    // comes back; one state at a time; a closed tier refuses as gone; a full
    // block queue costs no blit; a `Refuse` write evicts nothing.
    #[test]
    fn state_lane_goes_before_queued_blocks() {
        let root = temp_root("state-lane");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 8).unwrap();
        let wakes = Arc::new(AtomicU64::new(0));
        let counted = Arc::clone(&wakes);
        manager.set_landing_wake(Some(Arc::new(move || {
            counted.fetch_add(1, Ordering::Relaxed);
        })));

        let release = park_writer(&manager);
        let mut queued = Vec::new();
        for i in 0..8u32 {
            let toks = vec![i, i + 100, i + 200, i + 300];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            assert!(manager.enqueue(candidate).unwrap());
            queued.push(key);
        }
        let state = state_object(state_key(3), vec![96, 64]);
        let state_key_3 = state.key;
        let capacity = state.payload.capacity();
        let (tx, rx) = mpsc::channel();
        manager
            .enqueue_state(state, MakeRoom::Evict, tx.clone())
            .unwrap();
        let busy = manager.enqueue_state(
            state_object(state_key(4), vec![96, 64]),
            MakeRoom::Evict,
            tx.clone(),
        );
        assert!(
            matches!(busy, Err(EnqueueRefused::Busy(ref object)) if object.key == state_key(4))
        );
        drop(release);
        match landed(&rx) {
            Landed::State { key, ok, payload } => {
                assert_eq!(key, state_key_3);
                assert!(ok);
                assert_eq!(
                    payload.capacity(),
                    capacity,
                    "the staging buffer comes back"
                );
            }
            other => panic!("expected the state landing, got {other:?}"),
        }
        assert!(manager.drain(Duration::from_secs(10)));
        let log = manager.shared.commit_log.lock().unwrap().clone();
        let at = |key: &ColdCacheKey| log.iter().position(|k| k == key).unwrap();
        assert!(
            at(&state_key_3) < at(&queued[2]),
            "the state must commit before the third queued block: {log:?}"
        );
        assert!(
            wakes.load(Ordering::Relaxed) >= 1,
            "a landing wakes the model"
        );

        // A failed persist hands the payload back and leaves no object.
        let blocked = state_object(state_key(5), vec![96, 64]);
        let blocked_key = blocked.key;
        fs::create_dir(root.join(object_file_name(&blocked_key, ColdGroup::DFlash2State))).unwrap();
        manager
            .enqueue_state(blocked, MakeRoom::Evict, tx.clone())
            .unwrap();
        match landed(&rx) {
            Landed::State { key, ok, payload } => {
                assert_eq!(key, blocked_key);
                assert!(!ok);
                assert_eq!(payload.len(), 160);
            }
            other => panic!("expected the failed state landing, got {other:?}"),
        }
        assert!(!manager.contains_in(&blocked_key, ColdGroup::DFlash2State));

        // A full block queue at a past deadline reads no block.
        #[cfg(target_os = "macos")]
        refused_tracked_writes();

        assert!(
            !manager.close(Duration::from_secs(10)),
            "the failed state write is inside the closing drain's window"
        );
        let gone = manager.enqueue_state(
            state_object(state_key(6), vec![96, 64]),
            MakeRoom::Evict,
            tx,
        );
        assert!(matches!(gone, Err(EnqueueRefused::Gone(_))));
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "macos")]
    fn refused_tracked_writes() {
        use crate::PagedAttentionConfig;
        use crate::metal::MetalDtype;

        let config = PagedAttentionConfig {
            block_size: 8,
            gpu_memory_mb: 256,
            head_size: 64,
            num_kv_heads: 1,
            num_layers: 1,
            max_seq_len: Some(32),
            max_batch_size: Some(1),
        };
        let pool = match LayerKVPool::new_private_for_test(config, 2, 2, MetalDtype::BFloat16) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping the tracked-block half: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let allocator = Mutex::new(BlockAllocator::new(2, 2, 8));
        let source = allocator.lock().unwrap().allocate().unwrap();
        let tokens = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &tokens, &[], 0, 0);

        let full_root = temp_root("state-lane-full");
        let full = ColdCacheManager::open_at(full_root.clone(), GIB, 0, 2).unwrap();
        let release = park_writer(&full);
        saturate(&full, 2);
        let reads = full.shared.capture_reads.load(Ordering::Relaxed);
        let (tx, rx) = mpsc::channel();
        let accepted = full
            .capture_and_enqueue_tracked(
                &pool,
                &source,
                key,
                fingerprint(),
                &tokens,
                Instant::now(),
                MakeRoom::Evict,
                tx.clone(),
            )
            .unwrap();
        assert!(!accepted);
        assert_eq!(
            full.shared.capture_reads.load(Ordering::Relaxed),
            reads,
            "a refused tracked write must not read the block"
        );
        drop(release);
        assert!(full.drain(Duration::from_secs(10)));
        drop(full);
        let _ = fs::remove_dir_all(full_root);

        // A `Refuse` write over the quota fails and evicts nothing.
        let tight_root = temp_root("state-lane-tight");
        let filler = state_object(state_key(7), vec![64 << 10]);
        let filler_key = filler.key;
        let filler_bytes = state_object_bytes(&filler.layout, &filler.label);
        let tight = ColdCacheManager::open_at(tight_root.clone(), filler_bytes, 0, 2).unwrap();
        tight
            .enqueue_state(filler, MakeRoom::Evict, tx.clone())
            .unwrap();
        assert!(matches!(landed(&rx), Landed::State { ok: true, .. }));
        assert!(
            tight
                .capture_and_enqueue_tracked(
                    &pool,
                    &source,
                    key,
                    fingerprint(),
                    &tokens,
                    Instant::now() + Duration::from_secs(10),
                    MakeRoom::Refuse,
                    tx,
                )
                .unwrap()
        );
        match landed(&rx) {
            Landed::Block {
                key: landed_key,
                ok,
            } => {
                assert_eq!(landed_key, key);
                assert!(!ok);
            }
            other => panic!("expected the block landing, got {other:?}"),
        }
        assert_eq!(tight.stats().evictions, 0);
        assert!(tight.contains_in(&filler_key, ColdGroup::DFlash2State));
        assert!(!tight.contains(&key));
        drop(tight);
        let _ = fs::remove_dir_all(tight_root);
        allocator.lock().unwrap().free(source);
    }

    // Overwriting an existing state blob of the same size at full quota must
    // charge 0 net quota bytes, evict neither the old blob nor its KV chain,
    // and leave the old blob intact if a replacement write fails.
    #[test]
    fn overwrite_existing_state_at_full_quota_evicts_nothing_and_preserves_old_on_failure() {
        let root = temp_root("overwrite-state-full-quota");
        let fp = fingerprint();
        let state_k = state_key(41);
        let kv_tokens = vec![10, 20, 30, 40];
        let kv_k = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &kv_tokens, &[], 0, 0);

        let mut kv_blk = block(kv_k);
        kv_blk.tokens = kv_tokens;
        let kv_bytes = encode_block(&kv_blk).unwrap().len() as u64;

        let mut old_state = state_object(state_k, vec![96, 64]);
        old_state.payload.fill(0x11);
        let state_layout = old_state.layout.clone();
        let old_payload = old_state.payload.clone();
        let state_bytes = state_object_bytes(&old_state.layout, &old_state.label);

        // Set quota to the exact sum of the KV block + state blob (zero spare quota).
        let exact_quota = kv_bytes + state_bytes;
        let manager = ColdCacheManager::open_at(root.clone(), exact_quota, 0, 4).unwrap();
        let (tx, rx) = mpsc::channel();

        persist_block(&manager.shared, &kv_blk).unwrap();
        manager
            .enqueue_state(old_state, MakeRoom::Evict, tx.clone())
            .unwrap();
        assert!(matches!(landed(&rx), Landed::State { ok: true, .. }));
        assert_eq!(manager.total_bytes(), exact_quota);
        assert_eq!(manager.stats().evictions, 0);

        // 1. Overwrite `state_k` with same-size upgraded payload under BOTH
        //    `MakeRoom::Evict` and `MakeRoom::Refuse`: zero evictions, KV block
        //    stays intact, and new payload lands atomically.
        for (room, fill) in [(MakeRoom::Evict, 0x22u8), (MakeRoom::Refuse, 0x33u8)] {
            let mut upgraded = state_object(state_k, vec![96, 64]);
            upgraded.payload.fill(fill);
            let expected_payload = upgraded.payload.clone();
            manager.enqueue_state(upgraded, room, tx.clone()).unwrap();
            assert!(
                matches!(landed(&rx), Landed::State { key, ok: true, .. } if key == state_k),
                "same-size overwrite under {room:?} must succeed at exact full quota"
            );
            assert_eq!(
                manager.stats().evictions,
                0,
                "same-size overwrite under {room:?} must evict zero entries"
            );
            assert!(
                manager.contains_in(&kv_k, ColdGroup::Kv),
                "KV chain block must remain intact after state overwrite"
            );
            assert!(manager.contains_in(&state_k, ColdGroup::DFlash2State));
            assert_eq!(manager.total_bytes(), exact_quota);
            let mut loaded = vec![0u8; 160];
            assert!(
                manager
                    .load_state(state_k, fp, &state_layout, &[], &mut loaded)
                    .is_some()
            );
            assert_eq!(loaded, expected_payload);
        }

        // 2. If an overwrite write fails mid-flight (e.g., payload length mismatch
        //    inside `persist_with`), neither `state_k` nor `kv_k` is evicted and
        //    the previous committed blob (0x33) remains completely intact!
        let fail_res = persist_with(
            &manager.shared,
            state_k,
            ColdGroup::DFlash2State,
            state_bytes,
            MakeRoom::Evict,
            |_file| Err(std::io::Error::other("injected overwrite write failure")),
        );
        assert!(fail_res.is_err(), "injected write failure must return Err");
        assert_eq!(
            manager.stats().evictions,
            0,
            "failed overwrite must not have evicted state_k or kv_k"
        );
        assert!(manager.contains_in(&kv_k, ColdGroup::Kv));
        assert!(manager.contains_in(&state_k, ColdGroup::DFlash2State));
        assert_eq!(manager.total_bytes(), exact_quota);
        let mut preserved = vec![0u8; 160];
        assert!(
            manager
                .load_state(state_k, fp, &state_layout, &[], &mut preserved)
                .is_some()
        );
        assert_eq!(
            preserved,
            vec![0x33u8; old_payload.len()],
            "old committed blob must stay intact after failed overwrite"
        );

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    // Off-thread `enqueue_state_relabel`:
    // 1. While the writer is paused, the old SSD file stays readable with its
    //    original label and payload, and a second state job returns `Busy`.
    // 2. Unpausing atomically commits the updated label without evicting
    //    anything, preserving payload bytes and updating quota accounting.
    // 3. Under `MakeRoom::Refuse` (quota full or insufficient free space above
    //    reserve), the old file remains readable throughout pause AND after
    //    refusal, `evictions == 0`, and `takes_tracked_writes()` stays true.
    // 4. A corrupt source file fails only the relabel, prunes the corrupt
    //    entry, and does not poison `takes_tracked_writes()`.
    #[test]
    fn enqueue_state_relabel_off_thread_atomic_and_preserves_old_on_refusal() {
        let root = temp_root("state-relabel-off-thread");
        let fp = fingerprint();
        let key = state_key(52);
        let mut original = state_object(key, vec![300_000, 12_345]);
        original.label.checkpoint = true;
        original.label.last_used = 10;
        let layout = original.layout.clone();
        let old_label = original.label.clone();
        let expected_payload = original.payload.clone();
        let payload_len = expected_payload.len();

        let promoted_label = ColdStateLabel {
            checkpoint: false,
            last_used: 99,
            ..old_label.clone()
        };
        let old_bytes = state_object_bytes(&layout, &old_label);
        let promoted_bytes = state_object_bytes(&layout, &promoted_label);
        let reserve = 4096u64;
        // Generous quota for Part 1 & 2, exact quota tested in Part 3.
        let manager =
            ColdCacheManager::open_at(root.clone(), promoted_bytes + 64 * 1024, reserve, 4)
                .unwrap();

        let (tx, rx) = mpsc::channel();
        manager
            .enqueue_state(original, MakeRoom::Evict, tx)
            .unwrap();
        assert!(matches!(landed(&rx), Landed::State { ok: true, .. }));
        assert_eq!(manager.total_bytes(), old_bytes);
        assert_eq!(
            manager.state_label(key, fp),
            Some((layout.clone(), old_label.clone()))
        );

        let (rtx, rrx) = mpsc::channel();

        // 1. Refusal while writer paused -> unpaused (`MakeRoom::Refuse` via low free space):
        //    old copy stays readable BOTH while paused AND after refusal.
        let pause = manager.pause_writer_for_test().unwrap();
        manager.set_space_override_for_test(Some(Box::new(move || Ok((1 << 30, reserve)))));
        let relabel_req = ColdStateRelabel {
            key,
            fingerprint: fp,
            layout: layout.clone(),
            label: promoted_label.clone(),
        };
        manager
            .enqueue_state_relabel(relabel_req.clone(), MakeRoom::Refuse, rtx.clone())
            .unwrap();

        // Second enqueue on the busy state lane returns `Busy`.
        assert!(matches!(
            manager.enqueue_state_relabel(relabel_req.clone(), MakeRoom::Refuse, rtx.clone()),
            Err(EnqueueRefused::Busy(_))
        ));

        // While paused, old copy is completely readable with original checkpoint=true label.
        let mut buf = vec![0u8; payload_len];
        assert_eq!(
            manager.load_state(key, fp, &layout, &[], &mut buf),
            Some(old_label.clone())
        );
        assert_eq!(buf, expected_payload);
        assert!(rrx.try_recv().is_err());

        drop(pause);
        let refused = rrx
            .recv_timeout(Duration::from_secs(10))
            .expect("relabel refusal landing");
        assert_eq!(
            refused,
            StateRelabelLanded {
                key,
                ok: false,
                bytes: 0,
                preserved: true,
                replaced: false,
                committed_identity: None,
            }
        );
        assert_eq!(manager.stats().evictions, 0);
        assert!(
            manager.takes_tracked_writes(),
            "space refusal on relabel must not stop tracked writes"
        );
        assert_eq!(
            manager.state_label(key, fp),
            Some((layout.clone(), old_label.clone())),
            "refused relabel must leave original label untouched on disk"
        );
        buf.fill(0);
        assert_eq!(
            manager.load_state(key, fp, &layout, &[], &mut buf),
            Some(old_label.clone())
        );
        assert_eq!(buf, expected_payload);

        // 2. Restore space, pause writer again, enqueue relabel: readable while paused, then
        //    atomically commits `checkpoint: false` after unpause.
        manager.set_space_override_for_test(None);
        let pause = manager.pause_writer_for_test().unwrap();
        manager
            .enqueue_state_relabel(relabel_req.clone(), MakeRoom::Refuse, rtx.clone())
            .unwrap();
        buf.fill(0);
        assert_eq!(
            manager.load_state(key, fp, &layout, &[], &mut buf),
            Some(old_label.clone()),
            "old copy must remain readable while relabel is queued behind paused writer"
        );
        assert_eq!(buf, expected_payload);

        drop(pause);
        let ok_landed = rrx
            .recv_timeout(Duration::from_secs(10))
            .expect("relabel success landing");
        let expected_id = manager.file_identity_for_test(&key, ColdGroup::DFlash2State);
        #[cfg(any(unix, windows))]
        assert!(expected_id.is_some());
        assert_eq!(
            ok_landed,
            StateRelabelLanded {
                key,
                ok: true,
                bytes: promoted_bytes,
                preserved: true,
                replaced: false,
                committed_identity: expected_id,
            }
        );
        assert_eq!(manager.stats().evictions, 0);
        assert_eq!(manager.total_bytes(), promoted_bytes);
        assert_eq!(
            manager.state_label(key, fp),
            Some((layout.clone(), promoted_label.clone()))
        );
        buf.fill(0);
        assert_eq!(
            manager.load_state(key, fp, &layout, &[], &mut buf),
            Some(promoted_label.clone())
        );
        assert_eq!(buf, expected_payload);

        // 3. Quota-full refusal under `MakeRoom::Refuse` (when a relabel with a longer label
        //    exceeds the exact quota): refuses cleanly, evicts nothing, preserves old copy.
        let tight_root = temp_root("state-relabel-tight-quota");
        let tight_key = state_key(53);
        let mut tight_obj = state_object(tight_key, vec![96, 64]);
        tight_obj.label.checkpoint = true;
        tight_obj.label.last_used = 1;
        let tight_layout = tight_obj.layout.clone();
        let tight_old_label = tight_obj.label.clone();
        let tight_payload = tight_obj.payload.clone();
        let tight_old_bytes = state_object_bytes(&tight_layout, &tight_old_label);
        let tight_longer_label = ColdStateLabel {
            checkpoint: false,
            last_used: u64::MAX,
            ..tight_old_label.clone()
        };
        let tight_new_bytes = state_object_bytes(&tight_layout, &tight_longer_label);
        assert!(
            tight_new_bytes > tight_old_bytes,
            "longer label must cross an 8-byte header padding boundary"
        );
        let tight = ColdCacheManager::open_at(tight_root.clone(), tight_old_bytes, 0, 4).unwrap();
        let (ttx, trx) = mpsc::channel();
        tight
            .enqueue_state(tight_obj, MakeRoom::Evict, ttx)
            .unwrap();
        assert!(matches!(landed(&trx), Landed::State { ok: true, .. }));
        let (trtx, trrx) = mpsc::channel();
        tight
            .enqueue_state_relabel(
                ColdStateRelabel {
                    key: tight_key,
                    fingerprint: fp,
                    layout: tight_layout.clone(),
                    label: tight_longer_label,
                },
                MakeRoom::Refuse,
                trtx,
            )
            .unwrap();
        let tight_res = trrx
            .recv_timeout(Duration::from_secs(10))
            .expect("tight quota refusal");
        assert_eq!(
            tight_res,
            StateRelabelLanded {
                key: tight_key,
                ok: false,
                bytes: 0,
                preserved: true,
                replaced: false,
                committed_identity: None,
            }
        );
        assert_eq!(tight.stats().evictions, 0);
        assert!(tight.takes_tracked_writes());
        let mut tight_buf = vec![0u8; tight_payload.len()];
        assert_eq!(
            tight.load_state(tight_key, fp, &tight_layout, &[], &mut tight_buf),
            Some(tight_old_label)
        );
        assert_eq!(tight_buf, tight_payload);
        drop(tight);
        let _ = fs::remove_dir_all(tight_root);

        // 4. Corrupt payload on disk: relabel fails cleanly, prunes corrupt entry, and leaves
        //    `takes_tracked_writes()` healthy.
        let path = root.join(object_file_name(&key, ColdGroup::DFlash2State));
        let mut raw = fs::read(&path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xff;
        fs::write(&path, &raw).unwrap();
        manager
            .enqueue_state_relabel(relabel_req, MakeRoom::Refuse, rtx)
            .unwrap();
        let corrupt_res = rrx
            .recv_timeout(Duration::from_secs(10))
            .expect("corrupt relabel landing");
        assert_eq!(
            corrupt_res,
            StateRelabelLanded {
                key,
                ok: false,
                bytes: 0,
                preserved: false,
                replaced: false,
                committed_identity: None,
            }
        );
        assert_eq!(manager.stats().corruptions, 1);
        assert!(!manager.contains_in(&key, ColdGroup::DFlash2State));
        assert!(
            manager.takes_tracked_writes(),
            "corrupt source on relabel must not poison tracked writes"
        );

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn enqueue_state_relabel_preserves_file_on_transient_source_io_errors() {
        let root = temp_root("state-relabel-transient-source-io");
        let fp = fingerprint();
        let key = state_key(54);
        // Multi-chunk payload (> 256 KiB) so payload read loops across multiple chunks.
        let mut original = state_object(key, vec![300_000, 12_345]);
        original.label.checkpoint = true;
        original.label.last_used = 10;
        let layout = original.layout.clone();
        let old_label = original.label.clone();
        let expected_payload = original.payload.clone();
        let payload_len = expected_payload.len();

        let promoted_label = ColdStateLabel {
            checkpoint: false,
            last_used: 99,
            ..old_label.clone()
        };
        let old_bytes = state_object_bytes(&layout, &old_label);
        let promoted_bytes = state_object_bytes(&layout, &promoted_label);
        let manager =
            ColdCacheManager::open_at(root.clone(), promoted_bytes + 64 * 1024, 0, 4).unwrap();

        let (tx, rx) = mpsc::channel();
        manager
            .enqueue_state(original, MakeRoom::Evict, tx)
            .unwrap();
        assert!(matches!(landed(&rx), Landed::State { ok: true, .. }));
        assert_eq!(manager.total_bytes(), old_bytes);
        let object_path = root.join(object_file_name(&key, ColdGroup::DFlash2State));

        let relabel_req = ColdStateRelabel {
            key,
            fingerprint: fp,
            layout: layout.clone(),
            label: promoted_label.clone(),
        };
        let (rtx, rrx) = mpsc::channel();
        let mut buf = vec![0u8; payload_len];

        // Inject one-shot transient OS I/O errors at every source open/read stage:
        // open, header prefix (call 1), header JSON (call 2), payload chunk 1 (call 1),
        // payload chunk 2 (call 2), and tail EOF check (call 1).
        let cases = [
            ("open", RelabelSourceFaultStage::Open, 1usize),
            ("header prefix", RelabelSourceFaultStage::Header, 1usize),
            ("header json", RelabelSourceFaultStage::Header, 2usize),
            ("payload chunk 1", RelabelSourceFaultStage::Payload, 1usize),
            ("payload chunk 2", RelabelSourceFaultStage::Payload, 2usize),
            ("tail eof check", RelabelSourceFaultStage::Tail, 1usize),
        ];
        for (case_name, target_stage, fail_on_call) in cases {
            let mut seen = 0usize;
            let mut fired = false;
            *manager.shared.relabel_source_fault_hook.lock().unwrap() = Some(Box::new(move |s| {
                if s == target_stage && !fired {
                    seen += 1;
                    if seen == fail_on_call {
                        fired = true;
                        return Err(std::io::Error::other(format!(
                            "injected transient EIO at {case_name}"
                        )));
                    }
                }
                Ok(())
            }));

            manager
                .enqueue_state_relabel(relabel_req.clone(), MakeRoom::Refuse, rtx.clone())
                .unwrap();
            let res = rrx
                .recv_timeout(Duration::from_secs(10))
                .expect("transient fault relabel landing");
            *manager.shared.relabel_source_fault_hook.lock().unwrap() = None;

            assert_eq!(
                res,
                StateRelabelLanded {
                    key,
                    ok: false,
                    bytes: 0,
                    preserved: true,
                    replaced: false,
                    committed_identity: None,
                },
                "{case_name}: transient I/O error must fail only this relabel"
            );
            assert_eq!(
                manager.stats().corruptions,
                0,
                "{case_name}: transient I/O error must not increment corruptions"
            );
            assert!(
                manager.takes_tracked_writes(),
                "{case_name}: transient I/O error must not poison tracked_failed"
            );
            assert!(
                manager.contains_in(&key, ColdGroup::DFlash2State),
                "{case_name}: transient I/O error must keep index entry"
            );
            assert!(
                object_path.exists(),
                "{case_name}: transient I/O error must not unlink the SSD file"
            );
            assert_eq!(
                manager.total_bytes(),
                old_bytes,
                "{case_name}: quota accounting must remain unchanged"
            );
            let leftover_tmps: Vec<_> = fs::read_dir(&root)
                .unwrap()
                .filter_map(|e| e.ok())
                .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
                .collect();
            assert!(
                leftover_tmps.is_empty(),
                "{case_name}: failed relabel must clean up any temp file"
            );
            assert_eq!(
                manager.state_label(key, fp),
                Some((layout.clone(), old_label.clone())),
                "{case_name}: original header label must remain intact"
            );
            buf.fill(0);
            assert_eq!(
                manager.load_state(key, fp, &layout, &[], &mut buf),
                Some(old_label.clone()),
                "{case_name}: original state must remain immediately loadable"
            );
            assert_eq!(buf, expected_payload);
        }

        // Follow-up relabel without faults succeeds cleanly and commits `checkpoint: false`.
        manager
            .enqueue_state_relabel(relabel_req.clone(), MakeRoom::Refuse, rtx.clone())
            .unwrap();
        let landed_ok = rrx
            .recv_timeout(Duration::from_secs(10))
            .expect("follow-up relabel landing");
        assert_eq!(
            landed_ok,
            StateRelabelLanded {
                key,
                ok: true,
                bytes: promoted_bytes,
                preserved: true,
                replaced: false,
                committed_identity: manager.file_identity_for_test(&key, ColdGroup::DFlash2State),
            }
        );
        assert_eq!(manager.stats().corruptions, 0);
        assert!(manager.takes_tracked_writes());
        assert_eq!(
            manager.state_label(key, fp),
            Some((layout.clone(), promoted_label.clone()))
        );
        buf.fill(0);
        assert_eq!(
            manager.load_state(key, fp, &layout, &[], &mut buf),
            Some(promoted_label.clone())
        );
        assert_eq!(buf, expected_payload);

        // One-shot `ErrorKind::Interrupted` on payload AND tail retries transparently and succeeds.
        let mut payload_eintr = true;
        let mut tail_eintr = true;
        *manager.shared.relabel_source_fault_hook.lock().unwrap() = Some(Box::new(move |s| {
            if s == RelabelSourceFaultStage::Payload && payload_eintr {
                payload_eintr = false;
                return Err(std::io::Error::from(std::io::ErrorKind::Interrupted));
            }
            if s == RelabelSourceFaultStage::Tail && tail_eintr {
                tail_eintr = false;
                return Err(std::io::Error::from(std::io::ErrorKind::Interrupted));
            }
            Ok(())
        }));
        let bumped_label = ColdStateLabel {
            last_used: 123,
            ..promoted_label
        };
        let bumped_bytes = state_object_bytes(&layout, &bumped_label);
        manager
            .enqueue_state_relabel(
                ColdStateRelabel {
                    key,
                    fingerprint: fp,
                    layout: layout.clone(),
                    label: bumped_label.clone(),
                },
                MakeRoom::Refuse,
                rtx,
            )
            .unwrap();
        let retry_ok = rrx
            .recv_timeout(Duration::from_secs(10))
            .expect("EINTR retry relabel landing");
        *manager.shared.relabel_source_fault_hook.lock().unwrap() = None;
        assert_eq!(
            retry_ok,
            StateRelabelLanded {
                key,
                ok: true,
                bytes: bumped_bytes,
                preserved: true,
                replaced: false,
                committed_identity: manager.file_identity_for_test(&key, ColdGroup::DFlash2State),
            }
        );
        assert_eq!(manager.stats().corruptions, 0);
        assert_eq!(manager.state_label(key, fp), Some((layout, bumped_label)));

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn enqueue_state_relabel_prunes_confirmed_corruption_variants() {
        let root = temp_root("state-relabel-confirmed-corruption");
        let fp = fingerprint();
        let manager = ColdCacheManager::open_at(root.clone(), 4 << 20, 0, 4).unwrap();
        let (tx, rx) = mpsc::channel();
        let (rtx, rrx) = mpsc::channel();

        type CorruptMutator = fn(&mut Vec<u8>);
        let corrupt_cases: [(&str, CorruptMutator); 6] = [
            ("truncated header prefix", |raw| raw.truncate(4)),
            ("truncated header json", |raw| raw.truncate(24)),
            ("invalid header json", |raw| {
                raw[8..16].copy_from_slice(b"not-json");
            }),
            ("truncated payload", |raw| {
                raw.truncate(raw.len() - 1);
            }),
            ("trailing byte after payload", |raw| raw.push(0x42)),
            ("flipped payload byte", |raw| {
                let last = raw.len() - 1;
                raw[last] ^= 0xff;
            }),
        ];

        for (idx, (case_name, mutate)) in corrupt_cases.into_iter().enumerate() {
            let key = state_key(60 + idx as u32);
            let mut obj = state_object(key, vec![4096, 1024]);
            obj.label.checkpoint = true;
            let layout = obj.layout.clone();
            let promoted_label = ColdStateLabel {
                checkpoint: false,
                last_used: 55,
                ..obj.label.clone()
            };
            manager
                .enqueue_state(obj, MakeRoom::Evict, tx.clone())
                .unwrap();
            assert!(matches!(landed(&rx), Landed::State { ok: true, .. }));
            assert!(manager.contains_in(&key, ColdGroup::DFlash2State));

            let path = root.join(object_file_name(&key, ColdGroup::DFlash2State));
            let mut raw = fs::read(&path).unwrap();
            mutate(&mut raw);
            fs::write(&path, &raw).unwrap();

            let before_corruptions = manager.stats().corruptions;
            manager
                .enqueue_state_relabel(
                    ColdStateRelabel {
                        key,
                        fingerprint: fp,
                        layout,
                        label: promoted_label,
                    },
                    MakeRoom::Refuse,
                    rtx.clone(),
                )
                .unwrap();
            let res = rrx
                .recv_timeout(Duration::from_secs(10))
                .expect("corrupt relabel landing");
            assert_eq!(
                res,
                StateRelabelLanded {
                    key,
                    ok: false,
                    bytes: 0,
                    preserved: false,
                    replaced: false,
                    committed_identity: None,
                },
                "{case_name}: confirmed corruption must fail relabel"
            );
            assert_eq!(
                manager.stats().corruptions,
                before_corruptions + 1,
                "{case_name}: confirmed corruption must increment corruptions"
            );
            assert!(
                !manager.contains_in(&key, ColdGroup::DFlash2State),
                "{case_name}: confirmed corruption must prune index entry"
            );
            assert!(
                !path.exists(),
                "{case_name}: confirmed corruption must unlink corrupt file"
            );
            assert!(
                manager.takes_tracked_writes(),
                "{case_name}: confirmed corruption must not poison tracked_failed"
            );
        }

        // Missing file (`NotFound`): prunes stale index entry cleanly without bumping corruptions.
        let missing_key = state_key(70);
        let mut missing_obj = state_object(missing_key, vec![4096, 1024]);
        missing_obj.label.checkpoint = true;
        let missing_layout = missing_obj.layout.clone();
        let missing_promoted = ColdStateLabel {
            checkpoint: false,
            last_used: 77,
            ..missing_obj.label.clone()
        };
        manager
            .enqueue_state(missing_obj, MakeRoom::Evict, tx.clone())
            .unwrap();
        assert!(matches!(landed(&rx), Landed::State { ok: true, .. }));
        let missing_path = root.join(object_file_name(&missing_key, ColdGroup::DFlash2State));
        fs::remove_file(&missing_path).unwrap();

        let corruptions_before_missing = manager.stats().corruptions;
        manager
            .enqueue_state_relabel(
                ColdStateRelabel {
                    key: missing_key,
                    fingerprint: fp,
                    layout: missing_layout,
                    label: missing_promoted,
                },
                MakeRoom::Refuse,
                rtx.clone(),
            )
            .unwrap();
        let missing_res = rrx
            .recv_timeout(Duration::from_secs(10))
            .expect("missing relabel landing");
        assert_eq!(
            missing_res,
            StateRelabelLanded {
                key: missing_key,
                ok: false,
                bytes: 0,
                preserved: false,
                replaced: false,
                committed_identity: None,
            }
        );
        assert_eq!(
            manager.stats().corruptions,
            corruptions_before_missing,
            "NotFound source must not increment corruptions"
        );
        assert!(
            !manager.contains_in(&missing_key, ColdGroup::DFlash2State),
            "NotFound source must prune stale index entry"
        );
        assert!(manager.takes_tracked_writes());

        #[cfg(unix)]
        {
            // Non-regular obstruction (symlink swapped in for canonical file):
            // clears symlink entry & prunes index without touching target or bumping corruptions.
            let sym_key = state_key(71);
            let mut sym_obj = state_object(sym_key, vec![4096, 1024]);
            sym_obj.label.checkpoint = true;
            let sym_layout = sym_obj.layout.clone();
            let sym_promoted = ColdStateLabel {
                checkpoint: false,
                last_used: 88,
                ..sym_obj.label.clone()
            };
            manager.enqueue_state(sym_obj, MakeRoom::Evict, tx).unwrap();
            assert!(matches!(landed(&rx), Landed::State { ok: true, .. }));
            let sym_path = root.join(object_file_name(&sym_key, ColdGroup::DFlash2State));
            let victim = root.parent().unwrap().join(format!(
                "{}-victim.txt",
                root.file_name().unwrap().to_string_lossy()
            ));
            struct RemoveOnDrop(PathBuf);
            impl Drop for RemoveOnDrop {
                fn drop(&mut self) {
                    let _ = fs::remove_file(&self.0);
                }
            }
            let _victim_guard = RemoveOnDrop(victim.clone());
            fs::write(&victim, b"keep-me").unwrap();
            fs::remove_file(&sym_path).unwrap();
            std::os::unix::fs::symlink(&victim, &sym_path).unwrap();

            let corruptions_before_sym = manager.stats().corruptions;
            manager
                .enqueue_state_relabel(
                    ColdStateRelabel {
                        key: sym_key,
                        fingerprint: fp,
                        layout: sym_layout,
                        label: sym_promoted,
                    },
                    MakeRoom::Refuse,
                    rtx,
                )
                .unwrap();
            let sym_res = rrx
                .recv_timeout(Duration::from_secs(10))
                .expect("symlink obstruction relabel landing");
            assert_eq!(
                sym_res,
                StateRelabelLanded {
                    key: sym_key,
                    ok: false,
                    bytes: 0,
                    preserved: false,
                    replaced: false,
                    committed_identity: None,
                }
            );
            assert_eq!(manager.stats().corruptions, corruptions_before_sym);
            assert!(!manager.contains_in(&sym_key, ColdGroup::DFlash2State));
            assert!(fs::symlink_metadata(&sym_path).is_err());
            assert_eq!(fs::read(&victim).unwrap(), b"keep-me");
            assert!(manager.takes_tracked_writes());
            let _ = fs::remove_file(&victim);
        }

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn load_state_and_object_reads_preserve_file_on_transient_io_errors() {
        let root = temp_root("load-transient-io");
        let fp = fingerprint();
        let key = state_key(80);
        let mut original = state_object(key, vec![300_000, 12_345]);
        original.label.checkpoint = true;
        original.label.last_used = 10;
        let layout = original.layout.clone();
        let old_label = original.label.clone();
        let expected_payload = original.payload.clone();
        let payload_len = expected_payload.len();

        let promoted_label = ColdStateLabel {
            checkpoint: false,
            last_used: 99,
            ..old_label.clone()
        };
        let old_bytes = state_object_bytes(&layout, &old_label);
        let promoted_bytes = state_object_bytes(&layout, &promoted_label);

        let kv_tokens = vec![11, 22, 33, 44];
        let kv_key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &kv_tokens, &[], 0, 0);
        let mut kv_blk = block(kv_key);
        kv_blk.tokens = kv_tokens;

        let manager = ColdCacheManager::open_at(root.clone(), 8 << 20, 0, 4).unwrap();
        let (tx, rx) = mpsc::channel();
        manager
            .enqueue_state(original, MakeRoom::Evict, tx.clone())
            .unwrap();
        assert!(matches!(landed(&rx), Landed::State { ok: true, .. }));
        persist_block(&manager.shared, &kv_blk).unwrap();
        let initial_total = manager.total_bytes();
        let state_path = root.join(object_file_name(&key, ColdGroup::DFlash2State));
        let kv_path = root.join(object_file_name(&kv_key, ColdGroup::Kv));

        let transient_eio = || -> std::io::Error {
            #[cfg(unix)]
            {
                std::io::Error::from_raw_os_error(libc::EIO)
            }
            #[cfg(not(unix))]
            {
                std::io::Error::other("injected transient EIO")
            }
        };

        // Pause the writer and queue a relabel so transient read errors occur while
        // an off-thread `enqueue_state_relabel` is waiting to commit.
        let pause = manager.pause_writer_for_test().unwrap();
        let (rtx, rrx) = mpsc::channel();
        manager
            .enqueue_state_relabel(
                ColdStateRelabel {
                    key,
                    fingerprint: fp,
                    layout: layout.clone(),
                    label: promoted_label.clone(),
                },
                MakeRoom::Refuse,
                rtx,
            )
            .unwrap();

        let mut buf = vec![0u8; payload_len];
        let load_state_cases = [
            ("open", LoadFaultStage::Open, 1usize),
            ("header prefix", LoadFaultStage::Header, 1usize),
            ("header json", LoadFaultStage::Header, 2usize),
            ("payload", LoadFaultStage::Payload, 1usize),
            ("tail eof check", LoadFaultStage::Tail, 1usize),
        ];
        for (case_name, target_stage, fail_on_call) in load_state_cases {
            let mut seen = 0usize;
            let mut fired = false;
            *manager.shared.load_fault_hook.lock().unwrap() = Some(Box::new(move |s| {
                if s == target_stage && !fired {
                    seen += 1;
                    if seen == fail_on_call {
                        fired = true;
                        return Err(transient_eio());
                    }
                }
                Ok(())
            }));
            let misses_before = manager.stats().misses;
            buf.fill(0);
            assert_eq!(
                manager.load_state(key, fp, &layout, &[], &mut buf),
                None,
                "{case_name}: transient EIO in load_state must return None"
            );
            *manager.shared.load_fault_hook.lock().unwrap() = None;

            let stats = manager.stats();
            assert_eq!(
                stats.misses,
                misses_before + 1,
                "{case_name}: transient EIO must count as one miss"
            );
            assert_eq!(
                stats.corruptions, 0,
                "{case_name}: transient EIO must not bump corruptions"
            );
            assert!(
                manager.contains_in(&key, ColdGroup::DFlash2State),
                "{case_name}: transient EIO must keep index entry"
            );
            assert!(
                state_path.exists(),
                "{case_name}: transient EIO must not unlink valid SSD copy"
            );
            assert_eq!(
                manager.total_bytes(),
                initial_total,
                "{case_name}: quota accounting must stay unchanged"
            );

            buf.fill(0);
            assert_eq!(
                manager.load_state(key, fp, &layout, &[], &mut buf),
                Some(old_label.clone()),
                "{case_name}: immediate retry of load_state must succeed"
            );
            assert_eq!(buf, expected_payload);
        }

        // One-shot `ErrorKind::Interrupted` on payload AND tail retries transparently.
        let mut payload_eintr = true;
        let mut tail_eintr = true;
        *manager.shared.load_fault_hook.lock().unwrap() = Some(Box::new(move |s| {
            if s == LoadFaultStage::Payload && payload_eintr {
                payload_eintr = false;
                return Err(std::io::Error::from(std::io::ErrorKind::Interrupted));
            }
            if s == LoadFaultStage::Tail && tail_eintr {
                tail_eintr = false;
                return Err(std::io::Error::from(std::io::ErrorKind::Interrupted));
            }
            Ok(())
        }));
        buf.fill(0);
        assert_eq!(
            manager.load_state(key, fp, &layout, &[], &mut buf),
            Some(old_label.clone()),
            "EINTR on payload and tail must retry and succeed"
        );
        *manager.shared.load_fault_hook.lock().unwrap() = None;
        assert_eq!(buf, expected_payload);
        assert_eq!(manager.stats().corruptions, 0);

        // Transient EIO in `state_label` (open, header prefix/json, fstat metadata)
        // must also preserve the SSD file and index without bumping corruptions.
        let state_label_cases = [
            ("state_label open", LoadFaultStage::Open, 1usize),
            ("state_label header prefix", LoadFaultStage::Header, 1usize),
            ("state_label header json", LoadFaultStage::Header, 2usize),
            ("state_label metadata", LoadFaultStage::Metadata, 1usize),
        ];
        for (case_name, target_stage, fail_on_call) in state_label_cases {
            let mut seen = 0usize;
            let mut fired = false;
            *manager.shared.load_fault_hook.lock().unwrap() = Some(Box::new(move |s| {
                if s == target_stage && !fired {
                    seen += 1;
                    if seen == fail_on_call {
                        fired = true;
                        return Err(transient_eio());
                    }
                }
                Ok(())
            }));
            assert_eq!(
                manager.state_label(key, fp),
                None,
                "{case_name}: transient EIO must return None"
            );
            *manager.shared.load_fault_hook.lock().unwrap() = None;
            assert_eq!(manager.stats().corruptions, 0);
            assert!(manager.contains_in(&key, ColdGroup::DFlash2State));
            assert!(state_path.exists());
            assert_eq!(
                manager.state_label(key, fp),
                Some((layout.clone(), old_label.clone())),
                "{case_name}: immediate retry of state_label must succeed"
            );
        }

        // Transient EIO in `load` (KV block via `load_object_bounded`) must preserve
        // the KV block file and index as well.
        for (case_name, target_stage) in [
            ("kv open", LoadFaultStage::Open),
            ("kv payload", LoadFaultStage::Payload),
        ] {
            let mut fired = false;
            *manager.shared.load_fault_hook.lock().unwrap() = Some(Box::new(move |s| {
                if s == target_stage && !fired {
                    fired = true;
                    return Err(transient_eio());
                }
                Ok(())
            }));
            assert_eq!(manager.load(kv_key, fp), None);
            *manager.shared.load_fault_hook.lock().unwrap() = None;
            assert_eq!(manager.stats().corruptions, 0);
            assert!(manager.contains(&kv_key));
            assert!(kv_path.exists());
            assert_eq!(
                manager.load(kv_key, fp),
                Some(kv_blk.clone()),
                "{case_name}: immediate retry of KV load must succeed"
            );
        }

        // Unpausing the writer lets the queued relabel commit cleanly over the
        // preserved SSD state object.
        drop(pause);
        let relabeled = rrx
            .recv_timeout(Duration::from_secs(10))
            .expect("queued relabel must complete after unpause");
        assert_eq!(
            relabeled,
            StateRelabelLanded {
                key,
                ok: true,
                bytes: promoted_bytes,
                preserved: true,
                replaced: false,
                committed_identity: manager.file_identity_for_test(&key, ColdGroup::DFlash2State),
            }
        );
        assert_eq!(manager.stats().corruptions, 0);
        assert_eq!(
            manager.total_bytes(),
            initial_total - old_bytes + promoted_bytes
        );
        assert_eq!(
            manager.state_label(key, fp),
            Some((layout.clone(), promoted_label.clone()))
        );
        buf.fill(0);
        assert_eq!(
            manager.load_state(key, fp, &layout, &[], &mut buf),
            Some(promoted_label)
        );
        assert_eq!(buf, expected_payload);

        // Confirmed on-disk corruption in `load_state` still bumps corruptions and prunes.
        type CorruptMutator = fn(&mut Vec<u8>);
        let corrupt_cases: [(&str, CorruptMutator); 3] = [
            ("truncated payload", |raw| raw.truncate(raw.len() - 1)),
            ("trailing byte", |raw| raw.push(0x99)),
            ("checksum mismatch", |raw| {
                let last = raw.len() - 1;
                raw[last] ^= 0xff;
            }),
        ];
        for (idx, (case_name, mutate)) in corrupt_cases.into_iter().enumerate() {
            let ckey = state_key(85 + idx as u32);
            let obj = state_object(ckey, vec![1024, 512]);
            let clayout = obj.layout.clone();
            let clen = obj.payload.len();
            manager
                .enqueue_state(obj, MakeRoom::Evict, tx.clone())
                .unwrap();
            assert!(matches!(landed(&rx), Landed::State { ok: true, .. }));
            let cpath = root.join(object_file_name(&ckey, ColdGroup::DFlash2State));
            let mut raw = fs::read(&cpath).unwrap();
            mutate(&mut raw);
            fs::write(&cpath, &raw).unwrap();

            let before_corruptions = manager.stats().corruptions;
            let mut cbuf = vec![0u8; clen];
            assert_eq!(
                manager.load_state(ckey, fp, &clayout, &[], &mut cbuf),
                None,
                "{case_name}: corrupt state must miss"
            );
            assert_eq!(
                manager.stats().corruptions,
                before_corruptions + 1,
                "{case_name}: confirmed corruption must bump corruptions"
            );
            assert!(
                !manager.contains_in(&ckey, ColdGroup::DFlash2State),
                "{case_name}: confirmed corruption must prune index"
            );
            assert!(
                !cpath.exists(),
                "{case_name}: confirmed corruption must unlink file"
            );
        }

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn persist_space_errors_in_temp_create_sync_and_rename_do_not_poison_tracked_writes() {
        let root = temp_root("persist-enospc-no-poison");
        let fp = fingerprint();
        let key = state_key(90);
        let mut initial = state_object(key, vec![4096, 2048]);
        initial.label.checkpoint = true;
        initial.label.last_used = 10;
        initial.payload.fill(0x11);
        let layout = initial.layout.clone();
        let old_label = initial.label.clone();
        let old_payload = initial.payload.clone();
        let old_bytes = state_object_bytes(&layout, &old_label);

        let promoted_label = ColdStateLabel {
            checkpoint: false,
            last_used: 42,
            ..old_label.clone()
        };
        let promoted_bytes = state_object_bytes(&layout, &promoted_label);

        // Generous quota and zero reserve so the room pre-check passes and the
        // space error hits temp-file creation, sync, or rename directly.
        let manager = ColdCacheManager::open_at(root.clone(), 8 << 20, 0, 4).unwrap();
        let (tx, rx) = mpsc::channel();
        let (rtx, rrx) = mpsc::channel();

        manager
            .enqueue_state(initial, MakeRoom::Evict, tx.clone())
            .unwrap();
        assert!(matches!(landed(&rx), Landed::State { ok: true, .. }));
        assert_eq!(manager.total_bytes(), old_bytes);

        let assert_no_tmp_files = |ctx: &str| {
            let leftover: Vec<_> = fs::read_dir(&root)
                .unwrap()
                .filter_map(|e| e.ok())
                .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
                .collect();
            assert!(
                leftover.is_empty(),
                "{ctx}: failed persist must not leave temp files behind"
            );
        };

        let make_enospc = || -> std::io::Error {
            #[cfg(unix)]
            {
                std::io::Error::from_raw_os_error(libc::ENOSPC)
            }
            #[cfg(windows)]
            {
                std::io::Error::from_raw_os_error(
                    windows_sys::Win32::Foundation::ERROR_DISK_FULL as i32,
                )
            }
            #[cfg(not(any(unix, windows)))]
            {
                std::io::Error::from(std::io::ErrorKind::StorageFull)
            }
        };

        type ErrorFactory = fn() -> std::io::Error;
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut space_errors: Vec<(&str, ErrorFactory)> = vec![
            ("StorageFull", || {
                std::io::Error::from(std::io::ErrorKind::StorageFull)
            }),
            ("ENOSPC", make_enospc),
        ];
        #[cfg(unix)]
        space_errors.push(("EDQUOT", || std::io::Error::from_raw_os_error(libc::EDQUOT)));
        #[cfg(windows)]
        {
            use windows_sys::Win32::Foundation::{
                ERROR_DISK_QUOTA_EXCEEDED, ERROR_HANDLE_DISK_FULL,
            };
            space_errors.push(("ERROR_HANDLE_DISK_FULL", || {
                std::io::Error::from_raw_os_error(ERROR_HANDLE_DISK_FULL as i32)
            }));
            space_errors.push(("ERROR_DISK_QUOTA_EXCEEDED", || {
                std::io::Error::from_raw_os_error(ERROR_DISK_QUOTA_EXCEEDED as i32)
            }));
        }

        let relabel_req = ColdStateRelabel {
            key,
            fingerprint: fp,
            layout: layout.clone(),
            label: promoted_label.clone(),
        };
        let mut buf = vec![0u8; old_payload.len()];

        // 1. Pre-rename stages (`CreateTemp`, `SyncPayload`, `Rename`) failing with
        //    space/quota errors during BOTH `enqueue_state_relabel` and `enqueue_state`:
        //    must return `ok == false`, keep `takes_tracked_writes() == true`, leave no
        //    temp files, and preserve the old committed anchor intact and readable.
        for (err_name, make_err) in &space_errors {
            for (stage_name, stage) in [
                ("CreateTemp", PersistFaultStage::CreateTemp),
                ("SyncPayload", PersistFaultStage::SyncPayload),
                ("Rename", PersistFaultStage::Rename),
            ] {
                let make_err = *make_err;
                let mut fired = false;
                *manager.shared.persist_fault_hook.lock().unwrap() = Some(Box::new(move |s| {
                    if s == stage && !fired {
                        fired = true;
                        return Err(make_err());
                    }
                    Ok(())
                }));
                manager
                    .enqueue_state_relabel(relabel_req.clone(), MakeRoom::Refuse, rtx.clone())
                    .unwrap();
                let res = rrx
                    .recv_timeout(Duration::from_secs(10))
                    .expect("relabel space-error landing");
                *manager.shared.persist_fault_hook.lock().unwrap() = None;

                assert_eq!(
                    res,
                    StateRelabelLanded {
                        key,
                        ok: false,
                        bytes: 0,
                        preserved: true,
                        replaced: false,
                        committed_identity: None,
                    },
                    "relabel {stage_name}/{err_name}: must report ok == false"
                );
                assert!(
                    manager.takes_tracked_writes(),
                    "relabel {stage_name}/{err_name}: space error must NOT poison tracked_failed"
                );
                assert_no_tmp_files(&format!("relabel {stage_name}/{err_name}"));
                assert_eq!(manager.total_bytes(), old_bytes);
                assert_eq!(
                    manager.state_label(key, fp),
                    Some((layout.clone(), old_label.clone())),
                    "relabel {stage_name}/{err_name}: old SSD anchor label must stay intact"
                );
                buf.fill(0);
                assert_eq!(
                    manager.load_state(key, fp, &layout, &[], &mut buf),
                    Some(old_label.clone()),
                    "relabel {stage_name}/{err_name}: old SSD anchor payload must stay readable"
                );
                assert_eq!(buf, old_payload);
            }

            // Also verify `enqueue_state` on `CreateTemp` and `SyncPayload` space errors.
            for (stage_name, stage) in [
                ("CreateTemp", PersistFaultStage::CreateTemp),
                ("SyncPayload", PersistFaultStage::SyncPayload),
            ] {
                let make_err = *make_err;
                let mut fired = false;
                *manager.shared.persist_fault_hook.lock().unwrap() = Some(Box::new(move |s| {
                    if s == stage && !fired {
                        fired = true;
                        return Err(make_err());
                    }
                    Ok(())
                }));
                let mut replacement = state_object(key, vec![4096, 2048]);
                replacement.label = promoted_label.clone();
                replacement.payload.fill(0x22);
                manager
                    .enqueue_state(replacement, MakeRoom::Evict, tx.clone())
                    .unwrap();
                match landed(&rx) {
                    Landed::State {
                        key: landed_key,
                        ok,
                        payload,
                    } => {
                        assert_eq!(landed_key, key);
                        assert!(
                            !ok,
                            "state {stage_name}/{err_name}: must report ok == false"
                        );
                        assert_eq!(payload.len(), old_payload.len());
                    }
                    other => panic!("expected Landed::State, got {other:?}"),
                }
                *manager.shared.persist_fault_hook.lock().unwrap() = None;

                assert!(
                    manager.takes_tracked_writes(),
                    "state {stage_name}/{err_name}: space error must NOT poison tracked_failed"
                );
                assert_no_tmp_files(&format!("state {stage_name}/{err_name}"));
                assert_eq!(manager.total_bytes(), old_bytes);
                buf.fill(0);
                assert_eq!(
                    manager.load_state(key, fp, &layout, &[], &mut buf),
                    Some(old_label.clone()),
                    "state {stage_name}/{err_name}: old SSD anchor must stay intact"
                );
                assert_eq!(buf, old_payload);
            }
        }

        // 2. Subsequent tracked state write AND relabel both succeed cleanly!
        let key2 = state_key(91);
        let mut obj2 = state_object(key2, vec![1024, 512]);
        obj2.payload.fill(0x33);
        let layout2 = obj2.layout.clone();
        let label2 = obj2.label.clone();
        let payload2 = obj2.payload.clone();
        manager
            .enqueue_state(obj2, MakeRoom::Evict, tx.clone())
            .unwrap();
        assert!(matches!(
            landed(&rx),
            Landed::State { key: k, ok: true, .. } if k == key2
        ));
        let mut buf2 = vec![0u8; payload2.len()];
        assert_eq!(
            manager.load_state(key2, fp, &layout2, &[], &mut buf2),
            Some(label2)
        );
        assert_eq!(buf2, payload2);

        manager
            .enqueue_state_relabel(relabel_req.clone(), MakeRoom::Refuse, rtx.clone())
            .unwrap();
        assert_eq!(
            rrx.recv_timeout(Duration::from_secs(10))
                .expect("follow-up relabel landing"),
            StateRelabelLanded {
                key,
                ok: true,
                bytes: promoted_bytes,
                preserved: true,
                replaced: false,
                committed_identity: manager.file_identity_for_test(&key, ColdGroup::DFlash2State),
            }
        );
        assert!(manager.takes_tracked_writes());
        assert_eq!(
            manager.state_label(key, fp),
            Some((layout.clone(), promoted_label.clone()))
        );
        buf.fill(0);
        assert_eq!(
            manager.load_state(key, fp, &layout, &[], &mut buf),
            Some(promoted_label.clone())
        );
        assert_eq!(buf, old_payload);

        // 3. Post-rename directory `SyncDir` failing with ENOSPC also leaves
        //    `takes_tracked_writes()` unpoisoned AND reports `committed_identity`
        //    of the newly renamed file (distinct from the pre-relabel file!).
        let before_dir_sync_id = manager.file_identity_for_test(&key, ColdGroup::DFlash2State);
        let mut dir_sync_fired = false;
        *manager.shared.persist_fault_hook.lock().unwrap() = Some(Box::new(move |s| {
            if s == PersistFaultStage::SyncDir && !dir_sync_fired {
                dir_sync_fired = true;
                return Err(make_enospc());
            }
            Ok(())
        }));
        let bumped_label = ColdStateLabel {
            last_used: 77,
            ..promoted_label
        };
        manager
            .enqueue_state_relabel(
                ColdStateRelabel {
                    key,
                    fingerprint: fp,
                    layout: layout.clone(),
                    label: bumped_label,
                },
                MakeRoom::Refuse,
                rtx.clone(),
            )
            .unwrap();
        let dir_sync_landed = rrx
            .recv_timeout(Duration::from_secs(10))
            .expect("dir-sync ENOSPC landing");
        let after_dir_sync_id = manager.file_identity_for_test(&key, ColdGroup::DFlash2State);
        #[cfg(any(unix, windows))]
        {
            assert!(after_dir_sync_id.is_some());
            assert_ne!(
                after_dir_sync_id, before_dir_sync_id,
                "post-rename SyncDir failure must report the NEW renamed file's FileIdentity"
            );
        }
        assert_eq!(
            dir_sync_landed,
            StateRelabelLanded {
                key,
                ok: false,
                bytes: 0,
                preserved: true,
                replaced: false,
                committed_identity: after_dir_sync_id,
            }
        );
        *manager.shared.persist_fault_hook.lock().unwrap() = None;
        assert!(
            manager.takes_tracked_writes(),
            "dir-sync ENOSPC must NOT poison tracked_failed"
        );

        // 4. Negative control: a genuine non-space OS error (EIO) in `SyncPayload`
        //    still trips `tracked_failed` as required by the tracked-write contract.
        let mut eio_fired = false;
        *manager.shared.persist_fault_hook.lock().unwrap() = Some(Box::new(move |s| {
            if s == PersistFaultStage::SyncPayload && !eio_fired {
                eio_fired = true;
                return Err(std::io::Error::other("injected non-space sync EIO"));
            }
            Ok(())
        }));
        manager
            .enqueue_state_relabel(relabel_req, MakeRoom::Refuse, rtx)
            .unwrap();
        assert_eq!(
            rrx.recv_timeout(Duration::from_secs(10))
                .expect("non-space sync EIO landing"),
            StateRelabelLanded {
                key,
                ok: false,
                bytes: 0,
                preserved: true,
                replaced: false,
                committed_identity: None,
            }
        );
        *manager.shared.persist_fault_hook.lock().unwrap() = None;
        assert!(
            !manager.takes_tracked_writes(),
            "non-space sync error must still poison tracked_failed"
        );

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(windows)]
    #[test]
    fn windows_resolve_home_dir_falls_back_to_userprofile() {
        use std::ffi::OsString;
        assert_eq!(
            resolve_home_dir(
                Some(OsString::from(r"C:\home\alice")),
                Some(OsString::from(r"C:\Users\alice")),
            )
            .unwrap(),
            PathBuf::from(r"C:\home\alice")
        );
        assert_eq!(
            resolve_home_dir(None, Some(OsString::from(r"C:\Users\alice"))).unwrap(),
            PathBuf::from(r"C:\Users\alice")
        );
        assert_eq!(
            resolve_home_dir(
                Some(OsString::new()),
                Some(OsString::from(r"C:\Users\alice")),
            )
            .unwrap(),
            PathBuf::from(r"C:\Users\alice")
        );
        assert!(resolve_home_dir(None, None).is_err());
        assert!(resolve_home_dir(Some(OsString::new()), Some(OsString::new())).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn windows_root_space_and_open_default_at() {
        let root = temp_root("win-space");
        let dir = RootDir::open_at_path(root.clone()).unwrap();
        let (total, available) = dir.space().expect("GetDiskFreeSpaceExW must succeed");
        assert!(total > 0, "volume total bytes must be positive");
        assert!(
            available <= total,
            "available ({available}) must not exceed total ({total})"
        );
        drop(dir);

        let manager = ColdCacheManager::open_default_at(root.clone()).unwrap();
        assert_eq!(manager.root(), root.as_path());
        assert!(manager.quota_bytes() > 0);
        assert!(manager.quota_bytes() <= MAX_DEFAULT_QUOTA);
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(windows)]
    #[test]
    fn windows_stat_identity_matches_open_identity_and_detects_replacement() {
        let root = temp_root("win-identity");
        let dir = RootDir::open_at_path(root.clone()).unwrap();
        let file_name = "sample.safetensors";
        fs::write(root.join(file_name), b"generation-1").unwrap();

        // `stat_identity` must succeed even while another handle is open and
        // must match `open_identity` from that handle.
        let handle = dir.open_existing(file_name).unwrap();
        let opened_id = open_identity(&handle).expect("open_identity on Windows");
        let (stated_id, kind) = dir
            .stat_identity(file_name)
            .expect("stat_identity while handle open");
        assert_eq!(kind, EntryKind::Regular);
        assert_eq!(stated_id, opened_id);

        // Replacing the file via temp + rename while `handle` stays open must
        // yield a distinct `(device, inode)` identity on disk.
        let tmp_name = ".replace.tmp";
        {
            let mut tmp = dir.create_exclusive(tmp_name).unwrap();
            tmp.write_all(b"generation-2").unwrap();
            tmp.sync_all().unwrap();
        }
        dir.rename(tmp_name, file_name).unwrap();
        let (new_id, new_kind) = dir.stat_identity(file_name).unwrap();
        assert_eq!(new_kind, EntryKind::Regular);
        assert_ne!(new_id, opened_id);
        drop(handle);

        // Plain directories report `EntryKind::Directory`.
        let sub = "subdir";
        fs::create_dir(root.join(sub)).unwrap();
        let (_, sub_kind) = dir.stat_identity(sub).unwrap();
        assert_eq!(sub_kind, EntryKind::Directory);
        assert!(dir.stat_identity("does-not-exist").is_none());

        drop(dir);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(windows)]
    #[test]
    fn windows_open_existing_supports_set_times_and_lru_touch() {
        let root = temp_root("win-set-times");
        let dir = RootDir::open_at_path(root.clone()).unwrap();
        let file_name = "touch.safetensors";
        fs::write(root.join(file_name), b"payload").unwrap();

        // 100ns-aligned timestamp (exact NTFS FILETIME precision).
        let target_nanos = 1_700_000_000_123_456_700u64;
        let target_time = UNIX_EPOCH + Duration::from_nanos(target_nanos);
        let file = dir.open_existing(file_name).unwrap();
        file.set_times(std::fs::FileTimes::new().set_modified(target_time))
            .expect("open_existing handle must grant FILE_WRITE_ATTRIBUTES");
        drop(file);

        let (_, mtime) = dir.stat_file(file_name).unwrap();
        assert_eq!(mtime, u128::from(target_nanos));

        // Read-only attribute still opens for reading cleanly.
        let mut perms = fs::metadata(root.join(file_name)).unwrap().permissions();
        perms.set_readonly(true);
        fs::set_permissions(root.join(file_name), perms).unwrap();
        let mut ro_file = dir.open_existing(file_name).unwrap();
        let mut contents = Vec::new();
        ro_file.read_to_end(&mut contents).unwrap();
        assert_eq!(contents, b"payload");
        drop(ro_file);

        let mut perms = fs::metadata(root.join(file_name)).unwrap().permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        perms.set_readonly(false);
        fs::set_permissions(root.join(file_name), perms).unwrap();
        drop(dir);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(windows)]
    #[test]
    fn windows_persist_with_overwrites_while_reader_handle_is_open() {
        let root = temp_root("win-overwrite-open-reader");
        let fp = fingerprint();
        let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[1, 2, 3, 4], &[], 0, 0);
        let mut first = block(key);
        first.layers[0].keys = vec![11, 12, 13, 14];
        let mut second = block(key);
        second.layers[0].keys = vec![91, 92, 93, 94];

        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        persist_block_in(&manager.shared, &first, MakeRoom::Evict).unwrap();

        // Hold an open read handle to the committed block while overwriting it.
        let name = object_file_name(&key, ColdGroup::Kv);
        let mut reader = manager.shared.root.open_existing(&name).unwrap();

        assert!(
            persist_tracked(&manager.shared, || {
                persist_block_in(&manager.shared, &second, MakeRoom::Evict)
            }),
            "atomic replace over an open reader handle must succeed on Windows"
        );
        assert!(
            manager.takes_tracked_writes(),
            "overwrite with open reader must not poison tracked_failed"
        );

        // The already-open handle still reads the first generation cleanly.
        let mut old_bytes = Vec::new();
        reader.read_to_end(&mut old_bytes).unwrap();
        assert_eq!(decode_block(&old_bytes, key, fp).unwrap(), first);
        drop(reader);

        // Fresh loads see the replacement generation.
        assert_eq!(manager.load(key, fp), Some(second));
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(windows)]
    #[test]
    fn windows_relabel_and_corrupt_pruning_and_dir_obstruction() {
        let root = temp_root("win-relabel-corrupt");
        let fp = fingerprint();
        let manager = ColdCacheManager::open_at(root.clone(), 8 << 20, 0, 4).unwrap();
        let (tx, rx) = mpsc::channel();
        let (rtx, rrx) = mpsc::channel();

        // 1. State write + off-thread relabel succeeds cleanly on Windows.
        let key = state_key(201);
        let mut original = state_object(key, vec![4096, 2048]);
        original.label.checkpoint = true;
        original.label.last_used = 7;
        let layout = original.layout.clone();
        let payload = original.payload.clone();
        let relabeled_label = ColdStateLabel {
            checkpoint: false,
            last_used: 42,
            ..original.label.clone()
        };
        manager
            .enqueue_state(original, MakeRoom::Evict, tx)
            .unwrap();
        assert!(matches!(landed(&rx), Landed::State { ok: true, .. }));

        manager
            .enqueue_state_relabel(
                ColdStateRelabel {
                    key,
                    fingerprint: fp,
                    layout: layout.clone(),
                    label: relabeled_label.clone(),
                },
                MakeRoom::Refuse,
                rtx,
            )
            .unwrap();
        let res = rrx.recv_timeout(Duration::from_secs(10)).unwrap();
        assert!(res.ok);
        assert!(manager.takes_tracked_writes());
        let mut loaded = vec![0u8; payload.len()];
        assert_eq!(
            manager.load_state(key, fp, &layout, &[], &mut loaded),
            Some(relabeled_label)
        );
        assert_eq!(loaded, payload);

        // 2. Corrupt `.safetensors` file is unlinked and de-indexed.
        let bad_key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[9, 8, 7, 6], &[], 0, 0);
        let bad_path = root.join(object_file_name(&bad_key, ColdGroup::Kv));
        fs::write(&bad_path, b"corrupt safetensors bytes").unwrap();
        assert!(manager.load(bad_key, fp).is_none());
        assert!(
            !bad_path.exists(),
            "corrupt file must be unlinked on Windows"
        );
        assert!(!manager.contains(&bad_key));
        assert_eq!(manager.stats().corruptions, 1);

        // 3. Non-empty obstructing directory is quarantined without deleting contents.
        let dir_key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[5, 5, 5, 5], &[], 0, 0);
        let dir_path = root.join(object_file_name(&dir_key, ColdGroup::Kv));
        fs::create_dir(&dir_path).unwrap();
        fs::write(dir_path.join("keep.txt"), b"precious").unwrap();
        assert!(manager.load(dir_key, fp).is_none());
        assert!(
            !dir_path.exists(),
            "obstructing directory must be moved aside"
        );
        let quarantined: Vec<_> = fs::read_dir(&root)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with(".blocked."))
            .collect();
        assert_eq!(quarantined.len(), 1);
        assert_eq!(
            fs::read(quarantined[0].path().join("keep.txt")).unwrap(),
            b"precious"
        );

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(windows)]
    #[test]
    fn windows_is_space_io_error_classifies_win32_codes() {
        use windows_sys::Win32::Foundation::{
            ERROR_ACCESS_DENIED, ERROR_DISK_FULL, ERROR_DISK_QUOTA_EXCEEDED,
            ERROR_HANDLE_DISK_FULL, ERROR_NOT_ENOUGH_QUOTA, ERROR_SHARING_VIOLATION,
        };
        for code in [
            ERROR_HANDLE_DISK_FULL,
            ERROR_DISK_FULL,
            ERROR_DISK_QUOTA_EXCEEDED,
        ] {
            let err = std::io::Error::from_raw_os_error(code as i32);
            assert!(
                is_space_io_error(&err),
                "Win32 code {code} must be classified as a space error"
            );
        }
        // `ERROR_NOT_ENOUGH_QUOTA` (1816) is memory/pagefile quota, not disk space.
        for code in [
            ERROR_ACCESS_DENIED,
            ERROR_SHARING_VIOLATION,
            ERROR_NOT_ENOUGH_QUOTA,
        ] {
            let err = std::io::Error::from_raw_os_error(code as i32);
            assert!(
                !is_space_io_error(&err),
                "Win32 code {code} must not be classified as a space error"
            );
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_to_verbatim_windows_path_handles_drive_unc_prefixed_and_long_paths() {
        let drive = to_verbatim_windows_path(Path::new(r"C:\cache\entry.safetensors")).unwrap();
        assert_eq!(
            String::from_utf16(&drive).unwrap(),
            r"\\?\C:\cache\entry.safetensors"
        );

        let forward = to_verbatim_windows_path(Path::new("C:/cache/entry.safetensors")).unwrap();
        assert_eq!(
            String::from_utf16(&forward).unwrap(),
            r"\\?\C:\cache\entry.safetensors"
        );

        let unc =
            to_verbatim_windows_path(Path::new(r"\\server\share\cache\entry.safetensors")).unwrap();
        assert_eq!(
            String::from_utf16(&unc).unwrap(),
            r"\\?\UNC\server\share\cache\entry.safetensors"
        );

        let verbatim =
            to_verbatim_windows_path(Path::new(r"\\?\C:\already\prefixed\file.bin")).unwrap();
        assert_eq!(
            String::from_utf16(&verbatim).unwrap(),
            r"\\?\C:\already\prefixed\file.bin"
        );

        let device = to_verbatim_windows_path(Path::new(r"\\.\C:\device\path")).unwrap();
        assert_eq!(String::from_utf16(&device).unwrap(), r"\\.\C:\device\path");

        let long_input = format!(r"C:\{}\entry.safetensors", "a".repeat(280));
        let long_wide = to_verbatim_windows_path(Path::new(&long_input)).unwrap();
        let long_str = String::from_utf16(&long_wide).unwrap();
        assert!(long_str.len() > 260, "expected > MAX_PATH, got {long_str}");
        assert_eq!(long_str, format!(r"\\?\{long_input}"));

        assert_eq!(
            to_verbatim_windows_path(Path::new("")).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
    }

    #[cfg(windows)]
    #[test]
    fn windows_transient_sharing_error_classification_and_retry() {
        use windows_sys::Win32::Foundation::{
            ERROR_ACCESS_DENIED, ERROR_CALL_NOT_IMPLEMENTED, ERROR_DISK_FULL,
            ERROR_DISK_QUOTA_EXCEEDED, ERROR_FILE_NOT_FOUND, ERROR_INVALID_FUNCTION,
            ERROR_INVALID_PARAMETER, ERROR_LOCK_VIOLATION, ERROR_NOT_SUPPORTED,
            ERROR_SHARING_VIOLATION,
        };

        for code in [
            ERROR_ACCESS_DENIED,
            ERROR_SHARING_VIOLATION,
            ERROR_LOCK_VIOLATION,
        ] {
            let err = std::io::Error::from_raw_os_error(code as i32);
            assert!(
                is_transient_windows_sharing_error(&err),
                "Win32 code {code} must be classified as transient sharing error"
            );
        }
        // Fallback-triggering unsupported codes (1, 50, 87, 120) and non-sharing errors
        // must not trigger sharing-violation retry delays.
        for code in [
            ERROR_INVALID_FUNCTION,
            ERROR_NOT_SUPPORTED,
            ERROR_INVALID_PARAMETER,
            ERROR_CALL_NOT_IMPLEMENTED,
            ERROR_FILE_NOT_FOUND,
            ERROR_DISK_FULL,
            ERROR_DISK_QUOTA_EXCEEDED,
        ] {
            let err = std::io::Error::from_raw_os_error(code as i32);
            assert!(
                !is_transient_windows_sharing_error(&err),
                "Win32 code {code} must not be classified as transient sharing error"
            );
        }

        // Transient sharing/lock errors recover within the retry budget.
        let mut attempts = 0usize;
        let recovered = retry_windows_sharing(|| {
            attempts += 1;
            match attempts {
                1 => Err(std::io::Error::from_raw_os_error(
                    ERROR_SHARING_VIOLATION as i32,
                )),
                2 => Err(std::io::Error::from_raw_os_error(
                    ERROR_LOCK_VIOLATION as i32,
                )),
                _ => Ok(42usize),
            }
        });
        assert_eq!(recovered.unwrap(), 42);
        assert_eq!(attempts, 3);

        // Unsupported codes do not retry.
        let mut unsupported_attempts = 0usize;
        let err = retry_windows_sharing::<()>(|| {
            unsupported_attempts += 1;
            Err(std::io::Error::from_raw_os_error(
                ERROR_NOT_SUPPORTED as i32,
            ))
        })
        .unwrap_err();
        assert_eq!(err.raw_os_error(), Some(ERROR_NOT_SUPPORTED as i32));
        assert_eq!(unsupported_attempts, 1);

        // Persistent sharing violation stops after initial + 5 retries (6 total).
        let mut exhausted_attempts = 0usize;
        let err = retry_windows_sharing::<()>(|| {
            exhausted_attempts += 1;
            Err(std::io::Error::from_raw_os_error(
                ERROR_SHARING_VIOLATION as i32,
            ))
        })
        .unwrap_err();
        assert_eq!(err.raw_os_error(), Some(ERROR_SHARING_VIOLATION as i32));
        assert_eq!(
            exhausted_attempts,
            1 + WINDOWS_SHARING_RETRY_DELAYS_MS.len()
        );
    }

    #[test]
    fn long_chain_held_keys_spill_under_full_quota_evicts_only_unheld_oldest() {
        const HELD_COUNT: usize = 264;
        const UNHELD_COUNT: usize = 40;
        const SPILL_COUNT: usize = 20;

        let root = temp_root("long-chain-held-evict");
        let fp = fingerprint();
        let make_key = |idx: u64| {
            ColdCacheKey::chain(
                ColdGroup::DFlash2State,
                fp,
                None,
                &[1, 2, 3, 4],
                &[idx],
                0,
                0,
            )
        };

        let sample = state_object(make_key(0), vec![256]);
        let obj_size = state_object_bytes(&sample.layout, &sample.label);
        // Exact quota for HELD_COUNT + UNHELD_COUNT entries so every subsequent
        // spill must evict one unheld oldest entry while skipping all 264 held keys.
        let quota = obj_size * ((HELD_COUNT + UNHELD_COUNT) as u64);
        let manager = ColdCacheManager::open_at(root.clone(), quota, 0, 4).unwrap();

        let mut held_vec = Vec::with_capacity(HELD_COUNT);
        for i in 0..HELD_COUNT {
            let obj = state_object(make_key(i as u64), vec![256]);
            held_vec.push(obj.key);
            assert!(persist_tracked(&manager.shared, || persist_state(
                &manager.shared,
                &obj,
                MakeRoom::Evict
            )));
            assert!(manager.set_modified(&obj.key, (i as u128 + 1) * 1_000));
        }

        let mut unheld_vec = Vec::with_capacity(UNHELD_COUNT);
        for i in 0..UNHELD_COUNT {
            let obj = state_object(make_key((10_000 + i) as u64), vec![256]);
            unheld_vec.push(obj.key);
            assert!(persist_tracked(&manager.shared, || persist_state(
                &manager.shared,
                &obj,
                MakeRoom::Evict
            )));
            // Strictly newer than all held entries so eviction MUST respect the hold set,
            // and strictly ordered among unheld entries so the oldest SPILL_COUNT go first.
            assert!(manager.set_modified(&obj.key, ((1_000 + i) as u128) * 1_000_000));
        }
        assert_eq!(manager.total_bytes(), quota);

        let hold = manager.hold_keys(held_vec.clone());
        let mut spilled = Vec::with_capacity(SPILL_COUNT);
        for i in 0..SPILL_COUNT {
            let obj = state_object(make_key((20_000 + i) as u64), vec![256]);
            spilled.push(obj.key);
            assert!(
                persist_tracked(&manager.shared, || persist_state(
                    &manager.shared,
                    &obj,
                    MakeRoom::Evict
                )),
                "spill {i} must succeed by evicting an unheld entry"
            );
        }
        drop(hold);

        for (i, key) in held_vec.iter().enumerate() {
            assert!(
                manager.contains_in(key, ColdGroup::DFlash2State),
                "held key {i} must never be evicted"
            );
        }
        for (i, key) in unheld_vec[..SPILL_COUNT].iter().enumerate() {
            assert!(
                !manager.contains_in(key, ColdGroup::DFlash2State),
                "oldest unheld key {i} must be evicted first"
            );
        }
        for (i, key) in unheld_vec[SPILL_COUNT..].iter().enumerate() {
            assert!(
                manager.contains_in(key, ColdGroup::DFlash2State),
                "newer unheld key {} must survive",
                SPILL_COUNT + i
            );
        }
        for (i, key) in spilled.iter().enumerate() {
            assert!(
                manager.contains_in(key, ColdGroup::DFlash2State),
                "spilled key {i} must be present"
            );
        }
        assert_eq!(manager.total_bytes(), quota);

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn relabel_aborts_commit_when_key_removed_or_identity_changed_mid_flight() {
        let root = temp_root("state-relabel-commit-abort");
        let fp = fingerprint();
        let manager = ColdCacheManager::open_at(root.clone(), 8 << 20, 0, 4).unwrap();
        let (tx, rx) = mpsc::channel();
        let (rtx, rrx) = mpsc::channel();

        // 1. Concurrent `remove(&key)` AFTER source was opened and temp file
        //    was written + synced, right before rename: commit must abort,
        //    unlink temp, leave canonical path absent and de-indexed, and NOT
        //    poison tracked writes.
        let key1 = state_key(95);
        let mut obj1 = state_object(key1, vec![4096, 1024]);
        obj1.label.checkpoint = true;
        let layout1 = obj1.layout.clone();
        let promoted1 = ColdStateLabel {
            checkpoint: false,
            last_used: 101,
            ..obj1.label.clone()
        };
        manager
            .enqueue_state(obj1, MakeRoom::Evict, tx.clone())
            .unwrap();
        assert!(matches!(landed(&rx), Landed::State { ok: true, .. }));
        let path1 = root.join(object_file_name(&key1, ColdGroup::DFlash2State));
        assert!(path1.exists());
        assert!(manager.contains_in(&key1, ColdGroup::DFlash2State));

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let release_rx = Mutex::new(release_rx);
        manager.set_relabel_before_commit_hook_for_test(Some(Box::new(move || {
            let _ = entered_tx.send(());
            let _ = release_rx.lock().unwrap().recv();
        })));
        manager
            .enqueue_state_relabel(
                ColdStateRelabel {
                    key: key1,
                    fingerprint: fp,
                    layout: layout1,
                    label: promoted1,
                },
                MakeRoom::Evict,
                rtx.clone(),
            )
            .unwrap();
        entered_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("writer reached pre-commit hook");
        assert!(manager.remove(&key1), "concurrent remove must succeed");
        assert!(!path1.exists());
        assert!(!manager.contains_in(&key1, ColdGroup::DFlash2State));
        let _ = release_tx.send(());

        let res1 = rrx
            .recv_timeout(Duration::from_secs(10))
            .expect("aborted relabel landing");
        manager.set_relabel_before_commit_hook_for_test(None);
        assert_eq!(
            res1,
            StateRelabelLanded {
                key: key1,
                ok: false,
                bytes: 0,
                preserved: false,
                replaced: false,
                committed_identity: None,
            }
        );
        assert!(
            !path1.exists(),
            "in-flight relabel must NOT recreate an explicitly removed file"
        );
        assert!(
            !manager.contains_in(&key1, ColdGroup::DFlash2State),
            "in-flight relabel must NOT re-insert a removed key into index.entries"
        );
        assert_eq!(manager.total_bytes(), 0);
        assert!(manager.takes_tracked_writes());
        let leftover_tmps: Vec<_> = fs::read_dir(&root)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(
            leftover_tmps.is_empty(),
            "aborted relabel must clean up its temp file"
        );

        // 2. Canonical file replaced with a different `FileIdentity` while
        //    index entry still exists: pre-commit identity check must abort
        //    commit without overwriting the replacement file.
        #[cfg(any(unix, windows))]
        {
            let key2 = state_key(96);
            let mut obj2 = state_object(key2, vec![4096, 1024]);
            obj2.label.checkpoint = true;
            let layout2 = obj2.layout.clone();
            let promoted2 = ColdStateLabel {
                checkpoint: false,
                last_used: 202,
                ..obj2.label.clone()
            };
            manager.enqueue_state(obj2, MakeRoom::Evict, tx).unwrap();
            assert!(matches!(landed(&rx), Landed::State { ok: true, .. }));
            let path2 = root.join(object_file_name(&key2, ColdGroup::DFlash2State));

            let (entered_tx, entered_rx) = mpsc::channel();
            let (release_tx, release_rx) = mpsc::channel();
            let release_rx = Mutex::new(release_rx);
            manager.set_relabel_before_commit_hook_for_test(Some(Box::new(move || {
                let _ = entered_tx.send(());
                let _ = release_rx.lock().unwrap().recv();
            })));
            manager
                .enqueue_state_relabel(
                    ColdStateRelabel {
                        key: key2,
                        fingerprint: fp,
                        layout: layout2,
                        label: promoted2,
                    },
                    MakeRoom::Evict,
                    rtx,
                )
                .unwrap();
            entered_rx
                .recv_timeout(Duration::from_secs(10))
                .expect("writer reached pre-commit hook for identity test");

            let sentinel_bytes = b"fresh-replacement-inode-contents";
            let swap_path = root.join("swap-identity-sentinel");
            fs::write(&swap_path, sentinel_bytes).unwrap();
            fs::rename(&swap_path, &path2).unwrap();
            let _ = release_tx.send(());

            let res2 = rrx
                .recv_timeout(Duration::from_secs(10))
                .expect("identity-mismatch relabel landing");
            manager.set_relabel_before_commit_hook_for_test(None);
            assert_eq!(
                res2,
                StateRelabelLanded {
                    key: key2,
                    ok: false,
                    bytes: 0,
                    preserved: false,
                    replaced: true,
                    committed_identity: None,
                }
            );
            assert_eq!(
                fs::read(&path2).unwrap(),
                sentinel_bytes,
                "aborted relabel must NOT overwrite a file whose FileIdentity changed"
            );
            assert!(manager.takes_tracked_writes());
            let leftover_tmps: Vec<_> = fs::read_dir(&root)
                .unwrap()
                .filter_map(|e| e.ok())
                .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
                .collect();
            assert!(
                leftover_tmps.is_empty(),
                "identity-aborted relabel must clean up its temp file"
            );
        }

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn verify_live_and_touch_preserves_index_and_quota_on_transient_stat_permission_denied() {
        use std::os::unix::fs::PermissionsExt;

        struct RestoreDirMode(PathBuf);
        impl Drop for RestoreDirMode {
            fn drop(&mut self) {
                let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o700));
            }
        }

        let root = temp_root("verify-live-transient-eacces");
        let fp = fingerprint();
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let key_a = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[10, 20, 30, 40], &[], 0, 0);
        let key_b = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[50, 60, 70, 80], &[], 0, 0);
        persist_block(&manager.shared, &block(key_a)).unwrap();
        let size_a = manager.total_bytes();
        persist_block(&manager.shared, &block(key_b)).unwrap();
        let total_before = manager.total_bytes();
        assert!(total_before > size_a);

        let name_a = object_file_name(&key_a, ColdGroup::Kv);
        let checks = [(key_a, ColdGroup::Kv), (key_b, ColdGroup::Kv)];

        {
            let _restore = RestoreDirMode(root.clone());
            fs::set_permissions(&root, fs::Permissions::from_mode(0o000)).unwrap();

            // Skip if running as root (CAP_DAC_OVERRIDE bypasses chmod 0o000).
            match manager.shared.root.stat_identity_result(&name_a) {
                Ok(_) => {
                    drop(_restore);
                    drop(manager);
                    let _ = fs::remove_dir_all(root);
                    return;
                }
                Err(err) => {
                    assert_eq!(
                        err.kind(),
                        std::io::ErrorKind::PermissionDenied,
                        "chmod 0o000 on cache root must yield PermissionDenied from stat_identity_result"
                    );
                }
            }

            let outcome = manager.verify_live_and_touch(&checks);
            assert!(
                outcome.missing.is_empty(),
                "transient PermissionDenied must NOT classify indexed keys as confirmed missing"
            );
            assert_eq!(
                outcome.unverified,
                vec![key_a, key_b],
                "transient PermissionDenied must classify keys as temporarily unverified"
            );
            assert!(!outcome.is_live());
        }

        // Once the transient permission error clears, BOTH entries must still
        // be indexed and charged against `total_bytes`.
        assert!(
            manager.contains_in(&key_a, ColdGroup::Kv),
            "transient stat error must NOT remove key_a from index.entries"
        );
        assert!(
            manager.contains_in(&key_b, ColdGroup::Kv),
            "transient stat error must NOT remove key_b from index.entries"
        );
        assert_eq!(
            manager.total_bytes(),
            total_before,
            "transient stat error must NOT subtract entry.size from total_bytes"
        );
        assert!(
            manager.verify_live_and_touch(&checks).is_live(),
            "once transient error clears, verify_live_and_touch must succeed again"
        );

        // Contrast: an actual `remove_file` (`ErrorKind::NotFound`) MUST prune
        // the missing entry and decrement `total_bytes`.
        fs::remove_file(root.join(&name_a)).unwrap();
        let after_unlink = manager.verify_live_and_touch(&checks);
        assert_eq!(after_unlink.missing, vec![key_a]);
        assert!(after_unlink.unverified.is_empty());
        assert!(!after_unlink.is_live());
        assert!(
            !manager.contains_in(&key_a, ColdGroup::Kv),
            "confirmed NotFound must prune stale index entry"
        );
        assert!(manager.contains_in(&key_b, ColdGroup::Kv));
        assert_eq!(
            manager.total_bytes(),
            total_before - size_a,
            "confirmed NotFound must subtract entry.size from total_bytes"
        );

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    /// Finding 2: When `relabel_state` opens a corrupt state file (corrupt
    /// header OR corrupt payload checksum) and a valid replacement file swaps
    /// onto the canonical path BEFORE header/checksum validation finishes,
    /// identity-checked cleanup MUST preserve the replacement file + its index
    /// entry and report `StateRelabelLanded { ok: false, replaced: true }`.
    #[cfg(any(unix, windows))]
    #[test]
    fn relabel_corrupt_source_swapped_with_replacement_preserves_replacement_and_index() {
        let root = temp_root("state-relabel-corrupt-swapped");
        let fp = fingerprint();
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();
        let layout = ColdStateLayout {
            boundary_tokens: 16,
            spans: vec![16],
            geometry: "gdn-1x1".to_string(),
        };
        let label = |checkpoint: bool, last_used: u64| ColdStateLabel {
            tokens: (0..16).collect(),
            extra_keys: Vec::new(),
            salt: 7,
            last_used,
            checkpoint,
        };

        for (case_name, corrupt_header) in [("corrupt-header", true), ("corrupt-checksum", false)] {
            let key = ColdCacheKey::chain(
                ColdGroup::DFlash2State,
                fp,
                None,
                &[if corrupt_header { 1 } else { 2 }; 16],
                &[],
                7,
                0,
            );
            let old_label = label(true, 1);
            let new_label = label(false, 2);
            let valid_payload = vec![0x5Au8; 16];
            let (tx, rx) = mpsc::channel();
            manager
                .enqueue_state(
                    ColdStateObject {
                        key,
                        fingerprint: fp,
                        layout: layout.clone(),
                        label: old_label.clone(),
                        payload: valid_payload.clone(),
                    },
                    MakeRoom::Evict,
                    tx,
                )
                .unwrap();
            let Landed::State { ok: true, .. } = rx.recv_timeout(Duration::from_secs(5)).unwrap()
            else {
                panic!("{case_name}: initial state write must succeed");
            };

            let canonical = root.join(object_file_name(&key, ColdGroup::DFlash2State));
            let valid_file_bytes = fs::read(&canonical).unwrap();

            // Corrupt the canonical file on disk (keeping its index entry live)
            // so `relabel_state` opens the corrupt file.
            if corrupt_header {
                fs::write(&canonical, b"not-a-valid-safetensors-header").unwrap();
            } else {
                let mut corrupted = valid_file_bytes.clone();
                let last = corrupted.len() - 1;
                corrupted[last] ^= 0xFF;
                fs::write(&canonical, &corrupted).unwrap();
            }

            // Prepare a valid replacement file with a DIFFERENT FileIdentity to
            // swap onto `canonical` after `open_existing` and BEFORE validation.
            let swap_path = root.join(format!("swap-valid-{case_name}"));
            fs::write(&swap_path, &valid_file_bytes).unwrap();
            let swap_src = swap_path.clone();
            let swap_dst = canonical.clone();
            manager.set_relabel_after_open_hook_for_test(Some(Box::new(move || {
                fs::rename(&swap_src, &swap_dst).expect("swap valid replacement onto canonical");
            })));

            let (rtx, rrx) = mpsc::channel();
            manager
                .enqueue_state_relabel(
                    ColdStateRelabel {
                        key,
                        fingerprint: fp,
                        layout: layout.clone(),
                        label: new_label,
                    },
                    MakeRoom::Refuse,
                    rtx,
                )
                .unwrap();
            let landed = rrx.recv_timeout(Duration::from_secs(5)).unwrap();
            manager.set_relabel_after_open_hook_for_test(None);

            assert_eq!(
                landed,
                StateRelabelLanded {
                    key,
                    ok: false,
                    bytes: 0,
                    preserved: false,
                    replaced: true,
                    committed_identity: None,
                },
                "{case_name}: swapped replacement must be reported as replaced=true"
            );
            assert_eq!(
                fs::read(&canonical).expect("replacement file must remain on disk"),
                valid_file_bytes,
                "{case_name}: corrupt relabel must NEVER unlink the replacement file"
            );
            assert!(
                manager.contains_in(&key, ColdGroup::DFlash2State),
                "{case_name}: replacement index entry must remain intact"
            );
            let mut read_back = vec![0u8; 16];
            assert!(
                manager
                    .load_state(key, fp, &layout, &[], &mut read_back)
                    .is_some(),
                "{case_name}: replacement file must remain readable via load_state"
            );
            assert_eq!(read_back, valid_payload);
            assert!(manager.takes_tracked_writes());
        }

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    /// Round 2 Finding 2: `remove_if_identity` removes only a canonical file
    /// carrying the exact expected `FileIdentity`, preserves a replacement file
    /// carrying a different `FileIdentity` (along with its index entry & quota),
    /// de-indexes a confirmed `NotFound`, and returns `Failed` (preserving file
    /// and index) on transient `PermissionDenied`.
    #[cfg(unix)]
    #[test]
    fn remove_if_identity_matches_exact_identity_preserves_replacement_and_handles_eacces() {
        use std::os::unix::fs::PermissionsExt;

        struct RestoreDirMode(PathBuf);
        impl Drop for RestoreDirMode {
            fn drop(&mut self) {
                let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o700));
            }
        }

        let root = temp_root("remove-if-identity");
        let fp = fingerprint();
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 2).unwrap();

        // 1. Matching identity: unlinks file, de-indexes key, and decrements total_bytes.
        let key1 = state_key(110);
        let obj1 = state_object(key1, vec![64]);
        let (tx, rx) = mpsc::channel();
        manager
            .enqueue_state(obj1, MakeRoom::Evict, tx.clone())
            .unwrap();
        assert!(matches!(landed(&rx), Landed::State { ok: true, .. }));
        let path1 = root.join(object_file_name(&key1, ColdGroup::DFlash2State));
        let id1 = manager
            .file_identity_for_test(&key1, ColdGroup::DFlash2State)
            .expect("key1 identity");
        assert!(manager.total_bytes() > 0);
        assert_eq!(
            manager.remove_if_identity(&key1, id1),
            RemoveIdentityOutcome::Removed
        );
        assert!(!path1.exists());
        assert!(!manager.contains_in(&key1, ColdGroup::DFlash2State));
        assert_eq!(manager.total_bytes(), 0);
        // Second call when already de-indexed returns AlreadyGoneOrReplaced.
        assert_eq!(
            manager.remove_if_identity(&key1, id1),
            RemoveIdentityOutcome::AlreadyGoneOrReplaced
        );

        // 2. Different-identity replacement: leaves replacement file and index 100% untouched.
        let key2 = state_key(111);
        let mut obj2_old = state_object(key2, vec![64]);
        obj2_old.payload.fill(0xAA);
        let layout2 = obj2_old.layout.clone();
        let label2_old = obj2_old.label.clone();
        manager
            .enqueue_state(obj2_old, MakeRoom::Evict, tx.clone())
            .unwrap();
        assert!(matches!(landed(&rx), Landed::State { ok: true, .. }));
        let old_id2 = manager
            .file_identity_for_test(&key2, ColdGroup::DFlash2State)
            .expect("old key2 identity");

        let mut obj2_new = state_object(key2, vec![64]);
        obj2_new.payload.fill(0xBB);
        obj2_new.label.last_used = label2_old.last_used + 1;
        let label2_new = obj2_new.label.clone();
        let payload2_new = obj2_new.payload.clone();
        manager
            .enqueue_state(obj2_new, MakeRoom::Evict, tx.clone())
            .unwrap();
        assert!(matches!(landed(&rx), Landed::State { ok: true, .. }));
        let new_id2 = manager
            .file_identity_for_test(&key2, ColdGroup::DFlash2State)
            .expect("new key2 identity");
        assert_ne!(old_id2, new_id2);
        let bytes_after_replace = manager.total_bytes();
        let path2 = root.join(object_file_name(&key2, ColdGroup::DFlash2State));

        assert_eq!(
            manager.remove_if_identity(&key2, old_id2),
            RemoveIdentityOutcome::AlreadyGoneOrReplaced,
            "stale FileIdentity must NOT delete replacement file or index entry"
        );
        assert!(path2.exists());
        assert!(manager.contains_in(&key2, ColdGroup::DFlash2State));
        assert_eq!(manager.total_bytes(), bytes_after_replace);
        let mut read_buf = vec![0u8; 64];
        assert_eq!(
            manager.load_state(key2, fp, &layout2, &[], &mut read_buf),
            Some(label2_new)
        );
        assert_eq!(read_buf, payload2_new);

        // 3. Confirmed NotFound: de-indexes stale key and returns AlreadyGoneOrReplaced.
        let key3 = state_key(112);
        let obj3 = state_object(key3, vec![64]);
        manager
            .enqueue_state(obj3, MakeRoom::Evict, tx.clone())
            .unwrap();
        assert!(matches!(landed(&rx), Landed::State { ok: true, .. }));
        let id3 = manager
            .file_identity_for_test(&key3, ColdGroup::DFlash2State)
            .expect("key3 identity");
        let path3 = root.join(object_file_name(&key3, ColdGroup::DFlash2State));
        fs::remove_file(&path3).unwrap();
        assert_eq!(
            manager.remove_if_identity(&key3, id3),
            RemoveIdentityOutcome::AlreadyGoneOrReplaced
        );
        assert!(!manager.contains_in(&key3, ColdGroup::DFlash2State));
        assert_eq!(manager.total_bytes(), bytes_after_replace);

        // 4. Transient PermissionDenied: returns Failed, preserves file & index,
        //    then succeeds with Removed once permissions return.
        {
            let _restore = RestoreDirMode(root.clone());
            fs::set_permissions(&root, fs::Permissions::from_mode(0o000)).unwrap();
            let name2 = object_file_name(&key2, ColdGroup::DFlash2State);
            if manager.shared.root.stat_identity_result(&name2).is_ok() {
                // Skip chmod assertion if running as root (CAP_DAC_OVERRIDE).
                drop(_restore);
                drop(manager);
                let _ = fs::remove_dir_all(root);
                return;
            }
            assert_eq!(
                manager.remove_if_identity(&key2, new_id2),
                RemoveIdentityOutcome::Failed,
                "transient PermissionDenied must return Failed without dropping index"
            );
        }
        assert!(path2.exists());
        assert!(manager.contains_in(&key2, ColdGroup::DFlash2State));
        assert_eq!(manager.total_bytes(), bytes_after_replace);
        assert_eq!(
            manager.remove_if_identity(&key2, new_id2),
            RemoveIdentityOutcome::Removed
        );
        assert!(!path2.exists());
        assert!(!manager.contains_in(&key2, ColdGroup::DFlash2State));
        assert_eq!(manager.total_bytes(), 0);

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn batched_blocks_commit_in_fifo_order_and_drain_after_flush() {
        let root = temp_root("batched-fifo-drain");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 32).unwrap();

        let pause = manager.pause_writer_for_test().unwrap();
        let mut expected_keys = Vec::new();
        for i in 0..12u32 {
            let toks = vec![i, i + 1000, i + 2000, i + 3000];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            assert!(manager.enqueue(candidate).unwrap());
            expected_keys.push(key);
        }
        drop(pause);

        assert!(
            manager.drain(Duration::from_secs(10)),
            "drain must return true only after all batched blocks are flushed and committed"
        );
        let log = manager.shared.commit_log.lock().unwrap().clone();
        assert_eq!(
            log, expected_keys,
            "batched blocks must commit in exact FIFO order"
        );
        for key in &expected_keys {
            assert!(manager.contains(key));
            let loaded = manager
                .load(*key, fingerprint())
                .expect("load committed block");
            assert_eq!(loaded.key, *key);
        }
        let stats = manager.stats();
        assert_eq!(stats.write_errors, 0);
        assert!(stats.bytes_written > 0);
        assert_eq!(manager.shared.queued_blocks.load(Ordering::Acquire), 0);

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn batched_sync_payload_fault_fails_block_and_aborts_subsequent_tracked_writes() {
        let root = temp_root("batched-sync-fault");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 32).unwrap();

        let assert_no_tmp_files = |label: &str| {
            let leftovers: Vec<String> = fs::read_dir(&root)
                .unwrap()
                .flatten()
                .filter_map(|e| e.file_name().into_string().ok())
                .filter(|name| is_cold_cache_temp_file(name))
                .collect();
            assert!(
                leftovers.is_empty(),
                "{label}: failed batched sync must unlink all temp files, found {leftovers:?}"
            );
        };

        // 1. Untracked multi-block batch: inject SyncPayload failure on the 2nd block (idx 1).
        //    Block 0 and blocks 2..4 commit; block 1 fails, bumps write_errors, fails drain(),
        //    and leaves no temp file or published entry for block 1.
        let mut sync_calls = 0usize;
        *manager.shared.persist_fault_hook.lock().unwrap() = Some(Box::new(move |stage| {
            if stage == PersistFaultStage::SyncPayload {
                sync_calls += 1;
                if sync_calls == 2 {
                    return Err(std::io::Error::other("injected batched sync_payload EIO"));
                }
            }
            Ok(())
        }));

        let pause = manager.pause_writer_for_test().unwrap();
        let mut untracked_keys = Vec::new();
        for i in 0..4u32 {
            let toks = vec![i + 10, i + 110, i + 210, i + 310];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            assert!(manager.enqueue(candidate).unwrap());
            untracked_keys.push(key);
        }
        drop(pause);

        assert!(
            !manager.drain(Duration::from_secs(10)),
            "drain must return false when a block in the batch fails sync_payload"
        );
        *manager.shared.persist_fault_hook.lock().unwrap() = None;

        assert_eq!(manager.stats().write_errors, 1);
        assert!(manager.contains(&untracked_keys[0]));
        assert!(
            !manager.contains(&untracked_keys[1]),
            "block whose sync_payload failed must not be published"
        );
        assert!(manager.contains(&untracked_keys[2]));
        assert!(manager.contains(&untracked_keys[3]));
        assert_no_tmp_files("untracked batch sync fault");

        // 2. Tracked multi-block batch: inject non-space SyncPayload failure on the 2nd tracked
        //    block (idx 1). Block 0 must commit (`ok == true`), block 1 must fail (`ok == false`)
        //    and poison `tracked_failed`, and blocks 2 & 3 in the SAME batch must fail (`ok == false`)
        //    WITHOUT publishing or leaving temp files!
        let mut tracked_sync_calls = 0usize;
        *manager.shared.persist_fault_hook.lock().unwrap() = Some(Box::new(move |stage| {
            if stage == PersistFaultStage::SyncPayload {
                tracked_sync_calls += 1;
                if tracked_sync_calls == 2 {
                    return Err(std::io::Error::other(
                        "injected tracked batched sync_payload EIO",
                    ));
                }
            }
            Ok(())
        }));

        let (tx, rx) = mpsc::channel();
        let pause = manager.pause_writer_for_test().unwrap();
        let mut tracked_keys = Vec::new();
        for i in 0..4u32 {
            let toks = vec![i + 50, i + 150, i + 250, i + 350];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fingerprint(), None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            assert!(
                manager
                    .send_before(
                        WriteJob::Tracked(Box::new(TrackedBlock {
                            block: candidate,
                            room: MakeRoom::Evict,
                            done: tx.clone(),
                        })),
                        Instant::now() + Duration::from_secs(5),
                    )
                    .unwrap()
            );
            tracked_keys.push(key);
        }
        drop(pause);

        let mut landings = Vec::new();
        for _ in 0..4 {
            match landed(&rx) {
                Landed::Block { key, ok } => landings.push((key, ok)),
                other => panic!("expected Landed::Block, got {other:?}"),
            }
        }
        assert!(
            !manager.drain(Duration::from_secs(10)),
            "drain must return false after tracked batch sync failure"
        );
        *manager.shared.persist_fault_hook.lock().unwrap() = None;

        assert_eq!(
            landings,
            vec![
                (tracked_keys[0], true),
                (tracked_keys[1], false),
                (tracked_keys[2], false),
                (tracked_keys[3], false),
            ],
            "tracked batch must commit blocks before the fault and fail the faulted + all subsequent tracked blocks in FIFO order"
        );
        assert!(manager.contains(&tracked_keys[0]));
        assert!(!manager.contains(&tracked_keys[1]));
        assert!(
            !manager.contains(&tracked_keys[2]),
            "subsequent tracked block in same batch must not be published after non-space sync fault"
        );
        assert!(
            !manager.contains(&tracked_keys[3]),
            "subsequent tracked block in same batch must not be published after non-space sync fault"
        );
        assert!(
            !manager.takes_tracked_writes(),
            "non-space sync_payload fault in batch must set tracked_failed"
        );
        assert_eq!(
            manager.stats().write_errors,
            1 + 3,
            "1 untracked + 3 tracked failures must be counted in write_errors"
        );
        assert_no_tmp_files("tracked batch sync fault");

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn batched_tracked_sync_fault_at_full_quota_preserves_entries_for_later_discarded_writes() {
        let fp = fingerprint();
        let make_block = |base: u32| {
            let toks = vec![base, base + 100, base + 200, base + 300];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            (key, candidate)
        };
        let (_, sample) = make_block(1);
        let block_bytes = encode_block(&sample).unwrap().len() as u64;

        let assert_no_tmp_files = |root: &Path, label: &str| {
            let leftovers: Vec<String> = fs::read_dir(root)
                .unwrap()
                .flatten()
                .filter_map(|e| e.file_name().into_string().ok())
                .filter(|name| is_cold_cache_temp_file(name))
                .collect();
            assert!(
                leftovers.is_empty(),
                "{label}: leftover temp files found: {leftovers:?}"
            );
        };

        // Case 1: Cache is 100% full at quota (3/3 blocks). Enqueue 3 tracked `MakeRoom::Evict`
        // writes in a single queued burst and fail the 1st write's `SyncPayload` with a non-space
        // error. Only the 1st write may evict 1 LRU entry (`seed[0]`); the 2nd and 3rd tracked
        // writes must see `tracked_failed` BEFORE evicting `seed[1]` or `seed[2]`.
        {
            let root = temp_root("batched-full-quota-no-spurious-evict");
            let manager = ColdCacheManager::open_at(root.clone(), block_bytes * 3, 0, 32).unwrap();

            let mut seed_keys = Vec::new();
            for i in 0..3u32 {
                let (key, blk) = make_block(10 + i);
                assert_eq!(encode_block(&blk).unwrap().len() as u64, block_bytes);
                assert!(manager.enqueue(blk).unwrap());
                assert!(manager.drain(Duration::from_secs(10)));
                seed_keys.push(key);
                // Ensure strictly increasing `last_access` so `seed_keys[0]` is strictly LRU.
                std::thread::sleep(Duration::from_millis(5));
            }
            assert_eq!(manager.total_bytes(), block_bytes * 3);
            assert_eq!(manager.stats().evictions, 0);

            let mut sync_calls = 0usize;
            *manager.shared.persist_fault_hook.lock().unwrap() = Some(Box::new(move |stage| {
                if stage == PersistFaultStage::SyncPayload {
                    sync_calls += 1;
                    if sync_calls == 1 {
                        return Err(std::io::Error::other(
                            "injected first tracked sync_payload EIO at full quota",
                        ));
                    }
                }
                Ok(())
            }));

            let (tx, rx) = mpsc::channel();
            let pause = manager.pause_writer_for_test().unwrap();
            let mut tracked_keys = Vec::new();
            for i in 0..3u32 {
                let (key, blk) = make_block(50 + i);
                assert_eq!(encode_block(&blk).unwrap().len() as u64, block_bytes);
                assert!(
                    manager
                        .send_before(
                            WriteJob::Tracked(Box::new(TrackedBlock {
                                block: blk,
                                room: MakeRoom::Evict,
                                done: tx.clone(),
                            })),
                            Instant::now() + Duration::from_secs(5),
                        )
                        .unwrap()
                );
                tracked_keys.push(key);
            }
            drop(pause);

            let mut landings = Vec::new();
            for _ in 0..3 {
                match landed(&rx) {
                    Landed::Block { key, ok } => landings.push((key, ok)),
                    other => panic!("expected Landed::Block, got {other:?}"),
                }
            }
            assert!(!manager.drain(Duration::from_secs(10)));
            *manager.shared.persist_fault_hook.lock().unwrap() = None;

            assert_eq!(
                landings,
                vec![
                    (tracked_keys[0], false),
                    (tracked_keys[1], false),
                    (tracked_keys[2], false),
                ],
                "first write fails sync and poisons tracked_failed; later tracked writes must fail"
            );
            assert!(!manager.takes_tracked_writes());
            for key in &tracked_keys {
                assert!(
                    !manager.contains(key),
                    "failed/discarded tracked write must not be published"
                );
            }
            assert_eq!(
                manager.stats().evictions,
                1,
                "only the first attempted write may evict; later discarded tracked writes must evict nothing"
            );
            assert!(!manager.contains(&seed_keys[0]));
            for surviving in &seed_keys[1..] {
                assert!(
                    manager.contains(surviving),
                    "durable entry needed only for later discarded writes must remain indexed"
                );
                let loaded = manager.load(*surviving, fp).expect(
                    "durable entry needed only for later discarded writes must stay readable",
                );
                assert_eq!(loaded.key, *surviving);
            }
            assert_eq!(manager.total_bytes(), block_bytes * 2);
            assert_no_tmp_files(&root, "full-quota batch sync fault");

            drop(manager);
            let _ = fs::remove_dir_all(root);
        }

        // Case 2: Cache has 1 free slot (2/3 blocks). Enqueue 3 tracked `MakeRoom::Evict` writes
        // in one burst: the 1st fits WITHOUT eviction while the 2nd & 3rd would require eviction.
        // Inject a non-space `SyncPayload` error on the 1st write; the 1st sub-batch must settle
        // and poison `tracked_failed` before the 2nd/3rd ever attempt eviction, leaving BOTH
        // pre-existing durable entries intact with 0 evictions.
        {
            let root = temp_root("batched-partial-quota-no-spurious-evict");
            let manager = ColdCacheManager::open_at(root.clone(), block_bytes * 3, 0, 32).unwrap();

            let mut seed_keys = Vec::new();
            for i in 0..2u32 {
                let (key, blk) = make_block(100 + i);
                assert!(manager.enqueue(blk).unwrap());
                assert!(manager.drain(Duration::from_secs(10)));
                seed_keys.push(key);
                std::thread::sleep(Duration::from_millis(5));
            }
            assert_eq!(manager.total_bytes(), block_bytes * 2);

            let mut sync_calls = 0usize;
            *manager.shared.persist_fault_hook.lock().unwrap() = Some(Box::new(move |stage| {
                if stage == PersistFaultStage::SyncPayload {
                    sync_calls += 1;
                    if sync_calls == 1 {
                        return Err(std::io::Error::other(
                            "injected first tracked sync_payload EIO before deferred evictions",
                        ));
                    }
                }
                Ok(())
            }));

            let (tx, rx) = mpsc::channel();
            let pause = manager.pause_writer_for_test().unwrap();
            let mut tracked_keys = Vec::new();
            for i in 0..3u32 {
                let (key, blk) = make_block(150 + i);
                assert!(
                    manager
                        .send_before(
                            WriteJob::Tracked(Box::new(TrackedBlock {
                                block: blk,
                                room: MakeRoom::Evict,
                                done: tx.clone(),
                            })),
                            Instant::now() + Duration::from_secs(5),
                        )
                        .unwrap()
                );
                tracked_keys.push(key);
            }
            drop(pause);

            let mut landings = Vec::new();
            for _ in 0..3 {
                match landed(&rx) {
                    Landed::Block { key, ok } => landings.push((key, ok)),
                    other => panic!("expected Landed::Block, got {other:?}"),
                }
            }
            assert!(!manager.drain(Duration::from_secs(10)));
            *manager.shared.persist_fault_hook.lock().unwrap() = None;

            assert_eq!(
                landings,
                vec![
                    (tracked_keys[0], false),
                    (tracked_keys[1], false),
                    (tracked_keys[2], false),
                ]
            );
            assert!(!manager.takes_tracked_writes());
            assert_eq!(
                manager.stats().evictions,
                0,
                "deferred evicting writes must see tracked_failed before evicting any durable entry"
            );
            for surviving in &seed_keys {
                assert!(manager.contains(surviving));
                let loaded = manager
                    .load(*surviving, fp)
                    .expect("pre-existing durable entry must stay readable");
                assert_eq!(loaded.key, *surviving);
            }
            assert_eq!(manager.total_bytes(), block_bytes * 2);
            assert_no_tmp_files(&root, "partial-quota batch sync fault");

            drop(manager);
            let _ = fs::remove_dir_all(root);
        }
    }

    #[test]
    fn batched_shrinking_replacement_fault_cannot_exceed_quota() {
        let root = temp_root("batch-shrinking-replace-quota");
        let fp = fingerprint();

        let make_sized_block =
            |key: ColdCacheKey, toks: Vec<u32>, layer_bytes: usize| ColdCacheBlock {
                key,
                fingerprint: fp,
                tokens: toks,
                layout: ColdCacheLayout {
                    block_size: 4,
                    num_layers: 1,
                    num_kv_heads: 1,
                    head_size: 4,
                    cache_dtype: "f16".to_string(),
                    key_bytes_per_layer: layer_bytes,
                    value_bytes_per_layer: layer_bytes,
                },
                layers: vec![ColdLayerBlock {
                    keys: vec![0x33u8; layer_bytes],
                    values: vec![0x44u8; layer_bytes],
                }],
            };

        let k_big = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[810, 811, 812, 813], &[], 0, 0);
        let k_pad = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[820, 821, 822, 823], &[], 0, 0);
        let k_new = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &[830, 831, 832, 833], &[], 0, 0);

        let big_blk = make_sized_block(k_big, vec![810, 811, 812, 813], 4096);
        let small_replace_blk = make_sized_block(k_big, vec![810, 811, 812, 813], 512);
        let pad_blk = make_sized_block(k_pad, vec![820, 821, 822, 823], 1024);
        let new_blk = make_sized_block(k_new, vec![830, 831, 832, 833], 2560);

        let big_bytes = encode_block(&big_blk).unwrap().len() as u64;
        let small_bytes = encode_block(&small_replace_blk).unwrap().len() as u64;
        let pad_bytes = encode_block(&pad_blk).unwrap().len() as u64;
        let new_bytes = encode_block(&new_blk).unwrap().len() as u64;
        assert!(small_bytes + new_bytes <= big_bytes);

        // Quota fits `big + pad` exactly, so `new_blk` only fits without eviction if
        // `small_replace_blk`'s uncommitted savings were prematurely spent.
        let quota = big_bytes + pad_bytes;
        let manager = ColdCacheManager::open_at(root.clone(), quota, 0, 8).unwrap();
        assert!(manager.enqueue(big_blk).unwrap());
        assert!(manager.enqueue(pad_blk).unwrap());
        assert!(manager.drain(Duration::from_secs(5)));
        assert_eq!(manager.total_bytes(), quota);

        // Hold both seeded entries so `MakeRoom::Evict` on `k_new` cannot evict them;
        // if `k_new` is wrongly admitted on `small_replace_blk`'s uncommitted savings,
        // `total_bytes` would exceed `quota` after `small_replace_blk` fails `SyncPayload`.
        let _hold = manager.hold_keys(vec![k_big, k_pad]);

        let sync_calls = Arc::new(AtomicUsize::new(0));
        let sync_calls_hook = Arc::clone(&sync_calls);
        *manager.shared.persist_fault_hook.lock().unwrap() = Some(Box::new(move |stage| {
            if stage == PersistFaultStage::SyncPayload
                && sync_calls_hook.fetch_add(1, Ordering::AcqRel) == 0
            {
                return Err(std::io::Error::other(
                    "injected shrinking-replacement sync fail",
                ));
            }
            Ok(())
        }));

        let pause = manager.pause_writer_for_test().unwrap();
        assert!(manager.enqueue(small_replace_blk).unwrap());
        assert!(manager.enqueue(new_blk).unwrap());
        drop(pause);

        assert!(!manager.drain(Duration::from_secs(5)));
        *manager.shared.persist_fault_hook.lock().unwrap() = None;
        assert!(
            manager.total_bytes() <= quota,
            "cache total_bytes ({}) must never exceed quota ({quota}) after a failed shrinking replacement",
            manager.total_bytes()
        );
        assert!(
            !manager.contains(&k_new),
            "new write must not commit over quota using uncommitted replacement savings"
        );
        assert_eq!(manager.total_bytes(), quota);
        assert!(manager.load(k_big, fp).is_some());
        assert!(manager.load(k_pad, fp).is_some());
        let leftovers: Vec<_> = fs::read_dir(&root)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(
            leftovers.is_empty(),
            "no .tmp leftovers expected after shrinking replacement fault: {leftovers:?}"
        );

        drop(_hold);
        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(windows)]
    #[test]
    fn windows_batched_flush_542kib_throughput_and_durability() {
        // Measure real Windows NVMe throughput of 64 × ~542 KiB KV blocks with genuine
        // `FlushFileBuffers` (`file.sync_all()`) batched across `WindowsFlushPool`.
        const NUM_BLOCKS: usize = 64;
        const NUM_LAYERS: u32 = 4;
        const LAYER_BYTES: usize = 68 * 1024; // 4 layers × 2 × 68 KiB = 544 KiB (~542 KiB Inkling2 block)

        let root = temp_root("windows-batched-flush-bench");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, NUM_BLOCKS).unwrap();
        let fp = fingerprint();

        let mut blocks_to_write = Vec::with_capacity(NUM_BLOCKS);
        let mut keys = Vec::with_capacity(NUM_BLOCKS);
        for i in 0..NUM_BLOCKS {
            let toks: Vec<u32> = (0..16u32).map(|t| (i as u32) * 100 + t).collect();
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, i);
            let layout = ColdCacheLayout {
                block_size: 16,
                num_layers: NUM_LAYERS,
                num_kv_heads: 4,
                head_size: 128,
                cache_dtype: "Int8".to_string(),
                key_bytes_per_layer: LAYER_BYTES,
                value_bytes_per_layer: LAYER_BYTES,
            };
            let layers = (0..NUM_LAYERS)
                .map(|l| ColdLayerBlock {
                    keys: vec![((i + l as usize) & 0xFF) as u8; LAYER_BYTES],
                    values: vec![((i * 3 + l as usize) & 0xFF) as u8; LAYER_BYTES],
                })
                .collect();
            keys.push(key);
            blocks_to_write.push(ColdCacheBlock {
                key,
                fingerprint: fp,
                tokens: toks,
                layout,
                layers,
            });
        }

        // Warm up the lazy Windows flush worker pool with a tiny 2-block batch so
        // the timed 64-block measurement reflects steady-state chain persistence.
        {
            let pause = manager.pause_writer_for_test().unwrap();
            for w in 0..2u32 {
                let toks = vec![900_000 + w, 900_100 + w, 900_200 + w, 900_300 + w];
                let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
                let mut candidate = block(key);
                candidate.tokens = toks;
                assert!(manager.enqueue(candidate).unwrap());
            }
            drop(pause);
            assert!(manager.drain(Duration::from_secs(10)));
        }

        let pause = manager.pause_writer_for_test().unwrap();
        for blk in blocks_to_write {
            assert!(
                manager
                    .send_before(
                        WriteJob::Block(blk),
                        Instant::now() + Duration::from_secs(10)
                    )
                    .unwrap()
            );
        }
        let start = Instant::now();
        drop(pause);
        assert!(
            manager.drain(Duration::from_secs(30)),
            "all 64 blocks must flush and commit cleanly"
        );
        let elapsed = start.elapsed();
        let blks_per_sec = NUM_BLOCKS as f64 / elapsed.as_secs_f64();
        eprintln!(
            "[bench] Windows batched FlushFileBuffers ({NUM_BLOCKS} × ~544 KiB blocks): {:.2} ms ({:.1} blks/s)",
            elapsed.as_secs_f64() * 1000.0,
            blks_per_sec
        );

        let stats = manager.stats();
        assert_eq!(stats.write_errors, 0);
        assert_eq!(stats.enqueued, (NUM_BLOCKS + 2) as u64);
        assert!(manager.load(keys[0], fp).is_some());
        assert!(manager.load(keys[NUM_BLOCKS - 1], fp).is_some());

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(windows)]
    #[test]
    fn windows_in_flight_batch_bounds_live_staging_to_queue_depth() {
        let root = temp_root("windows-batch-staging-bound");
        let queue_depth = 4usize;
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, queue_depth).unwrap();
        let fp = fingerprint();

        let make_block = |id: u32| {
            let toks = vec![id, id + 10_000, id + 20_000, id + 30_000];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            (key, candidate)
        };

        // Case 1: 3-block batch in flight out of queue_depth=4 -> producer can
        // refill at most 1 block (3 + 1 == 4); the next enqueue must return
        // Ok(false) (Full) and succeed again once the batch finishes.
        let (entered_tx, entered_rx) = mpsc::sync_channel::<()>(1);
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let gate = Mutex::new(Some((entered_tx, release_rx)));
        *manager.shared.persist_fault_hook.lock().unwrap() = Some(Box::new(move |stage| {
            if stage == PersistFaultStage::SyncPayload
                && let Some((entered, release)) = gate.lock().unwrap().take()
            {
                let _ = entered.send(());
                let _ = release.recv();
            }
            Ok(())
        }));

        let pause = manager.pause_writer_for_test().unwrap();
        let mut keys = Vec::new();
        for i in 0..3u32 {
            let (key, blk) = make_block(100 + i);
            assert!(manager.enqueue(blk).unwrap());
            keys.push(key);
        }
        drop(pause);

        entered_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("3-block Windows batch must reach SyncPayload");
        assert_eq!(
            manager.shared.queued_blocks.load(Ordering::Acquire),
            3,
            "all 3 in-flight batched blocks must remain charged to queued_blocks"
        );
        assert!(manager.has_block_room());

        // 1 queued block fills the remaining slot (3 in-flight + 1 queued == 4).
        let (k3, b3) = make_block(103);
        assert!(
            manager.enqueue(b3).unwrap(),
            "4th live block (3 in-flight + 1 queued) must fit queue_depth=4"
        );
        keys.push(k3);
        assert!(!manager.has_block_room());
        assert_eq!(manager.shared.queued_blocks.load(Ordering::Acquire), 4);

        // 5th live block would exceed queue_depth and must be refused immediately.
        let drops_before = manager.stats().queue_drops;
        let (k4, b4) = make_block(104);
        assert!(
            !manager.enqueue(b4).unwrap(),
            "enqueue must return Ok(false) once in_flight + queued == queue_depth"
        );
        assert_eq!(manager.stats().queue_drops, drops_before + 1);

        // Unblock the batch; once drained, queued_blocks returns to 0 and k4 fits.
        drop(release_tx);
        assert!(manager.drain(Duration::from_secs(10)));
        *manager.shared.persist_fault_hook.lock().unwrap() = None;
        assert_eq!(manager.shared.queued_blocks.load(Ordering::Acquire), 0);
        assert!(manager.has_block_room());

        let (_, b4_retry) = make_block(104);
        assert!(
            manager.enqueue(b4_retry).unwrap(),
            "enqueue must succeed again after the in-flight batch completes"
        );
        keys.push(k4);
        assert!(manager.drain(Duration::from_secs(10)));
        assert_eq!(manager.shared.queued_blocks.load(Ordering::Acquire), 0);

        // Case 2: full-depth 4-block batch in flight out of queue_depth=4 ->
        // even the very first refill enqueue returns Ok(false), while `drain()`
        // still admits its Barrier without deadlocking once the batch finishes.
        let (entered2_tx, entered2_rx) = mpsc::sync_channel::<()>(1);
        let (release2_tx, release2_rx) = mpsc::channel::<()>();
        let gate2 = Mutex::new(Some((entered2_tx, release2_rx)));
        *manager.shared.persist_fault_hook.lock().unwrap() = Some(Box::new(move |stage| {
            if stage == PersistFaultStage::SyncPayload
                && let Some((entered, release)) = gate2.lock().unwrap().take()
            {
                let _ = entered.send(());
                let _ = release.recv();
            }
            Ok(())
        }));

        let pause2 = manager.pause_writer_for_test().unwrap();
        for i in 0..4u32 {
            let (key, blk) = make_block(200 + i);
            assert!(manager.enqueue(blk).unwrap());
            keys.push(key);
        }
        drop(pause2);

        entered2_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("4-block Windows batch must reach SyncPayload");
        assert_eq!(
            manager.shared.queued_blocks.load(Ordering::Acquire),
            queue_depth
        );
        assert!(!manager.has_block_room());
        let (_, overflow) = make_block(204);
        assert!(
            !manager.enqueue(overflow).unwrap(),
            "full-depth in-flight batch must reject any refill block"
        );

        // Release from a background thread while `drain()` admits its Barrier
        // against `queued_blocks == queue_depth`.
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            drop(release2_tx);
        });
        assert!(
            manager.drain(Duration::from_secs(10)),
            "drain barrier must never deadlock while an in-flight batch holds queue_depth slots"
        );
        *manager.shared.persist_fault_hook.lock().unwrap() = None;
        assert_eq!(manager.shared.queued_blocks.load(Ordering::Acquire), 0);
        for key in &keys {
            assert!(manager.load(*key, fp).is_some());
        }

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn segmented_batch_write_rotate_and_coalesced_restore_roundtrip() {
        let root = temp_root("segmented-batch-rotate-roundtrip");
        let fp = fingerprint();
        let manager = ColdCacheManager::open_at_with_mode(
            root.clone(),
            64 * 1024 * 1024,
            0,
            32,
            ColdStorageMode::Segmented {
                segment_bytes: 128 * 1024, // 128 KiB -> forces rotation across multiple segments
            },
        )
        .unwrap();

        let make_block = |id: u32| {
            let toks = vec![id, id + 1000, id + 2000, id + 3000];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            for layer in &mut candidate.layers {
                for (i, b) in layer.keys.iter_mut().enumerate() {
                    *b = ((id as usize + i) & 0xFF) as u8;
                }
                for (i, b) in layer.values.iter_mut().enumerate() {
                    *b = ((id as usize * 7 + i) & 0xFF) as u8;
                }
            }
            (key, candidate)
        };

        // Pause writer to force multi-block `pwritev` batching.
        let pause = manager.pause_writer_for_test().unwrap();
        let mut expected = Vec::new();
        for i in 0..24u32 {
            let (key, blk) = make_block(i);
            assert!(manager.enqueue(blk.clone()).unwrap());
            expected.push((key, blk));
        }
        drop(pause);
        assert!(manager.drain(Duration::from_secs(10)));
        assert_eq!(manager.stats().write_errors, 0);

        let entries: Vec<String> = fs::read_dir(&root)
            .unwrap()
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .collect();
        let seg_files: Vec<&String> = entries
            .iter()
            .filter(|n| segment::parse_segment_file_name(n).is_some())
            .collect();
        let legacy_files: Vec<&String> = entries
            .iter()
            .filter(|n| parse_object_name(n).is_some())
            .collect();
        assert!(
            seg_files.len() >= 2,
            "expected rotation across >=2 .coldseg files, got {:?}",
            seg_files
        );
        assert!(
            legacy_files.is_empty(),
            "segmented KV mode must not emit per-block .safetensors files: {:?}",
            legacy_files
        );

        // Single-block `load()` roundtrip.
        for (key, orig) in &expected {
            let got = manager.load(*key, fp).expect("segmented load hit");
            assert_eq!(got.tokens, orig.tokens);
            assert_eq!(got.layers, orig.layers);
        }

        // Coalesced `preadv` restore-run roundtrip.
        let all_keys: Vec<ColdCacheKey> = expected.iter().map(|(k, _)| *k).collect();
        let mut cursor = 0usize;
        let mut max_run = 0usize;
        while cursor < all_keys.len() {
            let run = manager.load_restore_run(&all_keys[cursor..], fp, GIB, 16 << 20);
            assert!(!run.is_empty());
            max_run = max_run.max(run.len());
            for blk_opt in run {
                let got = blk_opt.expect("coalesced restore block hit");
                assert_eq!(got.tokens, expected[cursor].1.tokens);
                assert_eq!(got.layers, expected[cursor].1.layers);
                cursor += 1;
            }
        }
        assert!(
            max_run >= 2,
            "expected contiguous segment keys to coalesce into multi-block preadv (max_run={max_run})"
        );

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn segmented_restart_recovery_and_torn_tail_truncation() {
        let root = temp_root("segmented-restart-torn-tail");
        let fp = fingerprint();
        let mode = ColdStorageMode::Segmented {
            segment_bytes: 512 * 1024,
        };

        let make_block = |id: u32| {
            let toks = vec![id + 1, id + 2, id + 3, id + 4];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            (key, candidate)
        };

        let mut keys = Vec::new();
        {
            let manager =
                ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 16, mode)
                    .unwrap();
            for i in 0..6u32 {
                let (key, blk) = make_block(i);
                assert!(manager.enqueue(blk).unwrap());
                keys.push(key);
            }
            assert!(manager.drain(Duration::from_secs(10)));
        }

        // Corrupt the final 16 KiB record's payload bytes inside the segment
        // to simulate a mid-payload power-loss tear before fsync.
        let seg_path = fs::read_dir(&root)
            .unwrap()
            .filter_map(|e| e.ok())
            .find(|e| {
                e.file_name()
                    .to_str()
                    .and_then(segment::parse_segment_file_name)
                    .is_some()
            })
            .expect("segment file present")
            .path();
        {
            let mut f = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&seg_path)
                .unwrap();
            let len = f.metadata().unwrap().len();
            assert!(len >= 32 * 1024);
            // Flip payload bytes inside the final 16 KiB slot (after the 128-byte header).
            let flip_off = len - (aligned_io::IO_ALIGN as u64) + 200;
            f.seek(SeekFrom::Start(flip_off)).unwrap();
            f.write_all(&[0xFF; 32]).unwrap();
            // Also append a truncated partial garbage tail after the file.
            f.seek(SeekFrom::End(0)).unwrap();
            f.write_all(&[0xAB; 512]).unwrap();
            f.sync_all().unwrap();
        }

        // Reopen: the first 5 committed blocks must recover intact; the torn
        // 6th block is dropped cleanly; a new write creates a fresh segment.
        let manager =
            ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 16, mode)
                .unwrap();
        for &key in &keys[..5] {
            assert!(
                manager.load(key, fp).is_some(),
                "committed prefix block must survive torn-tail recovery"
            );
        }
        assert!(
            manager.load(keys[5], fp).is_none(),
            "torn final record must be dropped during recovery"
        );

        let (fresh_key, fresh_blk) = make_block(99);
        assert!(manager.enqueue(fresh_blk).unwrap());
        assert!(manager.drain(Duration::from_secs(10)));
        assert!(manager.load(fresh_key, fp).is_some());

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn segmented_mixed_legacy_compat_and_supersede() {
        let root = temp_root("segmented-legacy-compat");
        let fp = fingerprint();
        let make_block = |id: u32, tag: u8| {
            let toks = vec![id, id + 10, id + 20, id + 30];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            candidate.layers[0].keys.fill(tag);
            (key, candidate)
        };

        let (k0, b0) = make_block(1, 0x11);
        let (k1, b1) = make_block(2, 0x22);
        {
            // Seed legacy per-object `.safetensors` files.
            let legacy = ColdCacheManager::open_at(root.clone(), 64 * 1024 * 1024, 0, 8).unwrap();
            assert!(legacy.enqueue(b0).unwrap());
            assert!(legacy.enqueue(b1).unwrap());
            assert!(legacy.drain(Duration::from_secs(10)));
        }
        let legacy_k1_path = root.join(object_file_name(&k1, ColdGroup::Kv));
        assert!(legacy_k1_path.exists());

        // Reopen in Segmented mode: both legacy blocks load cleanly.
        let seg = ColdCacheManager::open_at_with_mode(
            root.clone(),
            64 * 1024 * 1024,
            0,
            8,
            ColdStorageMode::Segmented {
                segment_bytes: 256 * 1024,
            },
        )
        .unwrap();
        assert_eq!(seg.load(k0, fp).unwrap().layers[0].keys[0], 0x11);
        assert_eq!(seg.load(k1, fp).unwrap().layers[0].keys[0], 0x22);

        // Superseding k1 writes to a `.coldseg` segment and unlinks the old legacy file.
        let (_, b1_new) = make_block(2, 0x99);
        assert!(seg.enqueue(b1_new).unwrap());
        assert!(seg.drain(Duration::from_secs(10)));
        assert!(
            !legacy_k1_path.exists(),
            "superseded legacy .safetensors file must be unlinked"
        );
        assert_eq!(seg.load(k1, fp).unwrap().layers[0].keys[0], 0x99);
        assert_eq!(seg.load(k0, fp).unwrap().layers[0].keys[0], 0x11);

        drop(seg);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn segmented_eviction_respects_holds_and_reclaims_dead_segments() {
        let root = temp_root("segmented-evict-holds");
        let fp = fingerprint();
        // Segment cap 64 KiB (header 16 KiB + up to 3 × 16 KiB records = 64 KiB).
        // Quota 192 KiB fits 3 full 64 KiB segments; a 4th segment forces eviction!
        let manager = ColdCacheManager::open_at_with_mode(
            root.clone(),
            192 * 1024,
            0,
            16,
            ColdStorageMode::Segmented {
                segment_bytes: 64 * 1024,
            },
        )
        .unwrap();

        let make_block = |id: u32| {
            let toks = vec![id, id + 50, id + 100, id + 150];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            (key, candidate)
        };

        // Write 3 segments × 3 blocks = 9 blocks (fills 192 KiB quota cleanly).
        let mut keys = Vec::new();
        for i in 0..9u32 {
            let (k, blk) = make_block(i);
            assert!(manager.enqueue(blk).unwrap());
            assert!(manager.drain(Duration::from_secs(10)));
            keys.push(k);
        }
        assert!(manager.total_bytes() <= 192 * 1024);

        // Pin keys[0] (lives in the oldest segment 0) via `hold_keys`.
        let hold = manager.hold_keys(vec![keys[0]]);

        // Write 3 more blocks (segment 3) -> must evict unheld segment 1, NOT held segment 0!
        for i in 9..12u32 {
            let (k, blk) = make_block(i);
            assert!(manager.enqueue(blk).unwrap());
            assert!(manager.drain(Duration::from_secs(10)));
            keys.push(k);
        }
        assert!(
            manager.contains(&keys[0]),
            "segment containing a held key must never be evicted"
        );
        assert!(
            manager.load(keys[0], fp).is_some(),
            "held key in protected segment must still load cleanly"
        );
        assert!(
            !manager.contains(&keys[3]),
            "oldest unheld segment (segment 1) must be evicted instead"
        );
        assert!(manager.total_bytes() <= 192 * 1024);

        // Release hold and remove all remaining keys in segment 0 -> dead segment reclaimed!
        drop(hold);
        for k in &keys[0..3] {
            let _ = manager.remove(k);
        }
        assert!(!manager.contains(&keys[0]));
        assert!(
            manager.total_bytes() <= 128 * 1024,
            "removing all keys in a sealed segment must reclaim its disk footprint (got {})",
            manager.total_bytes()
        );

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn segmented_in_flight_batch_bounds_live_staging_to_queue_depth() {
        let root = temp_root("segmented-batch-staging-bound");
        let queue_depth = 4usize;
        let manager = ColdCacheManager::open_at_with_mode(
            root.clone(),
            GIB,
            0,
            queue_depth,
            ColdStorageMode::Segmented {
                segment_bytes: 512 * 1024,
            },
        )
        .unwrap();
        let fp = fingerprint();

        let make_block = |id: u32| {
            let toks = vec![id, id + 10_000, id + 20_000, id + 30_000];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            (key, candidate)
        };

        let (entered_tx, entered_rx) = mpsc::sync_channel::<()>(1);
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let gate = Mutex::new(Some((entered_tx, release_rx)));
        *manager.shared.persist_fault_hook.lock().unwrap() = Some(Box::new(move |stage| {
            if stage == PersistFaultStage::SyncPayload
                && let Some((entered, release)) = gate.lock().unwrap().take()
            {
                let _ = entered.send(());
                let _ = release.recv();
            }
            Ok(())
        }));

        let pause = manager.pause_writer_for_test().unwrap();
        let mut keys = Vec::new();
        for i in 0..3u32 {
            let (key, blk) = make_block(100 + i);
            assert!(manager.enqueue(blk).unwrap());
            keys.push(key);
        }
        drop(pause);

        entered_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("3-block segmented batch must reach SyncPayload");
        assert_eq!(
            manager.shared.queued_blocks.load(Ordering::Acquire),
            3,
            "all 3 in-flight segmented blocks must remain charged to queued_blocks"
        );
        assert!(manager.has_block_room());

        let (k3, b3) = make_block(103);
        assert!(manager.enqueue(b3).unwrap());
        keys.push(k3);
        assert!(!manager.has_block_room());
        assert_eq!(manager.shared.queued_blocks.load(Ordering::Acquire), 4);

        let drops_before = manager.stats().queue_drops;
        let (_, overflow) = make_block(104);
        assert!(
            !manager.enqueue(overflow).unwrap(),
            "enqueue must drop-on-full (Ok(false)) once in_flight + queued == queue_depth"
        );
        assert_eq!(manager.stats().queue_drops, drops_before + 1);

        // Unblock in background while `drain()` admits its Barrier against full queue_depth.
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(25));
            drop(release_tx);
        });
        assert!(
            manager.drain(Duration::from_secs(10)),
            "drain barrier must never deadlock while an in-flight segmented batch holds queue_depth slots"
        );
        *manager.shared.persist_fault_hook.lock().unwrap() = None;
        assert_eq!(manager.shared.queued_blocks.load(Ordering::Acquire), 0);
        for key in &keys {
            assert!(manager.load(*key, fp).is_some());
        }

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn segmented_cold_cache_zero_ubc_mincore() {
        use std::os::unix::io::AsRawFd;

        fn count_resident_pages(path: &Path) -> (usize, usize) {
            let file = File::open(path).expect("open segment for mincore");
            let file_len = file.metadata().expect("segment metadata").len() as usize;
            assert!(file_len > 0);
            let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
            let n_pages = file_len.div_ceil(page_size);
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    file_len,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            assert_ne!(ptr, libc::MAP_FAILED, "mmap failed");
            let mut vec = vec![0u8; n_pages];
            let rc = unsafe { libc::mincore(ptr, file_len, vec.as_mut_ptr() as *mut libc::c_char) };
            assert_eq!(rc, 0, "mincore failed");
            unsafe {
                libc::munmap(ptr, file_len);
            }
            (vec.iter().filter(|&&b| (b & 1) != 0).count(), n_pages)
        }

        let root = temp_root("segmented-zero-ubc-mincore");
        let fp = fingerprint();
        let manager = ColdCacheManager::open_at_with_mode(
            root.clone(),
            64 * 1024 * 1024,
            0,
            32,
            ColdStorageMode::Segmented {
                segment_bytes: 512 * 1024,
            },
        )
        .unwrap();

        let make_block = |id: u32| {
            let toks = vec![id, id + 100, id + 200, id + 300];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            for layer in &mut candidate.layers {
                layer.keys.fill((id & 0xFF) as u8);
                layer.values.fill(((id * 3 + 5) & 0xFF) as u8);
            }
            (key, candidate)
        };

        let mut expected = Vec::new();
        for i in 0..24u32 {
            let (k, blk) = make_block(i);
            assert!(manager.enqueue(blk.clone()).unwrap());
            expected.push((k, blk));
        }
        assert!(manager.drain(Duration::from_secs(10)));

        let seg_paths: Vec<PathBuf> = fs::read_dir(&root)
            .unwrap()
            .filter_map(|e| {
                let entry = e.ok()?;
                let name = entry.file_name().into_string().ok()?;
                segment::parse_segment_file_name(&name)?;
                Some(entry.path())
            })
            .collect();
        assert!(!seg_paths.is_empty(), "expected at least one .coldseg file");

        // 1. After F_NOCACHE pwritev + fsync: 0 pages resident in UBC.
        for path in &seg_paths {
            let (res, pages) = count_resident_pages(path);
            assert_eq!(
                res,
                0,
                "segmented write of {} must leave 0/{pages} pages in UBC (got {res})",
                path.display()
            );
        }

        // 2. Read all 24 blocks via both `load()` and coalesced `load_restore_run` (preadv).
        for (k, orig) in &expected {
            let got = manager.load(*k, fp).expect("load hit");
            assert_eq!(got.layers, orig.layers);
        }
        let all_keys: Vec<ColdCacheKey> = expected.iter().map(|(k, _)| *k).collect();
        let mut idx = 0usize;
        while idx < all_keys.len() {
            let run = manager.load_restore_run(&all_keys[idx..], fp, GIB, 16 << 20);
            for blk_opt in run {
                let got = blk_opt.expect("preadv restore hit");
                assert_eq!(got.layers, expected[idx].1.layers);
                idx += 1;
            }
        }

        // 3. After F_NOCACHE pread + preadv: STILL 0 pages resident in UBC!
        for path in &seg_paths {
            let (res, pages) = count_resident_pages(path);
            assert_eq!(
                res,
                0,
                "segmented read/preadv of {} must leave 0/{pages} pages in UBC (got {res})",
                path.display()
            );
        }

        // 4. Positive control: normal cached `fs::read` MUST populate UBC.
        let ctrl_bytes = fs::read(&seg_paths[0]).expect("cached read control");
        assert!(!ctrl_bytes.is_empty());
        let (ctrl_res, ctrl_pages) = count_resident_pages(&seg_paths[0]);
        assert!(
            ctrl_res > 0,
            "positive control cached read must populate UBC (got 0/{ctrl_pages})"
        );

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn segmented_startup_never_unlinks_staged_segment_and_handles_concurrent_writers() {
        let root = temp_root("segmented-concurrent-startup-stage");
        let fp = fingerprint();
        let mode = ColdStorageMode::Segmented {
            segment_bytes: 256 * 1024,
        };
        let make_block = |id: u32, tag: u8| {
            let toks = vec![id, id + 500, id + 1000, id + 1500];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            candidate.layers[0].keys.fill(tag);
            (key, candidate)
        };

        // Writer A starts staging a new segment and pauses right at SyncPayload
        // while `.seg-*.tmp` is on disk and BEFORE `link_noclobber` publishes it.
        let writer_a =
            ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 8, mode)
                .unwrap();
        let (entered_tx, entered_rx) = mpsc::sync_channel::<()>(1);
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let gate = Mutex::new(Some((entered_tx, release_rx)));
        *writer_a.shared.persist_fault_hook.lock().unwrap() = Some(Box::new(move |stage| {
            if stage == PersistFaultStage::SyncPayload
                && let Some((entered, release)) = gate.lock().unwrap().take()
            {
                let _ = entered.send(());
                let _ = release.recv();
            }
            Ok(())
        }));

        let (ka1, ba1) = make_block(1, 0xA1);
        assert!(writer_a.enqueue(ba1).unwrap());
        entered_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("Writer A must pause with staged .seg-*.tmp on disk");

        // Verify NO empty `.coldseg` file exists while Writer A is staged, and
        // that `.seg-*.tmp` IS present.
        let staged_entries: Vec<String> = fs::read_dir(&root)
            .unwrap()
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .collect();
        assert!(
            staged_entries
                .iter()
                .all(|n| segment::parse_segment_file_name(n).is_none()),
            "no empty .coldseg must be visible before first batch is synced: {:?}",
            staged_entries
        );
        assert!(
            staged_entries
                .iter()
                .any(|n| segment::parse_segment_temp_pid(n).is_some()),
            "staged .seg-*.tmp file must exist during SyncPayload pause: {:?}",
            staged_entries
        );

        // Concurrent Writer B opens the SAME shared directory (running `rebuild_index`)
        // while Writer A is staged, and writes its own block to completion.
        let writer_b =
            ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 8, mode)
                .unwrap();
        let (kb1, bb1) = make_block(2, 0xB2);
        assert!(writer_b.enqueue(bb1).unwrap());
        assert!(writer_b.drain(Duration::from_secs(10)));

        // Release Writer A; it must publish its segment cleanly without collision
        // or data loss, and also accept a second follow-up block into the same segment.
        drop(release_tx);
        assert!(writer_a.drain(Duration::from_secs(10)));
        *writer_a.shared.persist_fault_hook.lock().unwrap() = None;
        let (ka2, ba2) = make_block(3, 0xA3);
        assert!(writer_a.enqueue(ba2).unwrap());
        assert!(writer_a.drain(Duration::from_secs(10)));

        drop(writer_a);
        drop(writer_b);

        // Reopen fresh: EVERY block from BOTH Writer A and Writer B must survive!
        let reader =
            ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 8, mode)
                .unwrap();
        assert_eq!(
            reader.load(ka1, fp).expect("ka1 persisted").layers[0].keys[0],
            0xA1
        );
        assert_eq!(
            reader.load(ka2, fp).expect("ka2 persisted").layers[0].keys[0],
            0xA3
        );
        assert_eq!(
            reader.load(kb1, fp).expect("kb1 persisted").layers[0].keys[0],
            0xB2
        );

        drop(reader);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn segmented_remove_persists_tombstone_across_restarts_and_allows_reinsert() {
        let root = temp_root("segmented-remove-tombstone");
        let fp = fingerprint();
        let mode = ColdStorageMode::Segmented {
            segment_bytes: 256 * 1024,
        };
        let make_block = |id: u32, tag: u8| {
            let toks = vec![id, id + 200, id + 400, id + 600];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            candidate.layers[0].keys.fill(tag);
            (key, candidate)
        };

        let (k1, b1) = make_block(1, 0x11);
        let (k2, b2) = make_block(2, 0x22);
        let (k3, b3) = make_block(3, 0x33);

        // 1. Same active segment: write k1, k2, k3 together, then remove k1.
        {
            let m = ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 8, mode)
                .unwrap();
            let pause = m.pause_writer_for_test().unwrap();
            assert!(m.enqueue(b1).unwrap());
            assert!(m.enqueue(b2).unwrap());
            assert!(m.enqueue(b3).unwrap());
            drop(pause);
            assert!(m.drain(Duration::from_secs(10)));
            assert!(
                m.remove(&k1),
                "removing k1 from shared active segment must succeed"
            );
            assert!(!m.contains(&k1));
            assert!(m.contains(&k2));
            assert!(m.contains(&k3));
        }

        // 2. Restart #1: k1 must stay deleted; k2 & k3 survive inside the now-sealed
        //    segment. Now remove k2 from the SEALED segment (writes a cross-segment
        //    tombstone into a new segment!).
        {
            let m = ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 8, mode)
                .unwrap();
            assert!(
                m.load(k1, fp).is_none(),
                "removed k1 must not resurrect after restart #1"
            );
            assert_eq!(m.load(k2, fp).expect("k2 survives").layers[0].keys[0], 0x22);
            assert_eq!(m.load(k3, fp).expect("k3 survives").layers[0].keys[0], 0x33);

            assert!(
                m.remove(&k2),
                "removing k2 from sealed segment must persist tombstone"
            );
            assert!(!m.contains(&k2));
        }

        // 3. Restart #2 AND Restart #3: BOTH k1 and k2 must remain deleted across
        //    multiple consecutive restarts (verifying tombstone-only segment is NOT
        //    prematurely unlinked while the older sealed segment still holds k2!).
        for restart in [2, 3] {
            let m = ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 8, mode)
                .unwrap();
            assert!(
                m.load(k1, fp).is_none(),
                "k1 must stay deleted on restart #{restart}"
            );
            assert!(
                m.load(k2, fp).is_none(),
                "k2 must stay deleted on restart #{restart}"
            );
            assert_eq!(
                m.load(k3, fp)
                    .expect("k3 must survive consecutive restarts")
                    .layers[0]
                    .keys[0],
                0x33
            );
        }

        // 4. Re-insert k2 after deletion with a new payload -> must succeed and
        //    survive another restart, and removing k3 + k2 must reclaim everything.
        {
            let m = ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 8, mode)
                .unwrap();
            let (_, b2_new) = make_block(2, 0x77);
            assert!(m.enqueue(b2_new).unwrap());
            assert!(m.drain(Duration::from_secs(10)));
            assert_eq!(
                m.load(k2, fp).expect("re-inserted k2 loads").layers[0].keys[0],
                0x77
            );
        }
        {
            let m = ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 8, mode)
                .unwrap();
            assert!(
                m.load(k1, fp).is_none(),
                "k1 still absent after k2 reinsert"
            );
            assert_eq!(
                m.load(k2, fp)
                    .expect("re-inserted k2 persists across restart")
                    .layers[0]
                    .keys[0],
                0x77
            );
            assert_eq!(m.load(k3, fp).expect("k3 persists").layers[0].keys[0], 0x33);

            // Remove all remaining live keys -> dead segments & obsolete tombstone
            // segment cascade-reclaim down to 0 bytes!
            assert!(m.remove(&k3));
            assert!(m.remove(&k2));
            assert_eq!(
                m.total_bytes(),
                0,
                "removing all live keys must cascade-reclaim obsolete tombstone segments"
            );
        }

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn segmented_active_segment_protected_from_second_manager_eviction() {
        let root = temp_root("segmented-active-flock-protection");
        let fp = fingerprint();
        let make_block = |id: u32, tag: u8| {
            let toks = vec![id, id + 300, id + 600, id + 900];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            candidate.layers[0].keys.fill(tag);
            (key, candidate)
        };

        // Manager 1 opens with a 256 KiB segment target and writes batch 1
        // (leaving its active segment unsealed and holding its exclusive flock).
        let m1 = ColdCacheManager::open_at_with_mode(
            root.clone(),
            64 * 1024 * 1024,
            0,
            16,
            ColdStorageMode::Segmented {
                segment_bytes: 256 * 1024,
            },
        )
        .unwrap();
        let (k1, b1) = make_block(1, 0x1A);
        let (k2, b2) = make_block(2, 0x2B);
        assert!(m1.enqueue(b1).unwrap());
        assert!(m1.enqueue(b2).unwrap());
        assert!(m1.drain(Duration::from_secs(10)));

        // Manager 2 opens the SAME directory with a tight quota (64 KiB) that
        // is already exceeded/tight against Manager 1's active segment, and
        // tries both `fit_quota()` and writing a new block that triggers eviction!
        let m2 = ColdCacheManager::open_at_with_mode(
            root.clone(),
            64 * 1024,
            0,
            8,
            ColdStorageMode::Segmented {
                segment_bytes: 64 * 1024,
            },
        )
        .unwrap();
        assert_eq!(
            m2.fit_quota(),
            0,
            "second manager must NOT evict Manager 1's active locked segment during fit_quota"
        );
        let (_, b_m2) = make_block(99, 0xEE);
        let _ = m2.enqueue(b_m2);
        let _ = m2.drain(Duration::from_secs(10));

        // Manager 1 appends batch 2 into its active segment and drains cleanly.
        let (k3, b3) = make_block(3, 0x3C);
        let (k4, b4) = make_block(4, 0x4D);
        assert!(m1.enqueue(b3).unwrap());
        assert!(m1.enqueue(b4).unwrap());
        assert!(
            m1.drain(Duration::from_secs(10)),
            "Manager 1's follow-up append must succeed cleanly"
        );

        drop(m2);
        drop(m1);

        // Fresh Manager 3 reopens the directory: EVERY acknowledged write from
        // Manager 1 (both batch 1 and batch 2) MUST still be intact on disk!
        let m3 = ColdCacheManager::open_at_with_mode(
            root.clone(),
            64 * 1024 * 1024,
            0,
            16,
            ColdStorageMode::Segmented {
                segment_bytes: 256 * 1024,
            },
        )
        .unwrap();
        assert_eq!(m3.load(k1, fp).expect("k1 intact").layers[0].keys[0], 0x1A);
        assert_eq!(m3.load(k2, fp).expect("k2 intact").layers[0].keys[0], 0x2B);
        assert_eq!(m3.load(k3, fp).expect("k3 intact").layers[0].keys[0], 0x3C);
        assert_eq!(m3.load(k4, fp).expect("k4 intact").layers[0].keys[0], 0x4D);

        // Now that Manager 1 has closed (releasing its flock), a tight-quota
        // manager CAN reclaim the sealed segment cleanly.
        drop(m3);
        let m4 = ColdCacheManager::open_at_with_mode(
            root.clone(),
            32 * 1024,
            0,
            8,
            ColdStorageMode::Segmented {
                segment_bytes: 64 * 1024,
            },
        )
        .unwrap();
        assert!(
            m4.fit_quota() >= 1,
            "once Manager 1 closes and unlocks its segment, another manager must be able to evict it"
        );
        assert_eq!(m4.total_bytes(), 0);

        drop(m4);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn segmented_remove_replacement_does_not_revive_predecessor_after_restart() {
        let root = temp_root("segmented-remove-no-predecessor-revival");
        let fp = fingerprint();
        // 64 KiB segment holds Header (16 KiB) + 3 × 16 KiB records = 64 KiB,
        // so writing 3 blocks seals seg 1 and the 4th write rotates to seg 2!
        let mode = ColdStorageMode::Segmented {
            segment_bytes: 64 * 1024,
        };
        let make_block = |id: u32, tag: u8| {
            let toks = vec![id, id + 700, id + 1400, id + 2100];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            candidate.layers[0].keys.fill(tag);
            (key, candidate)
        };

        let (key_a, blk_a_old) = make_block(1, 0xAA);
        let (key_b, blk_b) = make_block(2, 0xBB);
        let (key_c, blk_c) = make_block(3, 0xCC);
        let (_, blk_a_new) = make_block(1, 0xDD);

        {
            let m =
                ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 16, mode)
                    .unwrap();
            // Fill seg 1 with {A_old, B, C} (seals seg 1 at 64 KiB).
            assert!(m.enqueue(blk_a_old).unwrap());
            assert!(m.enqueue(blk_b).unwrap());
            assert!(m.enqueue(blk_c).unwrap());
            assert!(m.drain(Duration::from_secs(10)));

            // Write replacement A_new -> rotates to seg 2 where A_new is the
            // SOLE live key in seg 2 while seg 1 stays on disk (B & C are live).
            assert!(m.enqueue(blk_a_new).unwrap());
            assert!(m.drain(Duration::from_secs(10)));
            assert_eq!(m.load(key_a, fp).unwrap().layers[0].keys[0], 0xDD);

            // Remove A: must NOT direct-unlink seg 2 without writing a tombstone,
            // because seg 1 still physically contains A_old!
            assert!(m.remove(&key_a));
            assert!(!m.contains(&key_a));
            assert!(m.contains(&key_b));
            assert!(m.contains(&key_c));
        }

        // Reopen across TWO consecutive restarts: A must stay absent (`None`),
        // never reviving A_old from seg 1, while B and C remain readable!
        for restart in [1, 2] {
            let m =
                ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 16, mode)
                    .unwrap();
            assert!(
                m.load(key_a, fp).is_none(),
                "deleted replacement A must NOT revive A_old from seg 1 on restart #{restart}"
            );
            assert_eq!(m.load(key_b, fp).expect("B intact").layers[0].keys[0], 0xBB);
            assert_eq!(m.load(key_c, fp).expect("C intact").layers[0].keys[0], 0xCC);
        }

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn segmented_preallocation_never_exceeds_admitted_headroom_or_reserve() {
        let root = temp_root("segmented-bounded-prealloc");
        let fp = fingerprint();
        let make_block = |id: u32| {
            let toks = vec![id, id + 400, id + 800, id + 1200];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            (key, candidate)
        };

        // Configure huge 256 MiB segment target, tight 256 KiB quota, and a
        // simulated filesystem reserve leaving ONLY 128 KiB free headroom above
        // `reserve_bytes`!
        let reserve = 10 * GIB;
        let fs_headroom = 128 * 1024u64;
        let m = ColdCacheManager::open_at_with_mode(
            root.clone(),
            256 * 1024,
            reserve,
            8,
            ColdStorageMode::Segmented {
                segment_bytes: DEFAULT_SEGMENT_BYTES, // 256 MiB!
            },
        )
        .unwrap();
        *m.shared.space_override.lock().unwrap() =
            Some(Box::new(move || Ok((100 * GIB, reserve + fs_headroom))));

        let (k1, b1) = make_block(1);
        assert!(m.enqueue(b1).unwrap());
        assert!(m.drain(Duration::from_secs(10)));
        assert!(m.load(k1, fp).is_some());

        // Single small block needs Header (16 KiB) + 1 record (16 KiB) = 32 KiB.
        let expected_admitted = segment::SEGMENT_HEADER_BYTES + (aligned_io::IO_ALIGN as u64);
        let requested_prealloc = m.shared.last_segment_prealloc_bytes.load(Ordering::Relaxed);
        assert_eq!(
            requested_prealloc, expected_admitted,
            "preallocation must equal admitted batch+header bytes ({expected_admitted}), never target segment_bytes ({DEFAULT_SEGMENT_BYTES})"
        );
        assert!(
            requested_prealloc <= fs_headroom,
            "preallocation ({requested_prealloc}) must stay within free-space reserve headroom ({fs_headroom})"
        );

        // Also check actual OS-allocated disk blocks (`st_blocks * 512` on Unix)
        // to verify the filesystem did NOT preallocate 256 MiB!
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let seg_path = fs::read_dir(&root)
                .unwrap()
                .filter_map(|e| e.ok())
                .find(|e| {
                    e.file_name()
                        .to_str()
                        .and_then(segment::parse_segment_file_name)
                        .is_some()
                })
                .expect("segment file created")
                .path();
            let meta = fs::metadata(&seg_path).unwrap();
            let allocated_bytes = meta.blocks().saturating_mul(512);
            assert!(
                allocated_bytes <= fs_headroom,
                "actual allocated disk blocks ({allocated_bytes} B) must stay within reserve headroom ({fs_headroom} B), not 256 MiB"
            );
        }

        drop(m);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn segmented_recovery_reinsert_tombstone_is_acyclic_and_evictable() {
        let root = temp_root("segmented-recovery-tombstone-acyclic");
        let fp = fingerprint();
        // 80 KiB segment holds Header (16 KiB) + 4 × 16 KiB slots = 80 KiB,
        // so S1 fits {A, B, C, tomb(A)} and seals; S2 gets {A_new, tomb(B)}.
        let mode = ColdStorageMode::Segmented {
            segment_bytes: 80 * 1024,
        };
        let make_block = |id: u32, tag: u8| {
            let toks = vec![id, id + 501, id + 1001, id + 1501];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            candidate.layers[0].keys.fill(tag);
            (key, candidate)
        };

        let (key_a, blk_a1) = make_block(1, 0xA1);
        let (key_b, blk_b) = make_block(2, 0xB1);
        let (key_c, blk_c) = make_block(3, 0xC1);
        let (_, blk_a2) = make_block(1, 0xA2);

        {
            let m =
                ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 16, mode)
                    .unwrap();
            assert!(m.enqueue(blk_a1).unwrap());
            assert!(m.enqueue(blk_b).unwrap());
            assert!(m.enqueue(blk_c).unwrap());
            assert!(m.drain(Duration::from_secs(10)));
            // Appends tomb(A) to S1 (reaches 80 KiB and seals S1).
            assert!(m.remove(&key_a));
            // Rotates to S2 and writes A_new (32 KiB).
            assert!(m.enqueue(blk_a2).unwrap());
            assert!(m.drain(Duration::from_secs(10)));
            // Appends tomb(B) to S2 (48 KiB), covering B in S1.
            assert!(m.remove(&key_b));
            assert_eq!(m.total_bytes(), 80 * 1024 + 48 * 1024);
        }

        // Reopen with tight 64 KiB quota (< 128 KiB total): S1 must NOT depend
        // on S2, so `fit_quota` breaks out cleanly by evicting S1 first!
        {
            let m =
                ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024, 0, 16, mode).unwrap();
            assert_eq!(
                m.load(key_a, fp).expect("A_new intact").layers[0].keys[0],
                0xA2
            );
            assert!(m.load(key_b, fp).is_none(), "B stays deleted");
            assert_eq!(m.load(key_c, fp).expect("C intact").layers[0].keys[0], 0xC1);

            let evicted = m.fit_quota();
            assert!(
                evicted >= 1,
                "acyclic recovery tombstone deps must allow fit_quota to evict S1"
            );
            assert!(
                m.total_bytes() <= 64 * 1024,
                "fit_quota must shrink total_bytes within 64 KiB (got {})",
                m.total_bytes()
            );
            assert_eq!(
                m.load(key_a, fp).expect("newer S2 survives").layers[0].keys[0],
                0xA2
            );
        }

        // Reopen with 32 KiB quota: S2 (48 KiB) must also be evictable down to 0!
        {
            let m =
                ColdCacheManager::open_at_with_mode(root.clone(), 32 * 1024, 0, 16, mode).unwrap();
            assert!(m.fit_quota() >= 1);
            assert_eq!(m.total_bytes(), 0);
        }

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn segmented_concurrent_remove_preserves_in_flight_tombstone() {
        let fp = fingerprint();
        let mode = ColdStorageMode::Segmented {
            segment_bytes: 64 * 1024,
        };
        let make_block = |id: u32, tag: u8| {
            let toks = vec![id, id + 601, id + 1201, id + 1801];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            candidate.layers[0].keys.fill(tag);
            (key, candidate)
        };

        // Run multiple barrier-synchronized concurrent remove rounds where
        // S1 holds {A, B, C} (sealed) and active S2 holds sole key {D}.
        // Concurrent `remove(&A)` (tombstone append to S2) and `remove(&D)`
        // (would direct-unlink S2 if unserialized) must NEVER lose tomb(A).
        for round in 0..8u32 {
            let root = temp_root(&format!("segmented-concurrent-remove-{round}"));
            let (key_a, blk_a) = make_block(round * 10 + 1, 0x11);
            let (key_b, blk_b) = make_block(round * 10 + 2, 0x22);
            let (key_c, blk_c) = make_block(round * 10 + 3, 0x33);
            let (key_d, blk_d) = make_block(round * 10 + 4, 0x44);

            {
                let m = Arc::new(
                    ColdCacheManager::open_at_with_mode(
                        root.clone(),
                        64 * 1024 * 1024,
                        0,
                        16,
                        mode,
                    )
                    .unwrap(),
                );
                assert!(m.enqueue(blk_a).unwrap());
                assert!(m.enqueue(blk_b).unwrap());
                assert!(m.enqueue(blk_c).unwrap());
                assert!(m.drain(Duration::from_secs(10)));
                assert!(m.enqueue(blk_d).unwrap());
                assert!(m.drain(Duration::from_secs(10)));

                // Verify ActiveSegBusyGuard blocks reaping/eviction while held
                // and restores `active_seg_busy = false` on drop.
                {
                    let mut idx = m.shared.index.lock().unwrap();
                    let active_id = idx.segments.active_seg_id.expect("S2 is active");
                    let guard = ActiveSegBusyGuard::new(&m.shared, &mut idx);
                    assert!(idx.segments.is_busy_active(active_id));
                    drop(idx);
                    drop(guard);
                    let idx = m.shared.index.lock().unwrap();
                    assert!(!idx.segments.is_busy_active(active_id));
                }

                let barrier = Arc::new(std::sync::Barrier::new(2));
                let m1 = Arc::clone(&m);
                let b1 = Arc::clone(&barrier);
                let t1 = std::thread::spawn(move || {
                    b1.wait();
                    m1.remove(&key_a)
                });
                let m2 = Arc::clone(&m);
                let b2 = Arc::clone(&barrier);
                let t2 = std::thread::spawn(move || {
                    b2.wait();
                    m2.remove(&key_d)
                });
                assert!(
                    t1.join().unwrap(),
                    "remove(A) must succeed in round {round}"
                );
                assert!(
                    t2.join().unwrap(),
                    "remove(D) must succeed in round {round}"
                );
            }

            let reopened =
                ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 16, mode)
                    .unwrap();
            assert!(
                reopened.load(key_a, fp).is_none(),
                "tombstone for A must survive concurrent remove(D) on restart (round {round})"
            );
            assert!(
                reopened.load(key_d, fp).is_none(),
                "D must stay deleted on restart (round {round})"
            );
            assert_eq!(
                reopened.load(key_b, fp).expect("B intact").layers[0].keys[0],
                0x22
            );
            assert_eq!(
                reopened.load(key_c, fp).expect("C intact").layers[0].keys[0],
                0x33
            );

            drop(reopened);
            let _ = fs::remove_dir_all(root);
        }
    }

    #[test]
    fn segmented_stale_manager_remove_preserves_concurrently_appended_block() {
        let root = temp_root("segmented-stale-manager-remove");
        let fp = fingerprint();
        let mode = ColdStorageMode::Segmented {
            segment_bytes: 256 * 1024,
        };
        let make_block = |id: u32, tag: u8| {
            let toks = vec![id, id + 701, id + 1401, id + 2101];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            candidate.layers[0].keys.fill(tag);
            (key, candidate)
        };

        let (key_x, blk_x) = make_block(1, 0x11);
        let (key_y, blk_y) = make_block(2, 0x22);

        // Manager A writes X into active seg1 (32 KiB) and stays open.
        let m_a = ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 16, mode)
            .unwrap();
        assert!(m_a.enqueue(blk_x).unwrap());
        assert!(m_a.drain(Duration::from_secs(10)));

        // Manager B opens the same directory and indexes seg1 with only {X} (32 KiB).
        let m_b = ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 16, mode)
            .unwrap();
        assert!(m_b.contains(&key_x));

        // Manager A appends Y into seg1 (48 KiB), drains, and closes (releasing flock).
        assert!(m_a.enqueue(blk_y).unwrap());
        assert!(m_a.drain(Duration::from_secs(10)));
        drop(m_a);

        // Stale Manager B deletes X: MUST detect seg1 grew past 32 KiB, refuse
        // direct unlink, and persist a durable tombstone instead so Y survives!
        assert!(
            m_b.remove(&key_x),
            "stale manager remove(X) must fall back to durable tombstone"
        );
        drop(m_b);

        // Fresh Manager C must observe X deleted AND Y intact!
        let m_c = ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 16, mode)
            .unwrap();
        assert!(
            m_c.load(key_x, fp).is_none(),
            "X must remain deleted after reopen"
        );
        assert_eq!(
            m_c.load(key_y, fp)
                .expect("Manager A's committed block Y must NOT be destroyed by stale Manager B")
                .layers[0]
                .keys[0],
            0x22
        );

        drop(m_c);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn segmented_failed_older_unlink_preserves_covering_tombstone_segment() {
        let root = temp_root("segmented-failed-unlink-preserves-tombstone");
        let fp = fingerprint();
        let mode = ColdStorageMode::Segmented {
            segment_bytes: 64 * 1024,
        };
        let make_block = |id: u32, tag: u8| {
            let toks = vec![id, id + 801, id + 1601, id + 2401];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            candidate.layers[0].keys.fill(tag);
            (key, candidate)
        };

        let (key_a, blk_a) = make_block(1, 0xAA);
        let (key_b, blk_b) = make_block(2, 0xBB);
        let (key_c, blk_c) = make_block(3, 0xCC);

        {
            let m =
                ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 16, mode)
                    .unwrap();
            // Fill and seal seg_old with {A, B, C}.
            assert!(m.enqueue(blk_a).unwrap());
            assert!(m.enqueue(blk_b).unwrap());
            assert!(m.enqueue(blk_c).unwrap());
            assert!(m.drain(Duration::from_secs(10)));

            let seg_old_name = {
                let idx = m.shared.index.lock().unwrap();
                assert_eq!(idx.segments.segments.len(), 1);
                idx.segments
                    .segments
                    .values()
                    .next()
                    .unwrap()
                    .file_name
                    .clone()
            };

            // Remove A and B -> creates seg_tomb depending on seg_old.
            assert!(m.remove(&key_a));
            assert!(m.remove(&key_b));
            let seg_tomb_name = {
                let idx = m.shared.index.lock().unwrap();
                assert_eq!(idx.segments.segments.len(), 2);
                idx.segments
                    .segments
                    .values()
                    .find(|s| s.file_name != seg_old_name)
                    .unwrap()
                    .file_name
                    .clone()
            };

            // Inject unlink failure ONLY on seg_old while allowing seg_tomb unlink.
            let fail_target = seg_old_name.clone();
            *m.shared.segment_unlink_fault_hook.lock().unwrap() =
                Some(Box::new(move |name| name == fail_target));

            // Remove C -> seg_old becomes dead (0 live keys), reap attempts to
            // unlink seg_old and fails; seg_tomb MUST stay intact on disk!
            assert!(m.remove(&key_c));
            assert!(
                root.join(&seg_old_name).exists(),
                "fault-injected seg_old remains on disk"
            );
            assert!(
                root.join(&seg_tomb_name).exists(),
                "covering seg_tomb must NOT be cascade-unlinked when seg_old unlink fails"
            );
            *m.shared.segment_unlink_fault_hook.lock().unwrap() = None;
        }

        // Reopen with fault cleared: A, B, C must NOT resurrect, and startup
        // recovery now cleanly reaps both dead segments down to 0 bytes!
        let m2 = ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 16, mode)
            .unwrap();
        assert!(m2.load(key_a, fp).is_none(), "A must not resurrect");
        assert!(m2.load(key_b, fp).is_none(), "B must not resurrect");
        assert!(m2.load(key_c, fp).is_none(), "C must not resurrect");
        assert_eq!(
            m2.total_bytes(),
            0,
            "clean restart must cascade-reap dead seg_old and seg_tomb"
        );

        drop(m2);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn per_object_mode_remove_does_not_revive_segmented_predecessor() {
        let root = temp_root("per-object-remove-no-seg-revival");
        let fp = fingerprint();
        let seg_mode = ColdStorageMode::Segmented {
            segment_bytes: 64 * 1024,
        };
        let make_block = |id: u32, tag: u8| {
            let toks = vec![id, id + 901, id + 1801, id + 2701];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            candidate.layers[0].keys.fill(tag);
            (key, candidate)
        };

        let (key_a, blk_a_seg) = make_block(1, 0xAA);
        let (key_b, blk_b) = make_block(2, 0xBB);
        let (key_c, blk_c) = make_block(3, 0xCC);
        let (_, blk_a_per_obj) = make_block(1, 0xDD);

        // 1. Write {A, B, C} in Segmented mode (fills & seals seg1).
        {
            let m = ColdCacheManager::open_at_with_mode(
                root.clone(),
                64 * 1024 * 1024,
                0,
                16,
                seg_mode,
            )
            .unwrap();
            assert!(m.enqueue(blk_a_seg).unwrap());
            assert!(m.enqueue(blk_b).unwrap());
            assert!(m.enqueue(blk_c).unwrap());
            assert!(m.drain(Duration::from_secs(10)));
        }

        // 2. Switch to PerObject mode, overwrite A with a standalone file
        //    (seg1 stays on disk for B & C), then delete A!
        {
            let m = ColdCacheManager::open_at(root.clone(), 64 * 1024 * 1024, 0, 16).unwrap();
            assert!(m.enqueue(blk_a_per_obj).unwrap());
            assert!(m.drain(Duration::from_secs(10)));
            assert_eq!(
                m.load(key_a, fp).expect("A_v2 loads").layers[0].keys[0],
                0xDD
            );

            assert!(
                m.remove(&key_a),
                "PerObject remove of key shadowing a segment copy must persist a tombstone"
            );
            assert!(!m.contains(&key_a));
        }

        // 3. Reopen in BOTH PerObject and Segmented modes: A must never revive!
        for reopen_mode in [ColdStorageMode::PerObject, seg_mode] {
            let m = ColdCacheManager::open_at_with_mode(
                root.clone(),
                64 * 1024 * 1024,
                0,
                16,
                reopen_mode,
            )
            .unwrap();
            assert!(
                m.load(key_a, fp).is_none(),
                "deleted key A must NOT revive from seg1 in mode {reopen_mode:?}"
            );
            assert_eq!(m.load(key_b, fp).expect("B intact").layers[0].keys[0], 0xBB);
            assert_eq!(m.load(key_c, fp).expect("C intact").layers[0].keys[0], 0xCC);
        }

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn segmented_remove_tombstone_respects_quota_and_reserve_floor() {
        let fp = fingerprint();
        let make_block = |id: u32, tag: u8| {
            let toks = vec![id, id + 1101, id + 2201, id + 3301];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            candidate.layers[0].keys.fill(tag);
            (key, candidate)
        };

        // Case A: Quota enforcement — sealed 64 KiB segment pinned by a held key
        // at exact 64 KiB quota cannot allocate a 32 KiB tombstone segment.
        {
            let root = temp_root("segmented-remove-quota-cap");
            let mode = ColdStorageMode::Segmented {
                segment_bytes: 64 * 1024,
            };
            let m =
                ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024, 0, 16, mode).unwrap();
            let (key_a, blk_a) = make_block(1, 0xA1);
            let (key_b, blk_b) = make_block(2, 0xB1);
            let (_key_c, blk_c) = make_block(3, 0xC1);
            assert!(m.enqueue(blk_a).unwrap());
            assert!(m.enqueue(blk_b).unwrap());
            assert!(m.enqueue(blk_c).unwrap());
            assert!(m.drain(Duration::from_secs(10)));
            assert_eq!(m.total_bytes(), 64 * 1024);

            let _hold = m.hold_keys(vec![key_b]);
            assert!(
                !m.remove(&key_a),
                "tombstone write must fail when quota is pinned by held segment"
            );
            assert_eq!(
                m.total_bytes(),
                64 * 1024,
                "failed tombstone remove must not exceed quota_bytes"
            );
            assert!(
                m.contains(&key_a),
                "failed tombstone remove must keep key indexed"
            );
            let seg_count = fs::read_dir(&root)
                .unwrap()
                .filter_map(|e| e.ok())
                .filter(|e| {
                    e.file_name()
                        .to_str()
                        .and_then(segment::parse_segment_file_name)
                        .is_some()
                })
                .count();
            assert_eq!(seg_count, 1, "no extra tombstone segment may be created");

            drop(_hold);
            drop(m);
            let _ = fs::remove_dir_all(root);
        }

        // Case B: Reserve floor enforcement — active 48 KiB segment pinned by a
        // held key with only 8 KiB above reserve (< 16 KiB tombstone slot) must
        // refuse the tombstone append without breaching reserve_bytes.
        {
            let root = temp_root("segmented-remove-reserve-floor");
            let reserve = 10 * GIB;
            let mode = ColdStorageMode::Segmented {
                segment_bytes: 256 * 1024,
            };
            let m = ColdCacheManager::open_at_with_mode(
                root.clone(),
                64 * 1024 * 1024,
                reserve,
                16,
                mode,
            )
            .unwrap();
            *m.shared.space_override.lock().unwrap() = Some(Box::new(move || {
                Ok((100 * GIB, reserve + 100 * 1024 * 1024))
            }));

            let (key_a, blk_a) = make_block(10, 0xA2);
            let (key_b, blk_b) = make_block(11, 0xB2);
            assert!(m.enqueue(blk_a).unwrap());
            assert!(m.enqueue(blk_b).unwrap());
            assert!(m.drain(Duration::from_secs(10)));
            assert_eq!(m.total_bytes(), 48 * 1024);

            let _hold = m.hold_keys(vec![key_b]);
            *m.shared.space_override.lock().unwrap() =
                Some(Box::new(move || Ok((100 * GIB, reserve + 8 * 1024))));

            assert!(
                !m.remove(&key_a),
                "tombstone append must fail when disk headroom above reserve is < 16 KiB"
            );
            assert_eq!(m.total_bytes(), 48 * 1024);
            assert!(m.contains(&key_a));

            let seg_len = fs::read_dir(&root)
                .unwrap()
                .filter_map(|e| e.ok())
                .find(|e| {
                    e.file_name()
                        .to_str()
                        .and_then(segment::parse_segment_file_name)
                        .is_some()
                })
                .expect("active segment exists")
                .metadata()
                .unwrap()
                .len();
            assert_eq!(
                seg_len,
                48 * 1024,
                "active segment must not grow on disk when reserve check refuses tombstone"
            );

            drop(_hold);
            drop(m);
            let _ = fs::remove_dir_all(root);
        }
    }

    #[test]
    fn segmented_failed_dir_sync_rolls_back_published_segment() {
        let root = temp_root("segmented-failed-dir-sync-rollback");
        let fp = fingerprint();
        let mode = ColdStorageMode::Segmented {
            segment_bytes: 256 * 1024,
        };
        let toks = vec![77, 88, 99, 111];
        let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
        let mut blk = block(key);
        blk.tokens = toks;
        blk.layers[0].keys.fill(0x5A);

        {
            let m =
                ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 16, mode)
                    .unwrap();
            *m.shared.dir_sync_override.lock().unwrap() = Some(Box::new(|| {
                Err(std::io::Error::other("injected dir sync failure"))
            }));

            assert!(m.enqueue(blk).unwrap());
            assert!(
                !m.drain(Duration::from_secs(10)),
                "drain must report failure when segment directory sync fails"
            );
            assert!(!m.contains(&key));
            assert_eq!(m.total_bytes(), 0);
            assert_eq!(m.stats().write_errors, 1);

            let leftover: Vec<String> = fs::read_dir(&root)
                .unwrap()
                .filter_map(|e| e.ok())
                .filter_map(|e| e.file_name().into_string().ok())
                .filter(|name| {
                    segment::parse_segment_file_name(name).is_some()
                        || segment::parse_segment_temp_pid(name).is_some()
                })
                .collect();
            assert!(
                leftover.is_empty(),
                "failed dir-sync must roll back published segment and temp files (leftover: {leftover:?})"
            );
        }

        // Reopen fresh: nothing may reappear from the rolled-back write!
        let m2 = ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 16, mode)
            .unwrap();
        assert!(m2.load(key, fp).is_none());
        assert_eq!(m2.total_bytes(), 0);

        drop(m2);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn segmented_close_waits_for_in_flight_remove_tombstone_lock() {
        let root = temp_root("segmented-close-waits-for-remove-tombstone");
        let fp = fingerprint();
        let mode = ColdStorageMode::Segmented {
            segment_bytes: 256 * 1024,
        };
        let make_block = |id: u32, tag: u8| {
            let toks = vec![id, id + 1301, id + 2601, id + 3901];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            candidate.layers[0].keys.fill(tag);
            (key, candidate)
        };

        let (key_a, blk_a) = make_block(1, 0xAA);
        let (key_b, blk_b) = make_block(2, 0xBB);

        let m1 = Arc::new(
            ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 16, mode)
                .unwrap(),
        );
        assert!(m1.enqueue(blk_a).unwrap());
        assert!(m1.enqueue(blk_b).unwrap());
        assert!(m1.drain(Duration::from_secs(10)));

        // Pause `remove(&key_a)` right inside active-segment tombstone I/O
        // (holding `seg_append_mu` + `active_seg_busy = true`, `index` dropped).
        let (entered_tx, entered_rx) = mpsc::sync_channel::<()>(1);
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let gate = Mutex::new(Some((entered_tx, release_rx)));
        *m1.shared.remove_tombstone_io_hook.lock().unwrap() = Some(Box::new(move || {
            if let Some((entered, release)) = gate.lock().unwrap().take() {
                let _ = entered.send(());
                let _ = release.recv();
            }
        }));

        let m1_rem = Arc::clone(&m1);
        let t_remove = std::thread::spawn(move || m1_rem.remove(&key_a));
        entered_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("remove() must enter active-segment tombstone I/O");

        // Concurrently call `close()` while `remove()` is paused mid-write.
        let m1_close = Arc::clone(&m1);
        let t_close = std::thread::spawn(move || m1_close.close(Duration::from_secs(10)));

        // Wait until `close()` has flipped `stopped = true` and woken the writer
        // into `ReleaseOnExit::drop`, then give it a short window to verify it
        // stays blocked on `seg_append_mu` rather than sealing/unlocking early.
        let deadline = Instant::now() + Duration::from_secs(5);
        while !m1.shared.stopped.load(Ordering::Acquire) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(m1.shared.stopped.load(Ordering::Acquire));
        std::thread::sleep(Duration::from_millis(25));

        assert!(
            !*m1.shared.writer_exited.0.lock().unwrap(),
            "ReleaseOnExit must block on seg_append_mu while remove() tombstone I/O is in flight"
        );

        // Open a tight-quota sibling manager: because `ReleaseOnExit` did NOT
        // release `LOCK_EX` on the active segment, the sibling MUST NOT evict it!
        let m2 = ColdCacheManager::open_at_with_mode(
            root.clone(),
            32 * 1024,
            0,
            8,
            ColdStorageMode::Segmented {
                segment_bytes: 64 * 1024,
            },
        )
        .unwrap();
        assert_eq!(
            m2.fit_quota(),
            0,
            "sibling manager must NOT evict active segment while remove() is mid-tombstone during close()"
        );
        drop(m2);

        // Release `remove()`: tombstone commits durably, then `ReleaseOnExit`
        // seals/unlocks the segment and `close()` returns cleanly.
        drop(release_tx);
        assert!(t_remove.join().unwrap(), "remove(A) must commit durably");
        assert!(t_close.join().unwrap(), "close() must finish cleanly");
        *m1.shared.remove_tombstone_io_hook.lock().unwrap() = None;
        drop(m1);

        // Reopen fresh: A stays deleted and B survives intact!
        let m3 = ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 16, mode)
            .unwrap();
        assert!(
            m3.load(key_a, fp).is_none(),
            "tombstone committed during concurrent close() must persist across reopen"
        );
        assert_eq!(
            m3.load(key_b, fp).expect("B survives intact").layers[0].keys[0],
            0xBB
        );

        drop(m3);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn segmented_overlapping_managers_dead_tombstone_cycle_reaps_to_zero() {
        let root = temp_root("segmented-overlapping-dead-cycle");
        let fp = fingerprint();
        let mode = ColdStorageMode::Segmented {
            segment_bytes: 256 * 1024,
        };
        let make_block = |id: u32, tag: u8| {
            let toks = vec![id, id + 1401, id + 2801, id + 4201];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            candidate.layers[0].keys.fill(tag);
            (key, candidate)
        };

        let (key_k, blk_k1) = make_block(1, 0x11);
        let (key_l, blk_l) = make_block(2, 0x22);
        let (_, blk_k2) = make_block(1, 0x33);

        // Manager A writes {K, L} into active S1 and stays open (holding LOCK_EX).
        let m_a = ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 16, mode)
            .unwrap();
        assert!(m_a.enqueue(blk_k1).unwrap());
        assert!(m_a.enqueue(blk_l).unwrap());
        assert!(m_a.drain(Duration::from_secs(10)));

        // Manager B opens same dir, writes K_new into active S2, then deletes L
        // (appending tomb(L) into S2 -> S2 depends on S1).
        let m_b = ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 16, mode)
            .unwrap();
        assert!(m_b.enqueue(blk_k2).unwrap());
        assert!(m_b.drain(Duration::from_secs(10)));
        assert!(m_b.remove(&key_l));

        // Manager A (still indexing L as live in S1) deletes K (appending
        // tomb(K) into S1 -> S1 depends on S2 after replay!).
        assert!(m_a.remove(&key_k));

        drop(m_a);
        drop(m_b);

        let seg_count_before = fs::read_dir(&root)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| {
                e.file_name()
                    .to_str()
                    .and_then(segment::parse_segment_file_name)
                    .is_some()
            })
            .count();
        assert_eq!(seg_count_before, 2, "S1 and S2 must both exist on disk");

        // Fresh Manager C recovers the overlapping cycle S1 <-> S2 (both 0 live
        // keys) and must crash-safely compact and reap both down to 0 bytes!
        let m_c = ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 16, mode)
            .unwrap();
        assert_eq!(
            m_c.total_bytes(),
            0,
            "dead mutual tombstone cycle S1 <-> S2 must be reclaimed to 0 bytes on startup"
        );
        assert!(m_c.load(key_k, fp).is_none());
        assert!(m_c.load(key_l, fp).is_none());

        let seg_count_after = fs::read_dir(&root)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| {
                e.file_name()
                    .to_str()
                    .and_then(segment::parse_segment_file_name)
                    .is_some()
            })
            .count();
        assert_eq!(
            seg_count_after, 0,
            "neither cycle segments nor temporary covering segment may remain on disk"
        );

        drop(m_c);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn segmented_overlapping_managers_live_cycle_evicts_and_survives_partial_unlink_fault() {
        let fp = fingerprint();
        let mode = ColdStorageMode::Segmented {
            segment_bytes: 256 * 1024,
        };
        let make_block = |id: u32, tag: u8| {
            let toks = vec![id, id + 1501, id + 3001, id + 4501];
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &toks, &[], 0, 0);
            let mut candidate = block(key);
            candidate.tokens = toks;
            candidate.layers[0].keys.fill(tag);
            (key, candidate)
        };

        let setup_live_cycle = |root: &Path| {
            let (key_x, blk_x) = make_block(1, 0x10);
            let (key_k, blk_k1) = make_block(2, 0x11);
            let (key_l, blk_l) = make_block(3, 0x22);
            let (key_y, blk_y) = make_block(4, 0x20);
            let (_, blk_k2) = make_block(2, 0x33);

            let m_a = ColdCacheManager::open_at_with_mode(
                root.to_path_buf(),
                64 * 1024 * 1024,
                0,
                16,
                mode,
            )
            .unwrap();
            assert!(m_a.enqueue(blk_x).unwrap());
            assert!(m_a.enqueue(blk_k1).unwrap());
            assert!(m_a.enqueue(blk_l).unwrap());
            assert!(m_a.drain(Duration::from_secs(10)));

            let m_b = ColdCacheManager::open_at_with_mode(
                root.to_path_buf(),
                64 * 1024 * 1024,
                0,
                16,
                mode,
            )
            .unwrap();
            assert!(m_b.enqueue(blk_y).unwrap());
            assert!(m_b.enqueue(blk_k2).unwrap());
            assert!(m_b.drain(Duration::from_secs(10)));
            assert!(m_b.remove(&key_l));

            assert!(m_a.remove(&key_k));

            drop(m_a);
            drop(m_b);
            (key_x, key_y, key_k, key_l)
        };

        // Case A: Live mutual cycle S1 {X} <-> S2 {Y} evicts cleanly under tight quota.
        {
            let root = temp_root("segmented-live-cycle-evict");
            let (key_x, key_y, key_k, key_l) = setup_live_cycle(&root);

            let m_c =
                ColdCacheManager::open_at_with_mode(root.clone(), 32 * 1024, 0, 16, mode).unwrap();
            assert_eq!(m_c.load(key_x, fp).expect("X live").layers[0].keys[0], 0x10);
            assert_eq!(m_c.load(key_y, fp).expect("Y live").layers[0].keys[0], 0x20);
            assert!(m_c.load(key_k, fp).is_none());
            assert!(m_c.load(key_l, fp).is_none());
            {
                let idx = m_c.shared.index.lock().unwrap();
                assert_eq!(idx.segments.find_sink_tombstone_cycles().len(), 1);
            }

            assert!(
                m_c.fit_quota() >= 1,
                "Pass 4 cycle eviction must evict live mutual cycle S1 <-> S2"
            );
            assert_eq!(m_c.total_bytes(), 0);
            drop(m_c);

            let m_d =
                ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 16, mode)
                    .unwrap();
            assert!(m_d.load(key_k, fp).is_none());
            assert!(m_d.load(key_l, fp).is_none());
            assert_eq!(m_d.total_bytes(), 0);
            drop(m_d);
            let _ = fs::remove_dir_all(root);
        }

        // Case B: Partial unlink failure inside live cycle keeps S_cover on disk
        // so deleted keys K and L NEVER resurrect when S1 unlinks and S2 survives!
        {
            let root = temp_root("segmented-live-cycle-partial-unlink");
            let (_key_x, key_y, key_k, key_l) = setup_live_cycle(&root);

            let m_c =
                ColdCacheManager::open_at_with_mode(root.clone(), 32 * 1024, 0, 16, mode).unwrap();
            let (seg1_name, seg2_name) = {
                let idx = m_c.shared.index.lock().unwrap();
                let mut names: Vec<(u64, String)> = idx
                    .segments
                    .segments
                    .values()
                    .map(|s| (s.id, s.file_name.clone()))
                    .collect();
                names.sort_by_key(|(id, _)| *id);
                assert_eq!(names.len(), 2);
                (names[0].1.clone(), names[1].1.clone())
            };

            let fail_s2 = seg2_name.clone();
            *m_c.shared.segment_unlink_fault_hook.lock().unwrap() =
                Some(Box::new(move |name| name == fail_s2));

            let _ = m_c.fit_quota();
            *m_c.shared.segment_unlink_fault_hook.lock().unwrap() = None;

            assert!(
                !root.join(&seg1_name).exists(),
                "S1 must be unlinked during cycle eviction"
            );
            assert!(
                root.join(&seg2_name).exists(),
                "fault-injected S2 remains on disk"
            );
            let surviving_segs: Vec<String> = fs::read_dir(&root)
                .unwrap()
                .filter_map(|e| e.ok())
                .filter_map(|e| e.file_name().into_string().ok())
                .filter(|name| segment::parse_segment_file_name(name).is_some())
                .collect();
            assert_eq!(
                surviving_segs.len(),
                2,
                "S_cover MUST remain alongside surviving S2 so K/L cannot resurrect (got {surviving_segs:?})"
            );
            drop(m_c);

            // Reopen fresh: K & L stay deleted (protected by S_cover!), while
            // surviving live key Y in S2 still loads cleanly!
            let m_d =
                ColdCacheManager::open_at_with_mode(root.clone(), 64 * 1024 * 1024, 0, 16, mode)
                    .unwrap();
            assert!(
                m_d.load(key_k, fp).is_none(),
                "K must NOT resurrect after partial cycle unlink"
            );
            assert!(
                m_d.load(key_l, fp).is_none(),
                "L must NOT resurrect after partial cycle unlink"
            );
            assert_eq!(
                m_d.load(key_y, fp).expect("surviving live Y intact").layers[0].keys[0],
                0x20
            );

            drop(m_d);
            let _ = fs::remove_dir_all(root);
        }
    }

    #[test]
    fn condvar_wakes_blocked_send_offer_and_drain_promptly() {
        use std::sync::mpsc;

        let root = temp_root("condvar-wakeup");
        let manager = Arc::new(ColdCacheManager::open_at(root.clone(), GIB, 0, 1).unwrap());

        // Block the writer inside its first write so the 1-slot block lane fills.
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let gate = Mutex::new(Some((release_rx, entered_tx)));
        *manager.shared.dir_sync_override.lock().unwrap() = Some(Box::new(move || {
            let taken = gate.lock().ok().and_then(|mut g| g.take());
            if let Some((rx, tx)) = taken {
                let _ = tx.send(());
                let _ = rx.recv();
            }
            Ok(())
        }));

        let fp = fingerprint();
        let layout = ColdCacheLayout {
            block_size: 16,
            num_layers: 2,
            num_kv_heads: 1,
            head_size: 8,
            cache_dtype: "Int8".to_string(),
            key_bytes_per_layer: 160,
            value_bytes_per_layer: 144,
        };
        let make_block = |seed: u32| {
            let tokens: Vec<u32> = (0..16).map(|i| seed * 100 + i).collect();
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &tokens, &[], 0, seed as usize);
            ColdCacheBlock {
                key,
                fingerprint: fp,
                tokens,
                layout: layout.clone(),
                layers: vec![
                    ColdLayerBlock {
                        keys: vec![seed as u8; 160],
                        values: vec![!(seed as u8); 144],
                    },
                    ColdLayerBlock {
                        keys: vec![(seed as u8).wrapping_add(1); 160],
                        values: vec![(seed as u8).wrapping_add(2); 144],
                    },
                ],
            }
        };

        let b0 = make_block(1);
        let b1 = make_block(2);
        let b2 = make_block(3);
        let (k0, k1, k2) = (b0.key, b1.key, b2.key);

        assert!(manager.enqueue(b0).unwrap());
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("writer entered first write");
        assert!(
            manager.enqueue(b1).unwrap(),
            "occupies the single queue slot"
        );

        // Launch a blocked `offer` waiter and a blocked `drain` waiter.
        let m_offer = Arc::clone(&manager);
        let offer_handle = std::thread::spawn(move || {
            let started = Instant::now();
            let res = m_offer.offer(
                ColdObject::Block(b2),
                Instant::now() + Duration::from_secs(5),
            );
            (res, started.elapsed())
        });
        let m_drain = Arc::clone(&manager);
        let drain_handle = std::thread::spawn(move || {
            let started = Instant::now();
            let ok = m_drain.drain(Duration::from_secs(5));
            (ok, started.elapsed())
        });

        // Give both waiters a moment to park on `slot_freed_cv`, then release.
        std::thread::sleep(Duration::from_millis(20));
        let released_at = Instant::now();
        release_tx.send(()).unwrap();

        let (offer_res, _offer_total) = offer_handle.join().unwrap();
        assert!(
            matches!(offer_res, Ok(None)),
            "offer must succeed once writer frees a slot"
        );
        let (drain_ok, _drain_total) = drain_handle.join().unwrap();
        assert!(drain_ok, "drain must complete once queue empties");
        assert!(
            released_at.elapsed() < Duration::from_secs(2),
            "condvar wakeup must not stall"
        );
        // `drain_handle` may have observed the empty queue between `b1`
        // landing and `offer_handle` enqueuing `b2`, so drain `b2` now.
        assert!(manager.drain(Duration::from_secs(5)));
        assert!(manager.contains(&k0));
        assert!(manager.contains(&k1));
        assert!(manager.contains(&k2));

        drop(manager);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn condvar_wakes_blocked_waiters_immediately_on_close() {
        let root = temp_root("condvar-close");
        let manager = Arc::new(ColdCacheManager::open_at(root.clone(), GIB, 0, 1).unwrap());
        let seen = manager.shared.slot_epochs();

        let m_waiter = Arc::clone(&manager);
        let waiter = std::thread::spawn(move || {
            let started = Instant::now();
            let woke = m_waiter
                .shared
                .wait_channel_freed_since(seen, Instant::now() + Duration::from_secs(10));
            (woke, started.elapsed())
        });

        std::thread::sleep(Duration::from_millis(20));
        assert!(manager.close(Duration::from_secs(5)));

        let (woke, elapsed) = waiter.join().unwrap();
        assert!(
            woke,
            "wait_slot_freed_since must wake before deadline so caller observes stopped"
        );
        assert!(manager.shared.stopped.load(Ordering::Acquire));
        assert!(
            elapsed < Duration::from_secs(2),
            "close() must wake condvar waiter immediately (took {elapsed:?})"
        );
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn segmented_v2_single_sha256_and_v1_backward_compat_roundtrip() {
        let root = temp_root("segmented-v2-compat");
        fs::create_dir_all(&root).unwrap();
        let fp = fingerprint();
        let layout = ColdCacheLayout {
            block_size: 16,
            num_layers: 2,
            num_kv_heads: 1,
            head_size: 8,
            cache_dtype: "Int8".to_string(),
            key_bytes_per_layer: 160,
            value_bytes_per_layer: 144,
        };

        let make_block = |seed: u32| {
            let tokens: Vec<u32> = (0..16).map(|i| seed * 32 + i).collect();
            let key = ColdCacheKey::chain(ColdGroup::Kv, fp, None, &tokens, &[], 0, seed as usize);
            ColdCacheBlock {
                key,
                fingerprint: fp,
                tokens,
                layout: layout.clone(),
                layers: vec![
                    ColdLayerBlock {
                        keys: vec![seed as u8; layout.key_bytes_per_layer],
                        values: vec![!(seed as u8); layout.value_bytes_per_layer],
                    },
                    ColdLayerBlock {
                        keys: vec![(seed as u8).wrapping_add(11); layout.key_bytes_per_layer],
                        values: vec![(seed as u8).wrapping_add(29); layout.value_bytes_per_layer],
                    },
                ],
            }
        };

        // 1. Hand-craft a legacy v1 `.coldseg` file using `encode_block` (with
        //    inner `payload_checksum`) + `segment::encode_record_aligned` (`REC_FLAG_DATA = 0`).
        let v1_block = make_block(1);
        let v1_payload = encode_block(&v1_block).unwrap();
        let seg1_id = 1u64;
        let seg1_name = segment::segment_file_name(seg1_id);
        let seg1_path = root.join(&seg1_name);
        {
            let page0 = segment::encode_segment_header(seg1_id, 1_000).unwrap();
            let (rec1, _) =
                segment::encode_record_aligned(v1_block.key, fp, &v1_payload, 2_000).unwrap();
            let mut bytes = Vec::with_capacity(page0.len() + rec1.len());
            bytes.extend_from_slice(page0.as_slice());
            bytes.extend_from_slice(rec1.as_slice());
            fs::write(&seg1_path, bytes).unwrap();
        }

        // 2. Open in Segmented mode and write three new blocks via in-place v1
        //    encoder (`REC_FLAG_DATA = 0`, 128-byte header, exact `"checksum"`
        //    so older binaries read every segment cleanly on rollback).
        let mode = ColdStorageMode::Segmented {
            segment_bytes: 1 << 20,
        };
        let new_blocks: Vec<ColdCacheBlock> = (2..5).map(make_block).collect();
        let new_keys: Vec<ColdCacheKey> = new_blocks.iter().map(|b| b.key).collect();
        {
            let manager =
                ColdCacheManager::open_at_with_mode(root.clone(), GIB, 0, 16, mode).unwrap();
            // Hand-crafted v1 block recovers and loads cleanly.
            assert_eq!(manager.load(v1_block.key, fp), Some(v1_block.clone()));
            assert_eq!(
                manager.read_back(v1_block.key, fp, &layout),
                Some(v1_block.clone())
            );

            for blk in &new_blocks {
                assert!(manager.enqueue(blk.clone()).unwrap());
            }
            assert!(manager.drain(Duration::from_secs(10)));

            // Verify new records on disk keep rollback-safe v1 header
            // (`REC_FLAG_DATA = 0`, 128 bytes) AND carry exact SafeTensors
            // `"checksum"` so an older binary's `decode_block` accepts them.
            let (seg_file, loc) = {
                let idx = manager.shared.index.lock().unwrap();
                let entry = idx.entries.get(&new_keys[0]).unwrap();
                let loc = entry.segment.expect("new block must be segmented");
                let seg = idx.segments.segments.get(&loc.seg_id).unwrap();
                (root.join(&seg.file_name), loc)
            };
            let raw = fs::read(&seg_file).unwrap();
            let rec_slice = &raw[loc.offset as usize..(loc.offset + loc.slot_bytes) as usize];
            assert_eq!(
                u32::from_le_bytes(rec_slice[8..12].try_into().unwrap()),
                segment::REC_FLAG_DATA,
                "segment records must keep rollback-safe v1 REC_FLAG_DATA=0"
            );
            let parsed = segment::parse_record_header(rec_slice).expect("valid v1 record header");
            let verified_payload =
                segment::verify_record_payload(&parsed, rec_slice).expect("valid v1 payload");
            assert_eq!(
                decode_block(verified_payload, new_blocks[0].key, fp).expect("older binary decode"),
                new_blocks[0],
                "in-place v1 record payload must pass full inner payload_checksum for rollback safety"
            );

            // Both `load()`, `read_back()`, and coalesced `load_restore_run()` succeed.
            for blk in &new_blocks {
                assert_eq!(manager.load(blk.key, fp), Some(blk.clone()));
                assert_eq!(manager.read_back(blk.key, fp, &layout), Some(blk.clone()));
            }
            let run = manager.load_restore_run(&new_keys, fp, GIB, 16 << 20);
            assert_eq!(run.len(), new_blocks.len());
            for (got, expected) in run.into_iter().zip(&new_blocks) {
                assert_eq!(got, Some(expected.clone()));
            }
            assert!(manager.close(Duration::from_secs(10)));
        }

        // 3. Reopen fresh from disk: all blocks recover cleanly, and single-bit
        //    corruption in a non-tail record is detected & pruned.
        {
            let manager =
                ColdCacheManager::open_at_with_mode(root.clone(), GIB, 0, 16, mode).unwrap();
            assert_eq!(manager.load(v1_block.key, fp), Some(v1_block.clone()));
            for blk in &new_blocks {
                assert_eq!(manager.load(blk.key, fp), Some(blk.clone()));
            }

            // Flip 1 bit inside the middle block's SafeTensors payload.
            let (seg_path, mid_loc) = {
                let idx = manager.shared.index.lock().unwrap();
                let loc = idx.entries.get(&new_keys[1]).unwrap().segment.unwrap();
                let seg = idx.segments.segments.get(&loc.seg_id).unwrap();
                (root.join(&seg.file_name), loc)
            };
            let mut raw = fs::read(&seg_path).unwrap();
            let bit_pos = mid_loc.offset as usize + segment::RECORD_HEADER_BYTES + 24;
            raw[bit_pos] ^= 0x01;
            fs::write(&seg_path, raw).unwrap();

            let before_corrupt = manager.stats().corruptions;
            assert!(
                manager.load(new_keys[1], fp).is_none(),
                "single-bit payload corruption must be rejected"
            );
            assert_eq!(manager.stats().corruptions, before_corrupt + 1);
            assert!(!manager.contains(&new_keys[1]));
            // Sibling blocks in the same segment remain intact.
            assert_eq!(manager.load(new_keys[0], fp), Some(new_blocks[0].clone()));
            assert_eq!(manager.load(new_keys[2], fp), Some(new_blocks[2].clone()));

            assert!(manager.close(Duration::from_secs(10)));
        }
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn drain_on_full_channel_does_not_busy_spin_slot_epoch() {
        use std::sync::mpsc;

        let root = temp_root("drain-no-spin");
        let manager = ColdCacheManager::open_at(root.clone(), GIB, 0, 1).unwrap();

        let (release_tx, release_rx) = mpsc::channel::<()>();
        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let gate = Mutex::new(Some((release_rx, entered_tx)));
        *manager.shared.dir_sync_override.lock().unwrap() = Some(Box::new(move || {
            let taken = gate.lock().ok().and_then(|mut g| g.take());
            if let Some((rx, tx)) = taken {
                let _ = tx.send(());
                let _ = rx.recv();
            }
            Ok(())
        }));

        let fp = fingerprint();
        let layout = ColdCacheLayout {
            block_size: 16,
            num_layers: 1,
            num_kv_heads: 1,
            head_size: 8,
            cache_dtype: "Int8".to_string(),
            key_bytes_per_layer: 160,
            value_bytes_per_layer: 144,
        };
        let make_block = |seed: u32| {
            let tokens: Vec<u32> = (0..16).map(|i| seed * 64 + i).collect();
            ColdCacheBlock {
                key: ColdCacheKey::chain(ColdGroup::Kv, fp, None, &tokens, &[], 0, seed as usize),
                fingerprint: fp,
                tokens,
                layout: layout.clone(),
                layers: vec![ColdLayerBlock {
                    keys: vec![seed as u8; 160],
                    values: vec![!(seed as u8); 144],
                }],
            }
        };

        assert!(manager.enqueue(make_block(1)).unwrap());
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("writer blocked inside dir_sync_override");
        assert!(manager.enqueue(make_block(2)).unwrap());

        // Channel is now completely full (queue_depth = 1). A timed-out `drain`
        // must sleep on `slot_freed_cv` rather than bumping `slot_epoch` on its
        // own `try_send` rollback and busy-spinning.
        let epochs_before = manager.shared.slot_epochs();
        assert!(!manager.drain(Duration::from_millis(60)));
        assert_eq!(
            manager.shared.slot_epochs(),
            epochs_before,
            "failed barrier try_send rollback must NOT advance channel or staging epochs"
        );
        assert_eq!(
            manager.shared.queued_blocks.load(Ordering::Acquire),
            1,
            "barriers must not distort queued_blocks staging count"
        );

        release_tx.send(()).unwrap();
        assert!(manager.drain(Duration::from_secs(5)));

        // Single-barrier `begin_drain` + sliced `wait_timeout` admits ONE
        // barrier and polls it repeatedly without enqueueing extra barriers.
        let (rel2_tx, rel2_rx) = mpsc::channel::<()>();
        let (ent2_tx, ent2_rx) = mpsc::channel::<()>();
        let gate2 = Mutex::new(Some((rel2_rx, ent2_tx)));
        *manager.shared.dir_sync_override.lock().unwrap() = Some(Box::new(move || {
            let taken = gate2.lock().ok().and_then(|mut g| g.take());
            if let Some((rx, tx)) = taken {
                let _ = tx.send(());
                let _ = rx.recv();
            }
            Ok(())
        }));
        assert!(manager.enqueue(make_block(3)).unwrap());
        ent2_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("writer blocked inside second dir_sync_override");
        let barrier = manager
            .begin_drain(Duration::from_secs(5))
            .expect("single barrier admitted");
        assert_eq!(barrier.wait_timeout(Duration::from_millis(15)), None);
        assert_eq!(barrier.wait_timeout(Duration::from_millis(15)), None);
        rel2_tx.send(()).unwrap();
        assert_eq!(barrier.wait_timeout(Duration::from_secs(5)), Some(true));

        assert!(manager.close(Duration::from_secs(5)));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn persist_segment_batch_aborts_cleanly_if_active_segment_unlinked_mid_append() {
        use std::sync::mpsc;

        let root = temp_root("seg-unlink-mid-append");
        let mode = ColdStorageMode::Segmented {
            segment_bytes: 1 << 20,
        };
        let manager =
            Arc::new(ColdCacheManager::open_at_with_mode(root.clone(), GIB, 0, 8, mode).unwrap());
        let fp = fingerprint();
        let layout = ColdCacheLayout {
            block_size: 16,
            num_layers: 1,
            num_kv_heads: 1,
            head_size: 8,
            cache_dtype: "Int8".to_string(),
            key_bytes_per_layer: 160,
            value_bytes_per_layer: 144,
        };
        let make_block = |seed: u32| {
            let tokens: Vec<u32> = (0..16).map(|i| seed * 64 + i).collect();
            ColdCacheBlock {
                key: ColdCacheKey::chain(ColdGroup::Kv, fp, None, &tokens, &[], 0, seed as usize),
                fingerprint: fp,
                tokens,
                layout: layout.clone(),
                layers: vec![ColdLayerBlock {
                    keys: vec![seed as u8; 160],
                    values: vec![!(seed as u8); 144],
                }],
            }
        };

        let b0 = make_block(1);
        let b1 = make_block(2);
        let b2 = make_block(3);
        let (k0, k1, k2) = (b0.key, b1.key, b2.key);
        assert!(manager.enqueue(b0).unwrap());
        assert!(manager.drain(Duration::from_secs(5)));

        let seg_name = {
            let idx = manager.shared.index.lock().unwrap();
            let loc = idx.entries.get(&k0).unwrap().segment.unwrap();
            idx.segments
                .segments
                .get(&loc.seg_id)
                .unwrap()
                .file_name
                .clone()
        };

        // While the writer is mid-append on `seg_name` (`active_seg_busy = true`),
        // unlink the active segment on disk and call `verify_live_and_touch(&[(k0, Kv)])`.
        let seg_path = root.join(&seg_name);
        let m_hook = Arc::clone(&manager);
        let mut fired = false;
        *manager.shared.persist_fault_hook.lock().unwrap() = Some(Box::new(move |stage| {
            if stage == PersistFaultStage::SyncPayload && !fired {
                fired = true;
                let _ = fs::remove_file(&seg_path);
                // Must NOT drop the busy active segment out from under the writer!
                let out = m_hook.verify_live_and_touch(&[(k0, ColdGroup::Kv)]);
                assert!(out.missing.contains(&k0));
            }
            Ok(())
        }));

        let (done_tx, done_rx) = mpsc::channel();
        assert_eq!(
            manager.enqueue_tracked(
                b1,
                MakeRoom::Evict,
                Instant::now() + Duration::from_secs(5),
                done_tx,
            ),
            Ok(true)
        );
        let landed = done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("tracked ack");
        assert!(
            matches!(landed, Landed::Block { key, ok: false } if key == k1),
            "append into unlinked active segment must fail cleanly (got {landed:?})"
        );
        assert!(
            !manager.contains(&k1),
            "phantom key from unlinked active segment must not be indexed"
        );
        assert!(
            !manager.contains(&k0),
            "unlinked active segment must be abandoned cleanly"
        );
        assert_eq!(
            manager.total_bytes(),
            0,
            "unlinked active segment must leave zero ghost quota bytes"
        );
        assert!(manager.stats().write_errors >= 1);
        // The drain barrier covering the failed append must honestly report false.
        assert!(!manager.drain(Duration::from_secs(5)));

        // Clear fault hook and verify subsequent untracked writes rotate cleanly.
        *manager.shared.persist_fault_hook.lock().unwrap() = None;
        assert!(manager.enqueue(b2).unwrap());
        assert!(manager.drain(Duration::from_secs(5)));
        assert!(manager.contains(&k2));
        assert!(manager.load(k2, fp).is_some());

        assert!(manager.close(Duration::from_secs(5)));
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn restore_blocks_run_coalesces_handles_partial_capacity_and_mid_chain_corruption() {
        use crate::metal::MetalDtype;
        use crate::{PagedAttentionConfig, hash_tokens};

        let config = PagedAttentionConfig {
            block_size: 8,
            gpu_memory_mb: 256,
            head_size: 64,
            num_kv_heads: 1,
            num_layers: 1,
            max_seq_len: Some(64),
            max_batch_size: Some(1),
        };
        let pool = match LayerKVPool::new(config, 6, 6, MetalDtype::BFloat16) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!(
                    "skipping restore_blocks_run_coalesces_handles_partial_capacity_and_mid_chain_corruption: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let allocator = Mutex::new(BlockAllocator::new(6, 6, 8));
        let root = temp_root("restore-blocks-run");
        let mode = ColdStorageMode::Segmented {
            segment_bytes: 1 << 20,
        };
        let manager = ColdCacheManager::open_at_with_mode(root.clone(), GIB, 0, 16, mode).unwrap();

        let bytes_per_side = 64 * 8 * 2;
        let fp = fingerprint();
        let mut keys = Vec::new();
        let mut identities = Vec::new();
        let mut expected_kv = Vec::new();
        let mut parent_cold = None;
        let mut parent_hot = 0u64;

        for idx in 0..5usize {
            let src = allocator.lock().unwrap().allocate().unwrap();
            let k_bytes: Vec<u8> = (0..bytes_per_side)
                .map(|i| ((i + idx * 17) % 251) as u8)
                .collect();
            let v_bytes: Vec<u8> = (0..bytes_per_side)
                .map(|i| ((250 - (i % 251) + idx * 13) % 251) as u8)
                .collect();
            pool.write_blocks_from_host(0, &[src.block_id], &k_bytes, &v_bytes)
                .unwrap();
            let tokens: Vec<u32> = (0..8).map(|t| (idx * 8 + t + 1) as u32).collect();
            let cold_key =
                ColdCacheKey::chain(ColdGroup::Kv, fp, parent_cold, &tokens, &[], 0, idx);
            let hot_hash = hash_tokens(&tokens, parent_hot, &[]);
            assert!(
                manager
                    .capture_and_enqueue(&pool, &src, cold_key, fp, &tokens)
                    .unwrap()
            );
            allocator.lock().unwrap().free(src);
            keys.push(cold_key);
            identities.push(RestorePrefixIdentity {
                hot_hash,
                tokens,
                parent_hot_hash: parent_hot,
                extra_keys: Vec::new(),
                cache_salt: 0,
                block_index: idx,
            });
            expected_kv.push((k_bytes, v_bytes));
            parent_cold = Some(cold_key);
            parent_hot = hot_hash;
        }
        assert!(manager.drain(Duration::from_secs(10)));

        // Case 1: Full coalesced run restores all 5 blocks in one call.
        let (restored, stopped) =
            manager.restore_blocks_run(&pool, &allocator, &keys, fp, &identities);
        assert!(!stopped, "full run must not report stopped");
        assert_eq!(restored.len(), 5);
        assert_eq!(manager.stats().hits, 5);
        assert_eq!(manager.stats().misses, 0);
        for (blk, (exp_k, exp_v)) in restored.iter().zip(&expected_kv) {
            let (got_k, got_v) = pool.read_blocks_to_host(0, &[blk.block_id]).unwrap();
            assert_eq!(&got_k, exp_k);
            assert_eq!(&got_v, exp_v);
        }
        let all_tokens: Vec<u32> = identities
            .iter()
            .flat_map(|id| id.tokens.iter().copied())
            .collect();
        {
            let mut alloc = allocator.lock().unwrap();
            let (hits, hit_tokens) = alloc.find_longest_cache_hit(&all_tokens, 8, &[], 0);
            assert_eq!(hit_tokens, 40);
            for h in hits {
                alloc.free(h);
            }
            for r in restored {
                alloc.free(r);
            }
            alloc.purge_prefix_cache();
        }

        // Case 2: Partial allocator capacity (only 2 blocks free) caps the read
        // window to 2 blocks (`stopped = false`), then the next call on `&keys[2..]`
        // sees 0 free blocks, bumps exactly 1 miss, and stops (`stopped = true`).
        let pinned: Vec<Arc<PhysicalBlock>> = {
            let mut alloc = allocator.lock().unwrap();
            (0..4).map(|_| alloc.allocate().unwrap()).collect()
        };
        let (partial, stopped) =
            manager.restore_blocks_run(&pool, &allocator, &keys, fp, &identities);
        assert!(!stopped, "capped 2-block window succeeded cleanly");
        assert_eq!(partial.len(), 2);
        assert_eq!(manager.stats().hits, 7);
        assert_eq!(manager.stats().misses, 0);
        let (empty, stopped_next) =
            manager.restore_blocks_run(&pool, &allocator, &keys[2..], fp, &identities[2..]);
        assert!(stopped_next, "exhausted allocator must stop the walk");
        assert!(empty.is_empty());
        assert_eq!(manager.stats().hits, 7);
        assert_eq!(manager.stats().misses, 1);

        // Corrupt block #2 on disk. While allocator still has 0 free blocks,
        // calling `restore_blocks_run` starting at valid `keys[0]` must NOT
        // decode/prune `keys[2]` or double-count misses!
        let (seg_path, corrupt_loc) = {
            let idx = manager.shared.index.lock().unwrap();
            let loc = idx.entries.get(&keys[2]).unwrap().segment.unwrap();
            let seg = idx.segments.segments.get(&loc.seg_id).unwrap();
            (root.join(&seg.file_name), loc)
        };
        let mut raw = fs::read(&seg_path).unwrap();
        raw[corrupt_loc.offset as usize + segment::RECORD_HEADER_BYTES + 16] ^= 0x80;
        fs::write(&seg_path, raw).unwrap();

        let (zero_cap, stopped_zero) =
            manager.restore_blocks_run(&pool, &allocator, &keys, fp, &identities);
        assert!(stopped_zero);
        assert!(zero_cap.is_empty());
        assert_eq!(
            manager.stats().misses,
            2,
            "zero-capacity stop on keys[0] must count exactly 1 miss"
        );
        assert_eq!(
            manager.stats().corruptions,
            0,
            "keys[2] must not be decoded or pruned when keys[0] cannot allocate"
        );
        assert!(manager.contains(&keys[2]));

        {
            let mut alloc = allocator.lock().unwrap();
            for r in partial {
                alloc.free(r);
            }
            for p in pinned {
                alloc.free(p);
            }
            alloc.purge_prefix_cache();
        }

        // Case 3: Mid-chain corruption (block #2 of 5) with full pool capacity
        // restores exact prefix [0, 1], stops, prunes key #2, and records 1
        // corruption + 1 miss.
        let (prefix, stopped) =
            manager.restore_blocks_run(&pool, &allocator, &keys, fp, &identities);
        assert!(stopped, "mid-chain corruption must stop the walk");
        assert_eq!(prefix.len(), 2);
        assert_eq!(manager.stats().hits, 9);
        assert_eq!(manager.stats().misses, 3);
        assert_eq!(manager.stats().corruptions, 1);
        assert!(!manager.contains(&keys[2]), "corrupt block must be pruned");
        {
            let mut alloc = allocator.lock().unwrap();
            let (hits, hit_tokens) = alloc.find_longest_cache_hit(&all_tokens, 8, &[], 0);
            assert_eq!(hit_tokens, 16, "only intact prefix blocks 0..2 published");
            for h in hits {
                alloc.free(h);
            }
            for r in prefix {
                alloc.free(r);
            }
        }

        assert!(manager.close(Duration::from_secs(10)));
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn restore_blocks_run_private_pool_upload_failure_does_not_evict_entire_batch() {
        use crate::metal::MetalDtype;
        use crate::metal::command_buffer::arm_failure;
        use crate::{PagedAttentionConfig, hash_tokens};

        let config = PagedAttentionConfig {
            block_size: 8,
            gpu_memory_mb: 256,
            head_size: 64,
            num_kv_heads: 1,
            num_layers: 1,
            max_seq_len: Some(64),
            max_batch_size: Some(1),
        };
        let pool = match LayerKVPool::new_private_for_test(config, 4, 4, MetalDtype::BFloat16) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!(
                    "skipping restore_blocks_run_private_pool_upload_failure_does_not_evict_entire_batch: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new_private_for_test failure: {e}"),
        };
        assert!(!pool.is_all_shared());
        let allocator = Mutex::new(BlockAllocator::new(4, 4, 8));
        let root = temp_root("restore-private-no-evict");
        let mode = ColdStorageMode::Segmented {
            segment_bytes: 1 << 20,
        };
        let manager = ColdCacheManager::open_at_with_mode(root.clone(), GIB, 0, 16, mode).unwrap();

        // Populate 4 contiguous cold blocks on disk.
        let bytes_per_side = 64 * 8 * 2;
        let fp = fingerprint();
        let mut keys = Vec::new();
        let mut identities = Vec::new();
        let mut parent_cold = None;
        let mut parent_hot = 0u64;
        for idx in 0..4usize {
            let src = allocator.lock().unwrap().allocate().unwrap();
            let k_bytes = vec![(idx as u8).wrapping_add(1); bytes_per_side];
            let v_bytes = vec![(idx as u8).wrapping_add(11); bytes_per_side];
            pool.write_blocks_from_host(0, &[src.block_id], &k_bytes, &v_bytes)
                .unwrap();
            let tokens: Vec<u32> = (0..8).map(|t| (idx * 8 + t + 1) as u32).collect();
            let cold_key =
                ColdCacheKey::chain(ColdGroup::Kv, fp, parent_cold, &tokens, &[], 0, idx);
            let hot_hash = hash_tokens(&tokens, parent_hot, &[]);
            assert!(
                manager
                    .capture_and_enqueue(&pool, &src, cold_key, fp, &tokens)
                    .unwrap()
            );
            allocator.lock().unwrap().free(src);
            keys.push(cold_key);
            identities.push(RestorePrefixIdentity {
                hot_hash,
                tokens,
                parent_hot_hash: parent_hot,
                extra_keys: Vec::new(),
                cache_salt: 0,
                block_index: idx,
            });
            parent_cold = Some(cold_key);
            parent_hot = hot_hash;
        }
        assert!(manager.drain(Duration::from_secs(10)));

        // Fill all 4 pool slots with distinct cached hot prefixes (0 free
        // non-evicting blocks remain).
        let mut hot_chains: Vec<Vec<u32>> = Vec::new();
        for c in 0..4u32 {
            let toks: Vec<u32> = (0..8).map(|t| 1000 + c * 16 + t).collect();
            let h = hash_tokens(&toks, 0, &[]);
            let mut alloc = allocator.lock().unwrap();
            let blk = alloc.allocate().unwrap();
            assert_eq!(
                alloc.publish_restored_prefix(Arc::clone(&blk), h, &toks, 0, &[], 0, 0),
                Ok(true)
            );
            alloc.free(blk);
            hot_chains.push(toks);
        }
        assert_eq!(allocator.lock().unwrap().num_free_blocks(), 0);

        // Fail the very first private-pool upload: `restore_blocks_run` must
        // evict AT MOST 1 hot prefix (not all 4!), leave >= 3 hot prefixes
        // intact, and count exactly 1 miss.
        let armed = arm_failure("LayerKVPool::write_block_all_layers");
        let (restored, stopped) =
            manager.restore_blocks_run(&pool, &allocator, &keys, fp, &identities);
        drop(armed);

        assert!(stopped);
        assert!(restored.is_empty());
        assert_eq!(manager.stats().misses, 1);

        let surviving_hot = {
            let mut alloc = allocator.lock().unwrap();
            hot_chains
                .iter()
                .filter(|toks| {
                    let (hits, hit_tokens) = alloc.find_longest_cache_hit(toks, 8, &[], 0);
                    for h in hits {
                        alloc.free(h);
                    }
                    hit_tokens == 8
                })
                .count()
        };
        assert_eq!(
            surviving_hot, 3,
            "failed private-pool upload on block 0 must evict at most 1 hot prefix (3 of 4 must survive)"
        );

        assert!(manager.close(Duration::from_secs(10)));
        let _ = fs::remove_dir_all(root);
    }
}
