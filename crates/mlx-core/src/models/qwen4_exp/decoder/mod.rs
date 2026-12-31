use super::{config::Config, math, weights::Store};
use crate::array::{DType, MxArray, scaled_dot_product_attention};
use crate::nn::Activations;
use napi::{Error, Result};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

mod attention_window;
pub mod batch;
pub mod common;
mod cuda_deferred;
mod cuda_verify;
pub mod device_routes;
pub mod draft_cycle;
mod draft_view;
mod draft_window;
pub(super) use draft_window::InlineMtpBatchLane;
pub mod hidden_taps;
pub mod hyper;
pub mod lanes;
pub mod ple;
pub mod prefill;
mod qsa_batch;
mod scheduled_batch;

#[cfg(any(test, feature = "test-hooks"))]
pub use common::trip_cancel_after_checks;
use common::{AttentionProjections, GdnProjections};
pub(super) use cuda_deferred::{
    CudaPendingGdn, DeferredVerifyTicket, TreeVerifyTicket, VerifyAttnLayerTape,
    VerifyGdnLayerTape, VerifyPleLayerTape,
};
pub use device_routes::RouteGuard;
use device_routes::{DecodeHead, DeviceRouteMode};
#[cfg(any(test, feature = "test-hooks"))]
pub use draft_cycle::{
    ChosenRows, DraftRecord, DraftStepper, cuda_tree_capable, draft_turn, draft_turn_within,
    fail_follow_batch_once, follow_history, next_verify_rows,
};
pub use draft_cycle::{DRAFT_VERIFY_ROWS, DraftSlot, load_draft};
pub(super) use draft_view::{draft_target_shape_of, tapped_rows, tapped_tree_rows};
#[cfg(any(test, feature = "test-hooks"))]
pub use hidden_taps::stream_means;
pub use hidden_taps::{TappedRows, draft_reads_next_mix};
#[cfg(any(test, feature = "test-hooks"))]
pub use lanes::fail_lane_start_after_record;
pub use lanes::{LANE_ROWS, Lane, VERIFY_LANE_MAX_TOTAL_ROWS, VerifyLane, VerifyTreeLane};
pub use prefill::GroupLimit;
#[allow(unused_imports)]
pub(super) use prefill::{GroupPass, ResumablePrefill, ResumablePrefillOutcome};
unsafe extern "C" {
    fn mlx_qwen4_lm_head_q6k_argmax(
        x: *mut mlx_sys::mlx_array,
        w_u32: *mut mlx_sys::mlx_array,
        scales_i8: *mut mlx_sys::mlx_array,
        biases_f16: *mut mlx_sys::mlx_array,
        round_bf16: bool,
    ) -> *mut mlx_sys::mlx_array;
}

pub fn lm_head_q6k_argmax(
    x: &MxArray,
    w_u32: &MxArray,
    scales_i8: &MxArray,
    biases_f16: &MxArray,
    round_bf16: bool,
) -> Result<Option<MxArray>> {
    let raw = unsafe {
        mlx_qwen4_lm_head_q6k_argmax(
            x.as_raw_ptr(),
            w_u32.as_raw_ptr(),
            scales_i8.as_raw_ptr(),
            biases_f16.as_raw_ptr(),
            round_bf16,
        )
    };
    if raw.is_null() {
        Ok(None)
    } else {
        MxArray::from_handle(raw, "Qwen4 lm_head Q6K Tiled64 argmax").map(Some)
    }
}
pub use qsa_batch::{
    GdnVerifyTape, MetalPendingGdn, PleVerifyTape, QsaVerifyTape, VerifyLaneTicket,
    gdn_verify_batch_config_eligible,
};
use qsa_batch::{WaveGdnLayout, WaveQsaLayout};

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static TEST_PREFIX_STATE_FP32: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(any(test, feature = "test-hooks"))]
pub struct PrefixStateFp32Guard(Option<bool>);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for PrefixStateFp32Guard {
    fn drop(&mut self) {
        TEST_PREFIX_STATE_FP32.with(|flag| flag.set(self.0));
    }
}

#[cfg(any(test, feature = "test-hooks"))]
pub fn scoped_prefix_state_fp32(enabled: bool) -> PrefixStateFp32Guard {
    PrefixStateFp32Guard(TEST_PREFIX_STATE_FP32.with(|flag| flag.replace(Some(enabled))))
}

pub fn parse_prefix_state_fp32(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let trimmed = v.trim();
        trimmed.eq_ignore_ascii_case("1")
            || trimmed.eq_ignore_ascii_case("true")
            || trimmed.eq_ignore_ascii_case("yes")
    })
}

/// Env opt-out (`MLX_QWEN4_PREFIX_STATE_FP32=1|true|yes`) that keeps cached
/// prefix-state GDN recurrent matrices in raw FP32 instead of per-32 symmetric
/// INT8 + BF16 scales (default: `false`, matching Splash 1.7.0+).
pub fn prefix_state_fp32_enabled() -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(override_val) = TEST_PREFIX_STATE_FP32.with(std::cell::Cell::get) {
        return override_val;
    }
    if !super::precision::Plan::current().allow_int8_prefix_state() {
        return true;
    }
    parse_prefix_state_fp32(std::env::var("MLX_QWEN4_PREFIX_STATE_FP32").ok().as_deref())
}

/// Slot banks for a window's expert groups: a lease per group, then the
/// release of that group's output before the slots serve the next group.
pub trait GroupBanks {
    fn lease(
        &mut self,
        experts: &[u32],
    ) -> Result<Option<([Arc<super::weights::Weight>; 3], Vec<u32>, usize)>>;
    fn release(&mut self, output: &MxArray) -> Result<()>;
}

#[derive(Clone, Default)]
pub struct LayerCache {
    conv: Option<MxArray>,
    /// Optional origin of `conv` when sliced from a multi-lane `conv_out`
    /// (`[L_prev, hist_len, W]`): `(Weak<MxHandle> of conv, Arc<conv_out>, lane_idx)`.
    /// Validated via `Weak::ptr_eq` against `conv.handle` so overwriting `conv`
    /// anywhere automatically invalidates this hint with zero stale-cache risk.
    pub(super) conv_origin: Option<(
        std::sync::Weak<crate::array::MxHandle>,
        std::sync::Arc<MxArray>,
        u32,
    )>,
    recurrent: Option<MxArray>,
    keys: Option<MxArray>,
    values: Option<MxArray>,
    /// Draft history: the rows of `keys`/`values` this cache owns. Clones
    /// share one buffer and write in place past their own rows, so no cache
    /// may read past its own rows.
    draft_rows: Option<usize>,
    /// Active token rows in preallocated non-paged flat `keys`/`values`
    /// (`[1, kv_heads, cap, head_dim]`). `None` when paged, unallocated, or
    /// managed by `draft_rows`.
    flat_kv_rows: Option<usize>,
    index_tail: Vec<MxArray>,
    /// `[cap_blocks, indexer_head_dim]` (or `[blocks, indexer_head_dim]`) of a
    /// cache without pages. Active block count is `flat_index_blocks` when
    /// `Some`, else `shape_at(0)`.
    index_keys: Option<MxArray>,
    /// Active block rows in preallocated non-paged `index_keys`.
    flat_index_blocks: Option<usize>,
    /// Complete indexer blocks of a paged sequence: their pooled keys live
    /// in the pool's index plane (Splash `PageStorage::indexOffset`).
    index_blocks: usize,
    pub ple_conv: Option<MxArray>,
    /// True when Metal write-before-attention (`sparse_qsa_qkv_prep_store`)
    /// already wrote this window's K/V directly into the paged pool.
    paged_kv_prewritten: bool,
}
impl LayerCache {
    /// Current GDN recurrent state tensor (if initialized on a linear-attention layer).
    pub fn recurrent(&self) -> Option<&MxArray> {
        self.recurrent.as_ref()
    }
    /// The rows of a draft history.
    pub(super) fn draft_row_count(&self) -> usize {
        self.draft_rows.unwrap_or(0)
    }
    /// Whether an indexer key waits for its block.
    pub(super) fn index_pending(&self) -> bool {
        !self.index_tail.is_empty()
    }
    /// Draft rows `[from, to)` and their pooled indexer keys in storage of
    /// their own, evaluated; `None` where the history does not hold them
    /// whole (`ratio` the indexer's compress ratio).
    pub(super) fn draft_segment(
        &self,
        from: usize,
        to: usize,
        ratio: usize,
    ) -> Result<Option<super::prefix_state::Segment>> {
        let ratio = ratio.max(1);
        let (Some(keys), Some(values), Some(index)) = (&self.keys, &self.values, &self.index_keys)
        else {
            return Ok(None);
        };
        if to > self.draft_row_count()
            || !from.is_multiple_of(ratio)
            || !to.is_multiple_of(ratio)
            || to / ratio > self.index_block_count()?
        {
            return Ok(None);
        }
        let segment = super::prefix_state::Segment {
            keys: keys.slice_axis(2, from as i64, to as i64)?.deep_copy()?,
            values: values.slice_axis(2, from as i64, to as i64)?.deep_copy()?,
            index: index
                .slice_axis(0, (from / ratio) as i64, (to / ratio) as i64)?
                .deep_copy()?,
        };
        MxArray::eval_arrays(&[&segment.keys, &segment.values, &segment.index])?;
        Ok(Some(segment))
    }
    /// A draft history of `segments` in order, in a buffer of its own.
    pub(super) fn from_draft_segments(segments: &[super::prefix_state::Segment]) -> Result<Self> {
        if segments.is_empty() {
            return Ok(Self::default());
        }
        let keys = MxArray::concatenate_many(segments.iter().map(|s| &s.keys).collect(), Some(2))?;
        let values =
            MxArray::concatenate_many(segments.iter().map(|s| &s.values).collect(), Some(2))?;
        let index =
            MxArray::concatenate_many(segments.iter().map(|s| &s.index).collect(), Some(0))?;
        MxArray::eval_arrays(&[&keys, &values, &index])?;
        let rows = keys.shape_at(2)? as usize;
        let blocks = index.shape_at(0)? as usize;
        Ok(Self {
            keys: Some(keys),
            values: Some(values),
            draft_rows: Some(rows),
            index_keys: Some(index),
            flat_index_blocks: Some(blocks),
            ..Self::default()
        })
    }
    /// The pooled indexer keys of a draft history.
    #[cfg(any(test, feature = "test-hooks"))]
    pub(super) fn draft_index(&self) -> Option<MxArray> {
        self.active_index_keys().ok().flatten()
    }
    /// (rows, K buffer, V buffer) of a draft history.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn draft_kv(&self) -> Option<(usize, &MxArray, &MxArray)> {
        Some((self.draft_rows?, self.keys.as_ref()?, self.values.as_ref()?))
    }
    /// (K/V rows, indexer blocks, indexer tail rows).
    #[cfg(any(test, feature = "test-hooks"))]
    #[allow(clippy::unwrap_used)]
    pub fn history_shape(&self) -> (usize, usize, usize) {
        let rows = self.draft_rows.or(self.flat_kv_rows).unwrap_or_else(|| {
            self.keys
                .as_ref()
                .map_or(0, |keys| keys.shape_at(2).unwrap() as usize)
        });
        (
            rows,
            self.index_block_count().unwrap(),
            self.index_tail.len(),
        )
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn gdn_state(&self) -> (Option<&MxArray>, Option<&MxArray>) {
        (self.conv.as_ref(), self.recurrent.as_ref())
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_gdn_state_for_test(&mut self, conv: Option<MxArray>, recurrent: Option<MxArray>) {
        self.conv = conv;
        self.conv_origin = None;
        self.recurrent = recurrent;
    }
    pub fn arrays(&self) -> impl Iterator<Item = &MxArray> {
        self.conv
            .iter()
            .chain(self.recurrent.iter())
            .chain(self.ple_conv.iter())
            .chain(self.keys.iter())
            .chain(self.values.iter())
            .chain(self.index_keys.iter())
            .chain(self.index_tail.iter())
    }
}
/// A decode route mode a test pins.
#[cfg(any(test, feature = "test-hooks"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteMode {
    /// Every decode token reads its routes back on the host, as after a
    /// route miss.
    Host,
}
/// How a decode pass over the layers ended. A stop is not an error: an
/// error resets the whole sequence.
pub enum LayerPass {
    /// Every layer and the head ran: the token's output.
    Done(MxArray),
    /// The pass stopped before layer `at`: the layers before it advanced
    /// their caches, layer `at` and later are untouched, `history` too.
    Stopped { at: usize },
}
/// Which route groups a device decode pass reads at a group submit, in
/// place of the live rule (the groups submitted before this one).
#[cfg(any(test, feature = "test-hooks"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupPoll {
    /// None: route entries are not submitted with the groups and a miss
    /// waits for the pass end.
    Never,
    /// The group just submitted too, still in flight.
    InFlight,
    /// The group just submitted too, after the GPU completed it.
    Ready,
    /// The live rule after the GPU completed the earlier groups: the group
    /// is submitted after that wait, so it can still be in flight.
    Older,
}

/// Controls how `prefill_group_inner` and `step_resumable_prefill_pass`
/// populate `Decoder::last_chunk_hidden`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum ChunkHiddenCapture {
    /// Do not populate `last_chunk_hidden` (non-MTP paged / prompt prefills).
    Off,
    /// Slice into `tokens.len()` per-row `[1, 1, 4H]` views (public
    /// `Decoder::prefill_chunk` contract and verification).
    PerRow,
    /// Retain the single contiguous `[1, tokens.len(), 4H]` window directly
    /// for `observe_mtp_chunk` / `observe_mtp_window` (avoids thousands of
    /// per-row `slice_axis` + re-concatenation ops per prefill chunk).
    ContiguousWindow,
}

#[derive(Clone, Default)]
pub struct DecoderState {
    pub caches: Vec<LayerCache>,
    history: Vec<u32>,
    positions: Vec<[i64; 3]>,
    rope_delta: i64,
    media_digests: Vec<super::media::MediaDigest>,
    media_prompt_len: usize,
    last_chunk_hidden: Vec<MxArray>,
    cancelled: Option<Arc<AtomicBool>>,
    route_guard: RouteGuard,
    /// Per-layer pending Metal deferred GDN updates carried across speculative
    /// verify waves so Wave `t+1` folds Wave `t`'s accepted prefix in registers.
    metal_pending_gdn: Vec<Option<MetalPendingGdn>>,
    /// Per-layer pending CUDA deferred GDN updates carried across speculative
    /// verify waves and row parking (`take_state` / `restore_state`) so Wave
    /// `t+1` folds Wave `t`'s accepted branch in registers without synchronous
    /// `gdn::replay` flushes.
    cuda_pending_gdn: Vec<Option<CudaPendingGdn>>,
}
impl DecoderState {
    pub fn media_digests(&self) -> &[super::media::MediaDigest] {
        &self.media_digests
    }
    pub(super) fn has_media(&self) -> bool {
        !self.positions.is_empty() || self.rope_delta != 0 || !self.media_digests.is_empty()
    }
    pub(super) fn last_chunk_hidden(&self) -> &[MxArray] {
        &self.last_chunk_hidden
    }
    pub fn arrays(&self) -> impl Iterator<Item = &MxArray> {
        self.caches
            .iter()
            .flat_map(LayerCache::arrays)
            .chain(self.last_chunk_hidden.iter())
            .chain(
                self.metal_pending_gdn
                    .iter()
                    .flatten()
                    .flat_map(MetalPendingGdn::arrays),
            )
            .chain(
                self.cuda_pending_gdn
                    .iter()
                    .flatten()
                    .flat_map(CudaPendingGdn::arrays),
            )
    }
    pub fn history(&self) -> &[u32] {
        &self.history
    }
    pub(super) fn pending_gdn_count(&self) -> usize {
        self.metal_pending_gdn
            .iter()
            .filter(|s| s.is_some())
            .count()
    }
    pub(super) fn clear_gdn_caches(&mut self) {
        for cache in &mut self.caches {
            cache.recurrent = None;
            cache.conv = None;
            cache.conv_origin = None;
        }
        self.metal_pending_gdn.fill(None);
        self.cuda_pending_gdn.fill(None);
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn caches(&self) -> &[LayerCache] {
        &self.caches
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_cancelled(&mut self, cancelled: Option<Arc<AtomicBool>>) {
        self.cancelled = cancelled;
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn has_any_cuda_pending_gdn(&self) -> bool {
        self.cuda_pending_gdn.iter().any(Option::is_some)
    }
}

/// Reusable constant & per-step 1-element Int32 Metal arrays for solo AR
/// paged/SSD QSA attention and indexer selection (shared across all QSA layers
/// of a decode step without allocating ~50 tiny `MxArray`s per token).
#[derive(Default)]
pub(super) struct SoloMetalQsaScalars {
    zero_1d: Option<MxArray>,
    one_1d: Option<MxArray>,
    zero_1x1: Option<MxArray>,
    qends: Option<(i32, MxArray)>,
    nb: Option<(i32, MxArray)>,
}

impl SoloMetalQsaScalars {
    pub(super) fn zero_1d(&mut self) -> Result<MxArray> {
        if let Some(arr) = &self.zero_1d {
            return Ok(arr.clone());
        }
        let arr = MxArray::from_int32(&[0], &[1])?;
        self.zero_1d = Some(arr.clone());
        Ok(arr)
    }

    pub(super) fn one_1d(&mut self) -> Result<MxArray> {
        if let Some(arr) = &self.one_1d {
            return Ok(arr.clone());
        }
        let arr = MxArray::from_int32(&[1], &[1])?;
        self.one_1d = Some(arr.clone());
        Ok(arr)
    }

    pub(super) fn zero_1x1(&mut self) -> Result<MxArray> {
        if let Some(arr) = &self.zero_1x1 {
            return Ok(arr.clone());
        }
        let arr = MxArray::zeros(&[1, 1], Some(DType::Int32))?;
        self.zero_1x1 = Some(arr.clone());
        Ok(arr)
    }

    pub(super) fn qends(&mut self, val: i32) -> Result<MxArray> {
        if let Some((cached, arr)) = &self.qends
            && *cached == val
        {
            return Ok(arr.clone());
        }
        let arr = MxArray::from_int32(&[val], &[1])?;
        self.qends = Some((val, arr.clone()));
        Ok(arr)
    }

    pub(super) fn nb(&mut self, val: i32) -> Result<MxArray> {
        if let Some((cached, arr)) = &self.nb
            && *cached == val
        {
            return Ok(arr.clone());
        }
        let arr = MxArray::from_int32(&[val], &[1])?;
        self.nb = Some((val, arr.clone()));
        Ok(arr)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct HcKeys {
    pub(super) down: Arc<str>,
    pub(super) up: Arc<str>,
    pub(super) inject: Arc<str>,
    pub(super) norm: Arc<str>,
}

impl HcKeys {
    pub(super) fn for_prefix(gguf: bool, scope: &str, hf: &str, gg: &str) -> Self {
        if gguf {
            Self {
                down: Arc::from(format!("{gg}_down.weight")),
                up: Arc::from(format!("{gg}_up.weight")),
                inject: Arc::from(format!("{gg}_inject.weight")),
                norm: Arc::from(format!("{gg}_norm.weight")),
            }
        } else {
            Self {
                down: Arc::from(format!("{scope}{hf}.input_mix_weight_down.weight")),
                up: Arc::from(format!("{scope}{hf}.input_mix_weight_up.weight")),
                inject: Arc::from(format!("{scope}{hf}.block_inject_weight.weight")),
                norm: Arc::from(format!("{scope}{hf}.hc_norm.weight")),
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct GdnKeys {
    pub(super) fused_qkv_gate: Option<Arc<str>>,
    pub(super) qkv: Arc<str>,
    pub(super) z: Arc<str>,
    pub(super) fused_ba: Option<Arc<str>>,
    pub(super) a: Arc<str>,
    pub(super) b: Arc<str>,
    pub(super) a_log: Arc<str>,
    pub(super) dt_bias: Arc<str>,
    pub(super) conv1d: Arc<str>,
    pub(super) norm: Arc<str>,
    pub(super) out_proj: Arc<str>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct QsaKeys {
    pub(super) q: Arc<str>,
    pub(super) k: Arc<str>,
    pub(super) v: Arc<str>,
    pub(super) o: Arc<str>,
    pub(super) q_norm: Arc<str>,
    pub(super) k_norm: Arc<str>,
    pub(super) iq: Arc<str>,
    pub(super) ik: Arc<str>,
    pub(super) iqk_hf: Arc<str>,
    pub(super) iq_norm: Arc<str>,
    pub(super) ik_norm: Arc<str>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum LayerAttnKeys {
    Gdn(GdnKeys),
    Qsa(QsaKeys),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct MoeKeys {
    pub(super) router_gate: Arc<str>,
    pub(super) shared_gate: Arc<str>,
    /// `[gate, up, down]` shared-expert weight keys (resolved for the active format).
    pub(super) shared_shexp: [Arc<str>; 3],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct LayerWeightKeys {
    pub(super) attn_hc: HcKeys,
    pub(super) mlp_hc: HcKeys,
    pub(super) attn: LayerAttnKeys,
    pub(super) moe: MoeKeys,
}

fn build_layer_weight_keys(
    config: &Config,
    gguf: bool,
    has_tensor: impl Fn(&str) -> bool,
) -> (Vec<LayerWeightKeys>, HcKeys, Arc<str>) {
    let pick =
        |hf: String, gg: String| -> Arc<str> { if gguf { Arc::from(gg) } else { Arc::from(hf) } };
    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for i in 0..config.num_hidden_layers {
        let attn_hc = HcKeys::for_prefix(
            gguf,
            "",
            &format!("layers.{i}.attn_hyper_connection"),
            &format!("blk.{i}.hc_attn"),
        );
        let mlp_hc = HcKeys::for_prefix(
            gguf,
            "",
            &format!("layers.{i}.mlp_hyper_connection"),
            &format!("blk.{i}.hc_ffn"),
        );
        let g = format!("blk.{i}");
        let attn = if config.linear(i) {
            let p = format!("layers.{i}.linear_attn");
            let fused_qkv_gate = if gguf {
                let k = format!("{g}.attn_qkv_gate.weight");
                has_tensor(&k).then(|| Arc::<str>::from(k))
            } else {
                None
            };
            let fused_ba = if gguf {
                let k = format!("{g}.ssm_beta_alpha.weight");
                has_tensor(&k).then(|| Arc::<str>::from(k))
            } else {
                None
            };
            LayerAttnKeys::Gdn(GdnKeys {
                fused_qkv_gate,
                qkv: pick(
                    format!("{p}.in_proj_qkv.weight"),
                    format!("{g}.attn_qkv.weight"),
                ),
                z: pick(
                    format!("{p}.in_proj_z.weight"),
                    format!("{g}.attn_gate.weight"),
                ),
                fused_ba,
                a: pick(
                    format!("{p}.in_proj_a.weight"),
                    format!("{g}.ssm_alpha.weight"),
                ),
                b: pick(
                    format!("{p}.in_proj_b.weight"),
                    format!("{g}.ssm_beta.weight"),
                ),
                a_log: pick(format!("{p}.A_log"), format!("{g}.ssm_a")),
                dt_bias: pick(format!("{p}.dt_bias"), format!("{g}.ssm_dt.bias")),
                conv1d: pick(
                    format!("{p}.conv1d.weight"),
                    format!("{g}.ssm_conv1d.weight"),
                ),
                norm: pick(format!("{p}.norm.weight"), format!("{g}.ssm_norm.weight")),
                out_proj: pick(
                    format!("{p}.out_proj.weight"),
                    format!("{g}.ssm_out.weight"),
                ),
            })
        } else {
            let p = format!("layers.{i}.self_attn");
            LayerAttnKeys::Qsa(QsaKeys {
                q: pick(format!("{p}.q_proj.weight"), format!("{g}.attn_q.weight")),
                k: pick(format!("{p}.k_proj.weight"), format!("{g}.attn_k.weight")),
                v: pick(format!("{p}.v_proj.weight"), format!("{g}.attn_v.weight")),
                o: pick(
                    format!("{p}.o_proj.weight"),
                    format!("{g}.attn_output.weight"),
                ),
                q_norm: pick(
                    format!("{p}.q_norm.weight"),
                    format!("{g}.attn_q_norm.weight"),
                ),
                k_norm: pick(
                    format!("{p}.k_norm.weight"),
                    format!("{g}.attn_k_norm.weight"),
                ),
                iq: Arc::from(format!("{g}.indexer.q_proj.weight")),
                ik: Arc::from(format!("{g}.indexer.k_proj.weight")),
                iqk_hf: Arc::from(format!("{p}.indexer.index_qk_proj.weight")),
                iq_norm: pick(
                    format!("{p}.indexer.q_layernorm.weight"),
                    format!("{g}.indexer.q_norm.weight"),
                ),
                ik_norm: pick(
                    format!("{p}.indexer.k_layernorm.weight"),
                    format!("{g}.indexer.k_norm.weight"),
                ),
            })
        };
        let p_mlp = format!("layers.{i}.mlp");
        let moe = MoeKeys {
            router_gate: pick(
                format!("{p_mlp}.gate.weight"),
                format!("{g}.ffn_gate_inp.weight"),
            ),
            shared_gate: pick(
                format!("{p_mlp}.shared_expert_gate.weight"),
                format!("{g}.ffn_gate_inp_shexp.weight"),
            ),
            shared_shexp: [
                pick(
                    format!("{p_mlp}.shared_expert.gate_proj.weight"),
                    format!("{g}.ffn_gate_shexp.weight"),
                ),
                pick(
                    format!("{p_mlp}.shared_expert.up_proj.weight"),
                    format!("{g}.ffn_up_shexp.weight"),
                ),
                pick(
                    format!("{p_mlp}.shared_expert.down_proj.weight"),
                    format!("{g}.ffn_down_shexp.weight"),
                ),
            ],
        };
        layers.push(LayerWeightKeys {
            attn_hc,
            mlp_hc,
            attn,
            moe,
        });
    }
    let output_hc = HcKeys::for_prefix(gguf, "", "hyper_connection_mixer", "output_hc");
    let lm_head: Arc<str> = if gguf {
        Arc::from("output.weight")
    } else {
        Arc::from("lm_head.weight")
    };
    (layers, output_hc, lm_head)
}

/// Inference-time SSD KV prefetch mode (`MLX_QWEN4_SSD_KV_PREFETCH`).
///
/// Intentional trade-off:
/// - `Auto` (default): enables cross-step `ReadWave` on production SSD-KV pools
///   (`hot_slots >= SSD_KV_MIN_HOT_SLOTS_PER_LAYER`), stays off on tiny synthetic pools.
/// - `On`: explicitly enables cross-step `ReadWave` (`1|true|yes|on|step_ahead`),
///   including on small test pools.
/// - `Off`: disables prefetch (`0|false|no|off`) for strict bit-exact synchronous fault-in.
/// - `Lookahead`: opt-in `L - 3` trained-overlay lookahead + `score_resident`
///   (`MLX_QWEN4_SSD_KV_PREFETCH=lookahead`). Activates ONLY when
///   `index_overlay_lead == Some(3)`, `ssd_kv.is_some()`, and
///   `ssd_kv.active_seq_count() <= 1`; otherwise falls back cleanly to `Auto`
///   (cross-step `ReadWave`) so untrained weights never run `L - 3`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SsdKvPrefetchMode {
    /// Default: enable cross-step `ReadWave` on production SSD-KV pools
    /// (`hot_slots >= SSD_KV_MIN_HOT_SLOTS_PER_LAYER`), stay off on tiny synthetic pools.
    Auto,
    /// Explicitly enabled cross-step `ReadWave` (`1|true|yes|on|step_ahead`),
    /// including on small test pools.
    On,
    /// Explicitly disabled (`0|false|no|off`) for strict bit-exact synchronous fault-in.
    Off,
    /// Opt-in `L - 3` trained-overlay lookahead + `score_resident` (`lookahead`).
    Lookahead,
}

impl SsdKvPrefetchMode {
    /// Parse `MLX_QWEN4_SSD_KV_PREFETCH` using plain case-insensitive trim.
    pub fn parse(value: Option<&str>) -> Self {
        let Some(raw) = value else {
            return Self::Auto;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
            return Self::Auto;
        }
        if trimmed.eq_ignore_ascii_case("0")
            || trimmed.eq_ignore_ascii_case("false")
            || trimmed.eq_ignore_ascii_case("no")
            || trimmed.eq_ignore_ascii_case("off")
        {
            return Self::Off;
        }
        if trimmed.eq_ignore_ascii_case("lookahead") {
            return Self::Lookahead;
        }
        if trimmed.eq_ignore_ascii_case("1")
            || trimmed.eq_ignore_ascii_case("true")
            || trimmed.eq_ignore_ascii_case("yes")
            || trimmed.eq_ignore_ascii_case("on")
            || trimmed.eq_ignore_ascii_case("step_ahead")
        {
            return Self::On;
        }
        eprintln!("Qwen4Exp: unknown MLX_QWEN4_SSD_KV_PREFETCH='{trimmed}'; defaulting to auto");
        Self::Auto
    }

    pub fn from_env() -> Self {
        let val = std::env::var("MLX_QWEN4_SSD_KV_PREFETCH").ok();
        Self::parse(val.as_deref())
    }
}

/// Rotated indexer query (`[M, 4, 128]` BF16) captured at QSA Layer `L` for
/// blending (`0.5 * (q_la + q_prev)`) on the next step's `L - 3` lookahead.
pub(super) struct PrevIqRot {
    /// Starting token position of row `0` (`pos` for AR `[1, 4, 128]`,
    /// `base` for verify `[R, 4, 128]`).
    pub(super) base_pos: usize,
    /// `[M, 4, 128]` BF16 rotated indexer query tensor.
    pub(super) tensor: MxArray,
}

/// In-flight `L - 3` lookahead prediction submitted asynchronously as CB0 at
/// layer `i = target_layer - 3`, joined after CB1 (`i + 1`) to kick a single-layer
/// `ReadPool` fetch overlapping with layer `i + 2`.
pub(super) struct PendingSsdLookahead {
    pub(super) target_layer: usize,
    pub(super) q_layer: usize,
    pub(super) seq_id: u32,
    pub(super) la_ids: MxArray,
    pub(super) write_start: usize,
    pub(super) write_count: usize,
}

/// Per-decoder state for inference-time SSD KV step-ahead and `L - 3` lookahead
/// async prefetching across AR decode, DFlash2 linear verification, and
/// multi-lane scheduled passes.
pub(super) struct SsdKvDecodePrefetchState {
    pub(super) setting: SsdKvPrefetchMode,
    /// Per `seq_id` -> per QSA layer `0..num_qsa`: `[1, topk]` (AR) or
    /// `[R, topk]` (verify) Int32 unbiased top-k block IDs from step `t-1`.
    pub(super) step_ahead_by_seq: std::collections::HashMap<u32, Vec<Option<MxArray>>>,
    /// Per `seq_id` row index into `step_ahead_by_seq[seq_id]` (`0` for AR,
    /// `keep - 1` after DFlash2 commits `keep` verified rows).
    pub(super) step_ahead_row_by_seq: std::collections::HashMap<u32, usize>,
    /// Per `seq_id` -> per QSA layer `0..num_qsa`: rotated indexer query from the
    /// previous step/verify pass for `L - 3` query-space blending.
    pub(super) prev_iq_rot: std::collections::HashMap<u32, Vec<Option<PrevIqRot>>>,
    /// In-flight `L - 3` lookahead prediction submitted in CB0, awaiting CB1 join.
    pub(super) pending_lookahead: Option<PendingSsdLookahead>,
    /// In-pass / pre-propose `ReadPool` wave (multi-layer in Cross-Step mode,
    /// single-layer in `L - 3` Lookahead mode).
    pub(super) wave: Option<super::ssd_kv::PendingSsdPrefetchWave>,
    /// True when `wave` is a single-layer `L - 3` lookahead fetch (closed
    /// immediately once its target QSA layer finishes).
    pub(super) wave_is_lookahead: bool,
    /// Active lane/row count for the in-flight wave (`1` in solo AR, `R` in solo
    /// lookahead verify, `L` in multi-lane) so adaptive cache-bonus pricing
    /// scales by `batch_rows`.
    pub(super) active_wave_lanes: usize,
    /// In-pass transient: `Some(q)` once `finish_async_prefetch_wave_layer`
    /// committed QSA layer `q`.
    pub(super) layer_ready: Option<usize>,
    /// In-pass transient: `Some(q)` when an `L - 3` lookahead fetch landed cleanly
    /// for QSA layer `q`, enabling `paged_indexer_select_resident_only` (`score_resident`).
    pub(super) lookahead_landed_for_layer: Option<usize>,
}

impl SsdKvDecodePrefetchState {
    pub(super) fn new(setting: SsdKvPrefetchMode) -> Self {
        Self {
            setting,
            step_ahead_by_seq: std::collections::HashMap::new(),
            step_ahead_row_by_seq: std::collections::HashMap::new(),
            prev_iq_rot: std::collections::HashMap::new(),
            pending_lookahead: None,
            wave: None,
            wave_is_lookahead: false,
            active_wave_lanes: 1,
            layer_ready: None,
            lookahead_landed_for_layer: None,
        }
    }
}

pub struct Decoder {
    pub prefill_chunk_size: usize,
    /// The tokens one sequence may hold: the memory plan's window once the
    /// load planned it, the trained window before.
    pub context_window: usize,
    /// The prefill scratch a host gate that refused the whole bank set
    /// reserved beside the partial slots; `None` on every other store.
    pub host_prefill_scratch: Option<u64>,
    /// The lane transient the memory plan priced at its allowance context;
    /// a partial store's layer-major group runs inside it.
    pub planned_scratch: Option<u64>,
    /// A test that sizes admission through the prefill window keeps its
    /// window across the turn opens that re-derive it from the plan.
    #[cfg(any(test, feature = "test-hooks"))]
    pub prefill_window_pin: Option<usize>,
    // Like TrackFastModel's retained configuration, share immutable metadata
    // across forward helpers instead of copying its strings/lists per layer.
    pub config: Arc<Config>,
    /// Active precision & fast-path governance plan (`Plan::current()` at load).
    pub precision: super::precision::Plan,
    pub weights: Store,
    pub caches: Vec<LayerCache>,
    pub history: Vec<u32>,
    pub positions: Vec<[i64; 3]>,
    pub rope_delta: i64,
    pub media_digests: Vec<super::media::MediaDigest>,
    /// Token position immediately past the last image placeholder in this
    /// sequence (retained across prefix-state restores when `positions` is
    /// empty so `template_history_comparison_tokens` still collapses image
    /// runs).
    pub media_prompt_len: usize,
    pub cancelled: Option<Arc<AtomicBool>>,
    /// Splash `Engine::stop` ends a lane at its pass boundary: inside a
    /// decode pass the cancel flag is left to the step-boundary snapshot,
    /// so a stop never fails the pass (or a batched pass's peer rows).
    pub decode_pass: bool,
    /// Active during single-chunk stateless `prefill_decision` (`tokens.len() > 1`,
    /// no KV pool) where `Decoder::reset()` runs immediately afterward: skips
    /// unused KV/GDN/indexer persistence without affecting multi-chunk or chat paths.
    pub(super) stateless_decision: bool,
    pub paged: Option<crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter>,
    pub ssd_kv: Option<super::ssd_kv::SsdKvPool>,
    /// Active sequence ID for single-sequence `Decoder` operations backed by
    /// `ssd_kv` (`None` defaults to `PRIMARY_SEQ_ID = 0` for solo callers).
    pub(in super::super) active_ssd_seq: Option<u32>,
    /// Trained Qwen4 index overlay lead distance (`Some(3)` when a validated
    /// `qwen4-index.safetensors` overlay is attached, else `None`).
    index_overlay_lead: Option<usize>,
    pub(super) ssd_kv_prefetch: SsdKvDecodePrefetchState,
    paged_chunk_start: usize,
    scope: String,
    /// Block index of an inline GGUF MTP layer while executing inside
    /// `draft_rows` (`self.scope` stays empty so `self.gguf()` remains true
    /// and GGUF keys + non-centered norms stay active).
    inline_mtp_active: Option<usize>,
    position_override: Option<usize>,
    rotary_tables: std::cell::RefCell<math::RotaryWindowCache>,
    /// Per-window cached `[T, rope_dims/2]` BF16 `(cos, sin)` tables shared across
    /// all full-attention layers for Metal write-before-attention QSA prefill.
    rotary_cos_sin_cache: std::cell::RefCell<Option<(usize, usize, bool, MxArray, MxArray)>>,
    /// Per-window cached `(base, t, ratio, max_nb, row_to_lane, nb_per_row, query_ends)`
    /// Int32 metadata arrays shared across all sparse QSA full-attention layers in a
    /// prefill chunk (avoids rebuilding identical host `Vec<i32>`s 10–12× per chunk).
    sparse_qsa_meta_cache:
        std::cell::RefCell<Option<(usize, usize, usize, usize, MxArray, MxArray, MxArray)>>,
    /// Cached 1-element Int32 Metal scalars shared across solo AR QSA layers.
    solo_metal_qsa_scalars: std::cell::RefCell<SoloMetalQsaScalars>,
    /// Per-sequence cached `[num_blocks]` page-table `MxArray` for `gather_window`.
    gather_block_cache: std::cell::RefCell<super::paged::GatherBlockTableCache>,
    /// Cached `[head_dim]` BF16 Q/K norm weights for fused CUDA `qk_norm_rope_kv_store`
    /// (avoids per-step F32->BF16 casts without altering residency accounting).
    cuda_qk_norm_bf16: std::collections::HashMap<String, MxArray>,
    /// Reusable per-step Int32 metadata for solo paged CUDA AR attention
    /// (`cuda_paged_attention_single`), shared across all 12 QSA layers of a token.
    cuda_solo_ar_qsa_meta: Option<attention_window::SoloArQsaMeta>,
    /// Reusable per-step `(pos, pos_arr, qends)` metadata for solo CUDA SSD-KV
    /// AR decode (`cuda_ssd_kv_attention_single`), shared across all QSA layers
    /// of a token.
    cuda_ssd_ar_step_meta: Option<(usize, MxArray, MxArray)>,
    /// Reusable per-window Int32 metadata for paged CUDA prefill attention
    /// (`cuda_paged_attention_window`), shared across all QSA layers of a chunk.
    cuda_prefill_window_qsa_meta: Option<attention_window::PrefillWindowQsaMeta>,
    /// Cached FP32 `(scale, dt)` per GDN layer so `gdn_mix`/`gdn_batch` never
    /// repeat `dense().astype(F32)` on every token/verify cycle.
    cuda_gdn_scale_dt: std::collections::HashMap<usize, (MxArray, MxArray)>,
    /// Decoder-lifetime cached zero placeholder tensors for multi-lane CUDA
    /// tree GDN (`dummy_conv`, `dummy_state`, `dummy_prev`).
    cuda_tree_gdn_dummies: cuda_deferred::CudaTreeGdnDummyCache,
    /// Precomputed per-layer PLE constants, safetensors shard ranges, and
    /// formatted weight keys (populated once in `Decoder::new`).
    ple_meta: Vec<Option<ple::PleLayerMeta>>,
    /// Pre-resolved immutable per-layer tensor keys (populated once in `Decoder::new`),
    /// avoiding per-layer `format!` allocations across decode/verify/prefill hot paths.
    layer_keys: Vec<LayerWeightKeys>,
    /// Pre-resolved immutable output hyper-connection keys (populated once in `Decoder::new`).
    output_hc_keys: HcKeys,
    /// Pre-resolved immutable `lm_head` tensor key (`"output.weight"` or `"lm_head.weight"`).
    lm_head_key: Arc<str>,
    /// Cross-chunk prefetched async PLE batch for Chunk `N+1` decoded on
    /// `PlePool` / `SafePlePool` while Chunk `N` executes its remaining GPU layers.
    next_chunk_ple: Option<ple::PrefetchedChunkPle>,
    /// At most one speculatively pre-armed async PLE batch for a scheduled
    /// prefill sequence (Chunk 0 pre-armed before a decode wave, or Chunk N+1
    /// carried across budgeted pause/resume passes). Preserved across
    /// `take_state()`/`restore_state()`/`reset_sequence_fields()` and peer
    /// `reset()` so interleaved decode row switches never abort it; cleared
    /// explicitly by `Inner::reset_caches` and per-sequence lifecycle cleanup.
    scheduled_chunk_ple: Option<(
        crate::transformer::paged_kv_cache_adapter::SeqId,
        ple::PrefetchedChunkPle,
    )>,
    /// Cached linear-chain parent index arrays `[-1, 0, ..., r - 2]` (`[r]` Int32)
    /// for `r in 1..=8`, reused by Metal fused PLE in `verify_lanes`.
    pub ple_chain_parents: [Option<MxArray>; 8],
    /// Cached check of whether every GDN layer's `norm` and `conv1d` weights are
    /// Float32 (required by Metal AOT `gdn_verify_tree_deferred`).
    pub metal_gdn_weights_f32: Option<bool>,
    /// Deferred Metal tree-commit arrays (PLE conv, QSA index planes/tails)
    /// held until fused into the next `propose_tree_lattice` eval or drained at
    /// any boundary via [`Self::flush_pending_tree_commit`].
    pub pending_tree_commit_flush: Vec<MxArray>,
    /// True when a deferred Metal tree commit also left unsubmitted dirty
    /// KV compaction / index pool writes on `self.paged`.
    pub has_deferred_tree_commit_pool_writes: bool,
    /// True when an asynchronously submitted Metal tree commit (solo flushed
    /// or multi-lane async commit) included KV compaction / index pool writes
    /// that have not yet been confirmed by checked GPU stream sync.
    pub has_submitted_tree_commit_pool_writes: bool,
    /// Commit-scoped paged-pool GPU sync fault epoch captured when a pending
    /// Metal tree commit registers deferred or submitted pool writes. Checking
    /// `adapter.gpu_sync_fault_epoch() != base` isolates new post-commit pool
    /// faults from stale pre-wave faults; `None` falls back to sticky
    /// `adapter.is_gpu_sync_faulted()` for synthetic unit tests that arm pool
    /// write flags directly.
    pub pending_tree_commit_fault_epoch: Option<u64>,
    /// Owning sequence IDs of active unconfirmed Metal tree commits (both
    /// unsubmitted deferred solo writes and already-submitted async commits
    /// awaiting checked GPU completion). Used so peer teardown/eviction never
    /// discards another active sequence's committed KV/index writes and any
    /// completion failure quarantines EVERY committed owner.
    pub pending_tree_commit_seqs: Vec<crate::transformer::paged_kv_cache_adapter::SeqId>,
    /// Per-sequence quarantine of failed deferred Metal solo tree commits.
    /// Keying by `SeqId` isolates a failed owner so healthy peer lanes continue
    /// proposing/decoding unaffected while the failed owner fails closed on its
    /// next step and invalidates warm reuse in `finalize_paged_turn`.
    failed_tree_commit_seqs:
        std::collections::HashMap<crate::transformer::paged_kv_cache_adapter::SeqId, String>,
    /// Wave counter used to throttle macOS `check_forward_headroom` Mach VM
    /// syscalls on fully resident direct loads (`wave 0` and every 64th wave).
    pub verify_headroom_wave: u64,
    /// How `prefill_group_inner` / `step_resumable_prefill_pass` populates
    /// `last_chunk_hidden` (`PerRow` by default for direct `Decoder::prefill_chunk`
    /// callers; `ContiguousWindow` for paged MTP tracking; `Off` on non-MTP paged
    /// and prompt prefills).
    capture_chunk_hidden: ChunkHiddenCapture,
    /// Per-layer pending CUDA deferred GDN recurrent updates (flat speculative verify).
    cuda_pending_gdn: Vec<Option<CudaPendingGdn>>,
    /// Per-layer pending Metal deferred GDN recurrent + conv updates (batched speculative verify).
    metal_pending_gdn: Vec<Option<MetalPendingGdn>>,
    /// Armed during `verify_chunk_deferred`; populated by `verify_layer`.
    cuda_verify_gdn_tape: Option<Vec<Option<VerifyGdnLayerTape>>>,
    /// Armed during `verify_chunk_deferred`; populated by `prefill_group_inner`.
    cuda_verify_row_caches: Option<Vec<Vec<LayerCache>>>,
    /// Armed during single-pass Metal prefill checkpointing: `(local_ckpt, ckpt_caches)`
    /// populated per-layer in-kernel at `local_ckpt = point.row - base`.
    prefill_ckpt: Option<(usize, Vec<LayerCache>)>,
    /// Recurrent prefix cells captured at 1,024-token slab boundaries during
    /// the most recent successful `try_prefill_ssd_kv_layer_grouped*` pass,
    /// drained by `paged.rs::prefill_windows` to seal slabs and populate
    /// `Inner::ssd_prefix_cells`. Cleared on `reset()` and error.
    pub(super) last_layer_prefill_ssd_cells: Vec<(usize, super::prefix_state::Cell)>,
    /// Carried final window + fused `output_hc_norm` output from a verify pass
    /// so `verify_chunk*` avoids slicing+re-concatenating `last_chunk_hidden`.
    cuda_verify_final_window: Option<MxArray>,
    cuda_verify_final_normed: Option<MxArray>,
    /// When true (set by `Step::forward_with_token` on flat CUDA AR), `decode_layers`
    /// flushes `logits + state` asynchronously via `cuda_async_eval` and returns lazy
    /// `logits` so `argmax` fuses into a single GPU sync per token.
    pub cuda_ar_lazy_logits: bool,
    /// Set to `true` by `step_resumable_prefill_pass` when its `Done` path
    /// already ran `synchronize_active_gpu_stream_checked("qwen4::decoder::logits::sync")`
    /// inside `StreamContext`, so `paged.rs::run_scheduled_prefill_pass` does not
    /// redundantly synchronize the active prefill stream a second time.
    pub(in super::super) last_resumable_prefill_synced_active_stream: bool,
    /// Host PLE join/decode/upload wait (ns) accumulated during the latest
    /// resumable prefill slice, excluded from GPU pacing and decode debt.
    pub(in super::super) last_prefill_ple_wait_ns: u64,
    /// Most recent measured prefill GPU window `(ms, chunk_rows, window_layers)`
    /// for chunks with `>= 256` tokens, persisted across sequence resets so a
    /// fresh contended chunk predicts its Pass-0 window time instead of cold-
    /// launching two overlapping windows and doubling decode ITL.
    pub(in super::super) last_prefill_window: Option<(f64, usize, usize)>,
    /// The target's YaRN; `None` within the native window.
    pub(super) yarn: Option<math::Yarn>,
    /// Precomputed `(inv_freq [rope_dims/2] F32, attention_mscale)` for fused
    /// CUDA YaRN QK-Norm/RoPE/KV-store and indexer K-pool compression.
    pub(super) cuda_yarn_params: Option<(MxArray, f32)>,
    verification: Option<Vec<DecoderState>>,
    pub device_routes: DeviceRouteMode,
    /// When set, every index-plane store pushes the plane it wrote.
    index_planes: Option<Vec<MxArray>>,
    /// The residual stream entering each layer of the decode token in
    /// flight, when kept: entry `i` is layer `i`'s input. A pass from layer
    /// `m` keeps entries `0..m` and writes its own from `m` on.
    pub layer_inputs: Option<Vec<MxArray>>,
    /// Tests keep `layer_inputs` (or not) in place of the live rule.
    #[cfg(any(test, feature = "test-hooks"))]
    pub layer_inputs_pin: Option<bool>,
    /// Layer inputs decode passes kept.
    #[cfg(any(test, feature = "test-hooks"))]
    pub kept_layer_inputs: u64,
    /// Tests stop a decode pass before this layer.
    #[cfg(any(test, feature = "test-hooks"))]
    pub stop_before: Option<usize>,
    /// Tests zero the MoE output of this layer once, in the next pass that
    /// runs it: a stand-in for a skipped expert.
    #[cfg(any(test, feature = "test-hooks"))]
    pub poison_moe_at: Option<usize>,
    /// The running request's route guard.
    pub route_guard: RouteGuard,
    /// Layers whose routes a pass read back to the host one at a time.
    #[cfg(any(test, feature = "test-hooks"))]
    pub route_readbacks: u64,
    /// Layers a tentative pass ran through the fused routed+shared kernel.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fused_shared_layers: u64,
    /// The (layer, routes) tape of every checked device decode pass.
    #[cfg(any(test, feature = "test-hooks"))]
    pub route_tapes: Vec<Vec<(usize, Vec<u32>)>>,
    /// Tests read, in place of each hint, experts its layer did not route.
    #[cfg(any(test, feature = "test-hooks"))]
    pub wrong_hints: bool,
    /// (layer, every id it preloaded holds a slot after the token's fills),
    /// per layer a replay preloaded.
    #[cfg(any(test, feature = "test-hooks"))]
    pub preload_checks: Vec<(usize, bool)>,
    /// The most device layers one decode token ran again.
    #[cfg(any(test, feature = "test-hooks"))]
    pub device_rerun_peak: usize,
    /// Tests pick the route groups a group submit reads.
    #[cfg(any(test, feature = "test-hooks"))]
    pub after_group_submit: Option<GroupPoll>,
    /// Device passes a route read stopped before their last layer.
    #[cfg(any(test, feature = "test-hooks"))]
    pub early_stops: u64,
    /// Route reads that found an entry still in flight.
    #[cfg(any(test, feature = "test-hooks"))]
    pub unready_polls: std::cell::Cell<u64>,
    /// Tests pin the decode route mode in place of the live rule.
    #[cfg(any(test, feature = "test-hooks"))]
    pub route_mode_pin: Option<RouteMode>,
    /// Lane steps that ran.
    #[cfg(any(test, feature = "test-hooks"))]
    pub lane_steps: u64,
    /// Multi-lane batched speculative verify waves that ran (`verify_lanes`).
    #[cfg(any(test, feature = "test-hooks"))]
    pub verify_lane_waves: u64,
    #[cfg(any(test, feature = "test-hooks"))]
    pub verify_lane_tree_waves: u64,
    /// When set, every one-token pass pushes (layer, residual stream after
    /// the layer), the tentative pass and its replay alike.
    #[cfg(any(test, feature = "test-hooks"))]
    pub layer_outputs: Option<Vec<(usize, MxArray)>>,
    /// When set, every prefill window, layer-major group and verify pass
    /// pushes (layer, each window's residual stream after the layer).
    #[cfg(any(test, feature = "test-hooks"))]
    pub pass_outputs: Option<Vec<(usize, Vec<MxArray>)>>,
    /// The DFlash2 draft's taps; `None` without a draft.
    hidden_taps: Option<hidden_taps::HiddenTaps>,
    #[cfg(any(test, feature = "test-hooks"))]
    pub submit_log: std::cell::RefCell<Vec<String>>,
    pub last_chunk_hidden: Vec<MxArray>,
    /// The final residual streams of the last layer-major group, one per
    /// window, until its views are taken.
    group_streams: Vec<MxArray>,
    /// Tests pin group mode on or off in place of the live rule.
    #[cfg(any(test, feature = "test-hooks"))]
    pub group_pin: Option<bool>,
    /// Per layer-major union lease: the layer and the group's routes, window
    /// after window.
    #[cfg(any(test, feature = "test-hooks"))]
    pub union_routes: Vec<(usize, Vec<u32>)>,
    /// Per layer-major union lease: the bytes of the arrays the group holds
    /// at its widest (every window's streams, MLP inputs, routes, scores,
    /// routed rows and sums).
    #[cfg(any(test, feature = "test-hooks"))]
    pub group_held: Vec<u64>,
    /// When set, per fill read ahead of its lease: the layer, whether a
    /// victim is a slot the sub-group running beside the reads leased, and
    /// whether those slots' bank rows were unchanged once its rows were
    /// submitted.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fill_bank_checks: Option<Vec<(usize, bool, bool)>>,
    /// Tentative commits taken, each with the windows it covered.
    #[cfg(any(test, feature = "test-hooks"))]
    pub tentative_commits: Vec<usize>,
    /// Every (rows, elapsed) sample handed to the live, in order.
    #[cfg(any(test, feature = "test-hooks"))]
    pub pass_samples: Vec<(usize, std::time::Duration)>,
    /// Runs after every layer sweep of a group, with the layer; tests trip
    /// the wire or cancel between two sweeps through it.
    #[cfg(any(test, feature = "test-hooks"))]
    pub after_sweep: Option<Box<dyn FnMut(&mut Decoder, usize) + Send>>,
    /// The weight budget this store registers with the process-wide cache
    /// limit; re-registered whenever the residency changes, between turns or
    /// between two passes of one request.
    cache_limit_guard: Option<crate::cache_limit::CacheLimitGuard>,
    /// Runs after every observed pass; tests cut the admitted window between
    /// two passes of one prompt through it.
    #[cfg(any(test, feature = "test-hooks"))]
    pub after_pass: Option<Box<dyn FnMut(&mut Decoder) + Send>>,
}
impl Decoder {
    /// Register the budget in force with the process-wide cache limit.
    pub fn register_cache_limit(&mut self) {
        self.cache_limit_guard = None;
        self.cache_limit_guard =
            Some(crate::cache_limit::coordinator().register(self.weights.cache_budget()));
    }

    /// The prefill window is the chunk the memory plan prices.
    pub fn refresh_prefill_window(&mut self) {
        let can_use_cuda_chunk = self.host_prefill_scratch.is_none()
            && self.weights.plan.direct
            && !self.weights.plan.partial_direct_gate
            && self.weights.live.promotions.load(Ordering::Acquire) == 0;
        let planned = super::memory::planned_prefill_chunk(&self.config);
        let window = if crate::accelerator::host_has_metal() {
            super::prefill_chunk_for(&self.config)
        } else if can_use_cuda_chunk {
            planned
        } else {
            planned.min(super::MAX_PREFILL_CHUNK)
        };
        #[cfg(any(test, feature = "test-hooks"))]
        let window = self.prefill_window_pin.unwrap_or(window);
        self.prefill_chunk_size = window;
        self.weights
            .live
            .prefill_chunk_tokens
            .store(self.prefill_chunk_size as u64, Ordering::Release);
    }

    /// The load's memory plan is in force: a sequence holds up to `window`
    /// tokens. A store the host gate refused keeps the prefill scratch that
    /// gate priced at `allowance_tokens`.
    pub fn adopt_plan(&mut self, window: usize, allowance_tokens: u32) {
        self.context_window = window;
        let load_gate = matches!(
            self.weights.live.fallback(),
            Some(super::live::Fallback::LoadGate { .. })
        );
        self.host_prefill_scratch =
            load_gate.then(|| super::load_plan::transient(&self.config, allowance_tokens));
        let scratch_context = if load_gate {
            allowance_tokens
        } else {
            allowance_tokens.max(window.min(u32::MAX as usize) as u32)
        };
        self.planned_scratch = Some(super::load_plan::transient(&self.config, scratch_context));
        self.residency_changed();
    }

    /// The store changed its residency: the budget it registers and the
    /// prefill window it admits follow.
    pub fn residency_changed(&mut self) {
        self.register_cache_limit();
        self.refresh_prefill_window();
    }

    /// [`Store::promote_whole_with`], then the prefill passes of a whole
    /// store: no reservation of the refused gate halves them.
    pub(super) fn promote_whole_with(
        &mut self,
        own: u64,
        gate: &mut impl FnMut(&mut super::memory::Plan, u64, u64, u64) -> Result<()>,
        admit: &mut impl FnMut(u64) -> Result<()>,
    ) -> Result<bool> {
        if !self.weights.promote_whole_with(own, gate, admit)? {
            return Ok(false);
        }
        self.host_prefill_scratch = None;
        if self.planned_scratch.is_some() {
            self.planned_scratch = Some(super::load_plan::transient(
                &self.config,
                self.context_window.min(u32::MAX as usize) as u32,
            ));
        }
        self.device_routes = DeviceRouteMode::Off;
        self.residency_changed();
        Ok(true)
    }

    /// Record a completed pass and run the test admission hook.
    pub(super) fn observe_pass(&mut self, rows: usize, elapsed: std::time::Duration) {
        #[cfg(any(test, feature = "test-hooks"))]
        self.pass_samples.push((rows, elapsed));
        #[cfg(not(any(test, feature = "test-hooks")))]
        let _ = (rows, elapsed);
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(mut hook) = self.after_pass.take() {
            hook(self);
            self.after_pass = Some(hook);
        }
    }

    /// Record a measured prefill GPU window `(ms, chunk_rows, window_layers)`
    /// for chunks large enough (`>= 256` tokens) that linear row/layer scaling
    /// predicts subsequent contended Pass-0 window durations reliably.
    pub(super) fn record_prefill_window_ms(
        &mut self,
        ms: f64,
        chunk_rows: usize,
        window_layers: usize,
    ) {
        if ms.is_finite() && ms > 0.0 && chunk_rows >= 256 && window_layers > 0 {
            self.last_prefill_window = Some((ms, chunk_rows, window_layers));
        }
    }

    /// Estimate the Pass-0 GPU window duration (ms) for a fresh contended
    /// prefill chunk from the most recently measured prefill window, scaled by
    /// `(chunk_rows / prev_rows) * (window_layers / prev_layers)`.
    pub(super) fn estimate_prefill_window_ms(
        &self,
        chunk_rows: usize,
        window_layers: usize,
    ) -> Option<f64> {
        if chunk_rows < 256 || window_layers == 0 {
            return None;
        }
        let (prev_ms, prev_rows, prev_layers) = self.last_prefill_window?;
        let est = prev_ms
            * (chunk_rows as f64 / prev_rows as f64)
            * (window_layers as f64 / prev_layers as f64);
        (est.is_finite() && est > 0.0).then_some(est)
    }

    pub fn set_precision_plan(&mut self, plan: super::precision::Plan) {
        self.precision = plan;
    }

    pub fn new(config: Config, weights: Store) -> Result<Self> {
        // Validate the checkpoint topology before the first tensor payload read.
        let context_window = config.served_context_tokens() as usize;
        let yarn = math::Yarn::of(&config)?;
        let cuda_yarn_params = if yarn.is_some() && crate::accelerator::host_has_cuda() {
            let half = (config.rope_dims() / 2) as u32;
            let inv_freq = crate::nn::rope_scaling::rotary_inverse_frequencies(
                config.rope_theta() as f32,
                half,
                &config.rope_scaling,
            )?;
            let mscale = config.rope_scaling.attention_factor();
            let arr = MxArray::from_float32(&inv_freq, &[half as i64])?;
            Some((arr, mscale))
        } else {
            None
        };
        let prefill_chunk_size = super::prefill_chunk_for(&config);
        let (layer_keys, output_hc_keys, lm_head_key) =
            build_layer_weight_keys(&config, weights.gguf, |k| weights.tensors.contains_key(k));
        let ssd_kv_prefetch_setting = SsdKvPrefetchMode::from_env();
        if ssd_kv_prefetch_setting != SsdKvPrefetchMode::Auto {
            tracing::info!(
                "Qwen4Exp ssd_kv_prefetch setting: {:?}",
                ssd_kv_prefetch_setting,
            );
        }
        let index_overlay_lead = weights.index_overlay_lead();
        let mut d = Self {
            prefill_chunk_size,
            context_window,
            host_prefill_scratch: None,
            planned_scratch: None,
            #[cfg(any(test, feature = "test-hooks"))]
            prefill_window_pin: None,
            caches: (0..config.num_hidden_layers)
                .map(|_| LayerCache::default())
                .collect(),
            cuda_pending_gdn: vec![None; config.num_hidden_layers],
            metal_pending_gdn: vec![None; config.num_hidden_layers],
            cuda_verify_gdn_tape: None,
            cuda_verify_row_caches: None,
            prefill_ckpt: None,
            last_layer_prefill_ssd_cells: Vec::new(),
            cuda_gdn_scale_dt: Default::default(),
            cuda_tree_gdn_dummies: Default::default(),
            ple_meta: Vec::new(),
            layer_keys,
            output_hc_keys,
            lm_head_key,
            next_chunk_ple: None,
            scheduled_chunk_ple: None,
            ple_chain_parents: [const { None }; 8],
            metal_gdn_weights_f32: None,
            pending_tree_commit_flush: Vec::new(),
            has_deferred_tree_commit_pool_writes: false,
            has_submitted_tree_commit_pool_writes: false,
            pending_tree_commit_fault_epoch: None,
            pending_tree_commit_seqs: Vec::new(),
            failed_tree_commit_seqs: std::collections::HashMap::new(),
            verify_headroom_wave: 0,
            capture_chunk_hidden: ChunkHiddenCapture::PerRow,
            cuda_verify_final_window: None,
            cuda_verify_final_normed: None,
            cuda_ar_lazy_logits: false,
            last_resumable_prefill_synced_active_stream: false,
            last_prefill_ple_wait_ns: 0,
            last_prefill_window: None,
            config: Arc::new(config),
            precision: super::precision::Plan::current(),
            weights,
            history: Vec::new(),
            positions: Vec::new(),
            rope_delta: 0,
            media_digests: Vec::new(),
            media_prompt_len: 0,
            cancelled: None,
            decode_pass: false,
            stateless_decision: false,
            paged: None,
            ssd_kv: None,
            active_ssd_seq: None,
            index_overlay_lead,
            ssd_kv_prefetch: SsdKvDecodePrefetchState::new(ssd_kv_prefetch_setting),
            paged_chunk_start: 0,
            scope: String::new(),
            inline_mtp_active: None,
            position_override: None,
            rotary_tables: Default::default(),
            rotary_cos_sin_cache: Default::default(),
            sparse_qsa_meta_cache: Default::default(),
            solo_metal_qsa_scalars: Default::default(),
            gather_block_cache: Default::default(),
            cuda_qk_norm_bf16: Default::default(),
            cuda_solo_ar_qsa_meta: None,
            cuda_ssd_ar_step_meta: None,
            cuda_prefill_window_qsa_meta: None,
            yarn,
            cuda_yarn_params,
            verification: None,
            device_routes: DeviceRouteMode::Off,
            index_planes: None,
            layer_inputs: None,
            #[cfg(any(test, feature = "test-hooks"))]
            layer_inputs_pin: None,
            #[cfg(any(test, feature = "test-hooks"))]
            kept_layer_inputs: 0,
            #[cfg(any(test, feature = "test-hooks"))]
            stop_before: None,
            #[cfg(any(test, feature = "test-hooks"))]
            poison_moe_at: None,
            route_guard: RouteGuard::default(),
            #[cfg(any(test, feature = "test-hooks"))]
            route_readbacks: 0,
            #[cfg(any(test, feature = "test-hooks"))]
            fused_shared_layers: 0,
            #[cfg(any(test, feature = "test-hooks"))]
            route_tapes: Vec::new(),
            #[cfg(any(test, feature = "test-hooks"))]
            wrong_hints: false,
            #[cfg(any(test, feature = "test-hooks"))]
            preload_checks: Vec::new(),
            #[cfg(any(test, feature = "test-hooks"))]
            device_rerun_peak: 0,
            #[cfg(any(test, feature = "test-hooks"))]
            after_group_submit: None,
            #[cfg(any(test, feature = "test-hooks"))]
            early_stops: 0,
            #[cfg(any(test, feature = "test-hooks"))]
            unready_polls: Default::default(),
            #[cfg(any(test, feature = "test-hooks"))]
            route_mode_pin: None,
            #[cfg(any(test, feature = "test-hooks"))]
            lane_steps: 0,
            #[cfg(any(test, feature = "test-hooks"))]
            verify_lane_waves: 0,
            #[cfg(any(test, feature = "test-hooks"))]
            verify_lane_tree_waves: 0,
            #[cfg(any(test, feature = "test-hooks"))]
            layer_outputs: None,
            #[cfg(any(test, feature = "test-hooks"))]
            pass_outputs: None,
            hidden_taps: None,
            #[cfg(any(test, feature = "test-hooks"))]
            submit_log: Default::default(),
            last_chunk_hidden: Vec::new(),
            group_streams: Vec::new(),
            #[cfg(any(test, feature = "test-hooks"))]
            group_pin: None,
            #[cfg(any(test, feature = "test-hooks"))]
            union_routes: Vec::new(),
            #[cfg(any(test, feature = "test-hooks"))]
            group_held: Vec::new(),
            #[cfg(any(test, feature = "test-hooks"))]
            fill_bank_checks: None,
            #[cfg(any(test, feature = "test-hooks"))]
            tentative_commits: Vec::new(),
            #[cfg(any(test, feature = "test-hooks"))]
            pass_samples: Vec::new(),
            #[cfg(any(test, feature = "test-hooks"))]
            after_sweep: None,
            cache_limit_guard: None,
            #[cfg(any(test, feature = "test-hooks"))]
            after_pass: None,
        };
        d.preflight()?;
        d.init_ple_meta()?;
        Ok(d)
    }

    pub(super) fn layer_keys_for(&self, i: usize) -> Option<&LayerWeightKeys> {
        if self.in_mtp() {
            return None;
        }
        self.layer_keys.get(i)
    }

    pub(super) fn gdn_keys_for(&self, i: usize) -> Option<&GdnKeys> {
        match self.layer_keys_for(i)?.attn {
            LayerAttnKeys::Gdn(ref k) => Some(k),
            LayerAttnKeys::Qsa(_) => None,
        }
    }

    pub(super) fn qsa_keys_for(&self, i: usize) -> Option<&QsaKeys> {
        match self.layer_keys_for(i)?.attn {
            LayerAttnKeys::Qsa(ref k) => Some(k),
            LayerAttnKeys::Gdn(_) => None,
        }
    }

    pub(super) fn output_hc_keys_for(&self) -> Option<&HcKeys> {
        if self.in_mtp() {
            return None;
        }
        Some(&self.output_hc_keys)
    }

    pub(super) fn lm_head_key_for(&self) -> Option<&Arc<str>> {
        if self.in_mtp() {
            return None;
        }
        Some(&self.lm_head_key)
    }

    pub(super) fn set_capture_chunk_hidden(
        &mut self,
        capture: ChunkHiddenCapture,
    ) -> ChunkHiddenCapture {
        std::mem::replace(&mut self.capture_chunk_hidden, capture)
    }

    pub(super) fn arm_prefill_ckpt(&mut self, local_ckpt: usize) {
        self.prefill_ckpt = Some((
            local_ckpt,
            (0..self.config.num_hidden_layers)
                .map(|_| LayerCache::default())
                .collect(),
        ));
    }

    pub(super) fn take_prefill_ckpt(&mut self) -> Option<Vec<LayerCache>> {
        self.prefill_ckpt.take().map(|(_, caches)| caches)
    }

    pub(super) fn clear_prefill_ckpt(&mut self) {
        self.prefill_ckpt = None;
    }

    pub(super) fn prefill_ckpt_row(&self) -> Option<usize> {
        self.prefill_ckpt.as_ref().map(|(row, _)| *row)
    }

    pub(super) fn has_prefill_ckpt(&self) -> bool {
        self.prefill_ckpt.is_some()
    }

    pub(super) fn pending_ckpt_arrays(&self) -> Vec<&MxArray> {
        self.prefill_ckpt
            .as_ref()
            .map_or_else(Vec::new, |(_, caches)| {
                caches.iter().flat_map(LayerCache::arrays).collect()
            })
    }

    /// Borrowed static embedding tensor name when `self.scope` is empty,
    /// avoiding per-token `String` heap allocations on the decode hot path.
    pub(super) fn embed_key(&self) -> std::borrow::Cow<'static, str> {
        if self.gguf() {
            std::borrow::Cow::Borrowed("token_embd.weight")
        } else if self.scope.is_empty() {
            std::borrow::Cow::Borrowed("embed_tokens.weight")
        } else {
            std::borrow::Cow::Owned(format!("{}embed_tokens.weight", self.scope))
        }
    }
    pub fn snapshot(&self) -> DecoderState {
        DecoderState {
            caches: self.caches.clone(),
            history: self.history.clone(),
            positions: self.positions.clone(),
            rope_delta: self.rope_delta,
            media_digests: self.media_digests.clone(),
            media_prompt_len: self.media_prompt_len,
            last_chunk_hidden: self.last_chunk_hidden.clone(),
            cancelled: self.cancelled.clone(),
            route_guard: self.route_guard.clone(),
            metal_pending_gdn: self.metal_pending_gdn.clone(),
            cuda_pending_gdn: self.cuda_pending_gdn.clone(),
        }
    }
    #[cfg(any(test, feature = "test-hooks"))]
    #[allow(clippy::unwrap_used)]
    pub fn index_keys(&self, layer: usize) -> Option<MxArray> {
        self.index_blocks(layer, &self.caches[layer]).unwrap()
    }
    /// The index keys layer `layer` holds beside its cache.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn off_pool_index_keys(&self, layer: usize) -> Option<&MxArray> {
        self.caches[layer].index_keys.as_ref()
    }
    /// Number of page-table CPU->GPU builds performed by `gather_block_cache`.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn gather_block_table_builds(&self) -> u64 {
        self.gather_block_cache.borrow().builds()
    }
    /// Number of live cached entries in `gather_block_cache`.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn gather_block_cache_len(&self) -> usize {
        self.gather_block_cache.borrow().len()
    }
    /// Whether any layer currently holds an unsettled Metal deferred GDN entry.
    pub(super) fn has_any_metal_pending_gdn(&self) -> bool {
        self.metal_pending_gdn.iter().any(Option::is_some)
    }
    /// Whether layer `layer` currently holds an unsettled Metal deferred GDN entry.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn has_metal_pending_gdn(&self, layer: usize) -> bool {
        self.metal_pending_gdn
            .get(layer)
            .is_some_and(Option::is_some)
    }
    /// Whether a cross-chunk prefetched async PLE batch is currently armed.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn has_next_chunk_ple(&self) -> bool {
        self.next_chunk_ple.is_some()
    }
    /// Owning sequence ID of any scheduled pre-armed async PLE batch currently
    /// carried across decode waves.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn scheduled_chunk_ple_owner(
        &self,
    ) -> Option<crate::transformer::paged_kv_cache_adapter::SeqId> {
        self.scheduled_chunk_ple.as_ref().map(|(seq, _)| *seq)
    }
    /// Install a speculatively pre-armed cross-chunk async PLE batch on this
    /// decoder so the upcoming chunk's Layer 0 consumes it in O(1).
    pub(super) fn install_next_chunk_ple(&mut self, prefetched: ple::PrefetchedChunkPle) {
        self.next_chunk_ple = Some(prefetched);
    }
    /// Lift any armed cross-chunk async PLE batch off this decoder so
    /// interleaved decode `park_row()`/`restore_state()` never aborts it.
    pub(super) fn take_next_chunk_ple(&mut self) -> Option<ple::PrefetchedChunkPle> {
        self.next_chunk_ple.take()
    }
    /// Inspect the currently armed scheduled prefill PLE batch (if any).
    pub(super) fn scheduled_chunk_ple(
        &self,
    ) -> Option<(
        crate::transformer::paged_kv_cache_adapter::SeqId,
        &ple::PrefetchedChunkPle,
    )> {
        self.scheduled_chunk_ple
            .as_ref()
            .map(|(seq, pf)| (*seq, pf))
    }
    /// Store a speculatively pre-armed or paused scheduled prefill PLE batch
    /// keyed by `seq`, replacing and dropping any previous batch first.
    pub(super) fn set_scheduled_chunk_ple(
        &mut self,
        seq: crate::transformer::paged_kv_cache_adapter::SeqId,
        prefetched: ple::PrefetchedChunkPle,
    ) {
        self.scheduled_chunk_ple = Some((seq, prefetched));
    }
    /// Take the currently armed scheduled prefill PLE batch (if any).
    pub(super) fn take_scheduled_chunk_ple(
        &mut self,
    ) -> Option<(
        crate::transformer::paged_kv_cache_adapter::SeqId,
        ple::PrefetchedChunkPle,
    )> {
        self.scheduled_chunk_ple.take()
    }
    /// Unconditionally drop any armed scheduled prefill PLE batch.
    pub(super) fn clear_scheduled_chunk_ple(&mut self) {
        self.scheduled_chunk_ple = None;
    }
    /// Drop the armed scheduled prefill PLE batch iff it belongs to `seq`.
    pub(super) fn clear_scheduled_chunk_ple_for(
        &mut self,
        seq: crate::transformer::paged_kv_cache_adapter::SeqId,
    ) {
        if self
            .scheduled_chunk_ple
            .as_ref()
            .is_some_and(|(owner, _)| *owner == seq)
        {
            self.scheduled_chunk_ple = None;
        }
    }
    /// Whether any layer currently holds an unsettled CUDA deferred GDN entry.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn has_any_cuda_pending_gdn(&self) -> bool {
        self.cuda_pending_gdn.iter().any(Option::is_some)
    }
    /// Test-only helper to arm a pending Metal GDN entry on `layer` so tests can
    /// verify `commit_mtp` failure preservation and `keep == 0` clearing.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_metal_pending_gdn_for_test(&mut self, layer: usize, entry: Option<MetalPendingGdn>) {
        if self.metal_pending_gdn.len() != self.config.num_hidden_layers {
            self.metal_pending_gdn
                .resize(self.config.num_hidden_layers, None);
        }
        self.metal_pending_gdn[layer] = entry;
    }
    /// Test-only helper: replace `caches[layer].conv` with a bit-exact lazy
    /// `deep_copy()` so `keep == 0` exercises `qwen4::mtp::commit_frontier`.
    #[cfg(any(test, feature = "test-hooks"))]
    #[allow(clippy::unwrap_used)]
    pub fn make_cache_conv_lazy_for_test(&mut self, layer: usize) {
        if let Some(conv) = self.caches[layer].conv.as_ref() {
            self.caches[layer].conv = Some(conv.deep_copy().unwrap());
        }
    }
    /// Whether this decoder currently owns an active paged or SSD-backed KV pool.
    #[inline]
    pub fn has_kv_pool(&self) -> bool {
        self.paged.is_some() || self.ssd_kv.is_some()
    }
    /// The pool layer of full-attention layer `i`.
    fn pool_layer(&self, i: usize) -> u32 {
        (0..i).filter(|&l| !self.config.linear(l)).count() as u32
    }
    #[inline]
    pub(super) fn active_ssd_seq_id(&self) -> u32 {
        self.active_ssd_seq.unwrap_or(super::ssd_kv::PRIMARY_SEQ_ID)
    }

    /// Gather `[num_blocks, 128]` BF16 index keys for `seq_id` at QSA layer
    /// `layer_idx`, resolving seq-local blocks through `seq_id`'s virtual slabs
    /// and dequantizing FP8 index rows when active.
    pub(super) fn ssd_kv_index_rows_for_seq(
        &self,
        layer_idx: usize,
        seq_id: u32,
        num_blocks: usize,
    ) -> Result<MxArray> {
        let ssd_kv = self
            .ssd_kv
            .as_ref()
            .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
        if num_blocks == 0 {
            return MxArray::zeros(
                &[0, super::ssd_kv::SSD_KV_INDEX_DIM as i64],
                Some(DType::BFloat16),
            );
        }
        let mut is_identity = seq_id == super::ssd_kv::PRIMARY_SEQ_ID;
        let mut max_gb: u32 = 0;
        let mut global_ids: Vec<i32> = Vec::with_capacity(num_blocks);
        for local_b in 0..num_blocks {
            let local_b_u32 = u32::try_from(local_b).map_err(|_| {
                Error::from_reason(format!("Qwen4 SSD KV: local block {local_b} overflows u32"))
            })?;
            let gb = ssd_kv.seq_global_block(seq_id, local_b_u32).ok_or_else(|| {
                Error::from_reason(format!(
                    "Qwen4 SSD KV: seq {seq_id} local index block {local_b} missing virtual slab"
                ))
            })?;
            if gb as usize != local_b {
                is_identity = false;
            }
            max_gb = max_gb.max(gb);
            global_ids.push(gb as i32);
        }
        if is_identity {
            return ssd_kv.index_rows_ref(layer_idx, num_blocks as u32);
        }
        let all_rows = ssd_kv.index_rows_ref(layer_idx, max_gb.saturating_add(1))?;
        let idx = MxArray::from_int32(&global_ids, &[num_blocks as i64])?;
        all_rows.take(&idx, 0)
    }

    /// Append complete blocks' pooled keys (`[n, indexer_head_dim]`) of
    /// layer `i`: into the pool's index plane for a paged sequence (Splash
    /// `block_indexer_pool`), else beside the cache. Returns what holds them.
    pub(super) fn append_index_blocks(
        &mut self,
        i: usize,
        cache: &mut LayerCache,
        keys: MxArray,
    ) -> Result<MxArray> {
        let layer = self.pool_layer(i);
        if let Some(adapter) = &mut self.paged {
            let blocks = keys.shape_at(0)? as usize;
            let plane = adapter
                .store_index_rows(layer, &keys, cache.index_blocks as u32)
                .map_err(Error::from_reason)?;
            cache.index_blocks += blocks;
            if let Some(planes) = &mut self.index_planes {
                planes.push(plane.clone());
            }
            return Ok(plane);
        }
        if self.ssd_kv.is_some() {
            let seq_id = self.active_ssd_seq_id();
            let blocks = keys.shape_at(0)? as usize;
            let plane = self
                .ssd_kv
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?
                .store_index_rows_seq(seq_id, layer as usize, &keys, cache.index_blocks as u32)?;
            cache.index_blocks += blocks;
            if let Some(planes) = &mut self.index_planes {
                planes.push(plane.clone());
            }
            return Ok(plane);
        }
        cache.append_index_keys(keys).cloned()
    }
    /// The pooled keys of every complete block of layer `i`, `None` before
    /// the first.
    pub(super) fn index_blocks(&self, i: usize, cache: &LayerCache) -> Result<Option<MxArray>> {
        if let Some(adapter) = &self.paged {
            if cache.index_blocks == 0 {
                return Ok(None);
            }
            return adapter
                .index_rows(self.pool_layer(i), cache.index_blocks as u32)
                .map(Some)
                .map_err(Error::from_reason);
        }
        if self.ssd_kv.is_some() {
            if cache.index_blocks == 0 {
                return Ok(None);
            }
            return self
                .ssd_kv_index_rows_for_seq(
                    self.pool_layer(i) as usize,
                    self.active_ssd_seq_id(),
                    cache.index_blocks,
                )
                .map(Some);
        }
        cache.active_index_keys()
    }
    pub fn take_state(&mut self) -> DecoderState {
        if let Err(err) = self.flush_pending_tree_commit("qwen4::decoder::take_state") {
            tracing::warn!(
                target: "mlx_core::qwen4_exp",
                error = %err,
                "failed to flush pending Metal tree commit in take_state"
            );
        }
        // Preserve `cuda_pending_gdn` on `DecoderState` (mirroring
        // `metal_pending_gdn`) so parking/switching multi-lane VerifyTree rows
        // never triggers synchronous `gdn::replay` flushes; non-deferred entry
        // points (`step`, `prefill`, `cell`, `lanes_step`, `verify_lanes`,
        // `scheduled_*`, `finalize_paged_turn`, etc.) settle on entry while
        // `verify_lanes_tree_deferred` and `verify_tree_deferred` fold it
        // in-register on the next wave.
        let state = DecoderState {
            caches: std::mem::take(&mut self.caches),
            history: std::mem::take(&mut self.history),
            positions: std::mem::take(&mut self.positions),
            rope_delta: self.rope_delta,
            media_digests: self.media_digests.clone(),
            media_prompt_len: self.media_prompt_len,
            last_chunk_hidden: std::mem::take(&mut self.last_chunk_hidden),
            cancelled: self.cancelled.take(),
            route_guard: std::mem::take(&mut self.route_guard),
            metal_pending_gdn: std::mem::replace(
                &mut self.metal_pending_gdn,
                vec![None; self.config.num_hidden_layers],
            ),
            cuda_pending_gdn: std::mem::replace(
                &mut self.cuda_pending_gdn,
                vec![None; self.config.num_hidden_layers],
            ),
        };
        // Preserve `gather_block_cache` and cross-step SSD KV prefetch history
        // (`step_ahead_by_seq`, `step_ahead_row_by_seq`, `prev_iq_rot`) across
        // state parking / lane extraction so consecutive solo `verify_mtp`
        // waves, multi-lane `decode_lanes` / `verify_lanes` steps, and
        // interleaved `park_row()` switches reuse cached GPU page tables and
        // launch async `ReadWave` prefetches on step 1+.
        self.reset_sequence_fields_inner(false);
        state
    }
    pub fn restore_state(&mut self, state: DecoderState) {
        if let Err(err) = self.flush_pending_tree_commit("qwen4::decoder::restore_state") {
            tracing::warn!(
                target: "mlx_core::qwen4_exp",
                error = %err,
                "failed to flush pending Metal tree commit in restore_state"
            );
            self.discard_pending_tree_commit();
        }
        self.rotary_tables.get_mut().clear();
        *self.rotary_cos_sin_cache.borrow_mut() = None;
        *self.sparse_qsa_meta_cache.borrow_mut() = None;
        self.clear_cuda_deferred_gdn();
        self.prefill_ckpt = None;
        self.last_layer_prefill_ssd_cells.clear();
        self.next_chunk_ple = None;
        self.caches = state.caches;
        self.history = state.history;
        self.positions = state.positions;
        self.rope_delta = state.rope_delta;
        self.media_digests = state.media_digests;
        self.media_prompt_len = state.media_prompt_len;
        self.last_chunk_hidden = state.last_chunk_hidden;
        self.cancelled = state.cancelled;
        self.route_guard = state.route_guard;
        self.metal_pending_gdn = if state.metal_pending_gdn.len() == self.config.num_hidden_layers {
            state.metal_pending_gdn
        } else {
            vec![None; self.config.num_hidden_layers]
        };
        self.cuda_pending_gdn = if state.cuda_pending_gdn.len() == self.config.num_hidden_layers {
            state.cuda_pending_gdn
        } else {
            vec![None; self.config.num_hidden_layers]
        };
        if self
            .ssd_kv
            .as_ref()
            .is_some_and(|pool| pool.active_seq_count() <= 1)
        {
            let seq_id = self.active_ssd_seq_id();
            let new_len = self.history.len();
            self.prune_stale_prev_iq_rot_for(seq_id, new_len);
        }
    }

    /// Whether this sequence uses M-RoPE positions or a non-zero M-RoPE delta
    /// (including after restoring a media prefix cell whose image tokens lie
    /// strictly before the cached boundary, leaving `positions` empty).
    #[inline]
    pub fn has_media_rope(&self) -> bool {
        !self.positions.is_empty() || self.rope_delta != 0
    }

    /// Snapshot one `LayerCache` into a detached [`super::prefix_state::LayerCell`]
    /// (symmetric per-32 INT8 GDN recurrent quantization when eligible, else
    /// deep-copied FP32). Returns `Ok(None)` if the cache still holds unpooled
    /// KV/index rows or an incomplete `index_tail`.
    pub(super) fn layer_cell_from_cache(
        cache: &LayerCache,
        fp32_opt_out: bool,
    ) -> Result<Option<super::prefix_state::LayerCell>> {
        if !cache.index_tail.is_empty()
            || cache.index_keys.is_some()
            || cache.draft_rows.is_some()
            || cache.keys.is_some()
            || cache.values.is_some()
        {
            return Ok(None);
        }
        let copy = |array: &Option<MxArray>| array.as_ref().map(MxArray::deep_copy).transpose();
        let recurrent = match &cache.recurrent {
            Some(r) => {
                let ndim = r.ndim()?;
                let last = if ndim > 0 {
                    r.shape_at(ndim - 1)? as usize
                } else {
                    0
                };
                if !fp32_opt_out
                    && r.dtype()? == DType::Float32
                    && last > 0
                    && last.is_multiple_of(crate::array::state_codec::STATE_CODEC_BLOCK)
                {
                    let (codes, scales) = crate::array::state_codec::quantize_f32_block32(r)?;
                    Some(super::prefix_state::RecurrentCell::Int8 { codes, scales })
                } else {
                    Some(super::prefix_state::RecurrentCell::F32(r.deep_copy()?))
                }
            }
            None => None,
        };
        Ok(Some(super::prefix_state::LayerCell {
            conv: copy(&cache.conv)?,
            recurrent,
            ple_conv: copy(&cache.ple_conv)?,
            index_blocks: cache.index_blocks,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn cell_from_caches_with_flush(
        caches: &[LayerCache],
        grid: usize,
        is_media: bool,
        rope_delta: i64,
        media_digests: Vec<super::media::MediaDigest>,
        media_prompt_len: usize,
        media_splits_image: bool,
        flush: bool,
    ) -> Result<Option<super::prefix_state::Cell>> {
        let fp32_opt_out = prefix_state_fp32_enabled();
        let mut layers = Vec::with_capacity(caches.len());
        for cache in caches {
            let Some(layer_cell) = Self::layer_cell_from_cache(cache, fp32_opt_out)? else {
                return Ok(None);
            };
            layers.push(layer_cell);
        }
        let cell = super::prefix_state::Cell {
            grid,
            layers,
            draft: None,
            is_media,
            rope_delta,
            media_digests,
            media_prompt_len,
            media_splits_image,
        };
        if flush {
            let arrays: Vec<&MxArray> = cell.arrays().collect();
            if !arrays.is_empty() {
                // Schedule quantize + independent copies asynchronously on the
                // active GPU stream (Metal) before the next chunk runs, severing
                // the lazy graph without blocking the CPU or draining the GPU.
                // Disk serialization (`to_int8`/`to_uint16_native`/`to_float32`)
                // and off-Metal fallback synchronize when needed.
                if super::cuda_qwen4_fast_enabled() {
                    MxArray::async_eval_arrays_with_context(
                        &arrays,
                        "qwen4::prefix_cell::quantize",
                    )?;
                } else {
                    MxArray::flush_graph_barrier_with_context(
                        &arrays,
                        "qwen4::prefix_cell::quantize",
                    )?;
                }
            }
        }
        Ok(Some(cell))
    }

    pub(super) fn cell_from_caches(
        caches: &[LayerCache],
        grid: usize,
        is_media: bool,
        rope_delta: i64,
        media_digests: Vec<super::media::MediaDigest>,
        media_prompt_len: usize,
        media_splits_image: bool,
    ) -> Result<Option<super::prefix_state::Cell>> {
        Self::cell_from_caches_with_flush(
            caches,
            grid,
            is_media,
            rope_delta,
            media_digests,
            media_prompt_len,
            media_splits_image,
            true,
        )
    }

    fn cell_with_flush(
        &mut self,
        grid: usize,
        flush: bool,
    ) -> Result<Option<super::prefix_state::Cell>> {
        if self.paged.is_none() || self.has_media_rope() || !self.media_digests.is_empty() {
            return Ok(None);
        }
        self.flush_pending_tree_commit("qwen4::decoder::cell")?;
        self.settle_cuda_pending_gdn()?;
        self.settle_metal_pending_gdn()?;
        Self::cell_from_caches_with_flush(&self.caches, grid, false, 0, Vec::new(), 0, false, flush)
    }

    /// The cell outside the pool at this row for a text sequence, in storage
    /// of its own; `None` where an indexer key still waits for a block or a
    /// cache holds rows the pool does not (no pages, media M-RoPE, draft
    /// history).
    pub fn cell(&mut self, grid: usize) -> Result<Option<super::prefix_state::Cell>> {
        self.cell_with_flush(grid, true)
    }

    /// Snapshot the pure-text recurrent cell at a 1,024-token slab boundary on
    /// an active [`super::ssd_kv::SsdKvPool`], flushing its detached GDN/conv
    /// copies cleanly on the active GPU stream.
    pub(super) fn cell_for_ssd_kv(
        &mut self,
        grid: usize,
    ) -> Result<Option<super::prefix_state::Cell>> {
        if self.ssd_kv.is_none() || self.has_media_rope() || !self.media_digests.is_empty() {
            return Ok(None);
        }
        self.flush_pending_tree_commit("qwen4::decoder::cell_for_ssd_kv")?;
        self.settle_cuda_pending_gdn()?;
        self.settle_metal_pending_gdn()?;
        Self::cell_from_caches_with_flush(&self.caches, grid, false, 0, Vec::new(), 0, false, true)
    }

    /// Exact (or conservative upper-bound) byte size of one captured pure-text
    /// recurrent [`super::prefix_state::Cell`] for this model config (all linear
    /// layers' `conv` + INT8/FP32 `recurrent` + PLE `ple_conv`).
    pub fn estimated_ssd_prefix_cell_bytes(&self) -> u64 {
        let base = super::memory::state_cell_bytes(&self.config);
        if self.config.activation_bf16 {
            base
        } else {
            let [conv, _, ple, _] = super::memory::row_state_parts(&self.config);
            base.saturating_add(conv).saturating_add(ple)
        }
    }

    /// Drain recurrent prefix cells captured at 1,024-token slab boundaries
    /// during the most recent `try_prefill_ssd_kv_layer_grouped*` pass.
    pub(in super::super) fn take_layer_prefill_ssd_cells(
        &mut self,
    ) -> Vec<(usize, super::prefix_state::Cell)> {
        std::mem::take(&mut self.last_layer_prefill_ssd_cells)
    }

    /// Lazy variant of [`Self::cell`] that builds the checkpoint graph without
    /// submitting GPU work until admission confirms the cell.
    pub(super) fn cell_lazy(&mut self, grid: usize) -> Result<Option<super::prefix_state::Cell>> {
        self.cell_with_flush(grid, false)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn cell_lazy_for_test(&mut self, grid: usize) -> Result<Option<super::prefix_state::Cell>> {
        self.cell_lazy(grid)
    }

    /// Snapshot a pure-text prefix cell during a media turn at a block
    /// boundary strictly before `first_image_start`, where `self.positions`,
    /// `self.rope_delta`, and `self.media_digests` may already be pre-populated
    /// for upcoming image passes even though every processed row in
    /// `[0..self.history.len())` was pure text with 1D `[pos; 3]` positions.
    ///
    /// Caller MUST verify that no image token lies in `[0..self.history.len())`.
    pub(super) fn cell_pre_image_text(
        &mut self,
        grid: usize,
    ) -> Result<Option<super::prefix_state::Cell>> {
        if self.paged.is_none() {
            return Ok(None);
        }
        self.flush_pending_tree_commit("qwen4::decoder::cell_pre_image_text")?;
        self.settle_cuda_pending_gdn()?;
        self.settle_metal_pending_gdn()?;
        Self::cell_from_caches(&self.caches, grid, false, 0, Vec::new(), 0, false)
    }

    /// The cell outside the pool at this row with explicit media metadata
    /// (`rope_delta`, completed `media_digests`, `media_prompt_len`, and
    /// whether this row splits an image run at `self.history.len()`).
    pub(super) fn cell_with_media(
        &mut self,
        grid: usize,
        rope_delta: i64,
        media_digests: Vec<super::media::MediaDigest>,
        media_prompt_len: usize,
        media_splits_image: bool,
    ) -> Result<Option<super::prefix_state::Cell>> {
        if self.paged.is_none() {
            return Ok(None);
        }
        self.flush_pending_tree_commit("qwen4::decoder::cell_with_media")?;
        self.settle_cuda_pending_gdn()?;
        self.settle_metal_pending_gdn()?;
        Self::cell_from_caches(
            &self.caches,
            grid,
            true,
            rope_delta,
            media_digests,
            media_prompt_len,
            media_splits_image,
        )
    }

    /// Zero-copy prefix restore for both RAM and SSD-promoted cells in
    /// `prefix_states.store`: shares the immutable `Arc` handles without a
    /// `deep_copy`, and dequantizes int8 recurrent states lazily (async-eval on
    /// CUDA, blocking eval on Metal/CPU).
    /// Safe because every in-place mutation (`gdn_mix` / `cuda_deferred`) only
    /// aliases `state_dst` when `Arc::strong_count == 1`, so step 1 allocates
    /// out-of-place while the RAM store holds its reference intact.
    pub(super) fn restore_cell_shared(
        &mut self,
        cell: &super::prefix_state::Cell,
        history: &[u32],
    ) -> Result<()> {
        if cell.layers.len() != self.config.num_hidden_layers {
            return Err(Error::from_reason(format!(
                "Qwen4 stored state holds {} layers for {}",
                cell.layers.len(),
                self.config.num_hidden_layers
            )));
        }
        self.reset();
        for (cache, layer) in self.caches.iter_mut().zip(&cell.layers) {
            cache.conv = layer.conv.clone();
            cache.recurrent = match &layer.recurrent {
                Some(super::prefix_state::RecurrentCell::Int8 { codes, scales }) => Some(
                    crate::array::state_codec::dequantize_f32_block32(codes, scales)?,
                ),
                Some(super::prefix_state::RecurrentCell::F32(arr)) => Some(arr.clone()),
                None => None,
            };
            cache.ple_conv = layer.ple_conv.clone();
            cache.index_blocks = layer.index_blocks;
        }
        self.history = history.to_vec();
        self.rope_delta = cell.rope_delta;
        self.media_digests = cell.media_digests.clone();
        self.media_prompt_len = cell.media_prompt_len;
        let pending: Vec<&MxArray> = self
            .caches
            .iter()
            .flat_map(LayerCache::arrays)
            .filter(|a| !a.is_available())
            .collect();
        if !pending.is_empty() {
            if super::cuda_qwen4_fast_enabled() {
                MxArray::async_eval_arrays_with_context(
                    &pending,
                    "qwen4::prefix_cell::dequantize",
                )?;
            } else {
                MxArray::eval_arrays_with_context(&pending, "qwen4::prefix_cell::dequantize")?;
            }
        }
        Ok(())
    }

    /// Drop cached per-sequence GPU page tables (called on sequence release,
    /// preemption, or full decoder reset).
    pub(super) fn clear_gather_block_cache(&mut self) {
        self.gather_block_cache.get_mut().clear();
        self.cuda_prefill_window_qsa_meta = None;
        self.cuda_ssd_ar_step_meta = None;
    }

    /// Cached linear-chain parent index array `[-1, 0, ..., rows - 2]` (`[rows]` Int32)
    /// for `rows in 1..=8`, reused by Metal fused `ple_gate_conv_tree_metal` in `verify_lanes`.
    pub(super) fn ple_chain_parent(&mut self, rows: usize) -> Result<MxArray> {
        if !(1..=8).contains(&rows) {
            let parents: Vec<i32> = (0..rows).map(|j| j as i32 - 1).collect();
            return MxArray::from_int32(&parents, &[rows as i64]);
        }
        if let Some(cached) = &self.ple_chain_parents[rows - 1] {
            return Ok(cached.clone());
        }
        let parents: Vec<i32> = (0..rows).map(|j| j as i32 - 1).collect();
        let arr = MxArray::from_int32(&parents, &[rows as i64])?;
        self.ple_chain_parents[rows - 1] = Some(arr.clone());
        Ok(arr)
    }

    /// macOS forward-headroom check throttled on fully resident direct loads:
    /// checks wave 0 and every 64th wave when `plan.direct && !direct_fill_pending()`
    /// so verify waves do not invoke Mach VM syscalls (`host_statistics64` +
    /// `sysctl`) while the GPU is idle. Non-direct and direct-fill loads still
    /// check every wave.
    pub fn check_verify_forward_headroom(&mut self) -> Result<()> {
        if !cfg!(target_os = "macos") {
            return Ok(());
        }
        if self.weights.plan.direct && !self.weights.direct_fill_pending() {
            if !self.verify_headroom_wave.is_multiple_of(64) {
                self.verify_headroom_wave = self.verify_headroom_wave.wrapping_add(1);
                return Ok(());
            }
            self.weights.check_forward_headroom()?;
            self.verify_headroom_wave = self.verify_headroom_wave.wrapping_add(1);
            return Ok(());
        }
        self.weights.check_forward_headroom()
    }

    /// True when unsubmitted deferred Metal tree-commit arrays or dirty paged
    /// pool writes are still queued on this decoder (not yet flushed to GPU).
    #[inline]
    pub fn has_deferred_tree_commit_writes(&self) -> bool {
        !self.pending_tree_commit_flush.is_empty() || self.has_deferred_tree_commit_pool_writes
    }

    /// True when ANY Metal tree commit is still unconfirmed — either unsubmitted
    /// deferred writes OR already-submitted async target commit writes awaiting
    /// checked GPU stream completion.
    #[inline]
    pub fn has_pending_tree_commit(&self) -> bool {
        self.has_deferred_tree_commit_writes() || !self.pending_tree_commit_seqs.is_empty()
    }

    /// Record `seqs` as unconfirmed Metal tree-commit owners (deduplicated) and
    /// snapshot the paged KV adapter's current GPU sync fault epoch so any
    /// subsequent GPU fault observed by `try_grow_pool` or another checked sync
    /// is detected even for PLE-only commits without paged-pool writes.
    pub(in super::super) fn record_pending_tree_commit_seqs(
        &mut self,
        seqs: &[crate::transformer::paged_kv_cache_adapter::SeqId],
    ) {
        if !seqs.is_empty() {
            self.record_pending_tree_commit_pool_fault_epoch();
        }
        for &seq in seqs {
            if !self.pending_tree_commit_seqs.contains(&seq) {
                self.pending_tree_commit_seqs.push(seq);
            }
        }
    }

    /// Snapshot the paged KV adapter's current GPU sync fault epoch when this
    /// pending Metal tree commit records GPU work so stale pre-wave pool faults
    /// do not poison fresh healthy waves, while any NEW fault observed before
    /// confirmation (e.g. during `try_grow_pool`) fails closed.
    pub(in super::super) fn record_pending_tree_commit_pool_fault_epoch(&mut self) {
        self.pending_tree_commit_fault_epoch.get_or_insert_with(|| {
            self.paged.as_ref().map_or(
                0,
                crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::gpu_sync_fault_epoch,
            )
        });
    }

    /// True when this pending Metal tree commit is still unconfirmed AND the
    /// paged KV adapter hit a NEW GPU sync fault since the commit's baseline
    /// epoch (falling back to sticky `is_gpu_sync_faulted()` when synthetic
    /// callers armed pool writes without recording a baseline epoch).
    #[inline]
    pub(in super::super) fn has_new_tree_commit_pool_fault(&self) -> bool {
        if !self.has_pending_tree_commit() {
            return false;
        }
        self.paged
            .as_ref()
            .is_some_and(|a| match self.pending_tree_commit_fault_epoch {
                Some(base) => a.gpu_sync_fault_epoch() != base,
                None => {
                    (self.has_deferred_tree_commit_pool_writes
                        || self.has_submitted_tree_commit_pool_writes)
                        && a.is_gpu_sync_faulted()
                }
            })
    }

    /// Clear all quarantined deferred tree-commit errors (used on full command
    /// cache reset once every live sequence has been released).
    pub(in super::super) fn clear_all_tree_commit_failed(&mut self) {
        self.failed_tree_commit_seqs.clear();
    }

    /// Record a deferred Metal solo tree-commit failure for `seq` so `seq`
    /// fails closed and cannot retain warm cache while healthy peers continue.
    pub(in super::super) fn mark_tree_commit_failed(
        &mut self,
        seq: crate::transformer::paged_kv_cache_adapter::SeqId,
        err: String,
    ) {
        self.failed_tree_commit_seqs.insert(seq, err);
    }

    /// Clear any quarantined deferred tree-commit error for `seq` once its
    /// cache has been invalidated/released.
    pub(in super::super) fn clear_tree_commit_failed(
        &mut self,
        seq: crate::transformer::paged_kv_cache_adapter::SeqId,
    ) {
        self.failed_tree_commit_seqs.remove(&seq);
    }

    /// Fail closed if `seq` has a quarantined deferred Metal tree-commit error.
    pub fn check_tree_commit_failed(
        &self,
        seq: crate::transformer::paged_kv_cache_adapter::SeqId,
    ) -> Result<()> {
        if let Some(err) = self.failed_tree_commit_seqs.get(&seq) {
            return Err(Error::from_reason(err.clone()));
        }
        Ok(())
    }

    /// Fail closed if the currently active paged sequence has a quarantined
    /// deferred Metal tree-commit error.
    pub(super) fn check_active_tree_commit_failed(&self) -> Result<()> {
        if self.failed_tree_commit_seqs.is_empty() {
            return Ok(());
        }
        if let Some(active) = self.paged.as_ref().and_then(|a| a.active_seq_id()) {
            self.check_tree_commit_failed(active)?;
        }
        Ok(())
    }

    /// Slice of all sequence IDs with unconfirmed Metal tree commits.
    #[inline]
    pub fn pending_tree_commit_owners(
        &self,
    ) -> &[crate::transformer::paged_kv_cache_adapter::SeqId] {
        &self.pending_tree_commit_seqs
    }

    /// True when `seq` is among the unconfirmed Metal tree-commit owners.
    #[inline]
    pub fn pending_tree_commit_owns(
        &self,
        seq: crate::transformer::paged_kv_cache_adapter::SeqId,
    ) -> bool {
        self.pending_tree_commit_seqs.contains(&seq)
    }

    /// True when `seq` is the SOLE owner of the active pending Metal tree commit.
    #[inline]
    pub fn pending_tree_commit_only_owner(
        &self,
        seq: crate::transformer::paged_kv_cache_adapter::SeqId,
    ) -> bool {
        self.has_pending_tree_commit() && self.pending_tree_commit_seqs.as_slice() == [seq]
    }

    /// Returns `Some(seq)` when `seq` is the sole unconfirmed Metal tree-commit
    /// owner (backwards-compatible helper for solo tree callers/tests).
    #[inline]
    pub fn pending_tree_commit_owner(
        &self,
    ) -> Option<crate::transformer::paged_kv_cache_adapter::SeqId> {
        if self.has_pending_tree_commit() && self.pending_tree_commit_seqs.len() == 1 {
            self.pending_tree_commit_seqs.first().copied()
        } else {
            None
        }
    }

    /// Clear all pending Metal tree-commit state and mark any deferred pool
    /// writes submitted ONLY after checked GPU stream completion succeeded.
    pub(in super::super) fn clear_pending_tree_commit_confirmed(&mut self) {
        self.pending_tree_commit_flush.clear();
        self.pending_tree_commit_seqs.clear();
        self.has_submitted_tree_commit_pool_writes = false;
        self.pending_tree_commit_fault_epoch = None;
        if self.has_deferred_tree_commit_pool_writes {
            self.has_deferred_tree_commit_pool_writes = false;
            if let Some(adapter) = self.paged.as_mut() {
                adapter.mark_pending_pool_writes_submitted();
            }
        }
    }

    /// Discard pending Metal tree-commit flush arrays and ownership tracking
    /// without submitting (called on reset/abort/failure cleanup after GPU
    /// sync). Also discards any unsubmitted dirty paged-pool write handles if
    /// this deferred commit owned them so a failed/aborted sequence never leaks
    /// dirty native pool arrays to peers.
    pub(in super::super) fn discard_pending_tree_commit(&mut self) {
        self.pending_tree_commit_flush.clear();
        self.pending_tree_commit_seqs.clear();
        self.has_submitted_tree_commit_pool_writes = false;
        self.pending_tree_commit_fault_epoch = None;
        if self.has_deferred_tree_commit_pool_writes {
            self.has_deferred_tree_commit_pool_writes = false;
            if let Some(adapter) = self.paged.as_mut() {
                adapter.discard_pending_pool_writes();
            }
        }
    }

    /// Flush any unsubmitted deferred Metal tree-commit arrays and dirty
    /// KV/index pool writes in one async barrier before crossing a boundary.
    /// Keeps [`Self::pending_tree_commit_seqs`] armed until checked GPU
    /// completion (`eval_pending_tree_commit` / `clear_pending_tree_commit_confirmed`).
    pub fn flush_pending_tree_commit(&mut self, ctx: &str) -> Result<()> {
        self.drain_pending_tree_commit(ctx, false, false)
    }

    /// Synchronously evaluate and confirm any pending Metal tree-commit arrays
    /// and dirty/submitted KV/index pool writes via checked GPU stream sync
    /// (used on turn close, peer release/preemption, and cross-stream prefill
    /// entry so a GPU execution failure quarantines owners and invalidates
    /// warm reuse).
    pub(in super::super) fn eval_pending_tree_commit(&mut self, ctx: &str) -> Result<()> {
        self.drain_pending_tree_commit(ctx, true, false)
    }

    /// Active-stream variant of [`Self::eval_pending_tree_commit`] for hot
    /// single-stream Metal tree decode boundaries (`solo_tree_entry`,
    /// `solo_tree_checkpoint`, `multi_lane_tree_checkpoint`), avoiding an extra
    /// empty `Stream::generation()` synchronize CB since Metal tree commits
    /// execute exclusively on the active GPU stream.
    pub(in super::super) fn eval_pending_tree_commit_active_stream(
        &mut self,
        ctx: &str,
    ) -> Result<()> {
        self.drain_pending_tree_commit(ctx, true, true)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn confirm_pending_tree_commit(&mut self, ctx: &str) -> Result<()> {
        self.eval_pending_tree_commit(ctx)
    }

    /// Synchronously evaluate and confirm any pending Metal tree-commit writes
    /// via checked GPU stream sync. On failure, synchronizes, discards pending
    /// commit/pool-write state, and quarantines EVERY owning sequence in
    /// [`Self::pending_tree_commit_owners`] (falling back to `default_owner` if
    /// empty) before returning the error.
    pub(in super::super) fn eval_and_quarantine_pending_tree_commit(
        &mut self,
        default_owner: crate::transformer::paged_kv_cache_adapter::SeqId,
        ctx: &str,
    ) -> Result<()> {
        self.eval_and_quarantine_pending_tree_commit_inner(default_owner, ctx, false)
    }

    pub(in super::super) fn eval_and_quarantine_pending_tree_commit_active_stream(
        &mut self,
        default_owner: crate::transformer::paged_kv_cache_adapter::SeqId,
        ctx: &str,
    ) -> Result<()> {
        self.eval_and_quarantine_pending_tree_commit_inner(default_owner, ctx, true)
    }

    fn eval_and_quarantine_pending_tree_commit_inner(
        &mut self,
        default_owner: crate::transformer::paged_kv_cache_adapter::SeqId,
        ctx: &str,
        active_stream_only: bool,
    ) -> Result<()> {
        if !self.has_pending_tree_commit() {
            return Ok(());
        }
        let owners = self.pending_tree_commit_owners().to_vec();
        let res = if active_stream_only {
            self.eval_pending_tree_commit_active_stream(ctx)
        } else {
            self.eval_pending_tree_commit(ctx)
        };
        if let Err(err) = res {
            crate::array::synchronize();
            self.discard_pending_tree_commit();
            if owners.is_empty() {
                self.mark_tree_commit_failed(default_owner, err.reason.clone());
            } else {
                for owner in owners {
                    self.mark_tree_commit_failed(owner, err.reason.clone());
                }
            }
            return Err(err);
        }
        Ok(())
    }

    fn drain_pending_tree_commit(
        &mut self,
        ctx: &str,
        sync_eval: bool,
        active_stream_only: bool,
    ) -> Result<()> {
        if !sync_eval {
            if !self.has_deferred_tree_commit_writes() {
                return Ok(());
            }
            if self.has_new_tree_commit_pool_fault() {
                return Err(Error::from_reason(format!(
                    "paged KV adapter already hit a GPU sync fault before deferred tree commit in {ctx}"
                )));
            }
            let pool_writes = if self.has_deferred_tree_commit_pool_writes {
                self.paged
                    .as_ref()
                    .map(
                        crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::pending_pool_write_arrays_for_eval,
                    )
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            let refs: Vec<&MxArray> = self
                .pending_tree_commit_flush
                .iter()
                .chain(pool_writes.iter())
                .collect();
            if !refs.is_empty() {
                MxArray::flush_graph_barrier_with_context(&refs, ctx)?;
            }
            self.pending_tree_commit_flush.clear();
            if self.has_deferred_tree_commit_pool_writes {
                self.has_deferred_tree_commit_pool_writes = false;
                self.has_submitted_tree_commit_pool_writes = true;
                self.record_pending_tree_commit_pool_fault_epoch();
                if let Some(adapter) = self.paged.as_mut() {
                    adapter.mark_pending_pool_writes_submitted();
                }
            }
            return Ok(());
        }

        if !self.has_pending_tree_commit() {
            return Ok(());
        }
        if self.has_new_tree_commit_pool_fault() {
            return Err(Error::from_reason(format!(
                "paged KV adapter already hit a GPU sync fault before deferred tree commit in {ctx}"
            )));
        }
        let pool_writes = if self.has_deferred_tree_commit_pool_writes {
            self.paged
                .as_ref()
                .map(
                    crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::pending_pool_write_arrays_for_eval,
                )
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let refs: Vec<&MxArray> = self
            .pending_tree_commit_flush
            .iter()
            .chain(pool_writes.iter())
            .collect();
        if !refs.is_empty() {
            MxArray::eval_arrays_with_context(&refs, ctx)?;
        }
        // Follow `eval_arrays_with_context` (or prior async submission) with
        // checked GPU stream sync: MLX's `array::wait()` skips `check_error()`
        // if Metal's completion handler already signaled the event, whereas
        // `synchronize()` runs `error_.check()` unconditionally so a failed
        // GPU command buffer fails closed before `finalize_paged_turn`, next
        // wave, or peer release continues.
        let sync_ctx = format!("{ctx}::sync");
        if active_stream_only {
            crate::transformer::paged_kv_cache_adapter::synchronize_active_gpu_stream_checked(
                &sync_ctx,
            )?;
        } else {
            crate::transformer::paged_kv_cache_adapter::synchronize_gpu_streams_checked(&sync_ctx)?;
        }
        self.clear_pending_tree_commit_confirmed();
        Ok(())
    }

    fn reset_sequence_fields(&mut self) {
        self.reset_sequence_fields_inner(true);
    }

    fn reset_sequence_fields_inner(&mut self, clear_ssd_prefetch: bool) {
        if clear_ssd_prefetch {
            if self
                .ssd_kv
                .as_ref()
                .is_some_and(|pool| pool.active_seq_count() > 1)
            {
                self.abort_ssd_kv_prefetch();
                self.clear_ssd_kv_prefetch_for_seq(self.active_ssd_seq_id());
            } else {
                self.clear_ssd_kv_prefetch_history();
            }
        } else {
            self.abort_ssd_kv_prefetch();
        }
        self.rotary_tables.get_mut().clear();
        *self.rotary_cos_sin_cache.borrow_mut() = None;
        *self.sparse_qsa_meta_cache.borrow_mut() = None;
        self.clear_cuda_deferred_gdn();
        self.prefill_ckpt = None;
        self.last_layer_prefill_ssd_cells.clear();
        self.next_chunk_ple = None;
        self.cuda_pending_gdn = vec![None; self.config.num_hidden_layers];
        self.metal_pending_gdn = vec![None; self.config.num_hidden_layers];
        self.verification = None;
        self.device_routes = DeviceRouteMode::Off;
        self.stateless_decision = false;
        self.layer_inputs = None;
        self.route_guard = RouteGuard::default();
        self.history.clear();
        self.positions.clear();
        self.rope_delta = 0;
        self.media_digests.clear();
        self.media_prompt_len = 0;
        self.last_chunk_hidden.clear();
        self.group_streams.clear();
        if let Some(taps) = &mut self.hidden_taps {
            taps.clear();
        }
        self.caches = (0..self.config.num_hidden_layers)
            .map(|_| LayerCache::default())
            .collect();
    }

    pub fn reset(&mut self) {
        self.clear_gather_block_cache();
        self.discard_pending_tree_commit();
        self.reset_sequence_fields();
    }

    /// Taps the outputs of `layers` on every pass from here on; `None`
    /// takes no tap. Uses [`TapMode::for_config`] for this target geometry.
    pub fn set_hidden_taps(&mut self, layers: Option<&[usize]>) -> Result<()> {
        let mode = hidden_taps::TapMode::for_config(&self.config);
        self.set_hidden_taps_with_mode(layers, mode)
    }

    /// Taps `layers` under an explicit [`TapMode`]; `None` takes no tap.
    pub fn set_hidden_taps_with_mode(
        &mut self,
        layers: Option<&[usize]>,
        mode: hidden_taps::TapMode,
    ) -> Result<()> {
        self.hidden_taps = layers
            .map(|layers| {
                hidden_taps::HiddenTaps::new_with_mode(layers, self.config.num_hidden_layers, mode)
            })
            .transpose()?;
        Ok(())
    }

    /// The taps of the passes finished since the last take, in row order.
    pub fn take_hidden_taps(&mut self) -> Vec<TappedRows> {
        self.hidden_taps
            .as_mut()
            .map_or_else(Vec::new, hidden_taps::HiddenTaps::take)
    }

    /// The layers the taps set read; `None` with no taps.
    pub fn hidden_tap_layers(&self) -> Option<&[usize]> {
        self.hidden_taps
            .as_ref()
            .map(hidden_taps::HiddenTaps::layers)
    }

    /// The tap mode currently active; `None` with no taps.
    pub(super) fn hidden_tap_mode(&self) -> Option<hidden_taps::TapMode> {
        self.hidden_taps.as_ref().map(hidden_taps::HiddenTaps::mode)
    }

    /// Whether the taps are set and every unread record is evaluated.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn hidden_taps_available(&self) -> bool {
        self.hidden_taps.as_ref().is_some_and(|taps| {
            taps.passes()
                .iter()
                .flat_map(|pass| &pass.hidden)
                .all(|tap| unsafe { mlx_sys::mlx_array_is_available(tap.as_raw_ptr()) })
        })
    }

    /// Bytes of the taps the decoder holds: the pass in flight and the
    /// finished passes not yet taken.
    pub(super) fn hidden_tap_bytes(&self) -> u64 {
        self.hidden_taps
            .as_ref()
            .map_or(0, hidden_taps::HiddenTaps::held_bytes)
    }

    /// The taps set keep only the records of their last `rows` rows.
    pub(super) fn bound_hidden_taps(&mut self, rows: Option<usize>) {
        if let Some(taps) = &mut self.hidden_taps {
            taps.keep_rows(rows);
        }
    }

    /// Skip tapping prefill chunks ending at or before `row` (e.g. chunks strictly
    /// before `prompt_end - draft_sliding_window`); `None` disables skipping.
    pub(in super::super) fn set_hidden_taps_skip_before_row(&mut self, row: Option<usize>) {
        if let Some(taps) = &mut self.hidden_taps {
            taps.set_skip_before_row(row);
        }
    }

    pub(super) fn is_verifying(&self) -> bool {
        self.verification.is_some()
    }

    pub(super) fn clear_rotary_tables(&mut self) {
        self.rotary_tables.get_mut().clear();
    }

    fn begin_taps(&mut self) {
        if let Some(taps) = &mut self.hidden_taps {
            taps.begin();
        }
    }

    pub(super) fn begin_taps_for_range(&mut self, first: usize, end: usize) {
        if let Some(taps) = &mut self.hidden_taps {
            taps.begin_for_range(first, end);
        }
    }

    pub(super) fn pause_taps(&mut self) -> Option<(Vec<Option<MxArray>>, bool)> {
        self.hidden_taps
            .as_mut()
            .map(hidden_taps::HiddenTaps::pause)
    }

    pub(super) fn resume_taps(&mut self, paused: Option<(Vec<Option<MxArray>>, bool)>) {
        if let (Some(taps), Some((running, skipped))) = (&mut self.hidden_taps, paused) {
            taps.resume(running, skipped);
        }
    }

    /// Layer `i` of the pass in flight finished with `outputs`.
    fn tap_layer(&mut self, i: usize, outputs: &[MxArray]) -> Result<()> {
        let Some(taps) = &mut self.hidden_taps else {
            return Ok(());
        };
        taps.tap(i, outputs, self.config.hc_count, self.config.hidden_size)
    }

    /// Whether layer `i`'s `attn_hyper_connection` mix output must be captured
    /// for [`TapMode::NextAttnMix`].
    pub(super) fn needs_next_mix_tap(&self, i: usize) -> bool {
        !self.in_mtp()
            && self
                .hidden_taps
                .as_ref()
                .is_some_and(|taps| taps.needs_next_mix_tap(i))
    }

    /// Layer `i` of the pass in flight computed its `attn_hyper_connection` mix
    /// output `mixed` (`[1, rows, hidden]`).
    pub(super) fn tap_layer_mix(&mut self, i: usize, mixed: &MxArray) -> Result<()> {
        if self.in_mtp() {
            return Ok(());
        }
        let Some(taps) = &mut self.hidden_taps else {
            return Ok(());
        };
        taps.tap_mix(i, mixed)
    }

    /// The pass in flight ran its last layer; its first row is `first`.
    fn finish_taps(&mut self, first: usize) -> Result<()> {
        match &mut self.hidden_taps {
            Some(taps) => taps.finish(first),
            None => Ok(()),
        }
    }

    fn gdn(&mut self, x: &MxArray, i: usize, cache: &mut LayerCache) -> Result<MxArray> {
        let projections = self.gdn_projections_for_layer(x, i)?;
        let out = self.gdn_mix(x.dtype()?, &projections, i, cache)?;
        self.gdn_out_proj(&out, i)
    }

    /// The stateful middle of one GDN row: the conv history and the recurrent
    /// state advance by exactly one token.
    fn gdn_mix(
        &mut self,
        dtype: DType,
        projections: &GdnProjections,
        i: usize,
        cache: &mut LayerCache,
    ) -> Result<MxArray> {
        let c = self.config.clone();
        let nh = c.linear_num_value_heads as i64;
        let kh = c.linear_num_key_heads as i64;
        let kd = c.linear_key_head_dim as i64;
        let vd = c.linear_value_head_dim as i64;
        let keydim = kh * kd;
        let GdnProjections { qkv, z, a, b } = projections;
        let gdn_keys = self.gdn_keys_for(i).cloned();
        let conv = if let Some(ref keys) = gdn_keys {
            self.dense_by_key(&keys.conv1d)?
        } else {
            self.dense(
                &format!("layers.{i}.linear_attn.conv1d.weight"),
                &format!("blk.{i}.ssm_conv1d.weight"),
            )?
        };
        if self.gguf()
            && c.gdn_metal_heads_supported()
            && (2..=8).contains(&c.linear_conv_kernel_dim)
            && c.rms_norm_eps.is_finite()
            && c.rms_norm_eps > 0.0
            && c.output_gate_type == "sigmoid"
            && qkv.dtype()? == DType::BFloat16
            && crate::engine::persistence::compiled_forward_backend_available()
        {
            let (scale, dt, w) = if let Some(ref keys) = gdn_keys {
                (
                    self.dense_by_key(&keys.a_log)?,
                    self.dense_by_key(&keys.dt_bias)?,
                    self.dense_by_key(&keys.norm)?,
                )
            } else {
                let p = format!("layers.{i}.linear_attn");
                let g = format!("blk.{i}");
                (
                    self.dense(&format!("{p}.A_log"), &format!("{g}.ssm_a"))?,
                    self.dense(&format!("{p}.dt_bias"), &format!("{g}.ssm_dt.bias"))?,
                    self.dense(&format!("{p}.norm.weight"), &format!("{g}.ssm_norm.weight"))?,
                )
            };
            let history = match &cache.conv {
                Some(s) => s.clone(),
                None => MxArray::zeros(
                    &[(c.linear_conv_kernel_dim - 1) as i64, 2 * keydim + nh * vd],
                    Some(qkv.dtype()?),
                )?,
            };
            let state = match &cache.recurrent {
                Some(s) => s.clone(),
                None => MxArray::zeros(&[1, nh, vd, kd], Some(DType::Float32))?,
            };
            let (out, state, history) = math::complete_gdn(
                qkv,
                z,
                a,
                b,
                &conv,
                &history,
                &scale,
                &dt,
                &state,
                &w,
                c.rms_norm_eps,
            )?;
            self.submit_state(&[&out, &state, &history], "qwen4::decoder::complete_gdn")?;
            cache.recurrent = Some(state);
            cache.conv = Some(history);
            return Ok(out);
        }
        if super::cuda_qwen4_fast_enabled()
            && kd == 128
            && vd == 128
            && kh > 0
            && nh > 0
            && nh % kh == 0
            && c.linear_conv_kernel_dim == 4
            && c.rms_norm_eps.is_finite()
            && c.rms_norm_eps > 0.0
            && qkv.dtype()? == DType::BFloat16
            && z.dtype()? == DType::BFloat16
        {
            let conv_f32 = if conv.dtype()? == DType::Float32 {
                conv.clone()
            } else {
                conv.astype(DType::Float32)?
            };
            let (scale, dt) = self.gdn_scale_dt_for_layer(i)?;
            let w = if let Some(ref keys) = gdn_keys {
                self.dense_by_key(&keys.norm)?
            } else {
                self.dense(
                    &format!("layers.{i}.linear_attn.norm.weight"),
                    &format!("blk.{i}.ssm_norm.weight"),
                )?
            };
            let old_conv = cache.conv.clone();
            if let Some([q, k, v, decay, beta]) =
                math::gdn_prepare(qkv, a, b, &conv_f32, &mut cache.conv, &scale, &dt)?
            {
                let (state, can_alias) = match &cache.recurrent {
                    Some(s) => {
                        // In-place `state_dst` avoids 113.2 MB/tok allocation churn
                        // and SM121 25 MB graph splits whenever no snapshot aliases `s`
                        // (prefix snapshots call `deep_copy()`, so live `cache.recurrent`
                        // keeps `strong_count == 1` on both flat and paged CUDA AR decode).
                        let alias = self.verification.is_none()
                            && std::sync::Arc::strong_count(&s.handle) == 1
                            && unsafe { mlx_sys::mlx_array_is_available(s.as_raw_ptr()) }
                            && s.shape()?.as_ref() == [1, nh, vd, kd]
                            && s.dtype()? == DType::Float32;
                        (s.clone(), alias)
                    }
                    None => (
                        MxArray::zeros(&[1, nh, vd, kd], Some(DType::Float32))?,
                        false,
                    ),
                };
                if let Some((out, next_state)) = crate::kernels::gdn::fused_step_with_gate(
                    &q,
                    &k,
                    &v,
                    &decay,
                    &beta,
                    &state,
                    z,
                    &w,
                    c.rms_norm_eps as f32,
                    self.gguf(),
                    c.output_gate_type == "sigmoid",
                    can_alias.then_some(&state),
                )? {
                    if let Some(history) = &cache.conv {
                        self.submit_state(
                            &[&out, &next_state, history],
                            "qwen4::decoder::complete_gdn",
                        )?;
                    } else {
                        self.submit_state(&[&out, &next_state], "qwen4::decoder::complete_gdn")?;
                    }
                    cache.recurrent = Some(next_state);
                    return Ok(out);
                }
                cache.conv = old_conv;
            }
        }
        let a_f32 = if a.dtype()? == DType::Float32 {
            a.clone()
        } else {
            a.astype(DType::Float32)?
        };
        let b_f32 = if b.dtype()? == DType::Float32 {
            b.clone()
        } else {
            b.astype(DType::Float32)?
        };
        let qkv = math::conv_with_completion(
            qkv,
            &conv,
            &mut cache.conv,
            c.linear_conv_kernel_dim,
            1,
            self.verification.is_some(),
        )?;
        let q = math::l2(&qkv.slice_axis(2, 0, keydim)?.reshape(&[1, kh, kd])?)?
            .mul_scalar((kd as f64).powf(-0.5))?;
        let k = math::l2(
            &qkv.slice_axis(2, keydim, 2 * keydim)?
                .reshape(&[1, kh, kd])?,
        )?;
        let v = qkv
            .slice_axis(2, 2 * keydim, 2 * keydim + nh * vd)?
            .reshape(&[1, nh, vd])?
            .astype(DType::Float32)?;
        let (q, k) = if self.gguf() {
            (q, k)
        } else {
            (
                q.repeat((nh / kh) as i32, 1)?,
                k.repeat((nh / kh) as i32, 1)?,
            )
        };
        let q = q.astype(DType::Float32)?.reshape(&[1, -1, 1, kd])?;
        let k = k.astype(DType::Float32)?.reshape(&[1, -1, 1, kd])?;
        let a_log = if let Some(ref keys) = gdn_keys {
            self.dense_by_key(&keys.a_log)?.astype(DType::Float32)?
        } else {
            self.dense(
                &format!("layers.{i}.linear_attn.A_log"),
                &format!("blk.{i}.ssm_a"),
            )?
            .astype(DType::Float32)?
        };
        let a_scale = if self.gguf() {
            a_log
        } else {
            a_log.exp()?.negative()?
        };
        let dt = if let Some(ref keys) = gdn_keys {
            self.dense_by_key(&keys.dt_bias)?.astype(DType::Float32)?
        } else {
            self.dense(
                &format!("layers.{i}.linear_attn.dt_bias"),
                &format!("blk.{i}.ssm_dt.bias"),
            )?
            .astype(DType::Float32)?
        };
        let (decay, beta) = math::gdn_gates(&a_f32, &b_f32, &a_scale, &dt)?;
        let decay = decay.reshape(&[1, nh, 1, 1])?;
        let state = match &cache.recurrent {
            Some(s) => s.clone(),
            None => MxArray::zeros(&[1, nh, vd, kd], Some(DType::Float32))?,
        };
        let (out, state) =
            math::recurrent_step(&q, &k, &v, &decay, &beta.reshape(&[1, nh, 1])?, &state)?;
        let out = out.astype(dtype)?;
        self.submit_state(&[&state], "qwen4::decoder::state")?;
        cache.recurrent = Some(state);
        let w = if let Some(ref keys) = gdn_keys {
            self.dense_by_key(&keys.norm)?
        } else {
            self.dense(
                &format!("layers.{i}.linear_attn.norm.weight"),
                &format!("blk.{i}.ssm_norm.weight"),
            )?
        };
        let out = math::norm(&out, &w, c.linear_value_head_dim, c.rms_norm_eps, false)?
            .astype(DType::Float32)?;
        let z = z.astype(DType::Float32)?;
        let out = if c.output_gate_type == "sigmoid" {
            math::sigmoid_mul(&z, &out)?
        } else {
            math::swiglu(&z, &out)?
        };
        out.astype(dtype)?.reshape(&[1, 1, nh * vd])
    }
    fn attention(&mut self, x: &MxArray, i: usize, cache: &mut LayerCache) -> Result<MxArray> {
        let projections = self.attention_projections(x, i)?;
        self.attention_projected(x, i, cache, &projections, true, true)
    }

    /// Projection matrices can span a prompt window while rotary positions,
    /// sparse selection and recurrent/indexer state still advance causally.
    /// With `store` and pages, the row is written before attention and every
    /// selected row, its own included, is read from the pages (Splash
    /// `PagedAttention::addVerify`, "Encode the store before attention"):
    /// a verify row reads the int8 rows the AR step at its position reads.
    fn attention_projected(
        &mut self,
        x: &MxArray,
        i: usize,
        cache: &mut LayerCache,
        projections: &AttentionProjections,
        project_output: bool,
        store: bool,
    ) -> Result<MxArray> {
        let c = self.config.clone();
        let pos = self.position_override.unwrap_or(self.history.len());
        let hd = c.head_dim as i64;
        let nh = c.num_attention_heads as i64;
        let kh = c.num_key_value_heads as i64;
        let qg = projections.qg.reshape(&[1, 1, nh, 2 * hd])?;
        if self.ssd_kv.is_some()
            && store
            && self.position_override.is_none()
            && cache.draft_rows.is_none()
        {
            let layer = self.pool_layer(i);
            return self.ssd_kv_attention_single(
                x,
                i,
                layer,
                cache,
                projections,
                pos,
                project_output,
            );
        }
        if self.paged.is_some()
            && store
            && cache.draft_rows.is_none()
            && let Some(out) = self.cuda_paged_attention_single(
                x,
                i,
                cache,
                projections,
                &qg,
                pos,
                project_output,
            )?
        {
            return Ok(out);
        }
        if !self.has_kv_pool()
            && cache.draft_rows.is_none()
            && let Some((q, k_buf, v_buf, kv_len)) = self.cuda_flat_qk_rope_store(
                &qg,
                &projections.k,
                &projections.v,
                i,
                cache,
                pos,
                1,
                "qwen4::decoder::kv",
            )?
        {
            let id = c.indexer_head_dim as i64;
            cache.index_tail.push(projections.ik.reshape(&[1, id])?);
            if cache.index_tail.len() == c.indexer_compress_ratio {
                let raw_rows =
                    MxArray::concatenate_many(cache.index_tail.iter().collect(), Some(0))?;
                let start_pos = pos + 1 - c.indexer_compress_ratio;
                let block = if let Some(fused) =
                    self.cuda_compress_index_blocks(&raw_rows, i, start_pos)?
                {
                    fused
                } else {
                    let raw = raw_rows
                        .astype(DType::Float32)?
                        .mean(Some(&[0]), Some(true))?
                        .astype(x.dtype()?)?;
                    let raw = self.qsa_norm_ik(&raw, i)?;
                    self.rope(&raw, start_pos)?
                };
                let keys = self.append_index_blocks(i, cache, block)?;
                self.submit_state(&[&keys], "qwen4::decoder::block")?;
                cache.index_tail.clear();
            }
            let topk = c.indexer_budget / c.indexer_compress_ratio;
            let nb = cache.index_block_count()?;
            let sparse = nb > topk;
            let out = if let Some(cuda_out) = self.cuda_flat_sdpa(
                &q,
                &k_buf,
                &v_buf,
                kv_len,
                &projections.iq,
                i,
                cache,
                pos,
                1,
                sparse,
            )? {
                cuda_out
            } else if sparse {
                let (selected, query_ends) = self.qsa_select(i, cache, &projections.iq, pos, 1)?;
                let k_active = k_buf.slice_axis(2, 0, kv_len as i64)?;
                let v_active = v_buf.slice_axis(2, 0, kv_len as i64)?;
                math::qsa_attention_flat(
                    &q,
                    &k_active,
                    &v_active,
                    &selected,
                    &query_ends,
                    pos,
                    (c.head_dim as f64).powf(-0.5),
                    c.indexer_compress_ratio,
                )?
            } else {
                let k_active = k_buf.slice_axis(2, 0, kv_len as i64)?;
                let v_active = v_buf.slice_axis(2, 0, kv_len as i64)?;
                scaled_dot_product_attention(
                    &q,
                    &k_active,
                    &v_active,
                    (c.head_dim as f64).powf(-0.5),
                    None,
                )?
            };
            let out = math::attention_output(&out, &qg)?;
            return if project_output {
                self.qsa_out_proj(&out, i)
            } else {
                Ok(out)
            };
        }
        let layer = (0..i).filter(|&l| !self.config.linear(l)).count() as u32;
        let fused_q = if store
            && self.position_override.is_none()
            && !super::cuda_qwen4_fast_enabled()
            && crate::engine::persistence::compiled_forward_backend_available()
            && x.dtype()? == DType::BFloat16
            && let Some(slot_mapping) = {
                match &mut self.paged {
                    Some(adapter) => match adapter.active_seq_id() {
                        Some(seq_id) => Some(
                            adapter
                                .build_single_write_slot_mapping(
                                    seq_id,
                                    pos as u32,
                                    1,
                                    self.paged_chunk_start as u32,
                                )
                                .map_err(Error::from_reason)?
                                .0,
                        ),
                        None => None,
                    },
                    None => None,
                }
            } {
            let (p3, media) = self.single_rope_pos(pos);
            self.metal_qsa_qkv_prep_store_indexed(
                i,
                layer,
                &projections.qg,
                &projections.k,
                &projections.v,
                &slot_mapping,
                &[p3],
                media,
                None,
            )?
        } else {
            None
        };
        let (q, stored, keys_values) = if let Some(q) = fused_q {
            (q, true, None)
        } else {
            let q = qg.slice_axis(3, 0, hd)?;
            let q = self.qsa_norm_q(&q.transpose(Some(&[0, 2, 1, 3]))?, i)?;
            let q = self.rope(&q, pos)?;
            let k = self.qsa_norm_k(
                &projections
                    .k
                    .reshape(&[1, 1, kh, hd])?
                    .transpose(Some(&[0, 2, 1, 3]))?,
                i,
            )?;
            let k = self.rope(&k, pos)?;
            let v = projections
                .v
                .reshape(&[1, 1, kh, hd])?
                .transpose(Some(&[0, 2, 1, 3]))?;
            let stored = match &mut self.paged {
                Some(adapter) if store => {
                    let shape = [1, kh, hd];
                    super::paged::write_rows(
                        adapter,
                        layer,
                        &k.transpose(Some(&[0, 2, 1, 3]))?.reshape(&shape)?,
                        &v.transpose(Some(&[0, 2, 1, 3]))?.reshape(&shape)?,
                        pos as u32,
                        self.paged_chunk_start as u32,
                    )?;
                    true
                }
                _ => false,
            };
            let kv = if stored {
                (k, v)
            } else if cache.draft_rows.is_some() {
                let (keys, values) = cache.append_draft_kv(&k, &v)?;
                if self.inline_mtp_active.is_none() {
                    self.submit_state(&[&keys, &values], "qwen4::decoder::kv")?;
                }
                (keys, values)
            } else if !self.has_kv_pool() {
                let (keys, values) = cache.append_flat_kv(&k, &v)?;
                if let (Some(k_buf), Some(v_buf)) = (&cache.keys, &cache.values) {
                    self.submit_state(&[k_buf, v_buf], "qwen4::decoder::kv")?;
                }
                (keys, values)
            } else {
                let keys = match &cache.keys {
                    Some(old) => MxArray::concatenate(old, &k, 2)?,
                    None => k,
                };
                let values = match &cache.values {
                    Some(old) => MxArray::concatenate(old, &v, 2)?,
                    None => v,
                };
                self.submit_state(&[&keys, &values], "qwen4::decoder::kv")?;
                cache.keys = Some(keys.clone());
                cache.values = Some(values.clone());
                (keys, values)
            };
            (q, stored, Some(kv))
        };
        let ih = c.indexer_n_heads as i64;
        let id = c.indexer_head_dim as i64;
        let (iq, ik) = (&projections.iq, &projections.ik);
        cache.index_tail.push(ik.reshape(&[1, id])?);
        if cache.index_tail.len() == c.indexer_compress_ratio {
            self.compress_index_tail_block(
                i,
                cache,
                pos + 1 - c.indexer_compress_ratio,
                x.dtype()?,
            )?;
        }
        let topk = c.indexer_budget / c.indexer_compress_ratio;
        let nb = cache.index_block_count()?;
        let selected_blocks = if nb > topk {
            if let Some(indices) = self.paged_indexer_select_single(i, layer, iq, pos, nb, topk)? {
                Some(indices)
            } else if let Some(index_keys) = self.index_blocks(i, cache)? {
                let iq = iq.reshape(&[ih, id])?;
                let iq = self.qsa_norm_iq(&iq, i)?;
                let iq = self.rope(&iq, pos)?.astype(DType::Float32)?;
                let blocks = index_keys.astype(DType::Float32)?;
                let scores = iq
                    .matmul(&blocks.transpose(None)?)?
                    .clip(Some(0.0), None)?
                    .sum(Some(&[0]), Some(false))?;
                // ReLU produces exact ties. Use the reference MLX partition, not
                // a CPU sort with a different tie rule, to preserve selected blocks.
                let scores = scores
                    .div_scalar((c.indexer_head_dim as f64).sqrt())?
                    .reshape(&[1, 1, -1])?;
                let n = nb as i64;
                let indices = scores
                    .argpartition(-(topk as i32), Some(-1))?
                    .slice_axis(2, n - topk as i64, n)?
                    .reshape(&[-1])?
                    .astype(DType::Int32)?
                    .sort(Some(0))?;
                Some(indices)
            } else {
                None
            }
        } else {
            None
        };
        let out = if stored
            && self.can_use_paged_qsa_batch(x.dtype()?)
            && let Some(direct_gated) = self.qsa_paged_attention_single_gated(
                &q,
                &projections.qg,
                layer,
                pos,
                selected_blocks.as_ref(),
                (c.head_dim as f32).powf(-0.5),
            )? {
            direct_gated
        } else {
            let (keys, values) = match keys_values {
                Some(pair) => pair,
                None => {
                    // `stored == true` and `base = pos + 1`, so `gather_window_cached`
                    // reads every selected row from pages and only inspects shape/dtype.
                    let v_4d = projections
                        .v
                        .reshape(&[1, 1, kh, hd])?
                        .transpose(Some(&[0, 2, 1, 3]))?;
                    (v_4d.clone(), v_4d)
                }
            };
            let (keys, values) = if self.paged.is_none() && selected_blocks.is_none() {
                // Flat non-sparse attention (e.g., MTP draft KV <= indexer_budget):
                // zero-copy strided slice instead of `arange` + full-KV `take` copy.
                (
                    keys.slice_axis(2, 0, (pos + 1) as i64)?,
                    values.slice_axis(2, 0, (pos + 1) as i64)?,
                )
            } else {
                let selected = if let Some(indices) = selected_blocks.as_ref() {
                    let offsets = MxArray::arange(
                        0.,
                        c.indexer_compress_ratio as f64,
                        None,
                        Some(DType::Int32),
                    )?;
                    let ids = indices
                        .expand_dims(-1)?
                        .mul_scalar(c.indexer_compress_ratio as f64)?
                        .astype(DType::Int32)?
                        .add(&offsets)?
                        .reshape(&[-1])?;
                    let tail = MxArray::arange(
                        (nb * c.indexer_compress_ratio) as f64,
                        (pos + 1) as f64,
                        None,
                        Some(DType::Int32),
                    )?;
                    MxArray::concatenate(&ids, &tail, 0)?
                } else {
                    MxArray::arange(0., (pos + 1) as f64, None, Some(DType::Int32))?
                };
                if let Some(adapter) = &self.paged {
                    let base = if stored {
                        pos + 1
                    } else {
                        self.paged_chunk_start
                    };
                    super::paged::gather_window_cached(
                        adapter,
                        layer,
                        &selected,
                        &keys,
                        &values,
                        base,
                        &mut self.gather_block_cache.borrow_mut(),
                    )?
                } else {
                    (keys.take(&selected, 2)?, values.take(&selected, 2)?)
                }
            };
            let attn = scaled_dot_product_attention(
                &q,
                &keys,
                &values,
                (c.head_dim as f64).powf(-0.5),
                None,
            )?;
            math::attention_output(&attn, &qg)?
        };
        if project_output {
            self.qsa_out_proj(&out, i)
        } else {
            Ok(out)
        }
    }

    /// Trained Qwen4 index overlay lead distance (`Some(3)` when a validated
    /// `qwen4-index.safetensors` overlay is attached, else `None`).
    #[inline]
    pub fn index_overlay_lead(&self) -> Option<usize> {
        self.index_overlay_lead
    }

    /// Update the Qwen4 index overlay lead distance (`Some(3)` or `None`),
    /// clearing any stale SSD KV prefetch/lookahead history.
    pub fn set_index_overlay_lead(&mut self, lead: Option<usize>) {
        if self.index_overlay_lead != lead {
            self.clear_ssd_kv_prefetch_history();
            self.index_overlay_lead = lead;
        }
    }

    /// Effective SSD KV prefetch mode after validating `Lookahead` preconditions:
    /// `Lookahead` activates ONLY when `index_overlay_lead == Some(3)`,
    /// `ssd_kv.is_some()`, and `ssd_kv.active_seq_count() <= 1`; otherwise it
    /// falls back cleanly to `Auto` (Cross-Step `ReadWave`) so untrained weights
    /// never execute `L - 3` lookahead.
    pub fn effective_ssd_kv_prefetch_mode(&self) -> SsdKvPrefetchMode {
        match self.ssd_kv_prefetch.setting {
            SsdKvPrefetchMode::Lookahead => {
                if self.index_overlay_lead == Some(3)
                    && self
                        .ssd_kv
                        .as_ref()
                        .is_some_and(|pool| pool.active_seq_count() <= 1)
                {
                    SsdKvPrefetchMode::Lookahead
                } else {
                    SsdKvPrefetchMode::Auto
                }
            }
            other => other,
        }
    }

    /// Whether opt-in `L - 3` lookahead + `score_resident` is active for solo
    /// decode / solo verify on this decoder.
    pub(super) fn ssd_kv_lookahead_enabled(&self) -> bool {
        if self.effective_ssd_kv_prefetch_mode() != SsdKvPrefetchMode::Lookahead {
            return false;
        }
        let Some(pool) = self.ssd_kv.as_ref() else {
            return false;
        };
        if pool.in_layer_prefill() || self.in_mtp() || self.position_override.is_some() {
            return false;
        }
        self.config.indexer_n_heads == 4
            && self.config.indexer_head_dim == 128
            && self.config.indexer_compress_ratio == super::ssd_kv::SSD_KV_PAGE_TOKENS
            && crate::engine::persistence::compiled_forward_backend_available()
            && !super::cuda_qwen4_fast_enabled()
    }

    /// Whether inference-time SSD KV prefetch (Cross-Step `ReadWave` or opt-in
    /// `L - 3` `Lookahead`) is active on this decoder.
    pub(super) fn ssd_kv_prefetch_enabled(&self) -> bool {
        let mode = self.effective_ssd_kv_prefetch_mode();
        if mode == SsdKvPrefetchMode::Off {
            return false;
        }
        let Some(pool) = self.ssd_kv.as_ref() else {
            return false;
        };
        if pool.in_layer_prefill() || self.in_mtp() {
            return false;
        }
        if mode == SsdKvPrefetchMode::Auto
            && pool.hot_slots() < super::ssd_kv::SSD_KV_MIN_HOT_SLOTS_PER_LAYER
        {
            return false;
        }
        let backend_ok = if super::cuda_qwen4_fast_enabled() {
            pool.format() != super::ssd_kv::SsdKvFormat::Int8
                && self.can_use_cuda_ssd_kv_qsa(DType::BFloat16)
        } else {
            crate::engine::persistence::compiled_forward_backend_available()
        };
        self.config.indexer_n_heads == 4
            && self.config.indexer_head_dim == 128
            && self.config.indexer_compress_ratio == super::ssd_kv::SSD_KV_PAGE_TOKENS
            && backend_ok
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_ssd_kv_prefetch_for_test(&mut self, enabled: Option<bool>) {
        self.clear_ssd_kv_prefetch_history();
        self.ssd_kv_prefetch.setting = match enabled {
            None => SsdKvPrefetchMode::Auto,
            Some(true) => SsdKvPrefetchMode::On,
            Some(false) => SsdKvPrefetchMode::Off,
        };
    }

    /// Race-free test override for [`SsdKvPrefetchMode`] without mutating
    /// process-wide `MLX_QWEN4_SSD_KV_PREFETCH`.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_ssd_kv_prefetch_mode_for_test(&mut self, mode: SsdKvPrefetchMode) {
        self.clear_ssd_kv_prefetch_history();
        self.ssd_kv_prefetch.setting = mode;
    }

    /// Count of QSA layers currently storing a cached `prev_iq_rot` tensor for
    /// `seq_id` (test inspection hook).
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn ssd_kv_prev_iq_rot_len_for_test(&self, seq_id: u32) -> usize {
        self.ssd_kv_prefetch
            .prev_iq_rot
            .get(&seq_id)
            .map_or(0, |slots| slots.iter().filter(|s| s.is_some()).count())
    }

    /// Count of QSA layers currently storing cross-step `step_ahead_ids` for
    /// `seq_id` (test inspection hook).
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn ssd_kv_step_ahead_len_for_test(&self, seq_id: u32) -> usize {
        self.ssd_kv_prefetch
            .step_ahead_by_seq
            .get(&seq_id)
            .map_or(0, |slots| slots.iter().filter(|s| s.is_some()).count())
    }

    /// `(base_pos, shape)` of cached `prev_iq_rot` for `(seq_id, q)` (test hook).
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn ssd_kv_prev_iq_rot_shape_for_test(
        &self,
        seq_id: u32,
        q: usize,
    ) -> Option<(usize, Vec<i64>)> {
        let entry = self
            .ssd_kv_prefetch
            .prev_iq_rot
            .get(&seq_id)?
            .get(q)?
            .as_ref()?;
        let shape = entry.tensor.shape().ok()?.to_vec();
        Some((entry.base_pos, shape))
    }

    /// Test-only hook forwarding to [`Self::note_ssd_kv_accepted_rows_for`].
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn note_ssd_kv_accepted_rows_for_test(&mut self, seq_id: u32, keep: usize) {
        self.note_ssd_kv_accepted_rows_for(seq_id, keep);
    }

    /// Abort any in-pass SSD KV async prefetch wave or pending `L - 3`
    /// lookahead and clear transient layer state so no background `ReadPool`
    /// worker leaks on error, rollback, or early stop.
    pub(in super::super) fn abort_ssd_kv_prefetch(&mut self) {
        self.ssd_kv_prefetch.pending_lookahead = None;
        self.ssd_kv_prefetch.layer_ready = None;
        self.ssd_kv_prefetch.lookahead_landed_for_layer = None;
        self.ssd_kv_prefetch.wave_is_lookahead = false;
        self.ssd_kv_prefetch.active_wave_lanes = 1;
        if let Some(wave) = self.ssd_kv_prefetch.wave.take()
            && let Some(ssd_kv) = self.ssd_kv.as_mut()
        {
            ssd_kv.abort_async_prefetch_wave(wave);
        }
    }

    /// Remove cross-step prefetch and `prev_iq_rot` history for a single
    /// released/rolled-back sequence without disturbing sibling sequences
    /// sharing `SsdKvPool`.
    pub(in super::super) fn clear_ssd_kv_prefetch_for_seq(&mut self, seq_id: u32) {
        self.ssd_kv_prefetch.step_ahead_by_seq.remove(&seq_id);
        self.ssd_kv_prefetch.step_ahead_row_by_seq.remove(&seq_id);
        self.ssd_kv_prefetch.prev_iq_rot.remove(&seq_id);
    }

    /// Clear cross-step SSD KV prefetch and `prev_iq_rot` history for all
    /// sequences, reset per-layer adaptive cache-hit bonus prices, and abort
    /// any active wave or pending lookahead.
    pub(super) fn clear_ssd_kv_prefetch_history(&mut self) {
        self.abort_ssd_kv_prefetch();
        self.ssd_kv_prefetch.step_ahead_by_seq.clear();
        self.ssd_kv_prefetch.step_ahead_row_by_seq.clear();
        self.ssd_kv_prefetch.prev_iq_rot.clear();
        if let Some(ssd_kv) = self.ssd_kv.as_mut() {
            ssd_kv.reset_cache_bonus_prices();
        }
    }

    /// Record how many verified rows (`keep >= 1`) DFlash2 committed for the
    /// active sequence so the next step reads row `keep - 1` of its
    /// `step_ahead_ids` and slices `prev_iq_rot` to `[1, 4, 128]` at `keep - 1`.
    pub(super) fn note_ssd_kv_accepted_rows(&mut self, keep: usize) {
        let seq_id = self.active_ssd_seq_id();
        self.note_ssd_kv_accepted_rows_for(seq_id, keep);
    }

    /// Per-sequence variant of [`Self::note_ssd_kv_accepted_rows`].
    pub(in super::super) fn note_ssd_kv_accepted_rows_for(&mut self, seq_id: u32, keep: usize) {
        self.ssd_kv_prefetch
            .step_ahead_row_by_seq
            .insert(seq_id, keep.saturating_sub(1));
        if keep == 0 {
            self.ssd_kv_prefetch.prev_iq_rot.remove(&seq_id);
            return;
        }
        if let Some(slots) = self.ssd_kv_prefetch.prev_iq_rot.get_mut(&seq_id) {
            for slot in slots.iter_mut() {
                let Some(entry) = slot.as_mut() else {
                    continue;
                };
                let nrows = entry
                    .tensor
                    .shape_at(0)
                    .ok()
                    .map_or(0, |n| n.max(0) as usize);
                if nrows == 0 {
                    *slot = None;
                } else if nrows == 1 {
                    if keep != 1 {
                        *slot = None;
                    }
                } else if keep <= nrows {
                    let row = (keep - 1) as i64;
                    match entry.tensor.slice_axis(0, row, row + 1) {
                        Ok(sliced) => {
                            entry.base_pos = entry.base_pos.saturating_add(keep - 1);
                            entry.tensor = sliced;
                        }
                        Err(_) => {
                            *slot = None;
                        }
                    }
                } else {
                    *slot = None;
                }
            }
        }
    }

    /// Prune any `prev_iq_rot` entries for `seq_id` invalidated by rolling back
    /// or restoring `history` to `new_len`. Preserves `[R, 4, 128]` verify
    /// entries when `entry.base_pos < new_len <= entry.base_pos + nrows` so a
    /// subsequent `note_ssd_kv_accepted_rows_for(seq_id, keep)` (or direct next
    /// step) keeps the exact accepted row `new_len - 1`.
    fn prune_stale_prev_iq_rot_for(&mut self, seq_id: u32, new_len: usize) {
        let Some(slots) = self.ssd_kv_prefetch.prev_iq_rot.get_mut(&seq_id) else {
            return;
        };
        let mut any_left = false;
        for slot in slots.iter_mut() {
            let keep_entry = slot.as_ref().is_some_and(|entry| {
                let nrows = entry
                    .tensor
                    .shape_at(0)
                    .ok()
                    .map_or(0, |n| n.max(0) as usize);
                nrows > 0
                    && entry.base_pos < new_len
                    && new_len <= entry.base_pos.saturating_add(nrows)
            });
            if !keep_entry {
                *slot = None;
            } else {
                any_left = true;
            }
        }
        if !any_left {
            self.ssd_kv_prefetch.prev_iq_rot.remove(&seq_id);
        }
    }

    /// Collect any unevaluated `step_ahead_ids` and `prev_iq_rot` arrays across
    /// all sequences so they ride on the single unified end-of-step eval barrier
    /// with zero extra syncs.
    pub(super) fn pending_ssd_kv_prefetch_arrays(&self) -> Vec<MxArray> {
        let mut arrays = Vec::new();
        for per_layer in self.ssd_kv_prefetch.step_ahead_by_seq.values() {
            for arr in per_layer.iter().flatten() {
                if !arr.is_available() {
                    arrays.push(arr.clone());
                }
            }
        }
        for per_layer in self.ssd_kv_prefetch.prev_iq_rot.values() {
            for entry in per_layer.iter().flatten() {
                if !entry.tensor.is_available() {
                    arrays.push(entry.tensor.clone());
                }
            }
        }
        arrays
    }

    pub(super) fn clear_ssd_kv_layer_ready(&mut self) {
        self.ssd_kv_prefetch.layer_ready = None;
        self.ssd_kv_prefetch.lookahead_landed_for_layer = None;
    }

    fn set_prev_iq_rot_for(&mut self, seq_id: u32, q: usize, base_pos: usize, tensor: MxArray) {
        let slots = self.ssd_kv_prefetch.prev_iq_rot.entry(seq_id).or_default();
        if slots.len() <= q {
            slots.resize_with(q + 1, || None);
        }
        slots[q] = Some(PrevIqRot { base_pos, tensor });
    }

    /// Fetch the `[1, 4, 128]` BF16 rotated query from position `cur_base - 1`
    /// for `(seq_id, q)` if cached and contiguous with `cur_base`.
    fn lookup_prev_iq_rot_row(
        &self,
        seq_id: u32,
        q: usize,
        cur_base: usize,
    ) -> Result<Option<MxArray>> {
        if cur_base == 0 {
            return Ok(None);
        }
        let Some(entry) = self
            .ssd_kv_prefetch
            .prev_iq_rot
            .get(&seq_id)
            .and_then(|slots| slots.get(q))
            .and_then(Option::as_ref)
        else {
            return Ok(None);
        };
        let nrows = entry.tensor.shape_at(0)?.max(0) as usize;
        if nrows == 0
            || entry.base_pos >= cur_base
            || cur_base > entry.base_pos.saturating_add(nrows)
        {
            return Ok(None);
        }
        let row_idx = cur_base - 1 - entry.base_pos;
        if nrows == 1 {
            Ok(Some(entry.tensor.clone()))
        } else {
            Ok(Some(entry.tensor.slice_axis(
                0,
                row_idx as i64,
                (row_idx + 1) as i64,
            )?))
        }
    }

    /// Launch opt-in `L - 3` SSD KV lookahead at layer `cur_layer` for QSA
    /// layer `target_layer = cur_layer + 3`, right after `cur_layer`'s attention
    /// inject and before `cur_layer`'s MLP.
    ///
    /// Submits ONLY `la_ids` asynchronously as CB0 so CPU immediately encodes
    /// `cur_layer`'s MLP + `cur_layer + 1` while CB0 runs on Metal.
    fn maybe_launch_ssd_kv_lookahead(
        &mut self,
        x: &MxArray,
        cur_layer: usize,
        write_start: usize,
        write_count: usize,
    ) -> Result<()> {
        let target_layer = cur_layer + 3;
        if target_layer >= self.config.num_hidden_layers
            || self.config.linear(target_layer)
            || write_count == 0
            || !self.ssd_kv_lookahead_enabled()
            || self.ssd_kv_prefetch.pending_lookahead.is_some()
            || self.ssd_kv_prefetch.wave.is_some()
            || x.dtype()? != DType::BFloat16
        {
            return Ok(());
        }
        let seq_id = self.active_ssd_seq_id();
        let q = self.pool_layer(target_layer) as usize;
        let has_cold = self
            .ssd_kv
            .as_ref()
            .is_some_and(|pool| pool.seq_has_cold_blocks(seq_id, q));
        if !has_cold {
            return Ok(());
        }
        let ratio = self.config.indexer_compress_ratio;
        let topk = self.config.indexer_budget / ratio;
        let nb = self.caches[target_layer].index_block_count()?;
        if topk == 0 || nb <= topk {
            return Ok(());
        }

        // 1. Mix residual stream via target_layer's attn_hyper_connection (inject = false).
        let mixed_la = self.hyper_attn_mix_only(x, target_layer)?;
        // 2. Project through target_layer's indexer.q_proj (overlay BF16 or base).
        let iq_la = self.indexer_q_proj(&mixed_la, target_layer)?;
        if iq_la.dtype()? != DType::BFloat16 {
            return Ok(());
        }
        // 3. Apply target_layer's indexer Q RMSNorm + RoPE -> [M, 4, 128] BF16.
        let media = !self.in_mtp() && self.has_media_rope();
        let pos_3d: Vec<[i64; 3]> = (write_start..write_start + write_count)
            .map(|pos| self.single_rope_pos(pos).0)
            .collect();
        let Some(iq_rot_la) = self.metal_block_indexer_q_prep_explicit(
            target_layer,
            &iq_la,
            &pos_3d,
            media,
            None,
            None,
        )?
        else {
            return Ok(());
        };

        // 4. Blend in rotated query space: 0.5 * (iq_rot_la + prev_iq_rot).
        let prev_row = self.lookup_prev_iq_rot_row(seq_id, q, write_start)?;
        let blended = prev_row.is_some();
        let iq_rot_est = if let Some(prev) = prev_row {
            let rhs = if write_count == 1 {
                prev
            } else {
                let tail = iq_rot_la.slice_axis(0, 0, (write_count - 1) as i64)?;
                MxArray::concatenate(&prev, &tail, 0)?
            };
            iq_rot_la
                .astype(DType::Float32)?
                .add(&rhs.astype(DType::Float32)?)?
                .mul_scalar(0.5)?
                .astype(DType::BFloat16)?
        } else {
            iq_rot_la
        };

        // 5. Select predicted top-k blocks (with adaptive residency bonus when price[q] > 0).
        let (plane, idx_bt, res_bits_opt, residency_bonus) = {
            let ssd_kv = self
                .ssd_kv
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
            let solo_primary = ssd_kv.is_solo_identity_primary(seq_id);
            let idx_bt = if solo_primary {
                ssd_kv.index_block_table().clone()
            } else {
                ssd_kv.seq_index_block_table_array(seq_id)?
            };
            let bonus = ssd_kv.layer_cache_bonus(q);
            let res_bits_opt = if bonus > 0.0 {
                let bits = if solo_primary {
                    ssd_kv.resident_bits_array(q)?
                } else {
                    ssd_kv
                        .build_lanes_resident_bits(q, &[seq_id])?
                        .reshape(&[-1])?
                };
                Some(bits)
            } else {
                None
            };
            (ssd_kv.index_pool_array(q)?, idx_bt, res_bits_opt, bonus)
        };

        let (r2l, nb_arr) = if write_count == 1 {
            let mut scalars = self.solo_metal_qsa_scalars.borrow_mut();
            (scalars.zero_1d()?, scalars.nb(nb as i32)?)
        } else {
            (
                MxArray::zeros(&[write_count as i64], Some(DType::Int32))?,
                MxArray::from_int32(&vec![nb as i32; write_count], &[write_count as i64])?,
            )
        };

        let la_ids_opt = if let Some(ref res_bits) = res_bits_opt {
            match crate::kernels::qwen4::metal::paged_indexer_select_dual_with_bonus(
                &iq_rot_est,
                &plane,
                &idx_bt,
                &r2l,
                &nb_arr,
                res_bits,
                topk,
                nb,
                residency_bonus,
            )? {
                Some((_, sel_all)) => Some(sel_all),
                None => crate::kernels::qwen4::metal::paged_indexer_select(
                    &iq_rot_est,
                    &plane,
                    &idx_bt,
                    &r2l,
                    &nb_arr,
                    topk,
                    nb,
                )?,
            }
        } else {
            crate::kernels::qwen4::metal::paged_indexer_select(
                &iq_rot_est,
                &plane,
                &idx_bt,
                &r2l,
                &nb_arr,
                topk,
                nb,
            )?
        };
        let Some(la_ids) = la_ids_opt else {
            return Ok(());
        };

        // 6. Submit CB0 asynchronously without blocking CPU encoding of layer i MLP + layer i + 1.
        MxArray::async_eval_arrays_with_context(&[&la_ids], "qwen4::ssd_kv::lookahead_ids")?;
        if let Some(ssd_kv) = self.ssd_kv.as_mut() {
            ssd_kv.record_lookahead_launch(blended);
        }
        self.ssd_kv_prefetch.pending_lookahead = Some(PendingSsdLookahead {
            target_layer,
            q_layer: q,
            seq_id,
            la_ids,
            write_start,
            write_count,
        });
        Ok(())
    }

    /// True right after encoding layer `cur_layer = target_layer - 2` (`i + 1`)
    /// when a pending CB0 `L - 3` lookahead prediction should be joined after
    /// submitting CB1 so NVMe `ReadPool` reads overlap with `target_layer - 1` (`i + 2`).
    pub(super) fn ssd_kv_lookahead_kick_due(&self, cur_layer: usize) -> bool {
        self.ssd_kv_prefetch
            .pending_lookahead
            .as_ref()
            .is_some_and(|p| p.target_layer == cur_layer + 2)
    }

    /// Join the pending CB0 `la_ids` via checked GPU sync (NEVER skipping via
    /// `is_available()`), read predicted block IDs on CPU, and launch a
    /// single-layer `ReadPool` fetch for `target_layer` overlapping with `i + 2`.
    pub(super) fn kick_pending_ssd_kv_lookahead(&mut self) -> Result<()> {
        let Some(pending) = self.ssd_kv_prefetch.pending_lookahead.take() else {
            return Ok(());
        };
        if self.ssd_kv_prefetch.wave.is_some() {
            return Ok(());
        }
        // Unconditional checked GPU sync on CB0 (`la_ids`) while CB1 executes on GPU.
        MxArray::eval_arrays_with_context(&[&pending.la_ids], "qwen4::ssd_kv::lookahead_join")?;
        let vals = pending.la_ids.to_int32()?;
        let page = super::ssd_kv::SSD_KV_PAGE_TOKENS;
        let w_base = pending.write_start;
        let w_rows = pending.write_count;
        let total_blocks = (w_base + w_rows).div_ceil(page);
        let w_start = w_base / page;
        let w_end = if w_rows > 0 {
            (w_base + w_rows).div_ceil(page)
        } else {
            w_start
        };
        let Some(ssd_kv) = self.ssd_kv.as_ref() else {
            return Ok(());
        };
        let hot_slots = ssd_kv.hot_slots() as usize;
        let mut filtered: Vec<u32> = Vec::with_capacity(vals.len().min(hot_slots) + 1);
        for &b in vals.iter() {
            if b >= 0 {
                let bu = b as usize;
                if bu < total_blocks
                    && ssd_kv.is_seq_block_available(pending.seq_id, pending.q_layer, b as u32)
                {
                    filtered.push(b as u32);
                }
            }
        }
        filtered.sort_unstable();
        filtered.dedup();
        if filtered.is_empty() {
            return Ok(());
        }
        let mut unique_count = filtered.len();
        for b in w_start..w_end {
            if filtered.binary_search(&(b as u32)).is_err() {
                unique_count += 1;
            }
        }
        if unique_count > hot_slots {
            tracing::debug!(
                "Qwen4Exp ssd_kv lookahead: layer {} unique predicted+write blocks ({unique_count}) exceed hot_slots ({hot_slots}); falling back to on-demand",
                pending.q_layer
            );
            return Ok(());
        }

        let req_slices: [(usize, &[u32]); 1] = [(pending.q_layer, filtered.as_slice())];
        let min_headroom = w_rows.div_ceil(page) + 1;
        let write_pos_range = (w_rows > 0).then_some((w_base, w_rows));
        let ssd_kv = self
            .ssd_kv
            .as_mut()
            .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
        let solo_primary = ssd_kv.is_solo_identity_primary(pending.seq_id);
        let wave = if solo_primary {
            Some(ssd_kv.begin_async_prefetch_wave(
                w_base,
                &req_slices,
                total_blocks,
                write_pos_range,
                min_headroom,
            )?)
        } else {
            let req = [super::ssd_kv::MultiLanePrefetchReq {
                seq_id: pending.seq_id,
                layer_requests: &req_slices,
                total_logical_blocks: total_blocks,
                write_pos_range,
            }];
            ssd_kv.begin_async_prefetch_wave_multi(&req)?
        };
        if let Some(wave) = wave {
            self.ssd_kv_prefetch.active_wave_lanes = w_rows.max(1);
            self.ssd_kv_prefetch.wave_is_lookahead = true;
            self.ssd_kv_prefetch.wave = Some(wave);
        }
        Ok(())
    }

    pub(super) fn set_step_ahead_ids_for(&mut self, seq_id: u32, q: usize, ids: MxArray) {
        let slots = self
            .ssd_kv_prefetch
            .step_ahead_by_seq
            .entry(seq_id)
            .or_default();
        if slots.len() <= q {
            slots.resize(q + 1, None);
        }
        slots[q] = Some(ids);
    }

    pub(super) fn set_step_ahead_ids(&mut self, q: usize, ids: MxArray) {
        let seq_id = self.active_ssd_seq_id();
        self.set_step_ahead_ids_for(seq_id, q, ids);
    }

    /// Launch a single multi-layer priority SSD prefetch wave for the active
    /// sequence across all cold QSA layers using step `t-1`'s `step_ahead_ids`.
    fn begin_ssd_kv_step_ahead_wave(
        &mut self,
        base: usize,
        write_pos_range: Option<(usize, usize)>,
        min_write_headroom: usize,
    ) -> Result<()> {
        if !self.ssd_kv_prefetch_enabled() || self.ssd_kv_prefetch.wave.is_some() {
            return Ok(());
        }
        let num_qsa = self
            .ssd_kv
            .as_ref()
            .map_or(0, super::ssd_kv::SsdKvPool::num_layers);
        if num_qsa == 0 {
            return Ok(());
        }
        let seq_id = self.active_ssd_seq_id();
        let mut prev_ids = self
            .ssd_kv_prefetch
            .step_ahead_by_seq
            .insert(seq_id, vec![None; num_qsa])
            .unwrap_or_default();

        let unready: Vec<MxArray> = prev_ids
            .iter()
            .flatten()
            .filter(|a| !a.is_available())
            .cloned()
            .collect();
        if !unready.is_empty() {
            let refs: Vec<&MxArray> = unready.iter().collect();
            MxArray::eval_arrays_with_context(&refs, "qwen4::ssd_kv::step_ahead_wave_ids")?;
        }

        let page = super::ssd_kv::SSD_KV_PAGE_TOKENS;
        let (total_blocks, w_start, w_end) = match write_pos_range {
            Some((w_base, rows)) if rows > 0 => (
                (w_base + rows).div_ceil(page),
                w_base / page,
                (w_base + rows).div_ceil(page),
            ),
            _ => (base.div_ceil(page), 0usize, 0usize),
        };
        let hot_slots = self.ssd_kv.as_ref().map_or(0, |p| p.hot_slots() as usize);
        let step_ahead_row = self
            .ssd_kv_prefetch
            .step_ahead_row_by_seq
            .get(&seq_id)
            .copied()
            .unwrap_or(0);

        // Collect all cold layers' `sel_next` arrays so CUDA can batch their
        // D2H copies into ONE `mlx_cuda_kv_copy_d2h_batch` call (eliminating
        // K-1 separate GPU->host round-trips and syncing `default_stream(Gpu)` once).
        let mut pending_layers: Vec<(usize, MxArray)> = Vec::with_capacity(num_qsa);
        for q in 0..num_qsa {
            let has_cold = self
                .ssd_kv
                .as_ref()
                .is_some_and(|pool| pool.seq_has_cold_blocks(seq_id, q));
            if !has_cold {
                continue;
            }
            if let Some(arr) = prev_ids.get_mut(q).and_then(Option::take) {
                pending_layers.push((q, arr));
            }
        }

        let mut batched_rows: Option<Vec<(usize, Vec<i32>)>> = None;
        let mut already_synced_active_stream = false;
        if !pending_layers.is_empty()
            && crate::accelerator::active_backend() == crate::accelerator::ActiveBackend::CudaGpu
        {
            let mut specs: Vec<(usize, usize, usize, usize)> =
                Vec::with_capacity(pending_layers.len());
            let mut total_elems = 0usize;
            let mut eligible = true;
            for (idx, (_q, arr)) in pending_layers.iter().enumerate() {
                if !arr.is_available() || arr.dtype()? != DType::Int32 {
                    eligible = false;
                    break;
                }
                let (row_off_elems, row_len_elems) = if arr.ndim()? >= 2 {
                    let nrows = arr.shape_at(0)?.max(0) as usize;
                    let ncols = arr.shape_at(1)?.max(0) as usize;
                    if nrows == 0 || ncols == 0 {
                        continue;
                    }
                    let row_idx = step_ahead_row.min(nrows - 1);
                    (row_idx * ncols, ncols)
                } else {
                    let len = arr.size()? as usize;
                    if len == 0 {
                        continue;
                    }
                    (0usize, len)
                };
                specs.push((idx, row_off_elems, total_elems, row_len_elems));
                total_elems = total_elems.saturating_add(row_len_elems);
            }
            if eligible && !specs.is_empty() {
                let mut host_buf = vec![0i32; total_elems];
                let mut srcs: Vec<*const mlx_sys::mlx_array> = Vec::with_capacity(specs.len());
                let mut src_offsets: Vec<usize> = Vec::with_capacity(specs.len());
                let mut host_dsts: Vec<*mut std::ffi::c_void> = Vec::with_capacity(specs.len());
                let mut nbytes: Vec<usize> = Vec::with_capacity(specs.len());
                let base_ptr = host_buf.as_mut_ptr();
                for &(idx, row_off_elems, dst_off_elems, row_len_elems) in &specs {
                    srcs.push(pending_layers[idx].1.as_raw_ptr() as *const mlx_sys::mlx_array);
                    src_offsets.push(row_off_elems * std::mem::size_of::<i32>());
                    // SAFETY: `dst_off_elems + row_len_elems <= host_buf.len()` and slices are disjoint.
                    host_dsts
                        .push(unsafe { base_ptr.add(dst_off_elems) }.cast::<std::ffi::c_void>());
                    nbytes.push(row_len_elems * std::mem::size_of::<i32>());
                }
                // SAFETY: Every `srcs[i]` is a live available Int32 `MxArray`,
                // and every `host_dsts[i]` points to a disjoint slice in `host_buf`.
                let ok = unsafe {
                    mlx_sys::mlx_cuda_kv_copy_d2h_batch(
                        srcs.as_ptr(),
                        src_offsets.as_ptr(),
                        host_dsts.as_ptr(),
                        nbytes.as_ptr(),
                        srcs.len(),
                    )
                };
                if ok {
                    // `mlx_cuda_kv_copy_d2h_batch` synchronized `default_stream(Gpu)`.
                    // Skip the second stream sync inside `begin_async_prefetch_wave`
                    // iff every prior step's pending KV/index writes and readers were
                    // already submitted before this barrier.
                    already_synced_active_stream = self.ssd_kv.as_ref().is_some_and(
                        super::ssd_kv::SsdKvPool::all_layers_writers_and_readers_submitted,
                    );
                    let mut rows_out = Vec::with_capacity(specs.len());
                    for &(idx, _, dst_off_elems, row_len_elems) in &specs {
                        let q = pending_layers[idx].0;
                        rows_out.push((
                            q,
                            host_buf[dst_off_elems..dst_off_elems + row_len_elems].to_vec(),
                        ));
                    }
                    batched_rows = Some(rows_out);
                }
            }
        }

        let mut layer_vecs: Vec<(usize, Vec<u32>)> = Vec::with_capacity(pending_layers.len());
        let mut push_filtered = |q: usize, row_slice: &[i32]| {
            let Some(ssd_kv) = self.ssd_kv.as_ref() else {
                return;
            };
            let mut filtered: Vec<u32> = Vec::with_capacity(row_slice.len() + 1);
            for &b in row_slice {
                if b >= 0 {
                    let bu = b as usize;
                    if bu < total_blocks && ssd_kv.is_seq_block_available(seq_id, q, b as u32) {
                        filtered.push(b as u32);
                    }
                }
            }
            if write_pos_range.is_none() && !base.is_multiple_of(page) {
                let frontier_b = (base / page) as u32;
                if (frontier_b as usize) < total_blocks
                    && ssd_kv.is_seq_block_available(seq_id, q, frontier_b)
                {
                    filtered.push(frontier_b);
                }
            }
            filtered.sort_unstable();
            filtered.dedup();
            let mut unique_count = filtered.len();
            for b in w_start..w_end {
                if filtered.binary_search(&(b as u32)).is_err() {
                    unique_count += 1;
                }
            }
            if unique_count > hot_slots {
                tracing::debug!(
                    "Qwen4Exp ssd_kv_prefetch: wave layer {q} unique predicted+write blocks ({unique_count}) exceed hot_slots ({hot_slots}); skipping layer"
                );
                return;
            }
            layer_vecs.push((q, filtered));
        };

        if let Some(rows_out) = batched_rows {
            for (q, row) in rows_out {
                push_filtered(q, &row);
            }
        } else {
            for (q, arr) in pending_layers {
                let vals = arr.to_int32()?;
                let row_slice: &[i32] = if arr.ndim()? >= 2 {
                    let nrows = arr.shape_at(0)?.max(0) as usize;
                    let ncols = arr.shape_at(1)?.max(0) as usize;
                    if nrows == 0 || ncols == 0 || vals.len() < nrows * ncols {
                        continue;
                    }
                    let row_idx = step_ahead_row.min(nrows - 1);
                    &vals[row_idx * ncols..(row_idx + 1) * ncols]
                } else {
                    &vals
                };
                push_filtered(q, row_slice);
            }
        }

        if !layer_vecs.is_empty() {
            let req_slices: Vec<(usize, &[u32])> =
                layer_vecs.iter().map(|(q, v)| (*q, v.as_slice())).collect();
            let ssd_kv = self
                .ssd_kv
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
            let solo_primary = ssd_kv.is_solo_identity_primary(seq_id);
            let wave = if solo_primary {
                Some(ssd_kv.begin_async_prefetch_wave_with_sync_hint(
                    base,
                    &req_slices,
                    total_blocks,
                    write_pos_range,
                    min_write_headroom,
                    already_synced_active_stream,
                )?)
            } else {
                let req = [super::ssd_kv::MultiLanePrefetchReq {
                    seq_id,
                    layer_requests: &req_slices,
                    total_logical_blocks: total_blocks,
                    write_pos_range,
                }];
                ssd_kv.begin_async_prefetch_wave_multi(&req)?
            };
            self.ssd_kv_prefetch.active_wave_lanes = 1;
            self.ssd_kv_prefetch.wave = wave;
        }
        Ok(())
    }

    /// Launch ONE shared multi-layer priority `ReadPool` wave across all active
    /// lanes `(seq_id, base_pos, write_rows)` before Layer 0 of a multi-lane
    /// `lanes_step` or `verify_lanes` pass.
    pub(super) fn begin_ssd_kv_prefetch_pass_lanes(
        &mut self,
        lanes: &[(u32, usize, usize)],
    ) -> Result<()> {
        self.abort_ssd_kv_prefetch();
        if !self.ssd_kv_prefetch_enabled() || lanes.is_empty() {
            return Ok(());
        }
        let num_qsa = self
            .ssd_kv
            .as_ref()
            .map_or(0, super::ssd_kv::SsdKvPool::num_layers);
        if num_qsa == 0 {
            return Ok(());
        }
        let mut prev_by_lane: Vec<Vec<Option<MxArray>>> = Vec::with_capacity(lanes.len());
        let mut unready: Vec<MxArray> = Vec::new();
        for &(seq_id, _, _) in lanes {
            let prev = self
                .ssd_kv_prefetch
                .step_ahead_by_seq
                .insert(seq_id, vec![None; num_qsa])
                .unwrap_or_default();
            for arr in prev.iter().flatten() {
                if !arr.is_available() {
                    unready.push(arr.clone());
                }
            }
            prev_by_lane.push(prev);
        }
        if !unready.is_empty() {
            let refs: Vec<&MxArray> = unready.iter().collect();
            MxArray::eval_arrays_with_context(&refs, "qwen4::ssd_kv::lanes_step_ahead_wave_ids")?;
        }

        let page = super::ssd_kv::SSD_KV_PAGE_TOKENS;
        let hot_slots = self.ssd_kv.as_ref().map_or(0, |p| p.hot_slots() as usize);
        let mut lane_layer_vecs: Vec<Vec<(usize, Vec<u32>)>> = vec![Vec::new(); lanes.len()];
        let mut layer_total_blocks = vec![0usize; num_qsa];

        for (l_idx, &(seq_id, base, rows)) in lanes.iter().enumerate() {
            let total_blocks = (base + rows).div_ceil(page);
            let w_start = base / page;
            let w_end = if rows > 0 {
                (base + rows).div_ceil(page)
            } else {
                w_start
            };
            let step_ahead_row = self
                .ssd_kv_prefetch
                .step_ahead_row_by_seq
                .get(&seq_id)
                .copied()
                .unwrap_or(0);
            for (q, total_q) in layer_total_blocks.iter_mut().enumerate().take(num_qsa) {
                let has_cold = self
                    .ssd_kv
                    .as_ref()
                    .is_some_and(|pool| pool.seq_has_cold_blocks(seq_id, q));
                if !has_cold {
                    continue;
                }
                let Some(arr) = prev_by_lane[l_idx].get_mut(q).and_then(Option::take) else {
                    continue;
                };
                let vals = arr.to_int32()?;
                let row_slice: &[i32] = if arr.ndim()? >= 2 {
                    let nrows = arr.shape_at(0)?.max(0) as usize;
                    let ncols = arr.shape_at(1)?.max(0) as usize;
                    if nrows == 0 || ncols == 0 || vals.len() < nrows * ncols {
                        continue;
                    }
                    let row_idx = step_ahead_row.min(nrows - 1);
                    &vals[row_idx * ncols..(row_idx + 1) * ncols]
                } else {
                    &vals
                };
                let Some(ssd_kv) = self.ssd_kv.as_ref() else {
                    break;
                };
                let mut filtered: Vec<u32> = Vec::with_capacity(row_slice.len());
                for &b in row_slice {
                    if b >= 0 {
                        let bu = b as usize;
                        if bu < total_blocks && ssd_kv.is_seq_block_available(seq_id, q, b as u32) {
                            filtered.push(b as u32);
                        }
                    }
                }
                filtered.sort_unstable();
                filtered.dedup();
                let mut lane_unique = filtered.len();
                for b in w_start..w_end {
                    if filtered.binary_search(&(b as u32)).is_err() {
                        lane_unique += 1;
                    }
                }
                *total_q = total_q.saturating_add(lane_unique);
                lane_layer_vecs[l_idx].push((q, filtered));
            }
        }

        // Drop any layer whose combined predicted+write footprint across all
        // lanes exceeds `hot_slots`, leaving that layer to on-demand faulting.
        for lane_reqs in &mut lane_layer_vecs {
            lane_reqs.retain(|(q, _)| layer_total_blocks[*q] <= hot_slots);
        }

        if lane_layer_vecs.iter().all(Vec::is_empty) {
            return Ok(());
        }

        let lane_slices: Vec<Vec<(usize, &[u32])>> = lane_layer_vecs
            .iter()
            .map(|reqs| reqs.iter().map(|(q, v)| (*q, v.as_slice())).collect())
            .collect();
        let multi_reqs: Vec<super::ssd_kv::MultiLanePrefetchReq<'_>> = lanes
            .iter()
            .zip(lane_slices.iter())
            .map(
                |(&(seq_id, base, rows), reqs)| super::ssd_kv::MultiLanePrefetchReq {
                    seq_id,
                    layer_requests: reqs.as_slice(),
                    total_logical_blocks: (base + rows).div_ceil(page),
                    write_pos_range: (rows > 0).then_some((base, rows)),
                },
            )
            .collect();
        let wave = self
            .ssd_kv
            .as_mut()
            .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?
            .begin_async_prefetch_wave_multi(&multi_reqs)?;
        if let Some(wave) = wave {
            self.ssd_kv_prefetch.active_wave_lanes = lanes.len().max(1);
            self.ssd_kv_prefetch.wave = Some(wave);
        }
        Ok(())
    }

    /// Launch the step-ahead multi-layer SSD prefetch wave right before
    /// `DFlash2` draft proposal so NVMe reads overlap with the draft forward.
    pub(super) fn maybe_begin_ssd_kv_step_ahead_before_propose(
        &mut self,
        max_verify_rows: usize,
    ) -> Result<()> {
        let seq_id = self.active_ssd_seq_id();
        if self.ssd_kv_lookahead_enabled()
            || !self.ssd_kv_prefetch_enabled()
            || self.ssd_kv_prefetch.wave.is_some()
            || !self
                .ssd_kv_prefetch
                .step_ahead_by_seq
                .get(&seq_id)
                .is_some_and(|ids| ids.iter().any(Option::is_some))
        {
            return Ok(());
        }
        let base = self.history.len();
        let min_headroom = max_verify_rows.div_ceil(super::ssd_kv::SSD_KV_PAGE_TOKENS) + 1;
        self.begin_ssd_kv_step_ahead_wave(base, None, min_headroom)
    }

    /// Initialize in-pass SSD KV prefetch state right before Layer 0 of an AR
    /// decode or DFlash2 linear verify pass.
    pub(super) fn begin_ssd_kv_prefetch_pass(&mut self, base: usize, rows: usize) -> Result<()> {
        if self.ssd_kv_lookahead_enabled() {
            self.abort_ssd_kv_prefetch();
            if let Some(ssd_kv) = self.ssd_kv.as_mut()
                && ssd_kv.any_layer_gpu_busy()
            {
                let _ = ssd_kv.confirm_submitted_gpu_completed_checked(
                    "qwen4::ssd_kv::lookahead_pass_quiesce",
                )?;
            }
            return Ok(());
        }
        let enabled = self.ssd_kv_prefetch_enabled();
        if enabled
            && !self.ssd_kv_prefetch.wave_is_lookahead
            && self.ssd_kv_prefetch.active_wave_lanes == 1
            && self
                .ssd_kv_prefetch
                .wave
                .as_ref()
                .is_some_and(|w| w.base() == base)
        {
            // Keep the matching wave launched before `dspark_propose`.
            self.ssd_kv_prefetch.layer_ready = None;
            self.ssd_kv_prefetch.lookahead_landed_for_layer = None;
            return Ok(());
        }
        self.abort_ssd_kv_prefetch();
        if enabled {
            let min_headroom = rows.div_ceil(super::ssd_kv::SSD_KV_PAGE_TOKENS) + 1;
            self.begin_ssd_kv_step_ahead_wave(base, Some((base, rows)), min_headroom)?;
        }
        Ok(())
    }

    /// Called right before entering transformer layer `i`: if `i` is a QSA layer
    /// (`q = pool_layer(i)`), join any pending wave layer for `q` and arm
    /// `layer_ready = Some(q)` (plus `lookahead_landed_for_layer = Some(q)` when
    /// an `L - 3` lookahead wave landed).
    pub(super) fn finish_ssd_kv_prefetch_for_layer(&mut self, i: usize) -> Result<()> {
        if self.config.linear(i) || !self.ssd_kv_prefetch_enabled() {
            return Ok(());
        }
        let q = self.pool_layer(i) as usize;
        let topk = self
            .config
            .indexer_budget
            .checked_div(self.config.indexer_compress_ratio)
            .unwrap_or(0);
        self.ssd_kv_prefetch.layer_ready = None;
        self.ssd_kv_prefetch.lookahead_landed_for_layer = None;
        if let Some(mut wave) = self.ssd_kv_prefetch.wave.take() {
            let is_lookahead = self.ssd_kv_prefetch.wave_is_lookahead;
            let res = self
                .ssd_kv
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?
                .finish_async_prefetch_wave_layer(&mut wave, q);
            match res {
                Ok(Some(cold_blocks_read)) => {
                    let batch_rows = self.ssd_kv_prefetch.active_wave_lanes.max(1);
                    if is_lookahead {
                        self.ssd_kv_prefetch.wave_is_lookahead = false;
                        self.ssd_kv_prefetch.active_wave_lanes = 1;
                        if let Some(ssd_kv) = self.ssd_kv.as_mut() {
                            ssd_kv.finish_async_prefetch_wave(wave)?;
                            ssd_kv.update_layer_cache_bonus(q, cold_blocks_read, topk, batch_rows);
                            ssd_kv.record_lookahead_hit();
                        }
                        self.ssd_kv_prefetch.layer_ready = Some(q);
                        self.ssd_kv_prefetch.lookahead_landed_for_layer = Some(q);
                    } else {
                        if let Some(ssd_kv) = self.ssd_kv.as_mut() {
                            ssd_kv.update_layer_cache_bonus(q, cold_blocks_read, topk, batch_rows);
                        }
                        self.ssd_kv_prefetch.wave = Some(wave);
                        self.ssd_kv_prefetch.layer_ready = Some(q);
                    }
                }
                Ok(None) => {
                    if is_lookahead {
                        self.ssd_kv_prefetch.wave_is_lookahead = false;
                        self.ssd_kv_prefetch.active_wave_lanes = 1;
                        if let Some(ssd_kv) = self.ssd_kv.as_mut() {
                            ssd_kv.finish_async_prefetch_wave(wave)?;
                        }
                    } else {
                        self.ssd_kv_prefetch.wave = Some(wave);
                    }
                }
                Err(err) => {
                    self.ssd_kv_prefetch.wave_is_lookahead = false;
                    self.ssd_kv_prefetch.active_wave_lanes = 1;
                    if let Some(ssd_kv) = self.ssd_kv.as_mut() {
                        ssd_kv.abort_async_prefetch_wave(wave);
                    }
                    return Err(err);
                }
            }
        }
        Ok(())
    }

    /// True when the next layer (`cur_layer + 1`) is a QSA layer with an active
    /// wave prefetch whose NVMe I/O is not yet complete, so `cur_layer` should
    /// be submitted to Metal first to avoid GPU starvation during the wait.
    pub(super) fn ssd_kv_prefetch_pre_wait_submit_due(&self, cur_layer: usize) -> bool {
        let next_layer = cur_layer + 1;
        if next_layer >= self.config.num_hidden_layers || self.config.linear(next_layer) {
            return false;
        }
        let next_q = self.pool_layer(next_layer) as usize;
        self.ssd_kv_prefetch
            .wave
            .as_ref()
            .is_some_and(|w| w.has_pending_layer(next_q) && !w.is_layer_io_done(next_q))
    }

    /// Clean up in-pass transient prefetch fields on normal pass completion,
    /// closing any active wave cleanly (`busy_workers == 0`) before returning.
    pub(super) fn finish_ssd_kv_prefetch_pass(&mut self, reset_row: bool) -> Result<()> {
        let seq_id = self.active_ssd_seq_id();
        self.finish_ssd_kv_prefetch_pass_lanes(&[seq_id], reset_row)
    }

    /// Multi-lane variant of [`Self::finish_ssd_kv_prefetch_pass`].
    pub(super) fn finish_ssd_kv_prefetch_pass_lanes(
        &mut self,
        seq_ids: &[u32],
        reset_row: bool,
    ) -> Result<()> {
        let wave_res = if let Some(wave) = self.ssd_kv_prefetch.wave.take() {
            if let Some(ssd_kv) = self.ssd_kv.as_mut() {
                ssd_kv.finish_async_prefetch_wave(wave)
            } else {
                Ok(())
            }
        } else {
            Ok(())
        };
        self.abort_ssd_kv_prefetch();
        if reset_row {
            for &seq_id in seq_ids {
                self.ssd_kv_prefetch.step_ahead_row_by_seq.insert(seq_id, 0);
            }
        }
        wave_res
    }

    /// Solo autoregressive decode attention backed by [`super::ssd_kv::SsdKvPool`].
    #[allow(clippy::too_many_arguments)]
    fn ssd_kv_attention_single(
        &mut self,
        x: &MxArray,
        i: usize,
        layer: u32,
        cache: &mut LayerCache,
        projections: &AttentionProjections,
        pos: usize,
        project_output: bool,
    ) -> Result<MxArray> {
        if super::cuda_qwen4_fast_enabled() {
            return self.cuda_ssd_kv_attention_single(
                x,
                i,
                layer,
                cache,
                projections,
                pos,
                project_output,
            );
        }
        let c = self.config.clone();
        let layer_idx = layer as usize;
        let seq_id = self.active_ssd_seq_id();
        let page_size = super::ssd_kv::SSD_KV_PAGE_TOKENS;
        let ratio = c.indexer_compress_ratio;

        let prepared = self
            .ssd_kv
            .as_mut()
            .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?
            .prepare_write_single_seq(layer_idx, seq_id, pos)?;
        let abs_slot = prepared.slot;
        let slot_mapping = MxArray::from_int32(&[abs_slot], &[1])?;
        let (p3, media) = self.single_rope_pos(pos);
        let q = self
            .metal_qsa_qkv_prep_store_indexed(
                i,
                layer,
                &projections.qg,
                &projections.k,
                &projections.v,
                &slot_mapping,
                &[p3],
                media,
                None,
            )?
            .ok_or_else(|| {
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.unpin_layer(layer_idx);
                }
                Error::from_reason(
                    "Qwen4 SSD KV decode: Metal sparse_qsa_qkv_prep_store_indexed unavailable",
                )
            })?;

        let ih = c.indexer_n_heads as i64;
        let id = c.indexer_head_dim as i64;
        let (iq, ik) = (&projections.iq, &projections.ik);
        cache.index_tail.push(ik.reshape(&[1, id])?);
        if cache.index_tail.len() == ratio {
            self.compress_index_tail_block(i, cache, pos + 1 - ratio, x.dtype()?)?;
        }
        let topk = c.indexer_budget / ratio;
        let nb = cache.index_block_count()?;
        let total_blocks = (pos + 1).div_ceil(page_size);
        let has_cold = self
            .ssd_kv
            .as_ref()
            .is_some_and(|pool| pool.seq_has_cold_blocks(seq_id, layer_idx));
        let prefetch_enabled = self.ssd_kv_prefetch_enabled();
        let lookahead_active = self.ssd_kv_lookahead_enabled();
        let layer_ready = self.ssd_kv_prefetch.layer_ready == Some(layer_idx);
        let lookahead_landed = self.ssd_kv_prefetch.lookahead_landed_for_layer == Some(layer_idx);

        let zero_sync_sel: Option<MxArray> = if has_cold
            && nb > topk
            && prefetch_enabled
            && layer_ready
            && iq.dtype()? == DType::BFloat16
            && let Some(iq_rot) =
                self.metal_block_indexer_q_prep_explicit(i, iq, &[p3], media, None, None)?
        {
            let (plane, idx_bt, res_bits, residency_bonus) = {
                let ssd_kv = self
                    .ssd_kv
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
                let solo_primary = ssd_kv.is_solo_identity_primary(seq_id);
                let idx_bt = if solo_primary {
                    ssd_kv.index_block_table().clone()
                } else {
                    ssd_kv.seq_index_block_table_array(seq_id)?
                };
                let res_bits = if solo_primary {
                    ssd_kv.resident_bits_array(layer_idx)?
                } else {
                    ssd_kv
                        .build_lanes_resident_bits(layer_idx, &[seq_id])?
                        .reshape(&[-1])?
                };
                (
                    ssd_kv.index_pool_array(layer_idx)?,
                    idx_bt,
                    res_bits,
                    ssd_kv.layer_cache_bonus(layer_idx),
                )
            };
            let (r2l, nb_arr) = {
                let mut scalars = self.solo_metal_qsa_scalars.borrow_mut();
                (scalars.zero_1d()?, scalars.nb(nb as i32)?)
            };
            if lookahead_landed {
                let sel_res =
                    match crate::kernels::qwen4::metal::paged_indexer_select_resident_only(
                        &iq_rot, &plane, &idx_bt, &r2l, &nb_arr, &res_bits, topk, nb,
                    )? {
                        Some(sel) => {
                            if let Some(ssd_kv) = self.ssd_kv.as_mut() {
                                ssd_kv.record_score_resident_call();
                            }
                            Some(sel)
                        }
                        None => crate::kernels::qwen4::metal::paged_indexer_select_dual(
                            &iq_rot, &plane, &idx_bt, &r2l, &nb_arr, &res_bits, topk, nb,
                        )?
                        .map(|(sel_res, _)| sel_res),
                    };
                if sel_res.is_some() {
                    self.set_prev_iq_rot_for(seq_id, layer_idx, pos, iq_rot);
                }
                sel_res
            } else {
                let dual = match crate::kernels::qwen4::metal::paged_indexer_select_dual_with_bonus(
                    &iq_rot,
                    &plane,
                    &idx_bt,
                    &r2l,
                    &nb_arr,
                    &res_bits,
                    topk,
                    nb,
                    residency_bonus,
                )? {
                    Some(pair) => Some(pair),
                    None if residency_bonus > 0.0 => {
                        crate::kernels::qwen4::metal::paged_indexer_select_dual(
                            &iq_rot, &plane, &idx_bt, &r2l, &nb_arr, &res_bits, topk, nb,
                        )?
                    }
                    None => None,
                };
                if let Some((sel_res, sel_next)) = dual {
                    self.set_step_ahead_ids(layer_idx, sel_next);
                    Some(sel_res)
                } else {
                    None
                }
            }
        } else {
            None
        };

        let (selected_blocks, bt, bt_logical_cols, kp, vp, ks, vs) = if let Some(sel_res) =
            zero_sync_sel
        {
            // Zero GPU sync, zero SSD reads at Layer L: `kv_pool_arrays` returns
            // `current_kv_views` committed by `metal_qsa_qkv_prep_store_indexed`
            // (which already built fresh views after `finish_async_prefetch_wave_layer`),
            // preserving the exact MLX write-before-read dataflow edge.
            let ssd_kv = self
                .ssd_kv
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
            let (bt, bt_logical_cols) = ssd_kv.lanes_kv_block_table_shared(layer_idx, &[seq_id])?;
            let (kp, vp, ks, vs) = ssd_kv.kv_pool_arrays(layer_idx)?;
            (
                Some(sel_res.reshape(&[topk as i64])?),
                bt,
                bt_logical_cols,
                kp,
                vp,
                ks,
                vs,
            )
        } else {
            let selected_blocks = if nb > topk {
                if let Some(indices) =
                    self.paged_indexer_select_single(i, layer, iq, pos, nb, topk)?
                {
                    Some(indices)
                } else if let Some(index_keys) = self.index_blocks(i, cache)? {
                    let iq = iq.reshape(&[ih, id])?;
                    let iq = self.qsa_norm_iq(&iq, i)?;
                    let iq = self.rope(&iq, pos)?.astype(DType::Float32)?;
                    let blocks = index_keys.astype(DType::Float32)?;
                    let scores = iq
                        .matmul(&blocks.transpose(None)?)?
                        .clip(Some(0.0), None)?
                        .sum(Some(&[0]), Some(false))?
                        .div_scalar((c.indexer_head_dim as f64).sqrt())?
                        .reshape(&[1, 1, -1])?;
                    let n = nb as i64;
                    let indices = scores
                        .argpartition(-(topk as i32), Some(-1))?
                        .slice_axis(2, n - topk as i64, n)?
                        .reshape(&[-1])?
                        .astype(DType::Int32)?
                        .sort(Some(0))?;
                    Some(indices)
                } else {
                    None
                }
            } else {
                None
            };

            let (bt, bt_logical_cols, kp, vp, ks, vs) = if !has_cold {
                let ssd_kv = self
                    .ssd_kv
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
                let (bt, logical_cols) =
                    ssd_kv.lanes_kv_block_table_shared(layer_idx, &[seq_id])?;
                let (kp, vp, ks, vs) = ssd_kv.kv_pool_arrays(layer_idx)?;
                (bt, logical_cols, kp, vp, ks, vs)
            } else {
                let ssd_kv = self
                    .ssd_kv
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
                let needed: Vec<u32> = if let Some(ref sel) = selected_blocks {
                    ssd_kv.eval_with_layer_sync(layer_idx, &[sel])?;
                    let sel_vals = sel.to_int32()?;
                    let mut blocks = Vec::with_capacity(sel_vals.len() + 1);
                    for &b in sel_vals.iter() {
                        if b >= 0 && (b as usize) < total_blocks {
                            blocks.push(b as u32);
                        }
                    }
                    blocks.push((pos / page_size) as u32);
                    blocks
                } else {
                    ssd_kv.sync_layer_before_cpu_touch(layer_idx)?;
                    (0..total_blocks as u32).collect()
                };
                let _ = ssd_kv.ensure_blocks_resident_batch(layer_idx, &[(seq_id, &needed)])?;
                let (bt, logical_cols) =
                    ssd_kv.lanes_kv_block_table_shared(layer_idx, &[seq_id])?;
                let (kp, vp, ks, vs) = ssd_kv.fresh_kv_pool_arrays(layer_idx)?;
                (bt, logical_cols, kp, vp, ks, vs)
            };

            if lookahead_active {
                if nb > topk
                    && iq.dtype()? == DType::BFloat16
                    && let Some(iq_rot) =
                        self.metal_block_indexer_q_prep_explicit(i, iq, &[p3], media, None, None)?
                {
                    self.set_prev_iq_rot_for(seq_id, layer_idx, pos, iq_rot);
                }
            } else if prefetch_enabled
                && has_cold
                && nb > topk
                && let Some(ref sel) = selected_blocks
            {
                self.set_step_ahead_ids(layer_idx, sel.reshape(&[1, topk as i64])?);
            }

            (selected_blocks, bt, bt_logical_cols, kp, vp, ks, vs)
        };

        let (r2l, qends, sel_2d, dense) = {
            let mut scalars = self.solo_metal_qsa_scalars.borrow_mut();
            let r2l = scalars.zero_1d()?;
            let qends = scalars.qends((pos + 1) as i32)?;
            let (sel_2d, dense) = match selected_blocks.as_ref() {
                Some(ids) => {
                    let k = ids.size()? as i64;
                    (
                        ids.reshape(&[1, k])?.astype(DType::Int32)?,
                        scalars.zero_1d()?,
                    )
                }
                None => (scalars.zero_1x1()?, scalars.one_1d()?),
            };
            (r2l, qends, sel_2d, dense)
        };
        let scale = (c.head_dim as f32).powf(-0.5);
        let out = if let Some(gated) =
            crate::kernels::qwen4::metal::paged_qsa_attention_gated_batch_with_logical_pages(
                &q,
                &kp,
                &vp,
                &ks,
                &vs,
                &bt,
                &r2l,
                &qends,
                &sel_2d,
                &dense,
                scale,
                page_size,
                ratio,
                &projections.qg,
                crate::kernels::qwen4::metal::PAGED_QSA_GATE_INTERLEAVED_QG,
                bt_logical_cols,
            )? {
            gated
        } else if let Some(attn) =
            crate::kernels::qwen4::metal::paged_qsa_attention_batch_with_logical_pages(
                &q,
                &kp,
                &vp,
                &ks,
                &vs,
                &bt,
                &r2l,
                &qends,
                &sel_2d,
                &dense,
                scale,
                page_size,
                ratio,
                bt_logical_cols,
            )?
        {
            let qg = projections.qg.reshape(&[
                1,
                1,
                c.num_attention_heads as i64,
                2 * c.head_dim as i64,
            ])?;
            math::attention_output(&attn, &qg)?
        } else {
            if let Some(ssd_kv) = &mut self.ssd_kv {
                ssd_kv.unpin_layer(layer_idx);
            }
            return Err(Error::from_reason(
                "Qwen4 SSD KV decode: Metal paged_qsa_attention_batch unavailable",
            ));
        };
        if let Some(ssd_kv) = &mut self.ssd_kv {
            ssd_kv.record_kv_reader(layer_idx, &out);
            ssd_kv.unpin_layer(layer_idx);
        }
        if project_output {
            self.qsa_out_proj(&out, i)
        } else {
            Ok(out)
        }
    }

    fn single_rope_pos(&self, pos: usize) -> ([i64; 3], bool) {
        let media = !self.in_mtp() && self.has_media_rope();
        let p3 = if media {
            self.positions
                .get(pos)
                .copied()
                .unwrap_or([pos as i64 + self.rope_delta; 3])
        } else {
            [pos as i64; 3]
        };
        (p3, media)
    }

    pub(super) fn compress_index_tail_block(
        &mut self,
        i: usize,
        cache: &mut LayerCache,
        block_start_pos: usize,
        dtype: DType,
    ) -> Result<()> {
        let ratio = self.config.indexer_compress_ratio;
        let tail_cat = MxArray::concatenate_many(cache.index_tail.iter().collect(), Some(0))?;
        let (p3, media) = self.single_rope_pos(block_start_pos);
        let block = if let Some(fused) =
            self.cuda_compress_index_blocks(&tail_cat, i, block_start_pos)?
        {
            fused
        } else if let Some(fused) =
            self.metal_block_indexer_k_pool_explicit(i, &tail_cat, None, 1, ratio, &[p3], media)?
        {
            fused
        } else {
            let raw = tail_cat
                .astype(DType::Float32)?
                .mean(Some(&[0]), Some(true))?
                .astype(dtype)?;
            let raw = self.qsa_norm_ik(&raw, i)?;
            self.rope(&raw, block_start_pos)?
        };
        let keys = self.append_index_blocks(i, cache, block)?;
        self.submit_state(&[&keys], "qwen4::decoder::block")?;
        cache.index_tail.clear();
        Ok(())
    }

    /// Solo paged indexer top-k selection using Metal AOT `paged_indexer_select`:
    /// reads directly from `adapter.index_pool_array(layer)` in BF16 (zero
    /// `index_rows().take()`, zero `.astype(F32)`, zero MLX `argpartition`+`sort`).
    /// Returns `Ok(Some(indices))` (`[topk]` Int32 ascending) on hit, `Ok(None)` to fallback.
    fn paged_indexer_select_single(
        &mut self,
        i: usize,
        layer: u32,
        iq_row: &MxArray,
        pos: usize,
        nb: usize,
        topk: usize,
    ) -> Result<Option<MxArray>> {
        let indexer_n_heads = self.config.indexer_n_heads;
        let indexer_head_dim = self.config.indexer_head_dim;
        if !self.has_kv_pool()
            || super::cuda_qwen4_fast_enabled()
            || !crate::engine::persistence::compiled_forward_backend_available()
            || iq_row.dtype()? != DType::BFloat16
            || indexer_n_heads != 4
            || indexer_head_dim != 128
            || nb == 0
        {
            return Ok(None);
        }
        let (plane, bt) = if let Some(adapter) = self.paged.as_ref() {
            let Ok(plane) = adapter.index_pool_array(layer) else {
                return Ok(None);
            };
            let Some(table) = adapter.block_table() else {
                return Ok(None);
            };
            let page_size = adapter.block_size() as usize;
            let bt =
                self.gather_block_cache
                    .borrow_mut()
                    .get_or_build_row(table, page_size, pos + 1)?;
            (plane, bt)
        } else if self.ssd_kv.is_some() {
            let seq_id = self.active_ssd_seq_id();
            let ssd_kv = self
                .ssd_kv
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
            let plane = ssd_kv.index_pool_array(layer as usize)?;
            let bt = if ssd_kv.is_solo_identity_primary(seq_id) {
                ssd_kv.index_block_table().clone()
            } else {
                ssd_kv.seq_index_block_table_array(seq_id)?
            };
            (plane, bt)
        } else {
            return Ok(None);
        };
        let (p3, media) = self.single_rope_pos(pos);
        let iq_rot = if let Some(q_prep) =
            self.metal_block_indexer_q_prep_explicit(i, iq_row, &[p3], media, None, None)?
        {
            q_prep
        } else {
            let iq_2d = iq_row.reshape(&[4, 128])?;
            let iq_norm = self.qsa_norm_iq(&iq_2d, i)?;
            self.rope(&iq_norm, pos)?.reshape(&[1, 4, 128])?
        };
        let (r2l, nb_arr) = {
            let mut scalars = self.solo_metal_qsa_scalars.borrow_mut();
            (scalars.zero_1d()?, scalars.nb(nb as i32)?)
        };
        let Some(sel) = crate::kernels::qwen4::metal::paged_indexer_select(
            &iq_rot, &plane, &bt, &r2l, &nb_arr, topk, nb,
        )?
        else {
            return Ok(None);
        };
        Ok(Some(sel.reshape(&[topk as i64])?))
    }

    /// Metal AOT `fused_router`: computes `[1, M, K] @ gate_w^T -> softmax -> topk`
    /// AND `x @ shared_w^T` (pre-sigmoid logit) in ONE kernel dispatch for `M in 1..=32`.
    fn metal_fused_router(
        &self,
        x: &MxArray,
        i: usize,
    ) -> Result<Option<(MxArray, MxArray, MxArray)>> {
        let c = &self.config;
        if !self.gguf()
            || (self.in_mtp() && self.inline_mtp_active != Some(i))
            || super::cuda_qwen4_fast_enabled()
            || !crate::engine::persistence::compiled_forward_backend_available()
            || x.dtype()? != DType::BFloat16
            || !matches!(c.num_experts, 256 | 512)
            || !(1..=16).contains(&c.num_experts_per_tok)
        {
            return Ok(None);
        }
        let rows = x.shape_at(1)?;
        if !(1..=32).contains(&rows) {
            return Ok(None);
        }
        let (gate_key, shared_key): (std::borrow::Cow<'_, str>, std::borrow::Cow<'_, str>) =
            if let Some(moe) = self.layer_keys_for(i).map(|k| &k.moe) {
                (
                    std::borrow::Cow::Borrowed(&moe.router_gate),
                    std::borrow::Cow::Borrowed(&moe.shared_gate),
                )
            } else {
                (
                    std::borrow::Cow::Owned(format!("blk.{i}.ffn_gate_inp.weight")),
                    std::borrow::Cow::Owned(format!("blk.{i}.ffn_gate_inp_shexp.weight")),
                )
            };
        let (Some(gate_w), Some(shared_w)) = (
            self.weights.bf16_weight_if_resident(&gate_key)?,
            self.weights.bf16_dense_if_resident(&shared_key)?,
        ) else {
            return Ok(None);
        };
        crate::kernels::qwen4::metal::fused_router(x, gate_w, shared_w, c.num_experts_per_tok)
    }

    fn moe(&mut self, x: &MxArray, i: usize) -> Result<MxArray> {
        let num_experts = self.config.num_experts;
        let num_experts_per_tok = self.config.num_experts_per_tok;
        let (selected, scores, fused_shared_gate, router_logits) = if let Some((ids, sc, sg)) =
            self.metal_fused_router(x, i)?
        {
            (ids, sc, Some(sg), None)
        } else {
            let logits = if let Some(key) = self
                .layer_keys_for(i)
                .map(|k| Arc::clone(&k.moe.router_gate))
            {
                self.linear_by_key(x, &key)?
            } else {
                self.linear(
                    x,
                    &format!("layers.{i}.mlp.gate.weight"),
                    &format!("blk.{i}.ffn_gate_inp.weight"),
                )?
            };
            let (selected, scores) =
                if let Some(routes) = math::singleton_routes(&logits, num_experts_per_tok)? {
                    routes
                } else {
                    let probs = Activations::softmax_precise(&logits, Some(-1))?;
                    let ne = num_experts as i64;
                    let top = num_experts_per_tok as i64;
                    let selected =
                        probs
                            .argpartition(-(top as i32), Some(-1))?
                            .slice_axis(2, ne - top, ne)?;
                    let scores = probs.take_along_axis(&selected, -1)?;
                    let scores = scores.div(&scores.sum(Some(&[-1]), Some(true))?)?;
                    (selected, scores)
                };
            (selected, scores, None, Some(logits))
        };
        if self.in_mtp() {
            if let Some(block) = self.inline_mtp_active
                && block == i
                && let Some(out) = self.mtp_fused_routed_shared_experts(
                    x,
                    &selected,
                    &scores,
                    block,
                    fused_shared_gate.as_ref(),
                )?
            {
                return Ok(out);
            }
            let sum = if let Some(sum) = self.mtp_resident_experts(x, &selected, &scores)? {
                sum
            } else {
                let ids = self.read_routes(&selected)?;
                let p = format!("layers.{i}.mlp");
                let g = format!("blk.{i}");
                self.per_expert_moe_fallback(x, &ids, &scores, &p, &g)?
            };
            let (shared, gate) =
                self.shared_expert_parts_with_gate(x, i, fused_shared_gate.as_ref())?;
            return sum
                .astype(x.dtype()?)?
                .add(&math::sigmoid_mul(&gate, &shared)?);
        }
        if let Some(out) = self.tentative_shared_experts_with_gate(
            x,
            &selected,
            &scores,
            i,
            fused_shared_gate.as_ref(),
        )? {
            return Ok(out);
        }
        if self.device_routes.is_off()
            && let Some(out) =
                self.cuda_fused_moe(x, &selected, &scores, router_logits.as_ref(), i)?
        {
            return Ok(out);
        }
        let device = self.tentative_experts(x, &selected, &scores, i)?;
        let resident = if device.is_some() {
            device
        } else {
            self.resident_experts(x, &selected, &scores, i)?
        };
        let ids = if resident.is_none() {
            self.read_routes(&selected)?
        } else {
            Vec::new()
        };
        let sum = if let Some(sum) = resident {
            sum
        } else if let Some(sum) = self.selected_experts(x, &ids, &scores, i)? {
            sum
        } else {
            let p = format!("layers.{i}.mlp");
            let g = format!("blk.{i}");
            self.per_expert_moe_fallback(x, &ids, &scores, &p, &g)?
        };
        let (shared, gate) =
            self.shared_expert_parts_with_gate(x, i, fused_shared_gate.as_ref())?;
        sum.astype(x.dtype()?)?
            .add(&math::sigmoid_mul(&gate, &shared)?)
    }

    fn per_expert_moe_fallback(
        &mut self,
        x: &MxArray,
        ids: &[u32],
        scores: &MxArray,
        p: &str,
        g: &str,
    ) -> Result<MxArray> {
        let m = self.config.moe_intermediate_size;
        let hidden_size = self.config.hidden_size;
        let mut weighted = Vec::new();
        for (j, &e) in ids.iter().enumerate() {
            let e = e as usize;
            self.check_cancelled()?;
            let (gate, up) = if self.gguf() {
                (
                    self.weights
                        .read(&format!("{g}.ffn_gate_exps.weight"), e * m, m)?
                        .linear(x)?,
                    self.weights
                        .read(&format!("{g}.ffn_up_exps.weight"), e * m, m)?
                        .linear(x)?,
                )
            } else {
                let key = self.key(&format!("{p}.experts.gate_up_proj"), "");
                let both = self.weights.read(&key, e * 2 * m, 2 * m)?.linear(x)?;
                (
                    both.slice_axis(2, 0, m as i64)?,
                    both.slice_axis(2, m as i64, 2 * m as i64)?,
                )
            };
            let h = math::swiglu(&gate, &up)?;
            let key = self.key(
                &format!("{p}.experts.down_proj"),
                &format!("{g}.ffn_down_exps.weight"),
            );
            let out = self
                .weights
                .read(&key, e * hidden_size, hidden_size)?
                .linear(&h)?;
            let value = out.mul(&scores.slice_axis(2, j as i64, j as i64 + 1)?)?;
            MxArray::eval_arrays_with_context(&[&value], "qwen4::decoder::value")?;
            weighted.push(value);
        }
        MxArray::concatenate_many(weighted.iter().collect(), Some(1))?.sum(Some(&[1]), Some(true))
    }
    /// A layer's routes on the host: the pass waits here for the GPU.
    fn read_routes(&mut self, selected: &MxArray) -> Result<Vec<u32>> {
        #[cfg(any(test, feature = "test-hooks"))]
        {
            self.route_readbacks += 1;
        }
        Ok(selected.to_uint32()?.to_vec())
    }

    /// `moe` over a `[1, R, H]` verify window: full direct banks keep all
    /// routes on the device; partial banks use one routing readback, then the
    /// row-batched slot kernels. Without those kernels rows run singly.
    fn moe_rows(&mut self, x: &MxArray, i: usize) -> Result<MxArray> {
        let rows = x.shape_at(1)?;
        if rows == 1 {
            return self.moe(x, i);
        }
        let main = self.gguf();
        let num_experts = self.config.num_experts;
        let num_experts_per_tok = self.config.num_experts_per_tok;
        let has_nvfp4 = self.weights.nvfp4_bank(i).is_some();
        if main || (super::cuda_qwen4_fast_enabled() && has_nvfp4 && (2..=32).contains(&rows)) {
            let fused_routes = if main {
                self.metal_fused_router(x, i)?
            } else {
                None
            };
            let routes_and_gate = if let Some((selected, scores, shared_gate)) = fused_routes {
                Some((selected, scores, Some(shared_gate)))
            } else {
                let logits = if let Some(key) = self
                    .layer_keys_for(i)
                    .map(|k| Arc::clone(&k.moe.router_gate))
                {
                    self.linear_rows_by_key(x, &key)?
                } else {
                    self.linear_rows(
                        x,
                        &format!("layers.{i}.mlp.gate.weight"),
                        &format!("blk.{i}.ffn_gate_inp.weight"),
                    )?
                };
                if super::cuda_qwen4_fast_enabled() && (2..=32).contains(&rows) {
                    let (selected, scores) =
                        if let Some(routes) =
                            crate::kernels::qwen4::router_topk_cuda(&logits, num_experts_per_tok)?
                        {
                            routes
                        } else {
                            let probs = Activations::softmax_precise(&logits, Some(-1))?;
                            let ne = num_experts as i64;
                            let top = num_experts_per_tok as i64;
                            let selected = probs
                                .argpartition(-(top as i32), Some(-1))?
                                .slice_axis(2, ne - top, ne)?;
                            let scores = probs.take_along_axis(&selected, -1)?;
                            let scores = scores.div(&scores.sum(Some(&[-1]), Some(true))?)?;
                            (selected, scores)
                        };
                    if let Some(out) =
                        self.cuda_fused_moe(x, &selected, &scores, Some(&logits), i)?
                    {
                        return Ok(out);
                    }
                }
                if main {
                    math::rows::singleton_routes(&logits, num_experts_per_tok)?
                        .map(|(selected, scores)| (selected, scores, None))
                } else {
                    None
                }
            };
            if let Some((selected, scores, fused_shared_gate)) = routes_and_gate {
                if let Some(out) = self.tentative_shared_expert_rows_with_gate(
                    x,
                    &selected,
                    &scores,
                    i,
                    fused_shared_gate.as_ref(),
                )? {
                    return Ok(out);
                }
                let mut sum = self.resident_experts(x, &selected, &scores, i)?;
                if sum.is_none() {
                    let ids = self.read_routes(&selected)?;
                    if let Some(out) = self.slotted_shared_experts_with_gate(
                        x,
                        &ids,
                        &scores,
                        i,
                        fused_shared_gate.as_ref(),
                    )? {
                        return Ok(out);
                    }
                    sum = self.selected_experts(x, &ids, &scores, i)?;
                }
                if let Some(sum) = sum {
                    let (shared, gate) =
                        self.shared_expert_parts_with_gate(x, i, fused_shared_gate.as_ref())?;
                    return sum
                        .astype(x.dtype()?)?
                        .add(&math::sigmoid_mul(&gate, &shared)?);
                }
            }
        }
        let parts = (0..rows)
            .map(|j| self.moe(&x.slice_axis(1, j, j + 1)?, i))
            .collect::<Result<Vec<_>>>()?;
        MxArray::concatenate_many(parts.iter().collect(), Some(1))
    }

    /// The routed and shared experts of the verify rows in one kernel over
    /// the host-checked slots: the device-route decode kernel with the
    /// routes already known.
    fn slotted_shared_experts_with_gate(
        &mut self,
        x: &MxArray,
        ids: &[u32],
        scores: &MxArray,
        i: usize,
        precomputed_shared_gate: Option<&MxArray>,
    ) -> Result<Option<MxArray>> {
        let num_experts = self.config.num_experts;
        let num_experts_per_tok = self.config.num_experts_per_tok;
        let hidden_size = self.config.hidden_size;
        let moe_intermediate_size = self.config.moe_intermediate_size;
        if !(1..=16).contains(&num_experts_per_tok)
            || hidden_size == 0
            || !hidden_size.is_multiple_of(256)
            || moe_intermediate_size == 0
            || !moe_intermediate_size.is_multiple_of(32)
            || x.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        let shared = if self.gguf()
            && let Some(moe) = self.layer_keys_for(i).map(|k| &k.moe)
        {
            [
                self.weights.resident_bank(&moe.shared_shexp[0]),
                self.weights.resident_bank(&moe.shared_shexp[1]),
                self.weights.resident_bank(&moe.shared_shexp[2]),
            ]
        } else {
            ["gate", "up", "down"].map(|part| {
                self.weights
                    .resident_bank(&format!("blk.{i}.ffn_{part}_shexp.weight"))
            })
        };
        let [Some(gate), Some(up), Some(down)] = shared else {
            return Ok(None);
        };
        let shared = [gate, up, down];
        let Some((banks, slots, _)) =
            self.weights
                .expert_slots(i, num_experts, num_experts_per_tok, ids)?
        else {
            return Ok(None);
        };
        let shared_gate_owned;
        let shared_gate = match precomputed_shared_gate {
            Some(g) => g,
            None => {
                shared_gate_owned = if let Some(key) = self
                    .layer_keys_for(i)
                    .map(|k| Arc::clone(&k.moe.shared_gate))
                {
                    self.linear_rows_by_key(x, &key)?
                } else {
                    self.linear_rows(
                        x,
                        &format!("layers.{i}.mlp.shared_expert_gate.weight"),
                        &format!("blk.{i}.ffn_gate_inp_shexp.weight"),
                    )?
                };
                &shared_gate_owned
            }
        };
        let slots = MxArray::from_uint32(&slots, &[slots.len() as i64])?;
        let Some(out) =
            math::rows::routed_shared_experts(x, &slots, scores, &banks, &shared, shared_gate)?
        else {
            return Ok(None);
        };
        self.weights.finish_expert_slots(i, &out)?;
        Ok(Some(out))
    }

    /// Paged QSA verify path for `rows >= 2`: runs norm + RoPE once across all
    /// `rows`, writes all `rows` of K/V into pages in ONE `paged::write_rows`
    /// call (12 writes/verify instead of 48, avoiding `WriteSlotMappingCache`
    /// thrashing), then runs causal per-row indexer + cached `gather_window` +
    /// SDPA so every row `j` sees the exact same int8 page rows as 1-row decode.
    #[allow(clippy::too_many_arguments)]
    fn verify_qsa_rows(
        &mut self,
        mixed: &MxArray,
        tokens: &[u32],
        i: usize,
        cache: &mut LayerCache,
        projections: &AttentionProjections,
        saved: &mut [LayerCache],
        allow_batch_kernel: bool,
    ) -> Result<MxArray> {
        let base = self.history.len();
        let rows = tokens.len();
        let row = |a: &MxArray, j: usize| a.slice_axis(1, j as i64, j as i64 + 1);
        if !self.has_kv_pool() || rows <= 1 || self.position_override.is_some() {
            let mut outputs = Vec::with_capacity(rows);
            let res: Result<()> = (|| {
                for (j, (&token, saved_j)) in tokens.iter().zip(saved.iter_mut()).enumerate() {
                    self.check_cancelled()?;
                    outputs.push(self.attention_projected(
                        &row(mixed, j)?,
                        i,
                        cache,
                        &projections.row(j)?,
                        false,
                        true,
                    )?);
                    self.history.push(token);
                    if !self.has_kv_pool() {
                        saved_j.keys = cache.keys.clone();
                        saved_j.values = cache.values.clone();
                        saved_j.flat_kv_rows = cache.flat_kv_rows;
                    }
                    saved_j.index_tail = cache.index_tail.clone();
                    saved_j.index_keys = cache.index_keys.clone();
                    saved_j.flat_index_blocks = cache.flat_index_blocks;
                    saved_j.index_blocks = cache.index_blocks;
                }
                Ok(())
            })();
            self.history.truncate(base);
            res?;
            return MxArray::concatenate_many(outputs.iter().collect(), Some(1));
        }
        if self.ssd_kv.is_some() {
            return self.ssd_kv_verify_qsa_rows(mixed, tokens, i, cache, projections, saved);
        }
        let c = self.config.clone();
        let hd = c.head_dim as i64;
        let nh = c.num_attention_heads as i64;
        let kh = c.num_key_value_heads as i64;
        let ih = c.indexer_n_heads as i64;
        let id = c.indexer_head_dim as i64;
        let dtype = mixed.dtype()?;
        if allow_batch_kernel
            && rows <= 16
            && let Some(out) =
                self.cuda_paged_verify_qsa_rows(mixed, tokens, i, cache, projections, saved)?
        {
            return Ok(out);
        }
        let layer = self.pool_layer(i);
        let fused_q_all = if !super::cuda_qwen4_fast_enabled()
            && crate::engine::persistence::compiled_forward_backend_available()
            && dtype == DType::BFloat16
            && let Some(slot_mapping) = {
                match &mut self.paged {
                    Some(adapter) => match adapter.active_seq_id() {
                        Some(seq_id) => Some(
                            adapter
                                .build_single_write_slot_mapping(
                                    seq_id,
                                    base as u32,
                                    rows as u32,
                                    self.paged_chunk_start as u32,
                                )
                                .map_err(Error::from_reason)?
                                .0,
                        ),
                        None => None,
                    },
                    None => None,
                }
            } {
            let media = !self.in_mtp() && self.has_media_rope();
            let pos_3d: Vec<[i64; 3]> = (base..base + rows)
                .map(|pos| self.single_rope_pos(pos).0)
                .collect();
            self.metal_qsa_qkv_prep_store_indexed(
                i,
                layer,
                &projections.qg,
                &projections.k,
                &projections.v,
                &slot_mapping,
                &pos_3d,
                media,
                None,
            )?
        } else {
            None
        };
        let (q_all, kv_all_opt) = if let Some(q_all) = fused_q_all {
            (q_all, None)
        } else {
            let qg_all = projections.qg.reshape(&[1, rows as i64, nh, 2 * hd])?;
            let q_all = self.qsa_norm_q(
                &qg_all
                    .slice_axis(3, 0, hd)?
                    .transpose(Some(&[0, 2, 1, 3]))?,
                i,
            )?;
            let q_all = self.rope_window(&q_all, base, rows)?;
            let k_all = self.qsa_norm_k(
                &projections
                    .k
                    .reshape(&[1, rows as i64, kh, hd])?
                    .transpose(Some(&[0, 2, 1, 3]))?,
                i,
            )?;
            let k_all = self.rope_window(&k_all, base, rows)?;
            let v_all = projections
                .v
                .reshape(&[1, rows as i64, kh, hd])?
                .transpose(Some(&[0, 2, 1, 3]))?;
            {
                let adapter = self
                    .paged
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 verify QSA lost its paged cache"))?;
                let write_shape = [rows as i64, kh, hd];
                super::paged::write_rows(
                    adapter,
                    layer,
                    &k_all
                        .transpose(Some(&[0, 2, 1, 3]))?
                        .reshape(&write_shape)?,
                    &v_all
                        .transpose(Some(&[0, 2, 1, 3]))?
                        .reshape(&write_shape)?,
                    base as u32,
                    self.paged_chunk_start as u32,
                )?;
            }
            (q_all, Some((k_all, v_all)))
        };
        let topk = c.indexer_budget / c.indexer_compress_ratio;
        let scale = (c.head_dim as f64).powf(-0.5);
        if allow_batch_kernel && self.can_use_paged_qsa_batch(dtype) {
            let pre_index_blocks = cache.index_blocks;
            let pre_index_tail = cache.index_tail.clone();
            let pre_index_keys = cache.index_keys.clone();
            let pre_flat_index_blocks = cache.flat_index_blocks;
            let batch_res: Result<Option<MxArray>> = (|| {
                let mut dense_mode = vec![1i32; rows];
                let mut query_ends = Vec::with_capacity(rows);
                let mut per_row_selected: Vec<Option<MxArray>> = (0..rows).map(|_| None).collect();
                let mut any_sparse = false;
                for (j, (&token, saved_j)) in tokens.iter().zip(saved.iter_mut()).enumerate() {
                    self.check_cancelled()?;
                    let pos = base + j;
                    query_ends.push((pos + 1) as i32);
                    let jj = j as i64;
                    let iq = projections.iq.slice_axis(1, jj, jj + 1)?;
                    let ik = projections.ik.slice_axis(1, jj, jj + 1)?;
                    cache.index_tail.push(ik.reshape(&[1, id])?);
                    if cache.index_tail.len() == c.indexer_compress_ratio {
                        self.compress_index_tail_block(
                            i,
                            cache,
                            pos + 1 - c.indexer_compress_ratio,
                            dtype,
                        )?;
                    }
                    let nb = cache.index_block_count()?;
                    if nb > topk {
                        if let Some(indices) =
                            self.paged_indexer_select_single(i, layer, &iq, pos, nb, topk)?
                        {
                            any_sparse = true;
                            dense_mode[j] = 0;
                            per_row_selected[j] = Some(indices.reshape(&[1, topk as i64])?);
                        } else if let Some(index_keys) = self.index_blocks(i, cache)? {
                            any_sparse = true;
                            dense_mode[j] = 0;
                            let iq = iq.reshape(&[ih, id])?;
                            let iq = self.qsa_norm_iq(&iq, i)?;
                            let iq = self.rope(&iq, pos)?.astype(DType::Float32)?;
                            let blocks = index_keys.astype(DType::Float32)?;
                            let scores = iq
                                .matmul(&blocks.transpose(None)?)?
                                .clip(Some(0.0), None)?
                                .sum(Some(&[0]), Some(false))?
                                .div_scalar((c.indexer_head_dim as f64).sqrt())?
                                .reshape(&[1, -1])?;
                            let n = nb as i64;
                            let indices = scores
                                .argpartition(-(topk as i32), Some(-1))?
                                .slice_axis(1, n - topk as i64, n)?
                                .astype(DType::Int32)?
                                .sort(Some(1))?;
                            per_row_selected[j] = Some(indices);
                        }
                    }
                    self.history.push(token);
                    saved_j.index_tail = cache.index_tail.clone();
                    saved_j.index_keys = cache.index_keys.clone();
                    saved_j.flat_index_blocks = cache.flat_index_blocks;
                    saved_j.index_blocks = cache.index_blocks;
                }
                self.history.truncate(base);
                let adapter = self
                    .paged
                    .as_ref()
                    .ok_or_else(|| Error::from_reason("Qwen4 verify QSA lost its paged cache"))?;
                let page_size = adapter.block_size() as usize;
                let table = adapter
                    .block_table()
                    .ok_or_else(|| Error::from_reason("Qwen4 verify QSA missing block table"))?;
                let bt = self.gather_block_cache.borrow_mut().get_or_build_row(
                    table,
                    page_size,
                    base + rows,
                )?;
                let r2l = MxArray::zeros(&[rows as i64], Some(DType::Int32))?;
                let qends = MxArray::from_int32(&query_ends, &[rows as i64])?;
                let dense = MxArray::from_int32(&dense_mode, &[rows as i64])?;
                let sel = if any_sparse {
                    let pad = MxArray::full(
                        &[1, topk as i64],
                        napi::Either::A(-1.0),
                        Some(DType::Int32),
                    )?;
                    let sel_rows: Vec<MxArray> = per_row_selected
                        .into_iter()
                        .map(|opt| opt.unwrap_or_else(|| pad.clone()))
                        .collect();
                    MxArray::concatenate_many(sel_rows.iter().collect(), Some(0))?
                } else {
                    MxArray::zeros(&[rows as i64, 1], Some(DType::Int32))?
                };
                let kp = adapter.key_pool_array(layer).map_err(Error::from_reason)?;
                let vp = adapter
                    .value_pool_array(layer)
                    .map_err(Error::from_reason)?;
                let (ks, vs) = adapter
                    .scale_pool_arrays(layer)
                    .map_err(Error::from_reason)?;
                if let Some(gated) = crate::kernels::qwen4::metal::paged_qsa_attention_gated_batch(
                    &q_all,
                    &kp,
                    &vp,
                    &ks,
                    &vs,
                    &bt,
                    &r2l,
                    &qends,
                    &sel,
                    &dense,
                    scale as f32,
                    page_size,
                    c.indexer_compress_ratio,
                    &projections.qg,
                    crate::kernels::qwen4::metal::PAGED_QSA_GATE_INTERLEAVED_QG,
                )? {
                    return Ok(Some(gated));
                }
                if let Some(attn_all) = crate::kernels::qwen4::metal::paged_qsa_attention_batch(
                    &q_all,
                    &kp,
                    &vp,
                    &ks,
                    &vs,
                    &bt,
                    &r2l,
                    &qends,
                    &sel,
                    &dense,
                    scale as f32,
                    page_size,
                    c.indexer_compress_ratio,
                )? {
                    let qg_all = projections.qg.reshape(&[1, rows as i64, nh, 2 * hd])?;
                    return math::attention_output(&attn_all, &qg_all).map(Some);
                }
                Ok(None)
            })();
            self.history.truncate(base);
            match batch_res {
                Ok(Some(out)) => return Ok(out),
                Ok(None) => {
                    cache.index_blocks = pre_index_blocks;
                    cache.index_tail = pre_index_tail;
                    cache.index_keys = pre_index_keys;
                    cache.flat_index_blocks = pre_flat_index_blocks;
                }
                Err(err) => {
                    cache.index_blocks = pre_index_blocks;
                    cache.index_tail = pre_index_tail;
                    cache.index_keys = pre_index_keys;
                    cache.flat_index_blocks = pre_flat_index_blocks;
                    return Err(err);
                }
            }
        }
        let qg_all = projections.qg.reshape(&[1, rows as i64, nh, 2 * hd])?;
        let (k_all, v_all) = match kv_all_opt {
            Some(pair) => pair,
            None => {
                // Pages already hold `base..base + rows`, so `gather_window_cached(..., base = pos + 1)`
                // only inspects shape/dtype of `fresh_k`/`fresh_v`.
                let v_all = projections
                    .v
                    .reshape(&[1, rows as i64, kh, hd])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                (v_all.clone(), v_all)
            }
        };
        let mut outputs = Vec::with_capacity(rows);
        let res: Result<()> = (|| {
            for (j, (&token, saved_j)) in tokens.iter().zip(saved.iter_mut()).enumerate() {
                self.check_cancelled()?;
                let pos = base + j;
                let jj = j as i64;
                let q = q_all.slice_axis(2, jj, jj + 1)?;
                let k = k_all.slice_axis(2, jj, jj + 1)?;
                let v = v_all.slice_axis(2, jj, jj + 1)?;
                let qg = qg_all.slice_axis(1, jj, jj + 1)?;
                let iq = projections.iq.slice_axis(1, jj, jj + 1)?;
                let ik = projections.ik.slice_axis(1, jj, jj + 1)?;
                cache.index_tail.push(ik.reshape(&[1, id])?);
                if cache.index_tail.len() == c.indexer_compress_ratio {
                    self.compress_index_tail_block(
                        i,
                        cache,
                        pos + 1 - c.indexer_compress_ratio,
                        dtype,
                    )?;
                }
                let nb = cache.index_block_count()?;
                let selected_idx = if nb > topk {
                    if let Some(indices) =
                        self.paged_indexer_select_single(i, layer, &iq, pos, nb, topk)?
                    {
                        Some(indices)
                    } else if let Some(index_keys) = self.index_blocks(i, cache)? {
                        let iq = iq.reshape(&[ih, id])?;
                        let iq = self.qsa_norm_iq(&iq, i)?;
                        let iq = self.rope(&iq, pos)?.astype(DType::Float32)?;
                        let blocks = index_keys.astype(DType::Float32)?;
                        let scores = iq
                            .matmul(&blocks.transpose(None)?)?
                            .clip(Some(0.0), None)?
                            .sum(Some(&[0]), Some(false))?;
                        let scores = scores
                            .div_scalar((c.indexer_head_dim as f64).sqrt())?
                            .reshape(&[1, 1, -1])?;
                        let n = nb as i64;
                        let indices = scores
                            .argpartition(-(topk as i32), Some(-1))?
                            .slice_axis(2, n - topk as i64, n)?
                            .reshape(&[-1])?
                            .astype(DType::Int32)?
                            .sort(Some(0))?;
                        Some(indices)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let selected = if let Some(indices) = selected_idx {
                    let offsets = MxArray::arange(
                        0.,
                        c.indexer_compress_ratio as f64,
                        None,
                        Some(DType::Int32),
                    )?;
                    let ids = indices
                        .expand_dims(-1)?
                        .mul_scalar(c.indexer_compress_ratio as f64)?
                        .astype(DType::Int32)?
                        .add(&offsets)?
                        .reshape(&[-1])?;
                    let tail = MxArray::arange(
                        (nb * c.indexer_compress_ratio) as f64,
                        (pos + 1) as f64,
                        None,
                        Some(DType::Int32),
                    )?;
                    MxArray::concatenate(&ids, &tail, 0)?
                } else {
                    MxArray::arange(0., (pos + 1) as f64, None, Some(DType::Int32))?
                };
                let adapter = self
                    .paged
                    .as_ref()
                    .ok_or_else(|| Error::from_reason("Qwen4 verify QSA lost its paged cache"))?;
                let (keys, values) = super::paged::gather_window_cached(
                    adapter,
                    layer,
                    &selected,
                    &k,
                    &v,
                    pos + 1,
                    &mut self.gather_block_cache.borrow_mut(),
                )?;
                let out = scaled_dot_product_attention(&q, &keys, &values, scale, None)?;
                outputs.push(math::attention_output(&out, &qg)?);
                self.history.push(token);
                saved_j.index_tail = cache.index_tail.clone();
                saved_j.index_keys = cache.index_keys.clone();
                saved_j.flat_index_blocks = cache.flat_index_blocks;
                saved_j.index_blocks = cache.index_blocks;
            }
            Ok(())
        })();
        self.history.truncate(base);
        res?;
        MxArray::concatenate_many(outputs.iter().collect(), Some(1))
    }

    /// Exclusive DFlash2 linear verify QSA path (`rows > 1`) backed by
    /// [`super::ssd_kv::SsdKvPool`].
    ///
    /// Intentional trade-off when step-ahead prefetch is active (`Auto` on
    /// `>= 2048`-slot pools or `On`): attention uses resident-filtered `sel_res`
    /// (1-cycle lagged) over the cycle-entry residency bitmap to avoid
    /// mid-verify GPU syncs and SSD stalls, rather than row-exact serial
    /// prefetch. Set `MLX_QWEN4_SSD_KV_PREFETCH=0` when strict bit-exact parity
    /// with pure RAM / serial decode is required.
    #[allow(clippy::too_many_arguments)]
    fn ssd_kv_verify_qsa_rows(
        &mut self,
        mixed: &MxArray,
        tokens: &[u32],
        i: usize,
        cache: &mut LayerCache,
        projections: &AttentionProjections,
        saved: &mut [LayerCache],
    ) -> Result<MxArray> {
        if super::cuda_qwen4_fast_enabled() {
            return self.cuda_ssd_kv_verify_qsa_rows(mixed, tokens, i, cache, projections, saved);
        }
        let base = self.history.len();
        let rows = tokens.len();
        let c = self.config.clone();
        let hd = c.head_dim as i64;
        let nh = c.num_attention_heads as i64;
        let ih = c.indexer_n_heads as i64;
        let id = c.indexer_head_dim as i64;
        let dtype = mixed.dtype()?;
        let layer = self.pool_layer(i);
        let layer_idx = layer as usize;
        let seq_id = self.active_ssd_seq_id();
        let page_size = super::ssd_kv::SSD_KV_PAGE_TOKENS;
        let ratio = c.indexer_compress_ratio;

        let prepared = self
            .ssd_kv
            .as_mut()
            .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?
            .prepare_write_seq(seq_id, layer_idx, base, rows)?;
        let slot_mapping = MxArray::from_int32(&prepared.slot_mapping, &[rows as i64])?;
        let media = !self.in_mtp() && self.has_media_rope();
        let pos_3d: Vec<[i64; 3]> = (base..base + rows)
            .map(|pos| self.single_rope_pos(pos).0)
            .collect();
        let q_all = self
            .metal_qsa_qkv_prep_store_indexed(
                i,
                layer,
                &projections.qg,
                &projections.k,
                &projections.v,
                &slot_mapping,
                &pos_3d,
                media,
                None,
            )?
            .ok_or_else(|| {
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.unpin_layer(layer_idx);
                }
                Error::from_reason(
                    "Qwen4 SSD KV verify: Metal sparse_qsa_qkv_prep_store_indexed unavailable",
                )
            })?;

        let iq_all = &projections.iq;

        let topk = c.indexer_budget / ratio;
        let scale = (c.head_dim as f64).powf(-0.5);
        let mut dense_mode = vec![1i32; rows];
        let mut query_ends = Vec::with_capacity(rows);
        let mut nb_per_row = Vec::with_capacity(rows);
        let mut any_sparse = false;
        let idx_res: Result<()> = (|| {
            for (j, (&token, saved_j)) in tokens.iter().zip(saved.iter_mut()).enumerate() {
                self.check_cancelled()?;
                let pos = base + j;
                query_ends.push((pos + 1) as i32);
                let jj = j as i64;
                let ik = projections.ik.slice_axis(1, jj, jj + 1)?;
                cache.index_tail.push(ik.reshape(&[1, id])?);
                if cache.index_tail.len() == ratio {
                    self.compress_index_tail_block(i, cache, pos + 1 - ratio, dtype)?;
                }
                let nb = cache.index_block_count()?;
                nb_per_row.push(nb as i32);
                if nb > topk {
                    any_sparse = true;
                    dense_mode[j] = 0;
                }
                self.history.push(token);
                saved_j.index_tail = cache.index_tail.clone();
                saved_j.index_keys = cache.index_keys.clone();
                saved_j.flat_index_blocks = cache.flat_index_blocks;
                saved_j.index_blocks = cache.index_blocks;
            }
            Ok(())
        })();
        self.history.truncate(base);
        idx_res?;

        let all_sparse = dense_mode.iter().all(|&d| d == 0);
        let total_blocks = (base + rows).div_ceil(page_size);
        let has_cold = self
            .ssd_kv
            .as_ref()
            .is_some_and(|pool| pool.seq_has_cold_blocks(seq_id, layer_idx));
        let prefetch_enabled = self.ssd_kv_prefetch_enabled();
        let lookahead_active = self.ssd_kv_lookahead_enabled();
        let layer_ready = self.ssd_kv_prefetch.layer_ready == Some(layer_idx);
        let lookahead_landed = self.ssd_kv_prefetch.lookahead_landed_for_layer == Some(layer_idx);

        let r2l = MxArray::zeros(&[rows as i64], Some(DType::Int32))?;
        let qends = MxArray::from_int32(&query_ends, &[rows as i64])?;
        let dense = MxArray::from_int32(&dense_mode, &[rows as i64])?;
        let max_nb = nb_per_row.iter().copied().max().unwrap_or(0).max(0) as usize;
        let nb_arr_opt = if any_sparse && max_nb > 0 {
            Some(MxArray::from_int32(&nb_per_row, &[rows as i64])?)
        } else {
            None
        };
        let iq_rot_opt =
            if any_sparse && prefetch_enabled && iq_all.dtype()? == DType::BFloat16 && max_nb > 0 {
                self.metal_block_indexer_q_prep_explicit(i, iq_all, &pos_3d, media, None, None)?
            } else {
                None
            };

        let dispatch_batch = |q_in: &MxArray,
                              qg_in: &MxArray,
                              n_rows: usize,
                              kp: &MxArray,
                              vp: &MxArray,
                              ks: &MxArray,
                              vs: &MxArray,
                              bt: &MxArray,
                              bt_logical_cols: usize,
                              r2l_in: &MxArray,
                              qends_in: &MxArray,
                              sel_in: &MxArray,
                              dense_in: &MxArray|
         -> Result<MxArray> {
            if let Some(gated) =
                crate::kernels::qwen4::metal::paged_qsa_attention_gated_batch_with_logical_pages(
                    q_in,
                    kp,
                    vp,
                    ks,
                    vs,
                    bt,
                    r2l_in,
                    qends_in,
                    sel_in,
                    dense_in,
                    scale as f32,
                    page_size,
                    ratio,
                    qg_in,
                    crate::kernels::qwen4::metal::PAGED_QSA_GATE_INTERLEAVED_QG,
                    bt_logical_cols,
                )?
            {
                return Ok(gated);
            }
            if let Some(attn) =
                crate::kernels::qwen4::metal::paged_qsa_attention_batch_with_logical_pages(
                    q_in,
                    kp,
                    vp,
                    ks,
                    vs,
                    bt,
                    r2l_in,
                    qends_in,
                    sel_in,
                    dense_in,
                    scale as f32,
                    page_size,
                    ratio,
                    bt_logical_cols,
                )?
            {
                let qg_4d = qg_in.reshape(&[1, n_rows as i64, nh, 2 * hd])?;
                return math::attention_output(&attn, &qg_4d);
            }
            Err(Error::from_reason(
                "Qwen4 SSD KV verify: Metal paged_qsa_attention_batch unavailable",
            ))
        };

        // Fast zero-sync verify path when prefetched blocks + write span are ALREADY
        // resident for `layer_idx` and every verify row is sparse (`all_sparse`).
        if has_cold
            && all_sparse
            && prefetch_enabled
            && layer_ready
            && let (Some(iq_rot), Some(nb_arr)) = (iq_rot_opt.as_ref(), nb_arr_opt.as_ref())
        {
            let (plane, idx_bt, res_bits, residency_bonus) = {
                let ssd_kv = self
                    .ssd_kv
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
                let solo_primary = ssd_kv.is_solo_identity_primary(seq_id);
                let idx_bt = if solo_primary {
                    ssd_kv.index_block_table().clone()
                } else {
                    ssd_kv.seq_index_block_table_array(seq_id)?
                };
                let res_bits = if solo_primary {
                    ssd_kv.resident_bits_array(layer_idx)?
                } else {
                    ssd_kv
                        .build_lanes_resident_bits(layer_idx, &[seq_id])?
                        .reshape(&[-1])?
                };
                (
                    ssd_kv.index_pool_array(layer_idx)?,
                    idx_bt,
                    res_bits,
                    ssd_kv.layer_cache_bonus(layer_idx),
                )
            };
            let sel_res_opt = if lookahead_landed {
                match crate::kernels::qwen4::metal::paged_indexer_select_resident_only(
                    iq_rot, &plane, &idx_bt, &r2l, nb_arr, &res_bits, topk, max_nb,
                )? {
                    Some(sel) => {
                        if let Some(ssd_kv) = self.ssd_kv.as_mut() {
                            ssd_kv.record_score_resident_call();
                        }
                        self.set_prev_iq_rot_for(seq_id, layer_idx, base, iq_rot.clone());
                        Some(sel)
                    }
                    None => crate::kernels::qwen4::metal::paged_indexer_select_dual(
                        iq_rot, &plane, &idx_bt, &r2l, nb_arr, &res_bits, topk, max_nb,
                    )?
                    .map(|(sel_res, _)| {
                        self.set_prev_iq_rot_for(seq_id, layer_idx, base, iq_rot.clone());
                        sel_res
                    }),
                }
            } else {
                let dual = match crate::kernels::qwen4::metal::paged_indexer_select_dual_with_bonus(
                    iq_rot,
                    &plane,
                    &idx_bt,
                    &r2l,
                    nb_arr,
                    &res_bits,
                    topk,
                    max_nb,
                    residency_bonus,
                )? {
                    Some(pair) => Some(pair),
                    None if residency_bonus > 0.0 => {
                        crate::kernels::qwen4::metal::paged_indexer_select_dual(
                            iq_rot, &plane, &idx_bt, &r2l, nb_arr, &res_bits, topk, max_nb,
                        )?
                    }
                    None => None,
                };
                if let Some((sel_res, sel_next)) = dual {
                    self.set_step_ahead_ids(layer_idx, sel_next);
                    Some(sel_res)
                } else {
                    None
                }
            };
            if let Some(sel_res) = sel_res_opt {
                let (bt, bt_logical_cols, kp, vp, ks, vs) = {
                    let ssd_kv = self
                        .ssd_kv
                        .as_mut()
                        .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
                    let (bt, logical_cols) =
                        ssd_kv.lanes_kv_block_table_shared(layer_idx, &[seq_id])?;
                    let (kp, vp, ks, vs) = ssd_kv.kv_pool_arrays(layer_idx)?;
                    (bt, logical_cols, kp, vp, ks, vs)
                };
                let gated = dispatch_batch(
                    &q_all,
                    &projections.qg,
                    rows,
                    &kp,
                    &vp,
                    &ks,
                    &vs,
                    &bt,
                    bt_logical_cols,
                    &r2l,
                    &qends,
                    &sel_res,
                    &dense,
                )?;
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.record_kv_reader(layer_idx, &gated);
                    ssd_kv.unpin_layer(layer_idx);
                }
                return Ok(gated);
            }
        }

        let sel = if any_sparse {
            // Keep `Off` (strict exact mode) on singleton `paged_indexer_select_single`
            // so its verify selection matches in-RAM `verify_qsa_rows`.
            let allow_batched_nax = prefetch_enabled;
            let batched_sel = if allow_batched_nax
                && let (Some(iq_rot), Some(nb_arr)) = (iq_rot_opt.as_ref(), nb_arr_opt.as_ref())
            {
                let (plane, idx_bt) = {
                    let ssd_kv = self
                        .ssd_kv
                        .as_mut()
                        .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
                    let solo_primary = ssd_kv.is_solo_identity_primary(seq_id);
                    let idx_bt = if solo_primary {
                        ssd_kv.index_block_table().clone()
                    } else {
                        ssd_kv.seq_index_block_table_array(seq_id)?
                    };
                    (ssd_kv.index_pool_array(layer_idx)?, idx_bt)
                };
                crate::kernels::qwen4::metal::paged_indexer_select(
                    iq_rot, &plane, &idx_bt, &r2l, nb_arr, topk, max_nb,
                )?
            } else {
                None
            };
            if let Some(sel_arr) = batched_sel {
                sel_arr
            } else {
                let pad =
                    MxArray::full(&[1, topk as i64], napi::Either::A(-1.0), Some(DType::Int32))?;
                let mut sel_rows: Vec<MxArray> = Vec::with_capacity(rows);
                for (j, &nb_i) in nb_per_row.iter().enumerate().take(rows) {
                    let nb = nb_i.max(0) as usize;
                    if nb > topk {
                        let jj = j as i64;
                        let pos = base + j;
                        let iq = iq_all.slice_axis(1, jj, jj + 1)?;
                        if let Some(indices) =
                            self.paged_indexer_select_single(i, layer, &iq, pos, nb, topk)?
                        {
                            sel_rows.push(indices.reshape(&[1, topk as i64])?);
                        } else if let Some(index_keys) = self.index_blocks(i, cache)? {
                            let iq = iq.reshape(&[ih, id])?;
                            let iq = self.qsa_norm_iq(&iq, i)?;
                            let iq = self.rope(&iq, pos)?.astype(DType::Float32)?;
                            let blocks = index_keys
                                .slice_axis(0, 0, nb as i64)?
                                .astype(DType::Float32)?;
                            let scores = iq
                                .matmul(&blocks.transpose(None)?)?
                                .clip(Some(0.0), None)?
                                .sum(Some(&[0]), Some(false))?
                                .div_scalar((c.indexer_head_dim as f64).sqrt())?
                                .reshape(&[1, -1])?;
                            let n = nb as i64;
                            let indices = scores
                                .argpartition(-(topk as i32), Some(-1))?
                                .slice_axis(1, n - topk as i64, n)?
                                .astype(DType::Int32)?
                                .sort(Some(1))?;
                            sel_rows.push(indices);
                        } else {
                            sel_rows.push(pad.clone());
                        }
                    } else {
                        sel_rows.push(pad.clone());
                    }
                }
                MxArray::concatenate_many(sel_rows.iter().collect(), Some(0))?
            }
        } else {
            MxArray::zeros(&[rows as i64, 1], Some(DType::Int32))?
        };

        if !has_cold {
            let (bt, bt_logical_cols, kp, vp, ks, vs) = {
                let ssd_kv = self
                    .ssd_kv
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
                let (bt, logical_cols) =
                    ssd_kv.lanes_kv_block_table_shared(layer_idx, &[seq_id])?;
                let (kp, vp, ks, vs) = ssd_kv.kv_pool_arrays(layer_idx)?;
                (bt, logical_cols, kp, vp, ks, vs)
            };
            let gated = dispatch_batch(
                &q_all,
                &projections.qg,
                rows,
                &kp,
                &vp,
                &ks,
                &vs,
                &bt,
                bt_logical_cols,
                &r2l,
                &qends,
                &sel,
                &dense,
            )?;
            if let Some(ssd_kv) = &mut self.ssd_kv {
                ssd_kv.record_kv_reader(layer_idx, &gated);
                ssd_kv.unpin_layer(layer_idx);
            }
            if lookahead_active && let Some(iq_rot) = iq_rot_opt {
                self.set_prev_iq_rot_for(seq_id, layer_idx, base, iq_rot);
            }
            return Ok(gated);
        }

        let sel_vals = {
            let ssd_kv = self
                .ssd_kv
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
            if any_sparse {
                ssd_kv.eval_with_layer_sync(layer_idx, &[&sel])?;
                Some(sel.to_int32()?)
            } else {
                ssd_kv.sync_layer_before_cpu_touch(layer_idx)?;
                None
            }
        };
        let mut seen = vec![false; total_blocks];
        let mut union_blocks: Vec<u32> = Vec::new();
        let mut push_unique = |b: usize| {
            if b < total_blocks && !seen[b] {
                seen[b] = true;
                union_blocks.push(b as u32);
            }
        };
        if let Some(ref vals) = sel_vals {
            for &b in vals.iter() {
                if b >= 0 {
                    push_unique(b as usize);
                }
            }
            for (j, &is_dense) in dense_mode.iter().enumerate() {
                if is_dense != 0 {
                    let end_b = (base + j + 1).div_ceil(page_size).min(total_blocks);
                    for b in 0..end_b {
                        push_unique(b);
                    }
                }
            }
            for b in (base / page_size)..total_blocks {
                push_unique(b);
            }
        } else {
            for b in 0..total_blocks {
                push_unique(b);
            }
        }

        let hot_slots = self
            .ssd_kv
            .as_ref()
            .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?
            .hot_slots() as usize;
        let out = if union_blocks.len() <= hot_slots {
            let (bt, bt_logical_cols, kp, vp, ks, vs) = {
                let ssd_kv = self
                    .ssd_kv
                    .as_mut()
                    .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
                let _ =
                    ssd_kv.ensure_blocks_resident_batch(layer_idx, &[(seq_id, &union_blocks)])?;
                let (bt, logical_cols) =
                    ssd_kv.lanes_kv_block_table_shared(layer_idx, &[seq_id])?;
                let (kp, vp, ks, vs) = ssd_kv.fresh_kv_pool_arrays(layer_idx)?;
                (bt, logical_cols, kp, vp, ks, vs)
            };
            let gated = dispatch_batch(
                &q_all,
                &projections.qg,
                rows,
                &kp,
                &vp,
                &ks,
                &vs,
                &bt,
                bt_logical_cols,
                &r2l,
                &qends,
                &sel,
                &dense,
            )?;
            if let Some(ssd_kv) = &mut self.ssd_kv {
                ssd_kv.record_kv_reader(layer_idx, &gated);
                ssd_kv.unpin_layer(layer_idx);
            }
            gated
        } else {
            // Fallback when the verify batch's union exceeds `hot_slots`: execute row by row
            // so each row needs at most `topk + 1` hot slots while preserving GPU coherence.
            let r2l_1 = MxArray::from_int32(&[0], &[1])?;
            let mut row_outs = Vec::with_capacity(rows);
            for (j, &is_dense) in dense_mode.iter().enumerate() {
                let pos = base + j;
                let row_total_blocks = (pos + 1).div_ceil(page_size);
                let mut row_needed: Vec<u32> = Vec::new();
                if is_dense != 0 {
                    row_needed.extend(0..row_total_blocks as u32);
                } else if let Some(ref vals) = sel_vals {
                    let row_slice = &vals[j * topk..(j + 1) * topk];
                    for &b in row_slice {
                        if b >= 0 && (b as usize) < row_total_blocks {
                            row_needed.push(b as u32);
                        }
                    }
                    row_needed.push((pos / page_size) as u32);
                }
                let (bt, kp, vp, ks, vs) = {
                    let ssd_kv = self
                        .ssd_kv
                        .as_mut()
                        .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
                    let solo_primary = ssd_kv.is_solo_identity_primary(seq_id);
                    let bt = if solo_primary {
                        ssd_kv.ensure_blocks_resident_and_build_table(
                            layer_idx,
                            &row_needed,
                            row_total_blocks,
                        )?
                    } else {
                        let _ = ssd_kv
                            .ensure_blocks_resident_batch(layer_idx, &[(seq_id, &row_needed)])?;
                        ssd_kv.build_lanes_kv_block_table(layer_idx, &[seq_id])?
                    };
                    let (kp, vp, ks, vs) = ssd_kv.fresh_kv_pool_arrays(layer_idx)?;
                    (bt, kp, vp, ks, vs)
                };
                let jj = j as i64;
                let q_j = q_all.slice_axis(2, jj, jj + 1)?;
                let qg_j = projections.qg.slice_axis(1, jj, jj + 1)?;
                let qends_j = MxArray::from_int32(&[(pos + 1) as i32], &[1])?;
                let dense_j = MxArray::from_int32(&[is_dense], &[1])?;
                let sel_j = sel.slice_axis(0, jj, jj + 1)?;
                let out_j = dispatch_batch(
                    &q_j, &qg_j, 1, &kp, &vp, &ks, &vs, &bt, 0, &r2l_1, &qends_j, &sel_j, &dense_j,
                )?;
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.record_kv_reader(layer_idx, &out_j);
                }
                row_outs.push(out_j);
            }
            if let Some(ssd_kv) = &mut self.ssd_kv {
                ssd_kv.unpin_layer(layer_idx);
            }
            MxArray::concatenate_many(row_outs.iter().collect(), Some(1))?
        };

        // Step-0 bootstrap for step-ahead verify (or save `prev_iq_rot` when
        // lookahead fell back to on-demand faulting).
        if lookahead_active {
            if let Some(iq_rot) = iq_rot_opt {
                self.set_prev_iq_rot_for(seq_id, layer_idx, base, iq_rot);
            }
        } else if prefetch_enabled && has_cold && all_sparse {
            self.set_step_ahead_ids(layer_idx, sel);
        }

        Ok(out)
    }

    /// One decoder layer over the `[1, R, 4H]` verify window. Projections,
    /// mixers, router, experts and output projections read their weights
    /// once for all rows through the row-exact kernels; PLE, GDN and
    /// attention state advance row by row (or batched via CUDA deferred GDN /
    /// batched QSA). `saved[j]` is this layer's cache after row `j`: the
    /// frontier a commit of `j + 1` tokens restores.
    fn verify_layer(
        &mut self,
        x: &MxArray,
        tokens: &[u32],
        i: usize,
        cache: &mut LayerCache,
        attn_normed: Option<&MxArray>,
    ) -> Result<(MxArray, Option<MxArray>, Vec<LayerCache>)> {
        let rows = tokens.len();
        let mut saved = vec![LayerCache::default(); rows];
        let row = |a: &MxArray, j: usize| a.slice_axis(1, j as i64, j as i64 + 1);
        let has_ple = self.config.ple_layer_ids.contains(&(i + 1));
        let x = if has_ple {
            let dtype = x.dtype()?;
            let embeddings = self.ple_embeddings(tokens, i, dtype)?;
            let (key, value) = self.ple_projections(&embeddings, i)?;
            let mut parts = Vec::with_capacity(rows);
            for (j, saved) in saved.iter_mut().enumerate() {
                self.check_cancelled()?;
                let input = row(x, j)?;
                let out = self.ple_mix_with_residual(
                    &input,
                    &row(&key, j)?,
                    &row(&value, j)?,
                    i,
                    cache,
                    true,
                )?;
                parts.push(out);
                saved.ple_conv = cache.ple_conv.clone();
            }
            MxArray::concatenate_many(parts.iter().collect(), Some(1))?
        } else {
            x.clone()
        };
        let (mixed, gate) =
            self.hyper_rows_attn(&x, i, if has_ple { None } else { attn_normed })?;
        self.tap_layer_mix(i, &mixed)?;
        let branch = if self.config.linear(i) {
            let projections = self.gdn_projections_for_layer(&mixed, i)?;
            let out = if self.cuda_verify_gdn_tape.is_some()
                && let Some((out, tape)) = self.cuda_verify_gdn_deferred(&projections, i, cache)?
            {
                if let Some(tapes) = &mut self.cuda_verify_gdn_tape {
                    tapes[i] = Some(tape);
                }
                out
            } else {
                let dtype = mixed.dtype()?;
                let mut outputs = Vec::with_capacity(rows);
                for (j, saved) in saved.iter_mut().enumerate() {
                    self.check_cancelled()?;
                    outputs.push(self.gdn_mix(dtype, &projections.row(j)?, i, cache)?);
                    saved.conv = cache.conv.clone();
                    saved.recurrent = cache.recurrent.clone();
                }
                MxArray::concatenate_many(outputs.iter().collect(), Some(1))?
            };
            self.gdn_out_proj_rows(&out, i)?
        } else {
            let projections = self.attention_projections(&mixed, i)?;
            let out = if let Some(out) =
                self.cuda_verify_attention_batch(&mixed, i, cache, &projections, &mut saved)?
            {
                out
            } else {
                self.verify_qsa_rows(&mixed, tokens, i, cache, &projections, &mut saved, true)?
            };
            self.qsa_out_proj_rows(&out, i)?
        };
        let gate = gate
            .ok_or_else(|| Error::from_reason("Qwen4 attention is missing its injection gate"))?;
        let (x, normed) = self.inject_for_mlp(&x, &branch, &gate, i, true)?;
        self.maybe_launch_ssd_kv_lookahead(&x, i, self.history.len(), rows)?;
        let (mixed, gate) = self.hyper_rows_mlp(&x, i, normed.as_ref())?;
        let branch = self.moe_rows(&mixed, i)?;
        let gate =
            gate.ok_or_else(|| Error::from_reason("Qwen4 MLP is missing its injection gate"))?;
        let next_layer = i + 1;
        let fuse_fast = super::cuda_qwen4_fast_enabled()
            || (self.gguf() && crate::engine::persistence::compiled_forward_backend_available());
        let (stream, next_normed) = if fuse_fast && next_layer < self.config.num_hidden_layers {
            if !self.config.ple_layer_ids.contains(&(next_layer + 1)) {
                self.inject_for_attn_prologue(&x, &branch, &gate, next_layer, true)?
            } else {
                (Self::inject(&x, &branch, &gate)?, None)
            }
        } else if fuse_fast && next_layer == self.config.num_hidden_layers && !self.in_mtp() {
            self.inject_for_output_prologue(&x, &branch, &gate, true)?
        } else {
            (Self::inject(&x, &branch, &gate)?, None)
        };
        Ok((stream, next_normed, saved))
    }

    /// Whether zero-DRAM fused `lm_head` + greedy argmax is available on this model
    /// (CUDA: RowMajor `Q6_K`, symmetric `Q8_0`, or dense `BF16`;
    ///  Metal: symmetric `Q8_0` or `q6k@t64`).
    pub(in super::super) fn supports_lm_head_greedy(&self) -> bool {
        if super::cuda_qwen4_fast_enabled() {
            let key: std::borrow::Cow<'_, str> = match self.lm_head_key_for() {
                Some(k) => std::borrow::Cow::Borrowed(k),
                None => std::borrow::Cow::Owned(self.key("lm_head.weight", "output.weight")),
            };
            let Some(bank) = self.weights.resident_bank(&key) else {
                return false;
            };
            let k = self.config.hidden_size;
            if k < 64 || !k.is_multiple_of(64) {
                return false;
            }
            // 1. RowMajor Q6_K (`UD-Q4_K_XL` `output.weight`)
            if bank.mode == "q6k"
                && bank.bits == 6
                && bank.group == 16
                && k >= 256
                && k.is_multiple_of(256)
                && bank.values.ndim().ok() == Some(2)
                && bank.values.dtype().ok() == Some(DType::Uint32)
                && bank
                    .scales
                    .as_ref()
                    .is_some_and(|s| s.dtype().ok() == Some(DType::Int8))
                && bank
                    .biases
                    .as_ref()
                    .is_some_and(|b| b.dtype().ok() == Some(DType::Float16))
            {
                return true;
            }
            // 2. Symmetric Q8_0 (`q8_symmetric_128`, `mode="affine"`, `bits=8`, `group=32`)
            if bank.q8_symmetric_128
                && bank.mode == "affine"
                && bank.bits == 8
                && bank.group == 32
                && bank.values.ndim().ok() == Some(2)
                && bank.values.dtype().ok() == Some(DType::Uint32)
                && bank.scales.as_ref().is_some_and(|s| {
                    matches!(
                        s.dtype().ok(),
                        Some(DType::Float16 | DType::BFloat16 | DType::Float32)
                    )
                })
            {
                return true;
            }
            // 3. MXFP8 (`mode="mxfp8"`, `bits=8`, `group=32`, `values=Uint32`, `scales=Uint8`)
            if bank.mode == crate::models::quantized_linear::MXFP8_MODE
                && bank.bits == crate::models::quantized_linear::MXFP8_BITS
                && bank.group == crate::models::quantized_linear::MXFP8_GROUP_SIZE
                && bank.biases.is_none()
                && bank.values.ndim().ok() == Some(2)
                && bank.values.dtype().ok() == Some(DType::Uint32)
                && bank.scales.as_ref().is_some_and(|s| {
                    s.ndim().ok() == Some(2) && s.dtype().ok() == Some(DType::Uint8)
                })
            {
                return true;
            }
            // 4. Dense BF16 (`RadixArk/Qwen4-35B-A3B-NVFP4` `lm_head.weight`)
            return bank.bf16_matrix().ok().flatten().is_some();
        }
        crate::engine::persistence::compiled_forward_backend_available()
            && self.gguf()
            && (self
                .weights
                .q8_symmetric_bank("output.weight")
                .ok()
                .flatten()
                .is_some()
                || self
                    .weights
                    .q6k_t64_bank("output.weight")
                    .ok()
                    .flatten()
                    .is_some())
    }

    /// Fused zero-DRAM `lm_head` + greedy argmax (`[M]` Int32) for `M in 1..=32`
    /// without materializing `[M, V]` logits.
    /// Returns `Ok(None)` when ineligible so callers can fall back to `lm_head` + `argmax`.
    pub(in super::super) fn lm_head_greedy(&mut self, mixed: &MxArray) -> Result<Option<MxArray>> {
        if !self.supports_lm_head_greedy() || mixed.dtype()? != DType::BFloat16 {
            return Ok(None);
        }
        if super::cuda_qwen4_fast_enabled() {
            let key: std::borrow::Cow<'_, str> = match self.lm_head_key_for() {
                Some(k) => std::borrow::Cow::Borrowed(k),
                None => std::borrow::Cow::Owned(self.key("lm_head.weight", "output.weight")),
            };
            let Some(bank) = self.weights.resident_bank(&key) else {
                return Ok(None);
            };
            if bank.mode == "q6k"
                && bank.bits == 6
                && bank.group == 16
                && let (Some(scales), Some(biases)) = (&bank.scales, &bank.biases)
            {
                return Ok(crate::kernels::linear::q6k_lm_head_greedy_argmax(
                    mixed,
                    &bank.values,
                    scales,
                    biases,
                )?
                .map(|(ids, _)| ids));
            }
            if bank.q8_symmetric_128
                && bank.mode == "affine"
                && bank.bits == 8
                && bank.group == 32
                && let Some(scales) = &bank.scales
            {
                return Ok(crate::kernels::hy4::lm_head_greedy_argmax_bf16(
                    mixed,
                    &bank.values,
                    Some(scales),
                    crate::kernels::hy4::LmHeadWeightMode::SymQ8,
                )?
                .map(|(ids, _)| ids));
            }
            if bank.mode == crate::models::quantized_linear::MXFP8_MODE
                && bank.bits == crate::models::quantized_linear::MXFP8_BITS
                && bank.group == crate::models::quantized_linear::MXFP8_GROUP_SIZE
                && bank.biases.is_none()
                && let Some(scales) = &bank.scales
            {
                return Ok(crate::kernels::hy4::lm_head_greedy_argmax_bf16(
                    mixed,
                    &bank.values,
                    Some(scales),
                    crate::kernels::hy4::LmHeadWeightMode::Mxfp8,
                )?
                .map(|(ids, _)| ids));
            }
            if let Some(bf16_w) = bank.bf16_matrix()? {
                return Ok(crate::kernels::hy4::lm_head_greedy_argmax_bf16(
                    mixed,
                    bf16_w,
                    None,
                    crate::kernels::hy4::LmHeadWeightMode::Bf16,
                )?
                .map(|(ids, _)| ids));
            }
            return Ok(None);
        }
        if let Some((w_u32, scales_f16)) = self.weights.q8_symmetric_bank("output.weight")? {
            return crate::kernels::qwen4::metal::lm_head_q8_argmax(mixed, w_u32, scales_f16, true);
        }
        if let Some((w_u32, scales_i8, biases_f16)) = self.weights.q6k_t64_bank("output.weight")? {
            return lm_head_q6k_argmax(mixed, w_u32, scales_i8, biases_f16, true);
        }
        Ok(None)
    }

    pub fn step(&mut self, token: u32) -> Result<MxArray> {
        self.step_with_head(token, DecodeHead::Logits)
    }

    /// Pure-greedy single-token decode step returning `[1]` Int32 argmax token
    /// ID directly via fused `lm_head_q8_argmax` (falling back to `lm_head` +
    /// `argmax(-1)` when unsupported).
    pub(in super::super) fn step_greedy(&mut self, token_id: u32) -> Result<MxArray> {
        self.step_with_head(token_id, DecodeHead::GreedyArgmax)
    }

    fn step_with_head(&mut self, token: u32, head: DecodeHead) -> Result<MxArray> {
        self.check_active_tree_commit_failed()?;
        self.flush_pending_tree_commit("qwen4::decoder::step")?;
        self.settle_cuda_pending_gdn()?;
        self.settle_metal_pending_gdn()?;
        self.rotary_tables.get_mut().clear();
        let started = std::time::Instant::now();
        let pass = std::mem::replace(&mut self.decode_pass, true);
        let result = self.forward_with_device_routes_head(token, head);
        self.decode_pass = pass;
        self.rotary_tables.get_mut().clear();
        // A read failure can happen after earlier layers have advanced.
        // Drain any async GPU work and discard dirty lazy pool writes before
        // discarding partial state. An atomic `is_paged_allocation_blocked`
        // refusal from `adapter.record_tokens` happens before layer 0 runs,
        // leaving recurrent caches and `history` intact for scheduler
        // reclaim/preemption retry.
        if let Err(ref error) = result {
            self.abort_ssd_kv_prefetch();
            if !crate::engine::scheduler::is_paged_allocation_blocked(&error.reason) {
                crate::array::synchronize();
                if let Some(adapter) = &mut self.paged {
                    adapter.discard_pending_pool_writes();
                }
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.discard_pending_gpu_writes();
                }
                self.reset();
            }
        } else {
            self.observe_pass(1, started.elapsed());
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_with_norm(
        &mut self,
        x: MxArray,
        token: u32,
        i: usize,
        cache: &mut LayerCache,
        attn_normed: Option<&MxArray>,
        fuse_next_norm: bool,
        pending_ple: Option<&mut ple::PendingPleBatch>,
    ) -> Result<(MxArray, Option<MxArray>)> {
        let (x, normed) = self.attention_block_for_mlp_with_norm(
            x,
            token,
            i,
            cache,
            true,
            attn_normed,
            pending_ple,
        )?;
        self.maybe_launch_ssd_kv_lookahead(&x, i, self.history.len(), 1)?;
        let (mixed, gate) = self.hyper_with_norm_mlp(&x, i, normed.as_ref())?;
        let branch = self.moe(&mixed, i)?;
        #[cfg(any(test, feature = "test-hooks"))]
        let branch = if self.poison_moe_at == Some(i) {
            self.poison_moe_at = None;
            MxArray::zeros(&branch.shape()?, Some(branch.dtype()?))?
        } else {
            branch
        };
        let gate =
            gate.ok_or_else(|| Error::from_reason("Qwen4 MLP is missing its injection gate"))?;
        if fuse_next_norm {
            let next_layer = i + 1;
            if next_layer < self.config.num_hidden_layers {
                if !self.config.ple_layer_ids.contains(&(next_layer + 1)) {
                    return self.inject_for_attn_prologue(&x, &branch, &gate, next_layer, true);
                }
            } else if !self.in_mtp() {
                return self.inject_for_output_prologue(&x, &branch, &gate, true);
            }
        }
        Ok((Self::inject(&x, &branch, &gate)?, None))
    }

    fn attention_block(
        &mut self,
        x: MxArray,
        token: u32,
        i: usize,
        cache: &mut LayerCache,
    ) -> Result<MxArray> {
        Ok(self.attention_block_for_mlp(x, token, i, cache, false)?.0)
    }

    fn attention_block_for_mlp(
        &mut self,
        x: MxArray,
        token: u32,
        i: usize,
        cache: &mut LayerCache,
        normalize: bool,
    ) -> Result<(MxArray, Option<MxArray>)> {
        self.attention_block_for_mlp_with_norm(x, token, i, cache, normalize, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_block_for_mlp_with_norm(
        &mut self,
        mut x: MxArray,
        token: u32,
        i: usize,
        cache: &mut LayerCache,
        normalize: bool,
        attn_normed: Option<&MxArray>,
        pending_ple: Option<&mut ple::PendingPleBatch>,
    ) -> Result<(MxArray, Option<MxArray>)> {
        let has_ple = self.config.ple_layer_ids.contains(&(i + 1));
        if has_ple {
            x = self.ple_apply(&x, &[token], i, cache, pending_ple)?;
        }
        let (mixed, gate) =
            self.hyper_with_norm_attn(&x, i, if has_ple { None } else { attn_normed })?;
        self.tap_layer_mix(i, &mixed)?;
        let branch = if self.config.linear(i) {
            self.gdn(&mixed, i, cache)?
        } else {
            self.attention(&mixed, i, cache)?
        };
        let gate = gate
            .ok_or_else(|| Error::from_reason("Qwen4 attention is missing its injection gate"))?;
        self.inject_for_mlp(&x, &branch, &gate, i, normalize)
    }

    /// The token's embedding row as a lazy array: an LRU hit or an import
    /// the consuming layer submits, never a drain at the token start.
    pub fn embed_token(&mut self, token: u32) -> Result<MxArray> {
        let key = self.embed_key();
        self.weights
            .lookup_rows(&key, &[token as usize])?
            .reshape(&[1, 1, self.config.hidden_size as i64])
    }

    /// Batched token embedding lookup bounded to `Store::lookup_rows` staging
    /// limits, returning `[1, tokens.len(), hidden_size]`.
    pub fn embed_tokens(&mut self, tokens: &[u32]) -> Result<MxArray> {
        if tokens.is_empty() {
            return Err(Error::from_reason(
                "Qwen4 cannot embed an empty token slice",
            ));
        }
        let key = self.embed_key();
        let width = self.config.hidden_size;
        let max_rows =
            ((super::weights::MAX_READ_BYTES / ((width as u64).saturating_mul(4).max(1))) as usize)
                .clamp(1, 4096);
        let mut parts = Vec::with_capacity(tokens.len().div_ceil(max_rows));
        for chunk in tokens.chunks(max_rows) {
            let ids: Vec<usize> = chunk.iter().map(|&t| t as usize).collect();
            parts.push(self.weights.lookup_rows(&key, &ids)?);
        }
        let rows = if parts.len() == 1 {
            parts.remove(0)
        } else {
            MxArray::concatenate_many(parts.iter().collect(), Some(0))?
        };
        rows.reshape(&[1, tokens.len() as i64, width as i64])
    }

    /// True when the active embedding table is a resident row bank capable of
    /// on-device token embedding lookup without host readback.
    pub(super) fn can_embed_tokens_device(&self) -> bool {
        let key = self.embed_key();
        self.weights.has_row_bank(&key)
    }

    /// On-device embedding lookup for a 1-D `[N]` token-ID array, returning
    /// `[1, N, hidden_size]` matching [`Self::embed_tokens`].
    pub(super) fn embed_tokens_device(&self, ids: &MxArray) -> Result<Option<MxArray>> {
        let key = self.embed_key();
        let Some(rows) = self.weights.lookup_rows_device(&key, ids)? else {
            return Ok(None);
        };
        let n = ids.shape_at(0)?;
        let width = self.config.hidden_size as i64;
        rows.reshape(&[1, n, width]).map(Some)
    }

    pub fn verify_chunk(&mut self, tokens: &[u32]) -> Result<(MxArray, Vec<DecoderState>)> {
        self.verify_chunk_inner(tokens, false)
    }

    /// Pure-greedy [`verify_chunk`] returning `([M] Int32 argmax token IDs,
    /// accepted-frontier states)` via fused `lm_head_q8_argmax` without
    /// materializing `[M, V]` BF16 logits.
    pub(in super::super) fn verify_chunk_greedy(
        &mut self,
        verify_ids: &[u32],
    ) -> Result<(MxArray, Vec<DecoderState>)> {
        self.verify_chunk_inner(verify_ids, true)
    }

    fn verify_chunk_inner(
        &mut self,
        tokens: &[u32],
        greedy_argmax: bool,
    ) -> Result<(MxArray, Vec<DecoderState>)> {
        if tokens.is_empty() || tokens.len() > 8 {
            return Err(Error::from_reason("Qwen4 verification width must be 1-8"));
        }
        self.flush_pending_tree_commit("qwen4::decoder::verify_chunk")?;
        self.settle_cuda_pending_gdn()?;
        self.settle_metal_pending_gdn()?;
        self.rotary_tables.get_mut().clear();
        self.cuda_verify_final_window = None;
        self.cuda_verify_final_normed = None;
        let started = std::time::Instant::now();
        self.verification = Some(Vec::new());
        if self.verify_routes_on_device() {
            self.device_routes = DeviceRouteMode::DirectIdentity;
        }
        let pass = std::mem::replace(&mut self.decode_pass, true);
        let result = (|| {
            self.check_verify_forward_headroom()?;
            self.prefill_chunk_inner(tokens, &[], None, false)?;
            // The pass stays open through the head: these rows are row-exact
            // too, and `linear_rows` is batched outside a verification pass.
            let window = match self.cuda_verify_final_window.take() {
                Some(w) => w,
                None => {
                    MxArray::concatenate_many(self.last_chunk_hidden.iter().collect(), Some(1))?
                }
            };
            let normed = self.cuda_verify_final_normed.take();
            let (mixed, _) = self.hyper_rows_output(&window, normed.as_ref())?;
            let logits = if greedy_argmax {
                if let Some(ids) = self.lm_head_greedy(&mixed)? {
                    ids
                } else {
                    self.lm_head_linear_rows(&mixed)?
                        .reshape(&[tokens.len() as i64, -1])?
                        .argmax(-1, Some(false))?
                }
            } else {
                self.lm_head_linear_rows(&mixed)?
                    .reshape(&[tokens.len() as i64, -1])?
            };
            let states = self.verification.take().ok_or_else(|| {
                Error::from_reason("Qwen4 verification lost its accepted-frontier snapshots")
            })?;
            let routes = self.device_routes.take_tentative();
            let direct_async = routes.is_none()
                && self
                    .weights
                    .direct_identity_ready(self.config.num_hidden_layers)
                && crate::engine::persistence::compiled_forward_backend_available();
            if direct_async {
                // Direct-mode Metal verify: ONE merged barrier flushing
                // recurrent/conv/taps + dirty KV pool writes asynchronously,
                // returning lazy `logits` so Verify + KV writes + Acceptance
                // join in ONE sync in the caller. Mark pool writes clean ONLY
                // after submission returns `Ok(())`.
                let pool_writes = self
                    .paged
                    .as_ref()
                    .map(
                        crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::pending_pool_write_arrays_for_eval,
                    )
                    .unwrap_or_default();
                let ssd_writes = self
                    .ssd_kv
                    .as_ref()
                    .map(super::ssd_kv::SsdKvPool::pending_gpu_write_arrays)
                    .unwrap_or_default();
                let ssd_prefetch = self.pending_ssd_kv_prefetch_arrays();
                let state_and_taps: Vec<_> = states
                    .iter()
                    .flat_map(DecoderState::arrays)
                    .chain(self.caches.iter().flat_map(LayerCache::arrays))
                    .chain(
                        self.hidden_taps
                            .iter()
                            .flat_map(|taps| taps.last_pass_arrays().iter()),
                    )
                    .chain(pool_writes.iter())
                    .chain(ssd_writes.iter())
                    .chain(ssd_prefetch.iter())
                    .collect();
                if !state_and_taps.is_empty() {
                    MxArray::flush_graph_barrier_with_context(
                        &state_and_taps,
                        "qwen4::decoder::verify",
                    )?;
                }
                if let Some(adapter) = &mut self.paged {
                    adapter.mark_pending_pool_writes_submitted();
                }
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.mark_pending_gpu_writes_submitted();
                }
                return Ok((logits, states));
            }
            let tape = routes
                .as_ref()
                .filter(|routes| !routes.is_empty())
                .map(|routes| {
                    MxArray::concatenate_many(routes.iter().map(|(_, ids)| ids).collect(), Some(0))
                })
                .transpose()?;
            // Commit rolls the page cursor back and restores one of these
            // states: every pool write and frontier array must be complete.
            let ssd_prefetch = self.pending_ssd_kv_prefetch_arrays();
            let completed: Vec<_> = std::iter::once(&logits)
                .chain(states.iter().flat_map(DecoderState::arrays))
                .chain(self.caches.iter().flat_map(LayerCache::arrays))
                .chain(
                    self.hidden_taps
                        .iter()
                        .flat_map(|taps| taps.last_pass_arrays().iter()),
                )
                .chain(tape.iter())
                .chain(ssd_prefetch.iter())
                .collect();
            if super::cuda_qwen4_fast_enabled() {
                Self::cuda_async_eval(&completed);
            } else {
                MxArray::async_eval_arrays(&completed);
            }
            if let Some(adapter) = &mut self.paged {
                adapter
                    .eval_pending_pool_writes()
                    .map_err(Error::from_reason)?;
            }
            if let Some(ssd_kv) = &mut self.ssd_kv {
                ssd_kv.eval_pending_gpu_writes()?;
            }
            MxArray::eval_arrays_with_context(&completed, "qwen4::decoder::verify")?;
            if let (Some(routes), Some(tape)) = (routes, tape) {
                let layers: Vec<_> = routes.iter().map(|(layer, _)| *layer).collect();
                if !self.weights.commit_device_routes(
                    &layers,
                    &tape.to_uint32()?,
                    tokens.len() * self.config.num_experts_per_tok,
                )? {
                    return Err(Error::from_reason(
                        "Qwen4 verification routes lost their expert banks",
                    ));
                }
            }
            Ok((logits, states))
        })();
        self.decode_pass = pass;
        self.rotary_tables.get_mut().clear();
        match result {
            Ok(verified) => {
                self.observe_pass(tokens.len(), started.elapsed());
                Ok(verified)
            }
            Err(error) => {
                self.abort_ssd_kv_prefetch();
                crate::array::synchronize();
                if let Some(ssd_kv) = &mut self.ssd_kv {
                    ssd_kv.discard_pending_gpu_writes();
                }
                self.reset();
                Err(error)
            }
        }
    }

    /// The once-per-token start of a decode pass: the frontier check, the
    /// page cursor's record, the row requests and the embedding, as the
    /// stream entering layer 0. `embedding_ahead` hands the token's embedding
    /// row to the reader threads with its PLE rows; else this thread reads
    /// it when the token starts.
    pub fn begin_decode_token(
        &mut self,
        token: u32,
        next: &[u32],
        embedding: Option<&MxArray>,
        embedding_ahead: bool,
    ) -> Result<MxArray> {
        Ok(self
            .begin_decode_token_inner(token, next, embedding, embedding_ahead, false)?
            .0)
    }

    /// Like [`Self::begin_decode_token`], additionally arming a single-job
    /// async [`ple::PendingPleBatch`] before Layer 0 when outside MTP so PLE
    /// `pread` + NEON decoding overlaps with Layer 0 GPU compute.
    fn begin_decode_token_with_ple(
        &mut self,
        token: u32,
        next: &[u32],
        embedding: Option<&MxArray>,
        embedding_ahead: bool,
    ) -> Result<(MxArray, Option<ple::PendingPleBatch>)> {
        self.begin_decode_token_inner(token, next, embedding, embedding_ahead, true)
    }

    fn begin_decode_token_inner(
        &mut self,
        token: u32,
        next: &[u32],
        embedding: Option<&MxArray>,
        embedding_ahead: bool,
        arm_async_ple: bool,
    ) -> Result<(MxArray, Option<ple::PendingPleBatch>)> {
        self.flush_pending_tree_commit("qwen4::decoder::begin_decode_token")?;
        let base = self.history.len();
        if base + 1 > self.context_window || token as usize >= self.config.vocab_size {
            return Err(Error::from_reason(
                "Qwen4 prefill chunk exceeds token/context budget",
            ));
        }
        if let Some(e) = embedding
            && *e.shape()? != [1, 1, self.config.hidden_size as i64]
        {
            return Err(Error::from_reason("Qwen4 media embedding shape mismatch"));
        }
        self.paged_chunk_start = base;
        if let Some(adapter) = &mut self.paged {
            if adapter.request_tokens() != self.history {
                return Err(Error::from_reason(
                    "Qwen4 paged/recurrent frontier mismatch",
                ));
            }
            adapter
                .record_tokens(&[token])
                .map_err(Error::from_reason)?;
        } else if self.ssd_kv.is_some() {
            let seq_id = self.active_ssd_seq_id();
            let ssd_kv = self
                .ssd_kv
                .as_mut()
                .ok_or_else(|| Error::from_reason("Qwen4 SSD KV pool missing"))?;
            if seq_id == super::ssd_kv::PRIMARY_SEQ_ID && !ssd_kv.has_seq(seq_id) {
                if !self.history.is_empty() {
                    return Err(Error::from_reason(
                        "Qwen4 SSD KV/recurrent frontier mismatch",
                    ));
                }
                ssd_kv.record_tokens(&[token])?;
            } else {
                if ssd_kv.seq_tokens(seq_id) != Some(self.history.as_slice()) {
                    return Err(Error::from_reason(
                        "Qwen4 SSD KV/recurrent frontier mismatch",
                    ));
                }
                ssd_kv.record_seq_tokens(seq_id, &[token])?;
            }
        }
        let pending_ple = if arm_async_ple && !self.in_mtp() {
            let tail = ple::HistoryTail::from_slice(
                &self.history,
                self.config.ngram_size.saturating_sub(1),
            );
            let token_slice = [token];
            self.begin_async_ple_lanes(&[(tail.as_slice(), &token_slice)])?
        } else {
            None
        };
        if pending_ple.is_some() {
            let prefetch_embed = embedding.is_none() && embedding_ahead;
            if prefetch_embed {
                self.prefetch_token_embd_rows(&[token])?;
            }
            if !next.is_empty() {
                self.prefetch_next_window_rows(&[token], next, prefetch_embed)?;
            }
        } else {
            self.prefetch_window_rows(&[token], next, embedding.is_none() && embedding_ahead)?;
        }
        self.check_cancelled()?;
        let row = match embedding {
            Some(e) => e.slice_axis(1, 0, 1)?,
            None => self.embed_token(token)?,
        };
        Ok((
            MxArray::tile(&row, &[1, 1, self.config.hc_count as i32])?,
            pending_ple,
        ))
    }

    /// Whether this decode token keeps its layer inputs: a tentative pass
    /// over a partial store.
    fn keeps_layer_inputs(&self) -> bool {
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(pin) = self.layer_inputs_pin {
            return pin;
        }
        self.device_routes.is_active() && !self.weights.plan.direct
    }

    /// One decode token over every layer and the head.
    fn decode_token(
        &mut self,
        token: u32,
        next: &[u32],
        embedding: Option<&MxArray>,
        embedding_ahead: bool,
        project: bool,
    ) -> Result<MxArray> {
        let head = if project {
            DecodeHead::Logits
        } else {
            DecodeHead::Hidden
        };
        self.decode_token_head(token, next, embedding, embedding_ahead, head)
    }

    fn decode_token_head(
        &mut self,
        token: u32,
        next: &[u32],
        embedding: Option<&MxArray>,
        embedding_ahead: bool,
        head: DecodeHead,
    ) -> Result<MxArray> {
        if self.verification.is_none() {
            self.flush_pending_tree_commit("qwen4::decoder::decode_token")?;
            self.settle_cuda_pending_gdn()?;
            self.settle_metal_pending_gdn()?;
        }
        let LayerPass::Done(out) =
            self.decode_pass_head(token, next, embedding, embedding_ahead, head)?
        else {
            return Err(Error::from_reason(
                "Qwen4 decode pass stopped before its last layer",
            ));
        };
        Ok(out)
    }

    /// `decode_token` that hands back a pass a route miss stopped.
    fn decode_pass_head(
        &mut self,
        token: u32,
        next: &[u32],
        embedding: Option<&MxArray>,
        embedding_ahead: bool,
        head: DecodeHead,
    ) -> Result<LayerPass> {
        let (x, pending_ple) =
            self.begin_decode_token_with_ple(token, next, embedding, embedding_ahead)?;
        self.begin_taps();
        self.layer_inputs = self
            .keeps_layer_inputs()
            .then(|| Vec::with_capacity(self.config.num_hidden_layers));
        let pass = self.decode_layers_head(0, x, token, head, pending_ple)?;
        self.group_streams = Vec::new();
        Ok(pass)
    }

    /// Layers `from..` of the decode token begun by `begin_decode_token`,
    /// on `x`, the stream entering layer `from`, then the head. The caller
    /// gives layers `from..` the caches they held before this token. A
    /// device pass that keeps its layer inputs submits each group's route
    /// entries with it and stops after a group submit once an earlier group's
    /// finished routes name an expert with no slot.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn decode_layers(
        &mut self,
        from: usize,
        x: MxArray,
        token: u32,
        project: bool,
    ) -> Result<LayerPass> {
        let head = if project {
            DecodeHead::Logits
        } else {
            DecodeHead::Hidden
        };
        self.decode_layers_head(from, x, token, head, None)
    }

    fn decode_layers_head(
        &mut self,
        from: usize,
        mut x: MxArray,
        token: u32,
        head: DecodeHead,
        mut pending_ple: Option<ple::PendingPleBatch>,
    ) -> Result<LayerPass> {
        let layers = self.config.num_hidden_layers;
        let submit_span = self.decode_submit_span();
        let defer_final = self.deferred_forward_completion();
        let polls = self.device_routes.tentative().is_some() && self.layer_inputs.is_some();
        #[cfg(any(test, feature = "test-hooks"))]
        let polls = polls && self.after_group_submit != Some(GroupPoll::Never);
        // Route entries [polled, submitted) of this pass were submitted and
        // not yet read.
        let (mut polled, mut submitted) = (0, 0);
        if let Some(inputs) = &mut self.layer_inputs {
            if inputs.len() < from {
                return Err(Error::from_reason(format!(
                    "Qwen4 layer inputs hold no input for layer {from}"
                )));
            }
            inputs.truncate(from);
        }
        let cuda_fast = super::cuda_qwen4_fast_enabled();
        let fuse_fast = cuda_fast
            || (self.gguf() && crate::engine::persistence::compiled_forward_backend_available());
        let cuda_defer_last = self.cuda_deferred_state();
        let pos = self.history.len();
        if from == 0 {
            self.begin_ssd_kv_prefetch_pass(pos, 1)?;
        }
        let loop_res: Result<std::result::Result<(MxArray, Option<MxArray>), usize>> = (|| {
            let mut next_normed: Option<MxArray> = None;
            for i in from..layers {
                self.check_cancelled()?;
                if let Some(inputs) = &mut self.layer_inputs {
                    inputs.push(x.clone());
                    #[cfg(any(test, feature = "test-hooks"))]
                    {
                        self.kept_layer_inputs += 1;
                    }
                }
                #[cfg(any(test, feature = "test-hooks"))]
                if self.stop_before == Some(i) {
                    return Ok(Err(i));
                }
                self.finish_ssd_kv_prefetch_for_layer(i)?;
                let mut cache = std::mem::take(&mut self.caches[i]);
                let (next, carried_normed) = self.layer_with_norm(
                    x,
                    token,
                    i,
                    &mut cache,
                    next_normed.as_ref(),
                    fuse_fast,
                    pending_ple.as_mut(),
                )?;
                self.clear_ssd_kv_layer_ready();
                if pending_ple
                    .as_ref()
                    .is_some_and(ple::PendingPleBatch::is_empty)
                {
                    pending_ple = None;
                }
                #[cfg(any(test, feature = "test-hooks"))]
                if let Some(outputs) = &mut self.layer_outputs {
                    outputs.push((i, next.clone()));
                }
                self.tap_layer(i, std::slice::from_ref(&next))?;
                let last = i + 1 == layers;
                let lookahead_kick_due = self.ssd_kv_lookahead_kick_due(i);
                let mut poll = None;
                if (defer_final || cuda_defer_last) && last {
                    // TrackFastModel and CUDA direct decode return/join at the
                    // final mixer/head with all state/taps in one sync.
                } else if (i + 1) % submit_span != 0 && !last {
                    if self.decode_should_submit(i + 1)
                        || self.ssd_kv_prefetch_pre_wait_submit_due(i)
                        || lookahead_kick_due
                    {
                        #[cfg(any(test, feature = "test-hooks"))]
                        if polls && self.after_group_submit == Some(GroupPoll::Older) {
                            crate::array::synchronize();
                        }
                        let mut group = vec![&next];
                        if let Some(ref normed) = carried_normed {
                            group.push(normed);
                        }
                        if polls && let Some(routes) = self.device_routes.tentative() {
                            poll = Some(submitted);
                            group.extend(routes[submitted..].iter().map(|(_, ids)| ids));
                            submitted = routes.len();
                        }
                        self.submit(&group, "qwen4::decoder::next")?;
                    }
                } else if let Some(ref normed) = carried_normed {
                    MxArray::eval_arrays_with_context(&[&next, normed], "qwen4::decoder::next")?;
                } else {
                    MxArray::eval_arrays_with_context(&[&next], "qwen4::decoder::next")?;
                }
                x = next;
                next_normed = carried_normed;
                self.caches[i] = cache;
                #[cfg(any(test, feature = "test-hooks"))]
                let poll = poll.map(|older| self.pinned_poll(older, submitted));
                if let Some(upto) = poll
                    && self.routes_missed(upto, &mut polled)?
                {
                    return Ok(Err(i + 1));
                }
                if ((i + 1) % submit_span == 0 || last)
                    && !(defer_final && last)
                    && !(cuda_fast && (self.cuda_ar_lazy_logits || (cuda_defer_last && last)))
                {
                    if let Some(adapter) = &mut self.paged {
                        adapter
                            .eval_pending_pool_writes()
                            .map_err(Error::from_reason)?;
                    }
                    if let Some(ssd_kv) = &mut self.ssd_kv {
                        ssd_kv.eval_pending_gpu_writes()?;
                    }
                }
                if lookahead_kick_due {
                    self.kick_pending_ssd_kv_lookahead()?;
                }
            }
            Ok(Ok((x, next_normed)))
        })();
        let (x, next_normed) = match loop_res {
            Ok(Err(at)) => {
                self.abort_ssd_kv_prefetch();
                return Ok(LayerPass::Stopped { at });
            }
            Ok(Ok(done)) => {
                self.finish_ssd_kv_prefetch_pass(true)?;
                done
            }
            Err(err) => {
                self.abort_ssd_kv_prefetch();
                return Err(err);
            }
        };
        self.finish_taps(self.history.len())?;
        self.last_chunk_hidden = vec![x.clone()];
        let (mixed, _) = self.hyper_with_norm_output(&x, next_normed.as_ref())?;
        let out = match head {
            DecodeHead::Hidden => mixed,
            DecodeHead::Logits => self.lm_head_linear(&mixed)?,
            DecodeHead::GreedyArgmax => {
                if let Some(ids) = self.lm_head_greedy(&mixed)? {
                    ids
                } else {
                    self.lm_head_linear(&mixed)?
                        .reshape(&[1, -1])?
                        .argmax(-1, Some(false))?
                }
            }
        };
        if !defer_final {
            if cuda_fast && self.cuda_ar_lazy_logits {
                // `Step::eval_step` submits pending states + pending pool writes +
                // taps + sampled token together via non-blocking `cuda_async_eval`
                // so both flat and paged CUDA AR run with 1 sync/tok.
            } else if cuda_fast {
                let pool_writes = self
                    .paged
                    .as_ref()
                    .map(crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::pending_pool_write_arrays_for_eval)
                    .unwrap_or_default();
                let (ssd_writes, ssd_prefetch) = if let Some(ssd_kv) = self.ssd_kv.as_ref() {
                    (
                        ssd_kv.pending_gpu_write_arrays(),
                        self.pending_ssd_kv_prefetch_arrays(),
                    )
                } else {
                    (Vec::new(), Vec::new())
                };
                let mut completed = vec![&out];
                completed.extend(self.pending_state_arrays());
                completed.extend(pool_writes.iter());
                completed.extend(ssd_writes.iter());
                completed.extend(ssd_prefetch.iter());
                if let Some(taps) = &self.hidden_taps {
                    completed.extend(taps.last_pass_arrays().iter());
                }
                MxArray::eval_arrays_with_context(&completed, "qwen4::decoder::logits")?;
                if let Some(adapter) = self.paged.as_mut() {
                    adapter.mark_pending_pool_writes_submitted();
                }
                if let Some(ssd_kv) = self.ssd_kv.as_mut() {
                    ssd_kv.mark_pending_gpu_writes_submitted();
                }
            } else {
                let ssd_writes = self
                    .ssd_kv
                    .as_ref()
                    .map(super::ssd_kv::SsdKvPool::pending_gpu_write_arrays)
                    .unwrap_or_default();
                let ssd_prefetch = self.pending_ssd_kv_prefetch_arrays();
                let mut completed = vec![&out];
                if let Some(taps) = &self.hidden_taps {
                    completed.extend(taps.last_pass_arrays().iter());
                }
                completed.extend(ssd_writes.iter());
                completed.extend(ssd_prefetch.iter());
                MxArray::eval_arrays_with_context(&completed, "qwen4::decoder::logits")?;
                if let Some(ssd_kv) = self.ssd_kv.as_mut() {
                    ssd_kv.mark_pending_gpu_writes_submitted();
                }
            }
        }
        self.history.push(token);
        Ok(LayerPass::Done(out))
    }
}

#[cfg(test)]
mod layer_weight_keys_tests {
    use super::*;
    use crate::models::qwen4_exp::{gguf, weights};

    fn test_config() -> Config {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/qwen4-exp/config.json");
        let raw: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let mut c = Config::parse(&raw).unwrap();
        c.num_hidden_layers = 4;
        c.full_attention_interval = 4;
        c.layer_types = vec![
            "linear_attention".to_string(),
            "linear_attention".to_string(),
            "linear_attention".to_string(),
            "full_attention".to_string(),
        ];
        c
    }

    #[test]
    fn layer_weight_keys_match_dynamic_gguf_and_safetensors() {
        let cfg = test_config();

        // 1. GGUF without fused GDN tensors.
        let (gg_layers, gg_out_hc, gg_lm) = build_layer_weight_keys(&cfg, true, |_| false);
        assert_eq!(gg_layers.len(), 4);
        assert_eq!(&*gg_lm, "output.weight");
        assert_eq!(&*gg_out_hc.down, "output_hc_down.weight");
        assert_eq!(&*gg_out_hc.up, "output_hc_up.weight");
        assert_eq!(&*gg_out_hc.inject, "output_hc_inject.weight");
        assert_eq!(&*gg_out_hc.norm, "output_hc_norm.weight");

        assert_eq!(&*gg_layers[0].attn_hc.down, "blk.0.hc_attn_down.weight");
        assert_eq!(&*gg_layers[0].attn_hc.up, "blk.0.hc_attn_up.weight");
        assert_eq!(&*gg_layers[0].attn_hc.inject, "blk.0.hc_attn_inject.weight");
        assert_eq!(&*gg_layers[0].attn_hc.norm, "blk.0.hc_attn_norm.weight");
        assert_eq!(&*gg_layers[0].mlp_hc.down, "blk.0.hc_ffn_down.weight");
        assert_eq!(&*gg_layers[0].mlp_hc.up, "blk.0.hc_ffn_up.weight");
        assert_eq!(&*gg_layers[0].mlp_hc.inject, "blk.0.hc_ffn_inject.weight");
        assert_eq!(&*gg_layers[0].mlp_hc.norm, "blk.0.hc_ffn_norm.weight");
        assert_eq!(&*gg_layers[0].moe.router_gate, "blk.0.ffn_gate_inp.weight");
        assert_eq!(
            &*gg_layers[0].moe.shared_gate,
            "blk.0.ffn_gate_inp_shexp.weight"
        );
        assert_eq!(
            [
                &*gg_layers[0].moe.shared_shexp[0],
                &*gg_layers[0].moe.shared_shexp[1],
                &*gg_layers[0].moe.shared_shexp[2],
            ],
            [
                "blk.0.ffn_gate_shexp.weight",
                "blk.0.ffn_up_shexp.weight",
                "blk.0.ffn_down_shexp.weight",
            ]
        );
        match &gg_layers[0].attn {
            LayerAttnKeys::Gdn(g) => {
                assert!(g.fused_qkv_gate.is_none());
                assert!(g.fused_ba.is_none());
                assert_eq!(&*g.qkv, "blk.0.attn_qkv.weight");
                assert_eq!(&*g.z, "blk.0.attn_gate.weight");
                assert_eq!(&*g.a, "blk.0.ssm_alpha.weight");
                assert_eq!(&*g.b, "blk.0.ssm_beta.weight");
                assert_eq!(&*g.a_log, "blk.0.ssm_a");
                assert_eq!(&*g.dt_bias, "blk.0.ssm_dt.bias");
                assert_eq!(&*g.conv1d, "blk.0.ssm_conv1d.weight");
                assert_eq!(&*g.norm, "blk.0.ssm_norm.weight");
                assert_eq!(&*g.out_proj, "blk.0.ssm_out.weight");
            }
            LayerAttnKeys::Qsa(_) => panic!("layer 0 must be GDN"),
        }
        match &gg_layers[3].attn {
            LayerAttnKeys::Qsa(q) => {
                assert_eq!(&*q.q, "blk.3.attn_q.weight");
                assert_eq!(&*q.k, "blk.3.attn_k.weight");
                assert_eq!(&*q.v, "blk.3.attn_v.weight");
                assert_eq!(&*q.o, "blk.3.attn_output.weight");
                assert_eq!(&*q.q_norm, "blk.3.attn_q_norm.weight");
                assert_eq!(&*q.k_norm, "blk.3.attn_k_norm.weight");
                assert_eq!(&*q.iq, "blk.3.indexer.q_proj.weight");
                assert_eq!(&*q.ik, "blk.3.indexer.k_proj.weight");
                assert_eq!(&*q.iq_norm, "blk.3.indexer.q_norm.weight");
                assert_eq!(&*q.ik_norm, "blk.3.indexer.k_norm.weight");
            }
            LayerAttnKeys::Gdn(_) => panic!("layer 3 must be QSA"),
        }

        // 2. GGUF with fused GDN tensors present on layer 1 only.
        let (gg_fused, _, _) = build_layer_weight_keys(&cfg, true, |k| {
            k == "blk.1.attn_qkv_gate.weight" || k == "blk.1.ssm_beta_alpha.weight"
        });
        match &gg_fused[0].attn {
            LayerAttnKeys::Gdn(g) => {
                assert!(g.fused_qkv_gate.is_none());
                assert!(g.fused_ba.is_none());
            }
            LayerAttnKeys::Qsa(_) => panic!("layer 0 must be GDN"),
        }
        match &gg_fused[1].attn {
            LayerAttnKeys::Gdn(g) => {
                assert_eq!(
                    g.fused_qkv_gate.as_deref(),
                    Some("blk.1.attn_qkv_gate.weight")
                );
                assert_eq!(g.fused_ba.as_deref(), Some("blk.1.ssm_beta_alpha.weight"));
            }
            LayerAttnKeys::Qsa(_) => panic!("layer 1 must be GDN"),
        }

        // 3. Safetensors / HF key layout.
        let (hf_layers, hf_out_hc, hf_lm) = build_layer_weight_keys(&cfg, false, |_| true);
        assert_eq!(&*hf_lm, "lm_head.weight");
        assert_eq!(
            &*hf_out_hc.down,
            "hyper_connection_mixer.input_mix_weight_down.weight"
        );
        assert_eq!(
            &*hf_out_hc.up,
            "hyper_connection_mixer.input_mix_weight_up.weight"
        );
        assert_eq!(
            &*hf_out_hc.inject,
            "hyper_connection_mixer.block_inject_weight.weight"
        );
        assert_eq!(&*hf_out_hc.norm, "hyper_connection_mixer.hc_norm.weight");
        assert_eq!(
            &*hf_layers[0].attn_hc.down,
            "layers.0.attn_hyper_connection.input_mix_weight_down.weight"
        );
        assert_eq!(
            &*hf_layers[0].mlp_hc.norm,
            "layers.0.mlp_hyper_connection.hc_norm.weight"
        );
        assert_eq!(&*hf_layers[0].moe.router_gate, "layers.0.mlp.gate.weight");
        assert_eq!(
            &*hf_layers[0].moe.shared_gate,
            "layers.0.mlp.shared_expert_gate.weight"
        );
        assert_eq!(
            [
                &*hf_layers[0].moe.shared_shexp[0],
                &*hf_layers[0].moe.shared_shexp[1],
                &*hf_layers[0].moe.shared_shexp[2],
            ],
            [
                "layers.0.mlp.shared_expert.gate_proj.weight",
                "layers.0.mlp.shared_expert.up_proj.weight",
                "layers.0.mlp.shared_expert.down_proj.weight",
            ]
        );
        match &hf_layers[0].attn {
            LayerAttnKeys::Gdn(g) => {
                assert!(g.fused_qkv_gate.is_none());
                assert!(g.fused_ba.is_none());
                assert_eq!(&*g.qkv, "layers.0.linear_attn.in_proj_qkv.weight");
                assert_eq!(&*g.z, "layers.0.linear_attn.in_proj_z.weight");
                assert_eq!(&*g.a, "layers.0.linear_attn.in_proj_a.weight");
                assert_eq!(&*g.b, "layers.0.linear_attn.in_proj_b.weight");
                assert_eq!(&*g.a_log, "layers.0.linear_attn.A_log");
                assert_eq!(&*g.dt_bias, "layers.0.linear_attn.dt_bias");
                assert_eq!(&*g.conv1d, "layers.0.linear_attn.conv1d.weight");
                assert_eq!(&*g.norm, "layers.0.linear_attn.norm.weight");
                assert_eq!(&*g.out_proj, "layers.0.linear_attn.out_proj.weight");
            }
            LayerAttnKeys::Qsa(_) => panic!("layer 0 must be GDN"),
        }
        match &hf_layers[3].attn {
            LayerAttnKeys::Qsa(q) => {
                assert_eq!(&*q.q, "layers.3.self_attn.q_proj.weight");
                assert_eq!(&*q.k, "layers.3.self_attn.k_proj.weight");
                assert_eq!(&*q.v, "layers.3.self_attn.v_proj.weight");
                assert_eq!(&*q.o, "layers.3.self_attn.o_proj.weight");
                assert_eq!(&*q.q_norm, "layers.3.self_attn.q_norm.weight");
                assert_eq!(&*q.k_norm, "layers.3.self_attn.k_norm.weight");
                assert_eq!(
                    &*q.iqk_hf,
                    "layers.3.self_attn.indexer.index_qk_proj.weight"
                );
                assert_eq!(&*q.iq_norm, "layers.3.self_attn.indexer.q_layernorm.weight");
                assert_eq!(&*q.ik_norm, "layers.3.self_attn.indexer.k_layernorm.weight");
            }
            LayerAttnKeys::Gdn(_) => panic!("layer 3 must be QSA"),
        }
    }

    #[test]
    fn layer_keys_for_returns_none_in_mtp() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/qwen4-exp/model.gguf");
        let store = weights::Store::open_fixture(&path, None).unwrap();
        let config = gguf::config(&store).unwrap();
        let mut dec = Decoder::new(config.clone(), store).unwrap();

        assert!(dec.layer_keys_for(0).is_some());
        assert!(dec.output_hc_keys_for().is_some());
        assert_eq!(dec.lm_head_key_for().map(|k| &**k), Some("output.weight"));
        for i in 0..config.num_hidden_layers {
            if config.linear(i) {
                assert!(dec.gdn_keys_for(i).is_some());
                assert!(dec.qsa_keys_for(i).is_none());
            } else {
                assert!(dec.qsa_keys_for(i).is_some());
                assert!(dec.gdn_keys_for(i).is_none());
            }
        }

        // Scoped MTP (`scope = "mtp."`) must return None so dynamic scoped keys run.
        dec.scope = "mtp.".to_string();
        assert!(dec.layer_keys_for(0).is_none());
        assert!(dec.gdn_keys_for(0).is_none());
        assert!(dec.output_hc_keys_for().is_none());
        assert!(dec.lm_head_key_for().is_none());

        // Inline MTP (`inline_mtp_active = Some(0)`) must also return None.
        dec.scope.clear();
        dec.inline_mtp_active = Some(0);
        assert!(dec.layer_keys_for(0).is_none());
        assert!(dec.output_hc_keys_for().is_none());
        assert!(dec.lm_head_key_for().is_none());
    }
}
