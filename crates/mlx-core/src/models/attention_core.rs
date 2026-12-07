//! Shared paged-attention core for the `LinearProj`-based families
//! (K2-Horizon, LFM2, Nemotron-H).
//!
//! Each family's `forward_paged` used to hand-copy the same sequence:
//! `LinearProj` q/k/v projections → reshape to per-head layout → optional
//! per-head Q/K RMSNorm → optional scalar-offset RoPE → `[B,H,T,D]` →
//! `[B*T,H_kv,D]` paged write → gather/SDPA dispatch → o_proj. The only
//! degrees of freedom across the migrated families are the fields of
//! [`PagedAttentionCore`]:
//!
//! - `qk_norm` — per-head Q/K RMSNorm on `[B,T,H,D]` before the transpose
//!   (LFM2) or none (K2, Nemotron-H).
//! - `rope` — scalar-offset RoPE on `[B,H,T,D]` (K2, LFM2) or none
//!   (Nemotron-H is NoPE).
//! - `kv_io_dtype` — optional cast of the paged K/V chunk and the decode
//!   query at the pool boundary (Nemotron-H's `PAGED_KV_IO_DTYPE`).
//! - `decode_route_hint` — the single-token decode compute route (K2
//!   requests `ForceD128` grouped stripes; the others `Auto`).
//! - `cache_hit_prefill` — how a cache-hit prefill attends once the suffix
//!   is in the pool; see [`CacheHitPrefillRoute`].
//!
//! Families whose skeleton diverges further — sliding windows, gated
//! attention, M-RoPE, decode route policies (muse_glimmer, gemma4,
//! qwen3_5, and the fused-QKV `TransformerBlock` path) — keep their own
//! `forward_paged`; this core is only the step-for-step common skeleton.
//! They still share [`paged_kv_layout`] for the `[B,H,T,D]` →
//! `[B*T,H_kv,D]` conversion, which is byte-identical everywhere.
//!
//! Lives in `models/` (not `transformer/`) because it is parameterized by
//! `LinearProj` (`models::quantized_linear`); `transformer/` has no
//! `models` dependency today and every consumer already imports
//! `transformer::paged_kv_cache_adapter`.

use crate::array::attention::{scaled_dot_product_attention, scaled_dot_product_attention_causal};
use crate::array::mask::create_causal_mask;
use crate::array::{DType, MxArray};
use crate::models::quantized_linear::{LinearProj, MixerResidual, PreparedInt8Prefill};
use crate::nn::{RMSNorm, RoPE};
use crate::transformer::KVCache;
use crate::transformer::paged_kv_cache_adapter::{
    PagedDecodeRouteHint, PagedKVCacheAdapter, SeqId, device_prefill_mpp_builds,
};
use crate::transformer::paged_policy::{
    gather_kv_for_decode_with_route_and_fallback, warn_once_on_sync_fallback, write_kv_chunk,
};
use napi::bindgen_prelude::*;

/// How a cache-hit prefill (`is_prefill && cached_prefix_len > 0`) computes
/// attention once the suffix chunk has been written to the pool. Bridge routes
/// may use paged attention; their SDPA fallback arms share the existing explicit
/// mask.
#[derive(Clone, Copy)]
pub enum CacheHitPrefillRoute {
    /// Gather K/V in the MLX graph for explicit-mask SDPA, falling back to
    /// the synchronous host read only when graph gathering fails.
    GraphSdpa,
    /// Prefer Splash's in-place MPP paged prefill attention
    /// (`PagedKVCacheAdapter::paged_prefill_attention`, zero K/V gather copy
    /// and zero explicit mask) when `batch == 1` and geometry/device are
    /// eligible (`GQA in {4, 6, 8, 16}`, `head_dim in {128, 256}`,
    /// `block_size in {16, 32}`, BF16, `1 <= T <= 2048`, no custom mask).
    /// Falls back seamlessly to `GraphSdpa` (then host `read_kv_range`).
    PagedPrefillMppThenGraphSdpa,
    /// Attempt `gather_kv_for_prefill_chunk` only when `batch == 1` and
    /// the family's runtime `gate` holds; on gate-false or bridge error,
    /// try `gather_kv_for_prefill_sdpa` for graph-SDPA before the
    /// `read_kv_range` host fallback. The gate runs lazily
    /// on this arm only (LFM2's opt-in
    /// `MLX_LFM2_PAGED_PREFILL_PAGED_ATTENTION` flag).
    BridgeIfBatch1ThenGraphSdpa { gate: fn() -> bool },
    /// Attempt the bridge unconditionally: the `[B,H,T,D]` → `[T,H,D]`
    /// squeeze is NOT batch-gated, so `batch != 1` propagates the squeeze
    /// error exactly like the hand-rolled body (Nemotron-H).
    /// Host-read SDPA on bridge error only.
    BridgeUnconditional,
}

/// Error-message labels for [`PagedAttentionCore::forward_paged_batched`]
/// so each family's strings stay byte-identical to its hand-rolled body.
pub(crate) struct BatchedDecodeLabels {
    /// `"{type_name}::forward_paged_batched expects [N,1,H] ..."`.
    pub type_name: &'static str,
    /// `"{family} batched decode ..."` prefix for the flag/position errors.
    pub family: &'static str,
}

/// The shared paged-attention skeleton. Construct per call — all fields
/// are borrows or `Copy` scalars, so this is free.
///
/// Caller contract (unchanged from the hand-rolled bodies):
/// 1. `adapter.record_tokens(&[suffix])` BEFORE `forward_paged` so the
///    cursor is advanced by the chunk; `update_keys_values` enforces
///    alignment.
/// 2. `attn_layer_idx` is the ATTENTION-LAYER ORDINAL into the adapter's
///    `LayerKVPool`, not the absolute decoder index.
/// 3. `x` is already pre-normalized.
pub struct PagedAttentionCore<'a> {
    pub q_proj: &'a LinearProj,
    pub k_proj: &'a LinearProj,
    pub v_proj: &'a LinearProj,
    pub o_proj: &'a LinearProj,
    /// Optional 3-way row-merged `Q|K|V` projection (`[q_dim + 2*kv_dim, H]`).
    /// When `Some`, replaces `q_proj` + `k_proj` + `v_proj` with one projection
    /// and axis-last slices across flat, paged, and batched decode paths.
    pub fused_qkv: Option<&'a LinearProj>,
    /// Optional 2-way row-merged `Q|K` projection (`[q_dim + kv_dim, H]`). Used
    /// when `fused_qkv` is `None` (e.g. mixed-quant GGUF where `v_proj` is
    /// upgraded to Q6_K while `q_proj`/`k_proj` share Q4_K).
    pub fused_qk: Option<&'a LinearProj>,
    /// Optional 2-way row-merged `K|V` projection (`[2*kv_dim, H]`). Used when
    /// `fused_qkv` and `fused_qk` are `None` (e.g. mixed-quant GGUF where
    /// `q_proj` differs from `k_proj`/`v_proj`).
    pub fused_kv: Option<&'a LinearProj>,
    pub num_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    /// SDPA scale (`head_dim^-0.5` for every migrated family).
    pub scale: f64,
    /// Per-head Q/K RMSNorm applied on `[B,T,H,D]` before the transpose
    /// (LFM2). `None` for K2 (`query_key_norm = false`) and Nemotron-H.
    pub qk_norm: Option<(&'a RMSNorm, &'a RMSNorm)>,
    /// Scalar-offset RoPE applied on `[B,H,T,D]` (K2, LFM2). `None` for
    /// NoPE families (Nemotron-H).
    pub rope: Option<&'a RoPE>,
    /// Optional prebuilt `[1]` `Int32` RoPE offset array shared across all
    /// layers in a single `batch == 1` step. When `Some(off)` and `batch == 1`,
    /// [`Self::project_qkv_bhtd`] passes `off` straight to
    /// [`Self::try_fused_qk_norm_rope`] instead of allocating a fresh `[1]`
    /// host-to-MLX array on every layer.
    pub prebuilt_rope_offset: Option<&'a MxArray>,
    /// Optional cast applied to the paged K/V chunk before the pool write
    /// and to the decode query before the gather (Nemotron-H's
    /// `PAGED_KV_IO_DTYPE`). `None` = no cast.
    pub kv_io_dtype: Option<DType>,
    /// Single-token / batched decode compute route (`ForceD128` for K2's
    /// grouped stripes, `Auto` elsewhere — `Auto` is exactly what
    /// `gather_kv_for_decode_graph[_batched]` pass internally).
    pub decode_route_hint: PagedDecodeRouteHint,
    /// Cache-hit prefill route; see [`CacheHitPrefillRoute`].
    pub cache_hit_prefill: CacheHitPrefillRoute,
    pub family: &'static str,
}

/// `[B, H_kv, T, D]` → `[B*T, H_kv, D]` for K and V — the pool layout
/// `update_keys_values*` consume. Byte-identical in every family's
/// hand-rolled body (muse_glimmer and qwen3_5 included), so it is the one
/// piece also shared by the families that keep their own `forward_paged`.
pub(crate) fn paged_kv_layout(
    keys_bhtd: &MxArray,
    values_bhtd: &MxArray,
    batch: i64,
    seq_len: i64,
    num_kv_heads: i64,
    head_dim: i64,
) -> Result<(MxArray, MxArray)> {
    let keys_paged = keys_bhtd.transpose(Some(&[0, 2, 1, 3]))?.reshape(&[
        batch * seq_len,
        num_kv_heads,
        head_dim,
    ])?;
    let values_paged = values_bhtd.transpose(Some(&[0, 2, 1, 3]))?.reshape(&[
        batch * seq_len,
        num_kv_heads,
        head_dim,
    ])?;
    Ok((keys_paged, values_paged))
}

/// Write one paged-layout K/V chunk: prefer the graph-native lazy write so
/// the same-step attention read depends on it through MLX's graph (no
/// per-layer host sync), and fall back to the synchronous write when the
/// flag is off or the native kernel could not place the K/V (a failed
/// native write leaves the pool untouched, so this is not a double-write).
fn paged_kv_write(
    adapter: &mut PagedKVCacheAdapter,
    attn_layer_idx: u32,
    keys_paged: &MxArray,
    values_paged: &MxArray,
    first_logical_position: u32,
    family: &'static str,
) -> Result<()> {
    write_kv_chunk(
        adapter,
        attn_layer_idx,
        keys_paged,
        values_paged,
        first_logical_position,
        family,
    )
    .map_err(Error::from_reason)
}

impl PagedAttentionCore<'_> {
    /// Static precondition check for the fused Q/K RMSNorm + RoPE fast path
    /// (`qk_norm_rope_offsets`). Checked before allocating an `offsets` tensor
    /// so ineligible configurations (NoPE, no QK-norm, `head_dim = 64`,
    /// traditional/YaRN RoPE, or `PreciseF32` norms) pay zero overhead.
    fn can_fuse_qk_norm_rope(&self) -> Option<(&RMSNorm, &RMSNorm, &RoPE)> {
        let (Some((q_norm, k_norm)), Some(rope)) = (self.qk_norm, self.rope) else {
            return None;
        };
        if rope.traditional()
            || rope.has_custom_freqs()
            || !rope.base().is_finite()
            || rope.base() <= 0.0
            || q_norm.eps() != k_norm.eps()
            || q_norm.is_precise_f32()
            || k_norm.is_precise_f32()
            || self.head_dim <= 0
            || self.head_dim % 128 != 0
            || self.head_dim > 4096
            || rope.dims() <= 0
            || rope.dims() % 2 != 0
            || rope.dims() > self.head_dim
        {
            return None;
        }
        Some((q_norm, k_norm, rope))
    }

    /// Attempt the fused Q/K RMSNorm + non-traditional partial RoPE kernel
    /// (`qk_norm_rope_offsets`), mapping `[B, T, HQ/HK, D]` inputs directly to
    /// `[B, HQ/HK, T, D]` outputs in one GPU dispatch.
    ///
    /// Returns `Ok(None)` whenever any kernel precondition is not met or the
    /// active backend declines the launch, so callers fall back seamlessly to
    /// the unfused norm + transpose + RoPE chain.
    pub fn try_fused_qk_norm_rope(
        &self,
        queries_bthd: &MxArray,
        keys_bthd: &MxArray,
        offsets: &MxArray,
    ) -> Result<Option<(MxArray, MxArray)>> {
        let Some((q_norm, k_norm, rope)) = self.can_fuse_qk_norm_rope() else {
            return Ok(None);
        };
        let q_dtype = queries_bthd.dtype()?;
        if !matches!(q_dtype, DType::BFloat16 | DType::Float16 | DType::Float32)
            || keys_bthd.dtype()? != q_dtype
            || q_norm.weight_ref().dtype()? != q_dtype
            || k_norm.weight_ref().dtype()? != q_dtype
            || offsets.dtype()? != DType::Int32
        {
            return Ok(None);
        }
        let q_shape = queries_bthd.shape()?;
        let k_shape = keys_bthd.shape()?;
        if q_shape.len() != 4 || k_shape.len() != 4 {
            return Ok(None);
        }
        let batch = q_shape[0];
        let seq_len = q_shape[1];
        if batch < 1
            || seq_len < 1
            || k_shape[0] != batch
            || k_shape[1] != seq_len
            || q_shape[3] != i64::from(self.head_dim)
            || k_shape[3] != i64::from(self.head_dim)
        {
            return Ok(None);
        }
        // Metal `mlx_qk_norm_rope` requires 1-D int32 `[B]` offsets (while
        // CUDA accepts both 1-D `[B]` and 0-D scalar for `B == 1`). Normalize a
        // scalar offset at `B == 1` to `[1]` so both backends accept it.
        let offsets_1d;
        let offsets_ref = if offsets.ndim()? == 0 && batch == 1 {
            offsets_1d = offsets.reshape(&[1])?;
            &offsets_1d
        } else {
            offsets
        };
        if offsets_ref.ndim()? != 1 || offsets_ref.shape_at(0)? != batch {
            return Ok(None);
        }
        crate::kernels::attention::qk_norm_rope_offsets(
            queries_bthd,
            keys_bthd,
            q_norm.weight_ref(),
            k_norm.weight_ref(),
            offsets_ref,
            q_norm.eps_f32(),
            rope.base(),
            rope.scale(),
            rope.dims(),
        )
    }

    /// Run Q/K/V input projections using `fused_qkv` (1 matmul), `fused_qk`
    /// (1 QK matmul + `v_proj`), `fused_kv` (`q_proj` + 1 KV matmul), or 3
    /// separate matmuls, sharing one [`PreparedInt8Prefill`] quantization of
    /// `x` when `int8_prefill` is true and at least one active projection
    /// supports INT8 prefill.
    fn project_qkv_raw(
        &self,
        x: &MxArray,
        int8_prefill: bool,
    ) -> Result<(MxArray, MxArray, MxArray)> {
        let q_dim = i64::from(self.num_heads * self.head_dim);
        let kv_dim = i64::from(self.num_kv_heads * self.head_dim);
        let pre = if int8_prefill {
            let any_i8 = if let Some(qkv) = self.fused_qkv {
                qkv.supports_int8_prefill()
            } else if let Some(qk) = self.fused_qk {
                qk.supports_int8_prefill() || self.v_proj.supports_int8_prefill()
            } else if let Some(kv) = self.fused_kv {
                self.q_proj.supports_int8_prefill() || kv.supports_int8_prefill()
            } else {
                self.q_proj.supports_int8_prefill()
                    || self.k_proj.supports_int8_prefill()
                    || self.v_proj.supports_int8_prefill()
            };
            if any_i8 {
                PreparedInt8Prefill::try_new(x)?
            } else {
                None
            }
        } else {
            None
        };

        if let Some(qkv) = self.fused_qkv {
            let combined = qkv.forward_int8_prefill_or(x, pre.as_ref())?;
            let last = combined.ndim()? as usize - 1;
            let q = combined.slice_axis(last, 0, q_dim)?;
            let k = combined.slice_axis(last, q_dim, q_dim + kv_dim)?;
            let v = combined.slice_axis(last, q_dim + kv_dim, q_dim + 2 * kv_dim)?;
            return Ok((q, k, v));
        }
        if let Some(qk) = self.fused_qk {
            let combined_qk = qk.forward_int8_prefill_or(x, pre.as_ref())?;
            let last = combined_qk.ndim()? as usize - 1;
            let q = combined_qk.slice_axis(last, 0, q_dim)?;
            let k = combined_qk.slice_axis(last, q_dim, q_dim + kv_dim)?;
            let v = self.v_proj.forward_int8_prefill_or(x, pre.as_ref())?;
            return Ok((q, k, v));
        }
        if let Some(kv) = self.fused_kv {
            let q = self.q_proj.forward_int8_prefill_or(x, pre.as_ref())?;
            let combined_kv = kv.forward_int8_prefill_or(x, pre.as_ref())?;
            let last = combined_kv.ndim()? as usize - 1;
            let k = combined_kv.slice_axis(last, 0, kv_dim)?;
            let v = combined_kv.slice_axis(last, kv_dim, 2 * kv_dim)?;
            return Ok((q, k, v));
        }
        let q = self.q_proj.forward_int8_prefill_or(x, pre.as_ref())?;
        let k = self.k_proj.forward_int8_prefill_or(x, pre.as_ref())?;
        let v = self.v_proj.forward_int8_prefill_or(x, pre.as_ref())?;
        Ok((q, k, v))
    }

    /// Output projection with optional store-residual epilogue and optional
    /// INT8-activation NAX prefill.
    fn project_output(
        &self,
        output: &MxArray,
        residual: Option<MixerResidual<'_>>,
        int8_act: bool,
    ) -> Result<MxArray> {
        if int8_act {
            self.o_proj
                .forward_mixer_output_int8_prefill(output, residual, true)
        } else {
            match residual {
                Some(res) => self.o_proj.forward_mixer_output(output, None, Some(res)),
                None => self.o_proj.forward(output),
            }
        }
    }

    /// Project `x: [B, T, hidden]` into `[B, H, T, D]` Q/K/V with optional
    /// per-head Q/K RMSNorm and optional scalar-offset RoPE. Shared by
    /// [`Self::forward_flat`] and [`Self::forward_paged`].
    pub fn project_qkv_bhtd(
        &self,
        x: &MxArray,
        batch: i64,
        seq_len: i64,
        rope_offset: i32,
        int8_prefill: bool,
    ) -> Result<(MxArray, MxArray, MxArray)> {
        // 1. Q/K/V projections (fused QKV, fused KV, or separate).
        let (queries, keys, values) = self.project_qkv_raw(x, int8_prefill)?;

        let queries_bthd =
            queries.reshape(&[batch, seq_len, self.num_heads as i64, self.head_dim as i64])?;
        let keys_bthd = keys.reshape(&[
            batch,
            seq_len,
            self.num_kv_heads as i64,
            self.head_dim as i64,
        ])?;
        let values_bhtd = values
            .reshape(&[
                batch,
                seq_len,
                self.num_kv_heads as i64,
                self.head_dim as i64,
            ])?
            .transpose(Some(&[0, 2, 1, 3]))?;

        // 2-3. Fused Q/K RMSNorm + transpose + RoPE fast path (falls back
        //      seamlessly when preconditions aren't met). Guard `rope_offset >= 0`
        //      because the Metal kernel computes `uint(t) + offsets[b]`.
        let fused = if rope_offset >= 0 && batch >= 1 && self.can_fuse_qk_norm_rope().is_some() {
            if let (1, Some(prebuilt)) = (batch, self.prebuilt_rope_offset) {
                self.try_fused_qk_norm_rope(&queries_bthd, &keys_bthd, prebuilt)?
            } else {
                let offsets = if batch == 1 {
                    MxArray::from_int32(&[rope_offset], &[1])?
                } else {
                    MxArray::from_int32(&vec![rope_offset; batch as usize], &[batch])?
                };
                self.try_fused_qk_norm_rope(&queries_bthd, &keys_bthd, &offsets)?
            }
        } else {
            None
        };
        let (queries_bhtd, keys_bhtd) = match fused {
            Some(pair) => pair,
            None => {
                let queries = match self.qk_norm {
                    Some((q_norm, _)) => q_norm.forward(&queries_bthd)?,
                    None => queries_bthd,
                };
                let queries_bhtd = queries.transpose(Some(&[0, 2, 1, 3]))?;
                let keys = match self.qk_norm {
                    Some((_, k_norm)) => k_norm.forward(&keys_bthd)?,
                    None => keys_bthd,
                };
                let keys_bhtd = keys.transpose(Some(&[0, 2, 1, 3]))?;
                match self.rope {
                    Some(rope) => (
                        rope.forward(&queries_bhtd, Some(rope_offset))?,
                        rope.forward(&keys_bhtd, Some(rope_offset))?,
                    ),
                    None => (queries_bhtd, keys_bhtd),
                }
            }
        };
        Ok((queries_bhtd, keys_bhtd, values_bhtd))
    }

    /// Flat forward with an optional `KVCache`: `x: [B, T, hidden]` →
    /// `[B, T, hidden]`.
    ///
    /// Reproduces the K2 / LFM2 / Nemotron-H flat `forward` bodies op-for-op.
    /// Intentionally does NOT apply `self.kv_io_dtype` so flat caches stay
    /// dtype-transparent (Nemotron-H's flat cache stores whatever `k_proj` /
    /// `v_proj` produce).
    pub fn forward_flat(
        &self,
        x: &MxArray,
        mask: Option<&MxArray>,
        cache: Option<&mut KVCache>,
    ) -> Result<MxArray> {
        self.forward_flat_with_options(x, mask, cache, None, false)
    }

    /// [`Self::forward_flat`] with optional `o_proj` store-residual epilogue
    /// and optional INT8-activation NAX prefill.
    pub(crate) fn forward_flat_with_options(
        &self,
        x: &MxArray,
        mask: Option<&MxArray>,
        cache: Option<&mut KVCache>,
        residual: Option<MixerResidual<'_>>,
        int8_prefill: bool,
    ) -> Result<MxArray> {
        let batch = x.shape_at(0)?;
        let seq_len = x.shape_at(1)?;
        let offset = cache.as_ref().map_or(0, |c| c.get_offset());
        let int8_act = int8_prefill && seq_len > 1;
        let (queries, keys, values) = self.project_qkv_bhtd(x, batch, seq_len, offset, int8_act)?;

        let (keys, values) = if let Some(c) = cache {
            c.update_and_fetch(&keys, &values)?
        } else {
            (keys, values)
        };

        let output = if let Some(m) = mask {
            scaled_dot_product_attention(&queries, &keys, &values, self.scale, Some(m))?
        } else if seq_len > 1 {
            scaled_dot_product_attention_causal(&queries, &keys, &values, self.scale)?
        } else {
            scaled_dot_product_attention(&queries, &keys, &values, self.scale, None)?
        };

        let output = output.transpose(Some(&[0, 2, 1, 3]))?.reshape(&[
            batch,
            seq_len,
            (self.num_heads * self.head_dim) as i64,
        ])?;
        self.project_output(&output, residual, int8_act)
    }

    /// Single-sequence paged forward: `x: [B, T, hidden]` → `[B, T, hidden]`.
    ///
    /// Reproduces the hand-rolled K2/LFM2/Nemotron bodies op-for-op:
    /// projections → `[B,T,H,D]` reshape → optional Q/K norm → `[B,H,T,D]`
    /// transpose → optional RoPE → paged write → prefill SDPA / cache-hit
    /// route / decode gather → o_proj.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_paged(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        first_logical_position: u32,
        cached_prefix_len: u32,
        is_prefill: bool,
        prefill_mask: Option<&MxArray>,
    ) -> Result<MxArray> {
        self.forward_paged_with_options(
            x,
            adapter,
            attn_layer_idx,
            first_logical_position,
            cached_prefix_len,
            is_prefill,
            prefill_mask,
            None,
            false,
        )
    }

    /// [`Self::forward_paged`] with optional `o_proj` store-residual epilogue
    /// and optional INT8-activation NAX prefill.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_paged_with_options(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        first_logical_position: u32,
        cached_prefix_len: u32,
        is_prefill: bool,
        prefill_mask: Option<&MxArray>,
        residual: Option<MixerResidual<'_>>,
        int8_prefill: bool,
    ) -> Result<MxArray> {
        let batch = x.shape_at(0)?;
        let seq_len = x.shape_at(1)?;
        let int8_act = is_prefill && int8_prefill;

        // 1-3. Projections, optional Q/K norm, [B,H,T,D] layout, optional RoPE.
        let (queries_bhtd, keys_bhtd, values_bhtd) =
            self.project_qkv_bhtd(x, batch, seq_len, first_logical_position as i32, int8_act)?;

        // 4. [B, H_kv, T, D] → [B*T, H_kv, D] for the paged write, with the
        //    optional pool-boundary dtype cast (Nemotron-H).
        let (keys_paged, values_paged) = paged_kv_layout(
            &keys_bhtd,
            &values_bhtd,
            batch,
            seq_len,
            self.num_kv_heads as i64,
            self.head_dim as i64,
        )?;
        let (keys_paged, values_paged) = match self.kv_io_dtype {
            Some(dtype) => (keys_paged.astype(dtype)?, values_paged.astype(dtype)?),
            None => (keys_paged, values_paged),
        };
        paged_kv_write(
            adapter,
            attn_layer_idx,
            &keys_paged,
            &values_paged,
            first_logical_position,
            self.family,
        )?;

        // 5. Attention output, still in [B, H, T, D].
        let attn_bhtd = if is_prefill {
            if cached_prefix_len == 0 {
                // Fresh prefill: in-flight SDPA with internal causal mask.
                if seq_len > 1 {
                    scaled_dot_product_attention_causal(
                        &queries_bhtd,
                        &keys_bhtd,
                        &values_bhtd,
                        self.scale,
                    )?
                } else {
                    scaled_dot_product_attention(
                        &queries_bhtd,
                        &keys_bhtd,
                        &values_bhtd,
                        self.scale,
                        None,
                    )?
                }
            } else {
                self.cache_hit_prefill_attention(
                    x,
                    adapter,
                    attn_layer_idx,
                    &queries_bhtd,
                    batch,
                    seq_len,
                    cached_prefix_len,
                    prefill_mask,
                )?
            }
        } else {
            // Decode: gather full historical K/V via the paged kernel. Both
            // gather variants expect `[1, num_query_heads, head_size]`
            // queries, so reshape from [1, H, 1, D].
            let queries_3d = queries_bhtd.squeeze(Some(&[2]))?.reshape(&[
                1,
                self.num_heads as i64,
                self.head_dim as i64,
            ])?;
            let queries_3d = match self.kv_io_dtype {
                Some(dtype) => queries_3d.astype(dtype)?,
                None => queries_3d,
            };
            // Prefer the graph-native gather (reads the lazy pool arrays
            // through graph dependencies — no per-layer host eval). Fall
            // back to the synchronous gather when it is disabled or
            // unavailable for these inputs.
            let attn_3d = gather_kv_for_decode_with_route_and_fallback(
                adapter,
                attn_layer_idx,
                &queries_3d,
                self.scale as f32,
                1.0,
                self.decode_route_hint,
                /* grouped_stripes */ 0,
                self.family,
            )
            .map_err(Error::from_reason)?;
            // Cast back to x's dtype so the residual stays homogeneous.
            let attn_3d = attn_3d.astype(x.dtype()?)?;
            // [1, H, D] -> [1, H, 1, D] for the standard [B,H,T,D] tail.
            attn_3d.reshape(&[1, self.num_heads as i64, 1, self.head_dim as i64])?
        };

        // 6. [B, H, T, D] -> [B, T, H*D] -> output projection.
        let output = attn_bhtd.transpose(Some(&[0, 2, 1, 3]))?.reshape(&[
            batch,
            seq_len,
            (self.num_heads * self.head_dim) as i64,
        ])?;
        self.project_output(&output, residual, int8_act)
    }

    /// Uniform batched paged decode: `[N, 1, hidden]` rows, one token per
    /// row, one batched native K/V write and one batched gather. No serial
    /// fallback — a genuine N-row wave must share the weight stream, so
    /// this requires the graph-native write and gather flags.
    ///
    /// `labels` keeps each family's error strings byte-identical.
    pub(crate) fn forward_paged_batched(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        rows: &[(SeqId, u32)],
        labels: &BatchedDecodeLabels,
    ) -> Result<MxArray> {
        let shape = x.shape()?;
        if rows.is_empty()
            || shape.as_ref().len() != 3
            || shape[0] != rows.len() as i64
            || shape[1] != 1
        {
            return Err(Error::from_reason(format!(
                "{}::forward_paged_batched expects [N,1,H] for {} rows, got {:?}",
                labels.type_name,
                rows.len(),
                shape.as_ref()
            )));
        }

        let batch = rows.len() as i64;
        // Per-row RoPE offsets are only needed when the family rotates —
        // NoPE families (Nemotron-H) never build the array, matching the
        // hand-rolled bodies.
        let offsets = match self.rope {
            Some(_) => {
                let offsets = rows
                    .iter()
                    .map(|&(seq_id, position)| {
                        i32::try_from(position).map_err(|_| {
                            Error::from_reason(format!(
                                "{} batched decode sequence {seq_id} position {position} \
                                 exceeds i32::MAX",
                                labels.family
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                Some(MxArray::from_int32(&offsets, &[batch])?)
            }
            None => None,
        };
        let seq_ids = rows.iter().map(|&(seq_id, _)| seq_id).collect::<Vec<_>>();

        // Per-head chain: proj (fused QKV / fused KV / separate) -> [N,1,H,D]
        // reshape -> fused (or unfused) Q/K norm + [N,H,1,D] transpose + per-row RoPE.
        let (q_raw, k_raw, v_raw) = self.project_qkv_raw(x, false)?;
        let queries_bthd =
            q_raw.reshape(&[batch, 1, self.num_heads as i64, self.head_dim as i64])?;
        let keys_bthd =
            k_raw.reshape(&[batch, 1, self.num_kv_heads as i64, self.head_dim as i64])?;
        let fused = match offsets.as_ref() {
            Some(offs) => self.try_fused_qk_norm_rope(&queries_bthd, &keys_bthd, offs)?,
            None => None,
        };
        let (queries, keys) = match fused {
            Some(pair) => pair,
            None => {
                let queries = match self.qk_norm {
                    Some((q_norm, _)) => q_norm.forward(&queries_bthd)?,
                    None => queries_bthd,
                };
                let queries = queries.transpose(Some(&[0, 2, 1, 3]))?;
                let queries = match (&self.rope, offsets.as_ref()) {
                    (Some(rope), Some(offsets)) => rope.forward_with_offsets(&queries, offsets)?,
                    _ => queries,
                };

                let keys = match self.qk_norm {
                    Some((_, k_norm)) => k_norm.forward(&keys_bthd)?,
                    None => keys_bthd,
                };
                let keys = keys.transpose(Some(&[0, 2, 1, 3]))?;
                let keys = match (&self.rope, offsets.as_ref()) {
                    (Some(rope), Some(offsets)) => rope.forward_with_offsets(&keys, offsets)?,
                    _ => keys,
                };
                (queries, keys)
            }
        };

        let values = v_raw
            .reshape(&[batch, 1, self.num_kv_heads as i64, self.head_dim as i64])?
            .transpose(Some(&[0, 2, 1, 3]))?;

        // [N, H, 1, D] -> [N, H, D] for the batched paged write/gather;
        // Nemotron-H also casts to the pool IO dtype here.
        let squeeze_io = |t: &MxArray| -> Result<MxArray> {
            let t = t.squeeze(Some(&[2]))?;
            match self.kv_io_dtype {
                Some(dtype) => t.astype(dtype),
                None => Ok(t),
            }
        };
        let queries = squeeze_io(&queries)?;
        let keys = squeeze_io(&keys)?;
        let values = squeeze_io(&values)?;

        adapter
            .update_keys_values_native_batched(attn_layer_idx, &keys, &values, rows)
            .map_err(Error::from_reason)?;
        let attended = adapter
            .gather_kv_for_decode_graph_batched_with_plan(
                attn_layer_idx,
                &queries,
                &seq_ids,
                self.scale as f32,
                /* softcap */ 1.0,
                self.decode_route_hint,
                /* grouped_stripes */ 0,
            )
            .map_err(Error::from_reason)?
            .astype(x.dtype()?)?
            .reshape(&[batch, 1, (self.num_heads * self.head_dim) as i64])?;
        self.o_proj.forward(&attended)
    }

    /// Cache-hit prefill arm: the suffix was just written above, so the
    /// pool's `[0, total_ctx)` covers the full attention context. The
    /// bridge attempt (when routed) reads the pool through MLX graph
    /// dependencies; the fallback gathers K/V in-graph for SDPA
    /// (`gather_kv_for_prefill_sdpa`, `BridgeIfBatch1ThenGraphSdpa` arm
    /// only) before resorting to a synchronous host read + explicit
    /// causal mask + SDPA.
    #[allow(clippy::too_many_arguments)]
    fn cache_hit_prefill_attention(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        queries_bhtd: &MxArray,
        batch: i64,
        seq_len: i64,
        cached_prefix_len: u32,
        prefill_mask: Option<&MxArray>,
    ) -> Result<MxArray> {
        let total_ctx = cached_prefix_len + (seq_len as u32);
        let maybe_paged_attn = match self.cache_hit_prefill {
            CacheHitPrefillRoute::GraphSdpa => None,
            CacheHitPrefillRoute::PagedPrefillMppThenGraphSdpa => {
                let group = if self.num_kv_heads > 0 && self.num_heads % self.num_kv_heads == 0 {
                    self.num_heads / self.num_kv_heads
                } else {
                    0
                };
                let scale_f32 = self.scale as f32;
                let mpp_eligible = batch == 1
                    && prefill_mask.is_none()
                    && seq_len > 0
                    && seq_len <= 2048
                    && matches!(group, 4 | 6 | 8 | 16)
                    && matches!(self.head_dim, 128 | 256)
                    && matches!(adapter.block_size(), 16 | 32)
                    && x.dtype()? == DType::BFloat16
                    && (scale_f32 * (self.head_dim as f32).sqrt() - 1.0).abs() <= 1e-6
                    && device_prefill_mpp_builds();
                if mpp_eligible {
                    // [1, H, T, D] -> [H, T, D] -> [T, H, D], matching `paged_prefill_attention`.
                    let queries_thd = queries_bhtd
                        .squeeze(Some(&[0]))?
                        .transpose(Some(&[1, 0, 2]))?;
                    adapter
                        .paged_prefill_attention(
                            attn_layer_idx,
                            &queries_thd,
                            cached_prefix_len,
                            mlx_paged_attn::prefill_plan::Pass::Prefill,
                            scale_f32,
                        )
                        .inspect_err(|err| {
                            warn_once_on_sync_fallback(
                                self.family,
                                "paged_prefill_attention",
                                attn_layer_idx,
                                err,
                            );
                        })
                        .ok()
                        .map(|attn_thd| {
                            let target_dtype = x.dtype()?;
                            let attn_thd = if attn_thd.dtype()? != target_dtype {
                                attn_thd.astype(target_dtype)?
                            } else {
                                attn_thd
                            };
                            // [T, H, D] -> [H, T, D] -> [1, H, T, D]
                            attn_thd.transpose(Some(&[1, 0, 2]))?.reshape(&[
                                batch,
                                self.num_heads as i64,
                                seq_len,
                                self.head_dim as i64,
                            ])
                        })
                        .transpose()?
                } else {
                    None
                }
            }
            CacheHitPrefillRoute::BridgeIfBatch1ThenGraphSdpa { gate } if batch == 1 && gate() => {
                // [B, H, T, D] -> [H, T, D] -> [T, H, D], matching
                // `PagedKVCacheAdapter::gather_kv_for_prefill_chunk`.
                let queries_paged = queries_bhtd
                    .squeeze(Some(&[0]))?
                    .transpose(Some(&[1, 0, 2]))?;
                adapter
                    .gather_kv_for_prefill_chunk(
                        attn_layer_idx,
                        &queries_paged,
                        cached_prefix_len,
                        self.scale as f32,
                    )
                    .inspect_err(|err| {
                        warn_once_on_sync_fallback(
                            self.family,
                            "prefill_paged_attention",
                            attn_layer_idx,
                            err,
                        );
                    })
                    .ok()
                    .map(|attn_t_h_d| {
                        let target_dtype = x.dtype()?;
                        let attn_t_h_d = attn_t_h_d.astype(target_dtype)?;
                        // [T, H, D] -> [H, T, D] -> [B, H, T, D]
                        attn_t_h_d.transpose(Some(&[1, 0, 2]))?.reshape(&[
                            batch,
                            self.num_heads as i64,
                            seq_len,
                            self.head_dim as i64,
                        ])
                    })
                    .transpose()?
            }
            CacheHitPrefillRoute::BridgeIfBatch1ThenGraphSdpa { .. } => None,
            CacheHitPrefillRoute::BridgeUnconditional => {
                // [B, H, T, D] -> [H, T, D] -> [T, H, D], matching
                // `PagedKVCacheAdapter::gather_kv_for_prefill_chunk`.
                let queries_paged = queries_bhtd
                    .squeeze(Some(&[0]))?
                    .transpose(Some(&[1, 0, 2]))?;
                adapter
                    .gather_kv_for_prefill_chunk(
                        attn_layer_idx,
                        &queries_paged,
                        cached_prefix_len,
                        self.scale as f32,
                    )
                    .ok()
                    .map(|attn_t_h_d| {
                        let target_dtype = x.dtype()?;
                        let attn_t_h_d = attn_t_h_d.astype(target_dtype)?;
                        // [T, H, D] -> [H, T, D] -> [B, H, T, D]
                        attn_t_h_d.transpose(Some(&[1, 0, 2]))?.reshape(&[
                            batch,
                            self.num_heads as i64,
                            seq_len,
                            self.head_dim as i64,
                        ])
                    })
                    .transpose()?
            }
        };

        match maybe_paged_attn {
            Some(attn) => Ok(attn),
            None => {
                let (k_full, v_full) = if matches!(
                    self.cache_hit_prefill,
                    CacheHitPrefillRoute::GraphSdpa
                        | CacheHitPrefillRoute::PagedPrefillMppThenGraphSdpa
                        | CacheHitPrefillRoute::BridgeIfBatch1ThenGraphSdpa { .. }
                ) {
                    adapter
                        .gather_kv_for_prefill_sdpa(attn_layer_idx, total_ctx)
                        .or_else(|err| {
                            warn_once_on_sync_fallback(
                                self.family,
                                "prefill_sdpa_gather",
                                attn_layer_idx,
                                &err,
                            );
                            adapter.read_kv_range(attn_layer_idx, 0, total_ctx)
                        })
                } else {
                    adapter.read_kv_range(attn_layer_idx, 0, total_ctx)
                }
                .map_err(Error::from_reason)?;
                let mask = match prefill_mask {
                    Some(mask) => mask.clone(),
                    None => {
                        create_causal_mask(seq_len as i32, Some(cached_prefix_len as i32), None)?
                    }
                };
                scaled_dot_product_attention(
                    queries_bhtd,
                    &k_full,
                    &v_full,
                    self.scale,
                    Some(&mask),
                )
            }
        }
    }
}
