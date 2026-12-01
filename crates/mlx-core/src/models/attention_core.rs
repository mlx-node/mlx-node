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
pub(crate) enum CacheHitPrefillRoute {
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
pub(crate) struct PagedAttentionCore<'a> {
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
    pub(crate) fn try_fused_qk_norm_rope(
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
    fn project_qkv_bhtd(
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
    pub(crate) fn forward_flat(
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
    pub(crate) fn forward_paged(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accelerator::{ActiveBackend, active_backend};
    use crate::nn::Linear;

    fn make_linear_proj(in_dim: i64, out_dim: i64, dtype: DType, seed: u32) -> LinearProj {
        let len = (out_dim * in_dim) as usize;
        let vals: Vec<f32> = (0..len)
            .map(|i| {
                (((i as u32).wrapping_mul(2654435761).wrapping_add(seed) & 0xFFFF) as f32 / 32768.0
                    - 1.0)
                    * 0.05
            })
            .collect();
        let w = MxArray::from_float32(&vals, &[out_dim, in_dim])
            .unwrap()
            .astype(dtype)
            .unwrap();
        LinearProj::Standard(Linear::from_weights(&w, None).unwrap())
    }

    fn make_rmsnorm(dim: i64, eps: f64, dtype: DType, offset: f32) -> RMSNorm {
        let vals: Vec<f32> = (0..dim as usize)
            .map(|i| 0.85 + ((i as f32 + offset) * 0.17).sin() * 0.3)
            .collect();
        let w = MxArray::from_float32(&vals, &[dim])
            .unwrap()
            .astype(dtype)
            .unwrap();
        RMSNorm::from_weight(&w, Some(eps)).unwrap()
    }

    fn sample_tensor(shape: &[i64], dtype: DType, seed: f32) -> MxArray {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        let vals: Vec<f32> = (0..n)
            .map(|i| ((i as f32 + seed) * 0.31).sin() * 1.75)
            .collect();
        MxArray::from_float32(&vals, shape)
            .unwrap()
            .astype(dtype)
            .unwrap()
    }

    fn read_raw_bits(arr: &MxArray) -> Vec<u32> {
        arr.eval();
        match arr.dtype().unwrap() {
            DType::Float32 => arr
                .to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect(),
            DType::BFloat16 | DType::Float16 => arr
                .to_uint16_native()
                .unwrap()
                .iter()
                .map(|&v| u32::from(v))
                .collect(),
            other => panic!("unexpected dtype {other:?}"),
        }
    }

    fn unfused_qk_norm_rope(
        queries_bthd: &MxArray,
        keys_bthd: &MxArray,
        q_norm: &RMSNorm,
        k_norm: &RMSNorm,
        rope: &RoPE,
        offsets: &MxArray,
        scalar_offset: Option<i32>,
    ) -> (MxArray, MxArray) {
        let q = q_norm
            .forward(queries_bthd)
            .unwrap()
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap();
        let k = k_norm
            .forward(keys_bthd)
            .unwrap()
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap();
        match scalar_offset {
            Some(off) => (
                rope.forward(&q, Some(off)).unwrap(),
                rope.forward(&k, Some(off)).unwrap(),
            ),
            None => (
                rope.forward_with_offsets(&q, offsets).unwrap(),
                rope.forward_with_offsets(&k, offsets).unwrap(),
            ),
        }
    }

    /// Verify fused `qk_norm_rope_offsets` in `PagedAttentionCore` matches the
    /// unfused `RMSNorm -> transpose -> RoPE` chain bit-for-bit at Qwen3-30B-A3B
    /// geometry (`D=128`, `32q/4kv`) across scalar decode (`T=1`), prefill
    /// (`T=16`), and batched per-row decode (`B=4, T=1`).
    #[test]
    fn fused_qk_norm_rope_matches_unfused_bit_exact_qwen3_moe_geometry() {
        const NUM_HEADS: i32 = 32;
        const NUM_KV_HEADS: i32 = 4;
        const HEAD_DIM: i32 = 128;
        const HIDDEN: i64 = 256;
        const EPS: f64 = 1e-6;
        const BASE: f64 = 1_000_000.0;

        let on_gpu = matches!(
            active_backend(),
            ActiveBackend::MetalGpu | ActiveBackend::CudaGpu
        );

        for dtype in [DType::BFloat16, DType::Float16, DType::Float32] {
            let q_proj = make_linear_proj(HIDDEN, i64::from(NUM_HEADS * HEAD_DIM), dtype, 11);
            let k_proj = make_linear_proj(HIDDEN, i64::from(NUM_KV_HEADS * HEAD_DIM), dtype, 23);
            let v_proj = make_linear_proj(HIDDEN, i64::from(NUM_KV_HEADS * HEAD_DIM), dtype, 37);
            let o_proj = make_linear_proj(i64::from(NUM_HEADS * HEAD_DIM), HIDDEN, dtype, 53);
            let q_norm = make_rmsnorm(i64::from(HEAD_DIM), EPS, dtype, 0.0);
            let k_norm = make_rmsnorm(i64::from(HEAD_DIM), EPS, dtype, 1.5);

            for rope_dims in [HEAD_DIM, 64] {
                let rope = RoPE::new(rope_dims, Some(false), Some(BASE), Some(1.0));
                let core = PagedAttentionCore {
                    q_proj: &q_proj,
                    k_proj: &k_proj,
                    v_proj: &v_proj,
                    o_proj: &o_proj,
                    fused_qkv: None,
                    fused_qk: None,
                    fused_kv: None,
                    num_heads: NUM_HEADS,
                    num_kv_heads: NUM_KV_HEADS,
                    head_dim: HEAD_DIM,
                    scale: 1.0 / (HEAD_DIM as f64).sqrt(),
                    qk_norm: Some((&q_norm, &k_norm)),
                    rope: Some(&rope),
                    prebuilt_rope_offset: None,
                    kv_io_dtype: None,
                    decode_route_hint: PagedDecodeRouteHint::Auto,
                    cache_hit_prefill: CacheHitPrefillRoute::GraphSdpa,
                    family: "qwen3_moe",
                };

                // 1. Scalar offset decode (T=1) & prefill (T=16), testing both
                //    1-D `[1]` and 0-D scalar `[]` offsets.
                for (seq_len, rope_offset, scalar_0d) in [
                    (1i64, 0i32, false),
                    (1, 17, true),
                    (16, 0, false),
                    (16, 33, false),
                ] {
                    let q_bthd = sample_tensor(
                        &[1, seq_len, i64::from(NUM_HEADS), i64::from(HEAD_DIM)],
                        dtype,
                        seq_len as f32 + rope_offset as f32,
                    );
                    let k_bthd = sample_tensor(
                        &[1, seq_len, i64::from(NUM_KV_HEADS), i64::from(HEAD_DIM)],
                        dtype,
                        100.0 + seq_len as f32 + rope_offset as f32,
                    );
                    let offsets = if scalar_0d {
                        MxArray::from_int32(&[rope_offset], &[]).unwrap()
                    } else {
                        MxArray::from_int32(&[rope_offset], &[1]).unwrap()
                    };

                    let fused = core
                        .try_fused_qk_norm_rope(&q_bthd, &k_bthd, &offsets)
                        .unwrap();
                    let (q_ref, k_ref) = unfused_qk_norm_rope(
                        &q_bthd,
                        &k_bthd,
                        &q_norm,
                        &k_norm,
                        &rope,
                        &offsets,
                        Some(rope_offset),
                    );
                    if on_gpu {
                        let (q_fused, k_fused) = fused.expect(
                            "try_fused_qk_norm_rope must dispatch on GPU for valid D=128 contract",
                        );
                        assert_eq!(q_fused.dtype().unwrap(), dtype);
                        assert_eq!(k_fused.dtype().unwrap(), dtype);
                        assert_eq!(
                            q_fused.shape().unwrap().as_ref(),
                            &[1, i64::from(NUM_HEADS), seq_len, i64::from(HEAD_DIM)]
                        );
                        assert_eq!(
                            k_fused.shape().unwrap().as_ref(),
                            &[1, i64::from(NUM_KV_HEADS), seq_len, i64::from(HEAD_DIM)]
                        );
                        assert_eq!(
                            read_raw_bits(&q_fused),
                            read_raw_bits(&q_ref),
                            "Q mismatch dtype={dtype:?} T={seq_len} offset={rope_offset} rot={rope_dims}"
                        );
                        assert_eq!(
                            read_raw_bits(&k_fused),
                            read_raw_bits(&k_ref),
                            "K mismatch dtype={dtype:?} T={seq_len} offset={rope_offset} rot={rope_dims}"
                        );
                    }
                }

                // 2. Batched per-row offsets (B=4, T=1) matching forward_paged_batched.
                let batch = 4i64;
                let q_bthd = sample_tensor(
                    &[batch, 1, i64::from(NUM_HEADS), i64::from(HEAD_DIM)],
                    dtype,
                    200.0,
                );
                let k_bthd = sample_tensor(
                    &[batch, 1, i64::from(NUM_KV_HEADS), i64::from(HEAD_DIM)],
                    dtype,
                    300.0,
                );
                let offsets = MxArray::from_int32(&[0, 7, 19, 513], &[batch]).unwrap();
                let fused = core
                    .try_fused_qk_norm_rope(&q_bthd, &k_bthd, &offsets)
                    .unwrap();
                let (q_ref, k_ref) =
                    unfused_qk_norm_rope(&q_bthd, &k_bthd, &q_norm, &k_norm, &rope, &offsets, None);
                if on_gpu {
                    let (q_fused, k_fused) = fused.expect(
                        "try_fused_qk_norm_rope must dispatch on GPU for B=4 per-row offsets",
                    );
                    assert_eq!(
                        q_fused.shape().unwrap().as_ref(),
                        &[batch, i64::from(NUM_HEADS), 1, i64::from(HEAD_DIM)]
                    );
                    assert_eq!(
                        k_fused.shape().unwrap().as_ref(),
                        &[batch, i64::from(NUM_KV_HEADS), 1, i64::from(HEAD_DIM)]
                    );
                    assert_eq!(
                        read_raw_bits(&q_fused),
                        read_raw_bits(&q_ref),
                        "batched Q mismatch dtype={dtype:?} rot={rope_dims}"
                    );
                    assert_eq!(
                        read_raw_bits(&k_fused),
                        read_raw_bits(&k_ref),
                        "batched K mismatch dtype={dtype:?} rot={rope_dims}"
                    );
                }

                // 3. End-to-end project_qkv_bhtd matches unfused projections
                //    both with and without `prebuilt_rope_offset`.
                let x = sample_tensor(&[1, 16, HIDDEN], dtype, 400.0);
                let (q_proj_out, k_proj_out, _) =
                    core.project_qkv_bhtd(&x, 1, 16, 11, false).unwrap();
                let prebuilt_off = MxArray::from_int32(&[11], &[1]).unwrap();
                let core_prebuilt = PagedAttentionCore {
                    prebuilt_rope_offset: Some(&prebuilt_off),
                    ..core
                };
                let (q_pre_out, k_pre_out, _) = core_prebuilt
                    .project_qkv_bhtd(&x, 1, 16, 11, false)
                    .unwrap();
                let q_raw = q_proj
                    .forward(&x)
                    .unwrap()
                    .reshape(&[1, 16, i64::from(NUM_HEADS), i64::from(HEAD_DIM)])
                    .unwrap();
                let k_raw = k_proj
                    .forward(&x)
                    .unwrap()
                    .reshape(&[1, 16, i64::from(NUM_KV_HEADS), i64::from(HEAD_DIM)])
                    .unwrap();
                let (q_ref_e2e, k_ref_e2e) = unfused_qk_norm_rope(
                    &q_raw,
                    &k_raw,
                    &q_norm,
                    &k_norm,
                    &rope,
                    &prebuilt_off,
                    Some(11),
                );
                assert_eq!(read_raw_bits(&q_proj_out), read_raw_bits(&q_ref_e2e));
                assert_eq!(read_raw_bits(&k_proj_out), read_raw_bits(&k_ref_e2e));
                assert_eq!(read_raw_bits(&q_pre_out), read_raw_bits(&q_ref_e2e));
                assert_eq!(read_raw_bits(&k_pre_out), read_raw_bits(&k_ref_e2e));
            }
        }
    }

    #[test]
    fn fused_qk_norm_rope_declines_contract_misses_and_falls_back() {
        let dtype = DType::BFloat16;
        let q_proj = make_linear_proj(128, 256, dtype, 1);
        let k_proj = make_linear_proj(128, 128, dtype, 2);
        let v_proj = make_linear_proj(128, 128, dtype, 3);
        let o_proj = make_linear_proj(256, 128, dtype, 4);
        let q_norm = make_rmsnorm(128, 1e-6, dtype, 0.0);
        let k_norm = make_rmsnorm(128, 1e-6, dtype, 1.0);
        let k_norm_diff_eps = make_rmsnorm(128, 1e-5, dtype, 1.0);
        let mut q_norm_precise = make_rmsnorm(128, 1e-6, dtype, 0.0);
        q_norm_precise.set_precise_f32();
        let q_norm_f32 = make_rmsnorm(128, 1e-6, DType::Float32, 0.0);
        let k_norm_f32 = make_rmsnorm(128, 1e-6, DType::Float32, 1.0);
        let rope = RoPE::new(128, Some(false), Some(10_000.0), Some(1.0));
        let rope_trad = RoPE::new(128, Some(true), Some(10_000.0), Some(1.0));
        let freqs = MxArray::ones(&[64], Some(DType::Float32)).unwrap();
        let rope_custom = RoPE::with_freqs(128, false, freqs, None);

        let q_bthd = sample_tensor(&[1, 4, 2, 128], dtype, 1.0);
        let k_bthd = sample_tensor(&[1, 4, 1, 128], dtype, 2.0);
        let offsets = MxArray::from_int32(&[3], &[1]).unwrap();

        let make_core = |qk_norm, rope, head_dim| PagedAttentionCore {
            q_proj: &q_proj,
            k_proj: &k_proj,
            v_proj: &v_proj,
            o_proj: &o_proj,
            fused_qkv: None,
            fused_qk: None,
            fused_kv: None,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim,
            scale: 1.0 / (head_dim as f64).sqrt(),
            qk_norm,
            rope,
            prebuilt_rope_offset: None,
            kv_io_dtype: None,
            decode_route_hint: PagedDecodeRouteHint::Auto,
            cache_hit_prefill: CacheHitPrefillRoute::GraphSdpa,
            family: "test",
        };

        // No qk_norm, no rope, traditional rope, custom freqs, mismatched eps,
        // precise_f32, head_dim not multiple of 128, mismatched weight dtype.
        assert!(
            make_core(None, Some(&rope), 128)
                .try_fused_qk_norm_rope(&q_bthd, &k_bthd, &offsets)
                .unwrap()
                .is_none()
        );
        assert!(
            make_core(Some((&q_norm, &k_norm)), None, 128)
                .try_fused_qk_norm_rope(&q_bthd, &k_bthd, &offsets)
                .unwrap()
                .is_none()
        );
        assert!(
            make_core(Some((&q_norm, &k_norm)), Some(&rope_trad), 128)
                .try_fused_qk_norm_rope(&q_bthd, &k_bthd, &offsets)
                .unwrap()
                .is_none()
        );
        assert!(
            make_core(Some((&q_norm, &k_norm)), Some(&rope_custom), 128)
                .try_fused_qk_norm_rope(&q_bthd, &k_bthd, &offsets)
                .unwrap()
                .is_none()
        );
        assert!(
            make_core(Some((&q_norm, &k_norm_diff_eps)), Some(&rope), 128)
                .try_fused_qk_norm_rope(&q_bthd, &k_bthd, &offsets)
                .unwrap()
                .is_none()
        );
        assert!(
            make_core(Some((&q_norm_precise, &k_norm)), Some(&rope), 128)
                .try_fused_qk_norm_rope(&q_bthd, &k_bthd, &offsets)
                .unwrap()
                .is_none()
        );
        assert!(
            make_core(Some((&q_norm_f32, &k_norm_f32)), Some(&rope), 128)
                .try_fused_qk_norm_rope(&q_bthd, &k_bthd, &offsets)
                .unwrap()
                .is_none()
        );
        let q_64 = sample_tensor(&[1, 4, 2, 64], dtype, 1.0);
        let k_64 = sample_tensor(&[1, 4, 1, 64], dtype, 2.0);
        let q_norm_64 = make_rmsnorm(64, 1e-6, dtype, 0.0);
        let k_norm_64 = make_rmsnorm(64, 1e-6, dtype, 1.0);
        let rope_64 = RoPE::new(64, Some(false), Some(10_000.0), Some(1.0));
        assert!(
            make_core(Some((&q_norm_64, &k_norm_64)), Some(&rope_64), 64)
                .try_fused_qk_norm_rope(&q_64, &k_64, &offsets)
                .unwrap()
                .is_none()
        );

        // Fallback path in project_qkv_bhtd still works seamlessly when declined.
        let x = sample_tensor(&[1, 4, 128], dtype, 9.0);
        let (q_out, k_out, v_out) = make_core(Some((&q_norm_precise, &k_norm)), Some(&rope), 128)
            .project_qkv_bhtd(&x, 1, 4, 3, false)
            .unwrap();
        assert_eq!(q_out.shape().unwrap().as_ref(), &[1, 2, 4, 128]);
        assert_eq!(k_out.shape().unwrap().as_ref(), &[1, 1, 4, 128]);
        assert_eq!(v_out.shape().unwrap().as_ref(), &[1, 1, 4, 128]);
    }

    fn make_test_paged_adapter(num_kv_heads: u32, head_size: u32) -> PagedKVCacheAdapter {
        let block_size = 16u32;
        let num_blocks = 32u32;
        let pa_config = mlx_paged_attn::PagedAttentionConfig {
            block_size,
            gpu_memory_mb: 256,
            head_size,
            num_kv_heads,
            num_layers: 1,
            max_seq_len: Some(256),
            max_batch_size: Some(4),
        };
        crate::engine::persistence::build_paged_kv_adapter(
            pa_config,
            num_blocks,
            block_size,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
            "attention_core_test",
        )
        .expect("build paged adapter")
    }

    /// Verify `CacheHitPrefillRoute::PagedPrefillMppThenGraphSdpa` matches
    /// `GraphSdpa` AND flat SDPA on a cache-hit multi-chunk prefill at
    /// Qwen3-30B-A3B (`32q/4kv, D=128`, GQA=8) and Qwen3-8B (`32q/8kv, D=128`,
    /// GQA=4) geometries, and falls back cleanly to `GraphSdpa` on ineligible
    /// GQA=2 (`8q/4kv, D=128`).
    #[test]
    fn paged_prefill_mpp_matches_graph_sdpa_and_flat_qwen3_geometries() {
        if !crate::engine::persistence::paged_kv_backend_available() {
            return;
        }
        const HIDDEN: i64 = 256;
        const HEAD_DIM: i32 = 128;
        const EPS: f64 = 1e-6;
        const BASE: f64 = 1_000_000.0;
        const CHUNK1: usize = 24;
        const CHUNK2: usize = 19;
        let dtype = DType::BFloat16;

        for (label, num_heads, num_kv_heads, expect_mpp) in [
            ("qwen3_30b_a3b_32q_4kv", 32i32, 4i32, true),
            ("qwen3_8b_32q_8kv", 32, 8, true),
            ("ineligible_gqa2_8q_4kv", 8, 4, false),
        ] {
            let q_proj = make_linear_proj(HIDDEN, i64::from(num_heads * HEAD_DIM), dtype, 101);
            let k_proj = make_linear_proj(HIDDEN, i64::from(num_kv_heads * HEAD_DIM), dtype, 202);
            let v_proj = make_linear_proj(HIDDEN, i64::from(num_kv_heads * HEAD_DIM), dtype, 303);
            let o_proj = make_linear_proj(i64::from(num_heads * HEAD_DIM), HIDDEN, dtype, 404);
            let q_norm = make_rmsnorm(i64::from(HEAD_DIM), EPS, dtype, 0.0);
            let k_norm = make_rmsnorm(i64::from(HEAD_DIM), EPS, dtype, 1.0);
            let rope = RoPE::new(HEAD_DIM, Some(false), Some(BASE), Some(1.0));

            let x_full = sample_tensor(&[1, (CHUNK1 + CHUNK2) as i64, HIDDEN], dtype, 13.0);
            let x1 = x_full.slice_axis(1, 0, CHUNK1 as i64).unwrap();
            let x2 = x_full
                .slice_axis(1, CHUNK1 as i64, (CHUNK1 + CHUNK2) as i64)
                .unwrap();

            let build_core = |route| PagedAttentionCore {
                q_proj: &q_proj,
                k_proj: &k_proj,
                v_proj: &v_proj,
                o_proj: &o_proj,
                fused_qkv: None,
                fused_qk: None,
                fused_kv: None,
                num_heads,
                num_kv_heads,
                head_dim: HEAD_DIM,
                scale: (HEAD_DIM as f64).powf(-0.5),
                qk_norm: Some((&q_norm, &k_norm)),
                rope: Some(&rope),
                prebuilt_rope_offset: None,
                kv_io_dtype: None,
                decode_route_hint: PagedDecodeRouteHint::ForceD128,
                cache_hit_prefill: route,
                family: "qwen3_moe",
            };

            // 1. Flat SDPA reference (two chunks matching the paged split).
            let mut flat_cache = KVCache::new();
            let flat_core = build_core(CacheHitPrefillRoute::GraphSdpa);
            let _ = flat_core
                .forward_flat(&x1, None, Some(&mut flat_cache))
                .unwrap();
            let flat_out2 = flat_core
                .forward_flat(&x2, None, Some(&mut flat_cache))
                .unwrap();

            // 2. Paged GraphSdpa reference.
            let mut adapter_sdpa = make_test_paged_adapter(num_kv_heads as u32, HEAD_DIM as u32);
            let tokens1: Vec<u32> = (0..CHUNK1 as u32).collect();
            let tokens2: Vec<u32> = (CHUNK1 as u32..(CHUNK1 + CHUNK2) as u32).collect();
            adapter_sdpa
                .prepare_turn(0, &tokens1, (CHUNK1 + CHUNK2) as u32, false, &[], 0, false)
                .unwrap();
            adapter_sdpa.record_tokens(&tokens1).unwrap();
            let _ = flat_core
                .forward_paged(&x1, &mut adapter_sdpa, 0, 0, 0, true, None)
                .unwrap();
            adapter_sdpa.record_tokens(&tokens2).unwrap();
            let sdpa_out2 = flat_core
                .forward_paged(
                    &x2,
                    &mut adapter_sdpa,
                    0,
                    CHUNK1 as u32,
                    CHUNK1 as u32,
                    true,
                    None,
                )
                .unwrap();

            // 3. Paged MPP route (cache-hit / chunk 2).
            let mpp_core = build_core(CacheHitPrefillRoute::PagedPrefillMppThenGraphSdpa);
            let mut adapter_mpp = make_test_paged_adapter(num_kv_heads as u32, HEAD_DIM as u32);
            adapter_mpp
                .prepare_turn(0, &tokens1, (CHUNK1 + CHUNK2) as u32, false, &[], 0, false)
                .unwrap();
            adapter_mpp.record_tokens(&tokens1).unwrap();
            let _ = mpp_core
                .forward_paged(&x1, &mut adapter_mpp, 0, 0, 0, true, None)
                .unwrap();
            adapter_mpp.record_tokens(&tokens2).unwrap();
            let before_launches = adapter_mpp.tile_query_launches();
            let mpp_out2 = mpp_core
                .forward_paged(
                    &x2,
                    &mut adapter_mpp,
                    0,
                    CHUNK1 as u32,
                    CHUNK1 as u32,
                    true,
                    None,
                )
                .unwrap();
            let after_launches = adapter_mpp.tile_query_launches();

            if device_prefill_mpp_builds() {
                if expect_mpp {
                    assert_eq!(
                        after_launches[0] - before_launches[0],
                        1,
                        "{label}: eligible geometry must dispatch Splash MPP paged_prefill_attention"
                    );
                } else {
                    assert_eq!(
                        after_launches, before_launches,
                        "{label}: ineligible geometry must bypass MPP and fall back to GraphSdpa"
                    );
                }
            }

            let mpp_f32 = mpp_out2
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            let sdpa_f32 = sdpa_out2
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            let flat_f32 = flat_out2
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            assert_eq!(mpp_f32.len(), sdpa_f32.len());
            assert_eq!(mpp_f32.len(), flat_f32.len());
            let mut max_vs_sdpa = 0.0f32;
            let mut max_vs_flat = 0.0f32;
            for ((&m, &s), &f) in mpp_f32.iter().zip(sdpa_f32.iter()).zip(flat_f32.iter()) {
                assert!(m.is_finite(), "{label}: non-finite MPP output");
                max_vs_sdpa = max_vs_sdpa.max((m - s).abs());
                max_vs_flat = max_vs_flat.max((m - f).abs());
            }
            assert!(
                max_vs_sdpa <= 2e-2,
                "{label}: MPP vs GraphSdpa max_abs={max_vs_sdpa}"
            );
            assert!(
                max_vs_flat <= 2e-2,
                "{label}: MPP vs flat SDPA max_abs={max_vs_flat}"
            );
        }
    }
}
