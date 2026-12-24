use std::time::Instant;

use crate::array::attention::{scaled_dot_product_attention, scaled_dot_product_attention_causal};
use crate::array::{DType, MxArray};
use crate::inference_trace::{
    elapsed_ms, enabled as inference_trace_enabled, write as write_inference_trace,
};
use crate::nn::rope_scaling::{RopeScaling, rotary_inverse_frequencies};
use crate::nn::{Activations, Linear, RMSNorm, RoPE};
use crate::transformer::KVCache;
use crate::transformer::kv_cache::KvFetch;
use crate::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, SeqId};
use crate::vision::rope_vision::{
    MultimodalRoPE, apply_interleaved_rotary, apply_multimodal_rotary_pos_emb_interleaved,
    select_interleaved_cos_sin,
};
use napi::bindgen_prelude::*;

use super::config::Qwen3_5Config;
use crate::models::quantized_linear::{
    LinearProj, MixerResidual, PreparedInt8Prefill, QuantizedLinear,
};

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn mlx_paged_prefill_scope_arm(
        gate: *mut mlx_sys::mlx_array,
        q_staged: *mut mlx_sys::mlx_array,
        base_committed: i32,
        total_rows: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_size: i32,
    ) -> bool;

    fn mlx_paged_prefill_scope_disarm() -> i32;

    fn mlx_qwen35_paged_qkv_prep_forward(
        q_raw: *mut mlx_sys::mlx_array,
        k_raw: *mut mlx_sys::mlx_array,
        v_raw: *mut mlx_sys::mlx_array,
        wq: *mut mlx_sys::mlx_array,
        wk: *mut mlx_sys::mlx_array,
        slot_mapping: *mut mlx_sys::mlx_array,
        k_pool: *mut mlx_sys::mlx_array,
        v_pool: *mut mlx_sys::mlx_array,
        k_scale: *mut mlx_sys::mlx_array,
        v_scale: *mut mlx_sys::mlx_array,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_size: i32,
        block_size: i32,
        rope_dims: i32,
        rope_offset: i32,
        eps: f32,
        rope_base: f32,
        rope_scale: f32,
        kv_mode: u32,
        out_q_staged: *mut *mut mlx_sys::mlx_array,
        out_k_pool: *mut *mut mlx_sys::mlx_array,
        out_v_pool: *mut *mut mlx_sys::mlx_array,
        out_k_scale: *mut *mut mlx_sys::mlx_array,
        out_v_scale: *mut *mut mlx_sys::mlx_array,
    ) -> bool;
}

/// RAII guard for the thread-local paged prefill scope (`gate` fusion and/or
/// pre-staged queries from `qwen35_qkv_prep`). Always disarms on drop so an
/// error or panic never leaks thread-local state into later calls.
#[cfg(target_os = "macos")]
pub struct PrefillScopeGuard {
    armed: bool,
}

#[cfg(target_os = "macos")]
impl PrefillScopeGuard {
    pub fn arm(
        gate: Option<&MxArray>,
        q_staged: Option<&MxArray>,
        base_committed: i32,
        total_rows: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_size: i32,
    ) -> Self {
        let gate_ptr = gate.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
        let q_staged_ptr = q_staged.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
        let armed = if gate_ptr.is_null() && q_staged_ptr.is_null() {
            false
        } else {
            // SAFETY: input array handles remain live for the duration of the FFI
            // call; the C++ side retains ref-counted copies in thread-local storage.
            unsafe {
                mlx_paged_prefill_scope_arm(
                    gate_ptr,
                    q_staged_ptr,
                    base_committed,
                    total_rows,
                    num_q_heads,
                    num_kv_heads,
                    head_size,
                )
            }
        };
        Self { armed }
    }

    pub fn disarm(mut self) -> i32 {
        if !self.armed {
            return 0;
        }
        self.armed = false;
        // SAFETY: clears thread-local prefill scope and returns fused gate row count.
        unsafe { mlx_paged_prefill_scope_disarm() }
    }
}

#[cfg(target_os = "macos")]
impl Drop for PrefillScopeGuard {
    fn drop(&mut self) {
        if self.armed {
            self.armed = false;
            // SAFETY: clears thread-local prefill scope on early return or unwind.
            unsafe {
                let _ = mlx_paged_prefill_scope_disarm();
            }
        }
    }
}

/// RAII guard for the CUDA thread-local paged prefill gate scope. Always
/// disarms on drop so an error or panic never leaks thread-local state into
/// later calls.
#[cfg(not(target_os = "macos"))]
struct CudaPrefillGateScopeGuard {
    armed: bool,
}

#[cfg(not(target_os = "macos"))]
impl CudaPrefillGateScopeGuard {
    fn arm(
        gate: Option<&MxArray>,
        base_committed: i32,
        total_rows: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_size: i32,
    ) -> Self {
        let Some(gate) = gate else {
            return Self { armed: false };
        };
        // SAFETY: `gate` handle remains live for the duration of the FFI call;
        // the C++ side retains a ref-counted copy in thread-local storage.
        let armed = unsafe {
            mlx_sys::mlx_paged_prefill_gate_scope_arm_cuda(
                gate.as_raw_ptr(),
                base_committed,
                total_rows,
                num_q_heads,
                num_kv_heads,
                head_size,
            )
        };
        Self { armed }
    }

    fn disarm(mut self) -> i32 {
        if !self.armed {
            return 0;
        }
        self.armed = false;
        // SAFETY: clears thread-local prefill gate scope and returns fused row count.
        unsafe { mlx_sys::mlx_paged_prefill_gate_scope_disarm_cuda() }
    }
}

#[cfg(not(target_os = "macos"))]
impl Drop for CudaPrefillGateScopeGuard {
    fn drop(&mut self) {
        if self.armed {
            self.armed = false;
            // SAFETY: clears thread-local prefill gate scope on early return or unwind.
            unsafe {
                let _ = mlx_sys::mlx_paged_prefill_gate_scope_disarm_cuda();
            }
        }
    }
}

/// Rotary position embedding mode for full-attention layers when 3D M-RoPE
/// `position_ids` (`[3, B, T]`) are provided.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RopeMode {
    /// Standard Qwen3.5-VL interleaved 3D M-RoPE across `(temporal, height, width)`.
    #[default]
    MRoPE,
    /// Temporal-only RoPE: all rotary frequencies use axis 0 (`position_ids[0]`),
    /// so image tokens share their temporal axis-0 rotary position while text
    /// tokens remain identical.
    Temporal,
}

/// Explicit attention mask semantics for [`Qwen3_5Attention`].
#[derive(Clone, Copy)]
pub enum AttentionMask<'a> {
    /// Standard explicit SDPA mask passed through verbatim (boolean keep mask
    /// or float additive mask).
    Full(&'a MxArray),
    /// Compact `[B|1, 1, 1, K]` boolean per-key validity mask with implicit
    /// causal + self-diagonal semantics (`causal & (valid | diag)`), avoiding
    /// `O(B * Q * K)` mask materialization on CUDA `D=256` prefill.
    CausalValid(&'a MxArray),
}

#[derive(Clone, Copy)]
enum AttnInput<'a> {
    Normed(&'a MxArray),
    PrequantSym8 { x_i8: &'a MxArray, s_x: &'a MxArray },
}

enum Sym8KvTarget<'a> {
    Merged(&'a QuantizedLinear, i64),
    Split(&'a QuantizedLinear, &'a QuantizedLinear),
}

/// Qwen3.5 full attention with gating and partial RoPE.
///
/// Key differences from standard Qwen3 attention:
/// 1. q_proj outputs 2x width → split into queries + gate
/// 2. Partial RoPE: only rotates `head_dim * partial_rotary_factor` dimensions
/// 3. Output is gated: `o_proj(sdpa_output * sigmoid(gate))`
pub struct Qwen3_5Attention {
    #[cfg(not(feature = "test-hooks"))]
    q_proj: LinearProj, // hidden → num_heads * head_dim * 2 (queries + gate)
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub q_proj: LinearProj,
    #[cfg(not(feature = "test-hooks"))]
    k_proj: LinearProj, // hidden → num_kv_heads * head_dim
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub k_proj: LinearProj,
    #[cfg(not(feature = "test-hooks"))]
    v_proj: LinearProj, // hidden → num_kv_heads * head_dim
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub v_proj: LinearProj,
    #[cfg(not(feature = "test-hooks"))]
    o_proj: LinearProj, // num_heads * head_dim → hidden
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub o_proj: LinearProj,

    #[cfg(not(feature = "test-hooks"))]
    q_norm: RMSNorm, // [head_dim]
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub q_norm: RMSNorm,
    #[cfg(not(feature = "test-hooks"))]
    k_norm: RMSNorm, // [head_dim]
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub k_norm: RMSNorm,

    #[cfg(not(feature = "test-hooks"))]
    rope: RoPE,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub rope: RoPE,
    /// Optional M-RoPE for VLM mode (3D position encoding: temporal, height, width)
    #[cfg(not(feature = "test-hooks"))]
    mrope: Option<MultimodalRoPE>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub mrope: Option<MultimodalRoPE>,
    /// Rotary embedding mode when 3D `position_ids` + `mrope` are active.
    rope_mode: RopeMode,

    num_heads: i32,
    #[cfg(not(feature = "test-hooks"))]
    num_kv_heads: i32,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub num_kv_heads: i32,
    #[cfg(not(feature = "test-hooks"))]
    head_dim: i32,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub head_dim: i32,
    #[cfg(not(feature = "test-hooks"))]
    scale: f32,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub scale: f32,
    is_prism_model: bool,

    /// Pre-transposed, OUTPUT-reordered `[hidden, 2*num_heads*head_dim]`
    /// q_proj weight: block order `[Q_h0..Q_h{H-1}, G_h0..G_h{H-1}]` instead
    /// of the checkpoint's per-head-interleaved order
    /// `[Q_h0,G_h0,Q_h1,G_h1,...]`. Populated once by
    /// `finalize_q_gate_block()` after `q_proj` is loaded; invalidated back
    /// to `None` by any `q_proj` setter.
    ///
    /// When present, `project_q_gate` slices queries/gate as two flat,
    /// row-contiguous halves of one matmul output instead of reshaping to
    /// `[B,T,H,2D]` and slicing per head. The per-head split's `gate` slice
    /// has a `2*head_dim` stride between heads, so `reshape([B,T,H*D])`
    /// fails MLX's `prepare_reshape` free-view check and dispatches a real
    /// strided `copy_gpu_inplace` (`CopyType::General`) Metal kernel on
    /// every call — this cache makes that copy a one-time load-time cost
    /// instead of a per-forward one. Affine and native GGUF K/IQ q_proj store
    /// the same block order directly in their packed operands instead of using
    /// this duplicate dense cache; other quantization modes retain the fallback.
    #[cfg(not(feature = "test-hooks"))]
    q_gate_block_t: Option<MxArray>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub q_gate_block_t: Option<MxArray>,
    /// Reordered `[2*num_heads*head_dim]` q_proj bias matching
    /// `q_gate_block_t`'s column order. `None` when q_proj has no bias.
    #[cfg(not(feature = "test-hooks"))]
    q_gate_block_bias: Option<MxArray>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub q_gate_block_bias: Option<MxArray>,

    /// Packed row-merged `[w_k; w_v]` quantized projection plus the k-row
    /// split point, installed by `finalize_kv_proj()` when both projections
    /// are mergeable quantized linears. `k_proj`/`v_proj` are then swapped
    /// for zero-copy row-slice views (getters/set_weight unaffected), so the
    /// merged buffer is the only resident copy.
    #[cfg(not(feature = "test-hooks"))]
    kv_proj: Option<(LinearProj, i64)>,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub kv_proj: Option<(LinearProj, i64)>,
}

/// The queries one read took, from the adapter's `[bf16, int8]` counters
/// before and after it.
fn queries_taken(before: [u64; 2], after: [u64; 2]) -> &'static str {
    match (after[0] > before[0], after[1] > before[1]) {
        (_, false) => "bf16",
        (false, true) => "int8",
        (true, true) => "bf16+int8",
    }
}

/// What a paged forward reads after storing its rows: one decode token, a
/// prefill chunk (Splash `PagedAttention::addPrefill`) or a verify block
/// (Splash `addVerify`, `kv::verifyAttentionSplits`).
mod paged_pass_vis {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum PagedPass {
        Decode,
        Prefill,
        Verify,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use paged_pass_vis::PagedPass;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use paged_pass_vis::PagedPass;

/// One lane of [`Qwen3_5Attention::forward_paged_wave`]: its sequence, the
/// position of its first verify row and the RoPE position of that row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagedWaveLane {
    pub seq: SeqId,
    pub first_logical_position: u32,
    pub rope_position_offset: i32,
}

/// Store a chunk's rows into the pool, then attend over the pool (Splash
/// `QwenTarget::addPrefillMixer`: `addPrefillStore`, then `addPrefill` for
/// a fresh, first or cache-hit chunk alike). `queries` `[B, T, Hq, D]`,
/// `keys` / `values` `[B, T, Hkv, D]`; returns `[B, T, Hq * D]` in
/// `out_dtype`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
pub fn paged_store_attend(
    adapter: &mut PagedKVCacheAdapter,
    attn_layer_idx: u32,
    first_logical_position: u32,
    pass: PagedPass,
    queries: &MxArray,
    keys: &MxArray,
    values: &MxArray,
    scale: f32,
    out_dtype: DType,
) -> Result<MxArray> {
    paged_store(
        adapter,
        attn_layer_idx,
        first_logical_position,
        pass,
        keys,
        values,
    )?;
    paged_attend(
        adapter,
        attn_layer_idx,
        first_logical_position,
        pass,
        queries,
        scale,
        out_dtype,
    )
}

/// Store a chunk's K/V rows (`[B, T, Hkv, D]`) into the pool (Splash
/// `PagedAttention::addPrefillStore`). On the native route the write is a
/// lazy pool array the adapter holds: a caller that attends nothing after it
/// must evaluate [`PagedKVCacheAdapter::pending_pool_write_arrays`].
pub fn paged_store(
    adapter: &mut PagedKVCacheAdapter,
    attn_layer_idx: u32,
    first_logical_position: u32,
    pass: PagedPass,
    keys: &MxArray,
    values: &MxArray,
) -> Result<()> {
    let batch = keys.shape_at(0)?;
    let seq_len = keys.shape_at(1)?;
    let num_kv_heads = keys.shape_at(2)?;
    let head_dim = keys.shape_at(3)?;
    let keys_paged = keys.reshape(&[batch * seq_len, num_kv_heads, head_dim])?;
    let values_paged = values.reshape(&[batch * seq_len, num_kv_heads, head_dim])?;
    let prefill = pass != PagedPass::Decode;

    let trace_enabled = inference_trace_enabled();
    let inference_info_enabled =
        tracing::enabled!(target: "mlx_core::inference", tracing::Level::INFO);
    let inference_debug_enabled =
        tracing::enabled!(target: "mlx_core::inference", tracing::Level::DEBUG);
    let report_prefill = inference_info_enabled && prefill && attn_layer_idx == 0 && seq_len > 8;
    let write_trace_start = (trace_enabled || inference_debug_enabled).then(Instant::now);
    let write_info_start = report_prefill.then(Instant::now);
    adapter
        .update_keys_values_native(
            attn_layer_idx,
            &keys_paged,
            &values_paged,
            first_logical_position,
        )
        .map_err(napi::Error::from_reason)?;
    if trace_enabled {
        write_inference_trace(format_args!(
            "[MLX_TRACE] qwen3.5-attn paged_kv_write_done \
             layer={} first_position={} seq_len={} path=native elapsed_ms={:.1}",
            attn_layer_idx,
            first_logical_position,
            seq_len,
            write_trace_start.map(elapsed_ms).unwrap_or(0.0)
        ));
    }
    if inference_debug_enabled {
        tracing::debug!(
            target: "mlx_core::inference",
            event = "paged_kv_write_done",
            layer = attn_layer_idx,
            first_position = first_logical_position,
            sequence_tokens = seq_len,
            path = "native",
            elapsed_ms = write_trace_start.map(elapsed_ms).unwrap_or(0.0),
            "paged KV layer write completed"
        );
    }
    if report_prefill {
        tracing::info!(
            target: "mlx_core::inference",
            event = "paged_kv_write_done",
            layer = attn_layer_idx,
            first_position = first_logical_position,
            sequence_tokens = seq_len,
            path = "native",
            elapsed_ms = write_info_start.map(elapsed_ms).unwrap_or(0.0),
            "paged prefill KV write completed"
        );
    }
    Ok(())
}

/// Attend `queries` (`[B, T, Hq, D]`) over the pool rows a [`paged_store`]
/// of the same chunk wrote; returns `[B, T, Hq * D]` in `out_dtype`.
pub fn paged_attend(
    adapter: &mut PagedKVCacheAdapter,
    attn_layer_idx: u32,
    first_logical_position: u32,
    pass: PagedPass,
    queries: &MxArray,
    scale: f32,
    out_dtype: DType,
) -> Result<MxArray> {
    let batch = queries.shape_at(0)?;
    let seq_len = queries.shape_at(1)?;
    let num_heads = queries.shape_at(2)?;
    let head_dim = queries.shape_at(3)?;
    let prefill = pass != PagedPass::Decode;
    let trace_enabled = inference_trace_enabled();
    let inference_info_enabled =
        tracing::enabled!(target: "mlx_core::inference", tracing::Level::INFO);
    let inference_debug_enabled =
        tracing::enabled!(target: "mlx_core::inference", tracing::Level::DEBUG);
    let report_prefill = inference_info_enabled && prefill && attn_layer_idx == 0 && seq_len > 8;

    let attn = match pass {
        PagedPass::Prefill | PagedPass::Verify => {
            if batch != 1 {
                return Err(napi::Error::from_reason(format!(
                    "qwen3.5 paged prefill attention reads one sequence; got batch {batch}"
                )));
            }
            let plan_pass = match pass {
                PagedPass::Verify => mlx_paged_attn::prefill_plan::Pass::Verify,
                _ => mlx_paged_attn::prefill_plan::Pass::Prefill,
            };
            let start = (trace_enabled || report_prefill).then(Instant::now);
            let queries = queries.reshape(&[seq_len, num_heads, head_dim])?;
            let launches = adapter.tile_query_launches();
            let attn = adapter
                .paged_prefill_attention(
                    attn_layer_idx,
                    &queries,
                    first_logical_position,
                    plan_pass,
                    scale,
                )
                .map_err(napi::Error::from_reason)?;
            let query_kind = queries_taken(launches, adapter.tile_query_launches());
            if trace_enabled {
                write_inference_trace(format_args!(
                    "[MLX_TRACE] qwen3.5-attn paged_prefill_attention \
                     layer={} rows={} committed={} pass={:?} queries={} graph_ms={:.1}",
                    attn_layer_idx,
                    seq_len,
                    first_logical_position,
                    plan_pass,
                    query_kind,
                    start.map(elapsed_ms).unwrap_or(0.0)
                ));
            }
            if report_prefill {
                tracing::info!(
                    target: "mlx_core::inference",
                    event = "paged_prefill_attention",
                    layer = attn_layer_idx,
                    rows = seq_len,
                    committed = first_logical_position,
                    pass = ?plan_pass,
                    queries = query_kind,
                    graph_ms = start.map(elapsed_ms).unwrap_or(0.0),
                    "paged prefill attention graph constructed"
                );
            }
            attn
        }
        PagedPass::Decode => {
            // Graph-native paged attention keeps the native K/V write and
            // the attention read in one MLX dependency graph.
            let queries_3d = queries.reshape(&[1, num_heads, head_dim])?;
            let gather_trace_start = (trace_enabled || inference_debug_enabled).then(Instant::now);
            let decode_rows = adapter.decode_query_rows();
            let attn_3d = adapter
                .gather_kv_for_decode_graph(
                    attn_layer_idx,
                    &queries_3d,
                    scale,
                    /* softcap */ 1.0,
                )
                .map_err(napi::Error::from_reason)?;
            if trace_enabled {
                write_inference_trace(format_args!(
                    "[MLX_TRACE] qwen3.5-attn decode_gather_done \
                     layer={} path=graph total_ctx={} queries={} elapsed_ms={:.1}",
                    attn_layer_idx,
                    adapter.current_token_count(),
                    queries_taken(decode_rows, adapter.decode_query_rows()),
                    gather_trace_start.map(elapsed_ms).unwrap_or(0.0)
                ));
            }
            if inference_debug_enabled {
                tracing::debug!(
                    target: "mlx_core::inference",
                    event = "paged_attention_gather_done",
                    layer = attn_layer_idx,
                    path = "graph",
                    context_tokens = adapter.current_token_count(),
                    elapsed_ms = gather_trace_start.map(elapsed_ms).unwrap_or(0.0),
                    "paged attention layer gather completed"
                );
            }
            attn_3d
        }
    };
    attn.astype(out_dtype)?
        .reshape(&[batch, seq_len, num_heads * head_dim])
}

impl Qwen3_5Attention {
    pub(crate) fn clear_cuda_dense_prefill(&self) {
        self.q_proj.clear_cuda_dense_prefill();
        self.k_proj.clear_cuda_dense_prefill();
        self.v_proj.clear_cuda_dense_prefill();
        self.o_proj.clear_cuda_dense_prefill();
        if let Some((merged, _)) = &self.kv_proj {
            merged.clear_cuda_dense_prefill();
        }
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(super) fn paged_attention_operand(
        &self,
        x: &MxArray,
        cache_dtype: Option<DType>,
    ) -> Result<MxArray> {
        self.paged_attention_operand_inner(x, cache_dtype)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn paged_attention_operand(
        &self,
        x: &MxArray,
        cache_dtype: Option<DType>,
    ) -> Result<MxArray> {
        self.paged_attention_operand_inner(x, cache_dtype)
    }

    fn paged_attention_operand_inner(
        &self,
        x: &MxArray,
        cache_dtype: Option<DType>,
    ) -> Result<MxArray> {
        if (self.is_prism_model || self.q_proj.has_hadamard()) && x.dtype()? == DType::Float32 {
            let dtype = cache_dtype
                .filter(|dtype| matches!(dtype, DType::Float16 | DType::BFloat16))
                .ok_or_else(|| {
                    Error::from_reason("prism_hadamard paged attention requires a 16-bit KV cache")
                })?;
            x.astype(dtype)
        } else {
            Ok(x.clone())
        }
    }

    /// Queries, keys and values as the pool takes them: every operand in the
    /// pool's io dtype (Splash io is always bf16). An f16 or f32 residual
    /// stream, or a sym8 checkpoint's f32 norm weights (f32 Q and K beside a
    /// bf16 V), would otherwise reach a pool that writes one element type.
    #[cfg(not(feature = "test-hooks"))]
    pub(super) fn paged_attention_operands(
        &self,
        queries: &MxArray,
        keys: &MxArray,
        values: &MxArray,
        cache_dtype: Option<DType>,
    ) -> Result<(MxArray, MxArray, MxArray)> {
        self.paged_attention_operands_inner(queries, keys, values, cache_dtype)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn paged_attention_operands(
        &self,
        queries: &MxArray,
        keys: &MxArray,
        values: &MxArray,
        cache_dtype: Option<DType>,
    ) -> Result<(MxArray, MxArray, MxArray)> {
        self.paged_attention_operands_inner(queries, keys, values, cache_dtype)
    }

    fn paged_attention_operands_inner(
        &self,
        queries: &MxArray,
        keys: &MxArray,
        values: &MxArray,
        cache_dtype: Option<DType>,
    ) -> Result<(MxArray, MxArray, MxArray)> {
        let queries = self.paged_attention_operand(queries, cache_dtype)?;
        let keys = self.paged_attention_operand(keys, cache_dtype)?;
        let values = self.paged_attention_operand(values, cache_dtype)?;
        let Some(dtype) = cache_dtype else {
            let (q, k, v) = (queries.dtype()?, keys.dtype()?, values.dtype()?);
            if q == k && k == v {
                return Ok((queries, keys, values));
            }
            return Err(Error::from_reason(format!(
                "paged attention operands {q:?}/{k:?}/{v:?} need the pool's io dtype"
            )));
        };
        let cast = |x: MxArray| -> Result<MxArray> {
            if x.dtype()? == dtype {
                Ok(x)
            } else {
                x.astype(dtype)
            }
        };
        Ok((cast(queries)?, cast(keys)?, cast(values)?))
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(super) fn set_prism_model(&mut self, enabled: bool) {
        self.is_prism_model = enabled;
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_prism_model(&mut self, enabled: bool) {
        self.is_prism_model = enabled;
    }

    pub fn new(config: &Qwen3_5Config) -> Result<Self> {
        let hidden_size = config.hidden_size;
        let num_heads = config.num_heads;
        let num_kv_heads = config.num_kv_heads;
        let head_dim = config.head_dim;
        let has_bias = config.attention_bias;

        // q_proj outputs 2x for gating: queries + gate
        let q_proj = Linear::new(
            hidden_size as u32,
            (num_heads * head_dim * 2) as u32,
            Some(has_bias),
        )?;
        let k_proj = Linear::new(
            hidden_size as u32,
            (num_kv_heads * head_dim) as u32,
            Some(has_bias),
        )?;
        let v_proj = Linear::new(
            hidden_size as u32,
            (num_kv_heads * head_dim) as u32,
            Some(has_bias),
        )?;
        let o_proj = Linear::new(
            (num_heads * head_dim) as u32,
            hidden_size as u32,
            Some(has_bias),
        )?;

        let q_norm = RMSNorm::new(head_dim as u32, Some(config.rms_norm_eps))?;
        let k_norm = RMSNorm::new(head_dim as u32, Some(config.rms_norm_eps))?;

        // Partial RoPE: only rotate a fraction of dimensions
        let rope_dims = config.rope_dims();
        let rope = RoPE::yarn(rope_dims, head_dim, config.rope_theta, &config.scaling())?;

        let scale = (head_dim as f32).powf(-0.5);

        Ok(Self {
            q_proj: LinearProj::Standard(q_proj),
            k_proj: LinearProj::Standard(k_proj),
            v_proj: LinearProj::Standard(v_proj),
            o_proj: LinearProj::Standard(o_proj),
            q_norm,
            k_norm,
            rope,
            mrope: None,
            rope_mode: RopeMode::MRoPE,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
            is_prism_model: false,
            q_gate_block_t: None,
            q_gate_block_bias: None,
            kv_proj: None,
        })
    }

    /// Project queries + gate, returning `(queries [B,T,H,D], gate
    /// [B,T,H*D])`.
    ///
    /// Fast path (`finalize_q_gate_block()` installed either the dense cache or
    /// a packed quantized block layout): one projection followed by a single
    /// `split_sections` — zero-copy views instead of two `slice_axis` copy
    /// dispatches. Queries' `[B,T,H,D]` reshape stays a strided view and
    /// materializes only if a downstream kernel requires contiguous input;
    /// gate feeds elementwise ops directly.
    /// Fallback path (unsupported packed formats or an unfinalized projection):
    /// the original per-head reshape+slice, unchanged from before this
    /// split existed. `gate`'s reshape here pays a strided
    /// `copy_gpu_inplace` every call — see `q_gate_block_t`'s doc comment.
    #[cfg(not(feature = "test-hooks"))]
    fn project_q_gate(&self, x: &MxArray, batch: i64, seq_len: i64) -> Result<(MxArray, MxArray)> {
        self.project_q_gate_inner(x, batch, seq_len)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn project_q_gate(
        &self,
        x: &MxArray,
        batch: i64,
        seq_len: i64,
    ) -> Result<(MxArray, MxArray)> {
        self.project_q_gate_inner(x, batch, seq_len)
    }

    fn project_q_gate_inner(
        &self,
        x: &MxArray,
        batch: i64,
        seq_len: i64,
    ) -> Result<(MxArray, MxArray)> {
        let hd = (self.num_heads * self.head_dim) as i64;
        if self.q_gate_block_t.is_some() || self.q_proj.has_q_gate_block_layout() {
            let flat = match (&self.q_gate_block_t, &self.q_gate_block_bias) {
                (Some(w_block_t), Some(bias)) => x.addmm(bias, w_block_t, None, None)?,
                (Some(w_block_t), None) => x.matmul(w_block_t)?,
                (None, _) => self.q_proj.forward(x)?,
            };
            let qg = flat.split_sections(&[hd], 2)?;
            let queries_flat = &qg[0];
            let gate = qg[1].clone();
            let queries = queries_flat.reshape(&[
                batch,
                seq_len,
                self.num_heads as i64,
                self.head_dim as i64,
            ])?;
            Ok((queries, gate))
        } else {
            // Project queries (2x width for gating)
            let q_proj_output = self.q_proj.forward(x)?;

            // Split into queries and gate PER-HEAD (not flat):
            //   reshape to [B, T, num_heads, head_dim*2]
            //   split on last axis → queries [B,T,H,D] and gate [B,T,H,D]
            let q_per_head = q_proj_output.reshape(&[
                batch,
                seq_len,
                self.num_heads as i64,
                (self.head_dim * 2) as i64,
            ])?;
            let queries = q_per_head.slice_axis(3, 0, self.head_dim as i64)?;
            let gate =
                q_per_head.slice_axis(3, self.head_dim as i64, (self.head_dim * 2) as i64)?;
            // Flatten gate for later: [B, T, H, D] → [B, T, H*D]
            let gate = gate.reshape(&[batch, seq_len, hd])?;
            Ok((queries, gate))
        }
    }

    /// Project keys and values. When `finalize_kv_proj` merged the two
    /// quantized projections this is ONE packed matmul plus two axis-2 slices;
    /// otherwise the original two matmuls for incompatible projections.
    #[cfg(not(feature = "test-hooks"))]
    fn project_kv(&self, x: &MxArray) -> Result<(MxArray, MxArray)> {
        self.project_kv_inner(x)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn project_kv(&self, x: &MxArray) -> Result<(MxArray, MxArray)> {
        self.project_kv_inner(x)
    }

    fn project_kv_inner(&self, x: &MxArray) -> Result<(MxArray, MxArray)> {
        if let Some((merged, k_rows)) = &self.kv_proj {
            let kv = merged.forward(x)?; // [B, T, k_dim + v_dim]
            let last = kv.ndim()? as usize - 1;
            let kv_split = kv.split_sections(&[*k_rows], last as i32)?;
            return Ok((kv_split[0].clone(), kv_split[1].clone()));
        }
        Ok((self.k_proj.forward(x)?, self.v_proj.forward(x)?))
    }

    /// One dispatch for heterogeneous quantized Q/gate, K and V. A merged
    /// K/V projection remains one segment, preserving its split-K reduction.
    #[cfg(not(feature = "test-hooks"))]
    fn project_mixer(
        &self,
        x: &MxArray,
        batch: i64,
        seq_len: i64,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
        self.project_mixer_inner(x, batch, seq_len)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn project_mixer(
        &self,
        x: &MxArray,
        batch: i64,
        seq_len: i64,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
        self.project_mixer_inner(x, batch, seq_len)
    }

    fn project_mixer_inner(
        &self,
        x: &MxArray,
        batch: i64,
        seq_len: i64,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
        if let Some(sym8) = self.project_mixer_sym8_cuda(x, batch, seq_len)? {
            return Ok(sym8);
        }
        if let Some(fused) = self.project_mixer_fused(x, batch, seq_len)? {
            return Ok(fused);
        }
        let (queries, gate) = self.project_q_gate(x, batch, seq_len)?;
        let (keys, values) = self.project_kv(x)?;
        Ok((queries, gate, keys, values))
    }

    /// Prefill mixer projection sharing ONE `PreparedInt8Prefill` across
    /// `q_proj` and `kv_proj` (or unmerged `k_proj` + `v_proj`). Falls back to
    /// [`Self::project_mixer`] when off-contract or unsupported.
    fn project_mixer_int8_prefill(
        &self,
        x: &MxArray,
        batch: i64,
        seq_len: i64,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
        let any_i8 = (self.q_gate_block_t.is_none() && self.q_proj.supports_int8_prefill())
            || match &self.kv_proj {
                Some((merged, _)) => merged.supports_int8_prefill(),
                None => self.k_proj.supports_int8_prefill() || self.v_proj.supports_int8_prefill(),
            };
        if !any_i8 {
            return self.project_mixer(x, batch, seq_len);
        }
        let Some(pre) = PreparedInt8Prefill::try_new(x)? else {
            return self.project_mixer(x, batch, seq_len);
        };
        let hd = i64::from(self.num_heads * self.head_dim);
        let (queries, gate) = if self.q_gate_block_t.is_some() {
            self.project_q_gate(x, batch, seq_len)?
        } else if self.q_proj.has_q_gate_block_layout() {
            let flat = self.q_proj.forward_int8_prefill_or(x, Some(&pre))?;
            let qg = flat.split_sections(&[hd], 2)?;
            let queries = qg[0].reshape(&[
                batch,
                seq_len,
                i64::from(self.num_heads),
                i64::from(self.head_dim),
            ])?;
            (queries, qg[1].clone())
        } else {
            let q_proj_output = self.q_proj.forward_int8_prefill_or(x, Some(&pre))?;
            let q_per_head = q_proj_output.reshape(&[
                batch,
                seq_len,
                i64::from(self.num_heads),
                i64::from(self.head_dim * 2),
            ])?;
            let queries = q_per_head.slice_axis(3, 0, i64::from(self.head_dim))?;
            let gate = q_per_head
                .slice_axis(3, i64::from(self.head_dim), i64::from(self.head_dim * 2))?
                .reshape(&[batch, seq_len, hd])?;
            (queries, gate)
        };
        let (keys, values) = if let Some((merged, k_rows)) = &self.kv_proj {
            let kv = merged.forward_int8_prefill_or(x, Some(&pre))?;
            let last = kv.ndim()? as usize - 1;
            let kv_split = kv.split_sections(&[*k_rows], last as i32)?;
            (kv_split[0].clone(), kv_split[1].clone())
        } else {
            (
                self.k_proj.forward_int8_prefill_or(x, Some(&pre))?,
                self.v_proj.forward_int8_prefill_or(x, Some(&pre))?,
            )
        };
        Ok((queries, gate, keys, values))
    }

    /// Prefill K/V projection sharing ONE `PreparedInt8Prefill` across
    /// `kv_proj` or unmerged `k_proj` + `v_proj`.
    fn project_kv_int8_prefill(&self, x: &MxArray) -> Result<(MxArray, MxArray)> {
        let any_i8 = match &self.kv_proj {
            Some((merged, _)) => merged.supports_int8_prefill(),
            None => self.k_proj.supports_int8_prefill() || self.v_proj.supports_int8_prefill(),
        };
        if !any_i8 {
            return self.project_kv(x);
        }
        let Some(pre) = PreparedInt8Prefill::try_new(x)? else {
            return self.project_kv(x);
        };
        if let Some((merged, k_rows)) = &self.kv_proj {
            let kv = merged.forward_int8_prefill_or(x, Some(&pre))?;
            let last = kv.ndim()? as usize - 1;
            let kv_split = kv.split_sections(&[*k_rows], last as i32)?;
            return Ok((kv_split[0].clone(), kv_split[1].clone()));
        }
        Ok((
            self.k_proj.forward_int8_prefill_or(x, Some(&pre))?,
            self.v_proj.forward_int8_prefill_or(x, Some(&pre))?,
        ))
    }

    /// Resolve the CUDA Sym8 mixer projections (`q_proj` + `kv_proj` or
    /// `k_proj`/`v_proj`) when all are `Sym8` with compatible Hadamard transforms.
    fn sym8_mixer_targets(&self) -> Result<Option<(&QuantizedLinear, Sym8KvTarget<'_>)>> {
        if !crate::accelerator::cuda_sym8_available() || self.q_gate_block_t.is_some() {
            return Ok(None);
        }
        let Some(q_ql) = self.q_proj.as_quantized() else {
            return Ok(None);
        };
        if !q_ql.is_sym8() || q_ql.hadamard().is_some_and(|h| h.gdn_permutation.is_some()) {
            return Ok(None);
        }
        let kv_target = match &self.kv_proj {
            Some((merged, k_rows)) => {
                let Some(kv_ql) = merged.as_quantized() else {
                    return Ok(None);
                };
                if !kv_ql.is_sym8() || !q_ql.sym8_hadamard_compatible_with(kv_ql)? {
                    return Ok(None);
                }
                Sym8KvTarget::Merged(kv_ql, *k_rows)
            }
            None => {
                let (Some(k_ql), Some(v_ql)) =
                    (self.k_proj.as_quantized(), self.v_proj.as_quantized())
                else {
                    return Ok(None);
                };
                if !k_ql.is_sym8()
                    || !v_ql.is_sym8()
                    || !q_ql.sym8_hadamard_compatible_with(k_ql)?
                    || !q_ql.sym8_hadamard_compatible_with(v_ql)?
                {
                    return Ok(None);
                }
                Sym8KvTarget::Split(k_ql, v_ql)
            }
        };
        Ok(Some((q_ql, kv_target)))
    }

    /// Whether this attention layer can consume pre-quantized `(x_i8, s_x)`
    /// from a fused `(Add +) RMSNorm + Hadamard-1024 + INT8 quant` kernel on
    /// CUDA, returning the shared `signs` (`Option<&MxArray>`) when eligible.
    pub(crate) fn can_fuse_norm_sym8_cuda(&self) -> Result<Option<Option<&MxArray>>> {
        Ok(self
            .sym8_mixer_targets()?
            .map(|(q_ql, _)| q_ql.sym8_signs()))
    }

    #[allow(clippy::too_many_arguments)]
    fn project_mixer_sym8_from_targets(
        &self,
        q_ql: &QuantizedLinear,
        kv_target: Sym8KvTarget<'_>,
        x_i8: &MxArray,
        s_x: &MxArray,
        batch: i64,
        seq_len: i64,
        out_dtype: DType,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
        let prefix = [batch, seq_len];
        let q_out = q_ql.forward_prequantized_sym8(x_i8, s_x, &prefix, out_dtype)?;
        let hd = i64::from(self.num_heads * self.head_dim);
        let (queries, gate) = if q_ql.has_q_gate_block_layout() {
            let qg = q_out.split_sections(&[hd], 2)?;
            let queries = qg[0].reshape(&[
                batch,
                seq_len,
                i64::from(self.num_heads),
                i64::from(self.head_dim),
            ])?;
            (queries, qg[1].clone())
        } else {
            let q_per_head = q_out.reshape(&[
                batch,
                seq_len,
                i64::from(self.num_heads),
                i64::from(self.head_dim * 2),
            ])?;
            let queries = q_per_head.slice_axis(3, 0, i64::from(self.head_dim))?;
            let gate = q_per_head
                .slice_axis(3, i64::from(self.head_dim), i64::from(self.head_dim * 2))?
                .reshape(&[batch, seq_len, hd])?;
            (queries, gate)
        };

        let (keys, values) = match kv_target {
            Sym8KvTarget::Merged(kv_ql, k_rows) => {
                let kv = kv_ql.forward_prequantized_sym8(x_i8, s_x, &prefix, out_dtype)?;
                let kv_split = kv.split_sections(&[k_rows], 2)?;
                (kv_split[0].clone(), kv_split[1].clone())
            }
            Sym8KvTarget::Split(k_ql, v_ql) => (
                k_ql.forward_prequantized_sym8(x_i8, s_x, &prefix, out_dtype)?,
                v_ql.forward_prequantized_sym8(x_i8, s_x, &prefix, out_dtype)?,
            ),
        };

        Ok((queries, gate, keys, values))
    }

    /// CUDA Sym8 fast path for [`Self::project_mixer`]: quantizes `x` (with its
    /// optional Hadamard-1024 rotation) once and reuses `(x_i8, s_x)` across
    /// `q_proj` and `kv_proj` (or unmerged `k_proj` / `v_proj`).
    fn project_mixer_sym8_cuda(
        &self,
        x: &MxArray,
        batch: i64,
        seq_len: i64,
    ) -> Result<Option<(MxArray, MxArray, MxArray, MxArray)>> {
        let Some((q_ql, kv_target)) = self.sym8_mixer_targets()? else {
            return Ok(None);
        };
        let shape = x.shape()?;
        if shape.len() != 3 || shape[0] != batch || shape[1] != seq_len {
            return Ok(None);
        }
        let k = shape[2];
        let m = batch * seq_len;
        if m == 0 {
            return Ok(None);
        }
        let out_dtype = x.dtype()?;
        let x_2d = x.reshape(&[m, k])?;
        let (x_i8, s_x) = crate::kernels::sym8::hadamard_quant_int8(&x_2d, q_ql.sym8_signs())?;
        self.project_mixer_sym8_from_targets(
            q_ql, kv_target, &x_i8, &s_x, batch, seq_len, out_dtype,
        )
        .map(Some)
    }

    fn project_mixer_prequant_sym8_cuda(
        &self,
        x_i8: &MxArray,
        s_x: &MxArray,
        batch: i64,
        seq_len: i64,
        out_dtype: DType,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
        let Some((q_ql, kv_target)) = self.sym8_mixer_targets()? else {
            return Err(Error::from_reason(
                "Qwen3_5Attention::project_mixer_prequant_sym8_cuda called on non-Sym8 layer",
            ));
        };
        self.project_mixer_sym8_from_targets(q_ql, kv_target, x_i8, s_x, batch, seq_len, out_dtype)
    }

    /// [`Self::project_mixer`]'s one-dispatch route, `None` where it does not
    /// apply.
    fn project_mixer_fused(
        &self,
        x: &MxArray,
        batch: i64,
        seq_len: i64,
    ) -> Result<Option<(MxArray, MxArray, MxArray, MxArray)>> {
        if self.q_proj.has_q_gate_block_layout() {
            let fused = if let Some((merged, _)) = &self.kv_proj {
                crate::models::quantized_linear::mixed_projection_forward(
                    x,
                    &[&self.q_proj, merged],
                )?
            } else {
                crate::models::quantized_linear::mixed_projection_forward(
                    x,
                    &[&self.q_proj, &self.k_proj, &self.v_proj],
                )?
            };
            if let Some(outputs) = fused {
                let hd = i64::from(self.num_heads * self.head_dim);
                let qg = outputs[0].split_sections(&[hd], 2)?;
                let queries = qg[0].reshape(&[
                    batch,
                    seq_len,
                    i64::from(self.num_heads),
                    i64::from(self.head_dim),
                ])?;
                let (keys, values) = if let Some((_, k_rows)) = &self.kv_proj {
                    let kv = outputs[1].split_sections(&[*k_rows], 2)?;
                    (kv[0].clone(), kv[1].clone())
                } else {
                    (outputs[1].clone(), outputs[2].clone())
                };
                return Ok(Some((queries, qg[1].clone(), keys, values)));
            }
        }
        Ok(None)
    }

    /// Merge `k_proj` + `v_proj` into one packed quantized projection when both
    /// are merge-compatible (`LinearProj::concat_rows`). The originals are
    /// replaced by row-slice views of the merged buffer, so per-projection
    /// getters and the unfused forwards stay correct. Dense or mixed-format
    /// pairs keep the two-matmul path. Idempotent.
    pub fn finalize_kv_proj(&mut self) -> Result<()> {
        if self.kv_proj.is_some() {
            return Ok(());
        }
        if let Some(merged) = self.k_proj.concat_rows(&self.v_proj)? {
            let k_rows = self.k_proj.packed_out_features()?;
            let v_rows = self.v_proj.packed_out_features()?;
            // Preserve calibration keys for consumers of individual views.
            let k_key = self.k_proj.amax_key().map(str::to_owned);
            let v_key = self.v_proj.amax_key().map(str::to_owned);
            self.k_proj = merged.slice_rows(0, k_rows)?.with_amax_key(k_key);
            self.v_proj = merged
                .slice_rows(k_rows, k_rows + v_rows)?
                .with_amax_key(v_key);
            self.kv_proj = Some((merged, k_rows));
        }
        Ok(())
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn has_q_gate_block_layout(&self) -> bool {
        self.q_proj.has_q_gate_block_layout()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn has_q_gate_block_layout(&self) -> bool {
        self.q_proj.has_q_gate_block_layout()
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn has_merged_kv_proj(&self) -> bool {
        self.kv_proj.is_some()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn has_merged_kv_proj(&self) -> bool {
        self.kv_proj.is_some()
    }

    pub(crate) fn q_proj_has_settled_cuda_host_storage(&self) -> bool {
        self.q_proj.has_settled_cuda_host_storage()
    }

    pub(crate) fn kv_proj_has_settled_cuda_host_storage(&self) -> bool {
        self.k_proj.has_settled_cuda_host_storage() || self.v_proj.has_settled_cuda_host_storage()
    }

    /// Test-only: exercise all installed attention projections (`q_proj`,
    /// `k_proj`, `v_proj`, `o_proj`, including Sym8 fused mixer and q/gate
    /// block / merged KV layouts) without invoking cuDNN SDPA.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn forward_projections_no_sdpa(
        &self,
        x: &MxArray,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray, MxArray)> {
        let batch = x.shape_at(0)?;
        let seq_len = x.shape_at(1)?;
        let (q, gate, k, v) = self.project_mixer(x, batch, seq_len)?;
        let o = self.o_proj.forward(x)?;
        Ok((q, gate, k, v, o))
    }

    /// Forward pass.
    ///
    /// # Arguments
    /// * `x` - Input [B, T, hidden_size]
    /// * `mask` - Attention mask (causal)
    /// * `cache` - Optional KVCache for incremental generation
    /// * `position_ids` - Optional [3, B, T] M-RoPE positions for VLM mode.
    ///   When None, uses scalar offset from KVCache (standard text-only behavior).
    ///
    /// # Returns
    /// Output [B, T, hidden_size]
    pub fn forward(
        &self,
        x: &MxArray,
        mask: Option<&MxArray>,
        cache: Option<&mut KVCache>,
        position_ids: Option<&MxArray>,
    ) -> Result<MxArray> {
        self.forward_impl(
            AttnInput::Normed(x),
            mask.map(AttentionMask::Full),
            cache,
            position_ids,
            None,
        )
    }

    /// Internal variant of [`Self::forward`] with explicit [`AttentionMask`]
    /// semantics (such as compact `CausalValid` right-padded prefill masks).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn forward_with_mask(
        &self,
        x: &MxArray,
        mask: Option<AttentionMask<'_>>,
        cache: Option<&mut KVCache>,
        position_ids: Option<&MxArray>,
    ) -> Result<MxArray> {
        self.forward_impl(AttnInput::Normed(x), mask, cache, position_ids, None)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn forward_with_mask(
        &self,
        x: &MxArray,
        mask: Option<AttentionMask<'_>>,
        cache: Option<&mut KVCache>,
        position_ids: Option<&MxArray>,
    ) -> Result<MxArray> {
        self.forward_impl(AttnInput::Normed(x), mask, cache, position_ids, None)
    }

    /// CUDA Sym8 pre-quantized variant of [`Self::forward_with_mask`] consuming
    /// `(x_i8, s_x)` directly from `sym8::add_rmsnorm_hadamard_quant`.
    pub(crate) fn forward_with_mask_prequant_sym8(
        &self,
        x_i8: &MxArray,
        s_x: &MxArray,
        mask: Option<AttentionMask<'_>>,
        cache: Option<&mut KVCache>,
        position_ids: Option<&MxArray>,
    ) -> Result<MxArray> {
        self.forward_impl(
            AttnInput::PrequantSym8 { x_i8, s_x },
            mask,
            cache,
            position_ids,
            None,
        )
    }

    /// Tree-verification variant of [`Self::forward`] with per-node RoPE depths
    /// and ancestor-bitmask SDPA.
    pub(crate) fn forward_tree(
        &self,
        x: &MxArray,
        mask: Option<&MxArray>,
        cache: Option<&mut KVCache>,
        position_ids: Option<&MxArray>,
        tree: Option<&super::verify_tree::TreeDeviceViews>,
    ) -> Result<MxArray> {
        self.forward_impl(
            AttnInput::Normed(x),
            mask.map(AttentionMask::Full),
            cache,
            position_ids,
            tree,
        )
    }

    /// CUDA Sym8 pre-quantized variant of [`Self::forward_tree`] consuming
    /// `(x_i8, s_x)` directly from `sym8::add_rmsnorm_hadamard_quant`.
    pub(crate) fn forward_tree_prequant_sym8(
        &self,
        x_i8: &MxArray,
        s_x: &MxArray,
        mask: Option<&MxArray>,
        cache: Option<&mut KVCache>,
        position_ids: Option<&MxArray>,
        tree: Option<&super::verify_tree::TreeDeviceViews>,
    ) -> Result<MxArray> {
        self.forward_impl(
            AttnInput::PrequantSym8 { x_i8, s_x },
            mask.map(AttentionMask::Full),
            cache,
            position_ids,
            tree,
        )
    }

    /// Prefill tail pruning (non-final chunk, final FullAttn layer):
    /// updates the KV cache for all rows and skips Q/SDPA/gate/O completely.
    pub(crate) fn forward_kv_only(&self, x: &MxArray, cache: Option<&mut KVCache>) -> Result<()> {
        let Some(c) = cache else {
            return Ok(());
        };
        let batch = x.shape_at(0)?;
        let seq_len = x.shape_at(1)?;
        let (keys, values) = self.project_kv(x)?;
        let keys = keys.reshape(&[
            batch,
            seq_len,
            self.num_kv_heads as i64,
            self.head_dim as i64,
        ])?;
        let values = values.reshape(&[
            batch,
            seq_len,
            self.num_kv_heads as i64,
            self.head_dim as i64,
        ])?;
        let keys = self.k_norm.forward(&keys)?;
        let offset = c.get_offset();
        let k_t = keys.transpose(Some(&[0, 2, 1, 3]))?;
        let keys = self.rope.forward(&k_t, Some(offset))?;
        let values = values.transpose(Some(&[0, 2, 1, 3]))?;
        let _ = c.update_and_fetch(&keys, &values)?;
        Ok(())
    }

    /// Prefill tail pruning (final chunk, final FullAttn layer):
    /// updates the KV cache for all rows, then runs Q/SDPA/gate/O on ONLY the
    /// last row `[B, 1, hidden]`.
    pub(crate) fn forward_last_row_prefill(
        &self,
        x: &MxArray,
        cache: Option<&mut KVCache>,
    ) -> Result<MxArray> {
        let batch = x.shape_at(0)?;
        let seq_len = x.shape_at(1)?;
        let offset = cache.as_ref().map_or(0, |c| c.get_offset());
        let (keys, values) = self.project_kv(x)?;
        let keys = keys.reshape(&[
            batch,
            seq_len,
            self.num_kv_heads as i64,
            self.head_dim as i64,
        ])?;
        let values = values.reshape(&[
            batch,
            seq_len,
            self.num_kv_heads as i64,
            self.head_dim as i64,
        ])?;
        let keys = self.k_norm.forward(&keys)?;
        let k_t = keys.transpose(Some(&[0, 2, 1, 3]))?;
        let keys = self.rope.forward(&k_t, Some(offset))?;
        let values = values.transpose(Some(&[0, 2, 1, 3]))?;
        let (keys, values) = if let Some(c) = cache {
            c.update_and_fetch(&keys, &values)?
        } else {
            (keys, values)
        };

        let x_last = x.slice_axis(1, seq_len - 1, seq_len)?;
        let (queries, gate) = self.project_q_gate(&x_last, batch, 1)?;
        let queries = self.q_norm.forward(&queries)?;
        let q_t = queries.transpose(Some(&[0, 2, 1, 3]))?;
        let last_offset = offset + (seq_len as i32) - 1;
        let queries = self.rope.forward(&q_t, Some(last_offset))?;
        let output =
            scaled_dot_product_attention(&queries, &keys, &values, self.scale as f64, None)?;
        let output = output.transpose(Some(&[0, 2, 1, 3]))?;
        let output = output.reshape(&[batch, 1, (self.num_heads * self.head_dim) as i64])?;
        let gated_output = Activations::sigmoid_mul_compiled(&gate, &output)?;
        self.o_proj.forward(&gated_output)
    }

    fn forward_impl(
        &self,
        input: AttnInput<'_>,
        mask: Option<AttentionMask<'_>>,
        cache: Option<&mut KVCache>,
        position_ids: Option<&MxArray>,
        tree: Option<&super::verify_tree::TreeDeviceViews>,
    ) -> Result<MxArray> {
        let (batch, seq_len) = match input {
            AttnInput::Normed(x) => (x.shape_at(0)?, x.shape_at(1)?),
            AttnInput::PrequantSym8 { x_i8, .. } => (x_i8.shape_at(0)?, x_i8.shape_at(1)?),
        };
        if let Some(tv) = tree {
            if batch != 1 {
                return Err(Error::from_reason(format!(
                    "Qwen3_5Attention tree forward requires batch == 1, got {batch}"
                )));
            }
            if seq_len as usize != tv.tree_len {
                return Err(Error::from_reason(format!(
                    "Qwen3_5Attention tree forward seq_len {seq_len} != tree_len {}",
                    tv.tree_len
                )));
            }
        }

        let (queries, gate, keys, values) = match input {
            AttnInput::Normed(x) => self.project_mixer(x, batch, seq_len)?,
            AttnInput::PrequantSym8 { x_i8, s_x } => {
                self.project_mixer_prequant_sym8_cuda(x_i8, s_x, batch, seq_len, DType::BFloat16)?
            }
        };

        // Reshape to head format: [B, T, H, D]
        // queries already in [B, T, H, D] from per-head split above
        let keys = keys.reshape(&[
            batch,
            seq_len,
            self.num_kv_heads as i64,
            self.head_dim as i64,
        ])?;
        let values = values.reshape(&[
            batch,
            seq_len,
            self.num_kv_heads as i64,
            self.head_dim as i64,
        ])?;

        let mut cache = cache;
        // Capture prefix KV length BEFORE appending tree/block rows so
        // `sdpa_tree_few` and tree RoPE know the exact prefix boundary.
        let pre_cache_len = cache.as_ref().map_or(0, |c| c.get_offset());
        let has_shared_prefix = cache.as_ref().is_some_and(|c| c.has_shared_prefix());
        let precise_f32 = self.q_norm.is_precise_f32();
        let norm_policy_matches = precise_f32 == self.k_norm.is_precise_f32();
        let common_fused_ok = !self.rope.traditional
            && !self.rope.is_scaled()
            && self.q_norm.eps_f32().to_bits() == self.k_norm.eps_f32().to_bits()
            && norm_policy_matches;
        let fused_qkv: Option<(MxArray, KvFetch)> = if common_fused_ok && position_ids.is_none() {
            if !precise_f32 && !has_shared_prefix {
                if let Some(c) = cache.as_deref_mut() {
                    let triple = if let Some(tv) = tree {
                        c.qk_norm_rope_update_and_fetch_tree(
                            &queries,
                            &keys,
                            &values,
                            self.q_norm.weight(),
                            self.k_norm.weight(),
                            &tv.depths_i32,
                            self.q_norm.eps_f32(),
                            self.rope.dims,
                            self.rope.base,
                            self.rope.scale,
                            self.rope.traditional,
                        )?
                    } else {
                        c.qk_norm_rope_update_and_fetch(
                            &queries,
                            &keys,
                            &values,
                            self.q_norm.weight(),
                            self.k_norm.weight(),
                            self.q_norm.eps_f32(),
                            self.rope.dims,
                            self.rope.base,
                            self.rope.scale,
                        )?
                    };
                    triple.map(|(q, k, v)| (q, KvFetch::Contiguous { keys: k, values: v }))
                } else if tree.is_none() && crate::accelerator::cuda_ops_available() {
                    let offsets = MxArray::zeros(&[batch], Some(DType::Int32))?;
                    if let Some((q_rot, k_rot)) = crate::kernels::attention::qk_norm_rope_offsets(
                        &queries,
                        &keys,
                        self.q_norm.weight(),
                        self.k_norm.weight(),
                        &offsets,
                        self.q_norm.eps_f32(),
                        self.rope.base,
                        self.rope.scale,
                        self.rope.dims,
                    )? {
                        Some((
                            q_rot,
                            KvFetch::Contiguous {
                                keys: k_rot,
                                values: values.transpose(Some(&[0, 2, 1, 3]))?,
                            },
                        ))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else if crate::accelerator::cuda_ops_available()
                && tree.is_none()
                && queries.dtype()? == DType::BFloat16
                && let Ok(batch_i32) = i32::try_from(batch)
                && let Ok(seq_i32) = i32::try_from(seq_len)
                && let Some(end_pos) = pre_cache_len.checked_add(seq_i32)
            {
                let pos_1d = MxArray::arange(
                    f64::from(pre_cache_len),
                    f64::from(end_pos),
                    Some(1.0),
                    Some(DType::Int32),
                )?
                .reshape(&[1, seq_len])?;
                let pos_t = if batch_i32 == 1 {
                    pos_1d
                } else {
                    MxArray::tile(&pos_1d, &[batch_i32, 1])?
                };
                if let Some(c) = cache.as_deref_mut() {
                    c.qk_norm_rope_update_and_fetch_positions_split(
                        &queries,
                        &keys,
                        &values,
                        self.q_norm.weight(),
                        self.k_norm.weight(),
                        &pos_t,
                        self.q_norm.eps_f32(),
                        self.rope.dims,
                        self.rope.base,
                        self.rope.scale,
                        precise_f32,
                    )?
                } else if let Some((q_rot, k_rot)) =
                    crate::kernels::attention::qk_norm_rope_positions(
                        &queries,
                        &keys,
                        self.q_norm.weight(),
                        self.k_norm.weight(),
                        &pos_t,
                        self.q_norm.eps_f32(),
                        self.rope.dims,
                        self.rope.base,
                        self.rope.scale,
                        precise_f32,
                    )?
                {
                    let v_t = values.transpose(Some(&[0, 2, 1, 3]))?;
                    Some((
                        q_rot,
                        KvFetch::Contiguous {
                            keys: k_rot,
                            values: v_t,
                        },
                    ))
                } else {
                    None
                }
            } else {
                None
            }
        } else if common_fused_ok
            && crate::accelerator::cuda_ops_available()
            && tree.is_none()
            && self.rope_mode == RopeMode::Temporal
            && self
                .mrope
                .as_ref()
                .is_some_and(|m| m.mrope_section_arr().iter().sum::<i32>() * 2 == self.rope.dims)
            && queries.dtype()? == DType::BFloat16
            && let Some(pos_ids) = position_ids
            && pos_ids.ndim()? == 3
            && pos_ids.shape_at(0)? >= 1
        {
            let pos_t = pos_ids.slice_axis(0, 0, 1)?.squeeze(Some(&[0]))?;
            if let Some(c) = cache.as_deref_mut() {
                c.qk_norm_rope_update_and_fetch_positions_split(
                    &queries,
                    &keys,
                    &values,
                    self.q_norm.weight(),
                    self.k_norm.weight(),
                    &pos_t,
                    self.q_norm.eps_f32(),
                    self.rope.dims,
                    self.rope.base,
                    self.rope.scale,
                    precise_f32,
                )?
            } else if let Some((q_rot, k_rot)) = crate::kernels::attention::qk_norm_rope_positions(
                &queries,
                &keys,
                self.q_norm.weight(),
                self.k_norm.weight(),
                &pos_t,
                self.q_norm.eps_f32(),
                self.rope.dims,
                self.rope.base,
                self.rope.scale,
                precise_f32,
            )? {
                let v_t = values.transpose(Some(&[0, 2, 1, 3]))?;
                Some((
                    q_rot,
                    KvFetch::Contiguous {
                        keys: k_rot,
                        values: v_t,
                    },
                ))
            } else {
                None
            }
        } else {
            None
        };

        let (queries, kv_fetch) = if let Some(pair) = fused_qkv {
            pair
        } else {
            let (queries, keys) = if let Some(tv) = tree {
                // Non-CUDA / Metal / YaRN tree fallback: QK-norm + per-node
                // depth RoPE at positions `pre_cache_len + depths[t]`.
                let queries = self.q_norm.forward(&queries)?;
                let keys = self.k_norm.forward(&keys)?;
                let base_arr = MxArray::from_int32(&[pre_cache_len], &[1])?;
                let pos_offsets = tv.depths_i32.add(&base_arr)?;
                let q_r =
                    queries.reshape(&[seq_len, self.num_heads as i64, 1, self.head_dim as i64])?;
                let k_r =
                    keys.reshape(&[seq_len, self.num_kv_heads as i64, 1, self.head_dim as i64])?;
                let q_rot = self
                    .rope
                    .forward_with_offsets(&q_r, &pos_offsets)?
                    .reshape(&[1, seq_len, self.num_heads as i64, self.head_dim as i64])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                let k_rot = self
                    .rope
                    .forward_with_offsets(&k_r, &pos_offsets)?
                    .reshape(&[1, seq_len, self.num_kv_heads as i64, self.head_dim as i64])?
                    .transpose(Some(&[0, 2, 1, 3]))?;
                (q_rot, k_rot)
            } else {
                // Apply QK normalization (operates on last dim)
                let queries = self.q_norm.forward(&queries)?;
                let keys = self.k_norm.forward(&keys)?;

                // Apply RoPE: either M-RoPE (VLM) or standard scalar offset (text-only)
                let (queries, keys) =
                    if let (Some(pos_ids), Some(mrope)) = (position_ids, &self.mrope) {
                        // M-RoPE: compute cos/sin from 3D position IDs [3, B, T].
                        // Qwen3.5-VL uses the INTERLEAVED (stride-3) per-frequency axis
                        // selector, NOT PaddleOCR-VL's contiguous-chunk (sectioned) one.
                        let (cos, sin) = mrope.forward(&queries, pos_ids)?;
                        // Transpose to [B, H, T, D] for the rotary apply.
                        let q_t = queries.transpose(Some(&[0, 2, 1, 3]))?;
                        let k_t = keys.transpose(Some(&[0, 2, 1, 3]))?;
                        let (q_out, k_out) = match self.rope_mode {
                            RopeMode::MRoPE => apply_multimodal_rotary_pos_emb_interleaved(
                                &q_t,
                                &k_t,
                                &cos,
                                &sin,
                                mrope.mrope_section_arr().to_vec(),
                            )?,
                            RopeMode::Temporal => {
                                let cos_batch = cos.shape_at(1)?;
                                let cos_seq = cos.shape_at(2)?;
                                let rope_dim = cos.shape_at(3)?;
                                let cos_t = cos
                                    .slice_axis(0, 0, 1)?
                                    .reshape(&[cos_batch, 1, cos_seq, rope_dim])?;
                                let sin_t = sin
                                    .slice_axis(0, 0, 1)?
                                    .reshape(&[cos_batch, 1, cos_seq, rope_dim])?;
                                apply_interleaved_rotary(&q_t, &k_t, &cos_t, &sin_t)?
                            }
                        };
                        // Transpose back to [B, T, H, D]
                        let q_out = q_out.transpose(Some(&[0, 2, 1, 3]))?;
                        let k_out = k_out.transpose(Some(&[0, 2, 1, 3]))?;
                        (q_out, k_out)
                    } else {
                        // Standard scalar-offset RoPE (text-only path).
                        let offset = cache.as_ref().map_or(0, |c| c.get_offset());
                        let q_t = queries.transpose(Some(&[0, 2, 1, 3]))?;
                        let k_t = keys.transpose(Some(&[0, 2, 1, 3]))?;
                        let q_rot = self.rope.forward(&q_t, Some(offset))?;
                        let k_rot = self.rope.forward(&k_t, Some(offset))?;
                        (
                            q_rot.transpose(Some(&[0, 2, 1, 3]))?,
                            k_rot.transpose(Some(&[0, 2, 1, 3]))?,
                        )
                    };

                // Transpose to [B, H, T, D] for KVCache and SDPA
                let queries = queries.transpose(Some(&[0, 2, 1, 3]))?;
                let keys = keys.transpose(Some(&[0, 2, 1, 3]))?;
                (queries, keys)
            };
            let values = values.transpose(Some(&[0, 2, 1, 3]))?;

            // Update KV cache (expects [B, H, T, D])
            let fetch = if let Some(c) = cache {
                c.update_and_fetch_split(&keys, &values)?
            } else {
                KvFetch::Contiguous { keys, values }
            };
            (queries, fetch)
        };

        enum AttentionOutput {
            /// Already `[B, T, H*D]` and multiplied by `sigmoid(gate)`.
            Gated(MxArray),
            /// Standard `[B, H, T, D]` SDPA output awaiting transpose/reshape/gating.
            Ungated(MxArray),
        }

        // Zero-copy shared-prefix CUDA fast path: attends directly over
        // `[1, Hkv, P, D]` shared prefix + `[B, Hkv, S, D]` suffix without
        // tiling the prefix across `B`. On any contract miss, materializes
        // contiguous KV via `into_contiguous` so fallback never fails.
        let shared_prefix_out: Option<AttentionOutput> = if tree.is_none()
            && let KvFetch::Split {
                ref prefix_k,
                ref prefix_v,
                ref suffix_k,
                ref suffix_v,
            } = kv_fetch
        {
            let gqa = (self.num_heads / self.num_kv_heads.max(1)) as i64;
            let head_dim = self.head_dim as i64;
            match mask {
                Some(AttentionMask::CausalValid(m)) => {
                    let kv_len = kv_fetch.kv_len()?;
                    if seq_len < 9
                        || kv_len < seq_len
                        || m.ndim()? != 4
                        || (m.shape_at(0)? != batch && m.shape_at(0)? != 1)
                        || m.shape_at(1)? != 1
                        || m.shape_at(2)? != 1
                        || m.shape_at(3)? < kv_len
                    {
                        return Err(Error::from_reason(format!(
                            "Qwen3_5Attention causal valid mask invalid geometry: batch={batch}, seq_len={seq_len}, kv_len={kv_len}, mask_shape={:?}",
                            m.shape()?.as_ref()
                        )));
                    }
                    if let Some(out) = crate::kernels::attention::sdpa_prefill_d256_shared_prefix(
                        &queries,
                        prefix_k,
                        prefix_v,
                        suffix_k,
                        suffix_v,
                        Some(&gate),
                        Some(m),
                        head_dim,
                        seq_len,
                        self.scale,
                        true,
                    )? {
                        Some(AttentionOutput::Gated(out))
                    } else {
                        crate::kernels::attention::sdpa_prefill_d256_shared_prefix(
                            &queries,
                            prefix_k,
                            prefix_v,
                            suffix_k,
                            suffix_v,
                            None,
                            Some(m),
                            head_dim,
                            seq_len,
                            self.scale,
                            true,
                        )?
                        .map(AttentionOutput::Ungated)
                    }
                }
                Some(AttentionMask::Full(m)) => {
                    if let Some(out) = crate::kernels::attention::sdpa_few_shared_prefix(
                        &queries,
                        prefix_k,
                        prefix_v,
                        suffix_k,
                        suffix_v,
                        Some(&gate),
                        Some(m),
                        head_dim,
                        gqa,
                        seq_len,
                        self.scale,
                        false,
                    )? {
                        Some(AttentionOutput::Gated(out))
                    } else if let Some(out) = crate::kernels::attention::sdpa_few_shared_prefix(
                        &queries,
                        prefix_k,
                        prefix_v,
                        suffix_k,
                        suffix_v,
                        None,
                        Some(m),
                        head_dim,
                        gqa,
                        seq_len,
                        self.scale,
                        false,
                    )? {
                        Some(AttentionOutput::Ungated(out))
                    } else if let Some(out) =
                        crate::kernels::attention::sdpa_prefill_d256_shared_prefix(
                            &queries,
                            prefix_k,
                            prefix_v,
                            suffix_k,
                            suffix_v,
                            Some(&gate),
                            Some(m),
                            head_dim,
                            seq_len,
                            self.scale,
                            false,
                        )?
                    {
                        Some(AttentionOutput::Gated(out))
                    } else {
                        crate::kernels::attention::sdpa_prefill_d256_shared_prefix(
                            &queries,
                            prefix_k,
                            prefix_v,
                            suffix_k,
                            suffix_v,
                            None,
                            Some(m),
                            head_dim,
                            seq_len,
                            self.scale,
                            false,
                        )?
                        .map(AttentionOutput::Ungated)
                    }
                }
                None if seq_len > 1 => {
                    if let Some(out) = crate::kernels::attention::sdpa_few_shared_prefix(
                        &queries,
                        prefix_k,
                        prefix_v,
                        suffix_k,
                        suffix_v,
                        Some(&gate),
                        None,
                        head_dim,
                        gqa,
                        seq_len,
                        self.scale,
                        true,
                    )? {
                        Some(AttentionOutput::Gated(out))
                    } else if let Some(out) = crate::kernels::attention::sdpa_few_shared_prefix(
                        &queries, prefix_k, prefix_v, suffix_k, suffix_v, None, None, head_dim,
                        gqa, seq_len, self.scale, true,
                    )? {
                        Some(AttentionOutput::Ungated(out))
                    } else if let Some(out) =
                        crate::kernels::attention::sdpa_prefill_d256_shared_prefix(
                            &queries,
                            prefix_k,
                            prefix_v,
                            suffix_k,
                            suffix_v,
                            Some(&gate),
                            None,
                            head_dim,
                            seq_len,
                            self.scale,
                            true,
                        )?
                    {
                        Some(AttentionOutput::Gated(out))
                    } else {
                        crate::kernels::attention::sdpa_prefill_d256_shared_prefix(
                            &queries, prefix_k, prefix_v, suffix_k, suffix_v, None, None, head_dim,
                            seq_len, self.scale, true,
                        )?
                        .map(AttentionOutput::Ungated)
                    }
                }
                None => {
                    if let Some(out) = crate::kernels::attention::sdpa_few_shared_prefix(
                        &queries,
                        prefix_k,
                        prefix_v,
                        suffix_k,
                        suffix_v,
                        Some(&gate),
                        None,
                        head_dim,
                        gqa,
                        seq_len,
                        self.scale,
                        false,
                    )? {
                        Some(AttentionOutput::Gated(out))
                    } else {
                        crate::kernels::attention::sdpa_few_shared_prefix(
                            &queries, prefix_k, prefix_v, suffix_k, suffix_v, None, None, head_dim,
                            gqa, seq_len, self.scale, false,
                        )?
                        .map(AttentionOutput::Ungated)
                    }
                }
            }
        } else {
            None
        };

        // Scaled dot-product attention using fast kernel.
        // When `tree` is `Some`: use `sdpa_tree_few` on CUDA (mask_mode=3) or
        // an explicit boolean ancestor mask fallback on Metal/CPU.
        // When no explicit mask is provided:
        //   - seq_len > 1 (prefill): use "causal" mode — MLX's fused Metal kernel handles
        //     causal masking internally without materializing an O(N²) mask array.
        //     This matches Python mlx-lm's `create_attention_mask` returning "causal".
        //   - seq_len == 1 (decode): no mask needed (single token only attends to past).
        // When an explicit mask is provided (e.g., sliding window): use it directly.
        let output = if let Some(out) = shared_prefix_out {
            out
        } else {
            let (keys, values) = kv_fetch.into_contiguous(batch)?;
            if let Some(tv) = tree {
                let gqa = (self.num_heads / self.num_kv_heads.max(1)) as i64;
                if let Some(out) = crate::kernels::attention::sdpa_tree_few(
                    &queries,
                    &keys,
                    &values,
                    &tv.mask_u32,
                    pre_cache_len,
                    self.head_dim as i64,
                    gqa,
                    seq_len,
                    self.scale,
                )? {
                    AttentionOutput::Ungated(out)
                } else {
                    let kv_len = keys.shape_at(2)?;
                    let prefix_len = usize::try_from(pre_cache_len).map_err(|_| {
                        Error::from_reason("Qwen3_5Attention tree SDPA: negative cache_len")
                    })?;
                    let tree_len = seq_len as usize;
                    let masks = tv.mask_u32.to_uint32()?;
                    let mut visible = Vec::with_capacity(tree_len * kv_len as usize);
                    for &row_mask in masks.iter().take(tree_len) {
                        visible.resize(visible.len() + prefix_len, 1u8);
                        for j in 0..tree_len {
                            visible.push(u8::from(((row_mask >> j) & 1) != 0));
                        }
                    }
                    let tree_mask = MxArray::from_uint8(&visible, &[1, 1, seq_len, kv_len])?
                        .not_equal(&MxArray::from_uint8(&[0], &[1])?)?;
                    AttentionOutput::Ungated(scaled_dot_product_attention(
                        &queries,
                        &keys,
                        &values,
                        self.scale as f64,
                        Some(&tree_mask),
                    )?)
                }
            } else if let Some(attn_mask) = mask {
                match attn_mask {
                    AttentionMask::CausalValid(m) => {
                        let kv_len = keys.shape_at(2)?;
                        if seq_len < 9
                            || kv_len < seq_len
                            || m.ndim()? != 4
                            || (m.shape_at(0)? != batch && m.shape_at(0)? != 1)
                            || m.shape_at(1)? != 1
                            || m.shape_at(2)? != 1
                            || m.shape_at(3)? < kv_len
                        {
                            return Err(Error::from_reason(format!(
                                "Qwen3_5Attention causal valid mask invalid geometry: batch={batch}, seq_len={seq_len}, kv_len={kv_len}, mask_shape={:?}",
                                m.shape()?.as_ref()
                            )));
                        }
                        if self.head_dim == 256
                            && let Some(out) =
                                crate::kernels::attention::sdpa_prefill_d256_causal_valid_gated(
                                    &queries, &keys, &values, &gate, m, self.scale,
                                )?
                        {
                            AttentionOutput::Gated(out)
                        } else if self.head_dim == 256
                            && let Some(out) =
                                crate::kernels::attention::sdpa_prefill_d256_causal_valid(
                                    &queries, &keys, &values, m, self.scale,
                                )?
                        {
                            AttentionOutput::Ungated(out)
                        } else {
                            // Never pass a causal-omitted `[B, 1, 1, K]` validity mask
                            // directly to non-causal SDPA: materialize the full causal
                            // + validity + self-diagonal `[B, 1, Q, K]` boolean mask.
                            let offset = kv_len - seq_len;
                            let m_sliced = if m.shape_at(3)? > kv_len {
                                Some(m.slice_axis(3, 0, kv_len)?)
                            } else {
                                None
                            };
                            let valid_4d = m_sliced.as_ref().unwrap_or(m);
                            let key_index =
                                MxArray::arange(0.0, kv_len as f64, Some(1.0), Some(DType::Int32))?
                                    .reshape(&[1, 1, 1, kv_len])?;
                            let row_index = MxArray::arange(
                                offset as f64,
                                kv_len as f64,
                                Some(1.0),
                                Some(DType::Int32),
                            )?
                            .reshape(&[1, 1, seq_len, 1])?;
                            let causal = key_index.less_equal(&row_index)?;
                            let diag = key_index.equal(&row_index)?;
                            let visible = valid_4d.logical_or(&diag)?;
                            let full_mask = causal.logical_and(&visible)?;
                            AttentionOutput::Ungated(scaled_dot_product_attention(
                                &queries,
                                &keys,
                                &values,
                                self.scale as f64,
                                Some(&full_mask),
                            )?)
                        }
                    }
                    AttentionMask::Full(m) => {
                        let gqa = (self.num_heads / self.num_kv_heads.max(1)) as i64;
                        if let Some(out) = crate::kernels::attention::sdpa_few_gated(
                            &queries,
                            &keys,
                            &values,
                            &gate,
                            Some(m),
                            self.head_dim as i64,
                            gqa,
                            seq_len,
                            self.scale,
                            false,
                        )? {
                            AttentionOutput::Gated(out)
                        } else if let Some(out) = crate::kernels::attention::sdpa_masked_few(
                            &queries,
                            &keys,
                            &values,
                            m,
                            self.head_dim as i64,
                            gqa,
                            seq_len,
                            self.scale,
                        )? {
                            AttentionOutput::Ungated(out)
                        } else if let Some(out) =
                            crate::kernels::attention::sdpa_prefill_d256_masked_gated(
                                &queries,
                                &keys,
                                &values,
                                &gate,
                                m,
                                self.head_dim as i64,
                                seq_len,
                                self.scale,
                            )?
                        {
                            AttentionOutput::Gated(out)
                        } else if let Some(out) =
                            crate::kernels::attention::sdpa_prefill_d256_masked(
                                &queries,
                                &keys,
                                &values,
                                m,
                                self.head_dim as i64,
                                seq_len,
                                self.scale,
                            )?
                        {
                            AttentionOutput::Ungated(out)
                        } else {
                            AttentionOutput::Ungated(scaled_dot_product_attention(
                                &queries,
                                &keys,
                                &values,
                                self.scale as f64,
                                Some(m),
                            )?)
                        }
                    }
                }
            } else if seq_len > 1 {
                // The fused vector kernel launches 32×gqa×qL threads in its
                // 2-pass variant — qL·gqa > 32 exceeds the threadgroup limit and
                // MLX falls back to a ~15-op unfused graph (expand + scores matmul
                // + arange mask + where + softmax + matmul). Speculative verify
                // blocks land just over the bound (e.g. qL=7, gqa=6 → 42).
                // Splitting the query block keeps each call inside the fused
                // kernel: causal alignment follows from qL_off = kL − qL, so the
                // head chunk runs against keys truncated to kL − tail while the
                // tail chunk sees the full cache. CUDA launches one block per
                // query row and can verify the whole block without this split.
                let gqa = (self.num_heads / self.num_kv_heads.max(1)) as i64;
                let vector_dims = matches!(self.head_dim, 64 | 96 | 128 | 256);
                let tail = if (1..=32).contains(&gqa) {
                    (32 / gqa).min(seq_len - 1)
                } else {
                    0
                };
                if vector_dims
                    && tail >= 1
                    && seq_len <= 8
                    && seq_len * gqa > 32
                    && !crate::accelerator::cuda_ops_available()
                {
                    let head_len = seq_len - tail;
                    let kv_len = keys.shape_at(2)?;
                    let q_parts = queries.split_sections(&[head_len], 2)?;
                    let kv_split = keys.split_sections(&[kv_len - tail], 2)?;
                    let vv_split = values.split_sections(&[kv_len - tail], 2)?;
                    let out_head = if head_len > 1 {
                        scaled_dot_product_attention_causal(
                            &q_parts[0],
                            &kv_split[0],
                            &vv_split[0],
                            self.scale as f64,
                        )?
                    } else {
                        // Single-row head: causal is a no-op, it attends to the
                        // whole truncated prefix.
                        scaled_dot_product_attention(
                            &q_parts[0],
                            &kv_split[0],
                            &vv_split[0],
                            self.scale as f64,
                            None,
                        )?
                    };
                    let out_tail = scaled_dot_product_attention_causal(
                        &q_parts[1],
                        &keys,
                        &values,
                        self.scale as f64,
                    )?;
                    AttentionOutput::Ungated(MxArray::concatenate(&out_head, &out_tail, 2)?)
                } else if let Some(out) = crate::kernels::attention::sdpa_few_gated(
                    &queries,
                    &keys,
                    &values,
                    &gate,
                    None,
                    self.head_dim as i64,
                    gqa,
                    seq_len,
                    self.scale,
                    true,
                )? {
                    AttentionOutput::Gated(out)
                } else if let Some(out) = crate::kernels::attention::sdpa_causal_few(
                    &queries,
                    &keys,
                    &values,
                    self.head_dim as i64,
                    gqa,
                    seq_len,
                    self.scale,
                )? {
                    AttentionOutput::Ungated(out)
                } else if let Some(out) = crate::kernels::attention::sdpa_prefill_d256_gated(
                    &queries,
                    &keys,
                    &values,
                    &gate,
                    self.head_dim as i64,
                    seq_len,
                    self.scale,
                )? {
                    AttentionOutput::Gated(out)
                } else if let Some(out) = crate::kernels::attention::sdpa_prefill_d256(
                    &queries,
                    &keys,
                    &values,
                    self.head_dim as i64,
                    seq_len,
                    self.scale,
                )? {
                    AttentionOutput::Ungated(out)
                } else {
                    AttentionOutput::Ungated(scaled_dot_product_attention_causal(
                        &queries,
                        &keys,
                        &values,
                        self.scale as f64,
                    )?)
                }
            } else {
                let gqa = (self.num_heads / self.num_kv_heads.max(1)) as i64;
                if let Some(out) = crate::kernels::attention::sdpa_few_gated(
                    &queries,
                    &keys,
                    &values,
                    &gate,
                    None,
                    self.head_dim as i64,
                    gqa,
                    seq_len,
                    self.scale,
                    false,
                )? {
                    AttentionOutput::Gated(out)
                } else if let Some(out) = crate::kernels::attention::sdpa_unmasked_few(
                    &queries,
                    &keys,
                    &values,
                    self.head_dim as i64,
                    gqa,
                    seq_len,
                    self.scale,
                )? {
                    AttentionOutput::Ungated(out)
                } else {
                    AttentionOutput::Ungated(scaled_dot_product_attention(
                        &queries,
                        &keys,
                        &values,
                        self.scale as f64,
                        None,
                    )?)
                }
            }
        };

        let gated_output = match output {
            AttentionOutput::Gated(out) => out,
            AttentionOutput::Ungated(output) => {
                // Transpose back: [B, H, T, D] → [B, T, H, D] → flatten to [B, T, H*D]
                let output = output.transpose(Some(&[0, 2, 1, 3]))?;
                let output =
                    output.reshape(&[batch, seq_len, (self.num_heads * self.head_dim) as i64])?;

                // Apply gate: output * sigmoid(gate) — one compiled fusion instead
                // of a Sigmoid + Multiply pair.
                // gate is already [B, T, H*D] from the per-head split above
                Activations::sigmoid_mul_compiled(&gate, &output)?
            }
        };

        // Output projection
        self.o_proj.forward(&gated_output)
    }

    /// Forward pass routed through the block-paged KV adapter.
    ///
    /// Mirrors [`Self::forward`] (Q-gating, partial RoPE, Q/K layernorm)
    /// but stores K/V into the paged pool and then attends over the pool
    /// pages ([`paged_store_attend`]): a prefill chunk or verify block reads
    /// its own rows back from the pool, a decode token takes the paged
    /// decode kernel.
    ///
    /// **Caller contract** (mirrors LFM2 / Gemma4):
    /// 1. `adapter.record_tokens(&[...suffix])` BEFORE this call so the
    ///    adapter cursor is advanced by the chunk; `update_keys_values`
    ///    enforces alignment.
    /// 2. `attn_layer_idx` is the FULL-ATTENTION ORDINAL into the
    ///    adapter pool (NOT the absolute decoder index). Pool was sized
    ///    by `Qwen3_5Config::full_attention_layer_count()`.
    /// 3. RoPE selection mirrors [`Self::forward`]: when `position_ids`
    ///    is `Some` and this is a VLM checkpoint (`self.mrope` set), apply
    ///    3-row M-RoPE over those positions (the image-bearing prefill
    ///    path); otherwise use standard scalar-offset `self.rope` from
    ///    `first_logical_position` (the text-only path). The text-only
    ///    `position_ids = None` branch is byte-identical to the flat path's
    ///    `position_ids = None` behaviour.
    ///
    /// Returns `[B, T, hidden_size]` (post-output-projection,
    /// post-gate) so the layer's residual `h = x + r` matches the flat
    /// path.
    /// `mrope_cache` is a per-forward-pass scratch slot for the M-RoPE arm:
    /// every full-attention layer in one Qwen3.5-VL forward pass shares
    /// byte-identical `position_ids`/`mrope_section`/dtype
    /// (`init_mrope_layers` seeds every layer from the same config), so the
    /// FIRST layer to see `Some(position_ids)` computes the selected cos/sin
    /// and stores it here; every later layer in the same forward pass reuses
    /// it instead of recomputing the cos/sin table + `take_along_axis`
    /// gather. Callers outside the per-layer VLM prefill loop (decode / MTP
    /// steps, which always pass `position_ids = None`) can pass `&mut None`
    /// — it is never touched on that path.
    #[cfg(not(feature = "test-hooks"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_paged(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        first_logical_position: u32,
        pass: PagedPass,
        position_ids: Option<&MxArray>,
        rope_position_offset: i32,
        mrope_cache: &mut Option<(MxArray, MxArray)>,
    ) -> Result<MxArray> {
        self.forward_paged_impl(
            AttnInput::Normed(x),
            adapter,
            attn_layer_idx,
            first_logical_position,
            pass,
            position_ids,
            rope_position_offset,
            mrope_cache,
            None,
        )
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_paged(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        first_logical_position: u32,
        pass: PagedPass,
        position_ids: Option<&MxArray>,
        rope_position_offset: i32,
        mrope_cache: &mut Option<(MxArray, MxArray)>,
    ) -> Result<MxArray> {
        self.forward_paged_impl(
            AttnInput::Normed(x),
            adapter,
            attn_layer_idx,
            first_logical_position,
            pass,
            position_ids,
            rope_position_offset,
            mrope_cache,
            None,
        )
    }

    /// CUDA Sym8 pre-quantized variant of [`Self::forward_paged`] consuming
    /// `(x_i8, s_x)` directly from `sym8::add_rmsnorm_hadamard_quant`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_paged_prequant_sym8(
        &self,
        x_i8: &MxArray,
        s_x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        first_logical_position: u32,
        pass: PagedPass,
        position_ids: Option<&MxArray>,
        rope_position_offset: i32,
        mrope_cache: &mut Option<(MxArray, MxArray)>,
    ) -> Result<MxArray> {
        self.forward_paged_impl(
            AttnInput::PrequantSym8 { x_i8, s_x },
            adapter,
            attn_layer_idx,
            first_logical_position,
            pass,
            position_ids,
            rope_position_offset,
            mrope_cache,
            None,
        )
    }

    /// [`Self::forward_paged`] whose output projection adds `residual` in its
    /// GEMM store where the shape takes the epilogue GEMM
    /// ([`Self::o_proj_store_route`]); residual-inclusive output, the bits of
    /// `residual + forward_paged(x)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_paged_store_residual(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        first_logical_position: u32,
        pass: PagedPass,
        position_ids: Option<&MxArray>,
        rope_position_offset: i32,
        mrope_cache: &mut Option<(MxArray, MxArray)>,
        residual: &MxArray,
    ) -> Result<MxArray> {
        self.forward_paged_impl(
            AttnInput::Normed(x),
            adapter,
            attn_layer_idx,
            first_logical_position,
            pass,
            position_ids,
            rope_position_offset,
            mrope_cache,
            Some(MixerResidual::Store(residual)),
        )
    }

    /// [`Self::forward_paged`] of a DFlash2 verify's rows whose output
    /// projection adds `residual` in its planes `_r` store
    /// ([`Self::o_proj_verify_route`]); residual-inclusive output.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_paged_verify_residual(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        first_logical_position: u32,
        rope_position_offset: i32,
        residual: &MxArray,
    ) -> Result<MxArray> {
        self.forward_paged_impl(
            AttnInput::Normed(x),
            adapter,
            attn_layer_idx,
            first_logical_position,
            PagedPass::Verify,
            None,
            rope_position_offset,
            &mut None,
            Some(MixerResidual::Verify(residual)),
        )
    }

    /// Whether a DFlash2 verify's `rows` rows reach the output projection's
    /// planes.
    pub(crate) fn o_proj_verify_route(&self, rows: i64) -> bool {
        self.o_proj.verify_residual_route(rows)
    }

    /// The output projection, where a load attaches its planes.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn o_proj_mut(&mut self) -> &mut LinearProj {
        &mut self.o_proj
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn o_proj_mut(&mut self) -> &mut LinearProj {
        &mut self.o_proj
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn o_proj(&self) -> &LinearProj {
        &self.o_proj
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn o_proj(&self) -> &LinearProj {
        &self.o_proj
    }

    /// Whether the output projection of `rows` rows takes the store-epilogue
    /// GEMM.
    pub(crate) fn o_proj_store_route(&self, rows: i64) -> Result<bool> {
        self.o_proj
            .store_epilogue_route(rows, (self.num_heads * self.head_dim) as i64)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_paged_impl(
        &self,
        input: AttnInput<'_>,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        first_logical_position: u32,
        pass: PagedPass,
        position_ids: Option<&MxArray>,
        rope_position_offset: i32,
        mrope_cache: &mut Option<(MxArray, MxArray)>,
        residual: Option<MixerResidual<'_>>,
    ) -> Result<MxArray> {
        let (batch, seq_len, out_dtype) = match input {
            AttnInput::Normed(x) => (x.shape_at(0)?, x.shape_at(1)?, x.dtype()?),
            AttnInput::PrequantSym8 { x_i8, .. } => {
                (x_i8.shape_at(0)?, x_i8.shape_at(1)?, DType::BFloat16)
            }
        };
        let int8_act = pass == PagedPass::Prefill
            && adapter.activations() == crate::transformer::Activations::Auto;

        let (queries, gate, keys, values) = match input {
            AttnInput::Normed(x) if int8_act => {
                self.project_mixer_int8_prefill(x, batch, seq_len)?
            }
            AttnInput::Normed(x) => self.project_mixer(x, batch, seq_len)?,
            AttnInput::PrequantSym8 { x_i8, s_x } => {
                self.project_mixer_prequant_sym8_cuda(x_i8, s_x, batch, seq_len, out_dtype)?
            }
        };
        let (output, gate_fused) = self.attend_projected(
            &queries,
            &keys,
            &values,
            Some(&gate),
            adapter,
            attn_layer_idx,
            first_logical_position,
            pass,
            position_ids,
            rope_position_offset,
            mrope_cache,
            out_dtype,
        )?;

        // Apply gate: output * sigmoid(gate) — skipped when fused inside paged
        // prefill/verify attention.
        let gated_output = if gate_fused {
            output
        } else {
            Activations::sigmoid_mul_compiled(&gate, &output)?
        };

        // Output projection.
        if int8_act {
            self.o_proj
                .forward_mixer_output_int8_prefill(&gated_output, residual, true)
        } else {
            match residual {
                Some(residual) => {
                    self.o_proj
                        .forward_mixer_output(&gated_output, None, Some(residual))
                }
                None => self.o_proj.forward(&gated_output),
            }
        }
    }

    /// The part of [`Self::forward_paged`] after the projections, for the
    /// active sequence: QK norm, RoPE, the pool's operands, then
    /// [`paged_store_attend`]. `queries` `[B, T, Hq, D]`, `keys` / `values`
    /// `[B, T, Hkv * D]`; returns `([B, T, Hq * D]` in `out_dtype`,
    /// `gate_fused)` where `gate_fused` is `true` iff `gate` was already fused
    /// into every output row inside paged prefill/verify attention.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attend_projected(
        &self,
        queries: &MxArray,
        keys: &MxArray,
        values: &MxArray,
        gate: Option<&MxArray>,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        first_logical_position: u32,
        pass: PagedPass,
        position_ids: Option<&MxArray>,
        rope_position_offset: i32,
        mrope_cache: &mut Option<(MxArray, MxArray)>,
        out_dtype: DType,
    ) -> Result<(MxArray, bool)> {
        let batch = queries.shape_at(0)?;
        let seq_len = queries.shape_at(1)?;
        let keys = keys.reshape(&[
            batch,
            seq_len,
            self.num_kv_heads as i64,
            self.head_dim as i64,
        ])?;
        let values = values.reshape(&[
            batch,
            seq_len,
            self.num_kv_heads as i64,
            self.head_dim as i64,
        ])?;

        let gate_for_scope = if pass != PagedPass::Decode
            && batch == 1
            && out_dtype == DType::BFloat16
            && i32::try_from(seq_len).is_ok()
            && i32::try_from(first_logical_position).is_ok()
            && gate.is_some_and(|g| g.dtype().ok() == Some(DType::BFloat16))
        {
            gate
        } else {
            None
        };

        #[cfg(target_os = "macos")]
        {
            const QWEN35_QKV_PREP_COMPACT_Q_FLAG: u32 = 0x100;
            let is_decode = pass == PagedPass::Decode;
            let can_fuse_qkv = (!is_decode || seq_len == 1)
                && batch == 1
                && self.head_dim == 256
                && position_ids.is_none()
                && !self.rope.is_scaled()
                && !self.rope.traditional
                && rope_position_offset >= 0
                && !self.q_norm.is_precise_f32()
                && !self.k_norm.is_precise_f32()
                && self.q_norm.eps_f32().to_bits() == self.k_norm.eps_f32().to_bits()
                && self.q_norm.weight().dtype()? == DType::BFloat16
                && self.k_norm.weight().dtype()? == DType::BFloat16
                && queries.dtype()? == DType::BFloat16
                && keys.dtype()? == DType::BFloat16
                && values.dtype()? == DType::BFloat16
                && adapter
                    .paged_operand_dtype()
                    .is_none_or(|d| d == DType::BFloat16)
                && seq_len > 0
                && seq_len <= i64::from(mlx_paged_attn::prefill_plan::PREFILL_MAX_ROWS)
                && rope_position_offset.checked_add(seq_len as i32).is_some()
                && self.num_kv_heads > 0
                && self.num_heads > 0
                && self.num_heads % self.num_kv_heads == 0
                && (attn_layer_idx as usize) < adapter.physical_layer_count()
                && adapter.layer_kv_pool().config().num_kv_heads as i32 == self.num_kv_heads
                && adapter.layer_kv_pool().config().head_size as i32 == self.head_dim
                && first_logical_position.checked_add(seq_len as u32)
                    == Some(adapter.current_token_count())
                && unsafe { mlx_sys::mlx_metal_is_available() };

            if can_fuse_qkv
                && let Some(seq_id) = adapter.active_seq_id()
                && let Ok((k_pool_in, v_pool_in, k_scale_in, v_scale_in, kv_mode)) =
                    adapter.native_fused_write_pool_arrays(attn_layer_idx)
            {
                let block_size = adapter.block_size();
                let base_kv_mode = kv_mode & 0xff;
                let mode_ok = (base_kv_mode == 0 && block_size == 32)
                    || ((base_kv_mode == 1 || base_kv_mode == 3) && block_size >= 1);
                if mode_ok
                    && let Ok((slot_mapping, _)) = adapter.build_single_write_slot_mapping(
                        seq_id,
                        first_logical_position,
                        seq_len as u32,
                        first_logical_position,
                    )
                {
                    let ffi_kv_mode = if is_decode {
                        base_kv_mode | QWEN35_QKV_PREP_COMPACT_Q_FLAG
                    } else {
                        base_kv_mode
                    };
                    let mut out_q_staged: *mut mlx_sys::mlx_array = std::ptr::null_mut();
                    let mut out_k_pool: *mut mlx_sys::mlx_array = std::ptr::null_mut();
                    let mut out_v_pool: *mut mlx_sys::mlx_array = std::ptr::null_mut();
                    let mut out_k_scale: *mut mlx_sys::mlx_array = std::ptr::null_mut();
                    let mut out_v_scale: *mut mlx_sys::mlx_array = std::ptr::null_mut();
                    // SAFETY: all input handles remain live for the duration of the FFI call.
                    let ok = unsafe {
                        mlx_qwen35_paged_qkv_prep_forward(
                            queries.as_raw_ptr(),
                            keys.as_raw_ptr(),
                            values.as_raw_ptr(),
                            self.q_norm.weight().as_raw_ptr(),
                            self.k_norm.weight().as_raw_ptr(),
                            slot_mapping.as_raw_ptr(),
                            k_pool_in.as_raw_ptr(),
                            v_pool_in.as_raw_ptr(),
                            k_scale_in.as_raw_ptr(),
                            v_scale_in.as_raw_ptr(),
                            self.num_heads,
                            self.num_kv_heads,
                            self.head_dim,
                            block_size as i32,
                            self.rope.dims,
                            rope_position_offset,
                            self.q_norm.eps_f32(),
                            self.rope.base,
                            self.rope.scale,
                            ffi_kv_mode,
                            &mut out_q_staged,
                            &mut out_k_pool,
                            &mut out_v_pool,
                            &mut out_k_scale,
                            &mut out_v_scale,
                        )
                    };
                    if ok
                        && !out_q_staged.is_null()
                        && !out_k_pool.is_null()
                        && !out_v_pool.is_null()
                        && !out_k_scale.is_null()
                        && !out_v_scale.is_null()
                    {
                        let q_staged =
                            MxArray::from_handle(out_q_staged, "qwen35_qkv_prep.q_staged")?;
                        let kp_out = MxArray::from_handle(out_k_pool, "qwen35_qkv_prep.k_pool")?;
                        let vp_out = MxArray::from_handle(out_v_pool, "qwen35_qkv_prep.v_pool")?;
                        let ks_out = MxArray::from_handle(out_k_scale, "qwen35_qkv_prep.k_scale")?;
                        let vs_out = MxArray::from_handle(out_v_scale, "qwen35_qkv_prep.v_scale")?;
                        adapter
                            .commit_native_fused_write(
                                attn_layer_idx,
                                kp_out,
                                vp_out,
                                ks_out,
                                vs_out,
                            )
                            .map_err(Error::from_reason)?;
                        if is_decode {
                            // `compact_q` (`chunk_stride = 1`) writes `q_staged` as
                            // row-contiguous `[Hkv, 1, G, D]`, whose flat layout is
                            // identical to `[1, 1, Hq, D]` (zero-copy view, zero extra
                            // `Contiguous` dispatches inside `paged_attend`).
                            let q_4d = q_staged.reshape(&[
                                1,
                                1,
                                self.num_heads as i64,
                                self.head_dim as i64,
                            ])?;
                            let output = paged_attend(
                                adapter,
                                attn_layer_idx,
                                first_logical_position,
                                pass,
                                &q_4d,
                                self.scale,
                                out_dtype,
                            )?;
                            return Ok((output, false));
                        }
                        // Lazy `[1, T, Hq, D]` view over `q_staged`: never evaluated on the
                        // MPP fast path (which consumes `q_staged` directly via the armed
                        // scope), while giving exact post-norm post-RoPE queries if
                        // `force_portable_prefill()` or a non-aligned straddle falls back.
                        let group = (self.num_heads / self.num_kv_heads) as i64;
                        let q_4d = q_staged
                            .slice(
                                &[0, 0, 0, 0],
                                &[
                                    self.num_kv_heads as i64,
                                    seq_len,
                                    group,
                                    self.head_dim as i64,
                                ],
                            )?
                            .transpose(Some(&[1, 0, 2, 3]))?
                            .reshape(&[1, seq_len, self.num_heads as i64, self.head_dim as i64])?;
                        let guard = PrefillScopeGuard::arm(
                            gate_for_scope,
                            Some(&q_staged),
                            first_logical_position as i32,
                            seq_len as i32,
                            self.num_heads,
                            self.num_kv_heads,
                            self.head_dim,
                        );
                        let output = paged_attend(
                            adapter,
                            attn_layer_idx,
                            first_logical_position,
                            pass,
                            &q_4d,
                            self.scale,
                            out_dtype,
                        )?;
                        let fused_rows = guard.disarm();
                        return Ok((
                            output,
                            gate_for_scope.is_some() && fused_rows == seq_len as i32,
                        ));
                    }
                }
            }
        }

        #[cfg(not(target_os = "macos"))]
        {
            let precise_f32 = self.q_norm.is_precise_f32();
            let expected_w_dtype = if precise_f32 {
                DType::Float32
            } else {
                DType::BFloat16
            };
            let seq_len_i32 = i32::try_from(seq_len).ok();
            let can_fuse_qkv = pass != PagedPass::Decode
                && batch == 1
                && self.head_dim == 256
                && position_ids.is_none()
                && !self.rope.is_scaled()
                && !self.rope.traditional
                && rope_position_offset >= 0
                && precise_f32 == self.k_norm.is_precise_f32()
                && self.q_norm.eps_f32().to_bits() == self.k_norm.eps_f32().to_bits()
                && self.q_norm.weight().dtype()? == expected_w_dtype
                && self.k_norm.weight().dtype()? == expected_w_dtype
                && queries.dtype()? == DType::BFloat16
                && keys.dtype()? == DType::BFloat16
                && values.dtype()? == DType::BFloat16
                && adapter
                    .paged_operand_dtype()
                    .is_none_or(|d| d == DType::BFloat16)
                && seq_len > 0
                && seq_len_i32.is_some_and(|n| rope_position_offset.checked_add(n).is_some())
                && self.num_kv_heads > 0
                && self.num_heads > 0
                && self.num_heads % self.num_kv_heads == 0
                && (attn_layer_idx as usize) < adapter.physical_layer_count()
                && adapter.layer_kv_pool().config().num_kv_heads as i32 == self.num_kv_heads
                && adapter.layer_kv_pool().config().head_size as i32 == self.head_dim
                && first_logical_position.checked_add(seq_len as u32)
                    == Some(adapter.current_token_count())
                && crate::accelerator::cuda_ops_available();

            if can_fuse_qkv
                && let Some(seq_len_i32) = seq_len_i32
                && let Some(seq_id) = adapter.active_seq_id()
                && let Ok((k_pool_in, v_pool_in, k_scale_in, v_scale_in, kv_mode)) =
                    adapter.native_cuda_fused_write_pool_arrays(attn_layer_idx)
            {
                let block_size = adapter.block_size();
                let mode_ok = block_size >= 1 && (kv_mode != 0 || block_size == 32);
                if mode_ok
                    && let Ok((slot_mapping, _)) = adapter.build_single_write_slot_mapping(
                        seq_id,
                        first_logical_position,
                        seq_len as u32,
                        first_logical_position,
                    )
                {
                    let mut out_q: *mut mlx_sys::mlx_array = std::ptr::null_mut();
                    let mut out_k_pool: *mut mlx_sys::mlx_array = std::ptr::null_mut();
                    let mut out_v_pool: *mut mlx_sys::mlx_array = std::ptr::null_mut();
                    let mut out_k_scale: *mut mlx_sys::mlx_array = std::ptr::null_mut();
                    let mut out_v_scale: *mut mlx_sys::mlx_array = std::ptr::null_mut();
                    // SAFETY: all input handles remain live for the duration of the FFI call.
                    let ok = unsafe {
                        mlx_sys::mlx_paged_qk_norm_rope_kv_write_cuda(
                            queries.as_raw_ptr(),
                            keys.as_raw_ptr(),
                            values.as_raw_ptr(),
                            self.q_norm.weight().as_raw_ptr(),
                            self.k_norm.weight().as_raw_ptr(),
                            slot_mapping.as_raw_ptr(),
                            k_pool_in.as_raw_ptr(),
                            v_pool_in.as_raw_ptr(),
                            k_scale_in.as_raw_ptr(),
                            v_scale_in.as_raw_ptr(),
                            self.num_heads,
                            self.num_kv_heads,
                            self.head_dim,
                            block_size as i32,
                            self.rope.dims,
                            rope_position_offset,
                            self.q_norm.eps_f32(),
                            self.rope.base,
                            self.rope.scale,
                            kv_mode,
                            precise_f32,
                            &mut out_q,
                            &mut out_k_pool,
                            &mut out_v_pool,
                            &mut out_k_scale,
                            &mut out_v_scale,
                        )
                    };
                    if ok
                        && !out_q.is_null()
                        && !out_k_pool.is_null()
                        && !out_v_pool.is_null()
                        && !out_k_scale.is_null()
                        && !out_v_scale.is_null()
                    {
                        let q_rot = MxArray::from_handle(out_q, "qwen35_cuda_paged_qkv_prep.q")?;
                        let kp_out =
                            MxArray::from_handle(out_k_pool, "qwen35_cuda_paged_qkv_prep.k_pool")?;
                        let vp_out =
                            MxArray::from_handle(out_v_pool, "qwen35_cuda_paged_qkv_prep.v_pool")?;
                        let ks_out = MxArray::from_handle(
                            out_k_scale,
                            "qwen35_cuda_paged_qkv_prep.k_scale",
                        )?;
                        let vs_out = MxArray::from_handle(
                            out_v_scale,
                            "qwen35_cuda_paged_qkv_prep.v_scale",
                        )?;
                        adapter
                            .commit_native_fused_write(
                                attn_layer_idx,
                                kp_out,
                                vp_out,
                                ks_out,
                                vs_out,
                            )
                            .map_err(Error::from_reason)?;
                        let q_4d = q_rot.reshape(&[
                            1,
                            seq_len,
                            self.num_heads as i64,
                            self.head_dim as i64,
                        ])?;
                        let guard = CudaPrefillGateScopeGuard::arm(
                            gate_for_scope,
                            first_logical_position as i32,
                            seq_len_i32,
                            self.num_heads,
                            self.num_kv_heads,
                            self.head_dim,
                        );
                        let output = paged_attend(
                            adapter,
                            attn_layer_idx,
                            first_logical_position,
                            pass,
                            &q_4d,
                            self.scale,
                            out_dtype,
                        )?;
                        let fused_rows = guard.disarm();
                        return Ok((
                            output,
                            gate_for_scope.is_some() && fused_rows == seq_len_i32,
                        ));
                    }
                }
            }
        }

        // QK normalization on the last dim.
        let queries = self.q_norm.forward(queries)?;
        let keys = self.k_norm.forward(&keys)?;

        // RoPE: 3-row M-RoPE over `position_ids` for image-bearing prefill,
        // standard scalar offset otherwise. The M-RoPE arm reproduces the flat
        // path's layout and transpose order exactly ([B,T,H,D] -> [B,H,T,D] ->
        // rotate -> [B,T,H,D]) so the rotation is bf16-bit-identical to flat;
        // the `None` (text-only) arm matches the flat path's scalar-offset
        // behaviour.
        let (queries, keys) = if let (Some(pos_ids), Some(mrope)) = (position_ids, &self.mrope) {
            // Qwen3.5-VL uses the INTERLEAVED (stride-3) per-frequency axis
            // selector, NOT PaddleOCR-VL's contiguous-chunk (sectioned) one.
            //
            // Every full-attention layer in one forward pass shares
            // byte-identical `pos_ids`/`mrope_section`/dtype, so the cos/sin
            // table build + axis-selector gather only needs to run once per
            // forward pass (see `mrope_cache`'s doc comment above), not once
            // per full-attention layer.
            let (cos_final, sin_final) = match mrope_cache {
                Some(cached) => cached.clone(),
                None => {
                    let (cos, sin) = mrope.forward(&queries, pos_ids)?;
                    let selected = match self.rope_mode {
                        RopeMode::MRoPE => {
                            select_interleaved_cos_sin(&cos, &sin, mrope.mrope_section_arr())?
                        }
                        RopeMode::Temporal => {
                            let cos_batch = cos.shape_at(1)?;
                            let cos_seq = cos.shape_at(2)?;
                            let rope_dim = cos.shape_at(3)?;
                            (
                                cos.slice_axis(0, 0, 1)?
                                    .reshape(&[cos_batch, 1, cos_seq, rope_dim])?,
                                sin.slice_axis(0, 0, 1)?
                                    .reshape(&[cos_batch, 1, cos_seq, rope_dim])?,
                            )
                        }
                    };
                    *mrope_cache = Some(selected.clone());
                    selected
                }
            };
            let q_t = queries.transpose(Some(&[0, 2, 1, 3]))?;
            let k_t = keys.transpose(Some(&[0, 2, 1, 3]))?;
            let (q_out, k_out) = apply_interleaved_rotary(&q_t, &k_t, &cos_final, &sin_final)?;
            let q_out = q_out.transpose(Some(&[0, 2, 1, 3]))?;
            let k_out = k_out.transpose(Some(&[0, 2, 1, 3]))?;
            (q_out, k_out)
        } else {
            // Scalar-offset RoPE. `rope_position_offset` decouples the
            // rotation position from the physical KV slot: a turn that
            // warm-continues an image prefill rotates at the compressed
            // M-RoPE position (physical slot + a negative cross-turn delta)
            // while K/V still writes at the physical slot below. Text turns
            // pass `rope_position_offset == first_logical_position as i32`.
            //
            // `fast::rope` varies the rotation position along axis -2 of its
            // input, so it must see the [B, H, T, D] layout (token axis at
            // -2) — matching mlx-lm and the flat `forward` above. Applying
            // it on [B, T, H, D] rotates along the HEAD axis, collapsing
            // per-token positions within any multi-token chunk.
            let rope_offset = rope_position_offset;
            let q_t = queries.transpose(Some(&[0, 2, 1, 3]))?;
            let k_t = keys.transpose(Some(&[0, 2, 1, 3]))?;
            let q_rot = self.rope.forward(&q_t, Some(rope_offset))?;
            let k_rot = self.rope.forward(&k_t, Some(rope_offset))?;
            (
                q_rot.transpose(Some(&[0, 2, 1, 3]))?,
                k_rot.transpose(Some(&[0, 2, 1, 3]))?,
            )
        };

        let (queries, keys, values) =
            self.paged_attention_operands(&queries, &keys, &values, adapter.paged_operand_dtype())?;
        paged_store(
            adapter,
            attn_layer_idx,
            first_logical_position,
            pass,
            &keys,
            &values,
        )?;
        #[cfg(target_os = "macos")]
        {
            let guard = PrefillScopeGuard::arm(
                gate_for_scope,
                None,
                first_logical_position as i32,
                seq_len as i32,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
            );
            let output = paged_attend(
                adapter,
                attn_layer_idx,
                first_logical_position,
                pass,
                &queries,
                self.scale,
                out_dtype,
            )?;
            let fused_rows = guard.disarm();
            Ok((
                output,
                gate_for_scope.is_some() && fused_rows == seq_len as i32,
            ))
        }
        #[cfg(not(target_os = "macos"))]
        {
            let guard = CudaPrefillGateScopeGuard::arm(
                gate_for_scope,
                first_logical_position as i32,
                seq_len as i32,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
            );
            let output = paged_attend(
                adapter,
                attn_layer_idx,
                first_logical_position,
                pass,
                &queries,
                self.scale,
                out_dtype,
            )?;
            let fused_rows = guard.disarm();
            Ok((
                output,
                gate_for_scope.is_some() && fused_rows == seq_len as i32,
            ))
        }
    }

    /// Q/gate, K and V of a wave `[N, T, H]`, each lane's rows with the bits
    /// [`Self::project_mixer`] gives that lane alone: a packed block-order
    /// Q/gate takes one `forward_lanes` per projection (the mixed dispatch
    /// keeps the standalone projections' bits); any other layout, and a
    /// K-quant Tiled64 projection off the lane tier (its 8-row `forward` is
    /// not the mixed dispatch's tile), runs `project_mixer` per lane.
    #[cfg(not(feature = "test-hooks"))]
    fn project_mixer_lanes(
        &self,
        x: &MxArray,
        lanes: i64,
        seq_len: i64,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
        self.project_mixer_lanes_inner(x, lanes, seq_len)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn project_mixer_lanes(
        &self,
        x: &MxArray,
        lanes: i64,
        seq_len: i64,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
        self.project_mixer_lanes_inner(x, lanes, seq_len)
    }

    fn project_mixer_lanes_inner(
        &self,
        x: &MxArray,
        lanes: i64,
        seq_len: i64,
    ) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
        let hidden = x.shape_at(2)?;
        let off_tier = |projection: &LinearProj| -> Result<bool> {
            Ok(
                matches!(projection, LinearProj::Quantized(q) if q.is_kquant_tiled())
                    && !projection.lane_tier_holds(hidden)?,
            )
        };
        let mixer_off_tier = match &self.kv_proj {
            Some((merged, _)) => off_tier(&self.q_proj)? || off_tier(merged)?,
            None => off_tier(&self.q_proj)? || off_tier(&self.k_proj)? || off_tier(&self.v_proj)?,
        };
        if self.q_gate_block_t.is_some() || !self.q_proj.has_q_gate_block_layout() || mixer_off_tier
        {
            let mut parts: [Vec<MxArray>; 4] = Default::default();
            for lane in 0..lanes {
                let x_lane = x.slice_axis(0, lane, lane + 1)?;
                let (q, g, k, v) = self.project_mixer(&x_lane, 1, seq_len)?;
                for (part, array) in parts.iter_mut().zip([q, g, k, v]) {
                    part.push(array);
                }
            }
            let [q, g, k, v] =
                parts.map(|part| MxArray::concatenate_many(part.iter().collect(), Some(0)));
            return Ok((q?, g?, k?, v?));
        }
        let hd = i64::from(self.num_heads * self.head_dim);
        let qg = self.q_proj.forward_lanes(x)?.split_sections(&[hd], 2)?;
        let queries = qg[0].reshape(&[
            lanes,
            seq_len,
            i64::from(self.num_heads),
            i64::from(self.head_dim),
        ])?;
        let (keys, values) = if let Some((merged, k_rows)) = &self.kv_proj {
            let kv = merged.forward_lanes(x)?.split_sections(&[*k_rows], 2)?;
            (kv[0].clone(), kv[1].clone())
        } else {
            (self.k_proj.forward_lanes(x)?, self.v_proj.forward_lanes(x)?)
        };
        Ok((queries, qg[1].clone(), keys, values))
    }

    /// One verify wave of this layer: `x` `[N, T, H]`, lane `i`'s rows for
    /// `lanes[i]`, each lane's rows already recorded. Each lane's output
    /// rows and stored K/V are the bits [`Self::forward_paged`] gives that
    /// lane alone (`PagedPass::Verify` at its own position, its own pages
    /// and splits): the projections run once over the stacked lanes, the
    /// store and the attention once per lane.
    pub fn forward_paged_wave(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        lanes: &[PagedWaveLane],
    ) -> Result<MxArray> {
        self.forward_paged_wave_residual(x, adapter, attn_layer_idx, lanes, None)
    }

    /// [`Self::forward_paged_wave`]; with `residual` (`[N, T, H]`) the
    /// output is the whole hidden state, the output projection adding it in
    /// its planes `_r` store over the lanes where
    /// [`Self::o_proj_verify_lanes_route`] holds.
    pub(crate) fn forward_paged_wave_residual(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        lanes: &[PagedWaveLane],
        residual: Option<&MxArray>,
    ) -> Result<MxArray> {
        let shape = x.shape()?;
        if lanes.is_empty()
            || shape.as_ref().len() != 3
            || shape[0] != lanes.len() as i64
            || shape[1] <= 0
        {
            return Err(Error::from_reason(format!(
                "Qwen3_5Attention::forward_paged_wave expects [N,T,H] for {} lanes, got {:?}",
                lanes.len(),
                shape.as_ref()
            )));
        }
        for (i, lane) in lanes.iter().enumerate() {
            if lanes[..i].iter().any(|peer| peer.seq == lane.seq) {
                return Err(Error::from_reason(format!(
                    "Qwen3_5Attention::forward_paged_wave: sequence {} is two lanes",
                    lane.seq
                )));
            }
        }
        let batch = shape[0];
        let seq_len = shape[1];
        let (queries, gate, keys, values) = self.project_mixer_lanes(x, batch, seq_len)?;
        let out_dtype = x.dtype()?;
        let mut outputs = Vec::with_capacity(lanes.len());
        let mut all_gated = true;
        let mut any_gated = false;
        for (i, lane) in lanes.iter().enumerate() {
            let i = i as i64;
            adapter
                .activate_request(lane.seq)
                .map_err(Error::from_reason)?;
            let lane_gate = gate.slice_axis(0, i, i + 1)?;
            let (lane_out, lane_gated) = self.attend_projected(
                &queries.slice_axis(0, i, i + 1)?,
                &keys.slice_axis(0, i, i + 1)?,
                &values.slice_axis(0, i, i + 1)?,
                Some(&lane_gate),
                adapter,
                attn_layer_idx,
                lane.first_logical_position,
                PagedPass::Verify,
                None,
                lane.rope_position_offset,
                &mut None,
                out_dtype,
            )?;
            all_gated &= lane_gated;
            any_gated |= lane_gated;
            outputs.push((lane_out, lane_gate, lane_gated));
        }
        let gated_output = if all_gated {
            let outs: Vec<&MxArray> = outputs.iter().map(|(o, _, _)| o).collect();
            MxArray::concatenate_many(outs, Some(0))?
        } else if !any_gated {
            let outs: Vec<&MxArray> = outputs.iter().map(|(o, _, _)| o).collect();
            let output = MxArray::concatenate_many(outs, Some(0))?;
            Activations::sigmoid_mul_compiled(&gate, &output)?
        } else {
            let mut gated_lanes = Vec::with_capacity(outputs.len());
            for (lane_out, lane_gate, lane_gated) in outputs {
                if lane_gated {
                    gated_lanes.push(lane_out);
                } else {
                    gated_lanes.push(Activations::sigmoid_mul_compiled(&lane_gate, &lane_out)?);
                }
            }
            MxArray::concatenate_many(gated_lanes.iter().collect(), Some(0))?
        };
        match residual {
            Some(residual) => self
                .o_proj
                .forward_verify_lanes_mixer(&gated_output, residual),
            None => self.o_proj.forward_lanes(&gated_output),
        }
    }

    /// Whether a verify wave of `lanes` lanes reaches the output
    /// projection's planes.
    pub(crate) fn o_proj_verify_lanes_route(&self, lanes: i64) -> bool {
        self.o_proj.verify_lanes_residual_route(lanes)
    }

    /// The K/V half of a text prefill [`Self::forward_paged`]: the same
    /// keys and values, stored at the same rows, and nothing attended (Splash
    /// `QwenTarget::planOutputRows`: a last layer no one reads stores only).
    /// The fused mixer route stays when it applies: its K/V are siblings of
    /// one dispatch, so only that route gives their bits.
    pub(crate) fn store_paged_kv(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        first_logical_position: u32,
        rope_position_offset: i32,
    ) -> Result<()> {
        self.store_paged_kv_impl(
            AttnInput::Normed(x),
            adapter,
            attn_layer_idx,
            first_logical_position,
            rope_position_offset,
        )
    }

    /// CUDA Sym8 pre-quantized variant of [`Self::store_paged_kv`].
    pub(crate) fn store_paged_kv_prequant_sym8(
        &self,
        x_i8: &MxArray,
        s_x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        first_logical_position: u32,
        rope_position_offset: i32,
    ) -> Result<()> {
        self.store_paged_kv_impl(
            AttnInput::PrequantSym8 { x_i8, s_x },
            adapter,
            attn_layer_idx,
            first_logical_position,
            rope_position_offset,
        )
    }

    fn store_paged_kv_impl(
        &self,
        input: AttnInput<'_>,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        first_logical_position: u32,
        rope_position_offset: i32,
    ) -> Result<()> {
        let (batch, seq_len) = match input {
            AttnInput::Normed(x) => (x.shape_at(0)?, x.shape_at(1)?),
            AttnInput::PrequantSym8 { x_i8, .. } => (x_i8.shape_at(0)?, x_i8.shape_at(1)?),
        };
        let int8_act = adapter.activations() == crate::transformer::Activations::Auto;
        let (keys, values) = match input {
            AttnInput::Normed(x) => match self.project_mixer_fused(x, batch, seq_len)? {
                Some((_, _, keys, values)) => (keys, values),
                None if int8_act => self.project_kv_int8_prefill(x)?,
                None => self.project_kv(x)?,
            },
            AttnInput::PrequantSym8 { x_i8, s_x } => {
                let Some((_, kv_target)) = self.sym8_mixer_targets()? else {
                    return Err(Error::from_reason(
                        "Qwen3_5Attention::store_paged_kv_prequant_sym8 called on non-Sym8 layer",
                    ));
                };
                let prefix = [batch, seq_len];
                match kv_target {
                    Sym8KvTarget::Merged(kv_ql, k_rows) => {
                        let kv =
                            kv_ql.forward_prequantized_sym8(x_i8, s_x, &prefix, DType::BFloat16)?;
                        let kv_split = kv.split_sections(&[k_rows], 2)?;
                        (kv_split[0].clone(), kv_split[1].clone())
                    }
                    Sym8KvTarget::Split(k_ql, v_ql) => (
                        k_ql.forward_prequantized_sym8(x_i8, s_x, &prefix, DType::BFloat16)?,
                        v_ql.forward_prequantized_sym8(x_i8, s_x, &prefix, DType::BFloat16)?,
                    ),
                }
            }
        };
        let keys = keys.reshape(&[
            batch,
            seq_len,
            self.num_kv_heads as i64,
            self.head_dim as i64,
        ])?;
        let values = values.reshape(&[
            batch,
            seq_len,
            self.num_kv_heads as i64,
            self.head_dim as i64,
        ])?;
        let keys = self.k_norm.forward(&keys)?;
        let k_t = keys.transpose(Some(&[0, 2, 1, 3]))?;
        let keys = self
            .rope
            .forward(&k_t, Some(rope_position_offset))?
            .transpose(Some(&[0, 2, 1, 3]))?;
        let cache_dtype = adapter.paged_operand_dtype();
        let keys = self.paged_attention_operand(&keys, cache_dtype)?;
        let values = self.paged_attention_operand(&values, cache_dtype)?;
        let (keys, values) = match cache_dtype {
            Some(dtype) => {
                let cast = |x: MxArray| -> Result<MxArray> {
                    if x.dtype()? == dtype {
                        Ok(x)
                    } else {
                        x.astype(dtype)
                    }
                };
                (cast(keys)?, cast(values)?)
            }
            None if keys.dtype()? == values.dtype()? => (keys, values),
            None => {
                return Err(Error::from_reason(format!(
                    "paged attention operands {:?}/{:?} need the pool's io dtype",
                    keys.dtype()?,
                    values.dtype()?
                )));
            }
        };
        paged_store(
            adapter,
            attn_layer_idx,
            first_logical_position,
            PagedPass::Prefill,
            &keys,
            &values,
        )
    }

    /// Paged prefill tail pruning (final chunk, final `FullAttentionPaged` layer):
    /// stores K/V for ALL rows `[0..seq_len)` into the paged pool, then runs
    /// Q/gate, `q_norm`, scalar RoPE, `paged_attend`, sigmoid gate, and `o_proj`
    /// on ONLY the last row (`seq_len - 1`), returning `[1, 1, hidden_size]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_paged_last_row_prefill(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        first_logical_position: u32,
        rope_position_offset: i32,
    ) -> Result<MxArray> {
        self.forward_paged_last_row_prefill_impl(
            AttnInput::Normed(x),
            adapter,
            attn_layer_idx,
            first_logical_position,
            rope_position_offset,
        )
    }

    /// CUDA Sym8 pre-quantized variant of [`Self::forward_paged_last_row_prefill`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_paged_last_row_prefill_prequant_sym8(
        &self,
        x_i8: &MxArray,
        s_x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        first_logical_position: u32,
        rope_position_offset: i32,
    ) -> Result<MxArray> {
        self.forward_paged_last_row_prefill_impl(
            AttnInput::PrequantSym8 { x_i8, s_x },
            adapter,
            attn_layer_idx,
            first_logical_position,
            rope_position_offset,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_paged_last_row_prefill_impl(
        &self,
        input: AttnInput<'_>,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        first_logical_position: u32,
        rope_position_offset: i32,
    ) -> Result<MxArray> {
        let (batch, seq_len, out_dtype) = match input {
            AttnInput::Normed(x) => (x.shape_at(0)?, x.shape_at(1)?, x.dtype()?),
            AttnInput::PrequantSym8 { x_i8, .. } => {
                (x_i8.shape_at(0)?, x_i8.shape_at(1)?, DType::BFloat16)
            }
        };
        if batch != 1 || seq_len <= 1 {
            return Err(Error::from_reason(format!(
                "Qwen3_5Attention::forward_paged_last_row_prefill expects [1, T > 1, H], got [{batch}, {seq_len}]"
            )));
        }
        // Step 1: Store K/V for ALL rows into the paged pool.
        self.store_paged_kv_impl(
            input,
            adapter,
            attn_layer_idx,
            first_logical_position,
            rope_position_offset,
        )?;
        // Step 2: Project Q and gate on ONLY the last row (`seq_len - 1`).
        let (queries, gate) = match input {
            AttnInput::Normed(x) => {
                let x_last = x.slice_axis(1, seq_len - 1, seq_len)?;
                self.project_q_gate(&x_last, batch, 1)?
            }
            AttnInput::PrequantSym8 { x_i8, s_x } => {
                let Some((q_ql, _)) = self.sym8_mixer_targets()? else {
                    return Err(Error::from_reason(
                        "Qwen3_5Attention::forward_paged_last_row_prefill_prequant_sym8 called on non-Sym8 layer",
                    ));
                };
                let x_i8_last = x_i8.slice_axis(1, seq_len - 1, seq_len)?;
                let s_x_last = s_x.slice_axis(1, seq_len - 1, seq_len)?;
                let q_out =
                    q_ql.forward_prequantized_sym8(&x_i8_last, &s_x_last, &[batch, 1], out_dtype)?;
                let hd = i64::from(self.num_heads * self.head_dim);
                if q_ql.has_q_gate_block_layout() {
                    let qg = q_out.split_sections(&[hd], 2)?;
                    let queries = qg[0].reshape(&[
                        batch,
                        1,
                        i64::from(self.num_heads),
                        i64::from(self.head_dim),
                    ])?;
                    (queries, qg[1].clone())
                } else {
                    let q_per_head = q_out.reshape(&[
                        batch,
                        1,
                        i64::from(self.num_heads),
                        i64::from(self.head_dim * 2),
                    ])?;
                    let queries = q_per_head.slice_axis(3, 0, i64::from(self.head_dim))?;
                    let gate = q_per_head
                        .slice_axis(3, i64::from(self.head_dim), i64::from(self.head_dim * 2))?
                        .reshape(&[batch, 1, hd])?;
                    (queries, gate)
                }
            }
        };
        let queries = self.q_norm.forward(&queries)?;
        let q_t = queries.transpose(Some(&[0, 2, 1, 3]))?;
        let last_rope_offset = rope_position_offset + (seq_len as i32) - 1;
        let queries = self
            .rope
            .forward(&q_t, Some(last_rope_offset))?
            .transpose(Some(&[0, 2, 1, 3]))?;
        let cache_dtype = adapter.paged_operand_dtype();
        let queries = self.paged_attention_operand(&queries, cache_dtype)?;
        let queries = match cache_dtype {
            Some(dtype) if queries.dtype()? != dtype => queries.astype(dtype)?,
            _ => queries,
        };
        let last_logical_position = first_logical_position + (seq_len as u32) - 1;
        let output = paged_attend(
            adapter,
            attn_layer_idx,
            last_logical_position,
            PagedPass::Prefill,
            &queries,
            self.scale,
            out_dtype,
        )?;
        let gated_output = Activations::sigmoid_mul_compiled(&gate, &output)?;
        self.o_proj.forward(&gated_output)
    }

    /// Uniform-width hybrid decode and MTP verification. GDN keeps [N,T,H];
    /// only attention packs the time axis into per-request paged query rows.
    pub(crate) fn forward_paged_batched(
        &self,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        rows: &[(SeqId, u32)],
        preserve_singleton_projection_graphs: bool,
    ) -> Result<MxArray> {
        let shape = x.shape()?;
        if rows.is_empty()
            || shape.as_ref().len() != 3
            || shape[0] != rows.len() as i64
            || shape[1] <= 0
        {
            return Err(Error::from_reason(format!(
                "Qwen3_5Attention::forward_paged_batched expects [N,T,H] for {} rows, got {:?}",
                rows.len(),
                shape.as_ref()
            )));
        }

        let batch = rows.len() as i64;
        let seq_len = shape[1];
        let offsets = rows
            .iter()
            .map(|&(seq_id, position)| {
                i32::try_from(position).map_err(|_| {
                    Error::from_reason(format!(
                        "Qwen3.5 batched decode sequence {seq_id} position {position} exceeds i32::MAX"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let offsets = MxArray::from_int32(&offsets, &[batch])?;
        let seq_ids = rows.iter().map(|&(seq_id, _)| seq_id).collect::<Vec<_>>();

        // Row-exact loads (K-quant projections) and the MoE MTP verify retain a
        // separate projection graph per owner.
        // Packed kernels may select a different reduction path for `B > 1`,
        // which can change greedy tokens even though the paged attention
        // operation itself is row-independent. Projection rows are cheap to
        // concatenate and K/V attention below remains one genuine batch.
        let (queries, gate, keys, values) = if preserve_singleton_projection_graphs {
            let mut query_rows = Vec::with_capacity(rows.len());
            let mut gate_rows = Vec::with_capacity(rows.len());
            let mut key_rows = Vec::with_capacity(rows.len());
            let mut value_rows = Vec::with_capacity(rows.len());
            for row in 0..rows.len() {
                let x_row = x.slice_axis(0, row as i64, row as i64 + 1)?;
                let (query, gate, key_raw, value_raw) = self.project_mixer(&x_row, 1, seq_len)?;
                query_rows.push(self.q_norm.forward(&query)?);
                gate_rows.push(gate);
                let key = key_raw.reshape(&[
                    1,
                    seq_len,
                    self.num_kv_heads as i64,
                    self.head_dim as i64,
                ])?;
                key_rows.push(self.k_norm.forward(&key)?);
                value_rows.push(value_raw.reshape(&[
                    1,
                    seq_len,
                    self.num_kv_heads as i64,
                    self.head_dim as i64,
                ])?);
            }
            (
                MxArray::concatenate_many(query_rows.iter().collect(), Some(0))?,
                MxArray::concatenate_many(gate_rows.iter().collect(), Some(0))?,
                MxArray::concatenate_many(key_rows.iter().collect(), Some(0))?,
                MxArray::concatenate_many(value_rows.iter().collect(), Some(0))?,
            )
        } else {
            let (queries, gate, key_raw, value_raw) = self.project_mixer(x, batch, seq_len)?;
            let queries = self.q_norm.forward(&queries)?;
            let keys = self.k_norm.forward(&key_raw.reshape(&[
                batch,
                seq_len,
                self.num_kv_heads as i64,
                self.head_dim as i64,
            ])?)?;
            let values = value_raw.reshape(&[
                batch,
                seq_len,
                self.num_kv_heads as i64,
                self.head_dim as i64,
            ])?;
            (queries, gate, keys, values)
        };
        let queries = queries.transpose(Some(&[0, 2, 1, 3]))?;
        let queries = self.rope.forward_with_offsets(&queries, &offsets)?;
        let keys = keys.transpose(Some(&[0, 2, 1, 3]))?;
        let keys = self.rope.forward_with_offsets(&keys, &offsets)?;
        let values = values.transpose(Some(&[0, 2, 1, 3]))?;
        let (queries, keys, values) =
            self.paged_attention_operands(&queries, &keys, &values, adapter.paged_operand_dtype())?;

        let output = if seq_len == 1 {
            let queries = queries.squeeze(Some(&[2]))?;
            let keys = keys.squeeze(Some(&[2]))?;
            let values = values.squeeze(Some(&[2]))?;
            adapter
                .update_keys_values_native_batched(attn_layer_idx, &keys, &values, rows)
                .map_err(Error::from_reason)?;
            adapter
                .gather_kv_for_decode_graph_batched(
                    attn_layer_idx,
                    &queries,
                    &seq_ids,
                    self.scale,
                    1.0,
                )
                .map_err(Error::from_reason)?
        } else {
            let packed = |array: &MxArray, heads: i32| -> Result<MxArray> {
                array.transpose(Some(&[0, 2, 1, 3]))?.reshape(&[
                    batch * seq_len,
                    heads as i64,
                    self.head_dim as i64,
                ])
            };
            let queries = packed(&queries, self.num_heads)?;
            let keys = packed(&keys, self.num_kv_heads)?;
            let values = packed(&values, self.num_kv_heads)?;
            let ragged = rows
                .iter()
                .map(|&(seq_id, position)| {
                    crate::transformer::paged_kv_cache_adapter::PagedRaggedRow {
                        seq_id,
                        first_logical_position: position,
                        query_len: seq_len as u32,
                    }
                })
                .collect::<Vec<_>>();
            adapter
                .update_keys_values_native_ragged(attn_layer_idx, &keys, &values, &ragged)
                .map_err(Error::from_reason)?;
            adapter
                .gather_kv_for_ragged_graph(attn_layer_idx, &queries, &ragged, self.scale, 1.0)
                .map_err(Error::from_reason)?
        }
        .astype(x.dtype()?)?
        .reshape(&[batch, seq_len, (self.num_heads * self.head_dim) as i64])?;
        let output = Activations::sigmoid_mul_compiled(&gate, &output)?;
        if preserve_singleton_projection_graphs {
            let projected = (0..rows.len())
                .map(|row| {
                    let row = output.slice_axis(0, row as i64, row as i64 + 1)?;
                    self.o_proj.forward(&row)
                })
                .collect::<Result<Vec<_>>>()?;
            MxArray::concatenate_many(projected.iter().collect(), Some(0))
        } else {
            self.o_proj.forward(&output)
        }
    }

    /// Initialize M-RoPE for VLM mode.
    pub fn init_mrope(
        &mut self,
        mrope_section: Vec<i32>,
        rope_theta: f64,
        max_position_embeddings: i32,
        rope_dims: i32,
        scaling: &RopeScaling,
    ) -> Result<()> {
        // Use rope_dims (head_dim * partial_rotary_factor), not full head_dim
        self.mrope = Some(if scaling.yarn() {
            // Splash `ROPE_BUILD_TABLES`: every M-RoPE axis takes the target table.
            MultimodalRoPE::with_inverse_frequencies(
                rope_dims,
                mrope_section,
                &rotary_inverse_frequencies(rope_theta as f32, (rope_dims / 2) as u32, scaling)?,
                scaling.attention_factor(),
            )?
        } else {
            MultimodalRoPE::new(
                rope_dims,
                max_position_embeddings,
                Some(rope_theta),
                mrope_section,
            )?
        });
        Ok(())
    }

    /// Whether M-RoPE (`mrope_section`) has been initialized on this layer.
    pub(crate) fn has_mrope(&self) -> bool {
        self.mrope.is_some()
    }

    /// Set the rotary position embedding mode used when 3D `position_ids` +
    /// `mrope` are active.
    #[allow(dead_code)]
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn set_rope_mode(&mut self, mode: RopeMode) {
        self.rope_mode = mode;
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn set_rope_mode(&mut self, mode: RopeMode) {
        self.rope_mode = mode;
    }

    // ========== Weight accessors (standard mode) ==========

    pub fn set_q_proj_weight(&mut self, w: &MxArray) -> Result<()> {
        self.q_gate_block_t = None; // invalidate block-order cache
        self.q_gate_block_bias = None;
        self.q_proj.set_weight(w, "q_proj")
    }
    pub fn set_k_proj_weight(&mut self, w: &MxArray) -> Result<()> {
        self.kv_proj = None;
        self.k_proj.set_weight(w, "k_proj")
    }
    pub fn set_v_proj_weight(&mut self, w: &MxArray) -> Result<()> {
        self.kv_proj = None;
        self.v_proj.set_weight(w, "v_proj")
    }
    pub fn set_o_proj_weight(&mut self, w: &MxArray) -> Result<()> {
        self.o_proj.set_weight(w, "o_proj")
    }
    pub fn set_q_proj_bias(&mut self, b: Option<&MxArray>) -> Result<()> {
        self.q_gate_block_t = None;
        self.q_gate_block_bias = None;
        self.q_proj.set_bias(b, "q_proj")
    }
    pub fn set_k_proj_bias(&mut self, b: Option<&MxArray>) -> Result<()> {
        self.kv_proj = None;
        self.k_proj.set_bias(b, "k_proj")
    }
    pub fn set_v_proj_bias(&mut self, b: Option<&MxArray>) -> Result<()> {
        self.kv_proj = None;
        self.v_proj.set_bias(b, "v_proj")
    }
    pub fn set_o_proj_bias(&mut self, b: Option<&MxArray>) -> Result<()> {
        self.o_proj.set_bias(b, "o_proj")
    }
    pub fn set_q_norm_weight(&mut self, w: &MxArray, compute_dtype: DType) -> Result<()> {
        self.q_norm
            .set_weight(&super::sidecar_to_compute_dtype(w, compute_dtype)?)
    }
    pub fn set_k_norm_weight(&mut self, w: &MxArray, compute_dtype: DType) -> Result<()> {
        self.k_norm
            .set_weight(&super::sidecar_to_compute_dtype(w, compute_dtype)?)
    }

    /// Enable Float32 RMSNorm evaluation on `q_norm` and `k_norm`.
    pub(crate) fn set_precise_f32_norms(&mut self) {
        self.q_norm.set_precise_f32();
        self.k_norm.set_precise_f32();
    }

    /// Precompute the block-ordered `[hidden, 2*H*D]` q_proj weight (queries
    /// flat | gate flat) so `project_q_gate` can split queries vs. gate as
    /// two flat, row-contiguous slices instead of reshaping to
    /// `[B,T,H,2D]` and slicing per head. See `q_gate_block_t`'s doc
    /// comment for why the checkpoint's native per-head-interleaved column
    /// order forces a strided copy on every call.
    ///
    /// Safe to call repeatedly (idempotent). Affine and native GGUF K/IQ
    /// q_proj consume their native-order packed operands and replace them with
    /// materialized block-order arrays. Other quantization modes remain on the
    /// fallback.
    pub fn finalize_q_gate_block(&mut self) -> Result<()> {
        let h = self.num_heads as i64;
        let d = self.head_dim as i64;

        if let LinearProj::Quantized(q_lin) = &mut self.q_proj {
            q_lin.finalize_packed_q_gate_block(self.num_heads, self.head_dim)?;
            return Ok(());
        }

        let LinearProj::Standard(q_lin) = &self.q_proj else {
            return Err(Error::from_reason(
                "Qwen3.5 q_proj changed variants while finalizing the block layout",
            ));
        };

        let weight = q_lin.get_weight(); // [2*H*D, hidden], per-head-interleaved
        let hidden = weight.shape_at(1)?;
        let w_per_head = weight.reshape(&[h, 2 * d, hidden])?;
        let w_q = w_per_head.slice_axis(1, 0, d)?.reshape(&[h * d, hidden])?;
        let w_g = w_per_head
            .slice_axis(1, d, 2 * d)?
            .reshape(&[h * d, hidden])?;
        let w_block_t = MxArray::concatenate(&w_q, &w_g, 0)?.transpose(Some(&[1, 0]))?;
        w_block_t.eval();
        self.q_gate_block_t = Some(w_block_t);

        self.q_gate_block_bias = match q_lin.get_bias() {
            Some(b) => {
                let b_per_head = b.reshape(&[h, 2 * d])?;
                let b_q = b_per_head.slice_axis(1, 0, d)?.reshape(&[h * d])?;
                let b_g = b_per_head.slice_axis(1, d, 2 * d)?.reshape(&[h * d])?;
                let b_block = MxArray::concatenate(&b_q, &b_g, 0)?;
                b_block.eval();
                Some(b_block)
            }
            None => None,
        };
        Ok(())
    }

    // ========== Quantized setters ==========

    pub fn set_quantized_q_proj(&mut self, ql: QuantizedLinear) {
        self.q_gate_block_t = None;
        self.q_gate_block_bias = None;
        self.q_proj.set_quantized(ql);
    }
    pub fn set_quantized_k_proj(&mut self, ql: QuantizedLinear) {
        self.kv_proj = None;
        self.k_proj.set_quantized(ql);
    }
    pub fn set_quantized_v_proj(&mut self, ql: QuantizedLinear) {
        self.kv_proj = None;
        self.v_proj.set_quantized(ql);
    }
    pub fn set_quantized_o_proj(&mut self, ql: QuantizedLinear) {
        self.o_proj.set_quantized(ql);
    }

    // ========== Weight getters (for training parameter extraction) ==========

    pub fn get_q_proj_weight(&self) -> MxArray {
        self.q_proj.get_weight()
    }
    pub fn get_k_proj_weight(&self) -> MxArray {
        self.k_proj.get_weight()
    }
    pub fn get_v_proj_weight(&self) -> MxArray {
        self.v_proj.get_weight()
    }
    pub fn get_o_proj_weight(&self) -> MxArray {
        self.o_proj.get_weight()
    }
    pub fn get_q_norm_weight(&self) -> MxArray {
        self.q_norm.get_weight()
    }
    pub fn get_k_norm_weight(&self) -> MxArray {
        self.k_norm.get_weight()
    }

    /// Whether any of the q/k/v/o projections hold quantized weights.
    ///
    /// Used by the dense/bf16-only MTP save path to detect a quantized MTP
    /// head (loaded from a `--q-mtp all`/`cyankiwi` checkpoint) and refuse
    /// to serialize stale dense weights (see
    /// `Qwen3_5MTPModule::has_quantized_weights`).
    pub fn is_quantized(&self) -> bool {
        self.q_proj.is_quantized()
            || self.k_proj.is_quantized()
            || self.v_proj.is_quantized()
            || self.o_proj.is_quantized()
    }

    /// The per-tensor FP8 activation scale threaded onto the q_proj quantized
    /// backend at load time. Test-only read-back seam: proves a loader carried
    /// `PerLayerQuant::input_amax` from config through to the built
    /// `QuantizedLinear` on this attention block.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn q_proj_input_amax(&self) -> Option<f32> {
        self.q_proj.input_amax()
    }

    /// Test-only: the q_proj quantization mode (`None` when dense) and
    /// whether its q/gate block was merged (packed reorder or dense cache).
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn q_proj_mode_and_block(&self) -> (Option<String>, bool) {
        let mode = match &self.q_proj {
            LinearProj::Quantized(ql) => Some(ql.mode().to_string()),
            LinearProj::Standard(_) | LinearProj::SplashTiled64Q8(_) => None,
        };
        (
            mode,
            self.q_gate_block_t.is_some() || self.q_proj.has_q_gate_block_layout(),
        )
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn prism_hadamard_sites(&self) -> (bool, bool, bool, bool) {
        (
            self.q_proj.has_hadamard(),
            self.k_proj.has_hadamard(),
            self.v_proj.has_hadamard(),
            self.o_proj.has_hadamard(),
        )
    }
}
