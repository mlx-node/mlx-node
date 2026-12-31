//! Zero-bubble fused forward passes for Mistral 5 / NemoChonk:
//! - Latent shortcut MXFP4 MoE + shared FFN (`forward_moe_routed_and_shared`)
//! - Paged prefill (`forward_prefill_paged`)
//! - Paged batched decode & multi-row MTP verify (`forward_decode_paged_batched`)
//! - Flat cache prefill & decode (`forward_flat`)
//! - Shared flat DSA attention helper (`forward_dsa_flat_layer`, also used by `mtp.rs`)
//!
//! Every layer forward pass is 100% lazy GPU graph construction with ZERO `eval()` /
//! CPU<=>GPU synchronization bubbles.

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use mlx_sys as sys;
use napi::{Error, Result};

use crate::array::attention::{scaled_dot_product_attention, scaled_dot_product_attention_causal};
use crate::array::{DType, MxArray, PackedU32Builder};
use crate::kernels::nemochonk as nc_kernels;
use crate::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, SeqId};

use super::cache::{
    NemoChonkFlatCache, NemoChonkFlatDsaLayerCache, NemoChonkGdpDeferredLayerTape,
    NemoChonkGdpDeferredTape, NemoChonkRecurrentState,
};
use super::config::{DsaConfig, DsaMode, MoeConfig, NemoChonkConfig};
use super::ssd_kv::{
    NEMOCHONK_SSD_KV_PAGE_TOKENS, NemoChonkIndexLayerHandles, NemoChonkKvLayerHandles,
    NemoChonkSsdKvPool,
};
use super::weights::{
    NemoChonkBlockFfn, NemoChonkBlockMixer, NemoChonkBlockWeights, NemoChonkDsaWeights,
    NemoChonkGdpWeights, NemoChonkMoeWeights, NemoChonkWeights,
};

/// Upload an `i32` host slice into an [`MxArray`], routing payloads `>= 16 KiB`
/// on CUDA through the persistent pinned staging ring (`sync_after_copy = true`)
/// so MLX's 16 KiB `move_to_device_memory` `encoder.synchronize()` cliff never
/// stalls the compute stream or breaks CUDA Graph overlap.
#[inline]
pub(crate) fn from_i32_cuda_pooled_guard(
    data: &[i32],
    shape: &[i64],
    ctx: &'static str,
) -> Result<MxArray> {
    let nbytes = std::mem::size_of_val(data);
    if crate::accelerator::active_backend() == crate::accelerator::ActiveBackend::CudaGpu
        && nbytes >= 16_384
    {
        let handle = unsafe {
            sys::mlx_array_from_host_bytes_cuda_pooled(
                data.as_ptr().cast(),
                nbytes,
                shape.as_ptr(),
                shape.len(),
                DType::Int32 as i32,
                true,
            )
        };
        if !handle.is_null() {
            return MxArray::from_handle(handle, ctx);
        }
    }
    MxArray::from_int32(data, shape)
}

/// Bucket paged block-table width `max_blocks` to coarse power-of-2 / 256-block
/// increments so crossing a 32-token page boundary during batched decode/verify
/// preserves tensor shape `[B, padded_max_blocks]` and avoids invalidating MLX
/// CUDA Graphs:
/// - `1..=64`   -> `64`
/// - `65..=128` -> `128`
/// - `> 128`    -> next multiple of `256` (`div_ceil(256) * 256`)
///
/// Every paged DSA kernel (CUDA, Metal, and CPU fallback) bounds reads by each
/// query's `q_pos` + `max_seq_len_hint` and safely ignores `-1` padded block IDs.
#[inline]
pub(crate) fn bucket_block_table_width(max_blocks: usize) -> usize {
    let nb = max_blocks.max(1);
    if nb <= 64 {
        64
    } else if nb <= 128 {
        128
    } else {
        nb.div_ceil(256).saturating_mul(256)
    }
}

/// Test-only export of [`bucket_block_table_width`].
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn bucket_block_table_width_for_test(max_blocks: usize) -> usize {
    bucket_block_table_width(max_blocks)
}

/// Reusable device-side `[B, padded_max_blocks]` Int32 block-table cache keyed on
/// each lane's `(metadata_identity, physical_revision, num_blocks)` (plus active
/// backend and bucketed width). Avoids rebuilding and re-uploading `bt_vec` via
/// `MxArray::from_int32` on every decode/verify step (which crosses CUDA's 16 KiB
/// synchronous H2D cliff at long context: e.g. 4 lanes × 4096 blocks = 64 KiB at
/// 128K context with 32-token pages) and keeps both the tensor shape and device
/// pointer stable for CUDA Graph capture.
///
/// Any block allocation, rollback, eviction, lane reorder, or sequence replacement
/// bumps `physical_revision`, changes `num_blocks`, or changes `metadata_identity`,
/// forcing an immediate rebuild.
#[derive(Default)]
pub(crate) struct NemoChonkBlockTableCache {
    entries: Vec<CachedBlockTableEntry>,
}

struct CachedBlockTableEntry {
    backend: crate::accelerator::ActiveBackend,
    lane_keys: Vec<(u64, u64, usize)>,
    padded_max_blocks: usize,
    blocks_2d: MxArray,
}

impl NemoChonkBlockTableCache {
    const MAX_ENTRIES: usize = 8;

    pub(crate) fn get_or_build(
        &mut self,
        adapter: &PagedKVCacheAdapter,
        seq_ids: &[SeqId],
        err_ctx: &str,
    ) -> Result<MxArray> {
        let b = seq_ids.len();
        let backend = crate::accelerator::active_backend();
        let mut keys = Vec::with_capacity(b);
        let mut max_blocks = 0usize;
        for &sid in seq_ids {
            let table = adapter.block_table_for(sid).ok_or_else(|| {
                Error::from_reason(format!("{err_ctx}: missing block table for seq_id {sid}"))
            })?;
            let nb = table.num_blocks();
            max_blocks = max_blocks.max(nb);
            keys.push((table.metadata_identity(), table.physical_revision(), nb));
        }
        if max_blocks == 0 {
            return Err(Error::from_reason(format!("{err_ctx}: empty block tables")));
        }
        let padded_max_blocks = bucket_block_table_width(max_blocks);

        if let Some(pos) = self.entries.iter().position(|e| {
            e.backend == backend && e.padded_max_blocks == padded_max_blocks && e.lane_keys == keys
        }) {
            let last = self.entries.len() - 1;
            if pos != last {
                let entry = self.entries.remove(pos);
                self.entries.push(entry);
            }
            return Ok(self.entries[last].blocks_2d.clone());
        }

        let mut bt_vec = vec![-1i32; b * padded_max_blocks];
        for (lane, &sid) in seq_ids.iter().enumerate() {
            let table = adapter.block_table_for(sid).ok_or_else(|| {
                Error::from_reason(format!("{err_ctx}: missing block table for seq_id {sid}"))
            })?;
            for (bi, bid) in table.block_ids().into_iter().enumerate() {
                bt_vec[lane * padded_max_blocks + bi] = bid as i32;
            }
        }
        let shape = [b as i64, padded_max_blocks as i64];
        let blocks_2d =
            from_i32_cuda_pooled_guard(&bt_vec, &shape, "nemochonk::block_table_cuda_pooled")?;
        if self.entries.len() >= Self::MAX_ENTRIES {
            self.entries.remove(0);
        }
        self.entries.push(CachedBlockTableEntry {
            backend,
            lane_keys: keys,
            padded_max_blocks,
            blocks_2d: blocks_2d.clone(),
        });
        Ok(blocks_2d)
    }
}

/// LM head output mode for batched paged decode and speculative verify.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LmHeadMode {
    /// Emit full vocabulary logits `[B, K, vocab_size]` Float32.
    LogitsF32,
    /// Emit 2-stage GPU argmax token IDs `[B, K]` Int32 directly (zero FP32 logits DRAM write).
    GreedyArgmax,
}

/// Outputs of [`forward_prefill_paged`] and [`forward_flat`].
pub struct NemoChonkPrefillOutputs {
    /// Final readout hidden states for all input tokens: `[T, D]` BFloat16
    /// (handed directly to MTP with zero recomputation).
    pub hidden_h_final: MxArray,
    /// Last-token vocabulary logits: `[1, vocab_size]` Float32 (when `unemb_logits_in_fp32`).
    pub last_logits_f32: MxArray,
}

/// Outputs of [`forward_decode_paged_batched`].
pub struct NemoChonkBatchDecodeOutputs {
    /// Final readout hidden states: `[B, K, D]` BFloat16.
    pub hidden_h_final: MxArray,
    /// Per-lane, per-step vocabulary logits: `[B, K, vocab_size]` Float32.
    pub logits_f32: MxArray,
    /// Optional compact deferred-fold GDP tape (`Some` when `save_tape && K > 1`),
    /// enabling O(1) rollback via `gdp_replay_commit_lane` with zero FP32 state tape.
    pub gdp_tape: Option<NemoChonkGdpDeferredTape>,
}

/// Outputs of [`forward_decode_paged_batched_greedy`].
pub struct NemoChonkBatchDecodeGreedyOutputs {
    /// Final readout hidden states: `[B, K, D]` BFloat16.
    pub hidden_h_final: MxArray,
    /// Per-lane, per-step greedy argmax token IDs: `[B, K]` Int32.
    pub token_ids_i32: MxArray,
    /// Optional compact deferred-fold GDP tape (`Some` when `save_tape && K > 1`).
    pub gdp_tape: Option<NemoChonkGdpDeferredTape>,
}

/// Outputs of [`forward_decode_paged_batched_device`].
pub struct NemoChonkDeviceDecodeOutputs {
    /// Final readout hidden states: `[B, K, D]` BFloat16.
    pub hidden_h_final: MxArray,
    /// `[B, K, vocab_size]` Float32 under [`LmHeadMode::LogitsF32`],
    /// or `[B, K]` Int32 under [`LmHeadMode::GreedyArgmax`].
    pub head_output: MxArray,
    /// Optional compact deferred-fold GDP tape (`Some` when `save_tape && K > 1`).
    pub gdp_tape: Option<NemoChonkGdpDeferredTape>,
}

/// Fused MLX `fast::layer_norm` helper for DSA Lightning Indexer norms.
#[inline]
pub(crate) fn fast_layer_norm(
    x: &MxArray,
    weight: &MxArray,
    bias: &MxArray,
    eps: f32,
) -> Result<MxArray> {
    let raw = unsafe {
        sys::mlx_fast_layer_norm(x.as_raw_ptr(), weight.as_raw_ptr(), bias.as_raw_ptr(), eps)
    };
    MxArray::from_handle(raw, "nemochonk::fast_layer_norm")
}

/// Compute latent shortcut MXFP4 routed experts + shared clamped squared-ReLU expert.
///
/// - `x_sc`: `[T, D]` BFloat16 (shortcut-read / pre-normed input for router & routed experts).
/// - `x_ffn`: `[T, D]` BFloat16 (post-attention FFN-normed input for shared expert).
/// - Returns `(u_routed [T, D] BF16, u_shared [T, D] BF16)` so callers can fuse
///   `u_shared + u_routed` directly inside [`nc_kernels::wide_write`] with zero extra tensor.
pub fn forward_moe_routed_and_shared(
    x_sc: &MxArray,
    x_ffn: &MxArray,
    moe: &NemoChonkMoeWeights,
    moe_cfg: &MoeConfig,
    clamp_scale: f32,
    norm_eps: f32,
) -> Result<(MxArray, MxArray)> {
    let t_dim = x_sc.shape_at(0)?;
    let top_k = moe_cfg.num_experts_per_tok;

    // 1. Router logits: always compute exact BF16xBF16->FP32 via `lm_head_f32`
    //    (`LmHeadF32M1` at M=1, `LmHeadF32Simd` at M=2..4, Apple10 `LmHeadF32Nax` at M>=5,
    //    zero FP32 weight copy) so router logits never round through BF16 across chunk
    //    boundaries (e.g. T=31 vs T=32).
    let logits = nc_kernels::lm_head_f32(x_sc, &moe.gate_w)?;
    let (indices, weights) = nc_kernels::moe_router(
        &logits,
        moe.router_biases.as_ref(),
        top_k as u32,
        moe_cfg.routed_scale,
        moe_cfg.bias_in_logit_space(),
    )?;

    // 2. Latent down-projection: [T, D] -> [T, D_lat] BF16.
    let z_in = nc_kernels::bf16_linear(x_sc, &moe.down_proj_w, 0.0)?;

    // 3. Routed MXFP4 experts + ClampedReLU2 + weighted combine + latent RMSNorm:
    //    Measured fastest crossovers (Nano-95B E=512, D_lat=768, I_exp=4096):
    //    - T == 1: 2-dispatch decode (`mxfp4_moe_decode`)
    //    - T == 2..=grouped_max_t: GPU-grouped (`mxfp4_moe_grouped`; <= 11 on CUDA, <= 24 on Metal)
    //    - T > grouped_max_t: grouped prefill (`mxfp4_moe_prefill`; T >= 12 on CUDA Regime C,
    //      T >= 25 on Apple10 Metal 4 NAX).
    let grouped_max_t =
        if crate::accelerator::active_backend() == crate::accelerator::ActiveBackend::CudaGpu {
            11
        } else {
            24
        };
    let z_hat = if t_dim == 1 {
        nc_kernels::mxfp4_moe_decode(
            &z_in,
            &moe.w1_q,
            &moe.w1_s,
            &moe.w2_q,
            &moe.w2_s,
            &indices,
            &weights,
            &moe.latent_norm_w,
            clamp_scale,
            norm_eps,
            true,
        )?
    } else if t_dim <= grouped_max_t {
        nc_kernels::mxfp4_moe_grouped(
            &z_in,
            &moe.w1_q,
            &moe.w1_s,
            &moe.w2_q,
            &moe.w2_s,
            &indices,
            &weights,
            &moe.latent_norm_w,
            clamp_scale,
            norm_eps,
            true,
        )?
    } else {
        nc_kernels::mxfp4_moe_prefill(
            &z_in,
            &moe.w1_q,
            &moe.w1_s,
            &moe.w2_q,
            &moe.w2_s,
            &indices,
            &weights,
            &moe.latent_norm_w,
            clamp_scale,
            norm_eps,
            true,
        )?
    };

    // 4. Latent up-projection: [T, D_lat] -> [T, D] BF16.
    let u_routed = nc_kernels::bf16_linear(&z_hat, &moe.up_proj_w, 0.0)?;

    // 5. Shared clamped squared-ReLU expert (round_tanh_bf16 = false; fused in BF16 epilogue).
    let sh_act = moe.shared_w1.forward_clamped_relu2(x_ffn, clamp_scale)?;
    let u_shared = moe.shared_w2.forward(&sh_act)?;

    Ok((u_routed, u_shared))
}

fn expand_embeddings_to_wide_streams(weights: &NemoChonkWeights, h0: MxArray) -> Result<MxArray> {
    let h_stream = if weights.config.residual_in_fp32 {
        h0.astype(DType::Float32)?
    } else if h0.dtype()? == DType::BFloat16 {
        h0
    } else {
        h0.astype(DType::BFloat16)?
    };
    let s = weights.config.num_residual_streams() as i32;
    h_stream.expand_dims(1)?.repeat(s, 1)
}

fn init_wide_residual_streams(
    weights: &NemoChonkWeights,
    input_ids: &[u32],
    inputs_embeds: Option<&MxArray>,
) -> Result<MxArray> {
    let h0 = match inputs_embeds {
        Some(emb) => emb.clone(),
        None => {
            if input_ids.is_empty() {
                return Err(Error::from_reason(
                    "NemoChonk forward: input_ids must not be empty",
                ));
            }
            let ids_i32: Vec<i32> = input_ids.iter().map(|&id| id as i32).collect();
            let ids_arr = MxArray::from_int32(&ids_i32, &[ids_i32.len() as i64])?;
            weights.tok_embeddings.take(&ids_arr, 0)?
        }
    };
    expand_embeddings_to_wide_streams(weights, h0)
}

fn init_wide_residual_streams_from_device_ids(
    weights: &NemoChonkWeights,
    token_ids_i32: &MxArray,
) -> Result<MxArray> {
    let h0 = weights.tok_embeddings.take(token_ids_i32, 0)?;
    expand_embeddings_to_wide_streams(weights, h0)
}

pub(crate) fn compute_lm_logits(weights: &NemoChonkWeights, h: &MxArray) -> Result<MxArray> {
    if weights.config.unemb_logits_in_fp32 {
        nc_kernels::lm_head_f32(h, &weights.lm_head_w)
    } else {
        nc_kernels::bf16_linear(h, &weights.lm_head_w, 0.0)?.astype(DType::Float32)
    }
}

pub(crate) fn compute_lm_argmax(weights: &NemoChonkWeights, h: &MxArray) -> Result<MxArray> {
    if weights.config.unemb_logits_in_fp32 {
        nc_kernels::lm_head_argmax(h, &weights.lm_head_w)
    } else {
        nc_kernels::bf16_linear(h, &weights.lm_head_w, 0.0)?
            .argmax(-1, Some(false))?
            .astype(DType::Int32)
    }
}

#[inline]
fn block_shortcut_read_params(block: &NemoChonkBlockWeights) -> Option<(&MxArray, &MxArray)> {
    if let NemoChonkBlockFfn::Moe(ref moe) = block.ffn
        && let (Some(sc_logit), Some(sc_norm_w)) = (
            moe.shortcut_read_logit.as_ref(),
            moe.shortcut_pre_norm_w.as_ref(),
        )
    {
        return Some((sc_logit, sc_norm_w));
    }
    None
}

/// Execute the wide-residual prologue (mixer input read + optional fused shortcut MoE read).
#[inline]
fn block_prologue_read(
    r: &MxArray,
    block: &NemoChonkBlockWeights,
    norm_eps: f32,
) -> Result<(MxArray, Option<MxArray>)> {
    if let Some((sc_logit, sc_norm_w)) = block_shortcut_read_params(block) {
        let (x_attn, x_sc) = nc_kernels::wide_dual_read_norm(
            r,
            &block.attn_conn.read_logit,
            &block.attention_norm_w,
            sc_logit,
            sc_norm_w,
            norm_eps,
        )?;
        return Ok((x_attn, Some(x_sc)));
    }
    let x_attn = nc_kernels::wide_read_norm(
        r,
        &block.attn_conn.read_logit,
        &block.attention_norm_w,
        norm_eps,
    )?;
    Ok((x_attn, None))
}

/// Fuse a wide-residual write with the NEXT block's prologue read (single or dual shortcut)
/// or — after the final block — directly with `wide_residual_readout` + final `norm_w`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn write_and_read_next_block_or_final(
    r: &MxArray,
    u_a: &MxArray,
    u_b: Option<&MxArray>,
    write_logit: &MxArray,
    retention_logit: &MxArray,
    max_forget: f32,
    next_block: Option<&NemoChonkBlockWeights>,
    weights: &NemoChonkWeights,
    eps: f32,
) -> Result<(MxArray, MxArray, Option<MxArray>)> {
    match next_block {
        Some(nb) => {
            if let Some((sc_logit, sc_norm_w)) = block_shortcut_read_params(nb) {
                let (r_next, x_attn_next, x_sc_next) = nc_kernels::wide_write_dual_read_norm(
                    r,
                    u_a,
                    u_b,
                    write_logit,
                    retention_logit,
                    max_forget,
                    &nb.attn_conn.read_logit,
                    &nb.attention_norm_w,
                    sc_logit,
                    sc_norm_w,
                    eps,
                )?;
                Ok((r_next, x_attn_next, Some(x_sc_next)))
            } else {
                let (r_next, x_attn_next) = nc_kernels::wide_write_read_norm(
                    r,
                    u_a,
                    u_b,
                    write_logit,
                    retention_logit,
                    max_forget,
                    &nb.attn_conn.read_logit,
                    &nb.attention_norm_w,
                    eps,
                )?;
                Ok((r_next, x_attn_next, None))
            }
        }
        None => {
            let (r_final, h_final) = nc_kernels::wide_write_read_norm(
                r,
                u_a,
                u_b,
                write_logit,
                retention_logit,
                max_forget,
                &weights.wide_readout_logit,
                &weights.norm_w,
                eps,
            )?;
            Ok((r_final, h_final, None))
        }
    }
}

/// Fused block epilogue: writes mixer output fused with FFN read (or next block / final
/// readout for `FfnKind::None`), runs optional Dense/MoE FFN, and fuses the FFN write
/// directly with the next block's prologue read (or final readout after the last block).
///
/// Cuts wide-residual dispatches in half across the 40-block trunk and eliminates
/// intermediate `R_mid`/`R_next` DRAM re-reads.
#[inline]
fn block_epilogue_ffn_and_read_next(
    r: &MxArray,
    u_attn: &MxArray,
    x_sc: Option<&MxArray>,
    block: &NemoChonkBlockWeights,
    next_block: Option<&NemoChonkBlockWeights>,
    weights: &NemoChonkWeights,
) -> Result<(MxArray, MxArray, Option<MxArray>)> {
    let config = &weights.config;
    let max_forget = config.wide_max_forget();
    let eps = config.norm_eps;
    let clamp_scale = config.squared_relu_tanh_clamp_scale;

    match &block.ffn {
        NemoChonkBlockFfn::None => write_and_read_next_block_or_final(
            r,
            u_attn,
            None,
            &block.attn_conn.write_logit,
            &block.attn_conn.retention_logit,
            max_forget,
            next_block,
            weights,
            eps,
        ),
        NemoChonkBlockFfn::Dense(dense) => {
            let (r_mid, x_ffn) = nc_kernels::wide_write_read_norm(
                r,
                u_attn,
                None,
                &block.attn_conn.write_logit,
                &block.attn_conn.retention_logit,
                max_forget,
                &dense.ffn_conn.read_logit,
                &dense.ffn_norm_w,
                eps,
            )?;
            let act = dense.w1.forward_clamped_relu2(&x_ffn, clamp_scale)?;
            let u_ffn = dense.w2.forward(&act)?;
            write_and_read_next_block_or_final(
                &r_mid,
                &u_ffn,
                None,
                &dense.ffn_conn.write_logit,
                &dense.ffn_conn.retention_logit,
                max_forget,
                next_block,
                weights,
                eps,
            )
        }
        NemoChonkBlockFfn::Moe(moe) => {
            let moe_cfg = config.moe.as_ref().ok_or_else(|| {
                Error::from_reason("NemoChonk forward: MoE block missing moe config")
            })?;
            let ffn_conn = moe.ffn_conn.as_ref().ok_or_else(|| {
                Error::from_reason("NemoChonk forward: trunk MoE block missing ffn_conn")
            })?;
            let (r_mid, x_ffn) = nc_kernels::wide_write_read_norm(
                r,
                u_attn,
                None,
                &block.attn_conn.write_logit,
                &block.attn_conn.retention_logit,
                max_forget,
                &ffn_conn.read_logit,
                &moe.ffn_norm_w,
                eps,
            )?;
            let sc_in = x_sc.unwrap_or(&x_ffn);
            let (u_routed, u_shared) =
                forward_moe_routed_and_shared(sc_in, &x_ffn, moe, moe_cfg, clamp_scale, eps)?;
            write_and_read_next_block_or_final(
                &r_mid,
                &u_shared,
                Some(&u_routed),
                &ffn_conn.write_logit,
                &ffn_conn.retention_logit,
                max_forget,
                next_block,
                weights,
                eps,
            )
        }
    }
}

/// Returns `true` iff any block in `weights.blocks` shares top-k indices
/// from `dsa_layer_idx` (`DsaMode::Shared { anchor_dsa_idx }`).
///
/// When `false` (e.g. all 8 DSA layers on NemoChonk Nano-95B, which has zero
/// `Shared` DSA layers), `DsaMode::Full` layers skip retaining `topk_indices`
/// in `shared_topk_cache` and omit them from window `eval_arrays`, freeing
/// ~128 MB of transient GPU buffers per 2048-token prefill chunk.
#[inline]
pub(crate) fn dsa_layer_has_shared_consumers(
    weights: &NemoChonkWeights,
    dsa_layer_idx: usize,
) -> bool {
    weights.blocks.iter().any(|b| {
        b.spec.dsa_mode
            == DsaMode::Shared {
                anchor_dsa_idx: dsa_layer_idx,
            }
    })
}

/// Precompute a 64-bit mask of DSA anchor layers (`< 64`) that have at least one
/// `DsaMode::Shared` consumer so hot forward loops avoid O(L) block rescans.
#[inline]
fn dsa_shared_anchor_mask(weights: &NemoChonkWeights) -> u64 {
    let mut mask = 0u64;
    for b in &weights.blocks {
        if let DsaMode::Shared { anchor_dsa_idx } = b.spec.dsa_mode
            && anchor_dsa_idx < 64
        {
            mask |= 1u64 << anchor_dsa_idx;
        }
    }
    mask
}

#[inline]
fn dsa_layer_has_shared_consumers_cached(
    weights: &NemoChonkWeights,
    shared_anchor_mask: u64,
    dsa_layer_idx: usize,
) -> bool {
    if dsa_layer_idx < 64 {
        ((shared_anchor_mask >> dsa_layer_idx) & 1) != 0
    } else {
        dsa_layer_has_shared_consumers(weights, dsa_layer_idx)
    }
}

/// GDP prefill projection helper: on CUDA with `T >= 25`, runs ONE fused cuBLASLt
/// `wqkv_gate_db` GEMM and passes zero-copy row-strided 2D slices `(qkv_gate, decay_beta)`
/// directly into `gdp_prefill` (saving 32 cuBLASLt GEMMs + ~100 MB `x_attn` reads/chunk).
/// Keeps Metal, CPU, and `T < 25` on the existing `project_qkv_gate_and_decay_beta` path.
#[inline]
fn project_gdp_prefill_qkv_gate_and_decay_beta(
    gdp: &NemoChonkGdpWeights,
    x_attn: &MxArray,
) -> Result<(MxArray, MxArray)> {
    let t = x_attn.shape_at(0)?;
    if t >= 25 && nc_kernels::cuda_kernels_available() {
        let qkv_gate_db = nc_kernels::bf16_linear(x_attn, &gdp.wqkv_gate_db, 0.0)?;
        let qkv_gate = qkv_gate_db.slice(&[0, 0], &[t, gdp.c_all])?;
        let decay_beta = qkv_gate_db.slice(&[0, gdp.c_all], &[t, gdp.c_all + gdp.c_db])?;
        Ok((qkv_gate, decay_beta))
    } else {
        gdp.project_qkv_gate_and_decay_beta(x_attn)
    }
}

/// Shared paged DSA mixer step used by both [`forward_prefill_paged`] and
/// [`forward_decode_paged_batched`].
#[allow(clippy::too_many_arguments)]
fn forward_dsa_paged_layer(
    x_attn: &MxArray,
    dsa: &NemoChonkDsaWeights,
    dsa_layer_idx: usize,
    dsa_mode: DsaMode,
    config: &NemoChonkConfig,
    adapter: &mut PagedKVCacheAdapter,
    slot_mapping: &MxArray,
    block_tables: &MxArray,
    q_seq_ids: &MxArray,
    q_positions: &MxArray,
    max_pos: usize,
    shared_topk_cache: &mut [Option<MxArray>],
    cache_shared_topk: bool,
) -> Result<MxArray> {
    let q_count = x_attn.shape_at(0)?;
    let n_heads = config.n_heads as i64;
    let hd = config.head_dim as i64;
    let q_dim = n_heads * hd;
    let kv_dim = hd;

    let qkv = dsa.wqkv.forward(x_attn)?; // [Q, q_dim + 2 * kv_dim] BF16
    let q = qkv
        .slice(&[0, 0], &[q_count, q_dim])?
        .reshape(&[q_count, n_heads, hd])?;
    let k = qkv.slice(&[0, q_dim], &[q_count, q_dim + kv_dim])?;
    let v = qkv.slice(&[0, q_dim + kv_dim], &[q_count, q_dim + 2 * kv_dim])?;

    let dsa_cfg = config.dsa.as_ref();
    let idx_dim = dsa_cfg.map_or(128, |d| d.head_dim) as i64;
    let idx_heads = dsa_cfg.map_or(4, |d| d.n_heads) as i64;
    let idx_eps = dsa_cfg.map_or(1e-6_f32, |d| d.norm_eps);
    let fp8_indexer = dsa_cfg.is_some_and(|d| d.fp8_indexer);
    let topk = config.dsa_topk();

    // Exact dense fast path skips indexer Q projection + top-k whenever max_pos + 1 <= topk.
    let need_sparse = max_pos + 1 > topk;

    // Always project and cache indexer keys for Full layers so future positions > topk
    // have every preceding token's index key available in the paged index pool.
    // On dense prefill (`!need_sparse`, `q_count >= 25`) or non-Full DSA layers, skip
    // projecting `w_proj` completely (avoids a starved N=4 GEMM + x_attn re-read).
    let (k_idx, idx_weights_opt) = if let Some(ref idx_w) = dsa.indexer {
        if q_count >= 25 && (!need_sparse || !matches!(dsa_mode, DsaMode::Full)) {
            let wk = idx_w.wk_wproj.slice_axis(0, 0, idx_dim)?;
            let k_raw = nc_kernels::bf16_linear(x_attn, &wk, 0.0)?;
            let k_normed = fast_layer_norm(&k_raw, &idx_w.k_norm_w, &idx_w.k_norm_b, idx_eps)?;
            (k_normed, None)
        } else {
            let (k_raw, w_proj) =
                nc_kernels::bf16_linear_split2(x_attn, &idx_w.wk_wproj, idx_dim as usize)?;
            let k_normed = fast_layer_norm(&k_raw, &idx_w.k_norm_w, &idx_w.k_norm_b, idx_eps)?;
            (k_normed, Some(w_proj))
        }
    } else {
        (
            MxArray::zeros(&[q_count, idx_dim], Some(DType::BFloat16))?,
            None,
        )
    };

    let layer_u32 = dsa_layer_idx as u32;
    let key_pool = adapter
        .key_pool_array(layer_u32)
        .map_err(Error::from_reason)?;
    let val_pool = adapter
        .value_pool_array(layer_u32)
        .map_err(Error::from_reason)?;
    let idx_pool = adapter
        .index_pool_array(layer_u32)
        .map_err(Error::from_reason)?;
    let idx_scale_pool = adapter
        .index_scale_pool_array(layer_u32)
        .map_err(Error::from_reason)?;
    let has_kv_scales = adapter.layer_kv_pool().cache_dtype().has_scales();
    let (ks_in, vs_in) = if has_kv_scales {
        let (ks, vs) = adapter
            .scale_pool_arrays(layer_u32)
            .map_err(Error::from_reason)?;
        (Some(ks), Some(vs))
    } else {
        (None, None)
    };

    // Single-dispatch fused K/V (BF16, INT8, or FP8) + indexer key scatter write.
    let stored = nc_kernels::dsa_kv_index_store(
        &k,
        &v,
        &k_idx,
        slot_mapping,
        &key_pool,
        &val_pool,
        ks_in.as_ref(),
        vs_in.as_ref(),
        &idx_pool,
        idx_scale_pool.as_ref(),
        fp8_indexer,
    )?;

    // Commit dependency-carrying pool handles back to PagedKVCacheAdapter.
    if has_kv_scales {
        let ks_out = stored.k_scales.as_ref().ok_or_else(|| {
            Error::from_reason("dsa_kv_index_store missing k_scales for quantized KV cache")
        })?;
        let vs_out = stored.v_scales.as_ref().ok_or_else(|| {
            Error::from_reason("dsa_kv_index_store missing v_scales for quantized KV cache")
        })?;
        adapter
            .commit_native_fused_write(
                layer_u32,
                stored.key_cache.clone(),
                stored.value_cache.clone(),
                ks_out.clone(),
                vs_out.clone(),
            )
            .map_err(Error::from_reason)?;
    } else {
        adapter
            .commit_native_fused_kv_planes(
                layer_u32,
                stored.key_cache.clone(),
                stored.value_cache.clone(),
            )
            .map_err(Error::from_reason)?;
    }
    adapter
        .commit_native_index_write_with_scale(
            layer_u32,
            stored.index_cache.clone(),
            stored.index_scales.clone(),
        )
        .map_err(Error::from_reason)?;

    let topk_indices: Option<MxArray> = if !need_sparse {
        None
    } else {
        match dsa_mode {
            DsaMode::Off => None,
            DsaMode::Full => {
                let idx_w = dsa.indexer.as_ref().ok_or_else(|| {
                    Error::from_reason(format!(
                        "DSA layer {dsa_layer_idx} has DsaMode::Full but no indexer weights"
                    ))
                })?;
                let idx_weights = idx_weights_opt.as_ref().ok_or_else(|| {
                    Error::from_reason("Internal error: missing indexer weights projection")
                })?;
                let q_in = fast_layer_norm(
                    x_attn,
                    &idx_w.q_input_norm_w,
                    &idx_w.q_input_norm_b,
                    idx_eps,
                )?;
                let q_idx = idx_w
                    .wq_b
                    .forward(&q_in)?
                    .reshape(&[q_count, idx_heads, idx_dim])?;
                let idx_scale = dsa_cfg.map_or_else(
                    || ((idx_dim * idx_heads) as f32).sqrt().recip(),
                    DsaConfig::indexer_weight_scale,
                );
                let tk = nc_kernels::dsa_indexer_topk(
                    &q_idx,
                    idx_weights,
                    &stored.index_cache,
                    stored.index_scales.as_ref(),
                    block_tables,
                    q_seq_ids,
                    q_positions,
                    topk as u32,
                    idx_scale,
                    fp8_indexer,
                    Some((max_pos + 1) as u32),
                )?;
                if cache_shared_topk {
                    shared_topk_cache[dsa_layer_idx] = Some(tk.clone());
                }
                Some(tk)
            }
            DsaMode::Shared { anchor_dsa_idx } => {
                let anchor = shared_topk_cache
                    .get(anchor_dsa_idx)
                    .and_then(|opt| opt.as_ref())
                    .ok_or_else(|| {
                        Error::from_reason(format!(
                            "DSA layer {dsa_layer_idx} references anchor DSA layer {anchor_dsa_idx} \
                             which produced no topk_indices"
                        ))
                    })?;
                Some(anchor.clone())
            }
        }
    };

    let attn = nc_kernels::dsa_paged_mqa(
        &q,
        &stored.key_cache,
        &stored.value_cache,
        stored.k_scales.as_ref(),
        stored.v_scales.as_ref(),
        block_tables,
        q_seq_ids,
        q_positions,
        topk_indices.as_ref(),
        config.attention_scale(),
        Some((max_pos + 1) as u32),
    )?;
    let attn_flat = attn.reshape(&[q_count, q_dim])?;
    dsa.wo.forward(&attn_flat)
}

/// Shared flat-cache DSA attention step used by both [`forward_flat`] and [`super::mtp`].
///
/// Uses the exact same `dsa_indexer_topk` + `dsa_paged_mqa` Metal kernels via a zero-copy
/// single-page view `[1, 1, total_len, 256]` whenever `head_dim == 256`, guaranteeing
/// bit-exact parity between flat BF16 and paged BF16 for both dense (`total_len <= topk`)
/// and sparse (`total_len > topk`) regimes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_dsa_flat_layer(
    x_attn: &MxArray,
    dsa: &NemoChonkDsaWeights,
    dsa_cache: &mut NemoChonkFlatDsaLayerCache,
    dsa_mode: DsaMode,
    n_heads: usize,
    head_dim: usize,
    dsa_cfg: Option<&DsaConfig>,
    shared_topk_cache: Option<&mut [Option<MxArray>]>,
    dsa_layer_idx: usize,
) -> Result<MxArray> {
    let q_count = x_attn.shape_at(0)?;
    let h_q = n_heads as i64;
    let hd = head_dim as i64;
    let q_dim = h_q * hd;

    let qkv = dsa.wqkv.forward(x_attn)?;
    let q = qkv
        .slice(&[0, 0], &[q_count, q_dim])?
        .reshape(&[q_count, h_q, hd])?;
    let k = qkv.slice(&[0, q_dim], &[q_count, q_dim + hd])?;
    let v = qkv.slice(&[0, q_dim + hd], &[q_count, q_dim + 2 * hd])?;

    let idx_dim = dsa_cfg.map_or(128, |d| d.head_dim) as i64;
    let idx_heads = dsa_cfg.map_or(4, |d| d.n_heads) as i64;
    let idx_eps = dsa_cfg.map_or(1e-6_f32, |d| d.norm_eps);
    let fp8_indexer = dsa_cfg.is_some_and(|d| d.fp8_indexer);
    let topk = dsa_cfg.map_or(usize::MAX, |d| d.topk);

    let start_pos = dsa_cache.len();
    let total_len_after = start_pos + (q_count as usize);
    let need_sparse_flat =
        head_dim == 256 && total_len_after > topk && matches!(dsa_mode, DsaMode::Full);

    let use_fp8_index = dsa_cache.uses_fp8_index();
    let (k_idx_opt, k_idx_scales_opt, idx_weights_opt) = if let Some(ref idx_w) = dsa.indexer {
        if q_count >= 25 && !need_sparse_flat {
            let wk = idx_w.wk_wproj.slice_axis(0, 0, idx_dim)?;
            let k_raw = nc_kernels::bf16_linear(x_attn, &wk, 0.0)?;
            let k_normed = fast_layer_norm(&k_raw, &idx_w.k_norm_w, &idx_w.k_norm_b, idx_eps)?;
            if use_fp8_index {
                let (kq, ks) = nc_kernels::fp8_quantize_128(&k_normed)?;
                (Some(kq), Some(ks), None)
            } else if fp8_indexer {
                (Some(nc_kernels::fp8_roundtrip_128(&k_normed)?), None, None)
            } else {
                (Some(k_normed), None, None)
            }
        } else {
            let (k_raw, w_proj) =
                nc_kernels::bf16_linear_split2(x_attn, &idx_w.wk_wproj, idx_dim as usize)?;
            let k_normed = fast_layer_norm(&k_raw, &idx_w.k_norm_w, &idx_w.k_norm_b, idx_eps)?;
            if use_fp8_index {
                let (kq, ks) = nc_kernels::fp8_quantize_128(&k_normed)?;
                (Some(kq), Some(ks), Some(w_proj))
            } else if fp8_indexer {
                (
                    Some(nc_kernels::fp8_roundtrip_128(&k_normed)?),
                    None,
                    Some(w_proj),
                )
            } else {
                (Some(k_normed), None, Some(w_proj))
            }
        }
    } else {
        (None, None, None)
    };

    dsa_cache.append_with_scales(&k, &v, k_idx_opt.as_ref(), k_idx_scales_opt.as_ref())?;
    let total_len = dsa_cache.len();
    let total_i64 = total_len as i64;
    let sm_scale = (head_dim as f32).sqrt().recip();

    // Fast path 1: Speculative overlay on top of a non-empty committed base slab.
    // Attends over `base[0..base_len]` + `overlay[0..ov_len]` WITHOUT ever copying
    // or concatenating the committed base `[base_len, 256]` buffers!
    if dsa_cache.base_len() > 0 && dsa_cache.overlay_len() > 0 {
        let attn = forward_dsa_flat_split_overlay(
            x_attn,
            &q,
            dsa,
            dsa_cache,
            dsa_mode,
            q_count,
            h_q,
            hd,
            start_pos,
            total_len,
            sm_scale,
            idx_dim,
            idx_heads,
            idx_eps,
            fp8_indexer,
            topk,
            dsa_cfg,
            idx_weights_opt.as_ref(),
            shared_topk_cache,
            dsa_layer_idx,
        )?;
        let attn_flat = attn.reshape(&[q_count, q_dim])?;
        return dsa.wo.forward(&attn_flat);
    }

    // Fast path 2: Contiguous single-slab view (committed base `[0..base_len]` or overlay-only).
    let ((k_all, v_all), k_idx_cached, k_idx_scales_cached) = if dsa_cache.base_len() > 0 {
        (
            dsa_cache.active_base_kv()?.ok_or_else(|| {
                Error::from_reason("forward_dsa_flat_layer: missing base keys after append")
            })?,
            dsa_cache.active_base_index_keys()?,
            dsa_cache.active_base_index_scales()?,
        )
    } else {
        (
            dsa_cache.overlay_kv()?.ok_or_else(|| {
                Error::from_reason("forward_dsa_flat_layer: missing overlay keys after append")
            })?,
            dsa_cache.overlay_index_keys().cloned(),
            dsa_cache.overlay_index_scales().cloned(),
        )
    };

    let attn = if head_dim == 256 {
        let block_tables = MxArray::zeros(&[1, 1], Some(DType::Int32))?;
        let q_seq_ids = MxArray::zeros(&[q_count], Some(DType::Int32))?;
        let q_pos_vec: Vec<i32> = (start_pos..total_len).map(|p| p as i32).collect();
        let q_positions = MxArray::from_int32(&q_pos_vec, &[q_count])?;

        let need_sparse = total_len > topk;
        let topk_indices: Option<MxArray> = if !need_sparse {
            None
        } else {
            match dsa_mode {
                DsaMode::Off => None,
                DsaMode::Full => {
                    let idx_w = dsa.indexer.as_ref().ok_or_else(|| {
                        Error::from_reason("forward_dsa_flat_layer: Full DSA missing indexer")
                    })?;
                    let idx_weights = idx_weights_opt.as_ref().ok_or_else(|| {
                        Error::from_reason("forward_dsa_flat_layer: missing idx_weights")
                    })?;
                    let k_idx_all = k_idx_cached.as_ref().ok_or_else(|| {
                        Error::from_reason("forward_dsa_flat_layer: missing cached index_keys")
                    })?;
                    let q_in = fast_layer_norm(
                        x_attn,
                        &idx_w.q_input_norm_w,
                        &idx_w.q_input_norm_b,
                        idx_eps,
                    )?;
                    let q_idx = idx_w
                        .wq_b
                        .forward(&q_in)?
                        .reshape(&[q_count, idx_heads, idx_dim])?;
                    let idx_scale = dsa_cfg.map_or_else(
                        || ((idx_dim * idx_heads) as f32).sqrt().recip(),
                        DsaConfig::indexer_weight_scale,
                    );
                    let idx_view = k_idx_all.reshape(&[1, total_i64, idx_dim])?;
                    let idx_scales_view = k_idx_scales_cached
                        .as_ref()
                        .map(|s| s.reshape(&[1, total_i64, 1]))
                        .transpose()?;
                    let tk = nc_kernels::dsa_indexer_topk(
                        &q_idx,
                        idx_weights,
                        &idx_view,
                        idx_scales_view.as_ref(),
                        &block_tables,
                        &q_seq_ids,
                        &q_positions,
                        topk as u32,
                        idx_scale,
                        fp8_indexer,
                        Some(total_len as u32),
                    )?;
                    if let Some(cache_slice) = shared_topk_cache {
                        cache_slice[dsa_layer_idx] = Some(tk.clone());
                    }
                    Some(tk)
                }
                DsaMode::Shared { anchor_dsa_idx } => {
                    let anchor = shared_topk_cache
                        .and_then(|s| s.get(anchor_dsa_idx))
                        .and_then(|opt| opt.as_ref())
                        .ok_or_else(|| {
                            Error::from_reason(format!(
                                "forward_dsa_flat_layer: missing shared topk from anchor {anchor_dsa_idx}"
                            ))
                        })?;
                    Some(anchor.clone())
                }
            }
        };

        let k_view = k_all.reshape(&[1, 1, total_i64, hd])?;
        let v_view = v_all.reshape(&[1, 1, total_i64, hd])?;
        nc_kernels::dsa_paged_mqa(
            &q,
            &k_view,
            &v_view,
            None,
            None,
            &block_tables,
            &q_seq_ids,
            &q_positions,
            topk_indices.as_ref(),
            sm_scale,
            Some(total_len as u32),
        )?
    } else {
        // Generic SDPA fallback for non-256 head dims (e.g., tiny synthetic tests).
        let q_sdpa = q.transpose(Some(&[1, 0, 2]))?.expand_dims(0)?;
        let k_sdpa = k_all.reshape(&[1, 1, total_i64, hd])?;
        let v_sdpa = v_all.reshape(&[1, 1, total_i64, hd])?;
        let out_4d = if q_count == 1 {
            scaled_dot_product_attention(&q_sdpa, &k_sdpa, &v_sdpa, f64::from(sm_scale), None)?
        } else if start_pos == 0 {
            scaled_dot_product_attention_causal(&q_sdpa, &k_sdpa, &v_sdpa, f64::from(sm_scale))?
        } else {
            let mut mask_vals = vec![0.0f32; (q_count as usize) * total_len];
            for qi in 0..(q_count as usize) {
                let q_pos = start_pos + qi;
                for ki in (q_pos + 1)..total_len {
                    mask_vals[qi * total_len + ki] = f32::NEG_INFINITY;
                }
            }
            let mask = MxArray::from_float32(&mask_vals, &[1, 1, q_count, total_i64])?
                .astype(DType::BFloat16)?;
            scaled_dot_product_attention(
                &q_sdpa,
                &k_sdpa,
                &v_sdpa,
                f64::from(sm_scale),
                Some(&mask),
            )?
        };
        out_4d.squeeze(Some(&[0]))?.transpose(Some(&[1, 0, 2]))?
    };

    let attn_flat = attn.reshape(&[q_count, q_dim])?;
    dsa.wo.forward(&attn_flat)
}

/// Zero-base-copy attention over a read-only committed `base[0..base_len]` slab plus
/// a tiny speculative `overlay[0..ov_len]` (`<= 3` tokens) via single-dispatch
/// [`nc_kernels::dsa_flat_overlay_mqa`].
///
/// Neither `base_keys`, `base_values`, nor `base_index_keys` is ever copied or
/// concatenated with the overlay:
/// - Dense (`total_len <= topk` or `DsaMode::Off`, `head_dim == 256`): single-dispatch
///   `dsa_flat_overlay_mqa(q, k_base, v_base, Some(k_ov), Some(v_ov), None, start_pos, sm_scale)`.
/// - Sparse (`total_len > topk`, `head_dim == 256`): resolves global logical `topk_indices`
///   across `base[0..base_len] U overlay[0..ov_len]` and dispatches ONE `dsa_flat_overlay_mqa`
///   reading `k_base`/`v_base` and `k_ov`/`v_ov` directly without gathering K/V buffers.
#[allow(clippy::too_many_arguments)]
fn forward_dsa_flat_split_overlay(
    x_attn: &MxArray,
    q: &MxArray,
    dsa: &NemoChonkDsaWeights,
    dsa_cache: &NemoChonkFlatDsaLayerCache,
    dsa_mode: DsaMode,
    q_count: i64,
    h_q: i64,
    hd: i64,
    start_pos: usize,
    total_len: usize,
    sm_scale: f32,
    idx_dim: i64,
    idx_heads: i64,
    idx_eps: f32,
    fp8_indexer: bool,
    topk: usize,
    dsa_cfg: Option<&DsaConfig>,
    idx_weights_opt: Option<&MxArray>,
    shared_topk_cache: Option<&mut [Option<MxArray>]>,
    dsa_layer_idx: usize,
) -> Result<MxArray> {
    let base_len = dsa_cache.base_len();
    let ov_len = dsa_cache.overlay_len();
    let base_i64 = base_len as i64;
    let ov_i64 = ov_len as i64;
    let total_i64 = total_len as i64;

    let (k_base, v_base) = dsa_cache
        .active_base_kv()?
        .ok_or_else(|| Error::from_reason("forward_dsa_flat_split_overlay: missing base KV"))?;
    let (k_ov, v_ov) = dsa_cache
        .overlay_kv()?
        .ok_or_else(|| Error::from_reason("forward_dsa_flat_split_overlay: missing overlay KV"))?;

    let need_sparse = hd == 256 && total_len > topk && !matches!(dsa_mode, DsaMode::Off);
    if !need_sparse {
        if hd == 256 {
            return nc_kernels::dsa_flat_overlay_mqa(
                q,
                &k_base,
                &v_base,
                Some(&k_ov),
                Some(&v_ov),
                None,
                start_pos as u32,
                sm_scale,
            );
        }
        // Generic non-256 fallback (synthetic tests).
        let q_bf = q.reshape(&[q_count * h_q, hd])?;
        let s_base = nc_kernels::lm_head_f32(&q_bf, &k_base)?.mul_scalar(f64::from(sm_scale))?;
        let mut s_ov = nc_kernels::lm_head_f32(&q_bf, &k_ov)?.mul_scalar(f64::from(sm_scale))?;
        if q_count > 1 {
            let mut ov_mask = vec![0.0f32; (q_count as usize) * ov_len];
            for qi in 0..(q_count as usize) {
                let q_pos = start_pos + qi;
                for oi in 0..ov_len {
                    if base_len + oi > q_pos {
                        ov_mask[qi * ov_len + oi] = f32::NEG_INFINITY;
                    }
                }
            }
            let mask_3d = MxArray::from_float32(&ov_mask, &[q_count, 1, ov_i64])?;
            s_ov = s_ov
                .reshape(&[q_count, h_q, ov_i64])?
                .add(&mask_3d)?
                .reshape(&[q_count * h_q, ov_i64])?;
        }
        let s_all = MxArray::concatenate(&s_base, &s_ov, -1)?;
        let p_all = crate::nn::Activations::softmax(&s_all, Some(-1))?;
        let p_base = p_all.slice_axis(1, 0, base_i64)?;
        let p_ov = p_all.slice_axis(1, base_i64, total_i64)?;
        let out_base = p_base.matmul(&v_base.astype(DType::Float32)?)?;
        let out_ov = p_ov.matmul(&v_ov.astype(DType::Float32)?)?;
        return out_base
            .add(&out_ov)?
            .astype(DType::BFloat16)?
            .reshape(&[q_count, h_q, hd]);
    }

    // Sparse overlay path (`hd == 256 && total_len > topk`): compute global logical top-k
    // across `base[0..base_len] U overlay[0..ov_len]` in ONE fused `dsa_indexer_topk_with_overlay`
    // call, then run ONE `dsa_flat_overlay_mqa`!
    let topk_indices = match dsa_mode {
        DsaMode::Full => {
            let idx_w = dsa.indexer.as_ref().ok_or_else(|| {
                Error::from_reason("forward_dsa_flat_split_overlay: Full DSA missing indexer")
            })?;
            let idx_weights = idx_weights_opt.ok_or_else(|| {
                Error::from_reason("forward_dsa_flat_split_overlay: missing idx_weights")
            })?;
            let k_idx_base = dsa_cache.active_base_index_keys()?.ok_or_else(|| {
                Error::from_reason("forward_dsa_flat_split_overlay: missing base index_keys")
            })?;
            let k_idx_ov = dsa_cache.overlay_index_keys().ok_or_else(|| {
                Error::from_reason("forward_dsa_flat_split_overlay: missing overlay index_keys")
            })?;

            let q_in =
                fast_layer_norm(x_attn, &idx_w.q_input_norm_w, &idx_w.q_input_norm_b, idx_eps)?;
            let q_idx = idx_w
                .wq_b
                .forward(&q_in)?
                .reshape(&[q_count, idx_heads, idx_dim])?;
            let idx_scale = dsa_cfg.map_or_else(
                || ((idx_dim * idx_heads) as f32).sqrt().recip(),
                DsaConfig::indexer_weight_scale,
            );

            let block_tables = MxArray::zeros(&[1, 1], Some(DType::Int32))?;
            let q_seq_ids = MxArray::zeros(&[q_count], Some(DType::Int32))?;
            let q_pos_vec: Vec<i32> = (0..(q_count as usize))
                .map(|qi| (start_pos + qi) as i32)
                .collect();
            let q_positions = MxArray::from_int32(&q_pos_vec, &[q_count])?;
            let idx_view = k_idx_base.reshape(&[1, base_i64, idx_dim])?;
            let idx_scales_view = dsa_cache
                .active_base_index_scales()?
                .map(|s| s.reshape(&[1, base_i64, 1]))
                .transpose()?;
            let k_idx_ov_scales = dsa_cache.overlay_index_scales();
            let tk = nc_kernels::dsa_indexer_topk_with_overlay(
                &q_idx,
                idx_weights,
                &idx_view,
                idx_scales_view.as_ref(),
                Some(k_idx_ov),
                k_idx_ov_scales,
                &block_tables,
                &q_seq_ids,
                &q_positions,
                topk as u32,
                idx_scale,
                fp8_indexer,
                Some(total_len as u32),
            )?;
            if let Some(cache_slice) = shared_topk_cache {
                cache_slice[dsa_layer_idx] = Some(tk.clone());
            }
            tk
        }
        DsaMode::Shared { anchor_dsa_idx } => shared_topk_cache
            .and_then(|s| s.get(anchor_dsa_idx))
            .and_then(|opt| opt.as_ref())
            .cloned()
            .ok_or_else(|| {
                Error::from_reason(format!(
                    "forward_dsa_flat_split_overlay: missing shared topk from anchor {anchor_dsa_idx}"
                ))
            })?,
        DsaMode::Off => {
            return Err(Error::from_reason(
                "forward_dsa_flat_split_overlay: unreachable DsaMode::Off in sparse branch",
            ));
        }
    };

    nc_kernels::dsa_flat_overlay_mqa(
        q,
        &k_base,
        &v_base,
        Some(&k_ov),
        Some(&v_ov),
        Some(&topk_indices),
        start_pos as u32,
        sm_scale,
    )
}

/// Paged prefill (fresh `start_pos == 0` or chunked/continuation `start_pos > 0`).
///
/// Caller must have already registered `seq_id` on `adapter`, allocated suffix blocks,
/// and recorded tokens covering `[start_pos, start_pos + T)`.
/// Runs completely lazily on GPU with ZERO `eval()` bubbles.
pub fn forward_prefill_paged(
    weights: &NemoChonkWeights,
    input_ids: &[u32],
    inputs_embeds: Option<&MxArray>,
    seq_id: SeqId,
    start_pos: usize,
    adapter: &mut PagedKVCacheAdapter,
    gdp_state: &mut NemoChonkRecurrentState,
) -> Result<NemoChonkPrefillOutputs> {
    let (hidden_h_final, logits_opt) = forward_prefill_paged_opt(
        weights,
        input_ids,
        inputs_embeds,
        seq_id,
        start_pos,
        adapter,
        gdp_state,
        true,
        None,
    )?;
    let last_logits_f32 = logits_opt.ok_or_else(|| {
        Error::from_reason("forward_prefill_paged: missing logits when compute_logits=true")
    })?;
    Ok(NemoChonkPrefillOutputs {
        hidden_h_final,
        last_logits_f32,
    })
}

/// Build paged attention metadata arrays once on CPU for a single-sequence prefill
/// chunk `[start_pos, start_pos + t_len)` from `adapter.block_table_for(seq_id)`.
fn build_prefill_paged_meta(
    adapter: &PagedKVCacheAdapter,
    seq_id: SeqId,
    start_pos: usize,
    t_len: usize,
    block_table_cache: Option<&mut NemoChonkBlockTableCache>,
) -> Result<(MxArray, MxArray, MxArray, MxArray, usize)> {
    let t_i64 = t_len as i64;
    let table = adapter.block_table_for(seq_id).ok_or_else(|| {
        Error::from_reason(format!(
            "forward_prefill_paged: no active block table for seq_id {seq_id}"
        ))
    })?;
    if table.num_blocks() == 0 {
        return Err(Error::from_reason(format!(
            "forward_prefill_paged: empty block table for seq_id {seq_id}"
        )));
    }
    let mut slots = Vec::with_capacity(t_len);
    let mut q_pos = Vec::with_capacity(t_len);
    for i in 0..t_len {
        let pos = (start_pos + i) as u32;
        let slot = table.absolute_slot_index(pos).ok_or_else(|| {
            Error::from_reason(format!(
                "forward_prefill_paged: missing physical slot for seq_id {seq_id} pos {pos}"
            ))
        })?;
        slots.push(slot as i32);
        q_pos.push(pos as i32);
    }
    let bt = match block_table_cache {
        Some(cache) => cache.get_or_build(adapter, &[seq_id], "forward_prefill_paged")?,
        None => {
            let block_ids: Vec<i32> = table.block_ids().into_iter().map(|b| b as i32).collect();
            from_i32_cuda_pooled_guard(
                &block_ids,
                &[1, block_ids.len() as i64],
                "nemochonk::prefill_block_table_cuda_pooled",
            )?
        }
    };
    let sm = from_i32_cuda_pooled_guard(&slots, &[t_i64], "nemochonk::prefill_slots_cuda_pooled")?;
    let sids = MxArray::zeros(&[t_i64], Some(DType::Int32))?;
    let qpos = from_i32_cuda_pooled_guard(&q_pos, &[t_i64], "nemochonk::prefill_qpos_cuda_pooled")?;
    Ok((bt, sm, sids, qpos, start_pos + t_len - 1))
}

/// Execute one transformer block (`bi`) of a single-sequence paged prefill chunk,
/// shared verbatim between whole-chunk [`forward_prefill_paged_opt`] and resumable
/// layer-pass [`step_prefill_paged_pass`] for guaranteed bit-exact parity.
#[allow(clippy::too_many_arguments)]
fn run_prefill_paged_block(
    bi: usize,
    weights: &NemoChonkWeights,
    shared_anchor_mask: u64,
    start_pos: usize,
    adapter: &mut PagedKVCacheAdapter,
    gdp_state: &mut NemoChonkRecurrentState,
    slot_mapping: &MxArray,
    block_tables: &MxArray,
    q_seq_ids: &MxArray,
    q_positions: &MxArray,
    max_pos: usize,
    shared_topk: &mut [Option<MxArray>],
    r: &MxArray,
    x_attn: &MxArray,
    x_sc: Option<&MxArray>,
) -> Result<(MxArray, MxArray, Option<MxArray>)> {
    let config = &weights.config;
    let block = &weights.blocks[bi];
    let n_h = config.gdp.num_householder as u32;
    let decay_lb = config.gdp.kernel_decay_lower_bound();
    let eps = config.norm_eps;

    let u_attn = match &block.mixer {
        NemoChonkBlockMixer::Gdp(gdp) => {
            let g_idx = block
                .spec
                .gdp_layer_idx
                .ok_or_else(|| Error::from_reason("GDP block missing gdp_layer_idx"))?;
            let (qkv_gate, decay_beta) = project_gdp_prefill_qkv_gate_and_decay_beta(gdp, x_attn)?;
            let (conv_in, rec_in) = if start_pos == 0 {
                (None, None)
            } else {
                (
                    Some(&gdp_state.layers[g_idx].conv_state),
                    Some(&gdp_state.layers[g_idx].rec_state),
                )
            };
            let res = nc_kernels::gdp_prefill(
                &qkv_gate,
                &decay_beta,
                &gdp.conv_w,
                &gdp.a_log,
                &gdp.dt_bias,
                &gdp.o_norm_w,
                conv_in,
                rec_in,
                n_h,
                decay_lb,
                eps,
            )?;
            gdp_state.layers[g_idx].conv_state = res.conv_state_out;
            gdp_state.layers[g_idx].rec_state = res.rec_state_out;
            nc_kernels::bf16_linear(&res.out, &gdp.wo, 0.0)?
        }
        NemoChonkBlockMixer::Dsa(dsa) => {
            let d_idx = block
                .spec
                .dsa_layer_idx
                .ok_or_else(|| Error::from_reason("DSA block missing dsa_layer_idx"))?;
            let cache_shared_topk =
                dsa_layer_has_shared_consumers_cached(weights, shared_anchor_mask, d_idx);
            forward_dsa_paged_layer(
                x_attn,
                dsa,
                d_idx,
                block.spec.dsa_mode,
                config,
                adapter,
                slot_mapping,
                block_tables,
                q_seq_ids,
                q_positions,
                max_pos,
                shared_topk,
                cache_shared_topk,
            )?
        }
    };
    let next_block = weights.blocks.get(bi + 1);
    block_epilogue_ffn_and_read_next(r, &u_attn, x_sc, block, next_block, weights)
}

/// Resumable mid-layer state for one paged prefill sub-chunk `[start_pos, start_pos + t_len)`.
///
/// Holds only the compact inter-layer activation frontier (`r`, `x_attn`, `x_sc`),
/// per-chunk paged metadata, any `DsaMode::Full` top-k indices needed by later
/// `DsaMode::Shared` layers, and a lightweight pre-chunk GDP handle snapshot
/// (`pre_unit_gdp`) for O(1) lossless rollback on cancel/preempt/error.
#[cfg(not(feature = "test-hooks"))]
pub(crate) struct NemoChonkPrefillPassState {
    pub seq_id: SeqId,
    pub start_pos: usize,
    pub t_len: usize,
    pub max_pos: usize,
    pub compute_logits: bool,
    pub next_block_idx: usize,
    pub block_tables: MxArray,
    pub slot_mapping: MxArray,
    pub q_seq_ids: MxArray,
    pub q_positions: MxArray,
    pub shared_topk: Vec<Option<MxArray>>,
    pub r: MxArray,
    pub x_attn: MxArray,
    pub x_sc: Option<MxArray>,
    /// Lightweight handle clone of `seq_id`'s GDP state BEFORE this sub-chunk began.
    pub pre_unit_gdp: NemoChonkRecurrentState,
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub struct NemoChonkPrefillPassState {
    pub seq_id: SeqId,
    pub start_pos: usize,
    pub t_len: usize,
    pub max_pos: usize,
    pub compute_logits: bool,
    pub next_block_idx: usize,
    pub block_tables: MxArray,
    pub slot_mapping: MxArray,
    pub q_seq_ids: MxArray,
    pub q_positions: MxArray,
    pub shared_topk: Vec<Option<MxArray>>,
    pub r: MxArray,
    pub x_attn: MxArray,
    pub x_sc: Option<MxArray>,
    /// Lightweight handle clone of `seq_id`'s GDP state BEFORE this sub-chunk began.
    pub pre_unit_gdp: NemoChonkRecurrentState,
}

impl NemoChonkPrefillPassState {
    #[inline]
    pub fn sub_end(&self) -> usize {
        self.start_pos + self.t_len
    }
}

/// Initialize a resumable layer-pass paged prefill state for `input_ids` at `start_pos`.
///
/// Caller must have ALREADY recorded `input_ids` onto `adapter` for `seq_id` so
/// `adapter.block_table_for(seq_id)` covers `[start_pos, start_pos + T)`.
#[cfg(not(feature = "test-hooks"))]
#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) fn begin_prefill_paged_pass(
    weights: &NemoChonkWeights,
    input_ids: &[u32],
    inputs_embeds: Option<&MxArray>,
    seq_id: SeqId,
    start_pos: usize,
    adapter: &PagedKVCacheAdapter,
    gdp_state: &NemoChonkRecurrentState,
    compute_logits: bool,
) -> Result<NemoChonkPrefillPassState> {
    begin_prefill_paged_pass_impl(
        weights,
        input_ids,
        inputs_embeds,
        seq_id,
        start_pos,
        adapter,
        gdp_state,
        compute_logits,
        None,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn begin_prefill_paged_pass(
    weights: &NemoChonkWeights,
    input_ids: &[u32],
    inputs_embeds: Option<&MxArray>,
    seq_id: SeqId,
    start_pos: usize,
    adapter: &PagedKVCacheAdapter,
    gdp_state: &NemoChonkRecurrentState,
    compute_logits: bool,
) -> Result<NemoChonkPrefillPassState> {
    begin_prefill_paged_pass_impl(
        weights,
        input_ids,
        inputs_embeds,
        seq_id,
        start_pos,
        adapter,
        gdp_state,
        compute_logits,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn begin_prefill_paged_pass_cached(
    weights: &NemoChonkWeights,
    input_ids: &[u32],
    inputs_embeds: Option<&MxArray>,
    seq_id: SeqId,
    start_pos: usize,
    adapter: &PagedKVCacheAdapter,
    gdp_state: &NemoChonkRecurrentState,
    compute_logits: bool,
    block_table_cache: Option<&mut NemoChonkBlockTableCache>,
) -> Result<NemoChonkPrefillPassState> {
    begin_prefill_paged_pass_impl(
        weights,
        input_ids,
        inputs_embeds,
        seq_id,
        start_pos,
        adapter,
        gdp_state,
        compute_logits,
        block_table_cache,
    )
}

#[allow(clippy::too_many_arguments)]
fn begin_prefill_paged_pass_impl(
    weights: &NemoChonkWeights,
    input_ids: &[u32],
    inputs_embeds: Option<&MxArray>,
    seq_id: SeqId,
    start_pos: usize,
    adapter: &PagedKVCacheAdapter,
    gdp_state: &NemoChonkRecurrentState,
    compute_logits: bool,
    block_table_cache: Option<&mut NemoChonkBlockTableCache>,
) -> Result<NemoChonkPrefillPassState> {
    let config = &weights.config;
    let t_len = match inputs_embeds {
        Some(emb) => emb.shape_at(0)? as usize,
        None => input_ids.len(),
    };
    if t_len == 0 {
        return Err(Error::from_reason(
            "begin_prefill_paged_pass: empty input sequence",
        ));
    }

    let (block_tables, slot_mapping, q_seq_ids, q_positions, max_pos) =
        build_prefill_paged_meta(adapter, seq_id, start_pos, t_len, block_table_cache)?;

    let r = init_wide_residual_streams(weights, input_ids, inputs_embeds)?;
    let eps = config.norm_eps;
    let (x_attn, x_sc) = if weights.blocks.is_empty() {
        (
            nc_kernels::wide_read_norm(&r, &weights.wide_readout_logit, &weights.norm_w, eps)?,
            None,
        )
    } else {
        block_prologue_read(&r, &weights.blocks[0], eps)?
    };
    let shared_topk: Vec<Option<MxArray>> = vec![None; config.num_dsa_layers()];

    Ok(NemoChonkPrefillPassState {
        seq_id,
        start_pos,
        t_len,
        max_pos,
        compute_logits,
        next_block_idx: 0,
        block_tables,
        slot_mapping,
        q_seq_ids,
        q_positions,
        shared_topk,
        r,
        x_attn,
        x_sc,
        pre_unit_gdp: gdp_state.clone_detached(),
    })
}

/// Advance a resumable paged prefill pass by up to `max_blocks_per_pass` blocks.
///
/// - When blocks remain (`pass.next_block_idx < weights.blocks.len()`), synchronously
///   evaluates the compact inter-layer frontier (`r`, `x_attn`, `x_sc`, GDP states
///   updated by this window, newly produced `Full` DSA `shared_topk` indices, and
///   `adapter.pending_pool_write_arrays_for_eval()`) and clears pending pool-write
///   dirty flags so Metal executes ONLY this window, yields cleanly to peer decode
///   waves, and remains safe across intervening KV pool extent growth.
///   Returns `Ok((ran_blocks, None))`.
/// - When the final block finishes (`pass.next_block_idx == weights.blocks.len()`),
///   updates `gdp_state.seq_len = pass.start_pos + pass.t_len`, computes optional
///   `last_logits_f32` when `pass.compute_logits`, and returns
///   `Ok((ran_blocks, Some((h_final, last_logits))))`.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn step_prefill_paged_pass(
    pass: &mut NemoChonkPrefillPassState,
    weights: &NemoChonkWeights,
    adapter: &mut PagedKVCacheAdapter,
    gdp_state: &mut NemoChonkRecurrentState,
    max_blocks_per_pass: usize,
) -> Result<(usize, Option<(MxArray, Option<MxArray>)>)> {
    step_prefill_paged_pass_impl(pass, weights, adapter, gdp_state, max_blocks_per_pass)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn step_prefill_paged_pass(
    pass: &mut NemoChonkPrefillPassState,
    weights: &NemoChonkWeights,
    adapter: &mut PagedKVCacheAdapter,
    gdp_state: &mut NemoChonkRecurrentState,
    max_blocks_per_pass: usize,
) -> Result<(usize, Option<(MxArray, Option<MxArray>)>)> {
    step_prefill_paged_pass_impl(pass, weights, adapter, gdp_state, max_blocks_per_pass)
}

fn step_prefill_paged_pass_impl(
    pass: &mut NemoChonkPrefillPassState,
    weights: &NemoChonkWeights,
    adapter: &mut PagedKVCacheAdapter,
    gdp_state: &mut NemoChonkRecurrentState,
    max_blocks_per_pass: usize,
) -> Result<(usize, Option<(MxArray, Option<MxArray>)>)> {
    let total_blocks = weights.blocks.len();
    let start_bi = pass.next_block_idx;
    let end_bi = start_bi
        .saturating_add(max_blocks_per_pass.max(1))
        .min(total_blocks);
    let ran_blocks = end_bi.saturating_sub(start_bi);

    let pool_snap = adapter.snapshot_pending_pool_writes();
    let shared_anchor_mask = dsa_shared_anchor_mask(weights);
    let step_res: Result<()> = (|| {
        for bi in start_bi..end_bi {
            let (r_next, x_next, sc_next) = run_prefill_paged_block(
                bi,
                weights,
                shared_anchor_mask,
                pass.start_pos,
                adapter,
                gdp_state,
                &pass.slot_mapping,
                &pass.block_tables,
                &pass.q_seq_ids,
                &pass.q_positions,
                pass.max_pos,
                &mut pass.shared_topk,
                &pass.r,
                &pass.x_attn,
                pass.x_sc.as_ref(),
            )?;
            pass.r = r_next;
            pass.x_attn = x_next;
            pass.x_sc = sc_next;
        }

        if end_bi < total_blocks {
            let pool_writes = adapter.pending_pool_write_arrays_for_eval();
            let mut eval_refs: Vec<&MxArray> =
                Vec::with_capacity(3 + ran_blocks * 2 + pool_writes.len());
            eval_refs.push(&pass.r);
            eval_refs.push(&pass.x_attn);
            if let Some(ref sc) = pass.x_sc {
                eval_refs.push(sc);
            }
            for block in &weights.blocks[start_bi..end_bi] {
                let spec = &block.spec;
                if let Some(g_idx) = spec.gdp_layer_idx
                    && let Some(layer) = gdp_state.layers.get(g_idx)
                {
                    eval_refs.push(&layer.rec_state);
                    eval_refs.push(&layer.conv_state);
                }
                if spec.dsa_mode == DsaMode::Full
                    && let Some(d_idx) = spec.dsa_layer_idx
                    && dsa_layer_has_shared_consumers_cached(weights, shared_anchor_mask, d_idx)
                    && let Some(tk) = pass.shared_topk.get(d_idx).and_then(Option::as_ref)
                {
                    eval_refs.push(tk);
                }
            }
            for arr in &pool_writes {
                eval_refs.push(arr);
            }
            MxArray::eval_arrays_with_context(&eval_refs, "nemochonk::prefill_pass::window")?;
            adapter.mark_pending_pool_writes_submitted();
        }
        Ok(())
    })();

    if let Err(err) = step_res {
        adapter.restore_pending_pool_writes(pool_snap);
        return Err(err);
    }

    pass.next_block_idx = end_bi;
    if end_bi < total_blocks {
        return Ok((ran_blocks, None));
    }

    gdp_state.seq_len = pass.start_pos + pass.t_len;
    let last_logits_f32 = if pass.compute_logits {
        let d_i64 = weights.config.dim as i64;
        let t_i64 = pass.t_len as i64;
        let h_last = pass.x_attn.slice(&[t_i64 - 1, 0], &[t_i64, d_i64])?;
        Some(compute_lm_logits(weights, &h_last)?)
    } else {
        None
    };

    Ok((ran_blocks, Some((pass.x_attn.clone(), last_logits_f32))))
}

/// Paged prefill with optional last-token LM-head logits (skipping the 1.6 GB
/// `lm_head_f32` pass on intermediate chunks whose logits are discarded).
#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_prefill_paged_opt(
    weights: &NemoChonkWeights,
    input_ids: &[u32],
    inputs_embeds: Option<&MxArray>,
    seq_id: SeqId,
    start_pos: usize,
    adapter: &mut PagedKVCacheAdapter,
    gdp_state: &mut NemoChonkRecurrentState,
    compute_logits: bool,
    block_table_cache: Option<&mut NemoChonkBlockTableCache>,
) -> Result<(MxArray, Option<MxArray>)> {
    let config = &weights.config;
    let t_len = match inputs_embeds {
        Some(emb) => emb.shape_at(0)? as usize,
        None => input_ids.len(),
    };
    if t_len == 0 {
        return Err(Error::from_reason(
            "forward_prefill_paged: empty input sequence",
        ));
    }
    let t_i64 = t_len as i64;

    let (block_tables, slot_mapping, q_seq_ids, q_positions, max_pos) =
        build_prefill_paged_meta(adapter, seq_id, start_pos, t_len, block_table_cache)?;

    let mut r = init_wide_residual_streams(weights, input_ids, inputs_embeds)?;
    let eps = config.norm_eps;
    let mut shared_topk: Vec<Option<MxArray>> = vec![None; config.num_dsa_layers()];

    let h_final = if weights.blocks.is_empty() {
        nc_kernels::wide_read_norm(&r, &weights.wide_readout_logit, &weights.norm_w, eps)?
    } else {
        let shared_anchor_mask = dsa_shared_anchor_mask(weights);
        let (mut x_attn, mut x_sc) = block_prologue_read(&r, &weights.blocks[0], eps)?;
        for bi in 0..weights.blocks.len() {
            let (r_next, x_next, sc_next) = run_prefill_paged_block(
                bi,
                weights,
                shared_anchor_mask,
                start_pos,
                adapter,
                gdp_state,
                &slot_mapping,
                &block_tables,
                &q_seq_ids,
                &q_positions,
                max_pos,
                &mut shared_topk,
                &r,
                &x_attn,
                x_sc.as_ref(),
            )?;
            r = r_next;
            x_attn = x_next;
            x_sc = sc_next;
        }
        x_attn
    };

    gdp_state.seq_len = start_pos + t_len;
    let last_logits_f32 = if compute_logits {
        let d_i64 = config.dim as i64;
        let h_last = h_final.slice(&[t_i64 - 1, 0], &[t_i64, d_i64])?;
        Some(compute_lm_logits(weights, &h_last)?)
    } else {
        None
    };

    Ok((h_final, last_logits_f32))
}

/// Shared zero-sync core for batched paged decode (`[B, K=1]`) and multi-row speculative /
/// MTP verify (`[B, K>1]`), accepting a flat `[B * K]` Int32 device token ID array and
/// either [`LmHeadMode::LogitsF32`] or [`LmHeadMode::GreedyArgmax`].
#[allow(clippy::too_many_arguments)]
pub fn forward_decode_paged_batched_device(
    weights: &NemoChonkWeights,
    token_ids_device: &MxArray,
    b: usize,
    k_steps: usize,
    seq_ids: &[SeqId],
    start_positions: &[usize],
    adapter: &mut PagedKVCacheAdapter,
    gdp_states: &mut [&mut NemoChonkRecurrentState],
    save_tape: bool,
    lm_head_mode: LmHeadMode,
) -> Result<NemoChonkDeviceDecodeOutputs> {
    forward_decode_paged_batched_device_cached(
        weights,
        token_ids_device,
        b,
        k_steps,
        seq_ids,
        start_positions,
        adapter,
        gdp_states,
        save_tape,
        lm_head_mode,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_decode_paged_batched_device_cached(
    weights: &NemoChonkWeights,
    token_ids_device: &MxArray,
    b: usize,
    k_steps: usize,
    seq_ids: &[SeqId],
    start_positions: &[usize],
    adapter: &mut PagedKVCacheAdapter,
    gdp_states: &mut [&mut NemoChonkRecurrentState],
    save_tape: bool,
    lm_head_mode: LmHeadMode,
    block_table_cache: Option<&mut NemoChonkBlockTableCache>,
) -> Result<NemoChonkDeviceDecodeOutputs> {
    let config = &weights.config;
    if b == 0 {
        return Err(Error::from_reason(
            "forward_decode_paged_batched: empty batch",
        ));
    }
    if seq_ids.len() != b || start_positions.len() != b || gdp_states.len() != b {
        return Err(Error::from_reason(format!(
            "forward_decode_paged_batched: batch length mismatch (B={b}, seq_ids={}, start_pos={}, gdp={})",
            seq_ids.len(),
            start_positions.len(),
            gdp_states.len()
        )));
    }
    if k_steps == 0 {
        return Err(Error::from_reason(
            "forward_decode_paged_batched: K must be >= 1",
        ));
    }

    let total_q = b * k_steps;
    let b_i64 = b as i64;
    let k_i64 = k_steps as i64;
    let q_i64 = total_q as i64;
    if token_ids_device.ndim()? != 1 || token_ids_device.shape_at(0)? != q_i64 {
        return Err(Error::from_reason(format!(
            "forward_decode_paged_batched_device: token_ids_device shape {:?} != [{q_i64}]",
            token_ids_device.shape()?.as_ref()
        )));
    }

    // Build (or reuse cached) batched paged metadata arrays once on CPU.
    let (block_tables, slot_mapping, q_seq_ids, q_positions, max_pos) = {
        let block_tables = match block_table_cache {
            Some(cache) => cache.get_or_build(adapter, seq_ids, "forward_decode_paged_batched")?,
            None => {
                let mut max_blocks = 0usize;
                for &sid in seq_ids {
                    let table = adapter.block_table_for(sid).ok_or_else(|| {
                        Error::from_reason(format!(
                            "forward_decode_paged_batched: missing block table for seq_id {sid}"
                        ))
                    })?;
                    max_blocks = max_blocks.max(table.num_blocks());
                }
                if max_blocks == 0 {
                    return Err(Error::from_reason(
                        "forward_decode_paged_batched: empty block tables",
                    ));
                }
                let mut bt_vec = vec![-1i32; b * max_blocks];
                for (lane, &sid) in seq_ids.iter().enumerate() {
                    let table = adapter.block_table_for(sid).ok_or_else(|| {
                        Error::from_reason(format!(
                            "forward_decode_paged_batched: missing block table for seq_id {sid}"
                        ))
                    })?;
                    for (bi, bid) in table.block_ids().into_iter().enumerate() {
                        bt_vec[lane * max_blocks + bi] = bid as i32;
                    }
                }
                from_i32_cuda_pooled_guard(
                    &bt_vec,
                    &[b_i64, max_blocks as i64],
                    "nemochonk::decode_block_table_cuda_pooled",
                )?
            }
        };

        let mut slots = Vec::with_capacity(total_q);
        let mut sids_vec = Vec::with_capacity(total_q);
        let mut qpos_vec = Vec::with_capacity(total_q);
        let mut max_p = 0usize;

        for (lane, &sid) in seq_ids.iter().enumerate() {
            let table = adapter.block_table_for(sid).ok_or_else(|| {
                Error::from_reason(format!(
                    "forward_decode_paged_batched: missing block table for seq_id {sid}"
                ))
            })?;
            let base_pos = start_positions[lane];
            for step in 0..k_steps {
                let pos = (base_pos + step) as u32;
                let slot = table.absolute_slot_index(pos).ok_or_else(|| {
                    Error::from_reason(format!(
                        "forward_decode_paged_batched: missing slot for seq_id {sid} pos {pos}"
                    ))
                })?;
                slots.push(slot as i32);
                sids_vec.push(lane as i32);
                qpos_vec.push(pos as i32);
                max_p = max_p.max(pos as usize);
            }
        }
        let aligned_q = (total_q + 3) & !3;
        let pack_nbytes = aligned_q.saturating_mul(3).saturating_mul(4);
        let (slot_mapping, q_seq_ids, q_positions) = if crate::accelerator::active_backend()
            == crate::accelerator::ActiveBackend::CudaGpu
            && pack_nbytes >= 16_384
        {
            (
                from_i32_cuda_pooled_guard(
                    &slots,
                    &[q_i64],
                    "nemochonk::decode_slots_cuda_pooled",
                )?,
                from_i32_cuda_pooled_guard(
                    &sids_vec,
                    &[q_i64],
                    "nemochonk::decode_sids_cuda_pooled",
                )?,
                from_i32_cuda_pooled_guard(
                    &qpos_vec,
                    &[q_i64],
                    "nemochonk::decode_qpos_cuda_pooled",
                )?,
            )
        } else {
            let mut pack = PackedU32Builder::with_capacity(aligned_q * 3, 3);
            pack.push_i32(&slots, &[q_i64])?;
            pack.push_i32(&sids_vec, &[q_i64])?;
            pack.push_i32(&qpos_vec, &[q_i64])?;
            let [slot_mapping, q_seq_ids, q_positions]: [MxArray; 3] =
                pack.finish()?.try_into().map_err(|_| {
                    Error::from_reason(
                        "forward_decode_paged_batched: packed metadata count mismatch",
                    )
                })?;
            (slot_mapping, q_seq_ids, q_positions)
        };
        (block_tables, slot_mapping, q_seq_ids, q_positions, max_p)
    };

    // Only allocate a compact deferred-fold GDP tape for multi-step speculative verify (`K > 1`).
    // For `K == 1`, NEVER allocate a tape: run fast `v_splits = 4` decode directly.
    let use_deferred = save_tape && k_steps > 1;
    let use_lanes_fast = !use_deferred && k_steps == 1 && b > 1;
    let n_gdp = config.num_gdp_layers();
    if use_deferred || use_lanes_fast || b == 1 {
        for (lane, st) in gdp_states.iter().enumerate() {
            if st.layers.len() != n_gdp {
                return Err(Error::from_reason(format!(
                    "forward_decode_paged_batched: lane {lane} has {} GDP layers, expected {n_gdp}",
                    st.layers.len()
                )));
            }
        }
    }
    let need_batched_states = b > 1 && !use_lanes_fast && !use_deferred;
    let (conv_in_batched, rec_in_batched) = if need_batched_states {
        let state_refs: Vec<&NemoChonkRecurrentState> = gdp_states.iter().map(|s| &**s).collect();
        let (c, r) = NemoChonkRecurrentState::stack_batch(&state_refs)?;
        (Some(c), Some(r))
    } else {
        (None, None)
    };
    let mut conv_out_batched: Vec<Option<MxArray>> = if !use_deferred && need_batched_states {
        (0..n_gdp).map(|_| None).collect()
    } else {
        Vec::new()
    };
    let mut rec_out_batched: Vec<Option<MxArray>> = if !use_deferred && need_batched_states {
        (0..n_gdp).map(|_| None).collect()
    } else {
        Vec::new()
    };
    let mut deferred_layers: Vec<NemoChonkGdpDeferredLayerTape> = if use_deferred {
        Vec::with_capacity(n_gdp)
    } else {
        Vec::new()
    };

    let mut r = init_wide_residual_streams_from_device_ids(weights, token_ids_device)?;
    let n_h = config.gdp.num_householder as u32;
    let decay_lb = config.gdp.kernel_decay_lower_bound();
    let eps = config.norm_eps;
    let c_all = config.gdp.qkv_gate_dim() as i64;
    let c_db = config.gdp.decay_beta_dim() as i64;
    let gdp_out_dim = (config.gdp.n_v_heads * config.gdp.v_head_dim) as i64;
    let mut shared_topk: Vec<Option<MxArray>> = vec![None; config.num_dsa_layers()];

    let h_final_flat = if weights.blocks.is_empty() {
        nc_kernels::wide_read_norm(&r, &weights.wide_readout_logit, &weights.norm_w, eps)?
    } else {
        let shared_anchor_mask = dsa_shared_anchor_mask(weights);
        let (mut x_attn, mut x_sc) = block_prologue_read(&r, &weights.blocks[0], eps)?;
        for (bi, block) in weights.blocks.iter().enumerate() {
            let u_attn = match &block.mixer {
                NemoChonkBlockMixer::Gdp(gdp) => {
                    let g_idx = block
                        .spec
                        .gdp_layer_idx
                        .ok_or_else(|| Error::from_reason("GDP block missing gdp_layer_idx"))?;
                    let (qkv_gate_2d, decay_beta_2d) =
                        gdp.project_qkv_gate_and_decay_beta(&x_attn)?;
                    if use_deferred {
                        // Zero-copy deferred-fold verify across all `B >= 1` lanes:
                        // reads each lane's standalone conv & rec states directly on Metal
                        // without `stack_batch` copies, and keeps O(1) per-lane handle clones.
                        let qkv_gate = qkv_gate_2d.reshape(&[b_i64, k_i64, c_all])?;
                        let decay_beta = decay_beta_2d.reshape(&[b_i64, k_i64, c_db])?;
                        let res =
                            with_lane_state_refs(gdp_states, g_idx, |conv_refs, rec_refs| {
                                nc_kernels::gdp_verify_deferred_lanes(
                                    &qkv_gate,
                                    &decay_beta,
                                    &gdp.conv_w,
                                    &gdp.a_log,
                                    &gdp.dt_bias,
                                    &gdp.o_norm_w,
                                    Some(conv_refs),
                                    Some(rec_refs),
                                    n_h,
                                    decay_lb,
                                    eps,
                                )
                            })?;
                        let rec_states_in: Vec<MxArray> = gdp_states
                            .iter()
                            .map(|st| st.layers[g_idx].rec_state.clone())
                            .collect();
                        let conv_states_in: Vec<MxArray> = gdp_states
                            .iter()
                            .map(|st| st.layers[g_idx].conv_state.clone())
                            .collect();
                        deferred_layers.push(NemoChonkGdpDeferredLayerTape {
                            rec_states_in,
                            conv_states_in,
                            k_hat_tape: res.k_hat_tape,
                            v_tape: res.v_tape,
                            g_beta_tape: res.g_beta_tape,
                            conv_state_tape: res.conv_state_tape,
                        });
                        let out_2d = res.out.reshape(&[q_i64, gdp_out_dim])?;
                        nc_kernels::bf16_linear(&out_2d, &gdp.wo, 0.0)?
                    } else if b == 1 {
                        // B == 1 untaped fast path: pass 2D/3D states directly into `gdp_prefill`
                        // (which dispatches `GdpDecodeVsplit4 + GdpPrefillGateNorm` at T == 1)
                        // with zero Rust `expand_dims`/`squeeze` and zero stack/scatter overhead!
                        let res = nc_kernels::gdp_prefill(
                            &qkv_gate_2d,
                            &decay_beta_2d,
                            &gdp.conv_w,
                            &gdp.a_log,
                            &gdp.dt_bias,
                            &gdp.o_norm_w,
                            Some(&gdp_states[0].layers[g_idx].conv_state),
                            Some(&gdp_states[0].layers[g_idx].rec_state),
                            n_h,
                            decay_lb,
                            eps,
                        )?;
                        gdp_states[0].layers[g_idx].conv_state = res.conv_state_out;
                        gdp_states[0].layers[g_idx].rec_state = res.rec_state_out;
                        nc_kernels::bf16_linear(&res.out, &gdp.wo, 0.0)?
                    } else if use_lanes_fast {
                        // Zero-copy multi-lane fast path (`B >= 2, K == 1, !use_deferred`):
                        // reads/writes each lane's standalone conv & rec states directly on Metal
                        // with zero `stack_batch` and zero `scatter_batch` copies.
                        let qkv_gate = qkv_gate_2d.reshape(&[b_i64, 1, c_all])?;
                        let decay_beta = decay_beta_2d.reshape(&[b_i64, 1, c_db])?;
                        let res =
                            with_lane_state_refs(gdp_states, g_idx, |conv_refs, rec_refs| {
                                nc_kernels::gdp_decode_lanes(
                                    &qkv_gate,
                                    &decay_beta,
                                    &gdp.conv_w,
                                    &gdp.a_log,
                                    &gdp.dt_bias,
                                    &gdp.o_norm_w,
                                    conv_refs,
                                    rec_refs,
                                    n_h,
                                    decay_lb,
                                    eps,
                                )
                            })?;
                        for (lane, (conv_out, rec_out)) in res
                            .conv_states_out
                            .into_iter()
                            .zip(res.rec_states_out)
                            .enumerate()
                        {
                            gdp_states[lane].layers[g_idx].conv_state = conv_out;
                            gdp_states[lane].layers[g_idx].rec_state = rec_out;
                        }
                        let out_2d = res.out.reshape(&[q_i64, gdp_out_dim])?;
                        nc_kernels::bf16_linear(&out_2d, &gdp.wo, 0.0)?
                    } else {
                        let qkv_gate = qkv_gate_2d.reshape(&[b_i64, k_i64, c_all])?;
                        let decay_beta = decay_beta_2d.reshape(&[b_i64, k_i64, c_db])?;
                        let c_vec = conv_in_batched
                            .as_ref()
                            .ok_or_else(|| Error::from_reason("missing batched conv_in"))?;
                        let r_vec = rec_in_batched
                            .as_ref()
                            .ok_or_else(|| Error::from_reason("missing batched rec_in"))?;
                        let res = nc_kernels::gdp_decode_batch(
                            &qkv_gate,
                            &decay_beta,
                            &gdp.conv_w,
                            &gdp.a_log,
                            &gdp.dt_bias,
                            &gdp.o_norm_w,
                            &c_vec[g_idx],
                            &r_vec[g_idx],
                            n_h,
                            decay_lb,
                            eps,
                            false,
                        )?;
                        conv_out_batched[g_idx] = Some(res.conv_state_out);
                        rec_out_batched[g_idx] = Some(res.rec_state_out);
                        let out_2d = res.out.reshape(&[q_i64, gdp_out_dim])?;
                        nc_kernels::bf16_linear(&out_2d, &gdp.wo, 0.0)?
                    }
                }
                NemoChonkBlockMixer::Dsa(dsa) => {
                    let d_idx = block
                        .spec
                        .dsa_layer_idx
                        .ok_or_else(|| Error::from_reason("DSA block missing dsa_layer_idx"))?;
                    let cache_shared_topk =
                        dsa_layer_has_shared_consumers_cached(weights, shared_anchor_mask, d_idx);
                    forward_dsa_paged_layer(
                        &x_attn,
                        dsa,
                        d_idx,
                        block.spec.dsa_mode,
                        config,
                        adapter,
                        &slot_mapping,
                        &block_tables,
                        &q_seq_ids,
                        &q_positions,
                        max_pos,
                        &mut shared_topk,
                        cache_shared_topk,
                    )?
                }
            };
            let next_block = weights.blocks.get(bi + 1);
            let (r_next, x_next, sc_next) = block_epilogue_ffn_and_read_next(
                &r,
                &u_attn,
                x_sc.as_ref(),
                block,
                next_block,
                weights,
            )?;
            r = r_next;
            x_attn = x_next;
            x_sc = sc_next;
        }
        x_attn
    };

    if !use_deferred {
        if b == 1 || use_lanes_fast {
            for (st, &pos) in gdp_states.iter_mut().zip(start_positions.iter()) {
                st.seq_len = pos + k_steps;
            }
        } else {
            // Scatter updated GDP states back into each lane (lazy, zero eval).
            let conv_final: Vec<MxArray> = conv_out_batched
                .into_iter()
                .enumerate()
                .map(|(l, opt)| {
                    opt.ok_or_else(|| {
                        Error::from_reason(format!("Missing updated GDP conv state {l}"))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let rec_final: Vec<MxArray> = rec_out_batched
                .into_iter()
                .enumerate()
                .map(|(l, opt)| {
                    opt.ok_or_else(|| {
                        Error::from_reason(format!("Missing updated GDP rec state {l}"))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let new_seq_lens: Vec<usize> = start_positions.iter().map(|&p| p + k_steps).collect();
            NemoChonkRecurrentState::scatter_batch(
                gdp_states,
                &conv_final,
                &rec_final,
                &new_seq_lens,
            )?;
        }
    }

    let d_i64 = config.dim as i64;
    let head_output = match lm_head_mode {
        LmHeadMode::LogitsF32 => {
            let v_i64 = config.vocab_size as i64;
            compute_lm_logits(weights, &h_final_flat)?.reshape(&[b_i64, k_i64, v_i64])?
        }
        LmHeadMode::GreedyArgmax => {
            compute_lm_argmax(weights, &h_final_flat)?.reshape(&[b_i64, k_i64])?
        }
    };

    Ok(NemoChonkDeviceDecodeOutputs {
        hidden_h_final: h_final_flat.reshape(&[b_i64, k_i64, d_i64])?,
        head_output,
        gdp_tape: if use_deferred {
            Some(NemoChonkGdpDeferredTape {
                layers: deferred_layers,
            })
        } else {
            None
        },
    })
}

/// Build `(conv_refs, rec_refs)` slices for GDP layer `g_idx` on the stack for
/// `1..=32` lanes (zero heap allocations across all 32 GDP layers per verify/decode
/// wave), falling back to heap `Vec`s only when `B > 32`.
#[inline]
fn with_lane_state_refs<R>(
    gdp_states: &[&mut NemoChonkRecurrentState],
    g_idx: usize,
    f: impl FnOnce(&[&MxArray], &[&MxArray]) -> Result<R>,
) -> Result<R> {
    const STACK_LANES: usize = 32;
    let b = gdp_states.len();
    if b > 0 && b <= STACK_LANES {
        let mut conv_stack = [&gdp_states[0].layers[g_idx].conv_state; STACK_LANES];
        let mut rec_stack = [&gdp_states[0].layers[g_idx].rec_state; STACK_LANES];
        for (lane, st) in gdp_states.iter().enumerate().skip(1) {
            conv_stack[lane] = &st.layers[g_idx].conv_state;
            rec_stack[lane] = &st.layers[g_idx].rec_state;
        }
        f(&conv_stack[..b], &rec_stack[..b])
    } else {
        let conv_refs: Vec<&MxArray> = gdp_states
            .iter()
            .map(|st| &st.layers[g_idx].conv_state)
            .collect();
        let rec_refs: Vec<&MxArray> = gdp_states
            .iter()
            .map(|st| &st.layers[g_idx].rec_state)
            .collect();
        f(&conv_refs, &rec_refs)
    }
}

fn flatten_host_token_batch(token_ids: &[&[u32]]) -> Result<(usize, usize, MxArray)> {
    let b = token_ids.len();
    if b == 0 {
        return Err(Error::from_reason(
            "forward_decode_paged_batched: empty batch",
        ));
    }
    let k_steps = token_ids[0].len();
    if k_steps == 0 {
        return Err(Error::from_reason(
            "forward_decode_paged_batched: K must be >= 1",
        ));
    }
    let mut flat = Vec::with_capacity(b * k_steps);
    for (lane, toks) in token_ids.iter().enumerate() {
        if toks.len() != k_steps {
            return Err(Error::from_reason(format!(
                "forward_decode_paged_batched: lane {lane} has K={} != {k_steps}",
                toks.len()
            )));
        }
        for &tok in *toks {
            flat.push(tok as i32);
        }
    }
    let arr = MxArray::from_int32(&flat, &[flat.len() as i64])?;
    Ok((b, k_steps, arr))
}

/// Paged batched decode (`[B, K=1]`) and multi-row speculative / MTP verify (`[B, K>1]`).
///
/// - `token_ids`: `B` lanes, each of uniform length `K >= 1`.
/// - `seq_ids`: `B` sequence IDs registered on `adapter`.
/// - `start_positions`: `B` logical positions of `token_ids[b][0]`.
/// - `gdp_states`: `B` mutable recurrent states; updated to `start_positions[b] + K` when
///   `!(save_tape && K > 1)`, or left at pre-verify state for deferred commit via `gdp_tape`.
/// - `save_tape`: when `true` and `K > 1`, captures a compact deferred-fold GDP tape in
///   [`NemoChonkBatchDecodeOutputs::gdp_tape`] for O(1) speculative rollback.
///
/// Zero `eval()` / CPU sync inside the forward pass.
#[allow(clippy::too_many_arguments)]
pub fn forward_decode_paged_batched(
    weights: &NemoChonkWeights,
    token_ids: &[&[u32]],
    seq_ids: &[SeqId],
    start_positions: &[usize],
    adapter: &mut PagedKVCacheAdapter,
    gdp_states: &mut [&mut NemoChonkRecurrentState],
    save_tape: bool,
) -> Result<NemoChonkBatchDecodeOutputs> {
    forward_decode_paged_batched_cached(
        weights,
        token_ids,
        seq_ids,
        start_positions,
        adapter,
        gdp_states,
        save_tape,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_decode_paged_batched_cached(
    weights: &NemoChonkWeights,
    token_ids: &[&[u32]],
    seq_ids: &[SeqId],
    start_positions: &[usize],
    adapter: &mut PagedKVCacheAdapter,
    gdp_states: &mut [&mut NemoChonkRecurrentState],
    save_tape: bool,
    block_table_cache: Option<&mut NemoChonkBlockTableCache>,
) -> Result<NemoChonkBatchDecodeOutputs> {
    let (b, k_steps, ids_arr) = flatten_host_token_batch(token_ids)?;
    let out = forward_decode_paged_batched_device_cached(
        weights,
        &ids_arr,
        b,
        k_steps,
        seq_ids,
        start_positions,
        adapter,
        gdp_states,
        save_tape,
        LmHeadMode::LogitsF32,
        block_table_cache,
    )?;
    Ok(NemoChonkBatchDecodeOutputs {
        hidden_h_final: out.hidden_h_final,
        logits_f32: out.head_output,
        gdp_tape: out.gdp_tape,
    })
}

/// Greedy-argmax variant of [`forward_decode_paged_batched`]: emits `[B, K]` Int32
/// argmax token IDs directly via 2-stage GPU `lm_head_argmax` with zero FP32 logits write.
#[allow(clippy::too_many_arguments)]
pub fn forward_decode_paged_batched_greedy(
    weights: &NemoChonkWeights,
    token_ids: &[&[u32]],
    seq_ids: &[SeqId],
    start_positions: &[usize],
    adapter: &mut PagedKVCacheAdapter,
    gdp_states: &mut [&mut NemoChonkRecurrentState],
    save_tape: bool,
) -> Result<NemoChonkBatchDecodeGreedyOutputs> {
    forward_decode_paged_batched_greedy_cached(
        weights,
        token_ids,
        seq_ids,
        start_positions,
        adapter,
        gdp_states,
        save_tape,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_decode_paged_batched_greedy_cached(
    weights: &NemoChonkWeights,
    token_ids: &[&[u32]],
    seq_ids: &[SeqId],
    start_positions: &[usize],
    adapter: &mut PagedKVCacheAdapter,
    gdp_states: &mut [&mut NemoChonkRecurrentState],
    save_tape: bool,
    block_table_cache: Option<&mut NemoChonkBlockTableCache>,
) -> Result<NemoChonkBatchDecodeGreedyOutputs> {
    let (b, k_steps, ids_arr) = flatten_host_token_batch(token_ids)?;
    let out = forward_decode_paged_batched_device_cached(
        weights,
        &ids_arr,
        b,
        k_steps,
        seq_ids,
        start_positions,
        adapter,
        gdp_states,
        save_tape,
        LmHeadMode::GreedyArgmax,
        block_table_cache,
    )?;
    Ok(NemoChonkBatchDecodeGreedyOutputs {
        hidden_h_final: out.hidden_h_final,
        token_ids_i32: out.head_output,
        gdp_tape: out.gdp_tape,
    })
}

/// Flat-cache prefill and decode forward pass (used for flat-vs-paged parity,
/// exclusive non-paged fallback, and single-sequence debugging).
///
/// Runs completely lazily on GPU with ZERO `eval()` bubbles.
pub fn forward_flat(
    weights: &NemoChonkWeights,
    input_ids: &[u32],
    inputs_embeds: Option<&MxArray>,
    cache: &mut NemoChonkFlatCache,
) -> Result<NemoChonkPrefillOutputs> {
    let config = &weights.config;
    let t_len = match inputs_embeds {
        Some(emb) => emb.shape_at(0)? as usize,
        None => input_ids.len(),
    };
    if t_len == 0 {
        return Err(Error::from_reason("forward_flat: empty input sequence"));
    }
    let t_i64 = t_len as i64;
    let start_pos = cache.offset;

    let mut r = init_wide_residual_streams(weights, input_ids, inputs_embeds)?;
    let n_h = config.gdp.num_householder as u32;
    let decay_lb = config.gdp.kernel_decay_lower_bound();
    let eps = config.norm_eps;
    let mut shared_topk: Vec<Option<MxArray>> = vec![None; config.num_dsa_layers()];

    let h_final = if weights.blocks.is_empty() {
        nc_kernels::wide_read_norm(&r, &weights.wide_readout_logit, &weights.norm_w, eps)?
    } else {
        let shared_anchor_mask = dsa_shared_anchor_mask(weights);
        let (mut x_attn, mut x_sc) = block_prologue_read(&r, &weights.blocks[0], eps)?;
        for (bi, block) in weights.blocks.iter().enumerate() {
            let u_attn = match &block.mixer {
                NemoChonkBlockMixer::Gdp(gdp) => {
                    let g_idx = block
                        .spec
                        .gdp_layer_idx
                        .ok_or_else(|| Error::from_reason("GDP block missing gdp_layer_idx"))?;
                    let (qkv_gate, decay_beta) =
                        project_gdp_prefill_qkv_gate_and_decay_beta(gdp, &x_attn)?;
                    let (conv_in, rec_in) = if start_pos == 0 {
                        (None, None)
                    } else {
                        (
                            Some(&cache.gdp.layers[g_idx].conv_state),
                            Some(&cache.gdp.layers[g_idx].rec_state),
                        )
                    };
                    let res = nc_kernels::gdp_prefill(
                        &qkv_gate,
                        &decay_beta,
                        &gdp.conv_w,
                        &gdp.a_log,
                        &gdp.dt_bias,
                        &gdp.o_norm_w,
                        conv_in,
                        rec_in,
                        n_h,
                        decay_lb,
                        eps,
                    )?;
                    cache.gdp.layers[g_idx].conv_state = res.conv_state_out;
                    cache.gdp.layers[g_idx].rec_state = res.rec_state_out;
                    nc_kernels::bf16_linear(&res.out, &gdp.wo, 0.0)?
                }
                NemoChonkBlockMixer::Dsa(dsa) => {
                    let d_idx = block
                        .spec
                        .dsa_layer_idx
                        .ok_or_else(|| Error::from_reason("DSA block missing dsa_layer_idx"))?;
                    let shared_topk_opt = if block.spec.dsa_mode == DsaMode::Full
                        && !dsa_layer_has_shared_consumers_cached(
                            weights,
                            shared_anchor_mask,
                            d_idx,
                        ) {
                        None
                    } else {
                        Some(&mut shared_topk[..])
                    };
                    forward_dsa_flat_layer(
                        &x_attn,
                        dsa,
                        &mut cache.dsa[d_idx],
                        block.spec.dsa_mode,
                        config.n_heads,
                        config.head_dim,
                        config.dsa.as_ref(),
                        shared_topk_opt,
                        d_idx,
                    )?
                }
            };
            let next_block = weights.blocks.get(bi + 1);
            let (r_next, x_next, sc_next) = block_epilogue_ffn_and_read_next(
                &r,
                &u_attn,
                x_sc.as_ref(),
                block,
                next_block,
                weights,
            )?;
            r = r_next;
            x_attn = x_next;
            x_sc = sc_next;
        }
        x_attn
    };

    cache.offset = start_pos + t_len;
    cache.gdp.seq_len = cache.offset;

    let d_i64 = config.dim as i64;
    let h_last = h_final.slice(&[t_i64 - 1, 0], &[t_i64, d_i64])?;
    let last_logits_f32 = compute_lm_logits(weights, &h_last)?;

    Ok(NemoChonkPrefillOutputs {
        hidden_h_final: h_final,
        last_logits_f32,
    })
}

// ============================================================================
// SSD-Tiered KV Forward Pass (Prefill & Decode)
// ============================================================================

/// Safe RAII-adopted MLX arrays for one DSA layer's hot KV + metadata planes.
struct AdoptedSsdKvLayer {
    k: MxArray,
    v: MxArray,
    k_scales: Option<MxArray>,
    v_scales: Option<MxArray>,
    bt: MxArray,
    res_bits: MxArray,
}

/// Safe RAII-adopted MLX arrays for one `DsaMode::Full` layer's linear indexer planes.
struct AdoptedSsdIndexLayer {
    index_k: MxArray,
    index_scales: Option<MxArray>,
}

/// Adopt cloned raw [`NemoChonkKvLayerHandles`] into safe [`MxArray`]s, deleting
/// any un-adopted handles on error so raw handles can never leak or double-free.
fn adopt_ssd_kv_handles(raw: NemoChonkKvLayerHandles) -> Result<AdoptedSsdKvLayer> {
    struct Guard(NemoChonkKvLayerHandles);
    impl Drop for Guard {
        fn drop(&mut self) {
            let rem = NemoChonkKvLayerHandles {
                k: std::mem::replace(&mut self.0.k, std::ptr::null_mut()),
                v: std::mem::replace(&mut self.0.v, std::ptr::null_mut()),
                k_scales: self.0.k_scales.take(),
                v_scales: self.0.v_scales.take(),
                bt: std::mem::replace(&mut self.0.bt, std::ptr::null_mut()),
                res_bits: std::mem::replace(&mut self.0.res_bits, std::ptr::null_mut()),
            };
            // SAFETY: Remaining non-null pointers are uniquely owned and un-adopted.
            unsafe { rem.delete_all() };
        }
    }
    let mut g = Guard(raw);
    let k = MxArray::from_handle(
        std::mem::replace(&mut g.0.k, std::ptr::null_mut()),
        "nemochonk::ssd_kv:k",
    )?;
    let v = MxArray::from_handle(
        std::mem::replace(&mut g.0.v, std::ptr::null_mut()),
        "nemochonk::ssd_kv:v",
    )?;
    let k_scales = match g.0.k_scales.take() {
        Some(ptr) => Some(MxArray::from_handle(ptr, "nemochonk::ssd_kv:k_scales")?),
        None => None,
    };
    let v_scales = match g.0.v_scales.take() {
        Some(ptr) => Some(MxArray::from_handle(ptr, "nemochonk::ssd_kv:v_scales")?),
        None => None,
    };
    let bt = MxArray::from_handle(
        std::mem::replace(&mut g.0.bt, std::ptr::null_mut()),
        "nemochonk::ssd_kv:bt",
    )?;
    let res_bits = MxArray::from_handle(
        std::mem::replace(&mut g.0.res_bits, std::ptr::null_mut()),
        "nemochonk::ssd_kv:res_bits",
    )?;
    Ok(AdoptedSsdKvLayer {
        k,
        v,
        k_scales,
        v_scales,
        bt,
        res_bits,
    })
}

/// Adopt cloned raw [`NemoChonkIndexLayerHandles`] into safe [`MxArray`]s with
/// zero-leak cleanup on error.
fn adopt_ssd_index_handles(raw: NemoChonkIndexLayerHandles) -> Result<AdoptedSsdIndexLayer> {
    struct Guard(NemoChonkIndexLayerHandles);
    impl Drop for Guard {
        fn drop(&mut self) {
            let rem = NemoChonkIndexLayerHandles {
                index_k: std::mem::replace(&mut self.0.index_k, std::ptr::null_mut()),
                index_scales: self.0.index_scales.take(),
            };
            // SAFETY: Remaining non-null pointers are uniquely owned and un-adopted.
            unsafe { rem.delete_all() };
        }
    }
    let mut g = Guard(raw);
    let index_k = MxArray::from_handle(
        std::mem::replace(&mut g.0.index_k, std::ptr::null_mut()),
        "nemochonk::ssd_kv:index_k",
    )?;
    let index_scales = match g.0.index_scales.take() {
        Some(ptr) => Some(MxArray::from_handle(ptr, "nemochonk::ssd_kv:index_scales")?),
        None => None,
    };
    Ok(AdoptedSsdIndexLayer {
        index_k,
        index_scales,
    })
}

/// Outputs of [`forward_ssd_kv_prefill_chunk`].
pub struct NemoChonkSsdPrefillChunkOutputs {
    /// Final readout hidden states for all chunk tokens: `[T, D]` BFloat16.
    pub hidden_h_final: MxArray,
    /// Optional last-token vocabulary logits `[1, vocab_size]` Float32.
    pub last_logits_f32: Option<MxArray>,
}

/// Outputs of [`forward_ssd_kv_decode_step`].
pub struct NemoChonkSsdDecodeOutputs {
    /// Vocabulary logits `[1, 1, vocab_size]` Float32.
    pub logits_f32: MxArray,
    /// Per-Full-anchor `(dsa_layer_idx, sel_next)` outputs for 1-step-ahead
    /// async `ReadWave` prefetching (empty when `ReadWave` was not active).
    pub wave_sel_next: Vec<(usize, MxArray)>,
}

/// Partition `[0..total_blocks)` into disjoint contiguous ranges `[p_start..p_end)`
/// of length `<= hot_slots`, ordered so the **LAST** partition covers the most recent
/// tail `[total_blocks - min(total_blocks, hot_slots) .. total_blocks)`.
///
/// Leaving the tail partition last ensures the most recent `hot_slots` blocks stay
/// hot in VRAM immediately after prefill finishes, ready for the next chunk or decode.
fn build_tail_aligned_kv_partitions(total_blocks: u32, hot_slots: u32) -> Vec<(u32, u32)> {
    if total_blocks == 0 || hot_slots == 0 {
        return Vec::new();
    }
    let mut parts = Vec::with_capacity(total_blocks.div_ceil(hot_slots) as usize);
    let mut end = total_blocks;
    while end > 0 {
        let start = end.saturating_sub(hot_slots);
        parts.push((start, end));
        end = start;
    }
    parts.reverse();
    parts
}

/// Shared SSD-KV DSA mixer step for [`forward_ssd_kv_prefill_chunk`]:
/// - Case A (Dense hot): `end_pos <= topk && !has_cold_layer` -> zero-sync dense MQA (`block_size = 8`).
/// - Case B (Sparse hot): `end_pos > topk && !has_cold_layer` -> zero-sync linear top-K + sparse MQA.
/// - Case C (Cold blocks on SSD): KV-Partitioned Online-Softmax Flash-SSD Prefill —
///   computes `sel_all [Q, topk]` ONCE on GPU (zero host readback!), flushes dirty
///   hot slots once, then iterates tail-aligned contiguous KV partitions `[p_start..p_end)`
///   of length `<= hot_slots`, running full-chunk sparse MQA with exact `(o_p, m_p, l_p)`
///   LSE statistics and merging online on GPU.
#[allow(clippy::too_many_arguments)]
fn forward_dsa_ssd_kv_prefill_layer(
    x_attn: &MxArray,
    dsa: &NemoChonkDsaWeights,
    dsa_layer_idx: usize,
    dsa_mode: DsaMode,
    config: &NemoChonkConfig,
    ssd_kv: &mut NemoChonkSsdKvPool,
    kv_slot_mapping: &[i32],
    idx_slot_arr: &MxArray,
    q_seq_ids: &MxArray,
    q_positions: &MxArray,
    end_pos: usize,
    shared_topk_cache: &mut [Option<MxArray>],
    cache_shared_topk: bool,
) -> Result<MxArray> {
    let q_count = x_attn.shape_at(0)?;
    let n_heads = config.n_heads as i64;
    let hd = config.head_dim as i64;
    let q_dim = n_heads * hd;

    let qkv = dsa.wqkv.forward(x_attn)?;
    let q = qkv
        .slice(&[0, 0], &[q_count, q_dim])?
        .reshape(&[q_count, n_heads, hd])?;
    let k = qkv.slice(&[0, q_dim], &[q_count, q_dim + hd])?;
    let v = qkv.slice(&[0, q_dim + hd], &[q_count, q_dim + 2 * hd])?;

    let dsa_cfg = config.dsa.as_ref();
    let idx_dim = dsa_cfg.map_or(128, |d| d.head_dim) as i64;
    let idx_heads = dsa_cfg.map_or(4, |d| d.n_heads) as i64;
    let idx_eps = dsa_cfg.map_or(1e-6_f32, |d| d.norm_eps);
    let fp8_indexer = dsa_cfg.is_some_and(|d| d.fp8_indexer);
    let topk = config.dsa_topk();

    let layer_has_cold = ssd_kv.has_cold_layer(dsa_layer_idx);
    let need_sparse = (end_pos > topk || layer_has_cold) && !matches!(dsa_mode, DsaMode::Off);
    let kv_layer = adopt_ssd_kv_handles(ssd_kv.kv_handles(dsa_layer_idx)?)?;
    let max_blocks_i64 = ssd_kv.plan().max_logical_blocks() as i64;
    let bt_2d = kv_layer.bt.reshape(&[1, max_blocks_i64])?;
    let kv_slot_arr = from_i32_cuda_pooled_guard(
        kv_slot_mapping,
        &[q_count],
        "nemochonk::ssd_kv_prefill_kv_slots",
    )?;

    let (stored, idx_weights_opt) = if matches!(dsa_mode, DsaMode::Full) {
        let idx_w = dsa.indexer.as_ref().ok_or_else(|| {
            Error::from_reason(format!(
                "SSD-KV DSA layer {dsa_layer_idx} has DsaMode::Full but no indexer weights"
            ))
        })?;
        let (k_idx, w_proj_opt) = if q_count >= 25 && !need_sparse {
            let wk = idx_w.wk_wproj.slice_axis(0, 0, idx_dim)?;
            let k_raw = nc_kernels::bf16_linear(x_attn, &wk, 0.0)?;
            let k_normed = fast_layer_norm(&k_raw, &idx_w.k_norm_w, &idx_w.k_norm_b, idx_eps)?;
            (k_normed, None)
        } else {
            let (k_raw, w_proj) =
                nc_kernels::bf16_linear_split2(x_attn, &idx_w.wk_wproj, idx_dim as usize)?;
            let k_normed = fast_layer_norm(&k_raw, &idx_w.k_norm_w, &idx_w.k_norm_b, idx_eps)?;
            (k_normed, Some(w_proj))
        };
        let raw_idx = ssd_kv.index_handles(dsa_layer_idx)?.ok_or_else(|| {
            Error::from_reason(format!(
                "SSD-KV DSA Full layer {dsa_layer_idx} missing linear indexer planes"
            ))
        })?;
        let idx_layer = adopt_ssd_index_handles(raw_idx)?;
        let stored = nc_kernels::dsa_kv_index_store_decoupled_cuda(
            &k,
            &v,
            Some(&k_idx),
            &kv_slot_arr,
            Some(idx_slot_arr),
            &kv_layer.k,
            &kv_layer.v,
            kv_layer.k_scales.as_ref(),
            kv_layer.v_scales.as_ref(),
            Some(&idx_layer.index_k),
            idx_layer.index_scales.as_ref(),
            fp8_indexer,
        )?;
        (stored, w_proj_opt)
    } else {
        let stored = nc_kernels::dsa_kv_index_store_decoupled_cuda(
            &k,
            &v,
            None,
            &kv_slot_arr,
            None,
            &kv_layer.k,
            &kv_layer.v,
            kv_layer.k_scales.as_ref(),
            kv_layer.v_scales.as_ref(),
            None,
            None,
            fp8_indexer,
        )?;
        (stored, None)
    };

    let sm_scale = config.attention_scale();
    let max_seq_hint = Some(end_pos as u32);

    // Case A (Dense hot): zero syncs!
    if !need_sparse {
        let attn = nc_kernels::dsa_paged_mqa(
            &q,
            &stored.key_cache,
            &stored.value_cache,
            stored.k_scales.as_ref(),
            stored.v_scales.as_ref(),
            &bt_2d,
            q_seq_ids,
            q_positions,
            None,
            sm_scale,
            max_seq_hint,
        )?;
        let attn_flat = attn.reshape(&[q_count, q_dim])?;
        return dsa.wo.forward(&attn_flat);
    }

    let compute_full_sel = || -> Result<MxArray> {
        let idx_w = dsa.indexer.as_ref().ok_or_else(|| {
            Error::from_reason(format!(
                "SSD-KV DSA Full layer {dsa_layer_idx} missing indexer weights"
            ))
        })?;
        let idx_weights = idx_weights_opt.as_ref().ok_or_else(|| {
            Error::from_reason("SSD-KV DSA Full layer missing indexer weights projection")
        })?;
        let stored_ic = stored.index_cache.as_ref().ok_or_else(|| {
            Error::from_reason("SSD-KV DSA Full layer missing stored index_cache")
        })?;
        let q_in = fast_layer_norm(
            x_attn,
            &idx_w.q_input_norm_w,
            &idx_w.q_input_norm_b,
            idx_eps,
        )?;
        let q_idx = idx_w
            .wq_b
            .forward(&q_in)?
            .reshape(&[q_count, idx_heads, idx_dim])?;
        let idx_scale = dsa_cfg.map_or_else(
            || ((idx_dim * idx_heads) as f32).sqrt().recip(),
            DsaConfig::indexer_weight_scale,
        );
        nc_kernels::dsa_indexer_topk_linear_cuda(
            &q_idx,
            idx_weights,
            stored_ic,
            stored.index_scales.as_ref(),
            q_positions,
            topk as u32,
            idx_scale,
            fp8_indexer,
            max_seq_hint,
        )
    };

    // Case B (Sparse hot): zero syncs!
    if !layer_has_cold {
        let sel_all = match dsa_mode {
            DsaMode::Full => {
                let tk = compute_full_sel()?;
                if cache_shared_topk {
                    shared_topk_cache[dsa_layer_idx] = Some(tk.clone());
                }
                tk
            }
            DsaMode::Shared { anchor_dsa_idx } => shared_topk_cache
                .get(anchor_dsa_idx)
                .and_then(|opt| opt.as_ref())
                .cloned()
                .ok_or_else(|| {
                    Error::from_reason(format!(
                        "SSD-KV DSA layer {dsa_layer_idx} missing anchor {anchor_dsa_idx} topk"
                    ))
                })?,
            DsaMode::Off => unreachable!("DsaMode::Off handled in dense branch"),
        };
        let attn = nc_kernels::dsa_paged_mqa(
            &q,
            &stored.key_cache,
            &stored.value_cache,
            stored.k_scales.as_ref(),
            stored.v_scales.as_ref(),
            &bt_2d,
            q_seq_ids,
            q_positions,
            Some(&sel_all),
            sm_scale,
            max_seq_hint,
        )?;
        let attn_flat = attn.reshape(&[q_count, q_dim])?;
        return dsa.wo.forward(&attn_flat);
    }

    // Case C (Cold blocks on SSD — KV-Partitioned Online-Softmax Flash-SSD Prefill!):
    // Compute `sel_all [Q, topk]` ONCE on GPU (zero host readback!), materialize
    // `stored.key_cache` (and `sel_all`) so the chunk's KV writes are committed
    // before flushing dirty slots and streaming contiguous KV partitions.
    let sel_all = match dsa_mode {
        DsaMode::Full => {
            let tk = compute_full_sel()?;
            if cache_shared_topk {
                shared_topk_cache[dsa_layer_idx] = Some(tk.clone());
            }
            MxArray::eval_arrays_with_context(
                &[&tk, &stored.key_cache],
                "nemochonk::ssd_kv_prefill_cold_topk",
            )?;
            tk
        }
        DsaMode::Shared { anchor_dsa_idx } => {
            let tk = shared_topk_cache
                .get(anchor_dsa_idx)
                .and_then(|opt| opt.as_ref())
                .cloned()
                .ok_or_else(|| {
                    Error::from_reason(format!(
                        "SSD-KV DSA cold layer {dsa_layer_idx} missing anchor {anchor_dsa_idx} topk"
                    ))
                })?;
            if tk.is_available() {
                MxArray::eval_arrays_with_context(
                    &[&stored.key_cache],
                    "nemochonk::ssd_kv_prefill_cold_shared_store",
                )?;
            } else {
                MxArray::eval_arrays_with_context(
                    &[&tk, &stored.key_cache],
                    "nemochonk::ssd_kv_prefill_cold_shared_topk",
                )?;
            }
            tk
        }
        DsaMode::Off => unreachable!("DsaMode::Off handled in dense branch"),
    };

    // Step 0: Flush all dirty hot slots of this layer ONCE to WriteBehind (in-flight RAM
    // buffer guarantees 100% RAW consistency for ReadPool), so every partition load below
    // performs clean overwrites with zero dirty evictions.
    ssd_kv.flush_dirty_layer_to_swap(dsa_layer_idx)?;

    let total_blocks = end_pos.div_ceil(NEMOCHONK_SSD_KV_PAGE_TOKENS) as u32;
    let hot_slots = ssd_kv.plan().hot_slots_per_layer;
    let partitions = build_tail_aligned_kv_partitions(total_blocks, hot_slots);

    let mut acc: Option<(MxArray, MxArray, MxArray)> = None;
    let mut merge_consts: Option<(MxArray, MxArray, MxArray)> = None;

    for (p_start, p_end) in partitions {
        ssd_kv.load_contiguous_partition_for_layer(dsa_layer_idx, p_start, p_end)?;

        let (o_p, m_p, l_p) = nc_kernels::dsa_paged_mqa_prefill_sparse_lse_cuda(
            &q,
            &kv_layer.k,
            &kv_layer.v,
            kv_layer.k_scales.as_ref(),
            kv_layer.v_scales.as_ref(),
            &bt_2d,
            q_seq_ids,
            q_positions,
            &sel_all,
            sm_scale,
            max_seq_hint,
        )?;

        let (o_acc, m_acc, l_acc) = match acc.take() {
            None => (o_p, m_p, l_p),
            Some((prev_o, prev_m, prev_l)) => {
                let (zero_f32, one_f32, neg_inf_f32) = match merge_consts.as_ref() {
                    Some(c) => c,
                    None => {
                        let z = MxArray::scalar_float_like(0.0, &l_p)?;
                        let o = MxArray::scalar_float_like(1.0, &l_p)?;
                        let n = MxArray::scalar_float_like(f64::NEG_INFINITY, &l_p)?;
                        merge_consts.insert((z, o, n))
                    }
                };
                let valid_acc = prev_l.greater(zero_f32)?;
                let valid_p = l_p.greater(zero_f32)?;
                let any_valid = valid_acc.logical_or(&valid_p)?;

                let m_acc_eff = valid_acc.where_(&prev_m, neg_inf_f32)?;
                let m_p_eff = valid_p.where_(&m_p, neg_inf_f32)?;
                let m_new = m_acc_eff.maximum(&m_p_eff)?;
                // Substitute 0.0 when both partitions had 0 valid keys so (-inf) - (-inf) never yields NaN.
                let m_ref = any_valid.where_(&m_new, zero_f32)?;

                let w_acc =
                    valid_acc.where_(&prev_l.mul(&m_acc_eff.sub(&m_ref)?.exp()?)?, zero_f32)?;
                let w_p = valid_p.where_(&l_p.mul(&m_p_eff.sub(&m_ref)?.exp()?)?, zero_f32)?;

                let l_new = w_acc.add(&w_p)?;
                let valid_new = l_new.greater(zero_f32)?;
                let l_safe = valid_new.where_(&l_new, one_f32)?;
                let inv_l = valid_new.where_(&l_safe.reciprocal()?, zero_f32)?;

                let alpha_acc = w_acc.mul(&inv_l)?.expand_dims(-1)?;
                let alpha_p = w_p.mul(&inv_l)?.expand_dims(-1)?;
                let o_new = prev_o.mul(&alpha_acc)?.add(&o_p.mul(&alpha_p)?)?;
                (o_new, m_new, l_new)
            }
        };

        // CRITICAL WAR SAFETY: materialize this partition's GPU reads and merge
        // BEFORE the next partition overwrites hot KV slots in `planes`.
        MxArray::eval_arrays_with_context(
            &[&o_acc, &m_acc, &l_acc],
            "nemochonk::ssd_kv_prefill_kv_part",
        )?;
        ssd_kv.add_prefill_sub_tiles(1);
        acc = Some((o_acc, m_acc, l_acc));
    }

    let (o_final, _, _) =
        acc.ok_or_else(|| Error::from_reason("SSD-KV prefill: empty KV partition schedule"))?;
    let attn = o_final.astype(DType::BFloat16)?;
    let attn_flat = attn.reshape(&[q_count, q_dim])?;
    dsa.wo.forward(&attn_flat)
}

/// SSD-KV prefill forward pass for one chunk `tokens` at logical `[start_pos..start_pos + T)`.
///
/// - Calls `ssd_kv.prepare_write_tokens(start_pos, tokens.len(), None)` once upfront.
/// - Uses the exact same Wide Residual + GDP + MoE/Dense FFN math as paged prefill.
/// - Records `tokens` onto `ssd_kv` on completion.
pub(crate) fn forward_ssd_kv_prefill_chunk(
    weights: &NemoChonkWeights,
    ssd_kv: &mut NemoChonkSsdKvPool,
    gdp_state: &mut NemoChonkRecurrentState,
    tokens: &[u32],
    start_pos: usize,
    return_last_logits: bool,
) -> Result<NemoChonkSsdPrefillChunkOutputs> {
    let config = &weights.config;
    let t_len = tokens.len();
    if t_len == 0 {
        return Err(Error::from_reason(
            "forward_ssd_kv_prefill_chunk: empty token chunk",
        ));
    }
    let t_i64 = t_len as i64;
    let end_pos = start_pos + t_len;

    let (kv_slot_maps, idx_slots) = ssd_kv.prepare_write_tokens(start_pos, t_len, None)?;
    let idx_slot_arr =
        from_i32_cuda_pooled_guard(&idx_slots, &[t_i64], "nemochonk::ssd_kv_prefill_idx_slots")?;
    let q_seq_ids = MxArray::zeros(&[t_i64], Some(DType::Int32))?;
    let q_pos_vec: Vec<i32> = (start_pos..end_pos).map(|p| p as i32).collect();
    let q_positions =
        from_i32_cuda_pooled_guard(&q_pos_vec, &[t_i64], "nemochonk::ssd_kv_prefill_qpos")?;

    let mut r = init_wide_residual_streams(weights, tokens, None)?;
    let n_h = config.gdp.num_householder as u32;
    let decay_lb = config.gdp.kernel_decay_lower_bound();
    let eps = config.norm_eps;
    let mut shared_topk: Vec<Option<MxArray>> = vec![None; config.num_dsa_layers()];

    let h_final = if weights.blocks.is_empty() {
        nc_kernels::wide_read_norm(&r, &weights.wide_readout_logit, &weights.norm_w, eps)?
    } else {
        let shared_anchor_mask = dsa_shared_anchor_mask(weights);
        let (mut x_attn, mut x_sc) = block_prologue_read(&r, &weights.blocks[0], eps)?;
        for (bi, block) in weights.blocks.iter().enumerate() {
            let u_attn = match &block.mixer {
                NemoChonkBlockMixer::Gdp(gdp) => {
                    let g_idx = block
                        .spec
                        .gdp_layer_idx
                        .ok_or_else(|| Error::from_reason("GDP block missing gdp_layer_idx"))?;
                    let (qkv_gate, decay_beta) =
                        project_gdp_prefill_qkv_gate_and_decay_beta(gdp, &x_attn)?;
                    let (conv_in, rec_in) = if start_pos == 0 {
                        (None, None)
                    } else {
                        (
                            Some(&gdp_state.layers[g_idx].conv_state),
                            Some(&gdp_state.layers[g_idx].rec_state),
                        )
                    };
                    let res = nc_kernels::gdp_prefill(
                        &qkv_gate,
                        &decay_beta,
                        &gdp.conv_w,
                        &gdp.a_log,
                        &gdp.dt_bias,
                        &gdp.o_norm_w,
                        conv_in,
                        rec_in,
                        n_h,
                        decay_lb,
                        eps,
                    )?;
                    gdp_state.layers[g_idx].conv_state = res.conv_state_out;
                    gdp_state.layers[g_idx].rec_state = res.rec_state_out;
                    nc_kernels::bf16_linear(&res.out, &gdp.wo, 0.0)?
                }
                NemoChonkBlockMixer::Dsa(dsa) => {
                    let d_idx = block
                        .spec
                        .dsa_layer_idx
                        .ok_or_else(|| Error::from_reason("DSA block missing dsa_layer_idx"))?;
                    let cache_shared_topk =
                        dsa_layer_has_shared_consumers_cached(weights, shared_anchor_mask, d_idx);
                    forward_dsa_ssd_kv_prefill_layer(
                        &x_attn,
                        dsa,
                        d_idx,
                        block.spec.dsa_mode,
                        config,
                        ssd_kv,
                        &kv_slot_maps[d_idx],
                        &idx_slot_arr,
                        &q_seq_ids,
                        &q_positions,
                        end_pos,
                        &mut shared_topk,
                        cache_shared_topk,
                    )?
                }
            };
            let next_block = weights.blocks.get(bi + 1);
            let (r_next, x_next, sc_next) = block_epilogue_ffn_and_read_next(
                &r,
                &u_attn,
                x_sc.as_ref(),
                block,
                next_block,
                weights,
            )?;
            r = r_next;
            x_attn = x_next;
            x_sc = sc_next;
        }
        x_attn
    };

    gdp_state.seq_len = end_pos;
    let last_logits_f32 = if return_last_logits {
        let d_i64 = config.dim as i64;
        let h_last = h_final.slice(&[t_i64 - 1, 0], &[t_i64, d_i64])?;
        Some(compute_lm_logits(weights, &h_last)?)
    } else {
        None
    };
    ssd_kv.record_tokens(tokens)?;

    Ok(NemoChonkSsdPrefillChunkOutputs {
        hidden_h_final: h_final,
        last_logits_f32,
    })
}

/// SSD-KV single-token autoregressive decode step (`Q = 1`) at logical position `pos`:
/// - Completes any background `ReadWave` from step `t - 1` and patches hot KV + metadata.
/// - Prepares the write slot for `pos` across all DSA layers in one batched op.
/// - Uses 1-step-ahead dual top-K (`dsa_indexer_dual_topk_linear_cuda`) with ZERO mid-pass
///   GPU syncs when `use_read_wave`, exact anchor-group fault-in on step 0 (or when prefetch
///   is disabled), or zero-sync hot dense/sparse MQA when no blocks are cold.
/// - Leaves CUDA Graphs active (no `CudaGraphsGuard::disable_for_prefill`).
pub(crate) fn forward_ssd_kv_decode_step(
    weights: &NemoChonkWeights,
    ssd_kv: &mut NemoChonkSsdKvPool,
    gdp_state: &mut NemoChonkRecurrentState,
    token: u32,
    pos: usize,
    decode_step: u64,
) -> Result<NemoChonkSsdDecodeOutputs> {
    let config = &weights.config;
    let end_pos = pos + 1;
    let topk = config.dsa_topk();

    ssd_kv.complete_pending_wave_and_patch(false)?;
    let (kv_slot_maps, idx_slots) = ssd_kv.prepare_write_tokens(pos, 1, None)?;

    let idx_slot_arr = MxArray::from_int32(&idx_slots, &[1])?;
    let q_seq_ids = MxArray::zeros(&[1], Some(DType::Int32))?;
    let q_positions = MxArray::from_int32(&[pos as i32], &[1])?;

    let has_cold_any = ssd_kv.has_cold_any();
    let use_read_wave =
        has_cold_any && ssd_kv.prefetch_enabled() && decode_step > 0 && end_pos > topk;
    let use_exact_cold = has_cold_any && !use_read_wave && end_pos > topk;

    let mut r = init_wide_residual_streams(weights, &[token], None)?;
    let n_h = config.gdp.num_householder as u32;
    let decay_lb = config.gdp.kernel_decay_lower_bound();
    let eps = config.norm_eps;
    let n_heads = config.n_heads as i64;
    let hd = config.head_dim as i64;
    let q_dim = n_heads * hd;
    let sm_scale = config.attention_scale();
    let dsa_cfg = config.dsa.as_ref();
    let idx_dim = dsa_cfg.map_or(128, |d| d.head_dim) as i64;
    let idx_heads = dsa_cfg.map_or(4, |d| d.n_heads) as i64;
    let idx_eps = dsa_cfg.map_or(1e-6_f32, |d| d.norm_eps);
    let fp8_indexer = dsa_cfg.is_some_and(|d| d.fp8_indexer);
    let idx_scale = dsa_cfg.map_or_else(
        || ((idx_dim * idx_heads) as f32).sqrt().recip(),
        DsaConfig::indexer_weight_scale,
    );
    let max_blocks_i64 = ssd_kv.plan().max_logical_blocks() as i64;
    let cur_write_block = (pos / NEMOCHONK_SSD_KV_PAGE_TOKENS) as u32;

    let mut shared_topk: Vec<Option<MxArray>> = vec![None; config.num_dsa_layers()];
    let mut wave_sel_next: Vec<(usize, MxArray)> = Vec::new();

    let h_final = if weights.blocks.is_empty() {
        nc_kernels::wide_read_norm(&r, &weights.wide_readout_logit, &weights.norm_w, eps)?
    } else {
        let shared_anchor_mask = dsa_shared_anchor_mask(weights);
        let (mut x_attn, mut x_sc) = block_prologue_read(&r, &weights.blocks[0], eps)?;
        for (bi, block) in weights.blocks.iter().enumerate() {
            let u_attn = match &block.mixer {
                NemoChonkBlockMixer::Gdp(gdp) => {
                    let g_idx = block
                        .spec
                        .gdp_layer_idx
                        .ok_or_else(|| Error::from_reason("GDP block missing gdp_layer_idx"))?;
                    let (qkv_gate_2d, decay_beta_2d) =
                        gdp.project_qkv_gate_and_decay_beta(&x_attn)?;
                    let (conv_in, rec_in) = if pos == 0 {
                        (None, None)
                    } else {
                        (
                            Some(&gdp_state.layers[g_idx].conv_state),
                            Some(&gdp_state.layers[g_idx].rec_state),
                        )
                    };
                    let res = nc_kernels::gdp_prefill(
                        &qkv_gate_2d,
                        &decay_beta_2d,
                        &gdp.conv_w,
                        &gdp.a_log,
                        &gdp.dt_bias,
                        &gdp.o_norm_w,
                        conv_in,
                        rec_in,
                        n_h,
                        decay_lb,
                        eps,
                    )?;
                    gdp_state.layers[g_idx].conv_state = res.conv_state_out;
                    gdp_state.layers[g_idx].rec_state = res.rec_state_out;
                    nc_kernels::bf16_linear(&res.out, &gdp.wo, 0.0)?
                }
                NemoChonkBlockMixer::Dsa(dsa) => {
                    let d_idx = block
                        .spec
                        .dsa_layer_idx
                        .ok_or_else(|| Error::from_reason("DSA block missing dsa_layer_idx"))?;
                    let dsa_mode = block.spec.dsa_mode;
                    let cache_shared_topk =
                        dsa_layer_has_shared_consumers_cached(weights, shared_anchor_mask, d_idx);

                    let qkv = dsa.wqkv.forward(&x_attn)?;
                    let q = qkv
                        .slice(&[0, 0], &[1, q_dim])?
                        .reshape(&[1, n_heads, hd])?;
                    let k = qkv.slice(&[0, q_dim], &[1, q_dim + hd])?;
                    let v = qkv.slice(&[0, q_dim + hd], &[1, q_dim + 2 * hd])?;

                    let kv_layer = adopt_ssd_kv_handles(ssd_kv.kv_handles(d_idx)?)?;
                    let bt_2d = kv_layer.bt.reshape(&[1, max_blocks_i64])?;
                    let kv_slot_arr = MxArray::from_int32(&kv_slot_maps[d_idx], &[1])?;

                    let (stored, idx_weights_opt) = if matches!(dsa_mode, DsaMode::Full) {
                        let idx_w = dsa.indexer.as_ref().ok_or_else(|| {
                            Error::from_reason(format!(
                                "SSD-KV decode DSA Full layer {d_idx} missing indexer weights"
                            ))
                        })?;
                        let (k_raw, w_proj) = nc_kernels::bf16_linear_split2(
                            &x_attn,
                            &idx_w.wk_wproj,
                            idx_dim as usize,
                        )?;
                        let k_idx =
                            fast_layer_norm(&k_raw, &idx_w.k_norm_w, &idx_w.k_norm_b, idx_eps)?;
                        let raw_idx = ssd_kv.index_handles(d_idx)?.ok_or_else(|| {
                            Error::from_reason(format!(
                                "SSD-KV decode DSA Full layer {d_idx} missing linear indexer planes"
                            ))
                        })?;
                        let idx_layer = adopt_ssd_index_handles(raw_idx)?;
                        let stored = nc_kernels::dsa_kv_index_store_decoupled_cuda(
                            &k,
                            &v,
                            Some(&k_idx),
                            &kv_slot_arr,
                            Some(&idx_slot_arr),
                            &kv_layer.k,
                            &kv_layer.v,
                            kv_layer.k_scales.as_ref(),
                            kv_layer.v_scales.as_ref(),
                            Some(&idx_layer.index_k),
                            idx_layer.index_scales.as_ref(),
                            fp8_indexer,
                        )?;
                        (stored, Some(w_proj))
                    } else {
                        let stored = nc_kernels::dsa_kv_index_store_decoupled_cuda(
                            &k,
                            &v,
                            None,
                            &kv_slot_arr,
                            None,
                            &kv_layer.k,
                            &kv_layer.v,
                            kv_layer.k_scales.as_ref(),
                            kv_layer.v_scales.as_ref(),
                            None,
                            None,
                            fp8_indexer,
                        )?;
                        (stored, None)
                    };

                    let layer_has_cold = ssd_kv.has_cold_layer(d_idx);
                    let dense_hot =
                        (end_pos <= topk && !layer_has_cold) || matches!(dsa_mode, DsaMode::Off);
                    let attn = if dense_hot {
                        nc_kernels::dsa_paged_mqa(
                            &q,
                            &stored.key_cache,
                            &stored.value_cache,
                            stored.k_scales.as_ref(),
                            stored.v_scales.as_ref(),
                            &bt_2d,
                            &q_seq_ids,
                            &q_positions,
                            None,
                            sm_scale,
                            Some(end_pos as u32),
                        )?
                    } else if use_read_wave {
                        let sel_res = match dsa_mode {
                            DsaMode::Full => {
                                let idx_w = dsa.indexer.as_ref().ok_or_else(|| {
                                    Error::from_reason(format!(
                                        "SSD-KV decode DSA Full layer {d_idx} missing indexer weights"
                                    ))
                                })?;
                                let idx_weights = idx_weights_opt.as_ref().ok_or_else(|| {
                                    Error::from_reason(
                                        "SSD-KV decode DSA Full layer missing idx_weights",
                                    )
                                })?;
                                let stored_ic = stored.index_cache.as_ref().ok_or_else(|| {
                                    Error::from_reason(
                                        "SSD-KV decode DSA Full layer missing index_cache",
                                    )
                                })?;
                                let q_in = fast_layer_norm(
                                    &x_attn,
                                    &idx_w.q_input_norm_w,
                                    &idx_w.q_input_norm_b,
                                    idx_eps,
                                )?;
                                let q_idx = idx_w
                                    .wq_b
                                    .forward(&q_in)?
                                    .reshape(&[1, idx_heads, idx_dim])?;
                                let dual = nc_kernels::dsa_indexer_dual_topk_linear_cuda(
                                    &q_idx,
                                    idx_weights,
                                    stored_ic,
                                    stored.index_scales.as_ref(),
                                    &q_positions,
                                    &kv_layer.res_bits,
                                    NEMOCHONK_SSD_KV_PAGE_TOKENS as u32,
                                    end_pos as u32,
                                    topk as u32,
                                    idx_scale,
                                    fp8_indexer,
                                    ssd_kv.effective_residency_bonus(d_idx),
                                )?;
                                if cache_shared_topk {
                                    shared_topk[d_idx] = Some(dual.sel_res.clone());
                                }
                                wave_sel_next.push((d_idx, dual.sel_next));
                                dual.sel_res
                            }
                            DsaMode::Shared { anchor_dsa_idx } => shared_topk
                                .get(anchor_dsa_idx)
                                .and_then(|opt| opt.as_ref())
                                .cloned()
                                .ok_or_else(|| {
                                    Error::from_reason(format!(
                                        "SSD-KV decode layer {d_idx} missing anchor {anchor_dsa_idx} sel_res"
                                    ))
                                })?,
                            DsaMode::Off => unreachable!("DsaMode::Off handled in dense branch"),
                        };
                        nc_kernels::dsa_paged_mqa(
                            &q,
                            &stored.key_cache,
                            &stored.value_cache,
                            stored.k_scales.as_ref(),
                            stored.v_scales.as_ref(),
                            &bt_2d,
                            &q_seq_ids,
                            &q_positions,
                            Some(&sel_res),
                            sm_scale,
                            Some(end_pos as u32),
                        )?
                    } else if use_exact_cold || layer_has_cold {
                        let (sel_all, use_direct_planes) = match dsa_mode {
                            DsaMode::Full => {
                                let idx_w = dsa.indexer.as_ref().ok_or_else(|| {
                                    Error::from_reason(format!(
                                        "SSD-KV decode DSA Full layer {d_idx} missing indexer weights"
                                    ))
                                })?;
                                let idx_weights = idx_weights_opt.as_ref().ok_or_else(|| {
                                    Error::from_reason(
                                        "SSD-KV decode DSA Full layer missing idx_weights",
                                    )
                                })?;
                                let stored_ic = stored.index_cache.as_ref().ok_or_else(|| {
                                    Error::from_reason(
                                        "SSD-KV decode DSA Full layer missing index_cache",
                                    )
                                })?;
                                let q_in = fast_layer_norm(
                                    &x_attn,
                                    &idx_w.q_input_norm_w,
                                    &idx_w.q_input_norm_b,
                                    idx_eps,
                                )?;
                                let q_idx = idx_w
                                    .wq_b
                                    .forward(&q_in)?
                                    .reshape(&[1, idx_heads, idx_dim])?;
                                let sel_all = nc_kernels::dsa_indexer_topk_linear_cuda(
                                    &q_idx,
                                    idx_weights,
                                    stored_ic,
                                    stored.index_scales.as_ref(),
                                    &q_positions,
                                    topk as u32,
                                    idx_scale,
                                    fp8_indexer,
                                    Some(end_pos as u32),
                                )?;
                                MxArray::eval_arrays_with_context(
                                    &[&sel_all, &stored.key_cache],
                                    "nemochonk::ssd_kv_decode_exact_topk",
                                )?;
                                let ids = sel_all.to_int32()?.to_vec();
                                ssd_kv.ensure_anchor_group_tokens_resident_exact(
                                    d_idx,
                                    &ids,
                                    &[cur_write_block],
                                )?;
                                if cache_shared_topk {
                                    shared_topk[d_idx] = Some(sel_all.clone());
                                }
                                (sel_all, true)
                            }
                            DsaMode::Shared { anchor_dsa_idx } => {
                                let sel = shared_topk
                                    .get(anchor_dsa_idx)
                                    .and_then(|opt| opt.as_ref())
                                    .cloned()
                                    .ok_or_else(|| {
                                        Error::from_reason(format!(
                                            "SSD-KV decode exact layer {d_idx} missing anchor {anchor_dsa_idx} topk"
                                        ))
                                    })?;
                                (sel, false)
                            }
                            DsaMode::Off => unreachable!("DsaMode::Off handled in dense branch"),
                        };
                        let (k_ref, v_ref, ks_ref, vs_ref) = if use_direct_planes {
                            (
                                &kv_layer.k,
                                &kv_layer.v,
                                kv_layer.k_scales.as_ref(),
                                kv_layer.v_scales.as_ref(),
                            )
                        } else {
                            (
                                &stored.key_cache,
                                &stored.value_cache,
                                stored.k_scales.as_ref(),
                                stored.v_scales.as_ref(),
                            )
                        };
                        nc_kernels::dsa_paged_mqa(
                            &q,
                            k_ref,
                            v_ref,
                            ks_ref,
                            vs_ref,
                            &bt_2d,
                            &q_seq_ids,
                            &q_positions,
                            Some(&sel_all),
                            sm_scale,
                            Some(end_pos as u32),
                        )?
                    } else {
                        // Sparse, all-hot: zero syncs!
                        let sel_all = match dsa_mode {
                            DsaMode::Full => {
                                let idx_w = dsa.indexer.as_ref().ok_or_else(|| {
                                    Error::from_reason(format!(
                                        "SSD-KV decode DSA Full layer {d_idx} missing indexer weights"
                                    ))
                                })?;
                                let idx_weights = idx_weights_opt.as_ref().ok_or_else(|| {
                                    Error::from_reason(
                                        "SSD-KV decode DSA Full layer missing idx_weights",
                                    )
                                })?;
                                let stored_ic = stored.index_cache.as_ref().ok_or_else(|| {
                                    Error::from_reason(
                                        "SSD-KV decode DSA Full layer missing index_cache",
                                    )
                                })?;
                                let q_in = fast_layer_norm(
                                    &x_attn,
                                    &idx_w.q_input_norm_w,
                                    &idx_w.q_input_norm_b,
                                    idx_eps,
                                )?;
                                let q_idx = idx_w
                                    .wq_b
                                    .forward(&q_in)?
                                    .reshape(&[1, idx_heads, idx_dim])?;
                                let tk = nc_kernels::dsa_indexer_topk_linear_cuda(
                                    &q_idx,
                                    idx_weights,
                                    stored_ic,
                                    stored.index_scales.as_ref(),
                                    &q_positions,
                                    topk as u32,
                                    idx_scale,
                                    fp8_indexer,
                                    Some(end_pos as u32),
                                )?;
                                if cache_shared_topk {
                                    shared_topk[d_idx] = Some(tk.clone());
                                }
                                tk
                            }
                            DsaMode::Shared { anchor_dsa_idx } => shared_topk
                                .get(anchor_dsa_idx)
                                .and_then(|opt| opt.as_ref())
                                .cloned()
                                .ok_or_else(|| {
                                    Error::from_reason(format!(
                                        "SSD-KV decode hot layer {d_idx} missing anchor {anchor_dsa_idx} topk"
                                    ))
                                })?,
                            DsaMode::Off => unreachable!("DsaMode::Off handled in dense branch"),
                        };
                        nc_kernels::dsa_paged_mqa(
                            &q,
                            &stored.key_cache,
                            &stored.value_cache,
                            stored.k_scales.as_ref(),
                            stored.v_scales.as_ref(),
                            &bt_2d,
                            &q_seq_ids,
                            &q_positions,
                            Some(&sel_all),
                            sm_scale,
                            Some(end_pos as u32),
                        )?
                    };

                    let attn_flat = attn.reshape(&[1, q_dim])?;
                    dsa.wo.forward(&attn_flat)?
                }
            };
            let next_block = weights.blocks.get(bi + 1);
            let (r_next, x_next, sc_next) = block_epilogue_ffn_and_read_next(
                &r,
                &u_attn,
                x_sc.as_ref(),
                block,
                next_block,
                weights,
            )?;
            r = r_next;
            x_attn = x_next;
            x_sc = sc_next;
        }
        x_attn
    };

    gdp_state.seq_len = end_pos;
    let vocab_i64 = config.vocab_size as i64;
    let logits_f32 = compute_lm_logits(weights, &h_final)?.reshape(&[1, 1, vocab_i64])?;
    ssd_kv.record_tokens(&[token])?;

    Ok(NemoChonkSsdDecodeOutputs {
        logits_f32,
        wave_sel_next,
    })
}

/// Test-only wrapper exposing [`forward_ssd_kv_prefill_chunk`] to integration tests.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn forward_ssd_kv_prefill_chunk_for_test(
    weights: &NemoChonkWeights,
    ssd_kv: &mut NemoChonkSsdKvPool,
    gdp_state: &mut NemoChonkRecurrentState,
    tokens: &[u32],
    start_pos: usize,
    return_last_logits: bool,
) -> Result<NemoChonkSsdPrefillChunkOutputs> {
    forward_ssd_kv_prefill_chunk(
        weights,
        ssd_kv,
        gdp_state,
        tokens,
        start_pos,
        return_last_logits,
    )
}

/// Test-only wrapper exposing [`forward_ssd_kv_decode_step`] to integration tests.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn forward_ssd_kv_decode_step_for_test(
    weights: &NemoChonkWeights,
    ssd_kv: &mut NemoChonkSsdKvPool,
    gdp_state: &mut NemoChonkRecurrentState,
    token: u32,
    pos: usize,
    decode_step: u64,
) -> Result<NemoChonkSsdDecodeOutputs> {
    forward_ssd_kv_decode_step(weights, ssd_kv, gdp_state, token, pos, decode_step)
}

#[cfg(test)]
mod tests {
    use super::{NemoChonkBlockTableCache, bucket_block_table_width};

    #[test]
    fn block_table_width_buckets_into_coarse_cuda_graph_stable_increments() {
        assert_eq!(bucket_block_table_width(0), 64);
        assert_eq!(bucket_block_table_width(1), 64);
        assert_eq!(bucket_block_table_width(32), 64);
        assert_eq!(bucket_block_table_width(64), 64);
        assert_eq!(bucket_block_table_width(65), 128);
        assert_eq!(bucket_block_table_width(128), 128);
        assert_eq!(bucket_block_table_width(129), 256);
        assert_eq!(bucket_block_table_width(256), 256);
        assert_eq!(bucket_block_table_width(257), 512);
        assert_eq!(bucket_block_table_width(512), 512);
        assert_eq!(bucket_block_table_width(513), 768);
        assert_eq!(bucket_block_table_width(1024), 1024);
        assert_eq!(bucket_block_table_width(1025), 1280);
        assert_eq!(NemoChonkBlockTableCache::MAX_ENTRIES, 8);
    }
}
