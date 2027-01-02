//! Recurrent GDP state, flat DSA KV/index cache, speculative GDP rollback tape,
//! binary codec helpers for `PrefixDisk`, and paged KV adapter factory for NemoChonk.

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::sync::{Arc, Mutex};

use mlx_paged_attn::metal::MetalDtype;
use mlx_paged_attn::{BlockAllocator, CacheRecency, LayerKVPool, PageLayout, PagedAttentionConfig};
use napi::{Error, Result};

use crate::array::{DType, MxArray};
use crate::disk_tier::binary_codec::{DTYPE_BF16, DTYPE_F32, Reader, Writer};
use crate::disk_tier::prefix_disk::DecodeOutcome;
use crate::kernels::nemochonk as nc_kernels;
use crate::transformer::KvFormat;
use crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter;

use super::config::NemoChonkConfig;

const RECURRENT_MAGIC: u32 = 0x4E43_5253; // "NCRS"
const RECURRENT_VERSION: u32 = 1;

#[cfg(any(test, feature = "test-hooks"))]
mod decode_fault {
    use std::cell::RefCell;

    thread_local! {
        static DECODE_ALLOC_FAULT: RefCell<Option<String>> = const { RefCell::new(None) };
    }

    pub(super) fn current_fault() -> Option<String> {
        DECODE_ALLOC_FAULT.with(|slot| slot.borrow().clone())
    }

    /// Thread-local RAII fault injector forcing Phase 2 (MLX array allocation)
    /// of [`super::NemoChonkRecurrentState::try_decode_binary`] to return
    /// [`crate::disk_tier::prefix_disk::DecodeOutcome::Materialize`] while
    /// armed. Phase 1 host metadata validation still runs first so genuinely
    /// corrupt payloads continue returning `DecodeOutcome::Corrupt`.
    pub struct NemoChonkDecodeAllocFaultGuard {
        prev: Option<String>,
    }

    impl NemoChonkDecodeAllocFaultGuard {
        pub fn arm(reason: impl Into<String>) -> Self {
            let prev = DECODE_ALLOC_FAULT.with(|slot| slot.borrow_mut().replace(reason.into()));
            Self { prev }
        }
    }

    impl Drop for NemoChonkDecodeAllocFaultGuard {
        fn drop(&mut self) {
            DECODE_ALLOC_FAULT.with(|slot| *slot.borrow_mut() = self.prev.take());
        }
    }
}

#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub use decode_fault::NemoChonkDecodeAllocFaultGuard;

/// Per-layer recurrent state for one Gated DeltaProduct (GDP) mixer.
#[derive(Clone)]
pub struct NemoChonkGdpLayerState {
    /// Householder linear-attention state: `[H, d_v, d_k]` Float32.
    pub rec_state: MxArray,
    /// Trailing 3-step depthwise conv1d window: `[3, C_conv]` BFloat16.
    pub conv_state: MxArray,
}

impl NemoChonkGdpLayerState {
    pub fn zeros(config: &NemoChonkConfig) -> Result<Self> {
        let h = config.gdp.n_qk_heads as i64;
        let dv = config.gdp.v_head_dim as i64;
        let dk = config.gdp.qk_head_dim as i64;
        let c_conv = config.gdp.conv_channels() as i64;
        Ok(Self {
            rec_state: MxArray::zeros(&[h, dv, dk], Some(DType::Float32))?,
            conv_state: MxArray::zeros(&[3, c_conv], Some(DType::BFloat16))?,
        })
    }
}

/// Complete recurrent GDP state across all GDP layers of one sequence.
#[derive(Clone)]
pub struct NemoChonkRecurrentState {
    /// Length `config.num_gdp_layers()` (32 for NemoChonk Nano).
    pub layers: Vec<NemoChonkGdpLayerState>,
    /// Number of tokens processed into this recurrent state.
    pub seq_len: usize,
}

impl NemoChonkRecurrentState {
    /// Allocate zero-initialized recurrent state for a fresh sequence.
    pub fn zeros(config: &NemoChonkConfig) -> Result<Self> {
        let n_gdp = config.num_gdp_layers();
        let mut layers = Vec::with_capacity(n_gdp);
        for _ in 0..n_gdp {
            layers.push(NemoChonkGdpLayerState::zeros(config)?);
        }
        Ok(Self { layers, seq_len: 0 })
    }

    /// Exact device byte footprint of one sequence's recurrent GDP state.
    pub fn byte_size(config: &NemoChonkConfig) -> usize {
        let n_gdp = config.num_gdp_layers();
        let rec_bytes = config.gdp.n_qk_heads * config.gdp.v_head_dim * config.gdp.qk_head_dim * 4;
        let conv_bytes = 3 * config.gdp.conv_channels() * 2;
        n_gdp * (rec_bytes + conv_bytes)
    }

    /// Clone all array handles (MLX arrays are immutable value handles).
    pub fn clone_detached(&self) -> Self {
        Self {
            layers: self.layers.clone(),
            seq_len: self.seq_len,
        }
    }

    /// Collect all per-layer GDP recurrent and conv state arrays for evaluation.
    pub fn collect_arrays_for_eval<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        for layer in &self.layers {
            out.push(&layer.rec_state);
            out.push(&layer.conv_state);
        }
    }

    /// Stack `B` per-lane recurrent states into batched per-layer tensors:
    /// - `conv_batched[l]`: `[B, 3, C_conv]` BFloat16
    /// - `rec_batched[l]`: `[B, H, d_v, d_k]` Float32
    ///
    /// Pure lazy graph ops (zero `eval()` / CPU sync).
    pub fn stack_batch(states: &[&Self]) -> Result<(Vec<MxArray>, Vec<MxArray>)> {
        if states.is_empty() {
            return Err(Error::from_reason(
                "NemoChonkRecurrentState::stack_batch: empty batch",
            ));
        }
        let n_layers = states[0].layers.len();
        for (lane, st) in states.iter().enumerate() {
            if st.layers.len() != n_layers {
                return Err(Error::from_reason(format!(
                    "NemoChonkRecurrentState::stack_batch: lane {lane} has {} layers, expected {n_layers}",
                    st.layers.len()
                )));
            }
        }

        let mut conv_batched = Vec::with_capacity(n_layers);
        let mut rec_batched = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            if states.len() == 1 {
                conv_batched.push(states[0].layers[l].conv_state.expand_dims(0)?);
                rec_batched.push(states[0].layers[l].rec_state.expand_dims(0)?);
            } else {
                let mut conv_slices = Vec::with_capacity(states.len());
                let mut rec_slices = Vec::with_capacity(states.len());
                for st in states {
                    conv_slices.push(st.layers[l].conv_state.expand_dims(0)?);
                    rec_slices.push(st.layers[l].rec_state.expand_dims(0)?);
                }
                let conv_refs: Vec<&MxArray> = conv_slices.iter().collect();
                let rec_refs: Vec<&MxArray> = rec_slices.iter().collect();
                conv_batched.push(MxArray::concatenate_many(conv_refs, Some(0))?);
                rec_batched.push(MxArray::concatenate_many(rec_refs, Some(0))?);
            }
        }
        Ok((conv_batched, rec_batched))
    }

    /// Scatter batched per-layer output states (`[B, 3, C_conv]`, `[B, H, d_v, d_k]`)
    /// back into `B` individual lane states (zero `eval()` / CPU sync).
    pub fn scatter_batch(
        states: &mut [&mut Self],
        conv_batched: &[MxArray],
        rec_batched: &[MxArray],
        new_seq_lens: &[usize],
    ) -> Result<()> {
        let b = states.len();
        if b == 0 {
            return Ok(());
        }
        if new_seq_lens.len() != b {
            return Err(Error::from_reason(format!(
                "NemoChonkRecurrentState::scatter_batch: new_seq_lens len {} != batch {b}",
                new_seq_lens.len()
            )));
        }
        let n_layers = states[0].layers.len();
        if conv_batched.len() != n_layers || rec_batched.len() != n_layers {
            return Err(Error::from_reason(format!(
                "NemoChonkRecurrentState::scatter_batch: layer count mismatch ({}/{} vs {n_layers})",
                conv_batched.len(),
                rec_batched.len()
            )));
        }

        if b == 1 {
            let st = &mut states[0];
            for l in 0..n_layers {
                st.layers[l].conv_state = conv_batched[l].squeeze(Some(&[0]))?;
                st.layers[l].rec_state = rec_batched[l].squeeze(Some(&[0]))?;
            }
            st.seq_len = new_seq_lens[0];
            return Ok(());
        }

        for l in 0..n_layers {
            let cs = conv_batched[l].shape()?;
            let rs = rec_batched[l].shape()?;
            let c_conv = cs[2];
            let h = rs[1];
            let dv = rs[2];
            let dk = rs[3];
            for (lane, st) in states.iter_mut().enumerate() {
                let li = lane as i64;
                // Detach each lane into compact standalone storage via `deep_copy`
                // so retaining one lane (e.g. parked boundary state) never pins
                // the entire `[B, ...]` batched buffer.
                st.layers[l].conv_state = conv_batched[l]
                    .slice(&[li, 0, 0], &[li + 1, 3, c_conv])?
                    .squeeze(Some(&[0]))?
                    .deep_copy()?;
                st.layers[l].rec_state = rec_batched[l]
                    .slice(&[li, 0, 0, 0], &[li + 1, h, dv, dk])?
                    .squeeze(Some(&[0]))?
                    .deep_copy()?;
            }
        }
        for (st, &sl) in states.iter_mut().zip(new_seq_lens.iter()) {
            st.seq_len = sl;
        }
        Ok(())
    }

    /// Encode this recurrent GDP state into a compact binary payload for `PrefixDisk`.
    pub fn encode_binary(&self) -> Result<Vec<u8>> {
        let mut w = Writer(Vec::new());
        w.u32(RECURRENT_MAGIC);
        w.u32(RECURRENT_VERSION);
        w.u64(self.seq_len as u64);
        w.u32(self.layers.len() as u32);
        let mut refs: Vec<Option<&MxArray>> = Vec::with_capacity(self.layers.len() * 2);
        for layer in &self.layers {
            refs.push(Some(&layer.rec_state));
            refs.push(Some(&layer.conv_state));
        }
        let ok = w.arrays(&refs, true)?;
        if !ok {
            return Err(Error::from_reason(
                "NemoChonkRecurrentState::encode_binary: unsupported array dtype",
            ));
        }
        Ok(w.into_inner())
    }

    /// Two-phase binary decoder distinguishing confirmed payload corruption
    /// ([`DecodeOutcome::Corrupt`]) from transient MLX materialization failures
    /// ([`DecodeOutcome::Materialize`]).
    ///
    /// Phase 1 validates magic, version, `seq_len` (and `expected_seq_len` when
    /// provided), layer count, array descriptors, exact dtypes, exact shapes,
    /// exact byte lengths, and zero trailing bytes purely on the host with zero
    /// MLX calls.
    ///
    /// Phase 2 materializes the validated raw slices into [`MxArray`]s via
    /// fallible constructors so allocation failures return
    /// [`DecodeOutcome::Materialize`] and preserve the valid SSD object.
    pub fn try_decode_binary(
        bytes: &[u8],
        config: &NemoChonkConfig,
        expected_seq_len: Option<usize>,
    ) -> DecodeOutcome<Self> {
        // Phase 1: Pure host validation (zero MLX calls).
        let mut r = Reader::new(bytes);
        if r.u32() != Some(RECURRENT_MAGIC) || r.u32() != Some(RECURRENT_VERSION) {
            return DecodeOutcome::Corrupt;
        }
        let Some(seq_len) = r.usize() else {
            return DecodeOutcome::Corrupt;
        };
        if expected_seq_len.is_some_and(|want| seq_len != want) {
            return DecodeOutcome::Corrupt;
        }
        let Some(n_layers) = r.u32().map(|n| n as usize) else {
            return DecodeOutcome::Corrupt;
        };
        let expected_layers = config.num_gdp_layers();
        if n_layers != expected_layers {
            return DecodeOutcome::Corrupt;
        }
        let Some(expected_arrays) = n_layers.checked_mul(2) else {
            return DecodeOutcome::Corrupt;
        };
        let Some(raw_arrays) = r.raw_arrays(expected_arrays, true) else {
            return DecodeOutcome::Corrupt;
        };
        if !r.at_end() {
            return DecodeOutcome::Corrupt;
        }

        let expected_rec = [
            config.gdp.n_qk_heads as i64,
            config.gdp.v_head_dim as i64,
            config.gdp.qk_head_dim as i64,
        ];
        let expected_conv = [3i64, config.gdp.conv_channels() as i64];

        let mut pairs = Vec::with_capacity(n_layers);
        let mut iter = raw_arrays.into_iter();
        for _ in 0..n_layers {
            let (Some(Some(rec_raw)), Some(Some(conv_raw))) = (iter.next(), iter.next()) else {
                return DecodeOutcome::Corrupt;
            };
            if rec_raw.code != DTYPE_F32 || rec_raw.shape.as_slice() != expected_rec {
                return DecodeOutcome::Corrupt;
            }
            if conv_raw.code != DTYPE_BF16 || conv_raw.shape.as_slice() != expected_conv {
                return DecodeOutcome::Corrupt;
            }
            pairs.push((rec_raw, conv_raw));
        }

        // Phase 2: Fallible MLX array materialization.
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(reason) = decode_fault::current_fault() {
            return DecodeOutcome::Materialize(Error::from_reason(reason));
        }

        let mut layers = Vec::with_capacity(n_layers);
        for (rec_raw, conv_raw) in pairs {
            let rec_state = match rec_raw.to_mx_array() {
                Ok(arr) => arr,
                Err(err) => return DecodeOutcome::Materialize(err),
            };
            let conv_state = match conv_raw.to_mx_array() {
                Ok(arr) => arr,
                Err(err) => return DecodeOutcome::Materialize(err),
            };
            layers.push(NemoChonkGdpLayerState {
                rec_state,
                conv_state,
            });
        }
        DecodeOutcome::Ok(Self { layers, seq_len })
    }

    /// Decode a binary payload written by [`Self::encode_binary`], validating
    /// magic, version, layer count, and exact shapes/dtypes against `config`.
    pub fn decode_binary(bytes: &[u8], config: &NemoChonkConfig) -> Result<Self> {
        match Self::try_decode_binary(bytes, config, None) {
            DecodeOutcome::Ok(state) => Ok(state),
            DecodeOutcome::Corrupt => Err(Error::from_reason(
                "NemoChonkRecurrentState: corrupt or invalid binary payload",
            )),
            DecodeOutcome::Materialize(err) => Err(err),
        }
    }
}

/// Per-layer compact deferred-fold GDP tape captured during multi-step speculative
/// verification (`K > 1, save_tape = true`), ~16x smaller than a full `[B, K, H, 64, 128]`
/// FP32 state tape and bit-exact with AR decode.
///
/// Stores direct O(1) per-lane handle clones (`rec_states_in`, `conv_states_in`) so verify
/// and batched replay commit require zero `stack_batch` / `scatter_batch` / `deep_copy` copies.
pub struct NemoChonkGdpDeferredLayerTape {
    /// Pre-verify per-lane standalone recurrent states (`len == B`): each `[H, d_v, d_k]` Float32.
    pub rec_states_in: Vec<MxArray>,
    /// Pre-verify per-lane standalone conv states (`len == B`): each `[3, C_conv]` BFloat16.
    pub conv_states_in: Vec<MxArray>,
    /// Per-step normalized Householder keys: `[B, K, H, n_H, 128]` Float32.
    pub k_hat_tape: MxArray,
    /// Per-step Householder values: `[B, K, H, n_H, 64]` Float32.
    pub v_tape: MxArray,
    /// Per-step decay + Householder betas: `[B, K, H, 1 + n_H]` Float32.
    pub g_beta_tape: MxArray,
    /// Per-step projected QKV+gate inputs: `[B, K, C_all]` BFloat16 (replaces redundant
    /// `[B, K, 3, C_conv]` conv-state tape; trailing 3-step conv window is reconstructed
    /// directly from `conv_states_in` + `qkv_gate[:, 0..keep, 0..C_conv]` on commit).
    pub qkv_gate: MxArray,
}

/// Deferred-fold GDP tape captured during batched multi-step speculative verification
/// (`K > 1, save_tape = true`) so lanes can commit cleanly to `keep_steps` (`0..=K`)
/// in a single batched Metal dispatch per GDP layer via `gdp_replay_commit_lanes`
/// (emitting standalone compact `[H, d_v, d_k]` F32 and `[3, C_conv]` BF16 states
/// with zero `stack_batch` and zero `deep_copy()`!).
pub struct NemoChonkGdpDeferredTape {
    /// One deferred tape per GDP layer.
    pub layers: Vec<NemoChonkGdpDeferredLayerTape>,
}

impl NemoChonkGdpDeferredTape {
    /// Batched commit of one or more distinct lanes sharing this deferred tape.
    ///
    /// Each entry in `requests` is `(lane_idx, keep_steps, new_seq_len)`.
    /// - All `keep_steps == 0`: O(1) handle clone of pre-verify standalone states (0 GPU dispatches).
    /// - Single request: 1-lane `gdp_replay_commit_lanes` (1 dispatch/layer for both `rec` & `conv`).
    /// - Multi-lane (`>= 2` requests): ONE `gdp_replay_commit_lanes` dispatch per GDP layer across
    ///   all `B` lanes (`B <= 4` = 1 dispatch/layer, chunked by 4 for `B > 4`), zero `deep_copy()`.
    ///
    /// Returns one standalone compact [`NemoChonkRecurrentState`] per entry in `requests` order.
    /// Pure lazy GPU ops, zero `eval()`.
    pub fn commit_lanes_batch(
        &self,
        requests: &[(usize, usize, usize)],
    ) -> Result<Vec<NemoChonkRecurrentState>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let n_layers = self.layers.len();
        if n_layers == 0 {
            return Ok(requests
                .iter()
                .map(|&(_, _, new_seq_len)| NemoChonkRecurrentState {
                    layers: Vec::new(),
                    seq_len: new_seq_len,
                })
                .collect());
        }

        // Validate every layer and every request upfront before launching any GPU ops.
        let b_dim = self.layers[0].rec_states_in.len();
        if b_dim == 0 {
            return Err(Error::from_reason(
                "NemoChonkGdpDeferredTape::commit_lanes_batch: empty tape batch B=0",
            ));
        }
        let mut seen_lane = vec![false; b_dim];
        let mut req_keep_u32 = Vec::with_capacity(requests.len());
        for &(lane, keep_steps, _) in requests {
            if lane >= b_dim {
                return Err(Error::from_reason(format!(
                    "NemoChonkGdpDeferredTape::commit_lanes_batch: lane={lane} out of bounds for B={b_dim}"
                )));
            }
            if seen_lane[lane] {
                return Err(Error::from_reason(format!(
                    "NemoChonkGdpDeferredTape::commit_lanes_batch: duplicate lane={lane}"
                )));
            }
            seen_lane[lane] = true;
            let keep_u32 = u32::try_from(keep_steps).map_err(|_| {
                Error::from_reason("NemoChonkGdpDeferredTape: keep_steps overflows u32")
            })?;
            req_keep_u32.push(keep_u32);
        }
        for (l, layer_tape) in self.layers.iter().enumerate() {
            if layer_tape.rec_states_in.len() != b_dim || layer_tape.conv_states_in.len() != b_dim {
                return Err(Error::from_reason(format!(
                    "NemoChonkGdpDeferredTape::commit_lanes_batch: layer {l} state counts \
                     rec={} conv={} != B={b_dim}",
                    layer_tape.rec_states_in.len(),
                    layer_tape.conv_states_in.len()
                )));
            }
            let ks = layer_tape.k_hat_tape.shape()?;
            if ks.len() < 2 || ks[0] as usize != b_dim {
                return Err(Error::from_reason(format!(
                    "NemoChonkGdpDeferredTape::commit_lanes_batch: layer {l} k_hat_tape shape {:?} \
                     does not match [B={b_dim}, K, ...]",
                    ks.as_ref()
                )));
            }
            let k_max = ks[1] as usize;
            let qs = layer_tape.qkv_gate.shape()?;
            if qs.len() != 3 || qs[0] as usize != b_dim || qs[1] as usize != k_max {
                return Err(Error::from_reason(format!(
                    "NemoChonkGdpDeferredTape::commit_lanes_batch: layer {l} qkv_gate shape {:?} \
                     does not match [B={b_dim}, K={k_max}, C_all]",
                    qs.as_ref()
                )));
            }
            for &(lane, keep_steps, _) in requests {
                if keep_steps > k_max {
                    return Err(Error::from_reason(format!(
                        "NemoChonkGdpDeferredTape::commit_lanes_batch: (lane={lane}, keep_steps={keep_steps}) \
                         out of bounds for B={b_dim}, K={k_max} at GDP layer {l}"
                    )));
                }
            }
        }

        let mut per_req_layers: Vec<Vec<NemoChonkGdpLayerState>> = (0..requests.len())
            .map(|_| Vec::with_capacity(n_layers))
            .collect();

        if requests.iter().all(|&(_, keep, _)| keep == 0) {
            for layer_tape in &self.layers {
                for (req_idx, &(lane, _, _)) in requests.iter().enumerate() {
                    per_req_layers[req_idx].push(NemoChonkGdpLayerState {
                        rec_state: layer_tape.rec_states_in[lane].clone(),
                        conv_state: layer_tape.conv_states_in[lane].clone(),
                    });
                }
            }
        } else if requests.len() == 1 {
            let lane = requests[0].0;
            let keep_u32 = req_keep_u32[0];
            let li = lane as i64;
            for layer_tape in &self.layers {
                let committed = if b_dim == 1 {
                    nc_kernels::gdp_replay_commit_lanes(
                        &[&layer_tape.rec_states_in[0]],
                        &[&layer_tape.conv_states_in[0]],
                        &layer_tape.k_hat_tape,
                        &layer_tape.v_tape,
                        &layer_tape.g_beta_tape,
                        &layer_tape.qkv_gate,
                        &[keep_u32],
                    )?
                } else {
                    let kt_1 = layer_tape.k_hat_tape.slice_axis(0, li, li + 1)?;
                    let vt_1 = layer_tape.v_tape.slice_axis(0, li, li + 1)?;
                    let gbt_1 = layer_tape.g_beta_tape.slice_axis(0, li, li + 1)?;
                    let qkv_1 = layer_tape.qkv_gate.slice_axis(0, li, li + 1)?;
                    nc_kernels::gdp_replay_commit_lanes(
                        &[&layer_tape.rec_states_in[lane]],
                        &[&layer_tape.conv_states_in[lane]],
                        &kt_1,
                        &vt_1,
                        &gbt_1,
                        &qkv_1,
                        &[keep_u32],
                    )?
                };
                let rec_state = committed.rec_states_out.into_iter().next().ok_or_else(|| {
                    Error::from_reason("NemoChonkGdpDeferredTape: missing single-lane rec output")
                })?;
                let conv_state = committed
                    .conv_states_out
                    .into_iter()
                    .next()
                    .ok_or_else(|| {
                        Error::from_reason(
                            "NemoChonkGdpDeferredTape: missing single-lane conv output",
                        )
                    })?;
                per_req_layers[0].push(NemoChonkGdpLayerState {
                    rec_state,
                    conv_state,
                });
            }
        } else {
            let mut keep_all = vec![0u32; b_dim];
            for (&(lane, _, _), &keep_u32) in requests.iter().zip(req_keep_u32.iter()) {
                keep_all[lane] = keep_u32;
            }
            for layer_tape in &self.layers {
                let rec_refs: Vec<&MxArray> = layer_tape.rec_states_in.iter().collect();
                let conv_refs: Vec<&MxArray> = layer_tape.conv_states_in.iter().collect();
                let committed = nc_kernels::gdp_replay_commit_lanes(
                    &rec_refs,
                    &conv_refs,
                    &layer_tape.k_hat_tape,
                    &layer_tape.v_tape,
                    &layer_tape.g_beta_tape,
                    &layer_tape.qkv_gate,
                    &keep_all,
                )?;
                let mut rec_slots: Vec<Option<MxArray>> =
                    committed.rec_states_out.into_iter().map(Some).collect();
                let mut conv_slots: Vec<Option<MxArray>> =
                    committed.conv_states_out.into_iter().map(Some).collect();
                for (req_idx, &(lane, _, _)) in requests.iter().enumerate() {
                    let rec_state = rec_slots[lane].take().ok_or_else(|| {
                        Error::from_reason(format!(
                            "NemoChonkGdpDeferredTape: missing rec output for lane {lane}"
                        ))
                    })?;
                    let conv_state = conv_slots[lane].take().ok_or_else(|| {
                        Error::from_reason(format!(
                            "NemoChonkGdpDeferredTape: missing conv output for lane {lane}"
                        ))
                    })?;
                    per_req_layers[req_idx].push(NemoChonkGdpLayerState {
                        rec_state,
                        conv_state,
                    });
                }
            }
        }

        Ok(per_req_layers
            .into_iter()
            .zip(requests.iter())
            .map(|(layers, &(_, _, new_seq_len))| NemoChonkRecurrentState {
                layers,
                seq_len: new_seq_len,
            })
            .collect())
    }

    /// Commit `lane`'s GDP state by replaying `0..keep_steps` (`keep_steps in 0..=K`)
    /// from pre-verify `rec_states_in[lane]` using the compact deferred tape.
    ///
    /// Produces standalone compact `[H, d_v, d_k]` F32 `rec_state` and `[3, C_conv]` BF16
    /// `conv_state` directly via `gdp_replay_commit_lanes` (zero `deep_copy()`). Pure lazy GPU ops,
    /// zero `eval()`.
    pub fn commit_lane_step(
        &self,
        lane: usize,
        keep_steps: usize,
        dst: &mut NemoChonkRecurrentState,
        new_seq_len: usize,
    ) -> Result<()> {
        if self.layers.len() != dst.layers.len() {
            return Err(Error::from_reason(format!(
                "NemoChonkGdpDeferredTape::commit_lane_step: tape layer count {} != state {}",
                self.layers.len(),
                dst.layers.len()
            )));
        }
        let committed = self
            .commit_lanes_batch(&[(lane, keep_steps, new_seq_len)])?
            .into_iter()
            .next()
            .ok_or_else(|| {
                Error::from_reason("NemoChonkGdpDeferredTape::commit_lane_step: empty commit")
            })?;
        *dst = committed;
        Ok(())
    }
}

/// Step granularity (in tokens) for growing preallocated flat DSA KV/index slabs.
pub const FLAT_DSA_CACHE_STEP: usize = 256;

/// Maximum per-growth token overshoot for preallocated flat DSA KV/index slabs
/// so long sequences (`>= 8K`) grow in bounded 4096-token increments instead of
/// doubling `32768 -> 65536`.
pub(crate) const FLAT_DSA_MAX_GROWTH_STEP: usize = 4096;

/// Compute the next slab capacity (multiple of [`FLAT_DSA_CACHE_STEP`])
/// for a flat DSA cache growing from `cur_cap` to hold at least `needed` rows.
///
/// Doubles `cur_cap` up to a maximum per-growth overshoot of
/// [`FLAT_DSA_MAX_GROWTH_STEP`] tokens (floored at `needed`) and rounds up to
/// `FLAT_DSA_CACHE_STEP`, yielding `256 -> 512 -> 1024 -> 2048 -> 4096 -> 8192
/// -> 12288 -> 16384 -> ... -> 32768 -> 36864`.
#[inline]
pub fn next_flat_dsa_slab_capacity(cur_cap: usize, needed: usize) -> usize {
    if needed <= cur_cap {
        return cur_cap;
    }
    let step_target = if cur_cap == 0 {
        needed
    } else {
        let doubled = cur_cap.saturating_mul(2);
        let capped = doubled.min(cur_cap.saturating_add(FLAT_DSA_MAX_GROWTH_STEP));
        capped.max(needed)
    };
    step_target.next_multiple_of(FLAT_DSA_CACHE_STEP)
}

/// Ensure a step-grown `[cap, dim]` slab has at least `cap` rows (preserving
/// rows `[0..start)` when growing) without writing rows `[start..end)` yet.
fn ensure_slab_capacity(
    slot: &mut Option<MxArray>,
    start: usize,
    cap: usize,
    src: &MxArray,
) -> Result<()> {
    let dim = src.shape_at(1)?;
    let dtype = src.dtype()?;
    let need_grow = match slot.as_ref() {
        Some(existing) => (existing.shape_at(0)? as usize) < cap,
        None => true,
    };
    if need_grow {
        let fresh = MxArray::zeros(&[(cap - start) as i64, dim], Some(dtype))?;
        let grown = match slot.as_ref() {
            Some(old) if start > 0 => {
                MxArray::concatenate(&old.slice_axis(0, 0, start as i64)?, &fresh, 0)?
            }
            _ => fresh,
        };
        *slot = Some(grown);
    }
    Ok(())
}

/// Write `src [n, dim]` into rows `[start..end)` of an already-grown `[cap, dim]` slab
/// in place without mutating any sibling `MxArray` handle sharing the prior descriptor.
///
/// Uses `crate::kernels::kv::store_rows_2d` on GPU (CUDA / Metal) so appending to
/// the unused `[start..end)` tail NEVER triggers MLX's `is_donatable()` COW full-slab
/// copy even when a transient rollback clone holds a ref to the committed `[0..start)`
/// prefix (e.g. `commit_scheduled_verify_wave` holding `lane.mtp_state` at `base_len = start`
/// while advancing `scratch_mtp_state` into `[start..end)`). Falls back to
/// `slice_assign_axis_inplace` on CPU or unsupported geometries.
fn write_rows_into_grown_slab(
    slot: &mut Option<MxArray>,
    start: usize,
    end: usize,
    src: &MxArray,
) -> Result<()> {
    let dim = src.shape_at(1)?;
    let buf = slot
        .as_mut()
        .ok_or_else(|| Error::from_reason("NemoChonkFlatDsaLayerCache: slab missing after grow"))?;
    if let Ok(offset) = i32::try_from(start)
        && let Some(updated) = crate::kernels::kv::store_rows_2d(buf, src, offset)?
    {
        *buf = updated;
        return Ok(());
    }
    let buf_rows = buf.shape_at(0)?;
    // Fresh C++ `mlx::core::array` descriptor so `slice_assign_axis_inplace` never
    // mutates a cloned sibling's `Arc<MxHandle>`.
    let mut owned = buf.reshape(&[buf_rows, dim])?;
    owned.slice_assign_axis_inplace(0, start as i64, end as i64, src)?;
    *buf = owned;
    Ok(())
}

/// Flat (non-paged) per-layer KV + indexer-key cache for one DSA layer (or MTP layer).
///
/// Uses a step-256 preallocated slab with in-place `slice_assign_axis_inplace` for O(1)
/// amortized appends and O(1) truncation/rollback. Speculative snapshots created via
/// [`Self::clone_snapshot`] borrow the committed base slab read-only and stage draft
/// tokens (`<= 3`) in a tiny delta overlay so drafting never copies or mutates the
/// committed `[N, 256]` base buffer.
#[derive(Clone, Default)]
pub struct NemoChonkFlatDsaLayerCache {
    /// Preallocated `[base_cap, head_dim]` BFloat16 slab (rows `0..base_len` valid).
    base_keys: Option<MxArray>,
    /// Preallocated `[base_cap, head_dim]` BFloat16 slab.
    base_values: Option<MxArray>,
    /// Optional preallocated `[base_cap, index_dim]` BFloat16 or FP8 E4M3FN UInt8 slab.
    base_index_keys: Option<MxArray>,
    /// Optional preallocated `[base_cap, 1]` UE8M0 UInt8 scale slab when `use_fp8_index` is true.
    base_index_scales: Option<MxArray>,
    base_len: usize,
    base_cap: usize,
    /// Optional pre-sized capacity hint (rounded up to [`FLAT_DSA_CACHE_STEP`])
    /// applied on the next slab growth so cold prefills allocate once upfront.
    reserved_cap: usize,
    /// When `true`, indexer keys are stored natively as FP8 E4M3FN (`UInt8`) + UE8M0 (`UInt8`).
    use_fp8_index: bool,
    /// When `true`, `base_*` is immutable (read-only snapshot) and appends land in `overlay_*`.
    is_overlay: bool,
    overlay_keys: Option<MxArray>,
    overlay_values: Option<MxArray>,
    overlay_index_keys: Option<MxArray>,
    overlay_index_scales: Option<MxArray>,
    overlay_len: usize,
}

impl NemoChonkFlatDsaLayerCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn new_with_index_mode(use_fp8_index: bool) -> Self {
        Self {
            use_fp8_index,
            ..Self::default()
        }
    }

    #[inline]
    pub fn uses_fp8_index(&self) -> bool {
        self.use_fp8_index
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.base_len + self.overlay_len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn base_len(&self) -> usize {
        self.base_len
    }

    #[inline]
    pub fn overlay_len(&self) -> usize {
        self.overlay_len
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.base_cap
    }

    /// Record a minimum target slab capacity (rounded up to [`FLAT_DSA_CACHE_STEP`])
    /// to apply on the next slab allocation/growth (e.g. cold prefill upfront sizing).
    #[inline]
    pub fn reserve_capacity(&mut self, target_tokens: usize) {
        if target_tokens > 0 {
            self.reserved_cap = self
                .reserved_cap
                .max(target_tokens.next_multiple_of(FLAT_DSA_CACHE_STEP));
        }
    }

    #[inline]
    pub fn is_overlay(&self) -> bool {
        self.is_overlay
    }

    /// Active committed base `(keys, values)` slices `[base_len, head_dim]` (zero-copy view).
    pub fn active_base_kv(&self) -> Result<Option<(MxArray, MxArray)>> {
        if self.base_len == 0 {
            return Ok(None);
        }
        let k = self.base_keys.as_ref().ok_or_else(|| {
            Error::from_reason("NemoChonkFlatDsaLayerCache: missing base_keys while base_len > 0")
        })?;
        let v = self.base_values.as_ref().ok_or_else(|| {
            Error::from_reason("NemoChonkFlatDsaLayerCache: missing base_values while base_len > 0")
        })?;
        let bl = self.base_len as i64;
        Ok(Some((k.slice_axis(0, 0, bl)?, v.slice_axis(0, 0, bl)?)))
    }

    /// Active committed base index keys `[base_len, index_dim]` (zero-copy view).
    pub fn active_base_index_keys(&self) -> Result<Option<MxArray>> {
        if self.base_len == 0 {
            return Ok(None);
        }
        match self.base_index_keys.as_ref() {
            Some(ki) => Ok(Some(ki.slice_axis(0, 0, self.base_len as i64)?)),
            None => Ok(None),
        }
    }

    /// Active committed base FP8 index scales `[base_len, 1]` UInt8 (zero-copy view).
    pub fn active_base_index_scales(&self) -> Result<Option<MxArray>> {
        if self.base_len == 0 {
            return Ok(None);
        }
        match self.base_index_scales.as_ref() {
            Some(ks) => Ok(Some(ks.slice_axis(0, 0, self.base_len as i64)?)),
            None => Ok(None),
        }
    }

    /// Speculative overlay `(keys, values)` `[overlay_len, head_dim]` when `overlay_len > 0`.
    pub fn overlay_kv(&self) -> Result<Option<(MxArray, MxArray)>> {
        if self.overlay_len == 0 {
            return Ok(None);
        }
        let k = self.overlay_keys.as_ref().ok_or_else(|| {
            Error::from_reason(
                "NemoChonkFlatDsaLayerCache: missing overlay_keys while overlay_len > 0",
            )
        })?;
        let v = self.overlay_values.as_ref().ok_or_else(|| {
            Error::from_reason(
                "NemoChonkFlatDsaLayerCache: missing overlay_values while overlay_len > 0",
            )
        })?;
        Ok(Some((k.clone(), v.clone())))
    }

    /// Speculative overlay index keys `[overlay_len, index_dim]` when `overlay_len > 0`.
    pub fn overlay_index_keys(&self) -> Option<&MxArray> {
        if self.overlay_len == 0 {
            None
        } else {
            self.overlay_index_keys.as_ref()
        }
    }

    /// Speculative overlay FP8 index scales `[overlay_len, 1]` UInt8 when `overlay_len > 0`.
    pub fn overlay_index_scales(&self) -> Option<&MxArray> {
        if self.overlay_len == 0 {
            None
        } else {
            self.overlay_index_scales.as_ref()
        }
    }

    /// Collect all live backing arrays for asynchronous graph evaluation.
    pub fn collect_arrays_for_eval<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        if let Some(ref k) = self.base_keys {
            out.push(k);
        }
        if let Some(ref v) = self.base_values {
            out.push(v);
        }
        if let Some(ref ki) = self.base_index_keys {
            out.push(ki);
        }
        if let Some(ref kis) = self.base_index_scales {
            out.push(kis);
        }
        if let Some(ref k) = self.overlay_keys {
            out.push(k);
        }
        if let Some(ref v) = self.overlay_values {
            out.push(v);
        }
        if let Some(ref ki) = self.overlay_index_keys {
            out.push(ki);
        }
        if let Some(ref kis) = self.overlay_index_scales {
            out.push(kis);
        }
    }

    /// Append `k [N, head_dim]`, `v [N, head_dim]`, and optional `k_idx [N, index_dim]`.
    pub fn append(&mut self, k: &MxArray, v: &MxArray, k_idx: Option<&MxArray>) -> Result<()> {
        self.append_with_scales(k, v, k_idx, None)
    }

    /// Append `k [N, head_dim]`, `v [N, head_dim]`, optional `k_idx [N, index_dim]`,
    /// and optional `k_idx_scales [N, 1]` UInt8 (for native FP8 index storage).
    ///
    /// - On committed caches (`!is_overlay`), writes into step-256 preallocated slabs
    ///   in-place via `store_rows_2d_batch` / `slice_assign_axis_inplace` (O(1) amortized).
    /// - On speculative overlay snapshots (`is_overlay`), appends only to tiny `overlay_*`
    ///   buffers so the committed `[N, head_dim]` base slab is never copied or mutated.
    pub fn append_with_scales(
        &mut self,
        k: &MxArray,
        v: &MxArray,
        k_idx: Option<&MxArray>,
        k_idx_scales: Option<&MxArray>,
    ) -> Result<()> {
        let n = k.shape_at(0)? as usize;
        if n == 0 {
            return Ok(());
        }
        if self.is_overlay {
            self.overlay_keys = Some(match &self.overlay_keys {
                Some(prev) => MxArray::concatenate(prev, k, 0)?,
                None => k.clone(),
            });
            self.overlay_values = Some(match &self.overlay_values {
                Some(prev) => MxArray::concatenate(prev, v, 0)?,
                None => v.clone(),
            });
            if let Some(ki) = k_idx {
                self.overlay_index_keys = Some(match &self.overlay_index_keys {
                    Some(prev) => MxArray::concatenate(prev, ki, 0)?,
                    None => ki.clone(),
                });
            }
            if let Some(kis) = k_idx_scales {
                self.overlay_index_scales = Some(match &self.overlay_index_scales {
                    Some(prev) => MxArray::concatenate(prev, kis, 0)?,
                    None => kis.clone(),
                });
            }
            self.overlay_len += n;
            return Ok(());
        }

        let start = self.base_len;
        let end = start + n;
        let target_cap = if end > self.base_cap {
            next_flat_dsa_slab_capacity(self.base_cap, end.max(self.reserved_cap))
        } else {
            self.base_cap
        };
        ensure_slab_capacity(&mut self.base_keys, start, target_cap, k)?;
        ensure_slab_capacity(&mut self.base_values, start, target_cap, v)?;
        if let Some(ki) = k_idx {
            ensure_slab_capacity(&mut self.base_index_keys, start, target_cap, ki)?;
        }
        if let Some(kis) = k_idx_scales {
            ensure_slab_capacity(&mut self.base_index_scales, start, target_cap, kis)?;
        }
        self.base_cap = target_cap;

        let batched_ok = if let Ok(offset) = i32::try_from(start)
            && let (Some(kb), Some(vb)) = (self.base_keys.as_ref(), self.base_values.as_ref())
        {
            let mut entries: Vec<(&MxArray, &MxArray, i32)> = Vec::with_capacity(4);
            entries.push((kb, k, offset));
            entries.push((vb, v, offset));
            if let (Some(kib), Some(ki)) = (self.base_index_keys.as_ref(), k_idx) {
                entries.push((kib, ki, offset));
            }
            if let (Some(kisb), Some(kis)) = (self.base_index_scales.as_ref(), k_idx_scales) {
                entries.push((kisb, kis, offset));
            }
            if let Some(updated) = crate::kernels::kv::store_rows_2d_batch(&entries)? {
                let mut iter = updated.into_iter();
                if let Some(uk) = iter.next() {
                    self.base_keys = Some(uk);
                }
                if let Some(uv) = iter.next() {
                    self.base_values = Some(uv);
                }
                if k_idx.is_some()
                    && let Some(uki) = iter.next()
                {
                    self.base_index_keys = Some(uki);
                }
                if k_idx_scales.is_some()
                    && let Some(ukis) = iter.next()
                {
                    self.base_index_scales = Some(ukis);
                }
                true
            } else {
                false
            }
        } else {
            false
        };

        if !batched_ok {
            write_rows_into_grown_slab(&mut self.base_keys, start, end, k)?;
            write_rows_into_grown_slab(&mut self.base_values, start, end, v)?;
            if let Some(ki) = k_idx {
                write_rows_into_grown_slab(&mut self.base_index_keys, start, end, ki)?;
            }
            if let Some(kis) = k_idx_scales {
                write_rows_into_grown_slab(&mut self.base_index_scales, start, end, kis)?;
            }
        }
        self.base_len = end;
        Ok(())
    }

    /// Batched append across `B` flat DSA caches in ONE `mlx_kv_store_rows`
    /// GPU primitive dispatch (`3 * B` or `4 * B` slabs -> 1 primitive).
    ///
    /// Overlay caches and empty appends are handled inline; committed caches
    /// have their slabs grown if needed and then written together via
    /// [`crate::kernels::kv::store_rows_2d_batch`], falling back cleanly to
    /// per-slab writes on CPU or unsupported geometries.
    pub fn append_batch(
        caches: &mut [&mut Self],
        items: &[(&MxArray, &MxArray, Option<&MxArray>, Option<&MxArray>)],
    ) -> Result<()> {
        if caches.len() != items.len() {
            return Err(Error::from_reason(format!(
                "NemoChonkFlatDsaLayerCache::append_batch: length mismatch ({} != {})",
                caches.len(),
                items.len()
            )));
        }
        if caches.is_empty() {
            return Ok(());
        }
        if caches.len() == 1 {
            let (k, v, ki, kis) = items[0];
            return caches[0].append_with_scales(k, v, ki, kis);
        }

        #[derive(Clone, Copy)]
        enum SlabKind {
            Keys,
            Values,
            IndexKeys,
            IndexScales,
        }

        struct CommittedPlan {
            cache_idx: usize,
            start: usize,
            end: usize,
            offset_i32: Option<i32>,
            has_idx: bool,
            has_idx_scales: bool,
        }

        let mut committed: Vec<CommittedPlan> = Vec::with_capacity(caches.len());
        let mut all_offsets_i32 = true;
        let mut total_slabs = 0usize;

        for (idx, (&(k, v, ki, kis), cache)) in items.iter().zip(caches.iter_mut()).enumerate() {
            let n = k.shape_at(0)? as usize;
            if n == 0 {
                continue;
            }
            if cache.is_overlay {
                cache.append_with_scales(k, v, ki, kis)?;
                continue;
            }
            let start = cache.base_len;
            let end = start + n;
            let target_cap = if end > cache.base_cap {
                next_flat_dsa_slab_capacity(cache.base_cap, end.max(cache.reserved_cap))
            } else {
                cache.base_cap
            };
            ensure_slab_capacity(&mut cache.base_keys, start, target_cap, k)?;
            ensure_slab_capacity(&mut cache.base_values, start, target_cap, v)?;
            if let Some(k_idx) = ki {
                ensure_slab_capacity(&mut cache.base_index_keys, start, target_cap, k_idx)?;
            }
            if let Some(k_idx_s) = kis {
                ensure_slab_capacity(&mut cache.base_index_scales, start, target_cap, k_idx_s)?;
            }
            cache.base_cap = target_cap;
            let offset_i32 = i32::try_from(start).ok();
            if offset_i32.is_none() {
                all_offsets_i32 = false;
            }
            total_slabs += 2 + usize::from(ki.is_some()) + usize::from(kis.is_some());
            committed.push(CommittedPlan {
                cache_idx: idx,
                start,
                end,
                offset_i32,
                has_idx: ki.is_some(),
                has_idx_scales: kis.is_some(),
            });
        }

        if committed.is_empty() {
            return Ok(());
        }

        let batched_updated = if all_offsets_i32 && total_slabs <= 256 {
            let mut entries: Vec<(&MxArray, &MxArray, i32)> = Vec::with_capacity(total_slabs);
            let mut targets: Vec<(usize, SlabKind)> = Vec::with_capacity(total_slabs);
            for plan in &committed {
                let offset = match plan.offset_i32 {
                    Some(o) => o,
                    None => continue,
                };
                let cache = &caches[plan.cache_idx];
                let (k, v, ki, kis) = items[plan.cache_idx];
                let kb = cache.base_keys.as_ref().ok_or_else(|| {
                    Error::from_reason("NemoChonkFlatDsaLayerCache: base_keys missing after grow")
                })?;
                let vb = cache.base_values.as_ref().ok_or_else(|| {
                    Error::from_reason("NemoChonkFlatDsaLayerCache: base_values missing after grow")
                })?;
                entries.push((kb, k, offset));
                targets.push((plan.cache_idx, SlabKind::Keys));
                entries.push((vb, v, offset));
                targets.push((plan.cache_idx, SlabKind::Values));
                if plan.has_idx
                    && let Some(k_idx) = ki
                {
                    let kib = cache.base_index_keys.as_ref().ok_or_else(|| {
                        Error::from_reason(
                            "NemoChonkFlatDsaLayerCache: base_index_keys missing after grow",
                        )
                    })?;
                    entries.push((kib, k_idx, offset));
                    targets.push((plan.cache_idx, SlabKind::IndexKeys));
                }
                if plan.has_idx_scales
                    && let Some(k_idx_s) = kis
                {
                    let kisb = cache.base_index_scales.as_ref().ok_or_else(|| {
                        Error::from_reason(
                            "NemoChonkFlatDsaLayerCache: base_index_scales missing after grow",
                        )
                    })?;
                    entries.push((kisb, k_idx_s, offset));
                    targets.push((plan.cache_idx, SlabKind::IndexScales));
                }
            }
            crate::kernels::kv::store_rows_2d_batch(&entries)?.map(|updated| (targets, updated))
        } else {
            None
        };

        if let Some((targets, updated)) = batched_updated {
            for ((cache_idx, kind), arr) in targets.into_iter().zip(updated) {
                match kind {
                    SlabKind::Keys => caches[cache_idx].base_keys = Some(arr),
                    SlabKind::Values => caches[cache_idx].base_values = Some(arr),
                    SlabKind::IndexKeys => caches[cache_idx].base_index_keys = Some(arr),
                    SlabKind::IndexScales => caches[cache_idx].base_index_scales = Some(arr),
                }
            }
            for plan in committed {
                caches[plan.cache_idx].base_len = plan.end;
            }
            return Ok(());
        }

        for plan in committed {
            let cache = &mut caches[plan.cache_idx];
            let (k, v, ki, kis) = items[plan.cache_idx];
            write_rows_into_grown_slab(&mut cache.base_keys, plan.start, plan.end, k)?;
            write_rows_into_grown_slab(&mut cache.base_values, plan.start, plan.end, v)?;
            if let Some(k_idx) = ki {
                write_rows_into_grown_slab(
                    &mut cache.base_index_keys,
                    plan.start,
                    plan.end,
                    k_idx,
                )?;
            }
            if let Some(k_idx_s) = kis {
                write_rows_into_grown_slab(
                    &mut cache.base_index_scales,
                    plan.start,
                    plan.end,
                    k_idx_s,
                )?;
            }
            cache.base_len = plan.end;
        }
        Ok(())
    }

    /// Truncate the cache to `new_len` tokens (O(1) cursor rewind on the slab;
    /// used for MTP rollback and chained-cycle anchor rewind).
    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        let cur_len = self.len();
        if new_len >= cur_len {
            return Ok(());
        }
        if new_len == 0 {
            self.reset();
            return Ok(());
        }
        if new_len <= self.base_len {
            self.overlay_keys = None;
            self.overlay_values = None;
            self.overlay_index_keys = None;
            self.overlay_index_scales = None;
            self.overlay_len = 0;
            self.base_len = new_len;
            return Ok(());
        }
        let ov_keep = (new_len - self.base_len) as i64;
        if let Some(ref k) = self.overlay_keys {
            self.overlay_keys = Some(k.slice_axis(0, 0, ov_keep)?);
        }
        if let Some(ref v) = self.overlay_values {
            self.overlay_values = Some(v.slice_axis(0, 0, ov_keep)?);
        }
        if let Some(ref ki) = self.overlay_index_keys {
            self.overlay_index_keys = Some(ki.slice_axis(0, 0, ov_keep)?);
        }
        if let Some(ref kis) = self.overlay_index_scales {
            self.overlay_index_scales = Some(kis.slice_axis(0, 0, ov_keep)?);
        }
        self.overlay_len = ov_keep as usize;
        Ok(())
    }

    pub fn reset(&mut self) {
        self.base_keys = None;
        self.base_values = None;
        self.base_index_keys = None;
        self.base_index_scales = None;
        self.base_len = 0;
        self.base_cap = 0;
        self.reserved_cap = 0;
        self.is_overlay = false;
        self.overlay_keys = None;
        self.overlay_values = None;
        self.overlay_index_keys = None;
        self.overlay_index_scales = None;
        self.overlay_len = 0;
    }

    /// O(1) read-only base + delta overlay snapshot for speculative rollout without
    /// mutating or copying the live committed base slab.
    pub fn clone_snapshot(&self) -> Self {
        let bl = self.base_len as i64;
        // Slice `[0..base_len]` creates fresh `MxArray` views (zero data copy, distinct
        // `MxHandle` descriptors) so future committed appends never alias snapshot handles.
        let (base_keys, base_values, base_index_keys, base_index_scales) = if self.base_len > 0 {
            (
                self.base_keys
                    .as_ref()
                    .and_then(|a| a.slice_axis(0, 0, bl).ok()),
                self.base_values
                    .as_ref()
                    .and_then(|a| a.slice_axis(0, 0, bl).ok()),
                self.base_index_keys
                    .as_ref()
                    .and_then(|a| a.slice_axis(0, 0, bl).ok()),
                self.base_index_scales
                    .as_ref()
                    .and_then(|a| a.slice_axis(0, 0, bl).ok()),
            )
        } else {
            (None, None, None, None)
        };
        Self {
            base_keys,
            base_values,
            base_index_keys,
            base_index_scales,
            base_len: self.base_len,
            base_cap: self.base_len,
            reserved_cap: 0,
            use_fp8_index: self.use_fp8_index,
            is_overlay: true,
            overlay_keys: self.overlay_keys.clone(),
            overlay_values: self.overlay_values.clone(),
            overlay_index_keys: self.overlay_index_keys.clone(),
            overlay_index_scales: self.overlay_index_scales.clone(),
            overlay_len: self.overlay_len,
        }
    }
}

/// Complete flat (non-paged) cache for NemoChonk (GDP recurrent states + flat DSA KV/index caches).
#[derive(Clone)]
pub struct NemoChonkFlatCache {
    pub gdp: NemoChonkRecurrentState,
    pub dsa: Vec<NemoChonkFlatDsaLayerCache>,
    pub offset: usize,
}

impl NemoChonkFlatCache {
    pub fn new(config: &NemoChonkConfig) -> Result<Self> {
        let gdp = NemoChonkRecurrentState::zeros(config)?;
        let dsa = vec![NemoChonkFlatDsaLayerCache::new(); config.num_dsa_layers()];
        Ok(Self {
            gdp,
            dsa,
            offset: 0,
        })
    }

    pub fn reset(&mut self, config: &NemoChonkConfig) -> Result<()> {
        self.gdp = NemoChonkRecurrentState::zeros(config)?;
        for c in &mut self.dsa {
            c.reset();
        }
        self.offset = 0;
        Ok(())
    }

    #[inline]
    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn clone_snapshot(&self) -> Self {
        Self {
            gdp: self.gdp.clone_detached(),
            dsa: self
                .dsa
                .iter()
                .map(NemoChonkFlatDsaLayerCache::clone_snapshot)
                .collect(),
            offset: self.offset,
        }
    }
}

/// Build NemoChonk's exact [`PagedAttentionConfig`], KV [`MetalDtype`],
/// token-major KV + per-token indexer [`PageLayout`], and indexer [`MetalDtype`]
/// specification.
pub fn nemochonk_paged_pool_spec(
    config: &NemoChonkConfig,
    block_size: u32,
    kv_format: KvFormat,
) -> Result<(PagedAttentionConfig, MetalDtype, PageLayout, MetalDtype)> {
    let cache_dtype = match kv_format {
        KvFormat::Bf16 => MetalDtype::BFloat16,
        KvFormat::Int8 => MetalDtype::Int8,
        KvFormat::Fp8 => MetalDtype::Fp8E4M3Ue8m0,
        other => {
            return Err(Error::from_reason(format!(
                "NemoChonk paged DSA cache supports Bf16, Int8, and Fp8, got {other:?}"
            )));
        }
    };
    let index_dtype = if nc_kernels::cuda_kernels_available()
        && config.dsa.as_ref().is_some_and(|d| d.fp8_indexer)
    {
        MetalDtype::Fp8E4M3Ue8m0
    } else {
        MetalDtype::BFloat16
    };
    let num_dsa = config.num_dsa_layers() as u32;
    if num_dsa == 0 {
        return Err(Error::from_reason(
            "create_nemochonk_paged_adapter: config has 0 DSA layers",
        ));
    }
    let pa_cfg = PagedAttentionConfig {
        block_size,
        gpu_memory_mb: 1024,
        head_size: config.head_dim as u32,
        num_kv_heads: config.n_kv_heads as u32,
        num_layers: num_dsa,
        max_seq_len: Some(config.max_position_embeddings.min(u32::MAX as usize) as u32),
        max_batch_size: Some(64),
    };
    let layout = PageLayout {
        values_token_major: true,
        keys_token_major: false,
        index_rows: block_size,
        index_dimension: config.dsa_index_dim() as u32,
    };
    Ok((pa_cfg, cache_dtype, layout, index_dtype))
}

/// Construct a [`PagedKVCacheAdapter`] configured with NemoChonk's exact
/// token-major KV + per-token indexer plane layout (`[nb, 1, block_size, 256]`
/// K/V in BF16, INT8, or FP8 E4M3FN+UE8M0 + `[nb, block_size, 128]` BF16 or FP8
/// index plane), sharing `recency` with the hybrid state store for unified LRU eviction order.
pub fn create_nemochonk_paged_adapter_with_recency(
    config: &NemoChonkConfig,
    num_blocks: u32,
    max_num_blocks: u32,
    block_size: u32,
    kv_format: KvFormat,
    recency: Arc<CacheRecency>,
) -> Result<PagedKVCacheAdapter> {
    let (pa_cfg, cache_dtype, layout, index_dtype) =
        nemochonk_paged_pool_spec(config, block_size, kv_format)?;
    let pool = LayerKVPool::new_with_index_dtype(
        pa_cfg,
        num_blocks,
        max_num_blocks,
        cache_dtype,
        layout,
        index_dtype,
    )
    .map_err(Error::from_reason)?;
    // Skip WDDM `cudaMemsetAsync` tail zeroing on VMM grows: every NemoChonk
    // paged reader strictly predicates accesses on written token/block bounds,
    // and `BlockAllocator` already recycles freed blocks without zeroing.
    pool.set_zero_on_vmm_grow(false);
    let allocator = Arc::new(Mutex::new(BlockAllocator::with_recency(
        num_blocks,
        max_num_blocks,
        block_size,
        recency,
    )));
    PagedKVCacheAdapter::new(allocator, Arc::new(pool), block_size).map_err(Error::from_reason)
}

/// Construct a [`PagedKVCacheAdapter`] configured with NemoChonk's exact
/// token-major KV + per-token BF16 indexer plane layout (`[nb, 1, block_size, 256]`
/// K/V in BF16 or INT8 + `[nb, block_size, 128]` BF16 index plane).
pub fn create_nemochonk_paged_adapter(
    config: &NemoChonkConfig,
    num_blocks: u32,
    max_num_blocks: u32,
    block_size: u32,
    kv_format: KvFormat,
) -> Result<PagedKVCacheAdapter> {
    create_nemochonk_paged_adapter_with_recency(
        config,
        num_blocks,
        max_num_blocks,
        block_size,
        kv_format,
        Arc::new(CacheRecency::new()),
    )
}

#[cfg(test)]
mod tests {
    use super::{
        FLAT_DSA_CACHE_STEP, FLAT_DSA_MAX_GROWTH_STEP, NemoChonkFlatDsaLayerCache,
        next_flat_dsa_slab_capacity,
    };
    use crate::array::{DType, MxArray};

    #[test]
    fn flat_dsa_slab_capacity_grows_geometrically_with_capped_overshoot() {
        assert_eq!(next_flat_dsa_slab_capacity(0, 0), 0);
        assert_eq!(next_flat_dsa_slab_capacity(0, 1), FLAT_DSA_CACHE_STEP);
        assert_eq!(next_flat_dsa_slab_capacity(256, 256), 256);
        assert_eq!(next_flat_dsa_slab_capacity(256, 257), 512);
        assert_eq!(next_flat_dsa_slab_capacity(512, 513), 1024);
        assert_eq!(next_flat_dsa_slab_capacity(1024, 1025), 2048);
        assert_eq!(next_flat_dsa_slab_capacity(2048, 4096), 4096);
        assert_eq!(next_flat_dsa_slab_capacity(4096, 6144), 8192);
        // Once doubling exceeds `FLAT_DSA_MAX_GROWTH_STEP` (4096), overshoot is capped.
        assert_eq!(
            next_flat_dsa_slab_capacity(8192, 10240),
            8192 + FLAT_DSA_MAX_GROWTH_STEP
        );
        assert_eq!(next_flat_dsa_slab_capacity(32_768, 32_769), 36_864);
        assert_eq!(next_flat_dsa_slab_capacity(32_768, 40_000), 40_192);
        assert_eq!(next_flat_dsa_slab_capacity(0, 2048), 2048);
        assert_eq!(next_flat_dsa_slab_capacity(256, 3000), 3072);
    }

    #[test]
    fn flat_dsa_layer_cache_geometric_growth_and_reserve_capacity() {
        let mut cache = NemoChonkFlatDsaLayerCache::new();
        let k2048 = MxArray::zeros(&[2048, 16], Some(DType::BFloat16)).expect("k2048");
        let v2048 = MxArray::zeros(&[2048, 16], Some(DType::BFloat16)).expect("v2048");

        // Chunked 2048-token appends grow geometrically: 2048 -> 4096 -> 8192 -> 8192.
        cache.append(&k2048, &v2048, None).expect("chunk 1");
        assert_eq!(cache.len(), 2048);
        assert_eq!(cache.capacity(), 2048);

        cache.append(&k2048, &v2048, None).expect("chunk 2");
        assert_eq!(cache.len(), 4096);
        assert_eq!(cache.capacity(), 4096);

        cache.append(&k2048, &v2048, None).expect("chunk 3");
        assert_eq!(cache.len(), 6144);
        assert_eq!(cache.capacity(), 8192);

        cache.append(&k2048, &v2048, None).expect("chunk 4");
        assert_eq!(cache.len(), 8192);
        assert_eq!(cache.capacity(), 8192);

        // `reserve_capacity` pre-sizes on the very first append after reset.
        cache.reset();
        assert_eq!(cache.capacity(), 0);
        cache.reserve_capacity(5000);
        let k64 = MxArray::zeros(&[64, 16], Some(DType::BFloat16)).expect("k64");
        let v64 = MxArray::zeros(&[64, 16], Some(DType::BFloat16)).expect("v64");
        cache.append(&k64, &v64, None).expect("reserved append");
        assert_eq!(cache.len(), 64);
        assert_eq!(cache.capacity(), 5120);
    }

    #[test]
    fn gdp_deferred_tape_commit_reconstructs_conv_window_from_qkv_gate() {
        use super::{NemoChonkGdpDeferredLayerTape, NemoChonkGdpDeferredTape};

        let b = 4usize;
        let k = 4usize;
        let h = 2usize;
        let n_h = 2usize;
        let c_conv = h * (128 + n_h * 128 + n_h * 64);
        let c_all = c_conv + h * 64;

        // Distinct per-lane, per-row patterns so any indexing/slicing error is immediately visible.
        let mut rec_states_in = Vec::with_capacity(b);
        let mut conv_states_in = Vec::with_capacity(b);
        let mut conv_in_vals = Vec::with_capacity(b);
        for lane in 0..b {
            rec_states_in
                .push(MxArray::zeros(&[h as i64, 64, 128], Some(DType::Float32)).expect("rec_in"));
            let mut vals = vec![0.0f32; 3 * c_conv];
            for r in 0..3 {
                let tag = ((lane + 1) * 16 + r + 1) as f32;
                for c in 0..c_conv {
                    vals[r * c_conv + c] = tag;
                }
            }
            conv_states_in.push(
                MxArray::from_float32(&vals, &[3, c_conv as i64])
                    .expect("conv_in f32")
                    .astype(DType::BFloat16)
                    .expect("conv_in bf16"),
            );
            conv_in_vals.push(vals);
        }

        let mut qkv_vals = vec![0.0f32; b * k * c_all];
        for lane in 0..b {
            for step in 0..k {
                let tag = ((lane + 1) * 16 + 8 + step) as f32;
                for c in 0..c_conv {
                    qkv_vals[(lane * k + step) * c_all + c] = tag;
                }
            }
        }
        let qkv_gate = MxArray::from_float32(&qkv_vals, &[b as i64, k as i64, c_all as i64])
            .expect("qkv f32")
            .astype(DType::BFloat16)
            .expect("qkv bf16");
        let k_hat_tape = MxArray::zeros(
            &[b as i64, k as i64, h as i64, n_h as i64, 128],
            Some(DType::Float32),
        )
        .expect("k_hat");
        let v_tape = MxArray::zeros(
            &[b as i64, k as i64, h as i64, n_h as i64, 64],
            Some(DType::Float32),
        )
        .expect("v_tape");
        let g_beta_tape = MxArray::ones(
            &[b as i64, k as i64, h as i64, (1 + n_h) as i64],
            Some(DType::Float32),
        )
        .expect("g_beta");

        let tape = NemoChonkGdpDeferredTape {
            layers: vec![NemoChonkGdpDeferredLayerTape {
                rec_states_in,
                conv_states_in,
                k_hat_tape,
                v_tape,
                g_beta_tape,
                qkv_gate,
            }],
        };

        let expected_row_tags = |lane: usize, keep: usize| -> [f32; 3] {
            let base = (lane + 1) * 16;
            match keep {
                0 => [(base + 1) as f32, (base + 2) as f32, (base + 3) as f32],
                1 => [(base + 2) as f32, (base + 3) as f32, (base + 8) as f32],
                2 => [(base + 3) as f32, (base + 8) as f32, (base + 9) as f32],
                3 => [(base + 8) as f32, (base + 9) as f32, (base + 10) as f32],
                4 => [(base + 9) as f32, (base + 10) as f32, (base + 11) as f32],
                _ => unreachable!(),
            }
        };

        // Multi-lane batch commit covering keep = 0, 1, 2, 4.
        let batch_reqs = [(0usize, 0usize, 10), (1, 1, 11), (2, 2, 12), (3, 4, 14)];
        let committed = tape.commit_lanes_batch(&batch_reqs).expect("batch commit");
        for (req_i, &(lane, keep, _)) in batch_reqs.iter().enumerate() {
            let got = committed[req_i].layers[0]
                .conv_state
                .astype(DType::Float32)
                .expect("f32")
                .to_float32_vec()
                .expect("vec");
            let want_tags = expected_row_tags(lane, keep);
            for (r, &wt) in want_tags.iter().enumerate() {
                assert_eq!(got[r * c_conv], wt, "batch lane={lane} keep={keep} row={r}");
                assert_eq!(
                    got[(r + 1) * c_conv - 1],
                    wt,
                    "batch lane={lane} keep={keep} row={r} tail"
                );
            }
        }

        // Single-lane extraction from B > 1 (`requests.len() == 1 && b_dim > 1`) for keep = 3.
        let solo = tape
            .commit_lanes_batch(&[(2, 3, 13)])
            .expect("solo commit from B=4");
        let got_solo = solo[0].layers[0]
            .conv_state
            .astype(DType::Float32)
            .expect("f32")
            .to_float32_vec()
            .expect("vec");
        let want_solo = expected_row_tags(2, 3);
        for (r, &wt) in want_solo.iter().enumerate() {
            assert_eq!(got_solo[r * c_conv], wt, "solo lane=2 keep=3 row={r}");
        }
        let _ = conv_in_vals;
    }
}
