//! The DFlash2 lane's two GDN cells and its pending tape (Splash
//! `QwenStateStorage` decode parity and `GdnTapeLane`).
//!
//! Every linear layer's conv history and recurrent state live in one blob
//! per kind (Splash `StateLayout`), twice: the current cell, which the
//! per-layer cache slots point at, and the other parity. A verify folds the
//! previous cycle's retained rows (the pending tape) into the other cell
//! and runs its 8 rows from that state for the outputs only (Splash
//! `gdn_decode_batch_phase`); the commit swaps parity and keeps the verify's
//! own tape and keep as the next pending rows (`swapDecodeParity`). No
//! commit kernel and no replay run per cycle. The current cell lags the
//! logical frontier by the pending rows until [`GdnStateBlobs::settle`].

use napi::bindgen_prelude::*;

use crate::array::{DType, MxArray};

use super::arrays_cache::ArraysCache;
use super::dflash2::DFLASH2_VERIFY_ROWS;
use super::gated_delta::GdnKernelTape;
use super::gated_delta_net::{GatedDeltaNet, GdnLayerTape, GdnWaveLane};
use super::layer_cache::Qwen3_5LayerCache;

/// The two cells, the decoder-layer index of each blob row and the pending
/// tape.
pub struct GdnStateBlobs {
    /// Decoder layer index of blob row `i`.
    pub layers: Vec<usize>,
    /// `[L, K-1, conv_dim]` conv history, bf16: the current cell.
    pub conv: MxArray,
    /// `[L, Hv, Dv, Dk]` recurrent state, f32: the current cell.
    pub recurrent: MxArray,
    /// The other parity: the next verify folds into it. Its contents are
    /// stale and must not be read.
    pub spare: (MxArray, MxArray),
    /// Per-layer views of the spare blobs, in `layers` order.
    destinations: GdnDestinations,
    /// Off-Metal (CUDA) per-layer current-cell `(conv, recurrent)` handles, in
    /// `layers` order. `None` on Metal where `conv`/`recurrent`/`spare` hold
    /// the two parity blobs in-place; `Some` on CUDA where the deferred step
    /// emits `S_folded` as a fresh array and `spare` stays 0-element so no
    /// second full recurrent blob is allocated.
    pub cuda_cells: Option<Vec<(MxArray, MxArray)>>,
    /// Value head `hv` reads key head `hv % Hk` (GGUF rows), else
    /// `hv / (Hv / Hk)`.
    tiled_heads: bool,
    /// A one-row zero tape `[k, v, g, beta, raw]` and keep 0: the fold of a
    /// lane with nothing pending (Splash `pendingRows = 0` after a prefill).
    empty: [MxArray; 5],
    zero_keep: MxArray,
    pub pending: Option<PendingGdn>,
}

/// The last commit's retained rows (Splash `GdnTapeLane` + `pendingRows`).
pub struct PendingGdn {
    /// Per blob row: k, v, g, beta and the raw conv inputs.
    pub rows: Vec<[MxArray; 5]>,
    /// `int32 [1]`: the retained row count, built on the host.
    pub keep: MxArray,
    pub count: usize,
}

/// Destination rows of the spare blobs.
pub struct GdnDestinations {
    /// `[1, Hv, Dv, Dk]` f32 rows of the spare recurrent blob.
    pub state: Vec<MxArray>,
    /// `[K-1, W]` bf16 rows of the spare conv blob.
    pub conv: Vec<MxArray>,
}

impl GdnStateBlobs {
    /// Pack every linear layer's `(conv_state, recurrent_state)` into blobs
    /// (one concat per kind: a per-turn cost, not a per-cycle one).
    /// `None` when a linear slot is empty, the states are not (bf16 conv,
    /// f32 recurrent), or the conv width is not `2·Hk·Dk + Hv·Dv`.
    pub fn pack(caches: &[Qwen3_5LayerCache], tiled_heads: bool) -> Result<Option<Self>> {
        let mut layers = Vec::new();
        let mut convs = Vec::new();
        let mut recs = Vec::new();
        for (index, cache) in caches.iter().enumerate() {
            let Qwen3_5LayerCache::Linear(arrays) = cache else {
                continue;
            };
            let (Some(conv), Some(rec)) = (arrays.get(0), arrays.get(1)) else {
                return Ok(None);
            };
            if conv.dtype()? != DType::BFloat16
                || rec.dtype()? != DType::Float32
                || conv.ndim()? != 3
                || rec.ndim()? != 4
                || conv.shape_at(0)? != 1
                || rec.shape_at(0)? != 1
            {
                return Ok(None);
            }
            layers.push(index);
            convs.push(conv);
            recs.push(rec);
        }
        if layers.is_empty() {
            return Ok(None);
        }
        let (width, hv, dv, dk) = (
            convs[0].shape_at(2)?,
            recs[0].shape_at(1)?,
            recs[0].shape_at(2)?,
            recs[0].shape_at(3)?,
        );
        let keys = width - hv * dv;
        if keys <= 0 || dk <= 0 || keys % (2 * dk) != 0 {
            return Ok(None);
        }
        let hk = keys / (2 * dk);
        if hv % hk != 0 {
            return Ok(None);
        }
        let empty = [
            MxArray::zeros(&[1, 1, hk, dk], Some(DType::BFloat16))?,
            MxArray::zeros(&[1, 1, hv, dv], Some(DType::BFloat16))?,
            MxArray::zeros(&[1, 1, hv], Some(DType::Float32))?,
            MxArray::zeros(&[1, 1, hv], Some(DType::BFloat16))?,
            MxArray::zeros(&[1, 1, width], Some(DType::BFloat16))?,
        ];
        let zero_keep = MxArray::from_int32(&[0], &[1])?;
        if crate::accelerator::cuda_ops_available() {
            let cuda_cells = convs
                .into_iter()
                .zip(recs)
                .map(|(conv, rec)| (conv.clone(), rec.clone()))
                .collect();
            return Ok(Some(Self {
                layers,
                conv: MxArray::zeros(&[0], Some(DType::BFloat16))?,
                recurrent: MxArray::zeros(&[0], Some(DType::Float32))?,
                spare: (
                    MxArray::zeros(&[0], Some(DType::BFloat16))?,
                    MxArray::zeros(&[0], Some(DType::Float32))?,
                ),
                destinations: GdnDestinations {
                    state: Vec::new(),
                    conv: Vec::new(),
                },
                cuda_cells: Some(cuda_cells),
                tiled_heads,
                empty,
                zero_keep,
                pending: None,
            }));
        }
        let conv = MxArray::concatenate_many(convs, Some(0))?;
        let recurrent = MxArray::concatenate_many(recs, Some(0))?;
        let spare = (
            MxArray::zeros(conv.shape()?.as_ref(), Some(DType::BFloat16))?,
            MxArray::zeros(recurrent.shape()?.as_ref(), Some(DType::Float32))?,
        );
        let destinations = Self::destinations_of(layers.len(), &spare)?;
        Ok(Some(Self {
            layers,
            conv,
            recurrent,
            spare,
            destinations,
            cuda_cells: None,
            tiled_heads,
            empty,
            zero_keep,
            pending: None,
        }))
    }

    fn destinations_of(rows: usize, spare: &(MxArray, MxArray)) -> Result<GdnDestinations> {
        let rows = 0..rows as i64;
        Ok(GdnDestinations {
            state: rows
                .clone()
                .map(|row| spare.1.slice_axis(0, row, row + 1))
                .collect::<Result<Vec<_>>>()?,
            conv: rows
                .map(|row| spare.0.slice_axis(0, row, row + 1)?.squeeze(Some(&[0])))
                .collect::<Result<Vec<_>>>()?,
        })
    }

    #[cfg(any(test, feature = "test-hooks"))]
    /// Both cells and the pending rows.
    pub fn lane_arrays(&self) -> Vec<&MxArray> {
        let mut arrays: Vec<&MxArray> = if let Some(cells) = &self.cuda_cells {
            cells.iter().flat_map(|(conv, rec)| [conv, rec]).collect()
        } else {
            vec![&self.conv, &self.recurrent, &self.spare.0, &self.spare.1]
        };
        if let Some(pending) = &self.pending {
            arrays.extend(pending.rows.iter().flatten());
        }
        arrays
    }

    /// Bytes of the other parity's cell.
    pub fn spare_bytes(&self) -> u64 {
        (self.spare.0.nbytes() as u64).saturating_add(self.spare.1.nbytes() as u64)
    }

    /// Bytes of the pending tape: the last verify's whole tape.
    pub fn pending_bytes(&self) -> u64 {
        self.pending.as_ref().map_or(0, |pending| {
            pending
                .rows
                .iter()
                .flatten()
                .fold(0u64, |sum, array| sum.saturating_add(array.nbytes() as u64))
        })
    }

    pub fn destinations(&self) -> &GdnDestinations {
        &self.destinations
    }

    pub fn uses_cuda_cells(&self) -> bool {
        self.cuda_cells.is_some()
    }

    /// Number of verify-ready linear layer cells backed by this lane's active
    /// storage (`cuda_cells` on CUDA; Metal `destinations` on Metal).
    pub fn verify_cell_count(&self) -> usize {
        if let Some(cells) = &self.cuda_cells {
            cells.len()
        } else {
            self.destinations
                .state
                .len()
                .min(self.destinations.conv.len())
        }
    }

    /// Whether this lane has one verify cell per linear layer for the active
    /// backend (`cuda_cells` + `layers` on CUDA; `destinations.{state,conv}` +
    /// `layers` on Metal).
    pub fn has_verify_cells(&self, n_linear: usize) -> bool {
        if self.layers.len() != n_linear {
            return false;
        }
        if let Some(cells) = &self.cuda_cells {
            cells.len() == n_linear
        } else {
            self.destinations.state.len() == n_linear && self.destinations.conv.len() == n_linear
        }
    }

    /// The fold inputs of blob row `row` (the gated-delta deferred entry's
    /// `pending` order): the pending tape and keep, or the zero tape and
    /// keep 0 when nothing is pending.
    pub fn pending(&self, row: usize) -> Result<[&MxArray; 6]> {
        let (tape, keep) = match &self.pending {
            Some(pending) => (
                pending.rows.get(row).ok_or_else(|| {
                    Error::from_reason(format!("GDN pending tape has no row {row}"))
                })?,
                &pending.keep,
            ),
            None => (&self.empty, &self.zero_keep),
        };
        Ok([&tape[0], &tape[1], &tape[2], &tape[3], &tape[4], keep])
    }

    fn extract_pending_rows(
        &self,
        tape: &[Option<GdnLayerTape>],
        keep: usize,
    ) -> Result<Vec<[MxArray; 5]>> {
        if !(1..=DFLASH2_VERIFY_ROWS).contains(&keep) {
            return Err(Error::from_reason(format!(
                "GDN decode parity: {keep} retained rows, not 1..={DFLASH2_VERIFY_ROWS}"
            )));
        }
        let mut rows = Vec::with_capacity(self.layers.len());
        for &layer in &self.layers {
            let layer_tape = tape.get(layer).and_then(Option::as_ref).ok_or_else(|| {
                Error::from_reason(format!(
                    "GDN decode parity: layer {layer} has no verify tape"
                ))
            })?;
            let kernel = &layer_tape.kernel;
            let held = kernel.k.shape_at(1)?;
            if keep as i64 > held || layer_tape.qkv.shape_at(1)? != held {
                return Err(Error::from_reason(format!(
                    "GDN decode parity: {keep} retained rows of a {held}-row tape at layer {layer}"
                )));
            }
            rows.push([
                kernel.k.clone(),
                kernel.v.clone(),
                kernel.g.clone(),
                kernel.beta.clone(),
                layer_tape.qkv.clone(),
            ]);
        }
        Ok(rows)
    }

    /// Splash `QwenStateStorage::swapDecodeParity`: the verify folded the
    /// pending rows into the other cell, which becomes current; the verify's
    /// own tape and `keep` become the pending rows. `keep` is 1..=8 and at
    /// most every layer tape's rows (Splash `GDN::addDecode`).
    pub fn retain(&mut self, tape: &[Option<GdnLayerTape>], keep: usize) -> Result<()> {
        if self.cuda_cells.is_some() {
            return Err(Error::from_reason(
                "GDN decode parity: CUDA lane requires retain_from_caches",
            ));
        }
        let rows = self.extract_pending_rows(tape, keep)?;
        let destinations = Self::destinations_of(
            self.layers.len(),
            &(self.conv.clone(), self.recurrent.clone()),
        )?;
        std::mem::swap(&mut self.conv, &mut self.spare.0);
        std::mem::swap(&mut self.recurrent, &mut self.spare.1);
        self.destinations = destinations;
        self.pending = Some(PendingGdn {
            rows,
            keep: MxArray::from_int32(&[keep as i32], &[1])?,
            count: keep,
        });
        Ok(())
    }

    /// Commit a verify's retained rows on both Metal (parity swap via
    /// [`Self::retain`]) and CUDA (capturing each linear layer's post-verify
    /// folded `(conv, recurrent)` from `caches` as the new base cell, then
    /// holding this verify's tape and `keep` as pending).
    pub fn retain_from_caches(
        &mut self,
        tape: &[Option<GdnLayerTape>],
        keep: usize,
        caches: &[Qwen3_5LayerCache],
    ) -> Result<()> {
        if self.cuda_cells.is_none() {
            return self.retain(tape, keep);
        }
        let rows = self.extract_pending_rows(tape, keep)?;
        let mut next_cells = Vec::with_capacity(self.layers.len());
        for &layer in &self.layers {
            let arrays = match caches.get(layer) {
                Some(Qwen3_5LayerCache::Linear(arrays)) => arrays,
                _ => {
                    return Err(Error::from_reason(format!(
                        "GDN blob layer {layer} is not a linear cache slot"
                    )));
                }
            };
            let (Some(conv), Some(rec)) = (arrays.get(0), arrays.get(1)) else {
                return Err(Error::from_reason(format!(
                    "GDN decode parity: layer {layer} has no folded state"
                )));
            };
            next_cells.push((conv.clone(), rec.clone()));
        }
        self.cuda_cells = Some(next_cells);
        self.pending = Some(PendingGdn {
            rows,
            keep: MxArray::from_int32(&[keep as i32], &[1])?,
            count: keep,
        });
        Ok(())
    }

    /// Fold the pending rows into the cells the cache slots hold, once, so
    /// they reach the logical frontier (the turn tail and a resumed turn
    /// read them). Splash never resumes a decode state (`requireCommitted`);
    /// mlx-node resumes the live cells, so the finishing turn settles them.
    pub fn settle(&mut self, caches: &mut [Qwen3_5LayerCache]) -> Result<()> {
        let Some(pending) = self.pending.take() else {
            return Ok(());
        };
        for (row, &layer) in self.layers.iter().enumerate() {
            let arrays = caches
                .get_mut(layer)
                .and_then(Qwen3_5LayerCache::as_arrays_cache_mut)
                .ok_or_else(|| {
                    Error::from_reason(format!("GDN blob layer {layer} is not a linear cache slot"))
                })?;
            let (Some(conv), Some(state)) = (arrays.get(0).cloned(), arrays.get(1).cloned()) else {
                return Err(Error::from_reason(format!(
                    "GDN settle: layer {layer} has no state"
                )));
            };
            let [k, v, g, beta, raw] = &pending.rows[row];
            let tape = GdnLayerTape {
                kernel: settle_kernel_tape(k, v, g, beta, self.tiled_heads)?,
                qkv: raw.clone(),
                conv_kernel_dim: conv.shape_at(1)? as i32 + 1,
            };
            tape.replay_into(arrays, Some(&conv), Some(&state), pending.count)?;
            if let Some(cells) = &mut self.cuda_cells
                && let (Some(settled_conv), Some(settled_state)) = (arrays.get(0), arrays.get(1))
            {
                cells[row] = (settled_conv.clone(), settled_state.clone());
            }
        }
        Ok(())
    }

    /// The verify cell of blob row `row` (Splash `GdnTapeLane`): slots 0/1
    /// the live cell `live` holds, 2/3 this lane's other cell's rows (Metal
    /// only; `None` on CUDA where the deferred kernel allocates `S_folded`),
    /// 4..9 the pending tape and keep. The layer folds the pending rows into
    /// the other cell and runs its window from there, so the live and other
    /// cells are the lane's two (Splash `QwenStateStorage::swapDecodeParity`).
    pub fn verify_cell(&self, live: &ArraysCache, row: usize) -> Result<ArraysCache> {
        let mut cell = ArraysCache::new(10);
        if let Some(conv) = live.get(0) {
            cell.set(0, conv.clone())?;
        }
        if let Some(state) = live.get(1) {
            cell.set(1, state.clone())?;
        }
        if self.cuda_cells.is_some() {
            if row >= self.layers.len() {
                return Err(Error::from_reason(format!("GDN verify cell: no row {row}")));
            }
        } else {
            let dst = self.destinations();
            let (Some(state), Some(conv)) = (dst.state.get(row), dst.conv.get(row)) else {
                return Err(Error::from_reason(format!(
                    "GDN verify cell: no destination row {row}"
                )));
            };
            cell.set(2, state.clone())?;
            cell.set(3, conv.clone())?;
        }
        for (slot, array) in self.pending(row)?.into_iter().enumerate() {
            cell.set(4 + slot, array.clone())?;
        }
        Ok(cell)
    }

    /// Snapshot a detached, evaluated copy of every linear layer's GDN state
    /// after advancing `prefix_rows` (`1..=8`) into `tape` from `caches` (which
    /// holds the post-fold settled state at the start of the verify cycle).
    ///
    /// Used when a DFlash2 decode commit crosses a KV block boundary so the
    /// turn-end image-keyed state stored at that block boundary is bit-exact.
    pub fn snapshot_after_prefix(
        &self,
        caches: &[Qwen3_5LayerCache],
        tape: &[Option<GdnLayerTape>],
        prefix_rows: usize,
    ) -> Result<Vec<Qwen3_5LayerCache>> {
        if !(1..=DFLASH2_VERIFY_ROWS).contains(&prefix_rows) {
            return Err(Error::from_reason(format!(
                "GDN boundary snapshot: {prefix_rows} rows, not 1..={DFLASH2_VERIFY_ROWS}"
            )));
        }
        let mut snapped: Vec<Qwen3_5LayerCache> = caches
            .iter()
            .map(|cache| match cache {
                Qwen3_5LayerCache::Linear(_) => Qwen3_5LayerCache::new_linear(),
                Qwen3_5LayerCache::FullAttention(_) => Qwen3_5LayerCache::new_full_attention(),
            })
            .collect();
        let mut to_eval: Vec<MxArray> = Vec::with_capacity(self.layers.len() * 2);
        for &layer in &self.layers {
            let Qwen3_5LayerCache::Linear(live) = &caches[layer] else {
                return Err(Error::from_reason(format!(
                    "GDN boundary snapshot: layer {layer} is not linear"
                )));
            };
            let (Some(conv), Some(state)) = (live.get(0), live.get(1)) else {
                return Err(Error::from_reason(format!(
                    "GDN boundary snapshot: layer {layer} has no state"
                )));
            };
            let layer_tape = tape.get(layer).and_then(Option::as_ref).ok_or_else(|| {
                Error::from_reason(format!(
                    "GDN boundary snapshot: layer {layer} has no verify tape"
                ))
            })?;
            let replay = GdnLayerTape {
                kernel: settle_kernel_tape(
                    &layer_tape.kernel.k,
                    &layer_tape.kernel.v,
                    &layer_tape.kernel.g,
                    &layer_tape.kernel.beta,
                    self.tiled_heads,
                )?,
                qkv: layer_tape.qkv.clone(),
                conv_kernel_dim: conv.shape_at(1)? as i32 + 1,
            };
            let dst = snapped[layer].as_arrays_cache_mut().ok_or_else(|| {
                Error::from_reason("GDN boundary snapshot: destination not linear")
            })?;
            replay.replay_into(dst, Some(conv), Some(state), prefix_rows)?;
            if let Some(c) = dst.get(0) {
                to_eval.push(c.clone());
            }
            if let Some(s) = dst.get(1) {
                to_eval.push(s.clone());
            }
        }
        if !to_eval.is_empty() {
            let refs: Vec<&MxArray> = to_eval.iter().collect();
            MxArray::eval_arrays(&refs)?;
        }
        Ok(snapped)
    }

    /// Point every packed layer's cache slots at its blob rows (Metal) or
    /// stored base-cell arrays (CUDA).
    pub fn apply_views(&self, caches: &mut [Qwen3_5LayerCache]) -> Result<()> {
        if let Some(cells) = &self.cuda_cells {
            for (row, &layer) in self.layers.iter().enumerate() {
                let arrays = caches
                    .get_mut(layer)
                    .and_then(Qwen3_5LayerCache::as_arrays_cache_mut)
                    .ok_or_else(|| {
                        Error::from_reason(format!(
                            "GDN blob layer {layer} is not a linear cache slot"
                        ))
                    })?;
                let (conv, rec) = &cells[row];
                arrays.set(0, conv.clone())?;
                arrays.set(1, rec.clone())?;
            }
            return Ok(());
        }
        for (row, &layer) in self.layers.iter().enumerate() {
            let arrays = caches
                .get_mut(layer)
                .and_then(Qwen3_5LayerCache::as_arrays_cache_mut)
                .ok_or_else(|| {
                    Error::from_reason(format!("GDN blob layer {layer} is not a linear cache slot"))
                })?;
            let row = row as i64;
            arrays.set(0, self.conv.slice_axis(0, row, row + 1)?)?;
            arrays.set(1, self.recurrent.slice_axis(0, row, row + 1)?)?;
        }
        Ok(())
    }
}

/// The live slots after a verify of `written` (a [`GdnStateBlobs::verify_cell`]):
/// its conv history and state, in the lane's other cell.
pub fn adopt_verify_cell(live: &mut ArraysCache, written: &ArraysCache) -> Result<()> {
    for index in 0..2 {
        if let Some(array) = written.get(index) {
            live.set(index, array.clone())?;
        }
    }
    Ok(())
}

/// One lane of a verify wave: its own cache slots, its own two cells and
/// pending tape, and its per-layer tape. A lane owns its slots outright;
/// [`gdn_wave_layer`] refuses two lanes on one cell pair.
pub struct GdnWaveCells<'a> {
    pub caches: &'a mut [Qwen3_5LayerCache],
    pub blobs: &'a GdnStateBlobs,
    pub tape: &'a mut [Option<GdnLayerTape>],
}

/// Linear layer `layer` (blob row `row`) of a verify wave, `x` `[N, T, H]`:
/// each lane's verify cell from its own slots and blobs, one
/// [`GatedDeltaNet::forward_wave`], then each lane's slots and tape take its
/// own results. On an error no lane's slots or tape change. With
/// `residual` the output is the whole hidden state
/// ([`GatedDeltaNet::forward_wave`]).
pub fn gdn_wave_layer(
    gdn: &GatedDeltaNet,
    x: &MxArray,
    layer: usize,
    row: usize,
    lanes: &mut [GdnWaveCells<'_>],
    residual: Option<&MxArray>,
) -> Result<MxArray> {
    for (i, lane) in lanes.iter().enumerate() {
        if lane.blobs.layers.get(row) != Some(&layer) || lane.tape.len() <= layer {
            return Err(Error::from_reason(format!(
                "GDN wave: lane {i} has no blob row {row} for layer {layer}"
            )));
        }
        if lanes[..i]
            .iter()
            .any(|peer| std::ptr::eq(peer.blobs, lane.blobs))
        {
            return Err(Error::from_reason(format!(
                "GDN wave: lane {i} shares a peer's cells"
            )));
        }
    }
    if lanes.is_empty() {
        return Err(Error::from_reason("GDN wave: no lanes"));
    }
    let mut cells = Vec::with_capacity(lanes.len());
    for (i, lane) in lanes.iter_mut().enumerate() {
        let live = lane
            .caches
            .get_mut(layer)
            .and_then(Qwen3_5LayerCache::as_arrays_cache_mut)
            .ok_or_else(|| {
                Error::from_reason(format!("GDN wave: lane {i} layer {layer} has no GDN slot"))
            })?;
        cells.push(lane.blobs.verify_cell(live, row)?);
    }
    let mut tapes: Vec<Option<GdnLayerTape>> = vec![None; lanes.len()];
    let out = {
        let mut wave: Vec<GdnWaveLane<'_>> = cells
            .iter_mut()
            .zip(tapes.iter_mut())
            .map(|(cell, tape)| GdnWaveLane { cell, tape })
            .collect();
        gdn.forward_wave(x, &mut wave, residual)?
    };
    for ((lane, cell), tape) in lanes.iter_mut().zip(&cells).zip(tapes) {
        if let Some(live) = lane
            .caches
            .get_mut(layer)
            .and_then(Qwen3_5LayerCache::as_arrays_cache_mut)
        {
            adopt_verify_cell(live, cell)?;
        }
        lane.tape[layer] = tape;
    }
    Ok(out)
}

/// The replay tape of a pending row: `gated_delta_replay` maps value head
/// `hv` to key head `hv % Hk`, so grouped compact keys are expanded to one
/// per value head first. The replay never reads `q`.
fn settle_kernel_tape(
    k: &MxArray,
    v: &MxArray,
    g: &MxArray,
    beta: &MxArray,
    tiled_heads: bool,
) -> Result<GdnKernelTape> {
    let (hk, hv) = (k.shape_at(2)?, v.shape_at(2)?);
    let expand = !tiled_heads && hk < hv;
    let k = if expand {
        k.repeat((hv / hk) as i32, 2)?
    } else {
        k.clone()
    };
    Ok(GdnKernelTape {
        q: k.clone(),
        k,
        v: v.clone(),
        g: g.clone(),
        beta: beta.clone(),
        tiled_heads,
    })
}

/// What a DFlash2 stepper test records of its lane's GDN cells, and the
/// two oracles its finished cells must equal.
#[cfg(feature = "test-hooks")]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub mod trace {
    use super::*;
    use crate::models::qwen3_5::arrays_cache::ArraysCache;
    use crate::models::qwen3_5::gated_delta::{
        GdnPrologue, GdnTail, gated_delta_fused_complete_deferred,
    };

    /// `(conv [1, K-1, W], state [1, Hv, Dv, Dk])` of every packed layer.
    pub type Cells = Vec<(MxArray, MxArray)>;

    pub struct GdnTrace {
        pub layers: Vec<usize>,
        pub tiled: bool,
        /// The packed cells at `begin_dspark_decode`.
        pub start: Cells,
        /// Every cycle's verify tape and keep.
        pub cycles: Vec<(Vec<Option<GdnLayerTape>>, usize)>,
        /// The cells and pending fold inputs right before `finish`.
        pub before: Cells,
        pub pending: Vec<[MxArray; 6]>,
        /// The cells after `finish`.
        pub after: Cells,
    }

    impl GdnTrace {
        pub fn begin(blobs: &GdnStateBlobs, caches: &[Qwen3_5LayerCache]) -> Self {
            Self {
                layers: blobs.layers.clone(),
                tiled: blobs.tiled_heads,
                start: cells(caches, &blobs.layers),
                cycles: Vec::new(),
                before: Vec::new(),
                pending: Vec::new(),
                after: Vec::new(),
            }
        }

        pub fn before_finish(&mut self, blobs: &GdnStateBlobs, caches: &[Qwen3_5LayerCache]) {
            self.before = cells(caches, &self.layers);
            self.pending = (0..self.layers.len())
                .map(|row| blobs.pending(row).unwrap().map(MxArray::clone))
                .collect();
        }
    }

    /// Owned copies (the blob rows are written in place later).
    pub fn cells(caches: &[Qwen3_5LayerCache], layers: &[usize]) -> Cells {
        layers
            .iter()
            .map(|&layer| {
                let Qwen3_5LayerCache::Linear(arrays) = &caches[layer] else {
                    panic!("layer {layer} is not linear");
                };
                let copy = |slot: usize| {
                    let x = arrays.get(slot).unwrap().deep_copy().unwrap();
                    x.eval();
                    x
                };
                (copy(0), copy(1))
            })
            .collect()
    }

    fn expanded(k: &MxArray, v: &MxArray, tiled: bool) -> MxArray {
        let (hk, hv) = (k.shape_at(2).unwrap(), v.shape_at(2).unwrap());
        if tiled || hk == hv {
            k.clone()
        } else {
            k.repeat((hv / hk) as i32, 2).unwrap()
        }
    }

    /// The frontier without any fold: every cycle's kept rows replayed from
    /// the start cells (`GdnLayerTape::replay_into`, the T=1 law).
    pub fn replay_chain(trace: &GdnTrace) -> Cells {
        let mut cells = trace.start.clone();
        for (tape, keep) in &trace.cycles {
            for (row, &layer) in trace.layers.iter().enumerate() {
                let t = tape[layer].as_ref().expect("verify tape");
                let k = expanded(&t.kernel.k, &t.kernel.v, trace.tiled);
                let replay = GdnLayerTape {
                    kernel: GdnKernelTape {
                        q: k.clone(),
                        k,
                        v: t.kernel.v.clone(),
                        g: t.kernel.g.clone(),
                        beta: t.kernel.beta.clone(),
                        tiled_heads: trace.tiled,
                    },
                    qkv: t.qkv.clone(),
                    conv_kernel_dim: 4,
                };
                let mut arrays = ArraysCache::new(2);
                replay
                    .replay_into(&mut arrays, Some(&cells[row].0), Some(&cells[row].1), *keep)
                    .unwrap();
                cells[row] = (
                    arrays.get(0).unwrap().clone(),
                    arrays.get(1).unwrap().clone(),
                );
            }
        }
        cells
    }

    /// Splash's fold itself: the deferred kernel over the pending tape from
    /// the cells before `finish` (a zero window, fresh destinations). Its
    /// state and history do not read the window.
    pub fn kernel_fold(trace: &GdnTrace) -> Cells {
        trace
            .before
            .iter()
            .zip(&trace.pending)
            .map(|((conv, state), pending)| {
                let (w, hv) = (conv.shape_at(2).unwrap(), state.shape_at(1).unwrap());
                let zeros = |shape: &[i64], dtype| MxArray::zeros(shape, Some(dtype)).unwrap();
                let (qkv, gate) = (
                    zeros(&[1, 8, w], DType::BFloat16),
                    zeros(&[1, 8, hv], DType::BFloat16),
                );
                let (taps, heads) = (zeros(&[w, 4], DType::Float32), zeros(&[hv], DType::Float32));
                let z = zeros(&[1, 8, hv * 128], DType::BFloat16);
                let norm = MxArray::ones(&[128], Some(DType::BFloat16)).unwrap();
                let history = conv.squeeze(Some(&[0])).unwrap();
                let out = gated_delta_fused_complete_deferred(
                    &GdnPrologue {
                        qkv: &qkv,
                        a: &gate,
                        b: &gate,
                        conv: &taps,
                        history: &history,
                        scale: &heads,
                        dt_bias: &heads,
                        history_dst: None,
                    },
                    state,
                    &GdnTail {
                        z: &z,
                        norm_weight: &norm,
                        eps: 1e-6,
                        state_dst: None,
                    },
                    false,
                    [
                        &pending[0],
                        &pending[1],
                        &pending[2],
                        &pending[3],
                        &pending[4],
                        &pending[5],
                    ],
                    trace.tiled,
                )
                .expect("deferred kernel");
                (out.history, out.state)
            })
            .collect()
    }

    fn bits(x: &MxArray) -> Vec<u32> {
        let f = x.astype(DType::Float32).unwrap();
        f.eval();
        f.to_float32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    pub fn assert_cells(got: &Cells, want: &Cells, tag: &str) {
        assert_eq!(got.len(), want.len(), "{tag}: layers");
        for (row, ((gc, gs), (wc, ws))) in got.iter().zip(want).enumerate() {
            assert!(bits(gc) == bits(wc), "{tag}: conv history of row {row}");
            assert!(bits(gs) == bits(ws), "{tag}: recurrent state of row {row}");
        }
    }
}
