//! What the DFlash2 draft reads of the target: after each tapped layer
//! completes, the mean of its hyper-connection streams, summed in fp32 in
//! stream order and stored as bf16 (Splash `addStreamCapture`,
//! `runtime/model/Qwen4ExpTarget.cpp:54-65`, kernel
//! `hyper_connection_stream_mean`, `runtime/metal/kernels/shared/hyper_connection.metal:278-289`).
//! A pass's evaluation list does not change; its taps are evaluated right
//! after it.
use super::*;

/// Which activation of each tapped layer `l` the draft reads:
/// - `StreamMean`: mean of layer `l`'s post-layer hyper-connection streams
///   (Qwen3.8-Flash-Next, 48L / 2560H).
/// - `NextAttnMix`: layer `l + 1`'s `attn_hyper_connection` mix output
///   (RadixArk `Qwen4-35B-A3B-Dflash2`, 40L / 2048H).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TapMode {
    StreamMean,
    NextAttnMix,
}

/// Whether a target of config `c` pairs with a DFlash2 draft trained on
/// layer `l + 1`'s `attn_hyper_connection` mix output instead of layer `l`'s
/// stream mean (`Qwen4-35B-A3B`: 40 layers, hidden 2048).
pub fn draft_reads_next_mix(c: &Config) -> bool {
    c.num_hidden_layers == 40 && c.hidden_size == 2048
}

impl TapMode {
    pub fn for_config(c: &Config) -> Self {
        if draft_reads_next_mix(c) {
            Self::NextAttnMix
        } else {
            Self::StreamMean
        }
    }
}

/// Ensure a tapped hidden tensor is stored as BF16 without copying when it is
/// already BF16.
pub(super) fn to_bf16(x: &MxArray) -> Result<MxArray> {
    if x.dtype()? == DType::BFloat16 {
        Ok(x.clone())
    } else {
        x.astype(DType::BFloat16)
    }
}

/// The taps of one finished pass.
#[derive(Clone)]
pub struct TappedRows {
    /// The sequence row of the pass's first row.
    pub first: usize,
    /// One `[1, rows, hidden]` bf16 array per tapped layer, in tap order.
    pub hidden: Vec<MxArray>,
}

impl TappedRows {
    pub fn rows(&self) -> Result<usize> {
        Ok(self.hidden[0].shape_at(1)? as usize)
    }
}

/// The tapped layers, the pass in flight and the finished passes since the
/// last take. Finished passes cover consecutive rows: a pass that starts at
/// row `r` drops what earlier passes recorded from `r` on (a replay, or rows
/// a verify commit rolled back).
pub struct HiddenTaps {
    layers: Vec<usize>,
    mode: TapMode,
    running: Vec<Option<MxArray>>,
    passes: Vec<TappedRows>,
    /// Rows before the newest finished row's last `keep` are dropped with
    /// their records: a lazy tap holds its whole layer output alive.
    keep: Option<usize>,
    /// Optional row cutoff: prefill chunks ending at or before this row skip
    /// tapping completely (zero wasted `stream_mean` compute/memory on early
    /// chunks outside the draft sliding window).
    skip_before_row: Option<usize>,
    pass_skipped: bool,
}

impl HiddenTaps {
    #[allow(dead_code)]
    pub(super) fn new(layers: &[usize], num_layers: usize) -> Result<Self> {
        Self::new_with_mode(layers, num_layers, TapMode::StreamMean)
    }

    pub fn new_with_mode(layers: &[usize], num_layers: usize, mode: TapMode) -> Result<Self> {
        let out_of_range = match mode {
            TapMode::StreamMean => layers.iter().any(|&layer| layer >= num_layers),
            TapMode::NextAttnMix => layers.iter().any(|&layer| layer + 1 >= num_layers),
        };
        if layers.is_empty() || layers.windows(2).any(|pair| pair[0] >= pair[1]) || out_of_range {
            let bound = match mode {
                TapMode::StreamMean => num_layers,
                TapMode::NextAttnMix => num_layers.saturating_sub(1),
            };
            return Err(Error::from_reason(format!(
                "Qwen4 hidden taps {layers:?} are not ascending layers below {bound} (mode={mode:?}, num_layers={num_layers})"
            )));
        }
        Ok(Self {
            layers: layers.to_vec(),
            mode,
            running: vec![None; layers.len()],
            passes: Vec::new(),
            keep: None,
            skip_before_row: None,
            pass_skipped: false,
        })
    }

    pub(super) fn layers(&self) -> &[usize] {
        &self.layers
    }

    pub(super) fn mode(&self) -> TapMode {
        self.mode
    }

    pub fn needs_next_mix_tap(&self, layer: usize) -> bool {
        !self.pass_skipped
            && self.mode == TapMode::NextAttnMix
            && layer > 0
            && self.layers.contains(&(layer - 1))
    }

    /// Keep the records of the last `rows` finished rows only; `None` keeps
    /// every record until the next take.
    pub(super) fn keep_rows(&mut self, rows: Option<usize>) {
        self.keep = rows;
    }

    pub(super) fn keep(&self) -> Option<usize> {
        self.keep
    }

    /// Skip tapping passes whose end row is `<= cutoff`; `None` disables skipping.
    pub(super) fn set_skip_before_row(&mut self, row: Option<usize>) {
        self.skip_before_row = row;
    }

    pub(super) fn skip_before_row(&self) -> Option<usize> {
        self.skip_before_row
    }

    /// A pass starts at its first layer.
    pub fn begin(&mut self) {
        self.running.iter_mut().for_each(|tap| *tap = None);
        self.pass_skipped = false;
    }

    /// A prefill pass over `[first, end)` starts at its first layer.
    pub(super) fn begin_for_range(&mut self, _first: usize, end: usize) {
        self.running.iter_mut().for_each(|tap| *tap = None);
        self.pass_skipped = self.skip_before_row.is_some_and(|cutoff| end <= cutoff);
    }

    /// Suspend an in-flight pass's running taps (for resumable prefill pause).
    pub(super) fn pause(&mut self) -> (Vec<Option<MxArray>>, bool) {
        let running = std::mem::replace(&mut self.running, vec![None; self.layers.len()]);
        let skipped = std::mem::take(&mut self.pass_skipped);
        (running, skipped)
    }

    /// Restore a paused pass's running taps.
    pub(super) fn resume(&mut self, running: Vec<Option<MxArray>>, pass_skipped: bool) {
        if running.len() == self.layers.len() {
            self.running = running;
            self.pass_skipped = pass_skipped;
        }
    }

    /// Layer `layer` of the pass in flight finished: `outputs` are its
    /// residual streams `[1, rows, hc * hidden]`, in row order. A layer run
    /// again (a replay) replaces what the earlier run tapped. No-op in
    /// [`TapMode::NextAttnMix`].
    pub fn tap(
        &mut self,
        layer: usize,
        outputs: &[MxArray],
        hc: usize,
        hidden: usize,
    ) -> Result<()> {
        if self.pass_skipped || self.mode != TapMode::StreamMean {
            return Ok(());
        }
        let Some(slot) = self.layers.iter().position(|&l| l == layer) else {
            return Ok(());
        };
        let means = outputs
            .iter()
            .map(|x| stream_mean(x, hc, hidden))
            .collect::<Result<Vec<_>>>()?;
        self.running[slot] = Some(match means.as_slice() {
            [one] => one.clone(),
            _ => MxArray::concatenate_many(means.iter().collect(), Some(1))?,
        });
        Ok(())
    }

    /// Layer `layer` of the pass in flight computed its `attn_hyper_connection`
    /// mix output `mixed` (`[1, rows, hidden]`). In [`TapMode::NextAttnMix`],
    /// stores BF16 `mixed` at the slot whose target layer is `layer - 1`.
    /// No-op in [`TapMode::StreamMean`] or at `layer == 0`.
    pub fn tap_mix(&mut self, layer: usize, mixed: &MxArray) -> Result<()> {
        if self.pass_skipped || self.mode != TapMode::NextAttnMix || layer == 0 {
            return Ok(());
        }
        let Some(slot) = self.layers.iter().position(|&l| l + 1 == layer) else {
            return Ok(());
        };
        self.running[slot] = Some(to_bf16(mixed)?);
        Ok(())
    }

    /// The pass in flight, whose first row is sequence row `first`, ran its
    /// last layer.
    pub fn finish(&mut self, first: usize) -> Result<()> {
        if self.pass_skipped {
            self.pass_skipped = false;
            return Ok(());
        }
        let hidden = self
            .running
            .iter()
            .zip(&self.layers)
            .map(|(tap, &layer)| {
                tap.clone().ok_or_else(|| {
                    Error::from_reason(format!("Qwen4 hidden tap at layer {layer} was not taken"))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        while self.passes.last().is_some_and(|pass| pass.first >= first) {
            self.passes.pop();
        }
        if let Some(last) = self.passes.last_mut() {
            let keep = first - last.first;
            if last.rows()? > keep {
                for tap in &mut last.hidden {
                    *tap = tap.slice_axis(1, 0, keep as i64)?;
                }
            }
        }
        let rows = hidden[0].shape_at(1)? as usize;
        if rows > 1 {
            // Only single-token decode passes (`decode_layers_head` ->
            // `replay_from_layer`) replay from an interior layer without
            // calling `begin()`. Drop `running` clones after multi-row passes
            // so oversized prefill tap buffers can be freed immediately after
            // tail-slicing and pass-end eval.
            self.running.iter_mut().for_each(|tap| *tap = None);
        }
        let end = first + rows;
        self.passes.push(TappedRows { first, hidden });
        if let Some(keep) = self.keep {
            let mut floor = end.saturating_sub(keep);
            if let Some(skip_before) = self.skip_before_row {
                floor = floor.min(skip_before);
            }
            let mut dropped = 0;
            for pass in &self.passes {
                if pass.first + pass.rows()? > floor {
                    break;
                }
                dropped += 1;
            }
            self.passes.drain(..dropped);
            // Tail-slice the oldest surviving pass only when retained rows exceed
            // `keep + MAX_PREFILL_CHUNK` (matching `DraftPrice::of`'s `kept_taps`
            // overhang cap). Oversized 2048/4096/8192-row prefill passes are trimmed
            // down to `keep` rows (releasing the oversized backing buffer via
            // `deep_copy`), while `<= MAX_PREFILL_CHUNK` prefill chunks and
            // speculative verify passes (including small `sliding_window = 8` test
            // drafts where `verify_rows = 8 > keep = 7`) are left intact so anchor
            // rows are never dropped before verify commit.
            let max_retained = keep.saturating_add(super::super::MAX_PREFILL_CHUNK);
            let multiple_passes = self.passes.len() > 1;
            if let Some(oldest) = self.passes.first_mut()
                && oldest.first < floor
                && end.saturating_sub(oldest.first) > max_retained
            {
                let oldest_rows = oldest.rows()?;
                let trim = floor - oldest.first;
                if trim > 0 && trim < oldest_rows {
                    let sources_ready =
                        multiple_passes && oldest.hidden.iter().all(MxArray::is_available);
                    let mut sliced = Vec::with_capacity(oldest.hidden.len());
                    for tap in &oldest.hidden {
                        sliced.push(
                            tap.slice_axis(1, trim as i64, oldest_rows as i64)?
                                .deep_copy()?,
                        );
                    }
                    oldest.hidden = sliced;
                    oldest.first += trim;
                    if sources_ready {
                        let refs: Vec<&MxArray> = oldest.hidden.iter().collect();
                        MxArray::async_eval_arrays_with_context(&refs, "qwen4::taps::trim_oldest")?;
                    }
                }
            }
        }
        // Every pass-end flush/eval (`prefill_group_inner`, `decode_layers`,
        // `verify_chunk`, `verify_lanes`, `check_device_pass`, and direct-mode
        // device routes) includes `last_pass_arrays()`, so no extra submit is
        // needed here (avoids a duplicate `async_eval` graph split).
        Ok(())
    }

    /// Tapped arrays of the newest finished pass, for end-of-pass synchronization.
    pub(super) fn last_pass_arrays(&self) -> &[MxArray] {
        self.passes
            .last()
            .map_or(&[], |pass| pass.hidden.as_slice())
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub(super) fn passes(&self) -> &[TappedRows] {
        &self.passes
    }

    /// Bytes of the finished passes' records (excluding in-flight `running` taps).
    pub(super) fn passes_bytes(&self) -> u64 {
        self.passes
            .iter()
            .flat_map(|pass| &pass.hidden)
            .map(|tap| tap.nbytes() as u64)
            .sum()
    }

    /// Bytes of the running taps and the finished passes' records.
    pub(super) fn held_bytes(&self) -> u64 {
        self.running
            .iter()
            .flatten()
            .chain(self.passes.iter().flat_map(|pass| &pass.hidden))
            .map(|tap| tap.nbytes() as u64)
            .sum()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn keep_rows_for_test(&mut self, rows: Option<usize>) {
        self.keep_rows(rows);
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn set_skip_before_row_for_test(&mut self, row: Option<usize>) {
        self.set_skip_before_row(row);
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn held_bytes_for_test(&self) -> u64 {
        self.held_bytes()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn passes_bytes_for_test(&self) -> u64 {
        self.passes_bytes()
    }

    /// The finished passes since the last take.
    pub fn take(&mut self) -> Vec<TappedRows> {
        std::mem::take(&mut self.passes)
    }

    /// The decoder dropped its sequence.
    pub(super) fn clear(&mut self) {
        self.begin();
        self.passes.clear();
        self.skip_before_row = None;
    }
}

/// `[1, rows, hidden]` bf16: the mean of the `hc` streams of `x`
/// (`[1, rows, hc * hidden]`, stream `s` at columns `s * hidden..`), its
/// fp32 sum taken in stream order.
pub(super) fn stream_mean(x: &MxArray, hc: usize, hidden: usize) -> Result<MxArray> {
    #[cfg(any(test, feature = "test-hooks"))]
    STREAM_MEANS.with(|n| n.set(n.get() + 1));
    if hc == 4 && x.dtype()? == DType::BFloat16 {
        if super::super::cuda_qwen4_fast_enabled() {
            if matches!(hidden, 2048 | 2560)
                && let Some(out) = crate::kernels::qwen4::stream_mean_cuda(x)?
            {
                return Ok(out);
            }
        } else if hidden > 0
            && hidden.is_multiple_of(8)
            && crate::engine::persistence::compiled_forward_backend_available()
            && let Some(out) = crate::kernels::qwen4::metal::stream_mean_bf16(x)?
        {
            return Ok(out);
        }
    }
    let stream = |s: usize| {
        x.slice_axis(2, (s * hidden) as i64, ((s + 1) * hidden) as i64)?
            .astype(DType::Float32)
    };
    let mut sum = stream(0)?;
    for s in 1..hc {
        sum = sum.add(&stream(s)?)?;
    }
    sum.div_scalar(hc as f64)?.astype(DType::BFloat16)
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static STREAM_MEANS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Test-only: the stream means built on this thread.
#[cfg(any(test, feature = "test-hooks"))]
pub fn stream_means() -> u64 {
    STREAM_MEANS.with(std::cell::Cell::get)
}
