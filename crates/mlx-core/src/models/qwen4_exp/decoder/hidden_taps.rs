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
pub(in super::super) enum TapMode {
    StreamMean,
    NextAttnMix,
}

/// Whether a target of config `c` pairs with a DFlash2 draft trained on
/// layer `l + 1`'s `attn_hyper_connection` mix output instead of layer `l`'s
/// stream mean (`Qwen4-35B-A3B`: 40 layers, hidden 2048).
pub(in super::super) fn draft_reads_next_mix(c: &Config) -> bool {
    c.num_hidden_layers == 40 && c.hidden_size == 2048
}

impl TapMode {
    pub(in super::super) fn for_config(c: &Config) -> Self {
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
pub(in super::super) struct TappedRows {
    /// The sequence row of the pass's first row.
    pub(in super::super) first: usize,
    /// One `[1, rows, hidden]` bf16 array per tapped layer, in tap order.
    pub(in super::super) hidden: Vec<MxArray>,
}

impl TappedRows {
    pub(in super::super) fn rows(&self) -> Result<usize> {
        Ok(self.hidden[0].shape_at(1)? as usize)
    }
}

/// The tapped layers, the pass in flight and the finished passes since the
/// last take. Finished passes cover consecutive rows: a pass that starts at
/// row `r` drops what earlier passes recorded from `r` on (a replay, or rows
/// a verify commit rolled back).
pub(super) struct HiddenTaps {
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

    pub(super) fn new_with_mode(
        layers: &[usize],
        num_layers: usize,
        mode: TapMode,
    ) -> Result<Self> {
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

    pub(super) fn needs_next_mix_tap(&self, layer: usize) -> bool {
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

    /// Skip tapping passes whose end row is `<= cutoff`; `None` disables skipping.
    pub(super) fn set_skip_before_row(&mut self, row: Option<usize>) {
        self.skip_before_row = row;
    }

    /// A pass starts at its first layer.
    pub(super) fn begin(&mut self) {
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
    pub(super) fn tap(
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
    pub(super) fn tap_mix(&mut self, layer: usize, mixed: &MxArray) -> Result<()> {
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
    pub(super) fn finish(&mut self, first: usize) -> Result<()> {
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
        let end = first + hidden[0].shape_at(1)? as usize;
        self.passes.push(TappedRows { first, hidden });
        if let Some(keep) = self.keep {
            let floor = end.saturating_sub(keep);
            let mut dropped = 0;
            for pass in &self.passes {
                if pass.first + pass.rows()? > floor {
                    break;
                }
                dropped += 1;
            }
            self.passes.drain(..dropped);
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

    #[cfg(test)]
    pub(super) fn passes(&self) -> &[TappedRows] {
        &self.passes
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

    /// The finished passes since the last take.
    pub(super) fn take(&mut self) -> Vec<TappedRows> {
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
    #[cfg(test)]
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

#[cfg(test)]
thread_local! {
    static STREAM_MEANS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Test-only: the stream means built on this thread.
#[cfg(test)]
pub(in super::super) fn stream_means() -> u64 {
    STREAM_MEANS.with(std::cell::Cell::get)
}

#[cfg(test)]
mod next_attn_mix_tests {
    use super::*;
    use crate::models::qwen3_5::verify_tree::VerifyTree;
    use crate::models::qwen4_exp::{memory, paged, tests as q4_tests};

    fn assert_taps_exact(actual: &[MxArray], expected: &[MxArray], ctx: &str) {
        assert_eq!(actual.len(), expected.len(), "{ctx}: tap count mismatch");
        for (slot, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                a.dtype().unwrap(),
                DType::BFloat16,
                "{ctx} slot {slot} dtype"
            );
            assert_eq!(
                a.shape().unwrap().as_ref(),
                e.shape().unwrap().as_ref(),
                "{ctx} slot {slot} shape"
            );
            let af = a.astype(DType::Float32).unwrap().to_float32().unwrap();
            let ef = e.astype(DType::Float32).unwrap().to_float32().unwrap();
            let mut max_diff = 0.0_f32;
            for (&x, &y) in af.iter().zip(ef.iter()) {
                max_diff = max_diff.max((x - y).abs());
            }
            assert!(
                max_diff <= 1e-2,
                "{ctx} slot {slot}: max_diff={max_diff} exceeds BF16 tolerance"
            );
        }
    }

    #[test]
    fn tap_mode_selection_validation_and_noop_guards() {
        let mut c35b = memory::flash_next_config();
        assert!(!draft_reads_next_mix(&c35b));
        assert_eq!(TapMode::for_config(&c35b), TapMode::StreamMean);

        c35b.num_hidden_layers = 40;
        c35b.hidden_size = 2048;
        assert!(draft_reads_next_mix(&c35b));
        assert_eq!(TapMode::for_config(&c35b), TapMode::NextAttnMix);

        // NextAttnMix rejects `layer + 1 >= num_layers` while StreamMean allows `num_layers - 1`.
        assert!(HiddenTaps::new_with_mode(&[1, 39], 40, TapMode::StreamMean).is_ok());
        assert!(HiddenTaps::new_with_mode(&[1, 39], 40, TapMode::NextAttnMix).is_err());
        let mut taps = HiddenTaps::new_with_mode(&[0, 2], 4, TapMode::NextAttnMix).unwrap();
        assert!(!taps.needs_next_mix_tap(0));
        assert!(taps.needs_next_mix_tap(1));
        assert!(!taps.needs_next_mix_tap(2));
        assert!(taps.needs_next_mix_tap(3));

        // `tap()` is a no-op in `NextAttnMix` (0 stream_mean calls), and `tap_mix()` at layer 0 is a no-op.
        let before = stream_means();
        taps.begin();
        let dummy_stream = MxArray::ones(&[1, 2, 16], Some(DType::BFloat16)).unwrap();
        taps.tap(0, std::slice::from_ref(&dummy_stream), 4, 4)
            .unwrap();
        taps.tap(2, std::slice::from_ref(&dummy_stream), 4, 4)
            .unwrap();
        assert_eq!(
            stream_means(),
            before,
            "NextAttnMix must never call stream_mean"
        );
        let mix_a = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4]).unwrap();
        let mix_b = MxArray::from_float32(&[5.0, 6.0, 7.0, 8.0], &[1, 1, 4]).unwrap();
        taps.tap_mix(0, &mix_a).unwrap(); // no-op
        taps.tap_mix(1, &mix_a).unwrap(); // slot 0 (layer 0 -> layer 1 mix)
        taps.tap_mix(3, &mix_b).unwrap(); // slot 1 (layer 2 -> layer 3 mix)
        taps.finish(0).unwrap();
        let taken = taps.take();
        assert_eq!(taken.len(), 1);
        assert_eq!(taken[0].hidden[0].dtype().unwrap(), DType::BFloat16);
        assert_eq!(
            taken[0].hidden[0]
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .as_ref(),
            &[1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(
            taken[0].hidden[1]
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .as_ref(),
            &[5.0, 6.0, 7.0, 8.0]
        );
    }

    #[test]
    fn next_attn_mix_parity_across_prefill_ar_verify_lanes_and_tree() {
        let tap_layers = &[0usize, 2usize];
        let prompt: Vec<u32> = vec![1, 2, 3, 4, 5, 6];
        let step_tokens: Vec<u32> = vec![7, 8, 9, 10];
        let all_tokens: Vec<u32> = prompt.iter().chain(&step_tokens).copied().collect();

        let flat_tiny = || -> Decoder {
            let (mut d, _) = q4_tests::tiny_decoder();
            d.paged = None;
            d
        };

        // Reference: AR single-token stepping with `TapMode::NextAttnMix` on every token
        // produces exact `[1, T, H]` taps for slots 0 (layer 1 mix) and 1 (layer 3 mix)
        // with ZERO `stream_mean` invocations.
        let mut ar_ref = flat_tiny();
        ar_ref
            .set_hidden_taps_with_mode(Some(tap_layers), TapMode::NextAttnMix)
            .unwrap();
        let before_sm = stream_means();
        for &tok in &all_tokens {
            let _ = ar_ref.step(tok).unwrap();
        }
        assert_eq!(
            stream_means(),
            before_sm,
            "NextAttnMix AR decode must never invoke stream_mean"
        );
        let ar_passes = ar_ref.take_hidden_taps();
        assert_eq!(ar_passes.len(), all_tokens.len());
        let concat_taps = |passes: &[TappedRows]| -> Vec<MxArray> {
            (0..tap_layers.len())
                .map(|slot| {
                    let parts: Vec<&MxArray> = passes.iter().map(|p| &p.hidden[slot]).collect();
                    MxArray::concatenate_many(parts, Some(1)).unwrap()
                })
                .collect()
        };
        let full_ref = concat_taps(&ar_passes);
        let slice_ref = |lo: i64, hi: i64| -> Vec<MxArray> {
            full_ref
                .iter()
                .map(|a| a.slice_axis(1, lo, hi).unwrap())
                .collect()
        };

        // Sanity: `NextAttnMix` captures a DIFFERENT activation from `StreamMean`
        // (layer `l + 1`'s `attn_hyper_connection` mix output, not layer `l`'s stream mean).
        let mut sm_dec = flat_tiny();
        sm_dec
            .set_hidden_taps_with_mode(Some(tap_layers), TapMode::StreamMean)
            .unwrap();
        let _ = sm_dec.prefill_chunk(&all_tokens, None, false).unwrap();
        let sm_taps = sm_dec.take_hidden_taps();
        let sm_f32 = sm_taps[0].hidden[0]
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let mix_f32 = full_ref[0]
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let max_mode_diff = sm_f32
            .iter()
            .zip(mix_f32.iter())
            .fold(0.0_f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(
            max_mode_diff > 1e-3,
            "NextAttnMix must differ from StreamMean (max_mode_diff={max_mode_diff})"
        );

        // 1. Single-window prefill (`prefill_chunk`) matches AR reference.
        let mut prefill_single = flat_tiny();
        prefill_single
            .set_hidden_taps_with_mode(Some(tap_layers), TapMode::NextAttnMix)
            .unwrap();
        let _ = prefill_single
            .prefill_chunk(&all_tokens, None, false)
            .unwrap();
        let single_taps = prefill_single.take_hidden_taps();
        assert_eq!(single_taps.len(), 1);
        assert_taps_exact(&single_taps[0].hidden, &full_ref, "single-window prefill");

        // 2. Multi-window prefill group (`prefill_group` over two windows) matches AR reference.
        let mut prefill_grp = flat_tiny();
        prefill_grp
            .set_hidden_taps_with_mode(Some(tap_layers), TapMode::NextAttnMix)
            .unwrap();
        let _ = prefill_grp
            .prefill_group(&[&all_tokens[..5], &all_tokens[5..]], &[], false, false)
            .unwrap();
        let grp_taps = prefill_grp.take_hidden_taps();
        assert_eq!(grp_taps.len(), 1);
        assert_taps_exact(&grp_taps[0].hidden, &full_ref, "multi-window prefill group");

        // 3. Resumable prefill pass matches AR reference.
        let mut resumable = flat_tiny();
        resumable
            .set_hidden_taps_with_mode(Some(tap_layers), TapMode::NextAttnMix)
            .unwrap();
        let mut outcome = resumable
            .begin_resumable_prefill_pass(&all_tokens, &[], false, 0.0001)
            .unwrap();
        while let ResumablePrefillOutcome::Paused(run) = outcome {
            outcome = resumable.step_resumable_prefill_pass(run, 0.0001).unwrap();
        }
        let res_taps = resumable.take_hidden_taps();
        assert_eq!(res_taps.len(), 1);
        assert_taps_exact(&res_taps[0].hidden, &full_ref, "resumable prefill");

        // 4. Single-lane `verify_chunk` matches AR reference on `step_tokens`.
        let mut verify_dec = flat_tiny();
        verify_dec
            .set_hidden_taps_with_mode(Some(tap_layers), TapMode::NextAttnMix)
            .unwrap();
        let _ = verify_dec.prefill_chunk(&prompt, None, false).unwrap();
        let _ = verify_dec.take_hidden_taps();
        let _ = verify_dec.verify_chunk(&step_tokens).unwrap();
        let v_taps = verify_dec.take_hidden_taps();
        assert_eq!(v_taps.len(), 1);
        assert_eq!(v_taps[0].first, prompt.len());
        assert_taps_exact(
            &v_taps[0].hidden,
            &slice_ref(prompt.len() as i64, all_tokens.len() as i64),
            "single-lane verify_chunk",
        );

        // Paths 5, 6, 7 (paged): multi-lane AR `lanes_step_with_taps`,
        // multi-lane & solo `verify_lanes`, and Metal solo `verify_tree_metal`.
        let (mut paged_dec, _) = q4_tests::tiny_decoder();
        let c = Arc::clone(&paged_dec.config);
        let pool = paged::create_with_blocks(&c, 8, 32).unwrap();
        paged_dec.paged = Some(pool);
        paged_dec
            .set_hidden_taps_with_mode(Some(tap_layers), TapMode::NextAttnMix)
            .unwrap();

        // Seed two sequences (seq 1 and seq 2) with `prompt`.
        let seed_seq = |dec: &mut Decoder, seq: u32| -> DecoderState {
            dec.reset();
            dec.paged.as_mut().unwrap().begin_request(seq).unwrap();
            let _ = dec.prefill_chunk(&prompt, None, false).unwrap();
            let _ = dec.take_hidden_taps();
            dec.snapshot()
        };
        let state1 = seed_seq(&mut paged_dec, 1);
        let state2 = seed_seq(&mut paged_dec, 2);

        // 5. Multi-lane AR (`lanes_step_with_taps`) with 2 lanes.
        let mut ar_lanes = vec![
            Lane {
                seq: 1,
                token: step_tokens[0],
                state: state1.clone(),
            },
            Lane {
                seq: 2,
                token: step_tokens[0],
                state: state2.clone(),
            },
        ];
        let (_, lane_taps) = paged_dec.lanes_step_with_taps(&mut ar_lanes, true).unwrap();
        assert_eq!(lane_taps.len(), 2);
        let expected_row0 = slice_ref(prompt.len() as i64, prompt.len() as i64 + 1);
        for (idx, maybe_taps) in lane_taps.iter().enumerate() {
            let taps = maybe_taps
                .as_ref()
                .expect("lanes_step_with_taps must capture NextAttnMix taps");
            assert_eq!(taps.first, prompt.len());
            assert_taps_exact(
                &taps.hidden,
                &expected_row0,
                &format!("multi-lane AR lane {idx}"),
            );
        }

        // Roll back the 1 AR step recorded on seq 1 & seq 2 so we can test verify_lanes
        // and verify_tree_metal from the exact `prompt` frontier.
        for seq in [1u32, 2u32] {
            let adapter = paged_dec.paged.as_mut().unwrap();
            adapter.activate_request(seq).unwrap();
            adapter.rollback_last_tokens(1).unwrap();
        }

        // 6. Multi-lane `verify_lanes` (2 lanes x 4 tokens).
        let mut vlanes = vec![
            VerifyLane {
                seq: 1,
                tokens: step_tokens.clone(),
                state: state1.clone(),
                ticket: None,
            },
            VerifyLane {
                seq: 2,
                tokens: step_tokens.clone(),
                state: state2.clone(),
                ticket: None,
            },
        ];
        let _ = paged_dec.verify_lanes(&mut vlanes, true).unwrap();
        let expected_step = slice_ref(prompt.len() as i64, all_tokens.len() as i64);
        for (idx, lane) in vlanes.iter().enumerate() {
            let taps = lane
                .ticket
                .as_ref()
                .and_then(|t| t.taps.as_ref())
                .expect("verify_lanes must capture NextAttnMix taps");
            assert_eq!(taps.first, prompt.len());
            assert_taps_exact(
                &taps.hidden,
                &expected_step,
                &format!("multi-lane verify_lanes lane {idx}"),
            );
        }

        // Roll back seq 1 for Metal tree verify test.
        {
            let adapter = paged_dec.paged.as_mut().unwrap();
            adapter.activate_request(1).unwrap();
            adapter
                .rollback_last_tokens(step_tokens.len() as u32)
                .unwrap();
        }
        paged_dec.restore_state(state1);

        // 7. Metal solo tree verify (`verify_tree_metal`) when Metal tree path is available.
        if paged_dec.metal_tree_capable() {
            let tree = VerifyTree::from_chain(&step_tokens).unwrap();
            let views = tree.to_device_views().unwrap();
            let (_, ticket) = paged_dec
                .verify_tree_metal(1, &tree, &views, false, true)
                .unwrap();
            let tree_taps = ticket
                .taps
                .as_ref()
                .expect("verify_tree_metal must capture NextAttnMix taps");
            assert_eq!(tree_taps.first, prompt.len());
            assert_taps_exact(
                &tree_taps.hidden,
                &expected_step,
                "Metal solo verify_tree_metal",
            );
        }
    }
}
