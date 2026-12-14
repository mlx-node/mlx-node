//! Matrix batching for prompt windows and scheduled decode rows. Stateful
//! attention/PLE preserve each owner's order; stateless HC/MLP share weights.
use super::super::math::ExpertKernel;
use super::super::weights::Weight;
use super::*;
use std::collections::BTreeMap;

mod cuda;

type Banks = [std::sync::Arc<Weight>; 3];

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static FORCE_PREFILL_MOE_LEGACY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(any(test, feature = "test-hooks"))]
pub struct PrefillMoeLegacyGuard(bool);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for PrefillMoeLegacyGuard {
    fn drop(&mut self) {
        FORCE_PREFILL_MOE_LEGACY.with(|c| c.set(self.0));
    }
}

#[cfg(any(test, feature = "test-hooks"))]
pub fn force_prefill_moe_legacy(legacy: bool) -> PrefillMoeLegacyGuard {
    let prev = FORCE_PREFILL_MOE_LEGACY.with(|c| {
        let prev = c.get();
        c.set(legacy);
        prev
    });
    PrefillMoeLegacyGuard(prev)
}

/// Whether AOT unified MoE prefill (`Qwen4PrefillMoe`) is enabled on this host.
///
/// Active by default on macOS Metal GPU unless `MLX_QWEN4_PREFILL_MOE_LEGACY=1`
/// (or `true`/`yes`/`on`). Disabled on CUDA and CPU-only builds.
pub fn prefill_moe_fused_enabled() -> bool {
    #[cfg(any(test, feature = "test-hooks"))]
    if FORCE_PREFILL_MOE_LEGACY.with(std::cell::Cell::get) {
        return false;
    }
    if !cfg!(target_os = "macos")
        || crate::accelerator::cuda_ops_available()
        || !crate::engine::persistence::compiled_forward_backend_available()
    {
        return false;
    }
    if !super::super::precision::Plan::current().allow_unified_prefill_moe() {
        return false;
    }
    !matches!(
        std::env::var("MLX_QWEN4_PREFILL_MOE_LEGACY")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

/// Mid-pass `async_eval` layer cadence for CUDA direct prefill:
/// every 20 layers on `>= 64 GiB` GPU/unified memory, every 6 layers on
/// `< 64 GiB` discrete GPUs to bound transient activation memory.
pub fn prefill_cuda_submit_cadence(total_device_bytes: u64) -> usize {
    const LARGE_DEVICE_BYTES: u64 = 64 << 30;
    if total_device_bytes >= LARGE_DEVICE_BYTES {
        20
    } else {
        6
    }
}

/// Map a quantized `Weight` to its `Qwen4PrefillMoe` format ID.
///
/// Prefers `PREFILL_MOE_FMT_AFFINE_Q8_G32` whenever `biases` are present so
/// specialized NAX kernels (`gu_nax_q4k/q5k`, `dn_nax_a5/a8`) fire for
/// row-major affine Q8_0 shared experts.
fn prefill_moe_weight_fmt(w: &Weight) -> Option<i32> {
    use crate::kernels::qwen4::metal as km;
    if w.scales.is_none() || w.is_tiled64_q8() {
        return None;
    }
    match (w.mode.as_str(), w.bits, w.group) {
        ("q4k", 4, 32) if w.biases.is_some() => Some(km::PREFILL_MOE_FMT_Q4K),
        ("q5k", 5, 32) if w.biases.is_some() => Some(km::PREFILL_MOE_FMT_Q5K),
        ("q6k", 6, 16) if w.biases.is_some() => Some(km::PREFILL_MOE_FMT_Q6K),
        ("affine", 4, 32) if w.biases.is_some() => Some(km::PREFILL_MOE_FMT_AFFINE_Q4_G32),
        ("affine", 5, 32) if w.biases.is_some() => Some(km::PREFILL_MOE_FMT_AFFINE_Q5_G32),
        ("affine", 8, 32) if w.biases.is_some() => Some(km::PREFILL_MOE_FMT_AFFINE_Q8_G32),
        ("affine", 8, 32) if w.q8_symmetric_128 => Some(km::PREFILL_MOE_FMT_Q8_0_SYM_G32),
        ("affine", 4, 64) if w.biases.is_some() => Some(km::PREFILL_MOE_FMT_AFFINE_Q4_G64),
        ("affine", 5, 64) if w.biases.is_some() => Some(km::PREFILL_MOE_FMT_AFFINE_Q5_G64),
        ("affine", 8, 64) if w.biases.is_some() => Some(km::PREFILL_MOE_FMT_AFFINE_Q8_G64),
        _ => None,
    }
}

/// Routed expert weight banks for [`Decoder::run_prefill_moe_fused`]:
/// separate `(gate, up, down)` or fused `(gate_up, down)`.
pub enum PrefillMoeRouted<'a> {
    Separate {
        gate: &'a Weight,
        up: &'a Weight,
        down: &'a Weight,
    },
    Fused {
        gate_up: &'a Weight,
        down: &'a Weight,
    },
}

/// One window's expert rows, built piece by piece on leased banks with the
/// window's kernel, and the inverse that puts them back in router order.
struct WindowRows {
    source: MxArray,
    kernel: ExpertKernel,
    top: usize,
    values: Vec<MxArray>,
    group_inverses: Vec<MxArray>,
    inverse: Vec<i32>,
    output_row: i32,
}

impl WindowRows {
    fn new(x: &MxArray, assignments: usize, kernel: ExpertKernel, top: usize) -> Result<Self> {
        Ok(Self {
            source: x.reshape(&[-1, x.shape_at(2)?])?,
            kernel,
            top,
            values: Vec::new(),
            group_inverses: Vec::new(),
            inverse: vec![0; assignments],
            output_row: 0,
        })
    }

    /// The rows of `assignments` (indices into the window's routes, not
    /// empty) whose experts sit at `slots` of `banks`.
    fn add(
        &mut self,
        assignments: &[usize],
        slots: &[u32],
        banks: &Banks,
        count: usize,
    ) -> Result<MxArray> {
        let rows: Vec<_> = assignments.iter().map(|&s| (s / self.top) as i32).collect();
        let token_rows = MxArray::from_int32(&rows, &[rows.len() as i64])?;
        let selected = MxArray::from_uint32(slots, &[slots.len() as i64])?;
        let (out, local_inverse) = Decoder::window_expert_rows(
            self.kernel,
            &self.source,
            &token_rows,
            &selected,
            banks,
            count,
        )?;
        let local_inverse = match local_inverse {
            Some(inverse) => inverse.astype(DType::Int32)?,
            None => MxArray::arange(0.0, assignments.len() as f64, None, Some(DType::Int32))?,
        };
        self.group_inverses
            .push(local_inverse.add(&MxArray::from_int32(&[self.output_row], &[])?)?);
        for &slot in assignments {
            self.inverse[slot] = self.output_row;
            self.output_row += 1;
        }
        self.values.push(out.clone());
        Ok(out)
    }

    fn finish(self) -> Result<(MxArray, MxArray)> {
        let out = MxArray::concatenate_many(self.values.iter().collect(), Some(0))?;
        let inverse = MxArray::concatenate_many(self.group_inverses.iter().collect(), Some(0))?
            .take(
                &MxArray::from_int32(&self.inverse, &[self.inverse.len() as i64])?,
                0,
            )?;
        Ok((out, inverse))
    }
}

struct LayerSlots<'a> {
    decoder: &'a mut Decoder,
    layer: usize,
}

impl GroupBanks for LayerSlots<'_> {
    fn lease(&mut self, experts: &[u32]) -> Result<Option<(Banks, Vec<u32>, usize)>> {
        self.decoder.check_cancelled()?;
        let (count, top) = (
            self.decoder.config.num_experts,
            self.decoder.config.num_experts_per_tok,
        );
        self.decoder
            .weights
            .expert_slots(self.layer, count, top, experts)
    }

    fn release(&mut self, output: &MxArray) -> Result<()> {
        self.decoder.weights.finish_expert_slots(self.layer, output)
    }
}

impl Decoder {
    /// Layer `i`'s resident expert banks, when the routed experts run on them.
    fn resident_banks(&self, i: usize) -> Option<Banks> {
        if !self.gguf() {
            return None;
        }
        let banks = ["gate", "up", "down"].map(|part| {
            self.weights
                .resident_bank(&format!("blk.{i}.ffn_{part}_exps.weight"))
        });
        let [Some(gate), Some(up), Some(down)] = banks else {
            return None;
        };
        // The dense F32 reference preserves singleton GEMV association.
        if [&gate, &up, &down].iter().any(|w| w.scales.is_none()) {
            return None;
        }
        Some([gate, up, down])
    }

    /// Whether layer `i` of a group of `windows` runs its routed experts as
    /// one union lease: windows above the fused small-window size on a
    /// partial store's slots, where each window would lease on its own.
    pub(super) fn union_lease(&mut self, windows: &[&[u32]], i: usize) -> Result<bool> {
        let (experts, top) = (self.config.num_experts, self.config.num_experts_per_tok);
        Ok(windows.len() > 1
            && windows.iter().all(|w| w.len() > 8)
            && self.verification.is_none()
            && self.device_routes.is_off()
            && self.gguf()
            && !self.weights.plan.direct
            && self.resident_banks(i).is_none()
            && self.weights.expert_slot_capacity(experts, top)? > 0)
    }

    /// Metal direct residency: wait for layer `i`'s direct fill if still
    /// running and run short-prefill (`M >= 2`) routed experts directly on
    /// GPU-resident banks without host route readbacks (`selected.to_uint32()`)
    /// or `from_uint32` re-upload.
    fn metal_direct_resident_banks(
        &mut self,
        i: usize,
        selected: &MxArray,
        tokens: i64,
    ) -> Result<Option<(Banks, MxArray, usize)>> {
        if (tokens >= 2 || self.device_routes.is_direct_identity())
            && self.gguf()
            && self.weights.plan.direct
            && crate::engine::persistence::compiled_forward_backend_available()
        {
            let Some((banks, local)) = self.weights.device_expert_slots(i, selected)? else {
                return Ok(None);
            };
            return Ok(Some((banks, local, self.config.num_experts)));
        }
        Ok(None)
    }

    /// Fallback routed MoE execution over a resident ModelOpt NVFP4 bank when
    /// the CUDA `moe_nvfp4_cuda` fast path is unavailable (e.g. Metal / CPU or
    /// `cuda_qwen4_fast_enabled() == false`).
    fn nvfp4_resident_experts(
        x: &MxArray,
        selected: &MxArray,
        scores: &MxArray,
        bank: &super::super::weights::Nvfp4ExpertBank,
        top: usize,
    ) -> Result<MxArray> {
        use crate::models::quantized_linear::QuantizedSwitchLinear;
        let tokens = x.shape_at(1)?;
        let h = x.shape_at(2)?;
        let top_i64 = top as i64;
        let rows = tokens * top_i64;
        let x_rows = if tokens == 1 {
            MxArray::tile(&x.reshape(&[1, 1, h])?, &[top as i32, 1, 1])?
        } else {
            let token_rows = MxArray::arange(0.0, tokens as f64, None, Some(DType::Int32))?
                .reshape(&[tokens, 1])?
                .broadcast_to(&[tokens, top_i64])?
                .reshape(&[-1])?;
            x.reshape(&[tokens, h])?
                .take(&token_rows, 0)?
                .reshape(&[rows, 1, h])?
        };
        let idx = selected.reshape(&[rows])?;
        let gate_sl = QuantizedSwitchLinear::new(
            bank.gate.weights.clone(),
            bank.gate.scales.clone(),
            None,
            16,
            4,
            "nvfp4".to_string(),
        )
        .with_outer_scale(bank.gate.outer_scales.clone());
        let up_sl = QuantizedSwitchLinear::new(
            bank.up.weights.clone(),
            bank.up.scales.clone(),
            None,
            16,
            4,
            "nvfp4".to_string(),
        )
        .with_outer_scale(bank.up.outer_scales.clone());
        let down_sl = QuantizedSwitchLinear::new(
            bank.down.weights.clone(),
            bank.down.scales.clone(),
            None,
            16,
            4,
            "nvfp4".to_string(),
        )
        .with_outer_scale(bank.down.outer_scales.clone());
        let g = gate_sl.forward(&x_rows, &idx, false)?;
        let u = up_sl.forward(&x_rows, &idx, false)?;
        let hidden = math::swiglu(&g, &u)?;
        let out = down_sl.forward(&hidden, &idx, false)?.reshape(&[rows, h])?;
        math::combine_expert_rows(&out, scores, None, top)
    }

    pub(super) fn resident_experts(
        &mut self,
        x: &MxArray,
        selected: &MxArray,
        scores: &MxArray,
        i: usize,
    ) -> Result<Option<MxArray>> {
        if let Some(bank) = self.weights.nvfp4_bank(i) {
            return Self::nvfp4_resident_experts(
                x,
                selected,
                scores,
                bank,
                self.config.num_experts_per_tok,
            )
            .map(Some);
        }
        let tokens = x.shape()?[1];
        let (banks, ids, experts) = if let Some(banks) = self.resident_banks(i) {
            (banks, selected.reshape(&[-1])?, self.config.num_experts)
        } else if let Some(direct) = self.cuda_direct_resident_banks(i, selected)? {
            direct
        } else if let Some(direct) = self.metal_direct_resident_banks(i, selected, tokens)? {
            direct
        } else {
            return Ok(None);
        };
        let top = self.config.num_experts_per_tok;
        let h = self.config.hidden_size;
        if top == 10
            && let Some(out) = math::routed_experts(x, &ids, scores, &banks)?
        {
            return Ok(Some(out));
        }
        if let Some(out) = Self::cuda_resident_moe(x, &ids, scores, &banks, tokens, top, h)? {
            return Ok(Some(out));
        }
        let token_rows = MxArray::arange(0.0, tokens as f64, None, Some(DType::Int32))?
            .reshape(&[tokens, 1])?
            .broadcast_to(&[tokens, top as i64])?
            .reshape(&[-1])?;
        let source = x.reshape(&[tokens, h as i64])?;
        let kernel = ExpertKernel::for_window(ids.size()? as usize, experts);
        let (output, inverse) =
            Self::window_expert_rows(kernel, &source, &token_rows, &ids, &banks, experts)?;
        math::combine_expert_rows(&output, scores, inverse.as_ref(), top).map(Some)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn expert_assignment_rows(
        input: &MxArray,
        ids: &MxArray,
        banks: &Banks,
        experts: usize,
    ) -> Result<MxArray> {
        let kernel = ExpertKernel::for_window(ids.size()? as usize, experts);
        let (output, inverse) =
            Self::sorted_expert_assignment_rows(input, ids, banks, experts, kernel)?;
        match inverse {
            Some(inverse) => output.take(&inverse, 0),
            None => Ok(output),
        }
    }

    /// The rows of one window, or of one slot group of it, through the
    /// window's kernel. `experts` is the row count of the bank in hand.
    fn window_expert_rows(
        kernel: ExpertKernel,
        source: &MxArray,
        token_rows: &MxArray,
        ids: &MxArray,
        banks: &Banks,
        experts: usize,
    ) -> Result<(MxArray, Option<MxArray>)> {
        if kernel == ExpertKernel::Tiles
            && let Some((out, inverse)) =
                Self::indirect_expert_assignment_rows(source, token_rows, ids, banks, experts)?
        {
            return Ok((out, Some(inverse)));
        }
        Self::sorted_expert_assignment_rows(
            &source.take(token_rows, 0)?,
            ids,
            banks,
            experts,
            kernel,
        )
    }

    fn indirect_expert_assignment_rows(
        input: &MxArray,
        token_rows: &MxArray,
        ids: &MxArray,
        banks: &Banks,
        experts: usize,
    ) -> Result<Option<(MxArray, MxArray)>> {
        if input.dtype()? != DType::BFloat16 {
            return Ok(None);
        }
        let Some((order, inverse, selected)) = math::route_sort(ids, experts)? else {
            return Ok(None);
        };
        let token_rows = token_rows.astype(DType::Uint32)?.take(&order, 0)?;
        let Some(out) = math::prefill_indirect(input, &selected, &token_rows, banks, experts)?
        else {
            return Ok(None);
        };
        Ok(Some((
            out.reshape(&[ids.size()? as i64, input.shape()?[1]])?,
            inverse,
        )))
    }

    fn sorted_expert_assignment_rows(
        input: &MxArray,
        ids: &MxArray,
        banks: &Banks,
        experts: usize,
        kernel: ExpertKernel,
    ) -> Result<(MxArray, Option<MxArray>)> {
        let rows = ids.size()? as i64;
        let width = input.shape()?[1];
        let (x, selected, inverse, tiles) = if kernel == ExpertKernel::Rows {
            (input.clone(), ids.clone(), None, None)
        } else {
            let (order, inverse, selected) = match math::route_sort(ids, experts)? {
                Some(sorted) => sorted,
                None => {
                    let order = ids.argsort(Some(0))?;
                    (order.clone(), order.argsort(Some(0))?, ids.take(&order, 0)?)
                }
            };
            let tiles = if kernel == ExpertKernel::Tiles {
                math::expert_tiles(&selected, experts)?
            } else {
                None
            };
            (input.take(&order, 0)?, selected, Some(inverse), tiles)
        };
        let x = x.reshape(&[rows, 1, width])?;
        let project = |bank: &Weight, x: &MxArray| -> Result<MxArray> {
            if kernel == ExpertKernel::Rows {
                return bank.expert_rows(x, &selected, experts, false);
            }
            if let Some(tiles) = &tiles
                && let Some(out) = bank.tiled_expert_rows(x, &selected, tiles, experts)?
            {
                return Ok(out);
            }
            // MLX picks its matrix kernel from rows / bank experts, a bank
            // property; only a Tiles window the NAX kernels refused may let it.
            bank.gather_rows(x, &selected, experts, kernel == ExpertKernel::Tiles)
        };
        let gate = project(&banks[0], &x)?;

        let up = project(&banks[1], &x)?;

        let hidden = Activations::swiglu_compiled(&gate, &up)?;

        let out = project(&banks[2], &hidden)?.reshape(&[rows, -1])?;

        Ok((out, inverse))
    }

    // Every assignment belongs to this bank, so token rows have a regular
    // layout and the GPU sort already supplies the complete inverse. Avoid
    // uploading host-built identity maps or composing a second inverse.
    pub fn single_slot_group_rows(
        x: &MxArray,
        selected: &MxArray,
        banks: &Banks,
        capacity: usize,
        kernel: ExpertKernel,
        top: usize,
    ) -> Result<(MxArray, Option<MxArray>)> {
        let tokens = x.shape_at(1)?;
        let source = x.reshape(&[tokens, -1])?;
        let token_rows = MxArray::arange(0.0, tokens as f64, None, Some(DType::Uint32))?
            .reshape(&[tokens, 1])?
            .broadcast_to(&[tokens, top as i64])?
            .reshape(&[-1])?;
        Self::window_expert_rows(kernel, &source, &token_rows, selected, banks, capacity)
    }

    /// A window over more experts than the slots hold: each group of
    /// `groups` (assignment indices into `ids`, any subset of the window's
    /// experts) runs on its leased bank with the window's kernel, whatever
    /// the group's size; an empty group takes no lease. Returns the stacked
    /// rows and the inverse that restores router order, or None once a lease
    /// is refused.
    pub fn grouped_expert_rows(
        x: &MxArray,
        ids: &[u32],
        groups: &[Vec<usize>],
        kernel: ExpertKernel,
        top: usize,
        banks: &mut impl GroupBanks,
    ) -> Result<Option<(MxArray, MxArray)>> {
        let mut rows = WindowRows::new(x, ids.len(), kernel, top)?;
        for assignments in groups {
            // The device sort refuses zero rows.
            if assignments.is_empty() {
                continue;
            }
            let requested: Vec<_> = assignments.iter().map(|&s| ids[s]).collect();
            let Some((group_banks, slots, count)) = banks.lease(&requested)? else {
                return Ok(None);
            };
            let out = rows.add(assignments, &slots, &group_banks, count)?;
            banks.release(&out)?;
        }
        rows.finish().map(Some)
    }

    /// Layer `i`'s routed sums for every window of a group (or one window),
    /// `(x, ids, scores)` each, over one lease plan: the union's experts
    /// that hold a slot run first, then the missing ones in last-use chunks
    /// of the capacity, each sub-group leased once for all windows, so a
    /// missing expert is read once per layer. The reads of each next
    /// sub-group run while the GPU computes the rows of the one before.
    /// Each window keeps its own kernel class and its rows return to router
    /// order before its sum. None when the store leases nothing for this
    /// layer.
    pub(super) fn union_expert_rows(
        &mut self,
        windows: &[(MxArray, Vec<u32>, MxArray)],
        i: usize,
    ) -> Result<Option<Vec<MxArray>>> {
        let (experts, top) = (self.config.num_experts, self.config.num_experts_per_tok);
        let group = windows.len() > 1;
        let capacity = self.weights.expert_slot_capacity(experts, top)?;
        let all: Vec<u32> = windows
            .iter()
            .flat_map(|(_, ids, _)| ids.iter().copied())
            .collect();
        let order =
            super::super::route_plan::expert_order(&all, experts).map_err(Error::from_reason)?;
        let resident = self.weights.experts_in_slots(i, &order);
        let mut held = vec![false; experts];
        for &e in &resident {
            held[e as usize] = true;
        }
        let missing: Vec<u32> = order
            .iter()
            .copied()
            .filter(|&e| !held[e as usize])
            .collect();
        let mut sub_groups: Vec<&[u32]> = Vec::new();
        if !resident.is_empty() {
            sub_groups.push(&resident);
        }
        sub_groups.extend(missing.chunks(capacity.max(1)));
        let mut group_of = vec![usize::MAX; experts];
        for (g, members) in sub_groups.iter().enumerate() {
            for &e in *members {
                group_of[e as usize] = g;
            }
        }
        let mut rows = Vec::with_capacity(windows.len());
        let mut pieces = Vec::with_capacity(windows.len());
        for (x, ids, _) in windows {
            let kernel = ExpertKernel::for_window(ids.len(), experts);
            if group {
                self.note(&format!("qwen4::union::{i}::{kernel:?}"));
            }
            let mut window_pieces = vec![Vec::new(); sub_groups.len()];
            for (assignment, &e) in ids.iter().enumerate() {
                window_pieces[group_of[e as usize]].push(assignment);
            }
            pieces.push(window_pieces);
            rows.push(WindowRows::new(x, ids.len(), kernel, top)?);
        }
        let mut slot_of = vec![0u32; experts];
        let mut ahead = false;
        for (g, members) in sub_groups.iter().enumerate() {
            self.check_cancelled()?;
            let Some((banks, slots, count)) =
                self.weights.expert_slots(i, experts, top, members)?
            else {
                return Ok(None);
            };
            if ahead {
                self.note(&format!("qwen4::fill::finish::{i}"));
            }
            for (&e, &slot) in members.iter().zip(&slots) {
                slot_of[e as usize] = slot;
            }
            #[cfg(any(test, feature = "test-hooks"))]
            let watched = (self.fill_bank_checks.is_some() && sub_groups.get(g + 1).is_some())
                .then(|| self.weights.slot_rows_bits(i, &slots));
            ahead = match sub_groups.get(g + 1) {
                Some(next) => self.weights.begin_expert_fill(i, experts, top, next)?,
                None => false,
            };
            if ahead {
                self.note(&format!("qwen4::fill::begin::{i}"));
            }
            let mut outputs = Vec::new();
            for ((_, ids, _), (window_rows, window_pieces)) in
                windows.iter().zip(rows.iter_mut().zip(&pieces))
            {
                let assignments = &window_pieces[g];
                // The device sort refuses zero rows.
                if assignments.is_empty() {
                    continue;
                }
                let slots: Vec<u32> = assignments
                    .iter()
                    .map(|&s| slot_of[ids[s] as usize])
                    .collect();
                let out = window_rows.add(assignments, &slots, &banks, count)?;
                self.weights.finish_expert_slots(i, &out)?;
                outputs.push(out);
            }
            if ahead {
                self.submit(
                    &outputs.iter().collect::<Vec<_>>(),
                    &format!("qwen4::fill::rows::{i}"),
                )?;
            }
            #[cfg(any(test, feature = "test-hooks"))]
            if let (Some(before), Some(victims)) = (watched, self.weights.pending_victims())
                && ahead
            {
                let read = victims.iter().any(|&v| slots.contains(&(v as u32)));
                let unchanged = before == self.weights.slot_rows_bits(i, &slots);
                if let Some(checks) = self.fill_bank_checks.as_mut() {
                    checks.push((i, read, unchanged));
                }
            }
        }
        self.weights.touch_in_order(i, &order);
        #[cfg(any(test, feature = "test-hooks"))]
        if group {
            self.union_routes.push((i, all));
            self.group_held.push(
                rows.iter()
                    .flat_map(|window| &window.values)
                    .map(|values| values.nbytes() as u64)
                    .sum(),
            );
        }
        let mut sums = Vec::with_capacity(windows.len());
        for ((_, _, scores), window_rows) in windows.iter().zip(rows) {
            let (out, inverse) = window_rows.finish()?;
            sums.push(math::combine_expert_rows(
                &out,
                scores,
                Some(&inverse),
                top,
            )?);
        }
        if let Some((last, earlier)) = sums.split_last() {
            for sum in earlier {
                self.weights.finish_expert_slots(i, sum)?;
            }
            self.weights.complete_expert_window(i, last)?;
        }
        Ok(Some(sums))
    }

    fn slotted_experts(
        &mut self,
        x: &MxArray,
        ids: &[u32],
        scores: &MxArray,
        i: usize,
    ) -> Result<Option<MxArray>> {
        if !self.gguf() {
            return Ok(None);
        }
        let c = self.config.clone();
        let capacity = self
            .weights
            .expert_slot_capacity(c.num_experts, c.num_experts_per_tok)?;
        if capacity == 0 {
            return Ok(None);
        }
        // A small window that fits the slots keeps router order throughout.
        // Retain the reduced result as a reader of all three mutable banks.
        if x.shape()?[1] <= 8
            && c.num_experts_per_tok == 10
            && c.hidden_size == 2560
            && c.moe_intermediate_size == 640
            && x.dtype()? == DType::BFloat16
            && ids.len() == x.shape()?[1] as usize * c.num_experts_per_tok
            && ids
                .iter()
                .copied()
                .collect::<std::collections::HashSet<_>>()
                .len()
                <= capacity
            && let Some((banks, slots, _)) =
                self.weights
                    .expert_slots(i, c.num_experts, c.num_experts_per_tok, ids)?
        {
            let selected = MxArray::from_uint32(&slots, &[slots.len() as i64])?;
            if let Some(out) = math::routed_experts(x, &selected, scores, &banks)? {
                self.weights.finish_expert_slots(i, &out)?;
                return Ok(Some(out));
            }
        }
        // Leave the experts used nearest the prompt boundary in the slots.
        // Router order is restored below, independently of SSD load order.
        let order = super::super::route_plan::expert_order(ids, c.num_experts)
            .map_err(Error::from_reason)?;
        let wide = x.shape_at(1)? > 8;
        // Windows of up to 8 rows keep the arithmetic of the fused kernel.
        if wide
            && self.verification.is_none()
            && !self.weights.plan.direct
            && self.weights.experts_in_slots(i, &order).len() < order.len()
        {
            let window = [(x.clone(), ids.to_vec(), scores.clone())];
            return Ok(self
                .union_expert_rows(&window, i)?
                .and_then(|mut sums| sums.pop()));
        }
        let kernel = ExpertKernel::for_window(ids.len(), c.num_experts);
        if order.len() <= capacity && wide {
            self.check_cancelled()?;
            let Some((banks, slots, count)) =
                self.weights
                    .expert_slots(i, c.num_experts, c.num_experts_per_tok, ids)?
            else {
                return Ok(None);
            };
            let selected = MxArray::from_uint32(&slots, &[slots.len() as i64])?;
            let (out, inverse) = Self::single_slot_group_rows(
                x,
                &selected,
                &banks,
                count,
                kernel,
                c.num_experts_per_tok,
            )?;
            let reduced =
                math::combine_expert_rows(&out, scores, inverse.as_ref(), c.num_experts_per_tok)?;
            if self.verification.is_none() {
                // This one bank group has no intervening slot reuse. Keep
                // its reduction as the lease, so the large assignment output
                // is released after GPU execution. A later router/frontier
                // completes it; misses fence the retained lease explicitly.
                self.weights.defer_expert_reduction(i, &reduced)?;
            } else {
                self.weights.finish_expert_slots(i, &out)?;
                self.weights.complete_expert_window(i, &reduced)?;
            }
            return Ok(Some(reduced));
        }
        let groups =
            super::super::route_plan::assignment_groups(ids, &order, c.num_experts, capacity)
                .map_err(Error::from_reason)?;
        let mut slots = LayerSlots {
            decoder: self,
            layer: i,
        };
        let Some((out, inverse)) =
            Self::grouped_expert_rows(x, ids, &groups, kernel, c.num_experts_per_tok, &mut slots)?
        else {
            return Ok(None);
        };
        let reduced =
            math::combine_expert_rows(&out, scores, Some(&inverse), c.num_experts_per_tok)?;
        if wide {
            // A wide assignment tensor is tens of MiB per layer. Once its
            // reduction is complete it must not remain pinned by slot leases.
            self.weights.complete_expert_window(i, &reduced)?;
        }
        Ok(Some(reduced))
    }

    /// Fused `Qwen4GroupedMoe` (`math::routed_shared_experts` /
    /// `math::rows::routed_shared_experts`) for inline MTP `blk.{block}` when
    /// both the 3 routed expert banks and the 3 row-major Q8 shared expert
    /// banks are resident in `self.weights.banks`.
    pub(super) fn mtp_fused_routed_shared_experts(
        &mut self,
        x: &MxArray,
        selected: &MxArray,
        scores: &MxArray,
        block: usize,
        precomputed_shared_gate: Option<&MxArray>,
    ) -> Result<Option<MxArray>> {
        if !self.gguf() || x.dtype()? != DType::BFloat16 {
            return Ok(None);
        }
        let rows = x.shape_at(1)?;
        if !(1..=32).contains(&rows) {
            return Ok(None);
        }
        let [Some(rg), Some(ru), Some(rd)] = ["gate", "up", "down"].map(|part| {
            self.weights
                .resident_bank(&format!("blk.{block}.ffn_{part}_exps.weight"))
        }) else {
            return Ok(None);
        };
        let [Some(sg), Some(su), Some(sd)] = ["gate", "up", "down"].map(|part| {
            self.weights
                .resident_bank(&format!("blk.{block}.ffn_{part}_shexp.weight"))
        }) else {
            return Ok(None);
        };
        let shared_gate_owned;
        let shared_gate = match precomputed_shared_gate {
            Some(g) if g.dtype()? == DType::BFloat16 => g,
            Some(g) => {
                shared_gate_owned = g.astype(DType::BFloat16)?;
                &shared_gate_owned
            }
            None => {
                let raw = self.linear(
                    x,
                    &format!("layers.{block}.mlp.shared_expert_gate.weight"),
                    &format!("blk.{block}.ffn_gate_inp_shexp.weight"),
                )?;
                shared_gate_owned = if raw.dtype()? == DType::BFloat16 {
                    raw
                } else {
                    raw.astype(DType::BFloat16)?
                };
                &shared_gate_owned
            }
        };
        let banks = [rg, ru, rd];
        let shared = [sg, su, sd];
        if rows == 1 {
            math::routed_shared_experts(x, selected, scores, &banks, &shared, shared_gate)
        } else {
            math::rows::routed_shared_experts(x, selected, scores, &banks, &shared, shared_gate)
        }
    }

    /// The MTP head's experts live in resident banks (2-bank HF `gate_up|down`
    /// or 3-bank inline GGUF `gate|up|down`) built at load; route them on the
    /// device like the target's.
    pub(super) fn mtp_resident_experts(
        &self,
        x: &MxArray,
        selected: &MxArray,
        scores: &MxArray,
    ) -> Result<Option<MxArray>> {
        let c = &self.config;
        let tokens = x.shape_at(1)?;
        let (h, m, top) = (
            c.hidden_size as i64,
            c.moe_intermediate_size as i64,
            c.num_experts_per_tok as i64,
        );
        let rows = tokens * top;
        let build_input = || -> Result<(MxArray, MxArray)> {
            let token_rows = MxArray::arange(0.0, tokens as f64, None, Some(DType::Int32))?
                .reshape(&[tokens, 1])?
                .broadcast_to(&[tokens, top])?
                .reshape(&[-1])?;
            let input = x
                .reshape(&[tokens, h])?
                .take(&token_rows, 0)?
                .reshape(&[rows, 1, h])?;
            let ids = selected.reshape(&[-1])?;
            Ok((input, ids))
        };
        if let Some(block) = self.inline_mtp_active {
            let (Some(gate), Some(up), Some(down)) = (
                self.weights
                    .resident_bank(&format!("blk.{block}.ffn_gate_exps.weight")),
                self.weights
                    .resident_bank(&format!("blk.{block}.ffn_up_exps.weight")),
                self.weights
                    .resident_bank(&format!("blk.{block}.ffn_down_exps.weight")),
            ) else {
                return Ok(None);
            };
            let (input, ids) = build_input()?;
            let gate_out = gate.expert_rows(&input, &ids, c.num_experts, false)?;
            let up_out = up.expert_rows(&input, &ids, c.num_experts, false)?;
            let hidden = math::swiglu(&gate_out, &up_out)?;
            let out = down
                .expert_rows(&hidden, &ids, c.num_experts, false)?
                .reshape(&[rows, h])?;
            return math::combine_expert_rows(&out, scores, None, top as usize).map(Some);
        }
        let prefix = format!("{}layers.0.mlp.experts", self.scope);
        let (Some(gate_up), Some(down)) = (
            self.weights
                .resident_bank(&format!("{prefix}.gate_up_proj")),
            self.weights.resident_bank(&format!("{prefix}.down_proj")),
        ) else {
            return Ok(None);
        };
        let (input, ids) = build_input()?;
        let both = gate_up.expert_rows(&input, &ids, c.num_experts, false)?;
        let hidden = math::swiglu(&both.slice_axis(2, 0, m)?, &both.slice_axis(2, m, 2 * m)?)?;
        let out = down
            .expert_rows(&hidden, &ids, c.num_experts, false)?
            .reshape(&[rows, h])?;
        math::combine_expert_rows(&out, scores, None, top as usize).map(Some)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub fn mtp_resident_experts_for_test(
        &mut self,
        x: &MxArray,
        selected: &MxArray,
        scores: &MxArray,
    ) -> Result<Option<MxArray>> {
        if let Some(block) = self.weights.inline_mtp_block {
            self.inline_mtp_active = Some(block);
        } else {
            self.scope = "mtp.".into();
        }
        let out = self.mtp_resident_experts(x, selected, scores);
        self.scope.clear();
        self.inline_mtp_active = None;
        out
    }

    pub(super) fn selected_experts(
        &mut self,
        x: &MxArray,
        ids: &[u32],
        scores: &MxArray,
        i: usize,
    ) -> Result<Option<MxArray>> {
        if let Some(out) = self.slotted_experts(x, ids, scores, i)? {
            return Ok(Some(out));
        }
        use super::super::weights::{MAX_READ_BYTES, Weight};
        if !self.gguf() {
            return Ok(None);
        }
        let (h, m) = (self.config.hidden_size, self.config.moe_intermediate_size);
        // Limit even the F32-equivalent live weight set before fetching it.
        let bytes = (h as u64)
            .checked_mul(m as u64)
            .and_then(|n| n.checked_mul(ids.len() as u64 * 12));
        if bytes.is_none_or(|n| n > MAX_READ_BYTES * 3) {
            return Ok(None);
        }
        let mut gate = Vec::new();
        let mut up = Vec::new();
        let mut down = Vec::new();
        for &e in ids {
            self.check_cancelled()?;
            let e = e as usize;
            let w = self
                .weights
                .read(&format!("blk.{i}.ffn_gate_exps.weight"), e * m, m)?;
            if w.scales.is_none() {
                return Ok(None);
            }
            gate.push(w);
            up.push(
                self.weights
                    .read(&format!("blk.{i}.ffn_up_exps.weight"), e * m, m)?,
            );
            down.push(
                self.weights
                    .read(&format!("blk.{i}.ffn_down_exps.weight"), e * h, h)?,
            );
        }
        let (Some(gate), Some(up), Some(down)) = (
            Weight::stack(&gate)?,
            Weight::stack(&up)?,
            Weight::stack(&down)?,
        ) else {
            return Ok(None);
        };
        let input = x.broadcast_to(&[ids.len() as i64, 1, h as i64])?;
        let hidden = math::swiglu(&gate.linear(&input)?, &up.linear(&input)?)?;
        let out = down
            .linear(&hidden)?
            .mul(&scores.reshape(&[ids.len() as i64, 1, 1])?)?
            .sum(Some(&[0]), Some(false))?
            .reshape(&[1, 1, h as i64])?;
        MxArray::eval_arrays_with_context(&[&out], "qwen4::batch::selected_experts")?;
        Ok(Some(out))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention_matrix_for_mlp_with_norm(
        &mut self,
        x: &MxArray,
        tokens: &[u32],
        i: usize,
        cache: &mut LayerCache,
        normalize: bool,
        attn_carried: Option<hyper::CarriedHc>,
        pending_ple: Option<&mut ple::PendingPleBatch>,
    ) -> Result<(MxArray, Option<hyper::CarriedHc>, Option<MxArray>)> {
        let base = self.history.len();
        let has_ple = self.config.ple_layer_ids.contains(&(i + 1));
        let x = if has_ple {
            self.ple_apply(x, tokens, i, cache, pending_ple)?
        } else {
            x.clone()
        };

        let (mixed, gate) = self.hyper_with_carried(
            &x,
            &format!("layers.{i}.attn_hyper_connection"),
            &format!("blk.{i}.hc_attn"),
            true,
            if has_ple { None } else { attn_carried },
        )?;
        let tapped_mix = self.needs_next_mix_tap(i).then(|| mixed.clone());

        let branch = if self.config.linear(i) {
            self.gdn_batch(&mixed, i, cache)?
        } else {
            let projections = self.attention_projections(&mixed, i)?;
            let attention =
                if let Some(window) = self.attention_window(&mixed, i, cache, &projections)? {
                    window
                } else {
                    let mut outputs = Vec::with_capacity(tokens.len());
                    for (j, &token) in tokens.iter().enumerate() {
                        self.check_cancelled()?;
                        outputs.push(self.attention_projected(
                            &mixed.slice_axis(1, j as i64, j as i64 + 1)?,
                            i,
                            cache,
                            &projections.row(j)?,
                            false,
                            false,
                        )?);
                        self.history.push(token);
                    }
                    self.history.truncate(base);
                    if let Some(local_ckpt) = self.prefill_ckpt_row() {
                        let ratio = self.config.indexer_compress_ratio;
                        let ckpt_global = base + local_ckpt;
                        if ratio > 0
                            && local_ckpt > 0
                            && local_ckpt < tokens.len()
                            && ckpt_global.is_multiple_of(ratio)
                        {
                            if let Some((_, ckpt_caches)) = &mut self.prefill_ckpt {
                                ckpt_caches[i].index_blocks = ckpt_global / ratio;
                                ckpt_caches[i].index_tail.clear();
                            }
                        } else {
                            self.clear_prefill_ckpt();
                        }
                    }
                    MxArray::concatenate_many(outputs.iter().collect(), Some(1))?
                };
            self.linear(
                &attention,
                &format!("layers.{i}.self_attn.o_proj.weight"),
                &format!("blk.{i}.attn_output.weight"),
            )?
        };

        let gate = gate.ok_or_else(|| {
            Error::from_reason("Qwen4 batched attention is missing its injection gate")
        })?;
        let (out, carried) = self.inject_for_mlp_carried(&x, &branch, &gate, i, normalize)?;
        if !self.async_device_prefill() && !self.cuda_deferred_state() {
            if let Some(hyper::CarriedHc::Fused {
                ref mixed,
                ref gate,
            }) = carried
            {
                let mut refs = vec![&out, mixed];
                if let Some(g) = gate {
                    refs.push(g);
                }
                self.submit(&refs, "qwen4::batch::attention")?;
            } else {
                self.submit(&[&out], "qwen4::batch::attention")?;
            }
        }

        Ok((out, carried, tapped_mix))
    }

    fn gdn_batch(&mut self, x: &MxArray, i: usize, cache: &mut LayerCache) -> Result<MxArray> {
        let c = self.config.clone();
        let p = format!("layers.{i}.linear_attn");
        let g = format!("blk.{i}");
        let t = x.shape()?[1];
        let (nh, kh, kd, vd) = (
            c.linear_num_value_heads as i64,
            c.linear_num_key_heads as i64,
            c.linear_key_head_dim as i64,
            c.linear_value_head_dim as i64,
        );
        let GdnProjections { qkv, z, a, b } = self.gdn_projections(x, &p, &g)?;

        let conv = self.dense(
            &format!("{p}.conv1d.weight"),
            &format!("{g}.ssm_conv1d.weight"),
        )?;
        let (scale, dt) = self.gdn_scale_dt(i, &p, &g)?;
        let norm = self.dense(&format!("{p}.norm.weight"), &format!("{g}.ssm_norm.weight"))?;
        let ckpt_row = self.prefill_ckpt_row().filter(|&r| r > 0 && r < t as usize);
        if self.prefill_ckpt.is_some() && ckpt_row.is_none() {
            self.clear_prefill_ckpt();
        }
        if !super::super::cuda_qwen4_fast_enabled()
            && crate::engine::persistence::compiled_forward_backend_available()
            && c.linear_conv_kernel_dim == 4
            && c.gdn_metal_heads_supported()
            && qkv.dtype()? == DType::BFloat16
            && z.dtype()? == DType::BFloat16
            && conv.dtype()? == DType::Float32
        {
            let z_flat = z.reshape(&[1, t, nh * vd])?;
            let allow_nax = super::super::precision::Plan::current().allow_nax_accum();
            if let Some(local_ckpt) = ckpt_row {
                if local_ckpt.is_multiple_of(16) {
                    let ckpt_res = if allow_nax {
                        crate::kernels::qwen4::metal::gdn_prefill_fused_ckpt(
                            &qkv,
                            &z_flat,
                            &a,
                            &b,
                            &conv,
                            &scale,
                            &dt,
                            &norm,
                            cache.recurrent.as_ref(),
                            cache.conv.as_ref(),
                            c.rms_norm_eps as f32,
                            self.gguf(),
                            c.output_gate_type == "sigmoid",
                            local_ckpt,
                        )?
                    } else {
                        crate::kernels::qwen4::metal::gdn_prefill_fused_ckpt_force_non_nax(
                            &qkv,
                            &z_flat,
                            &a,
                            &b,
                            &conv,
                            &scale,
                            &dt,
                            &norm,
                            cache.recurrent.as_ref(),
                            cache.conv.as_ref(),
                            c.rms_norm_eps as f32,
                            self.gguf(),
                            c.output_gate_type == "sigmoid",
                            local_ckpt,
                        )?
                    };
                    if let Some((y, next_state, next_hist, ckpt_state, ckpt_hist)) = ckpt_res {
                        self.submit_state(
                            &[&next_state, &next_hist, &ckpt_state, &ckpt_hist],
                            "qwen4::batch::recurrent_state",
                        )?;
                        cache.recurrent = Some(next_state);
                        cache.conv = Some(next_hist);
                        if let Some((_, ckpt_caches)) = &mut self.prefill_ckpt {
                            ckpt_caches[i].recurrent = Some(ckpt_state);
                            ckpt_caches[i].conv = Some(ckpt_hist);
                        }
                        return self.linear(
                            &y,
                            &format!("{p}.out_proj.weight"),
                            &format!("{g}.ssm_out.weight"),
                        );
                    }
                }
            } else {
                let fused_res = if allow_nax {
                    crate::kernels::qwen4::metal::gdn_prefill_fused(
                        &qkv,
                        &z_flat,
                        &a,
                        &b,
                        &conv,
                        &scale,
                        &dt,
                        &norm,
                        cache.recurrent.as_ref(),
                        cache.conv.as_ref(),
                        c.rms_norm_eps as f32,
                        self.gguf(),
                        c.output_gate_type == "sigmoid",
                    )?
                } else {
                    crate::kernels::qwen4::metal::gdn_prefill_fused_force_non_nax(
                        &qkv,
                        &z_flat,
                        &a,
                        &b,
                        &conv,
                        &scale,
                        &dt,
                        &norm,
                        cache.recurrent.as_ref(),
                        cache.conv.as_ref(),
                        c.rms_norm_eps as f32,
                        self.gguf(),
                        c.output_gate_type == "sigmoid",
                    )?
                };
                if let Some((y, next_state, next_hist)) = fused_res {
                    if !self.stateless_decision {
                        self.submit_state(
                            &[&next_state, &next_hist],
                            "qwen4::batch::recurrent_state",
                        )?;
                        cache.recurrent = Some(next_state);
                        cache.conv = Some(next_hist);
                    }
                    return self.linear(
                        &y,
                        &format!("{p}.out_proj.weight"),
                        &format!("{g}.ssm_out.weight"),
                    );
                }
            }
        }
        if self.prefill_ckpt.is_some() && !super::super::cuda_qwen4_fast_enabled() {
            // Fail closed: do not publish an incomplete interior checkpoint if
            // GDN fell back off the fused Metal checkpoint kernel.
            self.clear_prefill_ckpt();
        }
        let (a_prep, b_prep) = if !super::super::cuda_qwen4_fast_enabled()
            && (a.dtype()? != DType::Float32 || b.dtype()? != DType::Float32)
        {
            (
                if a.dtype()? == DType::Float32 {
                    a
                } else {
                    a.astype(DType::Float32)?
                },
                if b.dtype()? == DType::Float32 {
                    b
                } else {
                    b.astype(DType::Float32)?
                },
            )
        } else {
            (a, b)
        };
        let cuda_gdn_eligible = super::super::cuda_qwen4_fast_enabled()
            && kd == 128
            && vd == 128
            && kh > 0
            && nh > 0
            && nh % kh == 0;
        let old_conv = if ckpt_row.is_some() && cuda_gdn_eligible {
            cache.conv.clone()
        } else {
            None
        };
        let prepared = if ((self.gguf()
            && !super::super::cuda_qwen4_fast_enabled()
            && c.gdn_metal_heads_supported()
            && conv.dtype()? == DType::Float32)
            || cuda_gdn_eligible)
            && c.linear_conv_kernel_dim == 4
            && qkv.dtype()? == DType::BFloat16
        {
            let conv_f32 = if conv.dtype()? == DType::Float32 {
                conv.clone()
            } else {
                conv.astype(DType::Float32)?
            };
            if self.stateless_decision && cuda_gdn_eligible {
                let mut conv_slot = cache.conv.clone();
                math::gdn_prepare(
                    &qkv,
                    &a_prep,
                    &b_prep,
                    &conv_f32,
                    &mut conv_slot,
                    &scale,
                    &dt,
                )?
            } else {
                math::gdn_prepare(
                    &qkv,
                    &a_prep,
                    &b_prep,
                    &conv_f32,
                    &mut cache.conv,
                    &scale,
                    &dt,
                )?
            }
        } else {
            None
        };
        let ckpt_hist =
            if let Some(r) = ckpt_row.filter(|_| prepared.is_some() && cuda_gdn_eligible) {
                let hist_len = c.linear_conv_kernel_dim - 1;
                let width = qkv.shape_at(2)?;
                let qkv_2d = qkv.reshape(&[t, width])?;
                let hist = if r >= hist_len {
                    // Deep-copy the 3-row slice so the tiny checkpoint does not pin
                    // the full `[1, t, width]` `qkv` prefill allocation.
                    qkv_2d
                        .slice_axis(0, (r - hist_len) as i64, r as i64)?
                        .deep_copy()?
                } else {
                    let need_old = hist_len - r;
                    let tail = match old_conv.as_ref() {
                        Some(old) => old.slice_axis(0, r as i64, hist_len as i64)?,
                        None => MxArray::zeros(&[need_old as i64, width], Some(qkv.dtype()?))?,
                    };
                    let head = qkv_2d.slice_axis(0, 0, r as i64)?;
                    MxArray::concatenate(&tail, &head, 0)?
                };
                Some(hist)
            } else {
                None
            };
        let state = match &cache.recurrent {
            Some(s) => s.clone(),
            None => MxArray::zeros(&[1, nh, vd, kd], Some(DType::Float32))?,
        };
        if let Some(output) = self.cuda_gdn_batch(
            prepared.as_ref(),
            &z,
            &norm,
            &state,
            t,
            i,
            &p,
            &g,
            cache,
            ckpt_row.zip(ckpt_hist),
        )? {
            return Ok(output);
        }
        if self.prefill_ckpt.is_some() {
            // Fail closed: do not publish an incomplete interior checkpoint if
            // GDN fell back off the CUDA GDN checkpoint path.
            self.clear_prefill_ckpt();
        }
        let [q, k, v, decay, beta] = if let Some([q, k, v, decay, beta]) = prepared {
            if crate::engine::persistence::compiled_forward_backend_available() {
                [q, k, v, decay, beta]
            } else {
                let (q, k) = if self.gguf() {
                    (q, k)
                } else {
                    (
                        q.repeat((nh / kh) as i32, 2)?,
                        k.repeat((nh / kh) as i32, 2)?,
                    )
                };
                [
                    q.astype(DType::Float32)?,
                    k.astype(DType::Float32)?,
                    v.astype(DType::Float32)?,
                    decay,
                    beta,
                ]
            }
        } else {
            let a_f32 = if a_prep.dtype()? == DType::Float32 {
                a_prep
            } else {
                a_prep.astype(DType::Float32)?
            };
            let b_f32 = if b_prep.dtype()? == DType::Float32 {
                b_prep
            } else {
                b_prep.astype(DType::Float32)?
            };
            let qkv = math::conv_sequence(&qkv, &conv, &mut cache.conv, c.linear_conv_kernel_dim)?;
            let q = math::l2(&qkv.slice_axis(2, 0, kh * kd)?.reshape(&[1, t, kh, kd])?)?
                .mul_scalar((kd as f64).powf(-0.5))?;
            let k = math::l2(
                &qkv.slice_axis(2, kh * kd, 2 * kh * kd)?
                    .reshape(&[1, t, kh, kd])?,
            )?;
            let v = qkv
                .slice_axis(2, 2 * kh * kd, 2 * kh * kd + nh * vd)?
                .reshape(&[1, t, nh, vd])?
                .astype(DType::Float32)?;
            let (q, k) = if self.gguf() {
                (q, k)
            } else {
                (
                    q.repeat((nh / kh) as i32, 2)?,
                    k.repeat((nh / kh) as i32, 2)?,
                )
            };
            let (decay, beta) = math::gdn_gates(&a_f32, &b_f32, &scale, &dt)?;
            [
                q.astype(DType::Float32)?,
                k.astype(DType::Float32)?,
                v,
                decay,
                beta,
            ]
        };

        let (out, state) = math::recurrent_sequence(&q, &k, &v, &decay, &beta, &state)?;

        self.submit_state(&[&state], "qwen4::batch::recurrent_state")?;
        cache.recurrent = Some(state);
        let replay = if c.output_gate_type == "sigmoid" {
            math::gdn_epilogue(&out, &z, &norm, c.rms_norm_eps)?
        } else {
            None
        };
        let out = if let Some(replay) = replay {
            replay.reshape(&[1, t, nh * vd])?
        } else {
            let out = math::norm(
                &out.astype(x.dtype()?)?,
                &norm,
                c.linear_value_head_dim,
                c.rms_norm_eps,
                false,
            )?
            .astype(DType::Float32)?;
            let z = z.astype(DType::Float32)?;
            let out = if c.output_gate_type == "sigmoid" {
                math::sigmoid_mul(&z, &out)?
            } else {
                math::swiglu(&z, &out)?
            };

            out.astype(x.dtype()?)?.reshape(&[1, t, nh * vd])?
        };

        let output = self.linear(
            &out,
            &format!("{p}.out_proj.weight"),
            &format!("{g}.ssm_out.weight"),
        )?;

        Ok(output)
    }

    pub(super) fn mlp_batch(&mut self, rows: &[MxArray], i: usize) -> Result<Vec<MxArray>> {
        let x = MxArray::concatenate_many(rows.iter().collect(), Some(1))?;
        let out = self.mlp_matrix(&x, i)?;
        (0..rows.len())
            .map(|j| out.slice_axis(1, j as i64, j as i64 + 1))
            .collect()
    }

    pub(super) fn mlp_matrix(&mut self, x: &MxArray, i: usize) -> Result<MxArray> {
        self.mlp_matrix_for_attention(x, i, None)
    }

    pub(super) fn mlp_matrix_for_attention(
        &mut self,
        x: &MxArray,
        i: usize,
        carried: Option<hyper::CarriedHc>,
    ) -> Result<MxArray> {
        let ple_ready = self.weights.pinned_ple_bytes() > 0;
        Ok(self
            .mlp_matrix_for_attention_next(x, i, carried, false, false, ple_ready)?
            .0)
    }

    /// Whether layer `i`'s prefill MLP should flush a mid-pass async graph barrier.
    ///
    /// Flushes right before an unpinned disk-backed PLE layer
    /// (`ple_meta_for(i + 1).is_some() && pinned_ple_bytes() == 0`, e.g. Layer 0
    /// before Layer 1 PLE) via non-blocking `flush_graph_barrier_with_context` /
    /// `async_eval_arrays_with_context` so Layer `i` executes on GPU in parallel
    /// while `PlePool` decodes Layer `i + 1`'s PLE rows. When PLE is host-pinned
    /// (`pinned_ple_bytes() > 0`), skips that pre-PLE flush (zero disk PLE I/O).
    ///
    /// - CUDA direct prefill: before unpinned PLE layers plus memory-aware
    ///   cadence (every 20 layers on `>= 64 GiB` GPU/unified memory, every 6
    ///   layers on `< 64 GiB` GPUs), skipping the final layer (already flushed
    ///   with final logits + pending pool writes at the chunk barrier).
    /// - Metal direct identity-ready prefill (`!direct_fill_pending`): before
    ///   unpinned PLE layers plus relaxed memory-aware cadence (every 20 layers
    ///   on >= 64 GiB unified memory, every 6 layers on < 64 GiB Macs) when not
    ///   paced by `step_resumable_prefill_pass`, skipping the final layer
    ///   (already flushed at the chunk barrier).
    /// - Partial-slot / `DirectFill` / non-async prefill: preserves the existing
    ///   `i = 0, 1, 4, 7, ...` overlap schedule (plus before any unpinned PLE layer).
    pub fn prefill_should_submit_mlp(&self, i: usize) -> bool {
        self.prefill_should_submit_mlp_with_pacing(i, false)
    }

    /// Pacing-aware variant of [`Self::prefill_should_submit_mlp`]: when
    /// `metal_paced` is true (`step_resumable_prefill_pass` already flushes at
    /// every 4/8-layer paced window boundary), skips redundant direct-identity
    /// cadence flushes (e.g. `i == 19`).
    pub fn prefill_should_submit_mlp_with_pacing(&self, i: usize, metal_paced: bool) -> bool {
        self.prefill_should_submit_mlp_with_options(
            i,
            metal_paced,
            self.weights.pinned_ple_bytes() > 0,
        )
    }

    /// Pure-parameter CUDA branch of [`Self::prefill_should_submit_mlp_with_options`]
    /// for deterministic unit tests across device memory sizes and PLE pinning.
    pub fn prefill_should_submit_mlp_cuda_with_options(
        &self,
        i: usize,
        ple_pinned: bool,
        total_device_bytes: u64,
    ) -> bool {
        if i + 1 >= self.config.num_hidden_layers {
            return false;
        }
        if self.ple_meta_for(i + 1).is_some() && !ple_pinned {
            return true;
        }
        let cadence = prefill_cuda_submit_cadence(total_device_bytes);
        (i + 1).is_multiple_of(cadence)
    }

    /// Pure-flag variant of [`Self::prefill_should_submit_mlp_with_pacing`] for
    /// deterministic unit tests covering pinned vs unpinned PLE.
    pub fn prefill_should_submit_mlp_with_options(
        &self,
        i: usize,
        metal_paced: bool,
        ple_pinned: bool,
    ) -> bool {
        if self.cuda_deferred_state() {
            return self.prefill_should_submit_mlp_cuda_with_options(
                i,
                ple_pinned,
                crate::accelerator::caps().total_device_bytes,
            );
        }
        if self.device_routes.is_direct_identity() && !self.weights.direct_fill_pending() {
            let last_layer = i + 1 >= self.config.num_hidden_layers;
            if last_layer {
                return false;
            }
            if self.ple_meta_for(i + 1).is_some() && !ple_pinned {
                return true;
            }
            if metal_paced {
                return false;
            }
            const LARGE_RAM_BYTES: u64 = 64 << 30;
            let cadence = if self
                .weights
                .plan
                .physical_bytes
                .is_some_and(|p| p >= LARGE_RAM_BYTES)
            {
                20
            } else {
                6
            };
            return (i + 1).is_multiple_of(cadence);
        }
        !self.async_device_prefill()
            || i == 0
            || (i >= 1 && (i - 1).is_multiple_of(3))
            || (self.ple_meta_for(i + 1).is_some() && !ple_pinned)
    }

    /// Submit batched MLP frontier `arrays`, bundling any pending CUDA paged KV
    /// pool writes into the same `async_eval` wave when `cuda_deferred_state()`
    /// is active so QSA layers do not trigger separate per-layer pool-write waves.
    fn submit_mlp_with_cuda_pool_writes(&mut self, arrays: &[&MxArray]) -> Result<()> {
        let cuda_pool_writes = if self.cuda_deferred_state() {
            self.paged
                .as_ref()
                .map(crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::pending_pool_write_arrays_for_eval)
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        if cuda_pool_writes.is_empty() {
            self.submit(arrays, "qwen4::batch::mlp")
        } else {
            let mut submit_refs: Vec<&MxArray> =
                Vec::with_capacity(arrays.len() + cuda_pool_writes.len());
            submit_refs.extend_from_slice(arrays);
            submit_refs.extend(cuda_pool_writes.iter());
            self.submit(&submit_refs, "qwen4::batch::mlp")?;
            if let Some(adapter) = self.paged.as_mut() {
                adapter.mark_pending_pool_writes_submitted();
            }
            Ok(())
        }
    }

    pub(super) fn mlp_matrix_for_attention_next(
        &mut self,
        x: &MxArray,
        i: usize,
        carried: Option<hyper::CarriedHc>,
        fuse_next_attn: bool,
        metal_paced: bool,
        ple_ready: bool,
    ) -> Result<(MxArray, Option<hyper::CarriedHc>)> {
        let (mixed, gate) = self.mlp_mix(x, i, carried)?;
        let branch = self.moe_batch(&mixed, i)?;
        let gate = gate
            .ok_or_else(|| Error::from_reason("Qwen4 batched MLP is missing its injection gate"))?;
        let next_layer = i + 1;
        let can_fuse_next = fuse_next_attn
            && (super::super::cuda_qwen4_fast_enabled()
                || (self.gguf()
                    && crate::engine::persistence::compiled_forward_backend_available()))
            && next_layer < self.config.num_hidden_layers
            && !self.config.ple_layer_ids.contains(&(next_layer + 1));
        let (out, next_carried) = if can_fuse_next {
            self.inject_for_hc_prologue_carried(
                x,
                &branch,
                &gate,
                &format!("layers.{next_layer}.attn_hyper_connection"),
                &format!("blk.{next_layer}.hc_attn"),
                true,
                true,
            )?
        } else {
            (Self::inject(x, &branch, &gate)?, None)
        };
        if self.prefill_should_submit_mlp_with_options(i, metal_paced, ple_ready) {
            if let Some(ref next) = next_carried {
                let extra = next.extra_eval_arrays();
                let mut submit_refs: Vec<&MxArray> = Vec::with_capacity(3 + extra.len());
                submit_refs.push(&out);
                next.push_eval_roots(&mut submit_refs);
                submit_refs.extend(extra.iter());
                self.submit_mlp_with_cuda_pool_writes(&submit_refs)?;
            } else {
                self.submit_mlp_with_cuda_pool_writes(&[&out])?;
            }
        }
        Ok((out, next_carried))
    }

    /// Layer `i`'s MLP input from the residual stream `x` (the hyper mix)
    /// and its injection gate.
    pub(super) fn mlp_mix(
        &mut self,
        x: &MxArray,
        i: usize,
        carried: Option<hyper::CarriedHc>,
    ) -> Result<(MxArray, Option<MxArray>)> {
        self.hyper_with_carried(
            x,
            &format!("layers.{i}.mlp_hyper_connection"),
            &format!("blk.{i}.hc_ffn"),
            true,
            carried,
        )
    }

    /// The residual stream after layer `i`'s MLP: `branch` injected into `x`.
    pub(super) fn mlp_inject(
        &mut self,
        x: &MxArray,
        branch: &MxArray,
        gate: Option<MxArray>,
        i: usize,
        ple_ready: bool,
    ) -> Result<MxArray> {
        let gate = gate
            .ok_or_else(|| Error::from_reason("Qwen4 batched MLP is missing its injection gate"))?;
        let out = Self::inject(x, branch, &gate)?;
        // The next router readback (or final window output) fences this
        // graph. Slot-bank readers remain retained until their own fence.
        // Submit Layer 0 immediately so GPU overlaps with Layer 1 PLE, then
        // groups of three.
        if self.prefill_should_submit_mlp_with_options(i, false, ple_ready) {
            self.submit_mlp_with_cuda_pool_writes(&[&out])?;
        }

        Ok(out)
    }

    /// Execute layer `layer`'s prefill MoE through the single-primitive AOT
    /// `Qwen4PrefillMoe` pipeline (route sort + gather + unified indirect
    /// `gate_up` + full-rate BF16×F16 `down` + fused `combine`).
    ///
    /// Unifies the layer's quantized shared expert inside the same primitive
    /// whenever resident and format-compatible; otherwise computes routed sum
    /// via `Qwen4PrefillMoe` (`shared = None`) and adds `with_shared_expert`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_prefill_moe_fused(
        &mut self,
        x: &MxArray,
        route_indices: &MxArray,
        route_weights: &MxArray,
        slot_table: Option<&MxArray>,
        routed: PrefillMoeRouted<'_>,
        num_experts: usize,
        layer: usize,
    ) -> Result<Option<MxArray>> {
        use crate::kernels::qwen4::metal as km;
        if !prefill_moe_fused_enabled() || x.dtype()? != DType::BFloat16 {
            return Ok(None);
        }
        let tokens = x.shape_at(1)? as usize;
        let top_k = self.config.num_experts_per_tok;
        let h = self.config.hidden_size;
        let d_ff = self.config.moe_intermediate_size;
        if tokens == 0
            || tokens > 4096
            || top_k == 0
            || top_k > 16
            || num_experts == 0
            || num_experts > 512
            || h < 32
            || !h.is_multiple_of(32)
            || d_ff < 32
            || !d_ff.is_multiple_of(32)
        {
            return Ok(None);
        }
        if !matches!(route_indices.dtype()?, DType::Uint32 | DType::Int32)
            || !matches!(route_weights.dtype()?, DType::Float32 | DType::BFloat16)
        {
            return Ok(None);
        }

        let (
            routed_gate_w,
            routed_gate_s,
            routed_gate_b,
            routed_up_w,
            routed_up_s,
            routed_up_b,
            routed_down_w,
            routed_down_s,
            routed_down_b,
            routed_gu_fmt,
            routed_dn_fmt,
        ) = match routed {
            PrefillMoeRouted::Separate { gate, up, down } => {
                let (Some(g_fmt), Some(u_fmt), Some(d_fmt)) = (
                    prefill_moe_weight_fmt(gate),
                    prefill_moe_weight_fmt(up),
                    prefill_moe_weight_fmt(down),
                ) else {
                    return Ok(None);
                };
                if g_fmt != u_fmt {
                    return Ok(None);
                }
                let (Some(rg_s), Some(ru_s), Some(rd_s)) = (&gate.scales, &up.scales, &down.scales)
                else {
                    return Ok(None);
                };
                (
                    &gate.values,
                    rg_s,
                    gate.biases.as_ref(),
                    Some(&up.values),
                    Some(ru_s),
                    up.biases.as_ref(),
                    &down.values,
                    rd_s,
                    down.biases.as_ref(),
                    g_fmt,
                    d_fmt,
                )
            }
            PrefillMoeRouted::Fused { gate_up, down } => {
                let (Some(gu_fmt), Some(d_fmt)) = (
                    prefill_moe_weight_fmt(gate_up),
                    prefill_moe_weight_fmt(down),
                ) else {
                    return Ok(None);
                };
                let (Some(rg_s), Some(rd_s)) = (&gate_up.scales, &down.scales) else {
                    return Ok(None);
                };
                (
                    &gate_up.values,
                    rg_s,
                    gate_up.biases.as_ref(),
                    None,
                    None,
                    None,
                    &down.values,
                    rd_s,
                    down.biases.as_ref(),
                    gu_fmt,
                    d_fmt,
                )
            }
        };

        // Try unifying the layer's quantized shared expert inside the same
        // primitive (zero extra dispatch/readback; saves shared activations).
        let sg_key = self.key(
            &format!("layers.{layer}.mlp.shared_expert.gate_proj.weight"),
            &format!("blk.{layer}.ffn_gate_shexp.weight"),
        );
        let su_key = self.key(
            &format!("layers.{layer}.mlp.shared_expert.up_proj.weight"),
            &format!("blk.{layer}.ffn_up_shexp.weight"),
        );
        let sd_key = self.key(
            &format!("layers.{layer}.mlp.shared_expert.down_proj.weight"),
            &format!("blk.{layer}.ffn_down_shexp.weight"),
        );
        let shared_banks = match (
            self.weights.resident_bank(&sg_key),
            self.weights.resident_bank(&su_key),
            self.weights.resident_bank(&sd_key),
        ) {
            (Some(sg), Some(su), Some(sd)) => {
                match (
                    prefill_moe_weight_fmt(&sg),
                    prefill_moe_weight_fmt(&su),
                    prefill_moe_weight_fmt(&sd),
                ) {
                    (Some(sg_fmt), Some(su_fmt), Some(sd_fmt))
                        if sg_fmt == su_fmt
                            && sg.values.shape_at(0)? >= 32
                            && sg.values.shape_at(0)? % 32 == 0 =>
                    {
                        Some((sg, su, sd, sg_fmt, sd_fmt))
                    }
                    _ => None,
                }
            }
            _ => None,
        };

        if let Some((sg, su, sd, s_gu_fmt, s_dn_fmt)) = shared_banks
            && let (Some(sg_s), Some(su_s), Some(sd_s)) = (&sg.scales, &su.scales, &sd.scales)
        {
            let shared_gate_logit = self.linear(
                x,
                &format!("layers.{layer}.mlp.shared_expert_gate.weight"),
                &format!("blk.{layer}.ffn_gate_inp_shexp.weight"),
            )?;
            if shared_gate_logit.size()? == tokens as u64
                && matches!(shared_gate_logit.dtype()?, DType::BFloat16 | DType::Float32)
            {
                let args = km::PrefillMoeFusedInputs {
                    x,
                    route_indices,
                    route_weights,
                    slot_table,
                    routed_gate_w,
                    routed_gate_s,
                    routed_gate_b,
                    routed_up_w,
                    routed_up_s,
                    routed_up_b,
                    routed_down_w,
                    routed_down_s,
                    routed_down_b,
                    shared: Some(km::PrefillMoeSharedInputs {
                        gate_w: &sg.values,
                        gate_s: sg_s,
                        gate_b: sg.biases.as_ref(),
                        up_w: Some(&su.values),
                        up_s: Some(su_s),
                        up_b: su.biases.as_ref(),
                        down_w: &sd.values,
                        down_s: sd_s,
                        down_b: sd.biases.as_ref(),
                        shared_gate_logit: Some(&shared_gate_logit),
                        gu_fmt: s_gu_fmt,
                        dn_fmt: s_dn_fmt,
                    }),
                    num_experts,
                    top_k,
                    routed_gu_fmt,
                    routed_dn_fmt,
                };
                if let Some(out) = km::prefill_moe_fused(&args)? {
                    return Ok(Some(out));
                }
            }
        }

        // Routed-only unified prefill (e.g. dense BF16/F32 shared expert),
        // then add the gated shared expert normally.
        let args = km::PrefillMoeFusedInputs {
            x,
            route_indices,
            route_weights,
            slot_table,
            routed_gate_w,
            routed_gate_s,
            routed_gate_b,
            routed_up_w,
            routed_up_s,
            routed_up_b,
            routed_down_w,
            routed_down_s,
            routed_down_b,
            shared: None,
            num_experts,
            top_k,
            routed_gu_fmt,
            routed_dn_fmt,
        };
        let Some(routed_sum) = km::prefill_moe_fused(&args)? else {
            return Ok(None);
        };
        self.with_shared_expert(x, &routed_sum, layer).map(Some)
    }

    /// Host-routed small-batch MoE path (`device_routes.is_off()`, `1 <= M <= 32`)
    /// through AOT `Qwen4GroupedMoe` (`rows::routed_shared_experts`) when routed
    /// and shared expert banks are resident, direct-resident, or full-capacity
    /// partial-slot banks (e.g. warm cache suffix passes of `1..=32` tokens on
    /// `Qwen4-35B-A3B` and K-quant down models).
    fn host_grouped_moe_fused(
        &mut self,
        x: &MxArray,
        selected: &MxArray,
        scores: &MxArray,
        i: usize,
    ) -> Result<Option<MxArray>> {
        if !prefill_moe_fused_enabled() || !self.gguf() || x.dtype()? != DType::BFloat16 {
            return Ok(None);
        }
        let tokens = x.shape_at(1)?;
        if !(1..=32).contains(&tokens) {
            return Ok(None);
        }
        let shared = ["gate", "up", "down"].map(|part| {
            self.weights
                .resident_bank(&format!("blk.{i}.ffn_{part}_shexp.weight"))
        });
        let [Some(sg), Some(su), Some(sd)] = shared else {
            return Ok(None);
        };
        let shared = [sg, su, sd];
        enum SlotFinish {
            None,
            Direct,
            DeferReduction,
        }
        let c = self.config.clone();
        let (banks, local, slot_finish) = if let Some(banks) = self.resident_banks(i) {
            (banks, selected.reshape(&[-1])?, SlotFinish::None)
        } else if let Some((banks, local, _)) =
            self.metal_direct_resident_banks(i, selected, tokens)?
        {
            (banks, local, SlotFinish::Direct)
        } else if tokens == 1
            && self.gguf()
            && self.weights.plan.direct
            && crate::engine::persistence::compiled_forward_backend_available()
            && let Some((banks, local)) = self.weights.device_expert_slots(i, selected)?
        {
            (banks, local, SlotFinish::Direct)
        } else if self.verification.is_none() && !self.weights.plan.direct {
            let capacity = self
                .weights
                .expert_slot_capacity(c.num_experts, c.num_experts_per_tok)?;
            if capacity >= c.num_experts && capacity <= 512 {
                let ids = selected.to_uint32()?;
                let order = super::super::route_plan::expert_order(&ids, c.num_experts)
                    .map_err(Error::from_reason)?;
                if order.len() <= capacity {
                    self.check_cancelled()?;
                    if let Some((banks, slots, _)) =
                        self.weights
                            .expert_slots(i, c.num_experts, c.num_experts_per_tok, &ids)?
                    {
                        let local = MxArray::from_uint32(&slots, &[slots.len() as i64])?;
                        (banks, local, SlotFinish::DeferReduction)
                    } else {
                        return Ok(None);
                    }
                } else {
                    return Ok(None);
                }
            } else {
                return Ok(None);
            }
        } else {
            return Ok(None);
        };
        // Preserve bit-exact `HostGate` (< E partial slots) <-> `Direct`
        // prefix-state promotion parity on the legacy Qwen3.8-Flash-Next
        // affine-down shape (`H=2560, I=640, top_k=10`) for `M <= 32`, where
        // `routed_experts` (`M <= 8`) and `window_expert_rows` (`M = 9..=32`)
        // already run on both sides (AR decode & MTP verify still take
        // `Qwen4GroupedMoe` via `device_routes`).
        if c.hidden_size == 2560
            && c.moe_intermediate_size == 640
            && c.num_experts_per_tok == 10
            && banks[2].mode == "affine"
        {
            return Ok(None);
        }
        let shared_gate = self.linear(
            x,
            &format!("layers.{i}.mlp.shared_expert_gate.weight"),
            &format!("blk.{i}.ffn_gate_inp_shexp.weight"),
        )?;
        let Some(out) =
            math::rows::routed_shared_experts(x, &local, scores, &banks, &shared, &shared_gate)?
        else {
            return Ok(None);
        };
        match slot_finish {
            SlotFinish::None => {}
            SlotFinish::Direct => self.weights.finish_expert_slots(i, &out)?,
            SlotFinish::DeferReduction => self.weights.defer_expert_reduction(i, &out)?,
        }
        Ok(Some(out))
    }

    /// Host-routed prefill path (`device_routes.is_off()`, `33 <= M <= 4096`)
    /// through AOT `Qwen4PrefillMoe` for resident, direct-resident, and
    /// full-capacity single-window partial-slot banks.
    fn host_prefill_moe_fused(
        &mut self,
        x: &MxArray,
        selected: &MxArray,
        scores: &MxArray,
        i: usize,
    ) -> Result<Option<MxArray>> {
        if !prefill_moe_fused_enabled() || x.dtype()? != DType::BFloat16 {
            return Ok(None);
        }
        let tokens = x.shape_at(1)?;
        if !(33..=4096).contains(&tokens) {
            return Ok(None);
        }
        if let Some(banks) = self.resident_banks(i) {
            let ids = selected.reshape(&[-1])?;
            return self.run_prefill_moe_fused(
                x,
                &ids,
                scores,
                None,
                PrefillMoeRouted::Separate {
                    gate: &banks[0],
                    up: &banks[1],
                    down: &banks[2],
                },
                self.config.num_experts,
                i,
            );
        }
        if !self.gguf()
            && let (Some(gate_up), Some(down)) = (
                self.weights
                    .resident_bank(&format!("layers.{i}.mlp.experts.gate_up_proj")),
                self.weights
                    .resident_bank(&format!("layers.{i}.mlp.experts.down_proj")),
            )
        {
            let ids = selected.reshape(&[-1])?;
            return self.run_prefill_moe_fused(
                x,
                &ids,
                scores,
                None,
                PrefillMoeRouted::Fused {
                    gate_up: &gate_up,
                    down: &down,
                },
                self.config.num_experts,
                i,
            );
        }
        if let Some((banks, local, experts)) =
            self.metal_direct_resident_banks(i, selected, tokens)?
        {
            if let Some(out) = self.run_prefill_moe_fused(
                x,
                &local,
                scores,
                None,
                PrefillMoeRouted::Separate {
                    gate: &banks[0],
                    up: &banks[1],
                    down: &banks[2],
                },
                experts,
                i,
            )? {
                self.weights.finish_expert_slots(i, &out)?;
                return Ok(Some(out));
            }
            return Ok(None);
        }
        if self.gguf() && self.verification.is_none() && !self.weights.plan.direct {
            let c = self.config.clone();
            let capacity = self
                .weights
                .expert_slot_capacity(c.num_experts, c.num_experts_per_tok)?;
            // Only activate on partial-slot banks that hold the full expert set
            // so partial-capacity multi-group tests stay bit-exact with union_expert_rows
            // while single-window ordinary runs match tentative runs bit-for-bit.
            if capacity >= c.num_experts && capacity <= 512 {
                let ids = selected.to_uint32()?;
                let order = super::super::route_plan::expert_order(&ids, c.num_experts)
                    .map_err(Error::from_reason)?;
                if order.len() <= capacity {
                    self.check_cancelled()?;
                    if let Some((banks, slots, count)) =
                        self.weights
                            .expert_slots(i, c.num_experts, c.num_experts_per_tok, &ids)?
                    {
                        let local = MxArray::from_uint32(&slots, &[slots.len() as i64])?;
                        if let Some(out) = self.run_prefill_moe_fused(
                            x,
                            &local,
                            scores,
                            None,
                            PrefillMoeRouted::Separate {
                                gate: &banks[0],
                                up: &banks[1],
                                down: &banks[2],
                            },
                            count,
                            i,
                        )? {
                            self.weights.defer_expert_reduction(i, &out)?;
                            return Ok(Some(out));
                        }
                    }
                }
            }
        }
        Ok(None)
    }

    pub fn moe_batch(&mut self, x: &MxArray, i: usize) -> Result<MxArray> {
        let (selected, scores, logits) = self.route_window_with_logits(x, i)?;
        let small_direct = self.device_routes.is_direct_identity() && x.shape_at(1)? <= 32;
        if small_direct && let Some(out) = self.host_grouped_moe_fused(x, &selected, &scores, i)? {
            return Ok(out);
        }
        if self.device_routes.is_active()
            && !small_direct
            && let Some(out) = self.tentative_prefill_moe_fused(x, &selected, &scores, i)?
        {
            return Ok(out);
        }
        if self.device_routes.is_off()
            && let Some(out) = self.cuda_fused_moe(x, &selected, &scores, Some(&logits), i)?
        {
            return Ok(out);
        }
        if self.device_routes.is_off()
            && let Some(out) = self.host_grouped_moe_fused(x, &selected, &scores, i)?
        {
            return Ok(out);
        }
        if self.device_routes.is_off()
            && let Some(out) = self.host_prefill_moe_fused(x, &selected, &scores, i)?
        {
            return Ok(out);
        }
        let sum = self.expert_rows_for(x, &selected, &scores, i)?;
        self.with_shared_expert(x, &sum, i)
    }

    /// The MoE output of layer `i` over the MLP input `x`: the routed `sum`
    /// plus the gated shared expert.
    pub(super) fn with_shared_expert(
        &mut self,
        x: &MxArray,
        sum: &MxArray,
        i: usize,
    ) -> Result<MxArray> {
        let (shared, gate) = self.shared_expert_parts(x, i)?;
        sum.astype(x.dtype()?)?
            .add(&math::sigmoid_mul(&gate, &shared)?)
    }

    /// Layer `i`'s router over the rows of `x`: each row's top experts
    /// `[1, T, top]` and their normalized scores `[1, T * top, 1]`.
    pub fn route_window(&mut self, x: &MxArray, i: usize) -> Result<(MxArray, MxArray)> {
        let (selected, scores, _) = self.route_window_with_logits(x, i)?;
        Ok((selected, scores))
    }

    /// Layer `i`'s router over the rows of `x`, also returning raw router logits
    /// `[1, T, E]` for fused CUDA K-quant MoE dispatch.
    fn route_window_with_logits(
        &mut self,
        x: &MxArray,
        i: usize,
    ) -> Result<(MxArray, MxArray, MxArray)> {
        let c = self.config.clone();
        let tokens = x.shape()?[1] as usize;
        let logits = self.linear(
            x,
            &format!("layers.{i}.mlp.gate.weight"),
            &format!("blk.{i}.ffn_gate_inp.weight"),
        )?;
        let top = c.num_experts_per_tok;
        let (selected, scores) = if let Some(routes) = math::prefill_routes(&logits, top)? {
            routes
        } else {
            let probs = Activations::softmax_precise(&logits, Some(-1))?;
            let selected = probs.argpartition(-(top as i32), Some(-1))?.slice_axis(
                2,
                (c.num_experts - top) as i64,
                c.num_experts as i64,
            )?;
            let scores = probs.take_along_axis(&selected, -1)?;
            let scores = scores.div(&scores.sum(Some(&[-1]), Some(true))?)?;
            (selected, scores)
        };
        let scores = scores.reshape(&[1, (tokens * top) as i64, 1])?;
        Ok((selected, scores, logits))
    }

    /// The routed experts' weighted sum over the rows of `x` for the routes
    /// `route_window` gave, before the shared expert.
    pub(super) fn expert_rows_for(
        &mut self,
        x: &MxArray,
        selected: &MxArray,
        scores: &MxArray,
        i: usize,
    ) -> Result<MxArray> {
        let c = self.config.clone();
        let tokens = x.shape()?[1] as usize;
        let top = c.num_experts_per_tok;
        let resident = if self.device_routes.is_active()
            && (!self.device_routes.is_direct_identity() || tokens > 32)
        {
            Some(self.tentative_prefill_experts(x, selected, scores, i)?)
        } else {
            self.resident_experts(x, selected, scores, i)?
        };
        if let Some(sum) = resident {
            return Ok(sum);
        }
        let ids = selected.to_uint32()?;
        if let Some(out) = self.slotted_experts(x, &ids, scores, i)? {
            return Ok(out);
        }
        let p = format!("layers.{i}.mlp");
        let g = format!("blk.{i}");
        let mut groups: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (slot, &expert) in ids.iter().enumerate() {
            groups.entry(expert).or_default().push(slot);
        }
        let mut weighted: Vec<Option<MxArray>> = vec![None; tokens * top];
        for (expert, slots) in groups {
            self.check_cancelled()?;
            let indices = MxArray::from_int32(
                &slots.iter().map(|s| (s / top) as i32).collect::<Vec<_>>(),
                &[slots.len() as i64],
            )?;
            let input = x.take(&indices, 1)?;
            let e = expert as usize;
            let m = c.moe_intermediate_size;
            let (gate, up) = if self.gguf() {
                (
                    self.weights
                        .read(&format!("{g}.ffn_gate_exps.weight"), e * m, m)?
                        .linear(&input)?,
                    self.weights
                        .read(&format!("{g}.ffn_up_exps.weight"), e * m, m)?
                        .linear(&input)?,
                )
            } else {
                let key = self.key(&format!("{p}.experts.gate_up_proj"), "");
                let both = self.weights.read(&key, e * 2 * m, 2 * m)?.linear(&input)?;
                (
                    both.slice_axis(2, 0, m as i64)?,
                    both.slice_axis(2, m as i64, 2 * m as i64)?,
                )
            };
            let hidden = math::swiglu(&gate, &up)?;
            let key = self.key(
                &format!("{p}.experts.down_proj"),
                &format!("{g}.ffn_down_exps.weight"),
            );
            let out = self
                .weights
                .read(&key, e * c.hidden_size, c.hidden_size)?
                .linear(&hidden)?;
            // Retain at most this expert's three matrices in the pending graph.
            MxArray::eval_arrays_with_context(&[&out], "qwen4::batch::expert")?;
            for (j, slot) in slots.into_iter().enumerate() {
                weighted[slot] = Some(
                    out.slice_axis(1, j as i64, j as i64 + 1)?
                        .mul(&scores.slice_axis(1, slot as i64, slot as i64 + 1)?)?,
                );
            }
        }
        // Restore each token's original router order before reduction. Sorting
        // expert loads must not reorder the floating-point accumulation.
        let weighted = weighted
            .iter()
            .map(|row| {
                row.as_ref().ok_or_else(|| {
                    Error::from_reason("Qwen4 MoE did not populate every routed output row")
                })
            })
            .collect::<Result<Vec<_>>>()?;
        MxArray::concatenate_many(weighted, Some(1))?
            .reshape(&[1, tokens as i64, top as i64, c.hidden_size as i64])?
            .sum(Some(&[2]), Some(false))
    }
}
