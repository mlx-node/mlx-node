use super::*;
use std::sync::{LazyLock, Mutex, Weak};

/// Carried output from the end of one sublayer's residual injection into the
/// next sublayer's hyper-connection mixer.
pub(in super::super) enum CarriedHc {
    /// Existing path (Metal, decode/verify `M <= 64`, Q8/quantized HC):
    /// pre-normalized `[1, M, 4*H]` tensor (possibly paired with Metal
    /// `CARRIED_HC_PROLOGUE` side-outputs keyed by `Weak<MxHandle>`).
    Normed(MxArray),
    /// CUDA fused L2-tiled BF16 prefill (`M > 64`): already computed
    /// `(mixed [1, M, H], next_gate)` without materializing `[1, M, 4*H]` `normed`.
    Fused {
        mixed: MxArray,
        gate: Option<MxArray>,
    },
}

impl CarriedHc {
    /// Append borrowed eval-root references (`normed`, or `mixed` + `gate`) for
    /// blocking/async eval barriers. Callers must also include
    /// [`Self::extra_eval_arrays`] for Metal carried prologue side-outputs.
    pub(super) fn push_eval_roots<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        match self {
            Self::Normed(n) => out.push(n),
            Self::Fused { mixed, gate } => {
                out.push(mixed);
                if let Some(g) = gate {
                    out.push(g);
                }
            }
        }
    }

    /// Return any owned side-output arrays (Metal `CARRIED_HC_PROLOGUE`)
    /// that must be rooted alongside [`Self::push_eval_roots`].
    pub(super) fn extra_eval_arrays(&self) -> Vec<MxArray> {
        match self {
            Self::Normed(n) => Decoder::carried_hc_prologue_arrays(n),
            Self::Fused { .. } => Vec::new(),
        }
    }

    /// Push owned clones of every array that must be rooted at a mid-pass eval
    /// barrier (`normed` + Metal prologue outputs, or `mixed` + `gate`).
    pub(super) fn push_owned_eval_arrays(&self, out: &mut Vec<MxArray>) {
        match self {
            Self::Normed(n) => {
                out.push(n.clone());
                out.extend(Decoder::carried_hc_prologue_arrays(n));
            }
            Self::Fused { mixed, gate } => {
                out.push(mixed.clone());
                if let Some(g) = gate {
                    out.push(g.clone());
                }
            }
        }
    }
}

/// Precomputed INT8 `(xq, x_sa)` and/or scaled BF16 `hc_inject` gate emitted
/// alongside `normed` by [`math::rows::hc_prefill_prologue`] at the end of a
/// sublayer and consumed immediately by the next [`Decoder::hyper_with_norm`].
/// Keyed by `Weak<MxHandle>` so dropped arrays are automatically pruned without
/// extending GPU buffer lifetimes or risking pointer-reuse ABA collisions.
struct CarriedHcPrologue {
    normed_weak: Weak<crate::array::MxHandle>,
    down_key: Arc<str>,
    inj_key: Option<Arc<str>>,
    quant: Option<crate::kernels::qwen4::metal::QuantizedPrefillInput>,
    down_out: Option<MxArray>,
    inject_out: Option<MxArray>,
}

static CARRIED_HC_PROLOGUE: LazyLock<Mutex<Vec<CarriedHcPrologue>>> =
    LazyLock::new(|| Mutex::new(Vec::new()));

fn store_carried_hc_prologue(entry: CarriedHcPrologue) {
    if let Ok(mut guard) = CARRIED_HC_PROLOGUE.lock() {
        guard.retain(|e| e.normed_weak.strong_count() > 0);
        guard.push(entry);
    }
}

fn take_carried_hc_prologue(normed: &MxArray, down_key: &str) -> Option<CarriedHcPrologue> {
    let mut guard = CARRIED_HC_PROLOGUE.lock().ok()?;
    guard.retain(|e| e.normed_weak.strong_count() > 0);
    let pos = guard.iter().position(|e| {
        &*e.down_key == down_key
            && e.normed_weak
                .upgrade()
                .is_some_and(|arc| Arc::ptr_eq(&arc, &normed.handle))
    })?;
    Some(guard.swap_remove(pos))
}

/// Returns lightweight handles to any carried prefill-prologue sibling outputs
/// attached to `normed` so mid-chunk `submit` barriers explicitly root them.
fn peek_carried_hc_prologue_arrays(normed: &MxArray) -> Vec<MxArray> {
    let Ok(mut guard) = CARRIED_HC_PROLOGUE.lock() else {
        return Vec::new();
    };
    guard.retain(|e| e.normed_weak.strong_count() > 0);
    let mut out = Vec::new();
    if let Some(entry) = guard.iter().find(|e| {
        e.normed_weak
            .upgrade()
            .is_some_and(|arc| Arc::ptr_eq(&arc, &normed.handle))
    }) {
        if let Some(ref q) = entry.quant {
            out.push(q.xq.clone());
            out.push(q.x_sa.clone());
        }
        if let Some(ref down) = entry.down_out {
            out.push(down.clone());
        }
        if let Some(ref inj) = entry.inject_out {
            out.push(inj.clone());
        }
    }
    out
}

impl Decoder {
    pub fn carried_hc_prologue_arrays(normed: &MxArray) -> Vec<MxArray> {
        peek_carried_hc_prologue_arrays(normed)
    }
    fn down_bank_supports_prefill_int8(
        bank: &super::super::weights::Weight,
        k: usize,
    ) -> Result<bool> {
        if let Some(t64) = bank.tiled64_q8()? {
            return Ok(t64.n >= 64 && t64.n.is_multiple_of(64) && t64.k == k);
        }
        Ok(bank.q8_symmetric_128
            && bank.mode == "affine"
            && bank.bits == 8
            && bank.group == 32
            && bank
                .scales
                .as_ref()
                .is_some_and(|s| s.dtype().ok() == Some(DType::Float16))
            && bank.values.dtype()? == DType::Uint32
            && bank.values.shape_at(0)? >= 64
            && bank.values.shape_at(0)? % 64 == 0
            && bank.values.shape_at(1)? * 4 == k as i64)
    }

    fn try_metal_hc_prefill_prologue_by_keys(
        &mut self,
        x: &MxArray,
        branch_gate: Option<(&MxArray, &MxArray)>,
        keys: &HcKeys,
        inject: bool,
    ) -> Result<Option<(math::rows::HcPrefillPrologue, Arc<str>, Option<Arc<str>>)>> {
        let hc_count = self.config.hc_count;
        let hidden_size = self.config.hidden_size;
        let rms_norm_eps = self.config.rms_norm_eps;
        if crate::accelerator::cuda_ops_available()
            || !crate::engine::persistence::compiled_forward_backend_available()
            || !self.gguf()
            || hc_count != 4
            || hidden_size == 0
            || hidden_size > 4096
            || !hidden_size.is_multiple_of(128)
            || x.ndim()? != 3
            || x.shape_at(0)? != 1
            || x.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        let rows = x.shape_at(1)?;
        let width = hc_count * hidden_size;
        if !(33..=65535).contains(&rows) || x.shape_at(2)? != width as i64 {
            return Ok(None);
        }
        let want_quant = rows > 64
            && self.precision.allow_int8_prefill()
            && crate::kernels::qwen4::metal::prefill_int8_available()
            && self
                .weights
                .resident_bank(&keys.down)
                .is_some_and(|b| Self::down_bank_supports_prefill_int8(&b, width).unwrap_or(false));
        let inj_bank = if inject {
            self.weights.resident_bank(&keys.inject)
        } else {
            None
        };
        let has_bf16_inject = match inj_bank.as_deref() {
            Some(bank) => match bank.bf16_matrix()? {
                Some(w) => w.shape_at(0)? == 4 && w.shape_at(1)? == width as i64,
                None => false,
            },
            None => false,
        };
        if !want_quant && !has_bf16_inject {
            return Ok(None);
        }
        let norm_w = self.dense_by_key(&keys.norm)?;
        let w_inject = if has_bf16_inject {
            inj_bank
                .as_deref()
                .and_then(|b| b.bf16_matrix().ok().flatten())
        } else {
            None
        };
        let inv_hc = 1.0f32 / (hc_count as f32);
        let Some(prologue) = math::rows::hc_prefill_prologue(
            x,
            branch_gate,
            &norm_w,
            w_inject,
            rms_norm_eps,
            inv_hc,
            want_quant,
        )?
        else {
            return Ok(None);
        };
        let matched_inj_key = w_inject.map(|_| Arc::clone(&keys.inject));
        Ok(Some((prologue, Arc::clone(&keys.down), matched_inj_key)))
    }

    /// Single-dispatch Metal decode/verify (`M = 1..=32`) fused `inject_norm`,
    /// `hc_down`, and optional BF16 `hc_inject` keeping `normed` in threadgroup
    /// SRAM (0-ULP).
    fn try_metal_hc_decode_prologue_by_keys(
        &mut self,
        x: &MxArray,
        branch_gate: Option<(&MxArray, &MxArray)>,
        keys: &HcKeys,
        inject: bool,
    ) -> Result<
        Option<(
            crate::kernels::qwen4::metal::FusedDecodeHcOutput,
            Arc<str>,
            Option<Arc<str>>,
        )>,
    > {
        let hc_count = self.config.hc_count;
        let hidden_size = self.config.hidden_size;
        let rms_norm_eps = self.config.rms_norm_eps;
        if !self.precision.allow_fused_decode_hc()
            || crate::accelerator::cuda_ops_available()
            || !crate::engine::persistence::compiled_forward_backend_available()
            || !self.gguf()
            || hc_count != 4
            || hidden_size == 0
            || hidden_size > 3584
            || !hidden_size.is_multiple_of(128)
            || x.ndim()? != 3
            || x.shape_at(0)? != 1
            || x.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        let rows = x.shape_at(1)?;
        let width = hc_count * hidden_size;
        if !(1..=32).contains(&rows) || x.shape_at(2)? != width as i64 {
            return Ok(None);
        }
        if let Some((branch, prev_inj)) = branch_gate
            && (branch.dtype()? != DType::BFloat16
                || prev_inj.dtype()? != DType::BFloat16
                || *branch.shape()? != [1, rows, hidden_size as i64]
                || *prev_inj.shape()? != [1, rows, 4])
        {
            return Ok(None);
        }
        let Some(down_bank) = self.weights.resident_bank(&keys.down) else {
            return Ok(None);
        };
        let is_tiled64 = down_bank.tiled64_q8()?.is_some();
        if is_tiled64 && rows > 4 && self.precision.allow_nax_accum() {
            // At M = 5..=32 on Apple10 NAX, prefer `Qwen4InjectNorm` + split-K
            // NAX `HcDownInjectTiled64Nax` (1 weight pass over `hc_down`, 4*M
            // norm TGs) over per-row scalar `InjectNormHcDownInject` (36*M TGs,
            // M weight passes + 36x redundant 8K RMSNorms).
            return Ok(None);
        }
        let rowmajor_ok = !is_tiled64
            && width <= 12288
            && down_bank.mode == "affine"
            && down_bank.bits == 8
            && down_bank.group == 32
            && down_bank.values.dtype()? == DType::Uint32
            && down_bank
                .scales
                .as_ref()
                .is_some_and(|s| s.dtype().ok() == Some(DType::Float16))
            && (down_bank.q8_symmetric_128 || down_bank.biases.is_some());
        if !is_tiled64 && !rowmajor_ok {
            return Ok(None);
        }
        let norm_w = self.dense_by_key(&keys.norm)?;
        if norm_w.dtype()? != DType::Float32 {
            return Ok(None);
        }
        let inj_bank = if inject {
            self.weights.resident_bank(&keys.inject)
        } else {
            None
        };
        let w_inject = match inj_bank.as_deref() {
            Some(bank) => match bank.bf16_matrix()? {
                Some(w) if w.shape_at(1)? == width as i64 => Some(w),
                _ => None,
            },
            None => None,
        };
        let post_scale = 1.0f32 / (hc_count as f32);
        let fused = if let Some(t64) = down_bank.tiled64_q8()? {
            crate::kernels::qwen4::metal::inject_norm_hc_down_inject(
                x,
                branch_gate,
                &norm_w,
                rms_norm_eps,
                t64.plane0,
                t64.meta,
                None,
                true,
                w_inject,
                post_scale,
            )?
        } else {
            let Some(scales) = &down_bank.scales else {
                return Ok(None);
            };
            let biases = if down_bank.q8_symmetric_128 {
                None
            } else {
                down_bank.biases.as_ref()
            };
            crate::kernels::qwen4::metal::inject_norm_hc_down_inject(
                x,
                branch_gate,
                &norm_w,
                rms_norm_eps,
                &down_bank.values,
                scales,
                biases,
                false,
                w_inject,
                post_scale,
            )?
        };
        let Some(out) = fused else {
            return Ok(None);
        };
        let matched_inj_key = w_inject.map(|_| Arc::clone(&keys.inject));
        Ok(Some((out, Arc::clone(&keys.down), matched_inj_key)))
    }
    pub(super) fn hyper(
        &mut self,
        x: &MxArray,
        hf: &str,
        gg: &str,
        inject: bool,
    ) -> Result<(MxArray, Option<MxArray>)> {
        self.hyper_with_norm(x, hf, gg, inject, None)
    }

    fn cuda_hc_inject_mxfp8(bank: &super::super::weights::Weight) -> Option<(&MxArray, &MxArray)> {
        if bank.mode == crate::models::quantized_linear::MXFP8_MODE
            && bank.bits == crate::models::quantized_linear::MXFP8_BITS
            && bank.group == crate::models::quantized_linear::MXFP8_GROUP_SIZE
            && bank.biases.is_none()
            && let Some(scales) = &bank.scales
        {
            Some((&bank.values, scales))
        } else {
            None
        }
    }

    fn cuda_hc_inject_weight(
        bank: &super::super::weights::Weight,
    ) -> Option<crate::kernels::qwen4::Qwen4HcInjectWeight<'_>> {
        if bank.mode == "affine"
            && bank.bits == 8
            && bank.group == 32
            && let (Some(scales), Some(biases)) = (&bank.scales, &bank.biases)
        {
            return Some(crate::kernels::qwen4::Qwen4HcInjectWeight::Q8_0Bias {
                weight: &bank.values,
                scales,
                biases,
            });
        }
        if bank.scales.is_some() {
            return None;
        }
        if let Some(bf16) = &bank.dense_bf16 {
            return Some(crate::kernels::qwen4::Qwen4HcInjectWeight::DenseBf16(bf16));
        }
        match bank.values.dtype().ok()? {
            DType::BFloat16 => Some(crate::kernels::qwen4::Qwen4HcInjectWeight::DenseBf16(
                &bank.values,
            )),
            DType::Float16 => Some(crate::kernels::qwen4::Qwen4HcInjectWeight::DenseFp16(
                &bank.values,
            )),
            DType::Float32 => Some(crate::kernels::qwen4::Qwen4HcInjectWeight::DenseFp32(
                &bank.values,
            )),
            _ => None,
        }
    }

    /// Single-dispatch Metal AOT `hc_down + silu(/hc_count)` fused with optional
    /// BF16 `hc_inject + 2*sigmoid(/hc_count)` for decode and verify (`M <= 32`).
    ///
    /// Returns `Ok(Some((down_act, gate_opt, gate_ready)))` when handled.
    fn metal_hc_down_inject(
        &self,
        n: &MxArray,
        down_key: &str,
        inj_key: &str,
        inject: bool,
        hc_count: usize,
    ) -> Result<Option<(MxArray, Option<MxArray>, bool)>> {
        if crate::accelerator::cuda_ops_available()
            || !crate::engine::persistence::compiled_forward_backend_available()
            || !self.gguf()
            || hc_count == 0
            || n.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        let rows = n.shape_at(1)?;
        if !(1..=32).contains(&rows) {
            return Ok(None);
        }
        let Some(down_bank) = self.weights.resident_bank(down_key) else {
            return Ok(None);
        };
        let inj_bank = if inject {
            self.weights.resident_bank(inj_key)
        } else {
            None
        };
        let w_inject = match inj_bank.as_deref() {
            Some(bank) => bank.bf16_matrix()?,
            None => None,
        };
        let post_scale = 1.0f32 / (hc_count as f32);
        let fused = if let Some(t64) = down_bank.tiled64_q8()? {
            crate::kernels::qwen4::metal::hc_down_inject_fused(
                n, t64.plane0, t64.meta, None, true, w_inject, post_scale,
            )?
        } else if down_bank.mode == "affine"
            && down_bank.bits == 8
            && down_bank.group == 32
            && down_bank.values.dtype()? == DType::Uint32
            && let Some(scales) = &down_bank.scales
            && scales.dtype()? == DType::Float16
        {
            let biases = if down_bank.q8_symmetric_128 {
                None
            } else {
                match &down_bank.biases {
                    Some(b) => Some(b),
                    None => return Ok(None),
                }
            };
            crate::kernels::qwen4::metal::hc_down_inject_fused(
                n,
                &down_bank.values,
                scales,
                biases,
                false,
                w_inject,
                post_scale,
            )?
        } else {
            None
        };
        let Some((down_act, inj_out)) = fused else {
            return Ok(None);
        };
        if inject && let Some(gate) = inj_out {
            Ok(Some((down_act, Some(gate), true)))
        } else {
            Ok(Some((down_act, None, false)))
        }
    }

    /// Fused `2 * sigmoid(w / hc_count)`: single Metal AOT dispatch on BF16,
    /// falling back to elementwise MLX ops otherwise.
    fn scale_hc_inject(w: &MxArray, hc_count: usize) -> Result<MxArray> {
        if !crate::accelerator::cuda_ops_available()
            && crate::engine::persistence::compiled_forward_backend_available()
            && hc_count > 0
            && w.dtype()? == DType::BFloat16
            && let Some(out) =
                crate::kernels::qwen4::metal::hc_inject_scale_bf16(w, 1.0f32 / (hc_count as f32))?
        {
            return Ok(out);
        }
        Activations::sigmoid(&w.div_scalar(hc_count as f64)?)?.mul_scalar(2.0)
    }

    /// Fused L2-tiled CUDA BF16 Hyper-Connections prefill (`M > 32`): runs
    /// `inject_norm` (optional `branch_gate`) + BF16 `hc_down_act` + BF16
    /// `hc_up_mix` (and optional dense `hc_inject`) in a single primitive
    /// without materializing `[1, M, 4*H]` `normed` to DRAM.
    fn try_cuda_fused_hc_prefill_by_keys(
        &mut self,
        x: &MxArray,
        branch_gate: Option<(&MxArray, &MxArray)>,
        keys: &HcKeys,
        next_inject: bool,
    ) -> Result<Option<(MxArray, MxArray, Option<MxArray>)>> {
        let hc_count = self.config.hc_count;
        let hidden_size = self.config.hidden_size;
        let hc_lowrank = self.config.hc_lowrank;
        let rms_norm_eps = self.config.rms_norm_eps as f32;
        if !super::super::cuda_qwen4_fast_enabled()
            || hc_count != 4
            || !matches!((hidden_size, hc_lowrank), (2048, 256) | (2560, 320))
            || x.ndim()? != 3
            || x.shape_at(0)? != 1
            || x.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        let rows = x.shape_at(1)?;
        let width = hc_count * hidden_size;
        if !(33..=65535).contains(&rows) || x.shape_at(2)? != width as i64 {
            return Ok(None);
        }
        if let Some((branch, prev_gate)) = branch_gate
            && (branch.dtype()? != DType::BFloat16 || prev_gate.dtype()? != DType::BFloat16)
        {
            return Ok(None);
        }
        let (Some(down_bank), Some(up_bank)) = (
            self.weights.resident_bank(&keys.down),
            self.weights.resident_bank(&keys.up),
        ) else {
            return Ok(None);
        };
        let (Some(w_down_bf16), Some(w_up_bf16)) =
            (down_bank.bf16_matrix()?, up_bank.bf16_matrix()?)
        else {
            return Ok(None);
        };
        let inj_bank = if next_inject {
            let Some(bank) = self.weights.resident_bank(&keys.inject) else {
                return Ok(None);
            };
            Some(bank)
        } else {
            None
        };
        let inj_w = if let Some(ref bank) = inj_bank {
            match Self::cuda_hc_inject_weight(bank) {
                Some(w @ crate::kernels::qwen4::Qwen4HcInjectWeight::DenseBf16(_))
                | Some(w @ crate::kernels::qwen4::Qwen4HcInjectWeight::DenseFp16(_))
                | Some(w @ crate::kernels::qwen4::Qwen4HcInjectWeight::DenseFp32(_)) => w,
                _ => return Ok(None),
            }
        } else {
            crate::kernels::qwen4::Qwen4HcInjectWeight::None
        };
        let norm_w = self.dense_by_key(&keys.norm)?;
        let weight_offset = if self.gguf() { 0.0 } else { 1.0 };
        crate::kernels::qwen4::fused_hc_prefill_cuda(
            x,
            branch_gate,
            &norm_w,
            w_down_bf16,
            w_up_bf16,
            inj_w,
            rms_norm_eps,
            weight_offset,
        )
    }

    pub(super) fn hyper_with_norm_by_keys(
        &mut self,
        x: &MxArray,
        keys: &HcKeys,
        inject: bool,
        normed: Option<&MxArray>,
    ) -> Result<(MxArray, Option<MxArray>)> {
        self.hyper_with_carried_by_keys(x, keys, inject, normed.cloned().map(CarriedHc::Normed))
    }

    pub(super) fn hyper_with_norm_attn(
        &mut self,
        x: &MxArray,
        i: usize,
        normed: Option<&MxArray>,
    ) -> Result<(MxArray, Option<MxArray>)> {
        if let Some(hc) = self.layer_keys_for(i).map(|k| k.attn_hc.clone()) {
            return self.hyper_with_norm_by_keys(x, &hc, true, normed);
        }
        self.hyper_with_norm(
            x,
            &format!("layers.{i}.attn_hyper_connection"),
            &format!("blk.{i}.hc_attn"),
            true,
            normed,
        )
    }

    /// Mix residual stream `x` (`[1, M, 4H]`) through layer `i`'s attention
    /// hyper-connection with `inject = false` (no injection gate computed),
    /// used by opt-in `L - 3` SSD KV lookahead.
    pub(super) fn hyper_attn_mix_only(&mut self, x: &MxArray, i: usize) -> Result<MxArray> {
        let rows = x.shape_at(1)?;
        if let Some(hc) = self.layer_keys_for(i).map(|k| k.attn_hc.clone()) {
            let (mixed, _) = if rows > 1 && self.verification.is_some() {
                self.hyper_rows_by_keys(x, &hc, false, None)?
            } else {
                self.hyper_with_norm_by_keys(x, &hc, false, None)?
            };
            return Ok(mixed);
        }
        let hf = format!("layers.{i}.attn_hyper_connection");
        let gg = format!("blk.{i}.hc_attn");
        let (mixed, _) = if rows > 1 && self.verification.is_some() {
            self.hyper_rows(x, &hf, &gg, false, None)?
        } else {
            self.hyper_with_norm(x, &hf, &gg, false, None)?
        };
        Ok(mixed)
    }

    pub(super) fn hyper_with_norm_mlp(
        &mut self,
        x: &MxArray,
        i: usize,
        normed: Option<&MxArray>,
    ) -> Result<(MxArray, Option<MxArray>)> {
        if let Some(hc) = self.layer_keys_for(i).map(|k| k.mlp_hc.clone()) {
            return self.hyper_with_norm_by_keys(x, &hc, true, normed);
        }
        self.hyper_with_norm(
            x,
            &format!("layers.{i}.mlp_hyper_connection"),
            &format!("blk.{i}.hc_ffn"),
            true,
            normed,
        )
    }

    pub(super) fn hyper_with_norm_output(
        &mut self,
        x: &MxArray,
        normed: Option<&MxArray>,
    ) -> Result<(MxArray, Option<MxArray>)> {
        if let Some(hc) = self.output_hc_keys_for().cloned() {
            return self.hyper_with_norm_by_keys(x, &hc, false, normed);
        }
        self.hyper_with_norm(x, "hyper_connection_mixer", "output_hc", false, normed)
    }

    pub fn hyper_with_norm(
        &mut self,
        x: &MxArray,
        hf: &str,
        gg: &str,
        inject: bool,
        normed: Option<&MxArray>,
    ) -> Result<(MxArray, Option<MxArray>)> {
        self.hyper_with_carried(x, hf, gg, inject, normed.cloned().map(CarriedHc::Normed))
    }

    pub(super) fn hyper_with_carried(
        &mut self,
        x: &MxArray,
        hf: &str,
        gg: &str,
        inject: bool,
        carried: Option<CarriedHc>,
    ) -> Result<(MxArray, Option<MxArray>)> {
        if let Some(CarriedHc::Fused { mixed, gate }) = carried {
            if inject && gate.is_none() {
                return Err(Error::from_reason(
                    "Qwen4 fused carried hyper-connection is missing its injection gate",
                ));
            }
            return Ok((mixed, if inject { gate } else { None }));
        }
        let keys = HcKeys::for_prefix(self.gguf(), &self.scope, hf, gg);
        self.hyper_with_carried_by_keys(x, &keys, inject, carried)
    }

    pub(super) fn hyper_with_carried_by_keys(
        &mut self,
        x: &MxArray,
        keys: &HcKeys,
        inject: bool,
        carried: Option<CarriedHc>,
    ) -> Result<(MxArray, Option<MxArray>)> {
        let normed = match carried {
            Some(CarriedHc::Fused { mixed, gate }) => {
                if inject && gate.is_none() {
                    return Err(Error::from_reason(
                        "Qwen4 fused carried hyper-connection is missing its injection gate",
                    ));
                }
                return Ok((mixed, if inject { gate } else { None }));
            }
            Some(CarriedHc::Normed(n)) => Some(n),
            None => {
                if let Some((_, mixed, gate)) =
                    self.try_cuda_fused_hc_prefill_by_keys(x, None, keys, inject)?
                {
                    return Ok((mixed, gate));
                }
                None
            }
        };
        let hc_count = self.config.hc_count;
        let hidden_size = self.config.hidden_size;
        let hc_lowrank = self.config.hc_lowrank;
        let rms_norm_eps = self.config.rms_norm_eps as f32;
        let rows = x.shape_at(1)?;
        let mut pre_quant: Option<crate::kernels::qwen4::metal::QuantizedPrefillInput> = None;
        let mut pre_down: Option<MxArray> = None;
        let mut pre_inject: Option<MxArray> = None;
        let n = if let Some(normed) = normed {
            if rows >= 1
                && self.gguf()
                && hc_count == 4
                && !crate::accelerator::cuda_ops_available()
                && crate::engine::persistence::compiled_forward_backend_available()
                && let Some(carried) = take_carried_hc_prologue(&normed, &keys.down)
            {
                pre_quant = carried.quant;
                pre_down = carried.down_out;
                if inject && carried.inj_key.as_deref() == Some(&*keys.inject) {
                    pre_inject = carried.inject_out;
                }
            }
            normed
        } else if (1..=32).contains(&rows)
            && let Some((fused, _, matched_inj_key)) =
                self.try_metal_hc_decode_prologue_by_keys(x, None, keys, inject)?
        {
            pre_down = Some(fused.down);
            if inject && matched_inj_key.as_deref() == Some(&*keys.inject) {
                pre_inject = fused.inject_out;
            }
            fused.normed
        } else if let Some((prologue, _, matched_inj_key)) =
            self.try_metal_hc_prefill_prologue_by_keys(x, None, keys, inject)?
        {
            pre_quant = prologue.quant;
            if inject && matched_inj_key.as_deref() == Some(&*keys.inject) {
                pre_inject = prologue.inject_out;
            }
            prologue.normed
        } else if super::super::cuda_qwen4_fast_enabled()
            && hc_count == 4
            && matches!(hidden_size, 2048 | 2560)
            && x.dtype()? == DType::BFloat16
        {
            let w = self.dense_by_key(&keys.norm)?;
            let weight_offset = if self.gguf() { 0.0 } else { 1.0 };
            if let Some((_, normed)) =
                crate::kernels::qwen4::inject_norm_cuda(x, None, &w, rms_norm_eps, weight_offset)?
            {
                normed
            } else {
                self.norm_by_key(x, &keys.norm, hidden_size, true)?
            }
        } else {
            self.norm_by_key(x, &keys.norm, hidden_size, true)?
        };
        let mut gate_ready = false;
        let cuda_down = if super::super::cuda_qwen4_fast_enabled()
            && hc_count == 4
            && matches!((hidden_size, hc_lowrank), (2048, 256) | (2560, 320))
            && rows >= 1
            && n.dtype()? == DType::BFloat16
        {
            if let Some(down_bank) = self.weights.resident_bank(&keys.down) {
                if let Some(w_down_bf16) = down_bank.bf16_matrix()? {
                    let inj_bank = if inject {
                        self.weights.resident_bank(&keys.inject)
                    } else {
                        None
                    };
                    let inj_w = match inj_bank.as_deref().and_then(Self::cuda_hc_inject_weight) {
                        Some(w @ crate::kernels::qwen4::Qwen4HcInjectWeight::DenseBf16(_))
                        | Some(w @ crate::kernels::qwen4::Qwen4HcInjectWeight::DenseFp16(_))
                        | Some(w @ crate::kernels::qwen4::Qwen4HcInjectWeight::DenseFp32(_)) => w,
                        _ => crate::kernels::qwen4::Qwen4HcInjectWeight::None,
                    };
                    let fused_inj =
                        !matches!(inj_w, crate::kernels::qwen4::Qwen4HcInjectWeight::None);
                    if let Some((down_act, inj_out)) =
                        crate::kernels::qwen4::hc_down_act_bf16_cuda(&n, w_down_bf16, inj_w)?
                    {
                        let gate = if inject {
                            if fused_inj {
                                gate_ready = true;
                                inj_out
                            } else {
                                Some(self.linear_rows_by_key(&n, &keys.inject)?)
                            }
                        } else {
                            None
                        };
                        Some((down_act, gate))
                    } else {
                        None
                    }
                } else if down_bank.mode == "affine"
                    && down_bank.bits == 8
                    && down_bank.group == 32
                    && (rows <= 64 || (rows >= 129 && down_bank.q8_symmetric_128))
                    && let (Some(s_down), Some(b_down)) = (&down_bank.scales, &down_bank.biases)
                {
                    let inj_bank = if inject {
                        self.weights.resident_bank(&keys.inject)
                    } else {
                        None
                    };
                    let inj_w = match inj_bank.as_deref() {
                        Some(bank) => Self::cuda_hc_inject_weight(bank)
                            .unwrap_or(crate::kernels::qwen4::Qwen4HcInjectWeight::None),
                        None => crate::kernels::qwen4::Qwen4HcInjectWeight::None,
                    };
                    let fused_inj =
                        !matches!(inj_w, crate::kernels::qwen4::Qwen4HcInjectWeight::None);
                    if let Some((down_act, inj_out)) = crate::kernels::qwen4::hc_down_act_cuda(
                        &n,
                        &down_bank.values,
                        s_down,
                        b_down,
                        inj_w,
                    )? {
                        let gate = if inject {
                            if fused_inj {
                                gate_ready = true;
                                inj_out
                            } else {
                                Some(self.linear_rows_by_key(&n, &keys.inject)?)
                            }
                        } else {
                            None
                        };
                        Some((down_act, gate))
                    } else {
                        None
                    }
                } else if down_bank.mode == crate::models::quantized_linear::MXFP8_MODE
                    && down_bank.bits == crate::models::quantized_linear::MXFP8_BITS
                    && down_bank.group == crate::models::quantized_linear::MXFP8_GROUP_SIZE
                    && down_bank.biases.is_none()
                    && rows <= 64
                    && let Some(s_down) = &down_bank.scales
                {
                    let inj_bank = if inject {
                        self.weights.resident_bank(&keys.inject)
                    } else {
                        None
                    };
                    let mxfp8_inj = inj_bank.as_deref().and_then(Self::cuda_hc_inject_mxfp8);
                    let inj_w = if mxfp8_inj.is_some() {
                        crate::kernels::qwen4::Qwen4HcInjectWeight::None
                    } else {
                        match inj_bank.as_deref().and_then(Self::cuda_hc_inject_weight) {
                            Some(w @ crate::kernels::qwen4::Qwen4HcInjectWeight::DenseBf16(_))
                            | Some(w @ crate::kernels::qwen4::Qwen4HcInjectWeight::DenseFp16(_))
                            | Some(w @ crate::kernels::qwen4::Qwen4HcInjectWeight::DenseFp32(_)) => {
                                w
                            }
                            _ => crate::kernels::qwen4::Qwen4HcInjectWeight::None,
                        }
                    };
                    let fused_inj = mxfp8_inj.is_some()
                        || !matches!(inj_w, crate::kernels::qwen4::Qwen4HcInjectWeight::None);
                    if let Some((down_act, inj_out)) =
                        crate::kernels::qwen4::hc_down_act_mxfp8_cuda(
                            &n,
                            &down_bank.values,
                            s_down,
                            inj_w,
                            mxfp8_inj,
                        )?
                    {
                        let gate = if inject {
                            if fused_inj {
                                gate_ready = true;
                                inj_out
                            } else {
                                Some(self.linear_rows_by_key(&n, &keys.inject)?)
                            }
                        } else {
                            None
                        };
                        Some((down_act, gate))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let (is_activated, down, inject_projection) = if let Some(down_act) = pre_down {
            if !inject {
                (true, down_act, None)
            } else if let Some(fused_gate) = pre_inject {
                gate_ready = true;
                (true, down_act, Some(fused_gate))
            } else {
                let gate = Some(self.linear_rows_by_key(&n, &keys.inject)?);
                (true, down_act, gate)
            }
        } else if let Some((down_act, gate)) = cuda_down {
            (true, down_act, gate)
        } else if let Some((down_act, fused_gate, ready)) =
            self.metal_hc_down_inject(&n, &keys.down, &keys.inject, inject, hc_count)?
        {
            if ready {
                gate_ready = true;
                (true, down_act, fused_gate)
            } else if inject {
                let gate = Some(self.linear_rows_by_key(&n, &keys.inject)?);
                (true, down_act, gate)
            } else {
                (true, down_act, None)
            }
        } else {
            let activated = if self.gguf() && hc_count == 4 && rows >= 1 {
                if let Some(down_bank) = self.weights.resident_bank(&keys.down) {
                    if let Some(ref q) = pre_quant
                        && let Some(out) = down_bank.linear_int8_quantized(
                            q,
                            None,
                            crate::kernels::qwen4::metal::TILED64_EP_SILU_DIV4,
                        )?
                    {
                        Some(out)
                    } else {
                        down_bank.mixer_act(&n)?
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let is_activated = activated.is_some();
            let (down, inject_projection) = if let Some(fused_gate) = pre_inject {
                gate_ready = true;
                let down = match activated {
                    Some(activated) => activated,
                    None => self.linear_by_key(&n, &keys.down)?,
                };
                (down, Some(fused_gate))
            } else if let Some(activated) = activated {
                let gate = if inject {
                    Some(self.linear_by_key(&n, &keys.inject)?)
                } else {
                    None
                };
                (activated, gate)
            } else if inject {
                let (down, gate) = self.linear_pair_by_key(&n, &keys.down, &keys.inject)?;
                (down, Some(gate))
            } else {
                (self.linear_by_key(&n, &keys.down)?, None)
            };
            (is_activated, down, inject_projection)
        };
        let down = if is_activated {
            down
        } else {
            Activations::silu(&down.div_scalar(hc_count as f64)?)?
        };
        let cuda_up = if super::super::cuda_qwen4_fast_enabled()
            && hc_count == 4
            && matches!((hidden_size, hc_lowrank), (2048, 256) | (2560, 320))
            && down.dtype()? == DType::BFloat16
            && n.dtype()? == DType::BFloat16
        {
            if let Some(up_bank) = self.weights.resident_bank(&keys.up) {
                if let Some(w_up_bf16) = up_bank.bf16_matrix()? {
                    crate::kernels::qwen4::hc_up_mix_bf16_cuda(&down, &n, w_up_bf16)?
                } else if up_bank.mode == "affine"
                    && up_bank.bits == 8
                    && up_bank.group == 32
                    && let (Some(s_up), Some(b_up)) = (&up_bank.scales, &up_bank.biases)
                {
                    if (1..=128).contains(&rows) {
                        crate::kernels::qwen4::hc_up_mix_cuda(
                            &down,
                            &n,
                            &up_bank.values,
                            s_up,
                            b_up,
                        )?
                    } else if rows > 128 && up_bank.q8_symmetric_128 {
                        crate::kernels::qwen4::hc_up_mix_prefill_cuda(
                            &down,
                            &n,
                            &up_bank.values,
                            s_up,
                            b_up,
                        )?
                    } else {
                        None
                    }
                } else if up_bank.mode == crate::models::quantized_linear::MXFP8_MODE
                    && up_bank.bits == crate::models::quantized_linear::MXFP8_BITS
                    && up_bank.group == crate::models::quantized_linear::MXFP8_GROUP_SIZE
                    && up_bank.biases.is_none()
                    && (1..=128).contains(&rows)
                    && let Some(s_up) = &up_bank.scales
                {
                    crate::kernels::qwen4::hc_up_mix_mxfp8_cuda(&down, &n, &up_bank.values, s_up)?
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let fused = if cuda_up.is_some() {
            cuda_up
        } else if self.gguf() && hc_count == 4 {
            self.weights
                .resident_bank(&keys.up)
                .map(|w| w.hyper_up(&down, &n))
                .transpose()?
                .flatten()
        } else {
            None
        };
        let mixed = if let Some(mixed) = fused {
            mixed
        } else {
            let up = self.weights.linear(&keys.up, &down)?;
            if super::super::cuda_qwen4_fast_enabled()
                && hc_count == 4
                && matches!(hidden_size, 2048 | 2560)
                && up.dtype()? == DType::BFloat16
                && n.dtype()? == DType::BFloat16
                && let Some(out) = crate::kernels::qwen4::prefill_hc_mix_cuda(&up, &n)?
            {
                out
            } else {
                let combined = if self.gguf()
                    && hc_count == 4
                    && crate::engine::persistence::compiled_forward_backend_available()
                {
                    crate::kernels::qwen4::metal::prefill_hc_mix(&up, &n)?
                } else {
                    None
                };
                if let Some(combined) = combined {
                    combined
                } else {
                    math::sigmoid_mul(&up, &n)?
                        .reshape(&[1, rows, hc_count as i64, hidden_size as i64])?
                        .mean(Some(&[-2]), Some(false))?
                }
            }
        };
        let gate = if inject {
            let w = inject_projection.ok_or_else(|| {
                Error::from_reason("Qwen4 hyper-connection is missing its injection projection")
            })?;
            if gate_ready {
                Some(w)
            } else {
                Some(Self::scale_hc_inject(&w, hc_count)?)
            }
        } else {
            None
        };
        Ok((mixed, gate))
    }

    // Normalized results stay on the forward's call stack, with no
    // cache/frontier state to restore after a device-route replay.
    pub fn inject_for_mlp(
        &mut self,
        x: &MxArray,
        branch: &MxArray,
        gate: &MxArray,
        layer: usize,
        normalize: bool,
    ) -> Result<(MxArray, Option<MxArray>)> {
        if let Some(hc) = self.layer_keys_for(layer).map(|k| k.mlp_hc.clone()) {
            return self.inject_for_hc_prologue_by_keys(x, branch, gate, &hc, true, normalize);
        }
        self.inject_for_hc_prologue(
            x,
            branch,
            gate,
            &format!("layers.{layer}.mlp_hyper_connection"),
            &format!("blk.{layer}.hc_ffn"),
            true,
            normalize,
        )
    }

    pub(super) fn inject_for_mlp_carried(
        &mut self,
        x: &MxArray,
        branch: &MxArray,
        gate: &MxArray,
        layer: usize,
        normalize: bool,
    ) -> Result<(MxArray, Option<CarriedHc>)> {
        if let Some(hc) = self.layer_keys_for(layer).map(|k| k.mlp_hc.clone()) {
            return self
                .inject_for_hc_prologue_carried_by_keys(x, branch, gate, &hc, true, normalize);
        }
        self.inject_for_hc_prologue_carried(
            x,
            branch,
            gate,
            &format!("layers.{layer}.mlp_hyper_connection"),
            &format!("blk.{layer}.hc_ffn"),
            true,
            normalize,
        )
    }

    pub(super) fn inject_for_attn_prologue(
        &mut self,
        x: &MxArray,
        branch: &MxArray,
        gate: &MxArray,
        next_layer: usize,
        normalize: bool,
    ) -> Result<(MxArray, Option<MxArray>)> {
        if let Some(hc) = self.layer_keys_for(next_layer).map(|k| k.attn_hc.clone()) {
            return self.inject_for_hc_prologue_by_keys(x, branch, gate, &hc, true, normalize);
        }
        self.inject_for_hc_prologue(
            x,
            branch,
            gate,
            &format!("layers.{next_layer}.attn_hyper_connection"),
            &format!("blk.{next_layer}.hc_attn"),
            true,
            normalize,
        )
    }

    pub(super) fn inject_for_output_prologue(
        &mut self,
        x: &MxArray,
        branch: &MxArray,
        gate: &MxArray,
        normalize: bool,
    ) -> Result<(MxArray, Option<MxArray>)> {
        if let Some(hc) = self.output_hc_keys_for().cloned() {
            return self.inject_for_hc_prologue_by_keys(x, branch, gate, &hc, false, normalize);
        }
        self.inject_for_hc_prologue(
            x,
            branch,
            gate,
            "hyper_connection_mixer",
            "output_hc",
            false,
            normalize,
        )
    }

    /// Prefill-oriented variant of [`Self::inject_for_hc_prologue`] that fuses
    /// `inject_norm + hc_down_act + hc_up_mix` into [`CarriedHc::Fused`] on CUDA
    /// BF16 prefill (`M > 64`), skipping `[1, M, 4*H]` `normed` DRAM materialization.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inject_for_hc_prologue_carried(
        &mut self,
        x: &MxArray,
        branch: &MxArray,
        gate: &MxArray,
        hc_hf: &str,
        hc_gg: &str,
        next_inject: bool,
        normalize: bool,
    ) -> Result<(MxArray, Option<CarriedHc>)> {
        let keys = HcKeys::for_prefix(self.gguf(), &self.scope, hc_hf, hc_gg);
        self.inject_for_hc_prologue_carried_by_keys(x, branch, gate, &keys, next_inject, normalize)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn inject_for_hc_prologue_carried_by_keys(
        &mut self,
        x: &MxArray,
        branch: &MxArray,
        gate: &MxArray,
        keys: &HcKeys,
        next_inject: bool,
        normalize: bool,
    ) -> Result<(MxArray, Option<CarriedHc>)> {
        if normalize
            && let Some((stream, mixed, next_gate)) =
                self.try_cuda_fused_hc_prefill_by_keys(x, Some((branch, gate)), keys, next_inject)?
        {
            return Ok((
                stream,
                Some(CarriedHc::Fused {
                    mixed,
                    gate: next_gate,
                }),
            ));
        }
        let (stream, normed) =
            self.inject_for_hc_prologue_by_keys(x, branch, gate, keys, next_inject, normalize)?;
        Ok((stream, normed.map(CarriedHc::Normed)))
    }

    /// Fuses residual injection with the next hyper-connection's Metal
    /// prologue: decode/verify (`M = 1..=32`, `inject_norm + hc_down +
    /// hc_inject`) or prefill (`M >= 33`, `inject_norm` + BF16 `hc_inject +
    /// scale`, plus per-64 INT8 quantize when `M > 64`), falling back
    /// seamlessly to [`Self::inject_for_hyper`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn inject_for_hc_prologue(
        &mut self,
        x: &MxArray,
        branch: &MxArray,
        gate: &MxArray,
        hc_hf: &str,
        hc_gg: &str,
        next_inject: bool,
        normalize: bool,
    ) -> Result<(MxArray, Option<MxArray>)> {
        let keys = HcKeys::for_prefix(self.gguf(), &self.scope, hc_hf, hc_gg);
        self.inject_for_hc_prologue_by_keys(x, branch, gate, &keys, next_inject, normalize)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn inject_for_hc_prologue_by_keys(
        &mut self,
        x: &MxArray,
        branch: &MxArray,
        gate: &MxArray,
        keys: &HcKeys,
        next_inject: bool,
        normalize: bool,
    ) -> Result<(MxArray, Option<MxArray>)> {
        if normalize
            && let Some((fused, down_key, inj_key)) = self.try_metal_hc_decode_prologue_by_keys(
                x,
                Some((branch, gate)),
                keys,
                next_inject,
            )?
            && let Some(stream) = fused.stream
        {
            let normed = fused.normed;
            store_carried_hc_prologue(CarriedHcPrologue {
                normed_weak: Arc::downgrade(&normed.handle),
                down_key,
                inj_key,
                quant: None,
                down_out: Some(fused.down),
                inject_out: fused.inject_out,
            });
            return Ok((stream, Some(normed)));
        }
        if normalize
            && let Some((prologue, down_key, inj_key)) = self
                .try_metal_hc_prefill_prologue_by_keys(x, Some((branch, gate)), keys, next_inject)?
            && let Some(stream) = prologue.stream
        {
            let normed = prologue.normed;
            store_carried_hc_prologue(CarriedHcPrologue {
                normed_weak: Arc::downgrade(&normed.handle),
                down_key,
                inj_key,
                quant: prologue.quant,
                down_out: None,
                inject_out: prologue.inject_out,
            });
            return Ok((stream, Some(normed)));
        }
        self.inject_for_hyper_by_key(x, branch, gate, &keys.norm, normalize)
    }

    pub(super) fn inject_for_hyper(
        &mut self,
        x: &MxArray,
        branch: &MxArray,
        gate: &MxArray,
        hf: &str,
        gg: &str,
        normalize: bool,
    ) -> Result<(MxArray, Option<MxArray>)> {
        let norm_key = self.key(hf, gg);
        self.inject_for_hyper_by_key(x, branch, gate, &norm_key, normalize)
    }

    pub(super) fn inject_for_hyper_by_key(
        &mut self,
        x: &MxArray,
        branch: &MxArray,
        gate: &MxArray,
        norm_key: &str,
        normalize: bool,
    ) -> Result<(MxArray, Option<MxArray>)> {
        if normalize
            && super::super::cuda_qwen4_fast_enabled()
            && matches!(self.config.hidden_size, 2048 | 2560)
            && self.config.hc_count == 4
            && x.dtype()? == DType::BFloat16
        {
            let w = self.dense_by_key(norm_key)?;
            let weight_offset = if self.gguf() { 0.0 } else { 1.0 };
            if let Some((stream, normed)) = crate::kernels::qwen4::inject_norm_cuda(
                x,
                Some((branch, gate)),
                &w,
                self.config.rms_norm_eps as f32,
                weight_offset,
            )? {
                return Ok((stream, Some(normed)));
            }
        }
        if normalize
            && self.gguf()
            && self.config.hidden_size > 0
            && self.config.hidden_size <= 4096
            && self.config.hidden_size.is_multiple_of(128)
            && self.config.hc_count == 4
            && crate::engine::persistence::compiled_forward_backend_available()
        {
            let w = self.dense_by_key(norm_key)?;
            if let Some((stream, normed)) = crate::kernels::qwen4::metal::inject_norm(
                x,
                branch,
                gate,
                &w,
                self.config.rms_norm_eps,
            )? {
                return Ok((stream, Some(normed)));
            }
        }
        Ok((Self::inject(x, branch, gate)?, None))
    }

    pub(super) fn inject(x: &MxArray, y: &MxArray, g: &MxArray) -> Result<MxArray> {
        if super::super::cuda_qwen4_fast_enabled()
            && x.dtype()? == DType::BFloat16
            && y.dtype()? == DType::BFloat16
            && g.dtype()? == DType::BFloat16
            && x.ndim()? >= 2
            && matches!(x.shape_at(x.ndim()? - 1)?, 8192 | 10240)
            && let Some(out) = crate::kernels::qwen4::inject_only_cuda(x, y, g)?
        {
            return Ok(out);
        }
        if crate::engine::persistence::compiled_forward_backend_available() {
            return crate::kernels::qwen4::common::inject(x, y, g);
        }
        x.add(
            &y.expand_dims(-2)?
                .mul(&g.expand_dims(-1)?)?
                .reshape(&x.shape()?)?,
        )
    }

    pub(super) fn hyper_rows_attn(
        &mut self,
        x: &MxArray,
        i: usize,
        normed: Option<&MxArray>,
    ) -> Result<(MxArray, Option<MxArray>)> {
        if let Some(hc) = self.layer_keys_for(i).map(|k| k.attn_hc.clone()) {
            return self.hyper_rows_by_keys(x, &hc, true, normed);
        }
        self.hyper_rows(
            x,
            &format!("layers.{i}.attn_hyper_connection"),
            &format!("blk.{i}.hc_attn"),
            true,
            normed,
        )
    }

    pub(super) fn hyper_rows_mlp(
        &mut self,
        x: &MxArray,
        i: usize,
        normed: Option<&MxArray>,
    ) -> Result<(MxArray, Option<MxArray>)> {
        if let Some(hc) = self.layer_keys_for(i).map(|k| k.mlp_hc.clone()) {
            return self.hyper_rows_by_keys(x, &hc, true, normed);
        }
        self.hyper_rows(
            x,
            &format!("layers.{i}.mlp_hyper_connection"),
            &format!("blk.{i}.hc_ffn"),
            true,
            normed,
        )
    }

    pub(super) fn hyper_rows_output(
        &mut self,
        x: &MxArray,
        normed: Option<&MxArray>,
    ) -> Result<(MxArray, Option<MxArray>)> {
        if let Some(hc) = self.output_hc_keys_for().cloned() {
            return self.hyper_rows_by_keys(x, &hc, false, normed);
        }
        self.hyper_rows(x, "hyper_connection_mixer", "output_hc", false, normed)
    }

    /// `hyper_with_norm` over a `[1, R, 4H]` verify window. The admitted
    /// mixer banks stream once through the row-batched kernels; any other
    /// configuration runs the single-row mixer per row.
    pub fn hyper_rows(
        &mut self,
        x: &MxArray,
        hf: &str,
        gg: &str,
        inject: bool,
        normed: Option<&MxArray>,
    ) -> Result<(MxArray, Option<MxArray>)> {
        let keys = HcKeys::for_prefix(self.gguf(), &self.scope, hf, gg);
        self.hyper_rows_by_keys(x, &keys, inject, normed)
    }

    pub(super) fn hyper_rows_by_keys(
        &mut self,
        x: &MxArray,
        keys: &HcKeys,
        inject: bool,
        normed: Option<&MxArray>,
    ) -> Result<(MxArray, Option<MxArray>)> {
        let rows = x.shape_at(1)?;
        if rows == 1 {
            return self.hyper_with_norm_by_keys(x, keys, inject, normed);
        }
        let hc_count = self.config.hc_count;
        let hidden_size = self.config.hidden_size;
        if super::super::cuda_qwen4_fast_enabled()
            && (2..=128).contains(&rows)
            && hc_count == 4
            && matches!(hidden_size, 2048 | 2560)
            && x.dtype()? == DType::BFloat16
        {
            return self.hyper_with_norm_by_keys(x, keys, inject, normed);
        }
        if self.gguf()
            && hc_count == 4
            && let (Some(down_bank), Some(up_bank)) = (
                self.weights.resident_bank(&keys.down),
                self.weights.resident_bank(&keys.up),
            )
            && (hidden_size == 2560 || (down_bank.is_tiled64_q8() && up_bank.is_tiled64_q8()))
        {
            let mut pre_down: Option<MxArray> = None;
            let mut pre_inject: Option<MxArray> = None;
            let n = match normed {
                Some(normed) => {
                    if !crate::accelerator::cuda_ops_available()
                        && crate::engine::persistence::compiled_forward_backend_available()
                        && let Some(carried) = take_carried_hc_prologue(normed, &keys.down)
                    {
                        pre_down = carried.down_out;
                        if inject && carried.inj_key.as_deref() == Some(&*keys.inject) {
                            pre_inject = carried.inject_out;
                        }
                    }
                    normed.clone()
                }
                None => {
                    if (1..=32).contains(&rows)
                        && let Some((fused, _, matched_inj_key)) =
                            self.try_metal_hc_decode_prologue_by_keys(x, None, keys, inject)?
                    {
                        pre_down = Some(fused.down);
                        if inject && matched_inj_key.as_deref() == Some(&*keys.inject) {
                            pre_inject = fused.inject_out;
                        }
                        fused.normed
                    } else {
                        self.norm_by_key(x, &keys.norm, hidden_size, true)?
                    }
                }
            };
            let down_and_gate = if let Some(down) = pre_down {
                if inject && let Some(fused_gate) = pre_inject {
                    Some((down, Some(fused_gate), true))
                } else {
                    Some((down, None, false))
                }
            } else if let Some((down, fused_gate, ready)) =
                self.metal_hc_down_inject(&n, &keys.down, &keys.inject, inject, hc_count)?
            {
                Some((down, fused_gate, ready))
            } else {
                math::rows::mixer_act(&down_bank, &n)?.map(|down| {
                    if inject && let Some(fused_gate) = pre_inject {
                        (down, Some(fused_gate), true)
                    } else {
                        (down, None, false)
                    }
                })
            };
            if let Some((down, fused_gate, gate_ready)) = down_and_gate {
                let injection = if !inject {
                    None
                } else if gate_ready {
                    fused_gate
                } else {
                    Some(self.linear_rows_by_key(&n, &keys.inject)?)
                };
                let mixed = if up_bank.is_tiled64_q8() {
                    if rows <= 2 {
                        up_bank.tiled64_col_exact_hyper_up(&down, &n)?
                    } else {
                        up_bank.hyper_up(&down, &n)?
                    }
                } else if rows <= math::rows::MAX_ROWS {
                    math::rows::hyper_up(&up_bank, &down, &n)?
                } else {
                    let step = math::rows::MAX_ROWS;
                    let mut parts = Vec::with_capacity(((rows + step - 1) / step) as usize);
                    let mut ok = true;
                    for start in (0..rows).step_by(step as usize) {
                        let end = (start + step).min(rows);
                        let d_slice = down.slice_axis(1, start, end)?;
                        let n_slice = n.slice_axis(1, start, end)?;
                        match math::rows::hyper_up(&up_bank, &d_slice, &n_slice)? {
                            Some(part) => parts.push(part),
                            None => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok && !parts.is_empty() {
                        Some(MxArray::concatenate_many(parts.iter().collect(), Some(1))?)
                    } else {
                        None
                    }
                };
                if let Some(mixed) = mixed {
                    let gate = if gate_ready {
                        injection
                    } else {
                        injection
                            .map(|w| Self::scale_hc_inject(&w, hc_count))
                            .transpose()?
                    };
                    return Ok((mixed, gate));
                }
            }
        }
        let mut mixed = Vec::with_capacity(rows as usize);
        let mut gates = Vec::with_capacity(rows as usize);
        for j in 0..rows {
            let normed = normed.map(|n| n.slice_axis(1, j, j + 1)).transpose()?;
            let (m, gate) = self.hyper_with_norm_by_keys(
                &x.slice_axis(1, j, j + 1)?,
                keys,
                inject,
                normed.as_ref(),
            )?;
            mixed.push(m);
            gates.extend(gate);
        }
        let gate = if inject {
            Some(MxArray::concatenate_many(gates.iter().collect(), Some(1))?)
        } else {
            None
        };
        Ok((
            MxArray::concatenate_many(mixed.iter().collect(), Some(1))?,
            gate,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::qwen4_exp::{cuda_qwen4_fast_enabled, gguf, weights};

    fn bf16_bank(seed: u64, rows: usize, cols: usize, scale: f32) -> weights::Weight {
        let vals: Vec<f32> = (0..(rows * cols))
            .map(|idx| {
                let v = ((idx.wrapping_mul(29).wrapping_add(seed as usize) % 73) as f32) - 36.0;
                v * scale
            })
            .collect();
        let arr = MxArray::from_float32(&vals, &[rows as i64, cols as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        weights::Weight {
            values: arr.clone(),
            dense_bf16: Some(arr),
            scales: None,
            biases: None,
            group: 0,
            bits: 0,
            mode: String::new(),
            q8_symmetric_128: false,
            qlinear: None,
        }
    }

    fn max_abs_diff_bf16(a: &MxArray, b: &MxArray) -> f32 {
        let av = a.astype(DType::Float32).unwrap().to_float32().unwrap();
        let bv = b.astype(DType::Float32).unwrap().to_float32().unwrap();
        assert_eq!(av.len(), bv.len());
        av.iter()
            .zip(bv.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn cuda_fused_hc_prefill_carried_wiring_and_parity() {
        if !cuda_qwen4_fast_enabled() {
            return;
        }
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/qwen4-exp/model.gguf");
        let store = weights::Store::open_fixture(&path, None).unwrap();
        let orig_config = gguf::config(&store).unwrap();

        for (h, lowrank) in [(2048usize, 256usize), (2560usize, 320usize)] {
            let width = 4 * h;
            let mut config = orig_config.clone();
            config.hidden_size = h;
            config.hc_count = 4;
            config.hc_lowrank = lowrank;

            let store_run = weights::Store::open_fixture(&path, None).unwrap();
            let mut dec = Decoder::new(orig_config.clone(), store_run).unwrap();
            dec.config = Arc::new(config.clone());

            let w_down = bf16_bank(0x11, lowrank, width, 0.001);
            let w_up = bf16_bank(0x22, width, lowrank, 0.0015);
            let w_inj = bf16_bank(0x33, 4, width, 0.0015);
            let norm_w_vals: Vec<f32> = (0..width)
                .map(|idx| 0.85 + ((idx % 19) as f32) * 0.015)
                .collect();
            let norm_w = MxArray::from_float32(&norm_w_vals, &[width as i64]).unwrap();

            dec.weights
                .install_test_bank("blk.0.hc_ffn_down.weight", vec![lowrank, width], w_down);
            dec.weights
                .install_test_bank("blk.0.hc_ffn_up.weight", vec![width, lowrank], w_up);
            dec.weights
                .install_test_bank("blk.0.hc_ffn_inject.weight", vec![4, width], w_inj);
            dec.weights.install_test_bank(
                "blk.0.hc_ffn_norm.weight",
                vec![width],
                weights::Weight {
                    values: norm_w.reshape(&[1, width as i64]).unwrap(),
                    dense_bf16: None,
                    scales: None,
                    biases: None,
                    group: 0,
                    bits: 0,
                    mode: String::new(),
                    q8_symmetric_128: false,
                    qlinear: None,
                },
            );

            // 1. M = 64 (<= 64) must stay on CarriedHc::Normed (decode/verify/short prompt path).
            let m_small = 64i64;
            let x_small = MxArray::from_float32(
                &(0..(m_small as usize * width))
                    .map(|i| (((i * 13 + 5) % 41) as f32 - 20.0) * 0.03)
                    .collect::<Vec<_>>(),
                &[1, m_small, width as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let b_small = MxArray::from_float32(
                &(0..(m_small as usize * h))
                    .map(|i| (((i * 7 + 3) % 37) as f32 - 18.0) * 0.02)
                    .collect::<Vec<_>>(),
                &[1, m_small, h as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let g_small = MxArray::from_float32(
                &(0..(m_small as usize * 4))
                    .map(|i| 0.5 + (((i * 5 + 1) % 19) as f32 - 9.0) * 0.03)
                    .collect::<Vec<_>>(),
                &[1, m_small, 4],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let (_, carried_small) = dec
                .inject_for_mlp_carried(&x_small, &b_small, &g_small, 0, true)
                .unwrap();
            assert!(
                matches!(carried_small, Some(CarriedHc::Normed(_))),
                "H={h}: M=64 must remain on CarriedHc::Normed"
            );

            // 2. M = 128 (> 64) with BF16 HC weights must produce CarriedHc::Fused and match
            //    the unfused `inject_for_mlp` -> `hyper_with_norm` path.
            let m = 128i64;
            let x = MxArray::from_float32(
                &(0..(m as usize * width))
                    .map(|i| (((i * 23 + 7) % 89) as f32 - 44.0) * 0.02)
                    .collect::<Vec<_>>(),
                &[1, m, width as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let branch = MxArray::from_float32(
                &(0..(m as usize * h))
                    .map(|i| (((i * 17 + 11) % 71) as f32 - 35.0) * 0.02)
                    .collect::<Vec<_>>(),
                &[1, m, h as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let prev_gate = MxArray::from_float32(
                &(0..(m as usize * 4))
                    .map(|i| 0.6 + (((i * 11 + 3) % 29) as f32 - 14.0) * 0.03)
                    .collect::<Vec<_>>(),
                &[1, m, 4],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

            let (fused_stream, carried) = dec
                .inject_for_mlp_carried(&x, &branch, &prev_gate, 0, true)
                .unwrap();
            let carried = carried.expect("M=128 must carry CarriedHc");
            assert!(
                matches!(carried, CarriedHc::Fused { gate: Some(_), .. }),
                "H={h}: M=128 BF16 HC must use CarriedHc::Fused"
            );
            let mut roots = Vec::new();
            carried.push_eval_roots(&mut roots);
            assert_eq!(roots.len(), 2, "CarriedHc::Fused roots mixed + gate");
            assert!(carried.extra_eval_arrays().is_empty());

            let (got_mixed, got_gate) = dec
                .hyper_with_carried(
                    &fused_stream,
                    "layers.0.mlp_hyper_connection",
                    "blk.0.hc_ffn",
                    true,
                    Some(carried),
                )
                .unwrap();
            let got_gate = got_gate.expect("fused gate present");

            let (ref_stream, ref_normed) = dec
                .inject_for_mlp(&x, &branch, &prev_gate, 0, true)
                .unwrap();
            let ref_normed = ref_normed.expect("ref inject_for_mlp carries normed");
            let (ref_mixed, ref_gate) = dec
                .hyper_with_norm(
                    &ref_stream,
                    "layers.0.mlp_hyper_connection",
                    "blk.0.hc_ffn",
                    true,
                    Some(&ref_normed),
                )
                .unwrap();
            let ref_gate = ref_gate.expect("ref gate present");

            assert_eq!(
                max_abs_diff_bf16(&fused_stream, &ref_stream),
                0.0,
                "H={h}: fused stream must be bit-exact with inject_norm"
            );
            let mix_diff = max_abs_diff_bf16(&got_mixed, &ref_mixed);
            let gate_diff = max_abs_diff_bf16(&got_gate, &ref_gate);
            assert!(mix_diff < 2e-2, "H={h}: carried fused mix_diff={mix_diff}");
            assert!(
                gate_diff < 2e-2,
                "H={h}: carried fused gate_diff={gate_diff}"
            );

            // 3. Layer-0 / post-PLE entry (`carried = None`, `has_inject = false`) at M=128.
            let (entry_mixed, entry_gate) = dec
                .hyper_with_carried(
                    &x,
                    "layers.0.mlp_hyper_connection",
                    "blk.0.hc_ffn",
                    true,
                    None,
                )
                .unwrap();
            let entry_gate = entry_gate.expect("entry gate present");
            let (_, ref_entry_norm) = crate::kernels::qwen4::inject_norm_cuda(
                &x,
                None,
                &norm_w,
                config.rms_norm_eps as f32,
                0.0,
            )
            .unwrap()
            .expect("ref inject_norm_cuda");
            let (ref_entry_mixed, ref_entry_gate) = dec
                .hyper_with_norm(
                    &x,
                    "layers.0.mlp_hyper_connection",
                    "blk.0.hc_ffn",
                    true,
                    Some(&ref_entry_norm),
                )
                .unwrap();
            let ref_entry_gate = ref_entry_gate.expect("ref entry gate present");
            let entry_mix_diff = max_abs_diff_bf16(&entry_mixed, &ref_entry_mixed);
            let entry_gate_diff = max_abs_diff_bf16(&entry_gate, &ref_entry_gate);
            assert!(
                entry_mix_diff < 2e-2,
                "H={h}: entry fused mix_diff={entry_mix_diff}"
            );
            assert!(
                entry_gate_diff < 2e-2,
                "H={h}: entry fused gate_diff={entry_gate_diff}"
            );
        }
    }
}
