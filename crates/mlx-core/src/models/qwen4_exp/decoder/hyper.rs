use super::*;
use std::sync::{LazyLock, Mutex, Weak};

/// Precomputed INT8 `(xq, x_sa)` and/or scaled BF16 `hc_inject` gate emitted
/// alongside `normed` by [`math::rows::hc_prefill_prologue`] at the end of a
/// sublayer and consumed immediately by the next [`Decoder::hyper_with_norm`].
/// Keyed by `Weak<MxHandle>` so dropped arrays are automatically pruned without
/// extending GPU buffer lifetimes or risking pointer-reuse ABA collisions.
struct CarriedHcPrologue {
    normed_weak: Weak<crate::array::MxHandle>,
    down_key: String,
    inj_key: Option<String>,
    quant: Option<crate::kernels::qwen4::metal::QuantizedPrefillInput>,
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
        e.down_key == down_key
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
        if let Some(ref inj) = entry.inject_out {
            out.push(inj.clone());
        }
    }
    out
}

impl Decoder {
    pub(super) fn carried_hc_prologue_arrays(normed: &MxArray) -> Vec<MxArray> {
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

    fn try_metal_hc_prefill_prologue(
        &mut self,
        x: &MxArray,
        branch_gate: Option<(&MxArray, &MxArray)>,
        hc_hf: &str,
        hc_gg: &str,
        inject: bool,
    ) -> Result<Option<(math::rows::HcPrefillPrologue, String, Option<String>)>> {
        let c = self.config.clone();
        if crate::accelerator::cuda_ops_available()
            || !crate::engine::persistence::compiled_forward_backend_available()
            || !self.gguf()
            || c.hc_count != 4
            || c.hidden_size == 0
            || c.hidden_size > 4096
            || !c.hidden_size.is_multiple_of(128)
            || x.ndim()? != 3
            || x.shape_at(0)? != 1
            || x.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        let rows = x.shape_at(1)?;
        let width = c.hc_count * c.hidden_size;
        if !(65..=65535).contains(&rows) || x.shape_at(2)? != width as i64 {
            return Ok(None);
        }
        let down_key = self.key(
            &format!("{hc_hf}.input_mix_weight_down.weight"),
            &format!("{hc_gg}_down.weight"),
        );
        let inj_key = self.key(
            &format!("{hc_hf}.block_inject_weight.weight"),
            &format!("{hc_gg}_inject.weight"),
        );
        let want_quant = crate::kernels::qwen4::metal::prefill_int8_available()
            && self
                .weights
                .resident_bank(&down_key)
                .is_some_and(|b| Self::down_bank_supports_prefill_int8(&b, width).unwrap_or(false));
        let inj_bank = if inject {
            self.weights.resident_bank(&inj_key)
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
        let norm_w = self.dense(
            &format!("{hc_hf}.hc_norm.weight"),
            &format!("{hc_gg}_norm.weight"),
        )?;
        let w_inject = if has_bf16_inject {
            inj_bank
                .as_deref()
                .and_then(|b| b.bf16_matrix().ok().flatten())
        } else {
            None
        };
        let inv_hc = 1.0f32 / (c.hc_count as f32);
        let Some(prologue) = math::rows::hc_prefill_prologue(
            x,
            branch_gate,
            &norm_w,
            w_inject,
            c.rms_norm_eps,
            inv_hc,
            want_quant,
        )?
        else {
            return Ok(None);
        };
        let matched_inj_key = w_inject.map(|_| inj_key);
        Ok(Some((prologue, down_key, matched_inj_key)))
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
    /// BF16 `hc_inject + 2*sigmoid(/hc_count)` for decode and verify (`M <= 16`).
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
        if !(1..=16).contains(&rows) {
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

    pub(super) fn hyper_with_norm(
        &mut self,
        x: &MxArray,
        hf: &str,
        gg: &str,
        inject: bool,
        normed: Option<&MxArray>,
    ) -> Result<(MxArray, Option<MxArray>)> {
        let c = self.config.clone();
        let rows = x.shape_at(1)?;
        let down_key = self.key(
            &format!("{hf}.input_mix_weight_down.weight"),
            &format!("{gg}_down.weight"),
        );
        let inj_key = self.key(
            &format!("{hf}.block_inject_weight.weight"),
            &format!("{gg}_inject.weight"),
        );
        let mut pre_quant: Option<crate::kernels::qwen4::metal::QuantizedPrefillInput> = None;
        let mut pre_inject: Option<MxArray> = None;
        let n = if let Some(normed) = normed {
            if rows > 64
                && self.gguf()
                && c.hc_count == 4
                && !crate::accelerator::cuda_ops_available()
                && crate::engine::persistence::compiled_forward_backend_available()
                && let Some(carried) = take_carried_hc_prologue(normed, &down_key)
            {
                pre_quant = carried.quant;
                if inject && carried.inj_key.as_deref() == Some(inj_key.as_str()) {
                    pre_inject = carried.inject_out;
                }
            }
            normed.clone()
        } else if let Some((prologue, _, matched_inj_key)) =
            self.try_metal_hc_prefill_prologue(x, None, hf, gg, inject)?
        {
            pre_quant = prologue.quant;
            if inject && matched_inj_key.as_deref() == Some(inj_key.as_str()) {
                pre_inject = prologue.inject_out;
            }
            prologue.normed
        } else if super::super::cuda_qwen4_fast_enabled()
            && c.hc_count == 4
            && matches!(c.hidden_size, 2048 | 2560)
            && x.dtype()? == DType::BFloat16
        {
            let w = self.dense(
                &format!("{hf}.hc_norm.weight"),
                &format!("{gg}_norm.weight"),
            )?;
            let weight_offset = if self.gguf() { 0.0 } else { 1.0 };
            if let Some((_, normed)) = crate::kernels::qwen4::inject_norm_cuda(
                x,
                None,
                &w,
                c.rms_norm_eps as f32,
                weight_offset,
            )? {
                normed
            } else {
                self.norm(
                    x,
                    &format!("{hf}.hc_norm.weight"),
                    &format!("{gg}_norm.weight"),
                    c.hidden_size,
                    true,
                )?
            }
        } else {
            self.norm(
                x,
                &format!("{hf}.hc_norm.weight"),
                &format!("{gg}_norm.weight"),
                c.hidden_size,
                true,
            )?
        };
        let mut gate_ready = false;
        let cuda_down = if super::super::cuda_qwen4_fast_enabled()
            && c.hc_count == 4
            && matches!((c.hidden_size, c.hc_lowrank), (2048, 256) | (2560, 320))
            && rows >= 1
            && n.dtype()? == DType::BFloat16
        {
            if let Some(down_bank) = self.weights.resident_bank(&down_key) {
                if rows <= 16
                    && let Some(w_down_bf16) = down_bank.bf16_matrix()?
                {
                    let inj_bank = if inject {
                        self.weights.resident_bank(&inj_key)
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
                                Some(self.linear_rows(
                                    &n,
                                    &format!("{hf}.block_inject_weight.weight"),
                                    &format!("{gg}_inject.weight"),
                                )?)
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
                    && (rows <= 16 || (rows >= 129 && down_bank.q8_symmetric_128))
                    && let (Some(s_down), Some(b_down)) = (&down_bank.scales, &down_bank.biases)
                {
                    let inj_bank = if inject {
                        self.weights.resident_bank(&inj_key)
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
                                Some(self.linear_rows(
                                    &n,
                                    &format!("{hf}.block_inject_weight.weight"),
                                    &format!("{gg}_inject.weight"),
                                )?)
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
        let (is_activated, down, inject_projection) = if let Some((down_act, gate)) = cuda_down {
            (true, down_act, gate)
        } else if let Some((down_act, fused_gate, ready)) =
            self.metal_hc_down_inject(&n, &down_key, &inj_key, inject, c.hc_count)?
        {
            if ready {
                gate_ready = true;
                (true, down_act, fused_gate)
            } else if inject {
                let gate = Some(self.linear_rows(
                    &n,
                    &format!("{hf}.block_inject_weight.weight"),
                    &format!("{gg}_inject.weight"),
                )?);
                (true, down_act, gate)
            } else {
                (true, down_act, None)
            }
        } else {
            let activated = if self.gguf() && c.hc_count == 4 && rows >= 1 {
                if let Some(down_bank) = self.weights.resident_bank(&down_key) {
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
                    None => self.linear(
                        &n,
                        &format!("{hf}.input_mix_weight_down.weight"),
                        &format!("{gg}_down.weight"),
                    )?,
                };
                (down, Some(fused_gate))
            } else if let Some(activated) = activated {
                let gate = if inject {
                    Some(self.linear(
                        &n,
                        &format!("{hf}.block_inject_weight.weight"),
                        &format!("{gg}_inject.weight"),
                    )?)
                } else {
                    None
                };
                (activated, gate)
            } else if inject {
                let (down, gate) = self.linear_pair(
                    &n,
                    (
                        &format!("{hf}.input_mix_weight_down.weight"),
                        &format!("{gg}_down.weight"),
                    ),
                    (
                        &format!("{hf}.block_inject_weight.weight"),
                        &format!("{gg}_inject.weight"),
                    ),
                )?;
                (down, Some(gate))
            } else {
                (
                    self.linear(
                        &n,
                        &format!("{hf}.input_mix_weight_down.weight"),
                        &format!("{gg}_down.weight"),
                    )?,
                    None,
                )
            };
            (is_activated, down, inject_projection)
        };
        let down = if is_activated {
            down
        } else {
            Activations::silu(&down.div_scalar(c.hc_count as f64)?)?
        };
        let key = self.key(
            &format!("{hf}.input_mix_weight_up.weight"),
            &format!("{gg}_up.weight"),
        );
        let cuda_up = if super::super::cuda_qwen4_fast_enabled()
            && c.hc_count == 4
            && matches!((c.hidden_size, c.hc_lowrank), (2048, 256) | (2560, 320))
            && down.dtype()? == DType::BFloat16
            && n.dtype()? == DType::BFloat16
        {
            if let Some(up_bank) = self.weights.resident_bank(&key) {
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
        } else if self.gguf() && c.hc_count == 4 {
            self.weights
                .resident_bank(&key)
                .map(|w| w.hyper_up(&down, &n))
                .transpose()?
                .flatten()
        } else {
            None
        };
        let mixed = if let Some(mixed) = fused {
            mixed
        } else {
            let up = self.weights.linear(&key, &down)?;
            if super::super::cuda_qwen4_fast_enabled()
                && c.hc_count == 4
                && matches!(c.hidden_size, 2048 | 2560)
                && up.dtype()? == DType::BFloat16
                && n.dtype()? == DType::BFloat16
                && let Some(out) = crate::kernels::qwen4::prefill_hc_mix_cuda(&up, &n)?
            {
                out
            } else {
                let combined = if self.gguf()
                    && c.hc_count == 4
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
                        .reshape(&[1, rows, c.hc_count as i64, c.hidden_size as i64])?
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
                Some(Self::scale_hc_inject(&w, c.hc_count)?)
            }
        } else {
            None
        };
        Ok((mixed, gate))
    }

    // Normalized results stay on the forward's call stack, with no
    // cache/frontier state to restore after a device-route replay.
    pub(super) fn inject_for_mlp(
        &mut self,
        x: &MxArray,
        branch: &MxArray,
        gate: &MxArray,
        layer: usize,
        normalize: bool,
    ) -> Result<(MxArray, Option<MxArray>)> {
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

    /// Fuses residual injection with the next hyper-connection's prefill
    /// prologue (`inject_norm` + per-64 INT8 quantize + BF16 `hc_inject + scale`)
    /// when `M > 64` on Metal, falling back seamlessly to [`Self::inject_for_hyper`].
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
        if normalize
            && let Some((prologue, down_key, inj_key)) = self.try_metal_hc_prefill_prologue(
                x,
                Some((branch, gate)),
                hc_hf,
                hc_gg,
                next_inject,
            )?
            && let Some(stream) = prologue.stream
        {
            let normed = prologue.normed;
            store_carried_hc_prologue(CarriedHcPrologue {
                normed_weak: Arc::downgrade(&normed.handle),
                down_key,
                inj_key,
                quant: prologue.quant,
                inject_out: prologue.inject_out,
            });
            return Ok((stream, Some(normed)));
        }
        self.inject_for_hyper(
            x,
            branch,
            gate,
            &format!("{hc_hf}.hc_norm.weight"),
            &format!("{hc_gg}_norm.weight"),
            normalize,
        )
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
        if normalize
            && super::super::cuda_qwen4_fast_enabled()
            && matches!(self.config.hidden_size, 2048 | 2560)
            && self.config.hc_count == 4
            && x.dtype()? == DType::BFloat16
        {
            let w = self.dense(hf, gg)?;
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
            let w = self.dense(hf, gg)?;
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

    /// `hyper_with_norm` over a `[1, R, 4H]` verify window. The admitted
    /// mixer banks stream once through the row-batched kernels; any other
    /// configuration runs the single-row mixer per row.
    pub(super) fn hyper_rows(
        &mut self,
        x: &MxArray,
        hf: &str,
        gg: &str,
        inject: bool,
        normed: Option<&MxArray>,
    ) -> Result<(MxArray, Option<MxArray>)> {
        let rows = x.shape_at(1)?;
        if rows == 1 {
            return self.hyper_with_norm(x, hf, gg, inject, normed);
        }
        let c = self.config.clone();
        if super::super::cuda_qwen4_fast_enabled()
            && (2..=16).contains(&rows)
            && c.hc_count == 4
            && matches!(c.hidden_size, 2048 | 2560)
            && x.dtype()? == DType::BFloat16
        {
            return self.hyper_with_norm(x, hf, gg, inject, normed);
        }
        let down_key = self.key(
            &format!("{hf}.input_mix_weight_down.weight"),
            &format!("{gg}_down.weight"),
        );
        let inj_key = self.key(
            &format!("{hf}.block_inject_weight.weight"),
            &format!("{gg}_inject.weight"),
        );
        let up_key = self.key(
            &format!("{hf}.input_mix_weight_up.weight"),
            &format!("{gg}_up.weight"),
        );
        if self.gguf()
            && c.hc_count == 4
            && let (Some(down_bank), Some(up_bank)) = (
                self.weights.resident_bank(&down_key),
                self.weights.resident_bank(&up_key),
            )
            && (c.hidden_size == 2560 || (down_bank.is_tiled64_q8() && up_bank.is_tiled64_q8()))
        {
            let n = match normed {
                Some(normed) => normed.clone(),
                None => self.norm(
                    x,
                    &format!("{hf}.hc_norm.weight"),
                    &format!("{gg}_norm.weight"),
                    c.hidden_size,
                    true,
                )?,
            };
            let down_and_gate = if let Some((down, fused_gate, ready)) =
                self.metal_hc_down_inject(&n, &down_key, &inj_key, inject, c.hc_count)?
            {
                Some((down, fused_gate, ready))
            } else {
                math::rows::mixer_act(&down_bank, &n)?.map(|down| (down, None, false))
            };
            if let Some((down, fused_gate, gate_ready)) = down_and_gate {
                let injection = if !inject {
                    None
                } else if gate_ready {
                    fused_gate
                } else {
                    Some(self.linear_rows(
                        &n,
                        &format!("{hf}.block_inject_weight.weight"),
                        &format!("{gg}_inject.weight"),
                    )?)
                };
                let mixed = if up_bank.is_tiled64_q8() {
                    if rows <= 2 {
                        up_bank.tiled64_col_exact_hyper_up(&down, &n)?
                    } else {
                        up_bank.hyper_up(&down, &n)?
                    }
                } else {
                    math::rows::hyper_up(&up_bank, &down, &n)?
                };
                if let Some(mixed) = mixed {
                    let gate = if gate_ready {
                        injection
                    } else {
                        injection
                            .map(|w| Self::scale_hc_inject(&w, c.hc_count))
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
            let (m, gate) =
                self.hyper_with_norm(&x.slice_axis(1, j, j + 1)?, hf, gg, inject, normed.as_ref())?;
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
mod stage2b1_hyper_tests {
    use super::*;
    use crate::models::qwen4_exp::{gguf, weights};
    use std::path::Path;

    fn make_q8_sym_weight(seed: u64, n: usize, k: usize) -> weights::Weight {
        let mut s = seed;
        let mut next_u32 = || -> u32 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 32) as u32
        };
        let words: Vec<u32> = (0..(n * (k / 4))).map(|_| next_u32()).collect();
        let sc_f32: Vec<f32> = (0..(n * (k / 32)))
            .map(|_| 0.001 + ((next_u32() & 0xff) as f32) * (0.004 / 255.0))
            .collect();
        let values = MxArray::from_uint32(&words, &[n as i64, (k / 4) as i64]).unwrap();
        let scales = MxArray::from_float32(&sc_f32, &[n as i64, (k / 32) as i64])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let biases = scales
            .mul_scalar(-128.0)
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        weights::Weight {
            values,
            dense_bf16: None,
            scales: Some(scales),
            biases: Some(biases),
            group: 32,
            bits: 8,
            mode: "affine".into(),
            q8_symmetric_128: true,
            qlinear: None,
        }
    }

    fn make_bf16_weight(seed: u64, n: usize, k: usize) -> weights::Weight {
        let vals: Vec<f32> = (0..(n * k))
            .map(|idx| (((idx * 29 + seed as usize) % 73) as f32 - 36.0) * 0.008)
            .collect();
        let arr = MxArray::from_float32(&vals, &[n as i64, k as i64])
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

    fn max_abs_diff(a: &MxArray, b: &MxArray) -> f32 {
        let af = a.astype(DType::Float32).unwrap().to_float32().unwrap();
        let bf = b.astype(DType::Float32).unwrap().to_float32().unwrap();
        assert_eq!(af.len(), bf.len());
        af.iter()
            .zip(bf.iter())
            .map(|(x, y)| {
                assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
                (x - y).abs()
            })
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn hyper_fused_hc_down_inject_and_tiled64_up_mix_parity() {
        if !crate::engine::persistence::compiled_forward_backend_available()
            || crate::accelerator::cuda_ops_available()
        {
            return;
        }
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4-exp/model.gguf");
        let store = weights::Store::open_fixture(&path, None).unwrap();
        let orig_config = gguf::config(&store).unwrap();
        let mut config = orig_config.clone();
        // Compact 64-aligned hyper-connection geometry (`H=64, 4H=256, lowrank=64`).
        config.hidden_size = 64;
        config.hc_count = 4;
        config.hc_lowrank = 64;

        let rm_down = make_q8_sym_weight(0xD001, 64, 256);
        let rm_up = make_q8_sym_weight(0x0002, 256, 64);
        let w_inj = make_bf16_weight(0x1003, 4, 256);
        let norm_w = MxArray::from_float32(
            &(0..256)
                .map(|i| 0.9 + ((i % 17) as f32) * 0.01)
                .collect::<Vec<_>>(),
            &[256],
        )
        .unwrap();

        let down_dense = rm_down.dense().unwrap().astype(DType::Float32).unwrap();
        let up_dense = rm_up.dense().unwrap().astype(DType::Float32).unwrap();
        let inj_dense = w_inj.values.astype(DType::Float32).unwrap();

        for use_tiled64 in [true, false] {
            let store_run = weights::Store::open_fixture(&path, None).unwrap();
            let mut dec = Decoder::new(orig_config.clone(), store_run).unwrap();
            dec.config = std::sync::Arc::new(config.clone());
            let down_bank = if use_tiled64 {
                rm_down.clone().try_into_tiled64().unwrap()
            } else {
                rm_down.clone()
            };
            let up_bank = if use_tiled64 {
                rm_up.clone().try_into_tiled64().unwrap()
            } else {
                rm_up.clone()
            };
            dec.weights
                .install_test_bank("blk.0.hc_attn_down.weight", vec![64, 256], down_bank);
            dec.weights
                .install_test_bank("blk.0.hc_attn_up.weight", vec![256, 64], up_bank);
            dec.weights.install_test_bank(
                "blk.0.hc_attn_inject.weight",
                vec![4, 256],
                w_inj.clone(),
            );

            for m in [1i64, 2, 3, 4, 17, 70] {
                let x_vals: Vec<f32> = (0..(m * 256) as usize)
                    .map(|idx| (((idx * 23 + 7) % 89) as f32 - 44.0) * 0.03)
                    .collect();
                let x = MxArray::from_float32(&x_vals, &[1, m, 256])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();

                // Unfused F32 reference from identical dequantized weights.
                let n_ref = math::norm(&x, &norm_w, 64, config.rms_norm_eps, false).unwrap();
                let nf = n_ref.astype(DType::Float32).unwrap();
                let d_ref = Activations::silu(
                    &nf.matmul(&down_dense.transpose(None).unwrap())
                        .unwrap()
                        .div_scalar(4.0)
                        .unwrap(),
                )
                .unwrap();
                let u_ref = d_ref.matmul(&up_dense.transpose(None).unwrap()).unwrap();
                let mix_ref = Activations::sigmoid(&u_ref)
                    .unwrap()
                    .mul(&nf)
                    .unwrap()
                    .reshape(&[1, m, 4, 64])
                    .unwrap()
                    .mean(Some(&[-2]), Some(false))
                    .unwrap();
                let g_ref = Activations::sigmoid(
                    &nf.matmul(&inj_dense.transpose(None).unwrap())
                        .unwrap()
                        .div_scalar(4.0)
                        .unwrap(),
                )
                .unwrap()
                .mul_scalar(2.0)
                .unwrap();

                for inject in [true, false] {
                    let (got_mix, got_gate) = dec
                        .hyper_with_norm(
                            &x,
                            "layers.0.attn_hyper_connection",
                            "blk.0.hc_attn",
                            inject,
                            Some(&n_ref),
                        )
                        .unwrap();
                    let mix_diff = max_abs_diff(&got_mix, &mix_ref);
                    assert!(
                        mix_diff < 0.04,
                        "hyper_with_norm tiled64={use_tiled64} M={m} inject={inject} mix_diff={mix_diff}"
                    );
                    if inject {
                        let gate_diff = max_abs_diff(got_gate.as_ref().unwrap(), &g_ref);
                        assert!(
                            gate_diff < 0.03,
                            "hyper_with_norm tiled64={use_tiled64} M={m} gate_diff={gate_diff}"
                        );
                    } else {
                        assert!(got_gate.is_none());
                    }

                    if m <= 16 {
                        let (got_mix_r, got_gate_r) = dec
                            .hyper_rows(
                                &x,
                                "layers.0.attn_hyper_connection",
                                "blk.0.hc_attn",
                                inject,
                                Some(&n_ref),
                            )
                            .unwrap();
                        let mix_diff_r = max_abs_diff(&got_mix_r, &mix_ref);
                        assert!(
                            mix_diff_r < 0.04,
                            "hyper_rows tiled64={use_tiled64} M={m} inject={inject} mix_diff={mix_diff_r}"
                        );
                        if inject {
                            let gate_diff_r = max_abs_diff(got_gate_r.as_ref().unwrap(), &g_ref);
                            assert!(
                                gate_diff_r < 0.03,
                                "hyper_rows tiled64={use_tiled64} M={m} gate_diff={gate_diff_r}"
                            );
                        }
                        if use_tiled64 && m == 2 {
                            let mut row_mixes = Vec::with_capacity(m as usize);
                            for r in 0..m {
                                let x_r = x.slice_axis(1, r, r + 1).unwrap();
                                let n_r = n_ref.slice_axis(1, r, r + 1).unwrap();
                                let (m_r, _) = dec
                                    .hyper_with_norm(
                                        &x_r,
                                        "layers.0.attn_hyper_connection",
                                        "blk.0.hc_attn",
                                        inject,
                                        Some(&n_r),
                                    )
                                    .unwrap();
                                row_mixes.push(m_r);
                            }
                            let m1_mix =
                                MxArray::concatenate_many(row_mixes.iter().collect(), Some(1))
                                    .unwrap();
                            let exact_diff = max_abs_diff(&got_mix_r, &m1_mix);
                            assert_eq!(
                                exact_diff, 0.0,
                                "hyper_rows tiled64 M=2 inject={inject} must match M=1 bit-for-bit, got diff={exact_diff}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn hc_prefill_prologue_bit_exact_and_e2e_parity() {
        if !crate::engine::persistence::compiled_forward_backend_available()
            || crate::accelerator::cuda_ops_available()
        {
            return;
        }
        let m = 70i64;
        let h = 128usize;
        let width = 4 * h;
        let eps = 1e-6f64;

        let x_vals: Vec<f32> = (0..(m as usize * width))
            .map(|idx| (((idx * 23 + 7) % 89) as f32 - 44.0) * 0.03)
            .collect();
        let br_vals: Vec<f32> = (0..(m as usize * h))
            .map(|idx| (((idx * 17 + 11) % 71) as f32 - 35.0) * 0.025)
            .collect();
        let pin_vals: Vec<f32> = (0..(m as usize * 4))
            .map(|idx| 0.5 + (((idx * 13 + 3) % 41) as f32 - 20.0) * 0.02)
            .collect();
        let norm_w_vals: Vec<f32> = (0..width)
            .map(|idx| 0.85 + ((idx % 19) as f32) * 0.015)
            .collect();
        let x = MxArray::from_float32(&x_vals, &[1, m, width as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let branch = MxArray::from_float32(&br_vals, &[1, m, h as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let prev_inj = MxArray::from_float32(&pin_vals, &[1, m, 4])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let norm_w = MxArray::from_float32(&norm_w_vals, &[width as i64]).unwrap();
        let w_inj = make_bf16_weight(0x1009, 4, width);

        // Direct kernel parity vs `inject_norm` + `tiled64_int8_quantize` + FP32 `hc_inject`.
        let (ref_stream, ref_norm) =
            crate::kernels::qwen4::metal::inject_norm(&x, &branch, &prev_inj, &norm_w, eps)
                .unwrap()
                .expect("inject_norm must be admitted on Metal");
        let pro = math::rows::hc_prefill_prologue(
            &x,
            Some((&branch, &prev_inj)),
            &norm_w,
            Some(&w_inj.values),
            eps,
            0.25f32,
            true,
        )
        .unwrap()
        .expect("hc_prefill_prologue must be admitted on Metal");

        assert_eq!(
            max_abs_diff(pro.stream.as_ref().unwrap(), &ref_stream),
            0.0,
            "hc_prefill_prologue stream must match inject_norm bit-for-bit"
        );
        assert_eq!(
            max_abs_diff(&pro.normed, &ref_norm),
            0.0,
            "hc_prefill_prologue normed must match inject_norm bit-for-bit"
        );
        if let Some((ref_xq, ref_xsa)) =
            crate::kernels::qwen4::metal::tiled64_int8_quantize(&ref_norm).unwrap()
        {
            let q = pro.quant.as_ref().expect("quant must be present");
            assert_eq!(
                q.xq.to_int8().unwrap(),
                ref_xq.to_int8().unwrap(),
                "hc_prefill_prologue xq must match tiled64_int8_quantize bit-for-bit"
            );
            assert_eq!(
                q.x_sa.to_float32_vec().unwrap(),
                ref_xsa.to_float32_vec().unwrap(),
                "hc_prefill_prologue x_sa must match tiled64_int8_quantize bit-for-bit"
            );
        }
        let inj_ref = Activations::sigmoid(
            &ref_norm
                .astype(DType::Float32)
                .unwrap()
                .matmul(
                    &w_inj
                        .values
                        .astype(DType::Float32)
                        .unwrap()
                        .transpose(None)
                        .unwrap(),
                )
                .unwrap()
                .div_scalar(4.0)
                .unwrap(),
        )
        .unwrap()
        .mul_scalar(2.0)
        .unwrap();
        let inj_diff = max_abs_diff(pro.inject_out.as_ref().unwrap(), &inj_ref);
        assert!(
            inj_diff < 0.02,
            "hc_prefill_prologue inject_out diff={inj_diff}"
        );

        // Norm-only (`has_branch = false`) parity.
        let pro_nb = math::rows::hc_prefill_prologue(
            &x,
            None,
            &norm_w,
            Some(&w_inj.values),
            eps,
            0.25f32,
            true,
        )
        .unwrap()
        .expect("norm-only hc_prefill_prologue must be admitted on Metal");
        let ref_nb = math::norm(&x, &norm_w, h, eps, false).unwrap();
        assert_eq!(
            max_abs_diff(&pro_nb.normed, &ref_nb),
            0.0,
            "norm-only hc_prefill_prologue must match math::norm bit-for-bit"
        );

        // End-to-end `inject_for_mlp` -> `hyper_with_norm` consumption parity.
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4-exp/model.gguf");
        let store = weights::Store::open_fixture(&path, None).unwrap();
        let orig_config = gguf::config(&store).unwrap();
        let mut config = orig_config.clone();
        config.hidden_size = h;
        config.hc_count = 4;
        config.hc_lowrank = 64;

        let rm_down = make_q8_sym_weight(0xD101, 64, width);
        let rm_up = make_q8_sym_weight(0xD102, width, 64);
        let down_dense = rm_down.dense().unwrap().astype(DType::Float32).unwrap();
        let up_dense = rm_up.dense().unwrap().astype(DType::Float32).unwrap();
        let inj_dense = w_inj.values.astype(DType::Float32).unwrap();

        let mut dec = Decoder::new(orig_config, store).unwrap();
        dec.config = std::sync::Arc::new(config.clone());
        dec.weights.install_test_bank(
            "blk.0.hc_ffn_down.weight",
            vec![64, width],
            rm_down.try_into_tiled64().unwrap(),
        );
        dec.weights.install_test_bank(
            "blk.0.hc_ffn_up.weight",
            vec![width, 64],
            rm_up.try_into_tiled64().unwrap(),
        );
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

        let (stream, carried_norm) = dec.inject_for_mlp(&x, &branch, &prev_inj, 0, true).unwrap();
        let carried_norm = carried_norm.expect("inject_for_mlp must carry normed");
        assert!(
            !Decoder::carried_hc_prologue_arrays(&carried_norm).is_empty(),
            "inject_for_mlp M={m} must attach carried HC prologue outputs"
        );
        let (got_mix, got_gate) = dec
            .hyper_with_norm(
                &stream,
                "layers.0.mlp_hyper_connection",
                "blk.0.hc_ffn",
                true,
                Some(&carried_norm),
            )
            .unwrap();
        assert!(
            Decoder::carried_hc_prologue_arrays(&carried_norm).is_empty(),
            "hyper_with_norm must consume carried HC prologue entry"
        );

        let nf = ref_norm.astype(DType::Float32).unwrap();
        let d_ref = Activations::silu(
            &nf.matmul(&down_dense.transpose(None).unwrap())
                .unwrap()
                .div_scalar(4.0)
                .unwrap(),
        )
        .unwrap();
        let u_ref = d_ref.matmul(&up_dense.transpose(None).unwrap()).unwrap();
        let mix_ref = Activations::sigmoid(&u_ref)
            .unwrap()
            .mul(&nf)
            .unwrap()
            .reshape(&[1, m, 4, h as i64])
            .unwrap()
            .mean(Some(&[-2]), Some(false))
            .unwrap();
        let g_ref = Activations::sigmoid(
            &nf.matmul(&inj_dense.transpose(None).unwrap())
                .unwrap()
                .div_scalar(4.0)
                .unwrap(),
        )
        .unwrap()
        .mul_scalar(2.0)
        .unwrap();

        let mix_diff = max_abs_diff(&got_mix, &mix_ref);
        let gate_diff = max_abs_diff(got_gate.as_ref().unwrap(), &g_ref);
        assert!(mix_diff < 0.04, "e2e prologue mix_diff={mix_diff}");
        assert!(gate_diff < 0.03, "e2e prologue gate_diff={gate_diff}");
    }
}
