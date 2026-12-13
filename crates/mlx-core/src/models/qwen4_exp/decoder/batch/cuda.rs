use super::super::*;
use super::Banks;

impl Decoder {
    /// Resident shared-expert `[gate, up, down]` banks for layer `i` (GGUF).
    fn cuda_shared_banks(&self, i: usize) -> Option<Banks> {
        if !self.gguf() {
            return None;
        }
        let [Some(gate), Some(up), Some(down)] = ["gate", "up", "down"].map(|part| {
            self.weights
                .resident_bank(&format!("blk.{i}.ffn_{part}_shexp.weight"))
        }) else {
            return None;
        };
        Some([gate, up, down])
    }

    /// Whether layer `i`'s GGUF routed expert descriptors match the formats
    /// accepted by `cuda_moe_routed_shared_few` / `cuda_moe_prefill`
    /// (`Q4_K`/`Q5_K` gate & up, `Q5_1`/`Q8_0` down).
    fn cuda_routed_descriptors_supported(&self, i: usize) -> bool {
        use crate::utils::gguf::GgufTensorType;
        let Ok(gate) = self
            .weights
            .descriptor(&format!("blk.{i}.ffn_gate_exps.weight"))
        else {
            return false;
        };
        let Ok(up) = self
            .weights
            .descriptor(&format!("blk.{i}.ffn_up_exps.weight"))
        else {
            return false;
        };
        let Ok(down) = self
            .weights
            .descriptor(&format!("blk.{i}.ffn_down_exps.weight"))
        else {
            return false;
        };
        let (Some(g_ty), Some(u_ty), Some(d_ty)) =
            (gate.gguf_type(), up.gguf_type(), down.gguf_type())
        else {
            return false;
        };
        g_ty == u_ty
            && matches!(g_ty, GgufTensorType::Q4K | GgufTensorType::Q5K)
            && matches!(d_ty, GgufTensorType::Q5_1 | GgufTensorType::Q8_0)
    }

    /// Fused CUDA routed + shared MoE for layer `i`:
    /// 1. ModelOpt NVFP4 (`self.weights.nvfp4_bank(i)`): `moe_nvfp4_cuda` across all `M >= 1`.
    /// 2. Flash-Next GGUF (`H=2560, D_FF=640, top_k <= 10`, `Q4_K`/`Q5_K` + `Q5_1`/`Q8_0`):
    ///    `moe_routed_shared_few_cuda` (`M in 1..=16`) / `moe_prefill_cuda` (`M >= 17`).
    /// 3. Parametric GGUF K-Quant (`Q4_K`/`Q5_K`/`Q6_K` on any `H % 256 == 0, I % 64 == 0,
    ///    E <= 512, top_k <= 16`): `qwen35_moe_kquant_cuda` across all `M >= 1`.
    ///
    /// Returns `Ok(None)` when disabled or off-contract so callers fall back cleanly.
    pub(in super::super) fn cuda_fused_moe(
        &mut self,
        x: &MxArray,
        selected: &MxArray,
        scores: &MxArray,
        router_logits: Option<&MxArray>,
        i: usize,
    ) -> Result<Option<MxArray>> {
        if !super::super::super::cuda_qwen4_fast_enabled()
            || self.in_mtp()
            || x.dtype()? != DType::BFloat16
        {
            return Ok(None);
        }
        let c = self.config.clone();

        // Path 1: ModelOpt NVFP4 routed experts (all M >= 1, arbitrary H%128==0, I%64==0).
        if let Some(bank) = self.weights.nvfp4_bank(i).cloned() {
            let (shared, gate) = self.shared_expert_parts(x, i)?;
            return math::cuda_moe_nvfp4(
                x,
                selected,
                scores,
                Some(&shared),
                Some(&gate),
                &bank,
                c.num_experts_per_tok,
            );
        }

        if !self.gguf() {
            return Ok(None);
        }

        // Path 2: Flash-Next GGUF specialized kernels (`H=2560, D_FF=640, top_k <= 10`,
        // `Q4_K`/`Q5_K` gate & up + `Q5_1`/`Q8_0` down), supporting resident, direct,
        // and full-capacity partial-slot banks.
        let flash_next_shape = c.hidden_size == 2560
            && c.moe_intermediate_size == 640
            && (1..=10).contains(&c.num_experts_per_tok);
        let direct_or_resident_banks = if let Some(banks) = self.resident_banks(i) {
            Some((banks, selected.reshape(&[-1])?, false, true))
        } else if self.gguf() && self.weights.plan.direct {
            self.weights
                .device_expert_slots(i, selected)?
                .map(|(banks, local)| (banks, local, false, true))
        } else {
            None
        };

        if flash_next_shape {
            let flash_banks = if let Some((banks, local, slotted, _)) =
                direct_or_resident_banks.as_ref()
            {
                Some((banks.clone(), local.clone(), *slotted))
            } else {
                // Full-capacity partial-slot banks (`capacity >= num_experts`,
                // matching Metal's `host_prefill_moe_fused`): run the exact same
                // fused CUDA MoE kernels on the leased slot bank so direct vs
                // partial-slot runs match bit-for-bit, while sub-capacity
                // multi-group stores (`capacity < num_experts`) stay on
                // `union_expert_rows` / `grouped_expert_rows`.
                let capacity = self
                    .weights
                    .expert_slot_capacity(c.num_experts, c.num_experts_per_tok)?;
                if capacity >= c.num_experts
                    && capacity <= 512
                    && self.cuda_routed_descriptors_supported(i)
                {
                    let ids = self.read_routes(selected)?;
                    if let Some((banks, slots, _)) =
                        self.weights
                            .expert_slots(i, c.num_experts, c.num_experts_per_tok, &ids)?
                    {
                        let local = MxArray::from_uint32(&slots, &[slots.len() as i64])?;
                        Some((banks, local, true))
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            if let Some((banks, local, slotted)) = flash_banks {
                let tokens = x.shape_at(1)?;
                if (1..=16).contains(&tokens) {
                    if let Some(shared_banks) = self.cuda_shared_banks(i)
                        && shared_banks
                            .iter()
                            .all(|w| w.mode == "affine" && w.bits == 8 && w.group == 32)
                    {
                        let shared_gate = self.linear_rows(
                            x,
                            &format!("layers.{i}.mlp.shared_expert_gate.weight"),
                            &format!("blk.{i}.ffn_gate_inp_shexp.weight"),
                        )?;
                        if let Some(out) = math::cuda_moe_routed_shared_few(
                            x,
                            &local,
                            scores,
                            &banks,
                            Some((&shared_banks, &shared_gate)),
                        )? {
                            if slotted {
                                self.weights.finish_expert_slots(i, &out)?;
                            }
                            return Ok(Some(out));
                        }
                    }
                    if let Some(routed) =
                        math::cuda_moe_routed_shared_few(x, &local, scores, &banks, None)?
                    {
                        if slotted {
                            self.weights.finish_expert_slots(i, &routed)?;
                        }
                        return self.with_shared_expert(x, &routed, i).map(Some);
                    }
                } else {
                    let (shared_out, shared_gate) = self.shared_expert_parts(x, i)?;
                    if let Some(out) = math::cuda_moe_prefill(
                        x,
                        &local,
                        scores,
                        &banks,
                        Some((&shared_out, &shared_gate)),
                    )? {
                        if slotted {
                            if self.verification.is_none() {
                                self.weights.defer_expert_reduction(i, &out)?;
                            } else {
                                self.weights.finish_expert_slots(i, &out)?;
                            }
                        }
                        return Ok(Some(out));
                    }
                }
            }
        }

        // Path 3: Parametric grouped GGUF K-Quant MoE (`Q4_K`/`Q5_K`/`Q6_K` on gate,
        // up, down; e.g. Qwen4-35B-A3B `UD-Q4_K_XL`), requiring identity-ordered banks.
        if let Some((banks, _, _, true)) = direct_or_resident_banks
            && c.hidden_size >= 256
            && c.hidden_size.is_multiple_of(256)
            && c.moe_intermediate_size >= 64
            && c.moe_intermediate_size.is_multiple_of(64)
            && (1..=512).contains(&c.num_experts)
            && (1..=16).contains(&c.num_experts_per_tok)
            && banks.iter().all(|w| {
                matches!(
                    (w.mode.as_str(), w.bits, w.group),
                    ("q4k", 4, 32) | ("q5k", 5, 32) | ("q6k", 6, 16)
                )
            })
        {
            let owned_logits;
            let rlogits = match router_logits {
                Some(l) => l,
                None => {
                    owned_logits = self.linear_rows(
                        x,
                        &format!("layers.{i}.mlp.gate.weight"),
                        &format!("blk.{i}.ffn_gate_inp.weight"),
                    )?;
                    &owned_logits
                }
            };
            let (shared_out, shared_gate) = self.shared_expert_parts(x, i)?;
            if let Some(out) = math::cuda_moe_kquant(
                x,
                rlogits,
                &shared_out,
                &shared_gate,
                &banks,
                c.num_experts,
                c.moe_intermediate_size,
                c.num_experts_per_tok,
            )? {
                return Ok(Some(out));
            }
        }

        Ok(None)
    }

    /// Non-Metal direct residency (Windows CUDA): wait for layer `i`'s
    /// direct fill if still running and run routed experts directly on
    /// the GPU-resident banks without host route readbacks.
    pub(super) fn cuda_direct_resident_banks(
        &mut self,
        i: usize,
        selected: &MxArray,
    ) -> Result<Option<(Banks, MxArray, usize)>> {
        if self.gguf()
            && self.weights.plan.direct
            && !crate::engine::persistence::compiled_forward_backend_available()
        {
            let Some((banks, local)) = self.weights.device_expert_slots(i, selected)? else {
                return Ok(None);
            };
            return Ok(Some((banks, local, self.config.num_experts)));
        }
        Ok(None)
    }

    pub(super) fn cuda_resident_moe(
        x: &MxArray,
        ids: &MxArray,
        scores: &MxArray,
        banks: &Banks,
        tokens: i64,
        top: usize,
        h: usize,
    ) -> Result<Option<MxArray>> {
        if super::super::super::cuda_qwen4_fast_enabled() && top <= 10 && h == 2560 {
            let cuda_out = if (1..=16).contains(&tokens) {
                math::cuda_moe_routed_shared_few(x, ids, scores, banks, None)?
            } else {
                math::cuda_moe_prefill(x, ids, scores, banks, None)?
            };
            if let Some(out) = cuda_out {
                return Ok(Some(out));
            }
        }
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn cuda_gdn_batch(
        &mut self,
        prepared: Option<&[MxArray; 5]>,
        z: &MxArray,
        norm: &MxArray,
        state: &MxArray,
        t: i64,
        i: usize,
        p: &str,
        g: &str,
        cache: &mut LayerCache,
        ckpt: Option<(usize, MxArray)>,
    ) -> Result<Option<MxArray>> {
        let c = self.config.clone();
        if super::super::super::cuda_qwen4_fast_enabled()
            && let Some([q, k, v, decay, beta]) = prepared
            && c.rms_norm_eps.is_finite()
            && c.rms_norm_eps > 0.0
            && z.dtype()? == DType::BFloat16
        {
            let tiled_heads = self.gguf();
            let sigmoid_gate = c.output_gate_type == "sigmoid";
            let eps = c.rms_norm_eps as f32;
            if let Some((r, ckpt_hist)) = ckpt {
                let t_usize = t as usize;
                let cuda_cap = if r > 0 && r < t_usize {
                    if r.is_multiple_of(64) || t_usize < 64 {
                        let Ok(cap_i32) = i32::try_from(r) else {
                            return Ok(None);
                        };
                        crate::kernels::gdn::prefill_chain_gated_cap_with_gate(
                            q,
                            k,
                            v,
                            decay,
                            beta,
                            state,
                            z,
                            norm,
                            eps,
                            tiled_heads,
                            sigmoid_gate,
                            cap_i32,
                        )?
                    } else {
                        // Keep Tensor-Core FLA64 active when `r % 64 != 0 && t >= 64`
                        // by splitting only the GDN recurrence along axis 1 (no extra
                        // projections, MoE, QSA, or PLE work).
                        let run_slice =
                            |start: i64,
                             end: i64,
                             st: &MxArray|
                             -> Result<Option<(MxArray, MxArray)>> {
                                let len = (end - start) as usize;
                                let qs = q.slice_axis(1, start, end)?;
                                let ks = k.slice_axis(1, start, end)?;
                                let vs = v.slice_axis(1, start, end)?;
                                let gs = decay.slice_axis(1, start, end)?;
                                let bs = beta.slice_axis(1, start, end)?;
                                let zs = z.slice_axis(1, start, end)?;
                                if len <= 16 {
                                    crate::kernels::gdn::fused_step_with_gate(
                                        &qs,
                                        &ks,
                                        &vs,
                                        &gs,
                                        &bs,
                                        st,
                                        &zs,
                                        norm,
                                        eps,
                                        tiled_heads,
                                        sigmoid_gate,
                                        None,
                                    )
                                } else {
                                    crate::kernels::gdn::prefill_chain_gated_with_gate(
                                        &qs,
                                        &ks,
                                        &vs,
                                        &gs,
                                        &bs,
                                        st,
                                        &zs,
                                        norm,
                                        eps,
                                        tiled_heads,
                                        sigmoid_gate,
                                    )
                                }
                            };
                        let r_i64 = r as i64;
                        if let Some((y1, ckpt_state)) = run_slice(0, r_i64, state)?
                            && let Some((y2, next_state)) = run_slice(r_i64, t, &ckpt_state)?
                        {
                            let out = MxArray::concatenate_many(vec![&y1, &y2], Some(1))?;
                            Some((out, next_state, ckpt_state))
                        } else {
                            None
                        }
                    }
                } else {
                    None
                };
                if let Some((out, next_state, ckpt_state)) = cuda_cap {
                    self.submit_state(
                        &[&next_state, &ckpt_state, &ckpt_hist],
                        "qwen4::batch::recurrent_state",
                    )?;
                    cache.recurrent = Some(next_state);
                    if let Some((_, ckpt_caches)) = &mut self.prefill_ckpt {
                        ckpt_caches[i].recurrent = Some(ckpt_state);
                        ckpt_caches[i].conv = Some(ckpt_hist);
                    }
                    return self
                        .linear(
                            &out,
                            &format!("{p}.out_proj.weight"),
                            &format!("{g}.ssm_out.weight"),
                        )
                        .map(Some);
                }
                return Ok(None);
            }
            let cuda_out = if t <= 16 {
                crate::kernels::gdn::fused_step_with_gate(
                    q,
                    k,
                    v,
                    decay,
                    beta,
                    state,
                    z,
                    norm,
                    eps,
                    tiled_heads,
                    sigmoid_gate,
                    None,
                )?
            } else {
                crate::kernels::gdn::prefill_chain_gated_with_gate(
                    q,
                    k,
                    v,
                    decay,
                    beta,
                    state,
                    z,
                    norm,
                    eps,
                    tiled_heads,
                    sigmoid_gate,
                )?
            };
            if let Some((out, next_state)) = cuda_out {
                if !self.stateless_decision {
                    self.submit_state(&[&next_state], "qwen4::batch::recurrent_state")?;
                    cache.recurrent = Some(next_state);
                }
                return self
                    .linear(
                        &out,
                        &format!("{p}.out_proj.weight"),
                        &format!("{g}.ssm_out.weight"),
                    )
                    .map(Some);
            }
        }
        Ok(None)
    }
}
