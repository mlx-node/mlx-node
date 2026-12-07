use super::{config::TransformerConfig, weights::Weights};
use crate::{
    array::{DType, MxArray, scaled_dot_product_attention, scaled_dot_product_attention_causal},
    nn::{Activations, LayerNorm, Linear, RMSNorm, RoPE},
    transformer::{KVCache, kv_cache::KvBlock},
};
use napi::{Error, Result};
use std::{ffi::CString, ptr};

/// Dense-or-quantized linear wrapper whose dense `[in, out]` transposed view is
/// materialized at load time, preventing compiled graphs from capturing lazy
/// `Transpose` nodes while preserving bit-exact dense and quantized behavior.
pub(super) struct FastLinear {
    linear: Linear,
    weight_t: Option<MxArray>,
    bias: Option<MxArray>,
}

impl FastLinear {
    pub(super) fn from_linear(linear: Linear) -> Result<Self> {
        let (weight_t, bias) = if linear.is_quantized() {
            (None, None)
        } else {
            (
                Some(linear.get_weight().transpose(Some(&[1, 0]))?),
                linear.get_bias(),
            )
        };
        Ok(Self {
            linear,
            weight_t,
            bias,
        })
    }

    pub(super) fn forward(&self, x: &MxArray) -> Result<MxArray> {
        if let Some(wt) = &self.weight_t {
            let y = x.matmul(wt)?;
            match &self.bias {
                Some(b) => y.add(b),
                None => Ok(y),
            }
        } else {
            self.linear.forward(x)
        }
    }

    pub(super) fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        if let Some(wt) = &self.weight_t {
            out.push(wt);
        }
    }

    pub(super) fn is_quantized(&self) -> bool {
        self.linear.is_quantized()
    }

    pub(super) fn get_weight(&self) -> MxArray {
        self.linear.get_weight()
    }

    pub(super) fn get_bias(&self) -> Option<MxArray> {
        self.linear.get_bias()
    }
}

/// Safe RAII owner of `mlx_qwen3_fused_plan`, collapsing all 28 Talker layers +
/// final RMSNorm + `codec_head` into a single C++ decode/prefill FFI call.
pub(super) struct TalkerFusedPlan {
    ptr: *mut mlx_sys::mlx_qwen3_fused_plan,
    num_layers: usize,
    dtype: DType,
}

// SAFETY: `mlx_qwen3_fused_plan` owns immutable MLX arrays and is only read via
// `const mlx_qwen3_fused_plan*` in `mlx_qwen3_fused_decode_step`; destruction
// occurs exclusively on Drop.
unsafe impl Send for TalkerFusedPlan {}

impl Drop for TalkerFusedPlan {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { mlx_sys::mlx_qwen3_fused_plan_destroy(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

impl TalkerFusedPlan {
    pub(super) fn create(
        w: &Weights,
        prefix: &str,
        head_prefix: &str,
        c: &TransformerConfig,
        qk_norm: bool,
    ) -> Result<Option<Self>> {
        if c.attention_bias
            || c.sliding_window.is_some()
            || c.hidden_act != "silu"
            || c.num_hidden_layers == 0
        {
            return Ok(None);
        }
        if w.optional(&format!("{head_prefix}.bias")).is_some() {
            return Ok(None);
        }
        let num_layers = c.num_hidden_layers;
        let mut layer_weights: Vec<Option<MxArray>> = Vec::with_capacity(num_layers * 11);
        let mut layer_scales: Vec<Option<MxArray>> = Vec::with_capacity(num_layers * 7);
        let mut layer_biases: Vec<Option<MxArray>> = Vec::with_capacity(num_layers * 7);

        for i in 0..num_layers {
            let p = format!("{prefix}.layers.{i}");
            let a = format!("{p}.self_attn");
            let m = format!("{p}.mlp");
            let proj_names = [
                format!("{a}.q_proj"),
                format!("{a}.k_proj"),
                format!("{a}.v_proj"),
                format!("{a}.o_proj"),
                format!("{m}.gate_proj"),
                format!("{m}.up_proj"),
                format!("{m}.down_proj"),
            ];
            for name in &proj_names {
                if w.optional(&format!("{name}.bias")).is_some() {
                    return Ok(None);
                }
            }
            // Order: [in_norm, post_norm, q, k, v, o, q_norm, k_norm, gate, up, down]
            layer_weights.push(Some(w.get(&format!("{p}.input_layernorm.weight"))?));
            layer_weights.push(Some(
                w.get(&format!("{p}.post_attention_layernorm.weight"))?,
            ));
            layer_weights.push(Some(w.get(&format!("{}.weight", proj_names[0]))?));
            layer_weights.push(Some(w.get(&format!("{}.weight", proj_names[1]))?));
            layer_weights.push(Some(w.get(&format!("{}.weight", proj_names[2]))?));
            layer_weights.push(Some(w.get(&format!("{}.weight", proj_names[3]))?));
            layer_weights.push(if qk_norm {
                Some(w.get(&format!("{a}.q_norm.weight"))?)
            } else {
                None
            });
            layer_weights.push(if qk_norm {
                Some(w.get(&format!("{a}.k_norm.weight"))?)
            } else {
                None
            });
            layer_weights.push(Some(w.get(&format!("{}.weight", proj_names[4]))?));
            layer_weights.push(Some(w.get(&format!("{}.weight", proj_names[5]))?));
            layer_weights.push(Some(w.get(&format!("{}.weight", proj_names[6]))?));

            for name in &proj_names {
                layer_scales.push(w.optional(&format!("{name}.scales")));
                layer_biases.push(w.optional(&format!("{name}.biases")));
            }
        }

        let final_norm_w = w.get(&format!("{prefix}.norm.weight"))?;
        let dtype = final_norm_w.dtype()?;
        let lm_head_w = w.get(&format!("{head_prefix}.weight"))?;
        let lm_head_scales = w.optional(&format!("{head_prefix}.scales"));
        let lm_head_biases = w.optional(&format!("{head_prefix}.biases"));

        let any_layer_scales = layer_scales.iter().any(Option::is_some);
        let any_layer_biases = layer_biases.iter().any(Option::is_some);
        let any_quant = any_layer_scales || lm_head_scales.is_some();

        let (quant_group_size, quant_bits, quant_mode_cstr) = if any_quant {
            let q = w.quant().ok_or_else(|| {
                Error::from_reason("Packed TTS weight without quantization metadata")
            })?;
            let mode = CString::new(q.mode.as_str())
                .map_err(|_| Error::from_reason("Invalid TTS quantization mode string"))?;
            (q.group_size, q.bits, Some(mode))
        } else {
            (0, 0, None)
        };

        let lw_ptrs: Vec<*mut mlx_sys::mlx_array> = layer_weights
            .iter()
            .map(|a| a.as_ref().map_or(ptr::null_mut(), MxArray::as_raw_ptr))
            .collect();
        let ls_ptrs: Vec<*mut mlx_sys::mlx_array> = layer_scales
            .iter()
            .map(|a| a.as_ref().map_or(ptr::null_mut(), MxArray::as_raw_ptr))
            .collect();
        let lb_ptrs: Vec<*mut mlx_sys::mlx_array> = layer_biases
            .iter()
            .map(|a| a.as_ref().map_or(ptr::null_mut(), MxArray::as_raw_ptr))
            .collect();

        let plan_ptr = unsafe {
            mlx_sys::mlx_qwen3_fused_plan_create(
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                lw_ptrs.as_ptr(),
                if any_layer_scales {
                    ls_ptrs.as_ptr()
                } else {
                    ptr::null()
                },
                if any_layer_biases {
                    lb_ptrs.as_ptr()
                } else {
                    ptr::null()
                },
                quant_group_size,
                quant_bits,
                quant_mode_cstr.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                num_layers as i32,
                final_norm_w.as_raw_ptr(),
                lm_head_w.as_raw_ptr(),
                lm_head_scales
                    .as_ref()
                    .map_or(ptr::null_mut(), MxArray::as_raw_ptr),
                lm_head_biases
                    .as_ref()
                    .map_or(ptr::null_mut(), MxArray::as_raw_ptr),
                false,
                c.hidden_size as i32,
                c.num_attention_heads as i32,
                c.num_key_value_heads as i32,
                c.head_dim as i32,
                c.intermediate_size as i32,
                c.rope_theta as f32,
                c.rms_norm_eps as f32,
            )
        };
        if plan_ptr.is_null() {
            return Ok(None);
        }
        Ok(Some(Self {
            ptr: plan_ptr,
            num_layers,
            dtype,
        }))
    }

    pub(super) fn step(
        &self,
        input_embeds: &MxArray,
        states: &mut [AttentionState],
        last_token_only: bool,
        want_hidden: bool,
        want_logits: bool,
    ) -> Result<(Option<MxArray>, Option<MxArray>)> {
        if states.len() != self.num_layers {
            return Err(Error::from_reason(format!(
                "Talker fused plan expected {} layers, got {}",
                self.num_layers,
                states.len()
            )));
        }
        let cast;
        let x = if input_embeds.dtype()? == self.dtype {
            input_embeds
        } else {
            cast = input_embeds.astype(self.dtype)?;
            &cast
        };
        let shape = x.shape()?;
        if shape.len() != 3 || shape[0] <= 0 || shape[1] <= 0 {
            return Err(Error::from_reason(
                "Talker fused step requires non-empty 3D input embeddings",
            ));
        }
        let (batch, seq_len) = (shape[0], shape[1]);
        let cache_idx_in = states[0].kv.get_offset();
        let position = states[0].position;
        for state in states.iter().skip(1) {
            if state.kv.get_offset() != cache_idx_in || state.position != position {
                return Err(Error::from_reason(
                    "Talker KV states are out of sync across layers",
                ));
            }
        }
        let pos_i32 = i32::try_from(position)
            .map_err(|_| Error::from_reason("Talker RoPE position overflow"))?;
        let rope_offsets = MxArray::from_int32(&vec![pos_i32; batch as usize], &[batch])?;

        let kv_k_in: Vec<*mut mlx_sys::mlx_array> = states
            .iter()
            .map(|s| s.kv.keys_ref().map_or(ptr::null_mut(), MxArray::as_raw_ptr))
            .collect();
        let kv_v_in: Vec<*mut mlx_sys::mlx_array> = states
            .iter()
            .map(|s| {
                s.kv.values_ref()
                    .map_or(ptr::null_mut(), MxArray::as_raw_ptr)
            })
            .collect();
        let mut out_k = vec![ptr::null_mut(); self.num_layers];
        let mut out_v = vec![ptr::null_mut(); self.num_layers];
        let mut out_hidden_ptr = ptr::null_mut();
        let mut out_logits_ptr = ptr::null_mut();
        let mut out_cache_idx = 0i32;
        let needed = i64::from(cache_idx_in)
            .checked_add(seq_len)
            .ok_or_else(|| Error::from_reason("Talker KV cache length overflows i64"))?;
        let pending = states
            .iter()
            .map(|s| s.kv.pending_rows())
            .max()
            .unwrap_or(0);
        let growth_step = states
            .iter()
            .map(|s| s.kv.growth_step() as i64)
            .max()
            .unwrap_or(256);
        let mut cur_cap = i64::MAX;
        let mut all_allocated = true;
        for s in states.iter() {
            match (s.kv.keys_ref(), s.kv.values_ref()) {
                (Some(k), Some(v)) => {
                    cur_cap = cur_cap.min(k.shape_at(2)?.min(v.shape_at(2)?));
                }
                _ => {
                    all_allocated = false;
                    cur_cap = 0;
                    break;
                }
            }
        }
        // C++ `mlx_qwen3_fused_decode_step` rounds `min_kv_capacity` up to a
        // multiple of `KV_CACHE_CHUNK_SIZE` (256) and checks `<= i32::MAX`.
        const MAX_ALIGNED_KV_CAP: i64 = (i32::MAX as i64 / 256) * 256;
        let target_cap = if !all_allocated {
            let initial_slab = needed
                .checked_add(growth_step - 1)
                .map(|r| r / growth_step * growth_step)
                .filter(|&c| c <= MAX_ALIGNED_KV_CAP)
                .unwrap_or(needed);
            pending.max(initial_slab)
        } else if needed > cur_cap {
            let grown = cur_cap
                .checked_add(growth_step)
                .filter(|&c| c <= MAX_ALIGNED_KV_CAP)
                .unwrap_or(needed);
            pending.max(needed).max(grown)
        } else {
            pending
        };
        let min_kv_capacity = i32::try_from(target_cap)
            .map_err(|_| Error::from_reason("Talker KV cache reservation overflows i32"))?;

        let ok = unsafe {
            mlx_sys::mlx_qwen3_fused_decode_step(
                self.ptr,
                ptr::null_mut(),
                x.as_raw_ptr(),
                kv_k_in.as_ptr(),
                kv_v_in.as_ptr(),
                cache_idx_in,
                rope_offsets.as_raw_ptr(),
                ptr::null_mut(),
                last_token_only,
                /*kv_buffers_exclusive=*/ true,
                min_kv_capacity,
                if want_hidden {
                    &mut out_hidden_ptr
                } else {
                    ptr::null_mut()
                },
                if want_logits {
                    &mut out_logits_ptr
                } else {
                    ptr::null_mut()
                },
                out_k.as_mut_ptr(),
                out_v.as_mut_ptr(),
                &mut out_cache_idx,
            )
        };
        if !ok {
            return Err(Error::from_reason("mlx_qwen3_fused_decode_step failed"));
        }

        // Wrap every owned handle immediately so early error returns cannot leak.
        let hidden = if want_hidden {
            Some(MxArray::from_handle(out_hidden_ptr, "talker_fused:hidden")?)
        } else {
            None
        };
        let logits = if want_logits {
            Some(MxArray::from_handle(out_logits_ptr, "talker_fused:logits")?)
        } else {
            None
        };
        let mut new_ks = Vec::with_capacity(self.num_layers);
        let mut new_vs = Vec::with_capacity(self.num_layers);
        for i in 0..self.num_layers {
            new_ks.push(MxArray::from_handle(out_k[i], "talker_fused:kv_k")?);
            new_vs.push(MxArray::from_handle(out_v[i], "talker_fused:kv_v")?);
        }
        for ((state, k), v) in states.iter_mut().zip(new_ks).zip(new_vs) {
            state.kv.set_keys(k);
            state.kv.set_values(v);
            state.kv.set_offset(out_cache_idx);
            state.position += seq_len as usize;
        }
        Ok((hidden, logits))
    }
}

#[derive(Default)]
pub struct AttentionState {
    pub kv: KVCache,
    pub position: usize,
}

enum Norm {
    Rms(RMSNorm),
    Layer(LayerNorm),
}
impl Norm {
    fn forward(&self, x: &MxArray) -> Result<MxArray> {
        match self {
            Self::Rms(n) => n.forward(x),
            Self::Layer(n) => n.forward(x),
        }
    }
    /// `h = x + res`, `normed = norm(h)`. RMS layers take the fused
    /// add_rmsnorm dispatch, which is bit-identical to the separate pair; the
    /// Mimi encoder's LayerNorm keeps the two ops.
    fn forward_residual(&self, x: &MxArray, res: &MxArray) -> Result<(MxArray, MxArray)> {
        if let Self::Rms(n) = self
            && let Some(pair) = n.forward_residual_add(x, res)
        {
            return Ok(pair);
        }
        let h = x.add(res)?;
        Ok((h.clone(), self.forward(&h)?))
    }
}

/// A layer output left as `(stream, delta)` so the consumer's norm can fuse
/// the residual add into its own dispatch.
struct Residual {
    stream: MxArray,
    delta: MxArray,
}

pub struct DecoderLayer {
    q: FastLinear,
    k: FastLinear,
    v: FastLinear,
    o: FastLinear,
    q_norm: Option<RMSNorm>,
    k_norm: Option<RMSNorm>,
    norm1: Norm,
    norm2: Norm,
    gate: Option<FastLinear>,
    up: FastLinear,
    down: FastLinear,
    /// Dense checkpoints only: `[q; k; v]` and `[gate; up]` stacked along the
    /// output axis so a decode step issues one GEMV per group instead of
    /// three and two. Each output row is the same dot product over the same
    /// K, so the slices are bit-identical to the separate projections.
    qkv: Option<FastLinear>,
    gate_up: Option<FastLinear>,
    attn_scale: Option<MxArray>,
    mlp_scale: Option<MxArray>,
    config: TransformerConfig,
    /// Effective attention policy can differ from checkpoint metadata: the
    /// offline Mimi encoder supplies a full causal mask explicitly.
    attention_window: Option<usize>,
    rope: RoPE,
}
impl DecoderLayer {
    pub(super) fn validate_weights(
        w: &Weights,
        prefix: &str,
        c: &TransformerConfig,
        qk_norm: bool,
        layer_scale: bool,
    ) -> Result<()> {
        c.validate()?;
        if c.hidden_act != "silu" {
            return Err(Error::from_reason("Unsupported TTS decoder activation"));
        }
        let attn = format!("{prefix}.self_attn");
        for (name, out, input) in [
            ("q_proj", c.num_attention_heads * c.head_dim, c.hidden_size),
            ("k_proj", c.num_key_value_heads * c.head_dim, c.hidden_size),
            ("v_proj", c.num_key_value_heads * c.head_dim, c.hidden_size),
            ("o_proj", c.hidden_size, c.num_attention_heads * c.head_dim),
        ] {
            w.expect_linear(&format!("{attn}.{name}"), out, input)?;
            if c.attention_bias {
                w.expect_shape(&format!("{attn}.{name}.bias"), &[out])?;
            }
        }
        if qk_norm {
            w.expect_shape(&format!("{attn}.q_norm.weight"), &[c.head_dim])?;
            w.expect_shape(&format!("{attn}.k_norm.weight"), &[c.head_dim])?;
        }
        for name in ["input_layernorm", "post_attention_layernorm"] {
            w.expect_shape(&format!("{prefix}.{name}.weight"), &[c.hidden_size])?;
        }
        for name in ["gate_proj", "up_proj"] {
            w.expect_linear(
                &format!("{prefix}.mlp.{name}"),
                c.intermediate_size,
                c.hidden_size,
            )?;
        }
        w.expect_linear(
            &format!("{prefix}.mlp.down_proj"),
            c.hidden_size,
            c.intermediate_size,
        )?;
        if layer_scale {
            let _ = w.get(&format!("{prefix}.self_attn_layer_scale.scale"))?;
            let _ = w.get(&format!("{prefix}.mlp_layer_scale.scale"))?;
        }
        Ok(())
    }

    pub fn load_deferred(
        w: &Weights,
        prefix: &str,
        c: &TransformerConfig,
        qk_norm: bool,
        layer_scale: bool,
        stack_weights: bool,
    ) -> Result<Self> {
        Self::validate_weights(w, prefix, c, qk_norm, layer_scale)?;
        let attn = format!("{prefix}.self_attn");
        let q = FastLinear::from_linear(w.linear(&format!("{attn}.q_proj"))?)?;
        let k = FastLinear::from_linear(w.linear(&format!("{attn}.k_proj"))?)?;
        let v = FastLinear::from_linear(w.linear(&format!("{attn}.v_proj"))?)?;
        let gate = FastLinear::from_linear(w.linear(&format!("{prefix}.mlp.gate_proj"))?)?;
        let up = FastLinear::from_linear(w.linear(&format!("{prefix}.mlp.up_proj"))?)?;
        let qkv = if stack_weights {
            stack_dense_linears(&[&q, &k, &v])?
        } else {
            None
        };
        let gate_up = if stack_weights {
            stack_dense_linears(&[&gate, &up])?
        } else {
            None
        };
        Ok(Self {
            q,
            k,
            v,
            o: FastLinear::from_linear(w.linear(&format!("{attn}.o_proj"))?)?,
            q_norm: if qk_norm {
                Some(w.rms(&format!("{attn}.q_norm"), c.rms_norm_eps)?)
            } else {
                None
            },
            k_norm: if qk_norm {
                Some(w.rms(&format!("{attn}.k_norm"), c.rms_norm_eps)?)
            } else {
                None
            },
            norm1: Norm::Rms(w.rms(&format!("{prefix}.input_layernorm"), c.rms_norm_eps)?),
            norm2: Norm::Rms(w.rms(
                &format!("{prefix}.post_attention_layernorm"),
                c.rms_norm_eps,
            )?),
            gate: Some(gate),
            up,
            down: FastLinear::from_linear(w.linear(&format!("{prefix}.mlp.down_proj"))?)?,
            qkv,
            gate_up,
            attn_scale: if layer_scale {
                Some(w.get(&format!("{prefix}.self_attn_layer_scale.scale"))?)
            } else {
                None
            },
            mlp_scale: if layer_scale {
                Some(w.get(&format!("{prefix}.mlp_layer_scale.scale"))?)
            } else {
                None
            },
            config: c.clone(),
            attention_window: c.sliding_window,
            rope: RoPE::new(c.head_dim as i32, Some(false), Some(c.rope_theta), None),
        })
    }

    pub(super) fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        if let Some(qkv) = &self.qkv {
            qkv.collect_derived(out);
        } else {
            self.q.collect_derived(out);
            self.k.collect_derived(out);
            self.v.collect_derived(out);
        }
        self.o.collect_derived(out);
        if let Some(gate_up) = &self.gate_up {
            gate_up.collect_derived(out);
        } else {
            if let Some(gate) = &self.gate {
                gate.collect_derived(out);
            }
            self.up.collect_derived(out);
        }
        self.down.collect_derived(out);
    }

    /// `rope(q_norm(q))`, `rope(k_norm(k))` in one fused GPU dispatch
    /// (`mlx_qk_norm_rope` on Metal, `mlx_qk_norm_rope_cuda` on CUDA; bit-identical
    /// to the `rms_norm` -> transpose -> `rope` chain) from `[B, T, H, D]` inputs
    /// (any strides) to `[B, H, T, D]` outputs using a caller-hoisted `[B]` int32
    /// `offsets` array. `None` on a contract miss (CPU, traditional rope, no q/k
    /// norms, differing eps); callers keep the four-op chain.
    fn fused_qk_norm_rope_with_offsets(
        &self,
        q: &MxArray,
        k: &MxArray,
        offsets: &MxArray,
    ) -> Option<(MxArray, MxArray)> {
        if (!crate::accelerator::metal_ops_available() && !crate::accelerator::cuda_ops_available())
            || self.rope.traditional
        {
            return None;
        }
        let (q_norm, k_norm) = self.q_norm.as_ref().zip(self.k_norm.as_ref())?;
        if q_norm.eps_f32() != k_norm.eps_f32() {
            return None;
        }
        crate::kernels::attention::qk_norm_rope_offsets(
            q,
            k,
            q_norm.weight(),
            k_norm.weight(),
            offsets,
            q_norm.eps_f32(),
            self.rope.base,
            self.rope.scale,
            self.rope.dims,
        )
        .ok()
        .flatten()
    }

    fn fused_qk_norm_rope(
        &self,
        q: &MxArray,
        k: &MxArray,
        position: i32,
    ) -> Option<(MxArray, MxArray)> {
        let batch = q.shape_at(0).ok()?;
        let offsets = MxArray::from_int32(&vec![position; batch as usize], &[batch]).ok()?;
        self.fused_qk_norm_rope_with_offsets(q, k, &offsets)
    }

    #[cfg(test)]
    pub fn forward(&self, x: &MxArray, state: &mut AttentionState) -> Result<MxArray> {
        let out = self.forward_residual(x, None, state, None, None)?;
        out.stream.add(&out.delta)
    }

    /// One layer on a residual stream. `pending` is the previous layer's
    /// unapplied delta: adding it here lets norm1 fuse the add.
    fn forward_residual(
        &self,
        x: &MxArray,
        pending: Option<&MxArray>,
        state: &mut AttentionState,
        shared_offsets: Option<(usize, &MxArray)>,
        shared_window_mask: Option<(usize, i64, &MxArray)>,
    ) -> Result<Residual> {
        let c = &self.config;
        let shape = x.shape()?;
        let (b, n) = (shape[0], shape[1]);
        let (x, h) = match pending {
            Some(delta) => self.norm1.forward_residual(x, delta)?,
            None => (x.clone(), self.norm1.forward(x)?),
        };
        let x = &x;
        let (q, k, v) = match &self.qkv {
            Some(qkv) => {
                let q_width = c.num_attention_heads * c.head_dim;
                let kv_width = c.num_key_value_heads * c.head_dim;
                let joined = qkv.forward(&h)?;
                (
                    joined.slice_axis(2, 0, q_width)?,
                    joined.slice_axis(2, q_width, q_width + kv_width)?,
                    joined.slice_axis(2, q_width + kv_width, q_width + 2 * kv_width)?,
                )
            }
            None => (
                self.q.forward(&h)?,
                self.k.forward(&h)?,
                self.v.forward(&h)?,
            ),
        };
        let q = q.reshape(&[b, n, c.num_attention_heads, c.head_dim])?;
        let k = k.reshape(&[b, n, c.num_key_value_heads, c.head_dim])?;
        let v = v
            .reshape(&[b, n, c.num_key_value_heads, c.head_dim])?
            .transpose(Some(&[0, 2, 1, 3]))?;
        // TTS uses identical temporal/height/width positions; interleaved MRoPE
        // therefore equals ordinary nontraditional RoPE for the three identical position axes.
        let fused_qk = match shared_offsets {
            Some((pos, offsets)) if pos == state.position => {
                self.fused_qk_norm_rope_with_offsets(&q, &k, offsets)
            }
            _ => self.fused_qk_norm_rope(&q, &k, state.position as i32),
        };
        let (q, k) = match fused_qk {
            Some(qk) => {
                // Output cannot distinguish the branches (bit-identical), so
                // tests count engagements instead.
                #[cfg(test)]
                tests::FUSED_QK_NORM_ROPE_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                qk
            }
            None => {
                let q = match &self.q_norm {
                    Some(norm) => norm.forward(&q)?,
                    None => q,
                };
                let k = match &self.k_norm {
                    Some(norm) => norm.forward(&k)?,
                    None => k,
                };
                (
                    self.rope.forward(
                        &q.transpose(Some(&[0, 2, 1, 3]))?,
                        Some(state.position as i32),
                    )?,
                    self.rope.forward(
                        &k.transpose(Some(&[0, 2, 1, 3]))?,
                        Some(state.position as i32),
                    )?,
                )
            }
        };
        let previous = state.kv.get_offset() as i64;
        // One KvStoreRows dispatch instead of two slice_assigns; bytes are
        // identical to update_and_fetch, which is also the fallback when the
        // fused store declines (no Metal). Batching across layers is not
        // possible: layer i's rows are produced by layer i-1's output.
        state
            .kv
            .store_block(&KvBlock::Bf16 { keys: k, values: v })?;
        let offset = i64::from(state.kv.get_offset());
        let key_start = self.attention_window.map_or(0, |window| {
            (previous - window.saturating_sub(1) as i64).max(0)
        });
        let visible_prev = previous - key_start;
        let k = state
            .kv
            .keys_ref()
            .ok_or_else(|| Error::from_reason("TTS KV keys missing after store"))?
            .slice_axis(2, key_start, offset)?;
        let v = state
            .kv
            .values_ref()
            .ok_or_else(|| Error::from_reason("TTS KV values missing after store"))?
            .slice_axis(2, key_start, offset)?;
        let total = visible_prev + n;
        let scale = (c.head_dim as f64).powf(-0.5);
        let h = if let Some(window) = self.attention_window {
            if total <= window as i64 {
                // Every cached row is within the sliding window: skip host mask
                // allocation and use maskless / causal fast SDPA.
                if n > 1 {
                    scaled_dot_product_attention_causal(&q, &k, &v, scale)?
                } else {
                    scaled_dot_product_attention(&q, &k, &v, scale, None)?
                }
            } else if let Some((mask_window, mask_prev, mask)) = shared_window_mask
                && mask_window == window
                && mask_prev == visible_prev
            {
                scaled_dot_product_attention(&q, &k, &v, scale, Some(mask))?
            } else {
                let mask = build_sliding_window_mask(n, visible_prev, window, x.dtype()?)?;
                scaled_dot_product_attention(&q, &k, &v, scale, Some(&mask))?
            }
        } else if n > 1 {
            // Purely causal prefill: the fused causal kernel aligns the last
            // n query rows with the kv tail, matching `previous + row` offsets.
            scaled_dot_product_attention_causal(&q, &k, &v, scale)?
        } else {
            scaled_dot_product_attention(&q, &k, &v, scale, None)?
        }
        .transpose(Some(&[0, 2, 1, 3]))?
        .reshape(&[b, n, c.num_attention_heads * c.head_dim])?;
        let mut h = self.o.forward(&h)?;
        if let Some(scale) = &self.attn_scale {
            h = h.mul(scale)?;
        }
        let (x, h) = self.norm2.forward_residual(x, &h)?;
        let h = match (&self.gate, &self.gate_up) {
            (Some(_), Some(gate_up)) => {
                let joined = gate_up.forward(&h)?;
                let width = c.intermediate_size;
                Activations::swiglu_compiled(
                    &joined.slice_axis(2, 0, width)?,
                    &joined.slice_axis(2, width, 2 * width)?,
                )?
            }
            (Some(gate), None) => {
                Activations::swiglu_compiled(&gate.forward(&h)?, &self.up.forward(&h)?)?
            }
            // Mimi's hidden_act="gelu" uses erf GELU (Transformers 4.57.3),
            // unlike the tanh approximation used by some other model families.
            (None, _) => Activations::gelu_exact(&self.up.forward(&h)?)?,
        };
        let mut h = self.down.forward(&h)?;
        if let Some(scale) = &self.mlp_scale {
            h = h.mul(scale)?;
        }
        state.position += n as usize;
        if let Some(window) = self.attention_window {
            // Retain only the active window immediately on single-frame steps
            // (including `CodecDecoder::prepare_prefix`, which expects `compact()`
            // to leave `window - 1` rows); on multi-frame streaming chunks,
            // amortize the buffer reallocation + copy across 128 frames while
            // slicing `k`/`v` to `[key_start..offset]` above.
            const SLIDING_TRIM_SLACK: usize = 128;
            if n == 1 || state.kv.get_offset() as usize >= window.saturating_add(SLIDING_TRIM_SLACK)
            {
                state.kv.retain_recent(window.saturating_sub(1))?;
            }
        }
        Ok(Residual {
            stream: x,
            delta: h,
        })
    }
}

fn build_sliding_window_mask(
    n: i64,
    previous: i64,
    window: usize,
    dtype: DType,
) -> Result<MxArray> {
    let total = previous + n;
    let mut data = vec![0f32; (n * total) as usize];
    for row in 0..n {
        for col in 0..total {
            if col > previous + row || col + window as i64 <= previous + row {
                data[(row * total + col) as usize] = f32::NEG_INFINITY;
            }
        }
    }
    let mask = MxArray::from_float32(&data, &[n, total])?;
    if dtype == DType::Float32 {
        Ok(mask)
    } else {
        mask.astype(dtype)
    }
}

/// Stack dense, bias-free projections along their output axis without forcing
/// an immediate GPU eval; callers batch derived tensors via `collect_derived`.
/// Quantized or biased projections keep their separate GEMVs (`None`).
fn stack_dense_linears(parts: &[&FastLinear]) -> Result<Option<FastLinear>> {
    if parts
        .iter()
        .any(|linear| linear.is_quantized() || linear.get_bias().is_some())
    {
        return Ok(None);
    }
    let weights: Vec<MxArray> = parts.iter().map(|linear| linear.get_weight()).collect();
    let stacked = MxArray::concatenate_many(weights.iter().collect(), Some(0))?;
    Ok(Some(FastLinear::from_linear(Linear::from_weights(
        &stacked, None,
    )?)?))
}

pub struct Decoder {
    layers: Vec<DecoderLayer>,
    num_layers: usize,
    norm: Option<RMSNorm>,
    fused_plan: Option<TalkerFusedPlan>,
    pub dtype: DType,
}
impl Decoder {
    #[cfg(test)]
    pub fn load(
        w: &Weights,
        prefix: &str,
        c: &TransformerConfig,
        qk: bool,
        scales: bool,
    ) -> Result<Self> {
        let decoder = Self::load_deferred(w, prefix, c, qk, scales, true)?;
        let mut derived = Vec::new();
        decoder.collect_derived(&mut derived);
        super::weights::eval_chunks(&derived)?;
        Ok(decoder)
    }

    pub(super) fn load_deferred(
        w: &Weights,
        prefix: &str,
        c: &TransformerConfig,
        qk: bool,
        scales: bool,
        stack_weights: bool,
    ) -> Result<Self> {
        let layers: Vec<DecoderLayer> = (0..c.num_hidden_layers)
            .map(|i| {
                DecoderLayer::load_deferred(
                    w,
                    &format!("{prefix}.layers.{i}"),
                    c,
                    qk,
                    scales,
                    stack_weights,
                )
            })
            .collect::<Result<_>>()?;
        let num_layers = layers.len();
        let norm = w.rms(&format!("{prefix}.norm"), c.rms_norm_eps)?;
        let dtype = norm.get_weight().dtype()?;
        Ok(Self {
            layers,
            num_layers,
            norm: Some(norm),
            fused_plan: None,
            dtype,
        })
    }

    /// Validate Talker transformer and `codec_head` metadata/shapes/quantization
    /// without creating a fused plan or triggering any GPU eval.
    pub(super) fn validate_talker_weights(
        w: &Weights,
        prefix: &str,
        head_prefix: &str,
        c: &TransformerConfig,
    ) -> Result<()> {
        c.validate()?;
        for i in 0..c.num_hidden_layers {
            DecoderLayer::validate_weights(w, &format!("{prefix}.layers.{i}"), c, true, false)?;
        }
        w.expect_shape(&format!("{prefix}.norm.weight"), &[c.hidden_size])?;
        let head_w = w.get(&format!("{head_prefix}.weight"))?;
        let head_shape = head_w.shape()?;
        if head_shape.len() != 2 {
            return Err(Error::from_reason(format!(
                "TTS linear {head_prefix}.weight must be 2D, got {:?}",
                head_shape.as_ref()
            )));
        }
        w.expect_linear(head_prefix, head_shape[0], c.hidden_size)?;
        Ok(())
    }

    /// Build Talker after [`Self::validate_talker_weights`] has already passed.
    pub(super) fn build_talker_validated(
        w: &Weights,
        prefix: &str,
        head_prefix: &str,
        c: &TransformerConfig,
    ) -> Result<Self> {
        if let Some(plan) = TalkerFusedPlan::create(w, prefix, head_prefix, c, true)? {
            let dtype = plan.dtype;
            return Ok(Self {
                layers: Vec::new(),
                num_layers: c.num_hidden_layers,
                norm: None,
                fused_plan: Some(plan),
                dtype,
            });
        }
        Self::load_deferred(w, prefix, c, true, false, true)
    }

    /// Load Talker with a fused C++ plan (including `codec_head`), validating
    /// every layer up front and avoiding eager `DecoderLayer` retention when
    /// the fused plan succeeds so original separate Q/K/V/Gate/Up weights are
    /// freed once `Weights` drops.
    #[cfg(test)]
    pub(super) fn load_talker_deferred(
        w: &Weights,
        prefix: &str,
        head_prefix: &str,
        c: &TransformerConfig,
    ) -> Result<Self> {
        Self::validate_talker_weights(w, prefix, head_prefix, c)?;
        Self::build_talker_validated(w, prefix, head_prefix, c)
    }

    pub fn load_encoder_deferred(w: &Weights, prefix: &str, c: &TransformerConfig) -> Result<Self> {
        c.validate()?;
        if c.hidden_act != "gelu" {
            return Err(Error::from_reason("Unsupported TTS encoder activation"));
        }
        let layers = (0..c.num_hidden_layers)
            .map(|i| {
                let p = format!("{prefix}.layers.{i}");
                let a = format!("{p}.self_attn");
                Ok(DecoderLayer {
                    q: FastLinear::from_linear(w.linear(&format!("{a}.q_proj"))?)?,
                    k: FastLinear::from_linear(w.linear(&format!("{a}.k_proj"))?)?,
                    v: FastLinear::from_linear(w.linear(&format!("{a}.v_proj"))?)?,
                    o: FastLinear::from_linear(w.linear(&format!("{a}.o_proj"))?)?,
                    q_norm: None,
                    k_norm: None,
                    norm1: Norm::Layer(w.norm(&format!("{p}.input_layernorm"), c.rms_norm_eps)?),
                    norm2: Norm::Layer(
                        w.norm(&format!("{p}.post_attention_layernorm"), c.rms_norm_eps)?,
                    ),
                    gate: None,
                    up: FastLinear::from_linear(w.linear(&format!("{p}.mlp.fc1"))?)?,
                    down: FastLinear::from_linear(w.linear(&format!("{p}.mlp.fc2"))?)?,
                    qkv: None,
                    gate_up: None,
                    attn_scale: Some(w.get(&format!("{p}.self_attn_layer_scale.scale"))?),
                    mlp_scale: Some(w.get(&format!("{p}.mlp_layer_scale.scale"))?),
                    config: c.clone(),
                    // Match Qwen's offline encoder and transformers 4.57.3
                    // Mimi SDPA/eager: its explicit causal mask does not apply
                    // config.sliding_window (unlike its FlashAttention path).
                    attention_window: None,
                    rope: RoPE::new(c.head_dim as i32, Some(false), Some(c.rope_theta), None),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let num_layers = layers.len();
        Ok(Self {
            layers,
            num_layers,
            norm: None,
            fused_plan: None,
            dtype: w
                .get(&format!("{prefix}.layers.0.self_attn.q_proj.weight"))?
                .dtype()?,
        })
    }

    pub(super) fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        if self.fused_plan.is_some() {
            // The fused plan owns and evaluates its own stacked weights; avoid
            // materializing unused Rust-side fallback transposes.
            return;
        }
        for layer in &self.layers {
            layer.collect_derived(out);
        }
    }

    pub(super) fn has_fused_plan(&self) -> bool {
        self.fused_plan.is_some()
    }

    #[cfg(test)]
    pub(super) fn eager_layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Resident bytes of derived stacked projections (`qkv`, `gate_up`) kept
    /// alongside the original per-projection weights on the eager path. Fused
    /// plans hold no eager layers and replace original Q/K/V/Gate/Up weights 1:1.
    pub(super) fn extra_weight_bytes(&self) -> Result<u64> {
        if self.fused_plan.is_some() {
            return Ok(0);
        }
        let mut total = 0u64;
        for layer in &self.layers {
            for stacked in [&layer.qkv, &layer.gate_up].into_iter().flatten() {
                let w = stacked.get_weight();
                total += w.size()? * w.dtype()?.byte_size() as u64;
            }
        }
        Ok(total)
    }

    pub fn state(&self) -> Vec<AttentionState> {
        (0..self.num_layers)
            .map(|_| AttentionState::default())
            .collect()
    }

    /// Prefill only the KV caches (used by `PrefixCache::prepare`), avoiding
    /// unnecessary `lm_head` projection and allowing MLX to skip unused final
    /// norm / last-layer MLP work when only KV arrays are evaluated.
    pub(super) fn prefill_kv(&self, input: &MxArray, states: &mut [AttentionState]) -> Result<()> {
        if let Some(plan) = &self.fused_plan {
            let _ = plan.step(input, states, true, false, false)?;
            return Ok(());
        }
        let _ = self.forward_layers(input, states)?;
        Ok(())
    }

    /// Forward Talker + `codec_head` in one C++ call via `TalkerFusedPlan` when
    /// available, returning `(hidden [B, 1, H], logits [B, 1, V])` when
    /// `last_token_only` is true.
    pub(super) fn forward_step_with_logits(
        &self,
        input: &MxArray,
        states: &mut [AttentionState],
        head: Option<&Linear>,
        last_token_only: bool,
    ) -> Result<(MxArray, MxArray)> {
        if let Some(plan) = &self.fused_plan {
            let (hidden, logits) = plan.step(input, states, last_token_only, true, true)?;
            let hidden =
                hidden.ok_or_else(|| Error::from_reason("Talker fused plan returned no hidden"))?;
            let logits =
                logits.ok_or_else(|| Error::from_reason("Talker fused plan returned no logits"))?;
            return Ok((hidden, logits));
        }
        let head = head.ok_or_else(|| {
            Error::from_reason("Talker eager forward_step_with_logits requires codec_head")
        })?;
        let mut hidden = self.forward_layers(input, states)?;
        if last_token_only {
            let n = hidden.shape_at(1)?;
            if n > 1 {
                hidden = hidden.slice_axis(1, n - 1, n)?;
            }
        }
        let logits = head.forward(&hidden)?;
        Ok((hidden, logits))
    }

    pub fn forward(&self, input: &MxArray, states: &mut [AttentionState]) -> Result<MxArray> {
        if let Some(plan) = &self.fused_plan {
            let (hidden, _) = plan.step(input, states, false, true, false)?;
            return hidden
                .ok_or_else(|| Error::from_reason("Talker fused plan returned no hidden"));
        }
        self.forward_layers(input, states)
    }

    fn forward_layers(&self, input: &MxArray, states: &mut [AttentionState]) -> Result<MxArray> {
        let mut x = if input.dtype()? == self.dtype {
            input.clone()
        } else {
            input.astype(self.dtype)?
        };
        let shape = x.shape()?;
        let (batch, n) = (shape[0], shape[1]);
        let shared_offsets = states
            .first()
            .map(|first| {
                Ok::<_, Error>((
                    first.position,
                    MxArray::from_int32(&vec![first.position as i32; batch as usize], &[batch])?,
                ))
            })
            .transpose()?;
        let shared_window_mask = if let (Some(first_layer), Some(first_state)) =
            (self.layers.first(), states.first())
            && let Some(window) = first_layer.attention_window
        {
            let prev = first_state.kv.get_offset() as i64;
            let visible_prev = prev.min(window.saturating_sub(1) as i64);
            if visible_prev + n > window as i64 {
                Some((
                    window,
                    visible_prev,
                    build_sliding_window_mask(n, visible_prev, window, self.dtype)?,
                ))
            } else {
                None
            }
        } else {
            None
        };
        let mut pending: Option<MxArray> = None;
        for (layer, state) in self.layers.iter().zip(states) {
            let out = layer.forward_residual(
                &x,
                pending.as_ref(),
                state,
                shared_offsets.as_ref().map(|(pos, arr)| (*pos, arr)),
                shared_window_mask
                    .as_ref()
                    .map(|(w, prev, arr)| (*w, *prev, arr)),
            )?;
            x = out.stream;
            pending = Some(out.delta);
        }
        match (&self.norm, pending) {
            (Some(norm), Some(delta)) => {
                if let Some((_, normed)) = norm.forward_residual_add(&x, &delta) {
                    return Ok(normed);
                }
                norm.forward(&x.add(&delta)?)
            }
            (Some(norm), None) => norm.forward(&x),
            (None, Some(delta)) => x.add(&delta),
            (None, None) => Ok(x),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Engagements of the fused q/k norm+rope branch in `forward`; the two
    /// paths produce identical bytes, so only a counter can observe which ran.
    pub(super) static FUSED_QK_NORM_ROPE_CALLS: AtomicUsize = AtomicUsize::new(0);

    #[test]
    fn qwen3_tts_encoder_mlp_matches_exact_gelu() {
        let mut config: TransformerConfig = serde_json::from_value(
            serde_json::from_str::<serde_json::Value>(include_str!("fixtures/codec.json")).unwrap()
                ["encoder_config"]
                .clone(),
        )
        .unwrap();
        config.hidden_size = 2;
        config.intermediate_size = 2;
        config.num_attention_heads = 1;
        config.num_key_value_heads = 1;
        config.head_dim = 2;
        let zeros = MxArray::from_float32(&[0.; 4], &[2, 2]).unwrap();
        let identity = MxArray::from_float32(&[1., 0., 0., 1.], &[2, 2]).unwrap();
        let linear = |weight: &MxArray| {
            FastLinear::from_linear(Linear::from_weights(weight, None).unwrap()).unwrap()
        };
        let layer = DecoderLayer {
            q: linear(&zeros),
            k: linear(&zeros),
            v: linear(&zeros),
            o: linear(&zeros),
            q_norm: None,
            k_norm: None,
            norm1: Norm::Layer(LayerNorm::new(2, Some(1e-6)).unwrap()),
            norm2: Norm::Layer(LayerNorm::new(2, Some(1e-6)).unwrap()),
            gate: None,
            up: linear(&identity),
            down: linear(&identity),
            qkv: None,
            gate_up: None,
            attn_scale: None,
            mlp_scale: None,
            config,
            attention_window: None,
            rope: RoPE::new(2, Some(false), Some(10000.), None),
        };
        let input = MxArray::from_float32(&[-1., 1.], &[1, 1, 2]).unwrap();
        let output = layer
            .forward(&input, &mut AttentionState::default())
            .unwrap()
            .to_float32()
            .unwrap();
        // x + GELU(LayerNorm(x)); scalar erf reference with eps=1e-6.
        // The tanh approximation differs by ~1.53e-4 at both positions.
        for (actual, expected) in output.iter().zip([-1.158655295589131, 1.8413442044112442]) {
            assert!((f64::from(*actual) - expected).abs() < 2e-6);
        }
    }

    fn tiny_config(head_dim: i64) -> TransformerConfig {
        TransformerConfig {
            hidden_size: head_dim,
            intermediate_size: head_dim,
            num_hidden_layers: 1,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim,
            hidden_act: "silu".to_string(),
            rms_norm_eps: 1e-6,
            rope_theta: 1e6,
            max_position_embeddings: 32768,
            attention_bias: false,
            sliding_window: None,
        }
    }

    /// Layer whose attention path is exercised directly; the projection
    /// linears are placeholders never invoked by the fused helper.
    fn qk_norm_layer(c: &TransformerConfig) -> Result<DecoderLayer> {
        let zeros = MxArray::from_float32(&[0.; 4], &[2, 2])?;
        let linear = |weight: &MxArray| {
            FastLinear::from_linear(Linear::from_weights(weight, None).unwrap()).unwrap()
        };
        Ok(DecoderLayer {
            q: linear(&zeros),
            k: linear(&zeros),
            v: linear(&zeros),
            o: linear(&zeros),
            q_norm: Some(RMSNorm::new(c.head_dim as u32, Some(c.rms_norm_eps))?),
            k_norm: Some(RMSNorm::new(c.head_dim as u32, Some(c.rms_norm_eps))?),
            norm1: Norm::Rms(RMSNorm::new(c.hidden_size as u32, Some(c.rms_norm_eps))?),
            norm2: Norm::Rms(RMSNorm::new(c.hidden_size as u32, Some(c.rms_norm_eps))?),
            gate: None,
            up: linear(&zeros),
            down: linear(&zeros),
            qkv: None,
            gate_up: None,
            attn_scale: None,
            mlp_scale: None,
            config: c.clone(),
            attention_window: None,
            rope: RoPE::new(c.head_dim as i32, Some(false), Some(c.rope_theta), None),
        })
    }

    /// The fused `mlx_qk_norm_rope` dispatch must equal the op chain
    /// `rms_norm -> transpose -> rope(offset)` bit-for-bit; `forward` falls
    /// back to the chain silently on any divergence-prone contract miss, so a
    /// mismatch here would ship unnoticed. Talker/predictor geometry
    /// (16 q / 8 kv heads, D=128, theta=1e6) at prefill and decode lengths.
    #[test]
    fn qk_norm_rope_fused_matches_op_chain() -> Result<()> {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return Ok(());
        }
        let c = tiny_config(128);
        let mut layer = qk_norm_layer(&c)?;
        layer
            .q_norm
            .as_mut()
            .unwrap()
            .set_weight(&MxArray::random_normal(
                &[c.head_dim],
                1.0,
                0.25,
                Some(DType::BFloat16),
            )?)?;
        layer
            .k_norm
            .as_mut()
            .unwrap()
            .set_weight(&MxArray::random_normal(
                &[c.head_dim],
                1.0,
                0.25,
                Some(DType::BFloat16),
            )?)?;
        for t in [1i64, 2, 4, 7] {
            for position in [0i32, 1, 7, 513, 32_480] {
                let q = MxArray::random_normal(
                    &[1, t, c.num_attention_heads, c.head_dim],
                    0.0,
                    1.0,
                    Some(DType::BFloat16),
                )?;
                let k = MxArray::random_normal(
                    &[1, t, c.num_key_value_heads, c.head_dim],
                    0.0,
                    1.0,
                    Some(DType::BFloat16),
                )?;
                let (fq, fk) = layer
                    .fused_qk_norm_rope(&q, &k, position)
                    .expect("fused qk norm+rope must take this contract");
                let rq = layer.rope.forward(
                    &layer
                        .q_norm
                        .as_ref()
                        .unwrap()
                        .forward(&q)?
                        .transpose(Some(&[0, 2, 1, 3]))?,
                    Some(position),
                )?;
                let rk = layer.rope.forward(
                    &layer
                        .k_norm
                        .as_ref()
                        .unwrap()
                        .forward(&k)?
                        .transpose(Some(&[0, 2, 1, 3]))?,
                    Some(position),
                )?;
                for (name, fused, reference) in [("q", &fq, &rq), ("k", &fk, &rk)] {
                    assert_eq!(fused.dtype()?, DType::BFloat16);
                    assert_eq!(fused.shape()?.as_ref(), reference.shape()?.as_ref());
                    let a = fused.astype(DType::Float32)?.to_float32()?;
                    let b = reference.astype(DType::Float32)?.to_float32()?;
                    let mismatches = a
                        .as_ref()
                        .iter()
                        .zip(b.as_ref().iter())
                        .filter(|(x, y)| x.to_bits() != y.to_bits())
                        .count();
                    assert_eq!(
                        mismatches,
                        0,
                        "{name}: t={t} position={position}: {mismatches} of {} elements differ",
                        a.len()
                    );
                }
            }
        }
        Ok(())
    }

    /// The fused branch is selected by `forward`, not just by the helper:
    /// a gate regression (Metal probe, rope flag, eps mismatch) that silently
    /// restores the op chain must fail this test even though outputs stay
    /// bit-identical. Talker geometry (16 q / 8 kv heads, D=128).
    #[test]
    #[cfg(target_os = "macos")]
    fn forward_engages_fused_qk_norm_rope_at_model_geometry() -> Result<()> {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return Ok(());
        }
        let c = tiny_config(128);
        let mut layer = qk_norm_layer(&c)?;
        let rand =
            |shape: &[i64]| MxArray::random_normal(shape, 0.0, 1.0, Some(DType::BFloat16)).unwrap();
        layer.q = FastLinear::from_linear(Linear::from_weights(
            &rand(&[c.num_attention_heads * c.head_dim, c.hidden_size]),
            None,
        )?)?;
        layer.k = FastLinear::from_linear(Linear::from_weights(
            &rand(&[c.num_key_value_heads * c.head_dim, c.hidden_size]),
            None,
        )?)?;
        layer.v = FastLinear::from_linear(Linear::from_weights(
            &rand(&[c.num_key_value_heads * c.head_dim, c.hidden_size]),
            None,
        )?)?;
        layer.o = FastLinear::from_linear(Linear::from_weights(
            &rand(&[c.hidden_size, c.num_attention_heads * c.head_dim]),
            None,
        )?)?;
        layer.up = FastLinear::from_linear(Linear::from_weights(
            &rand(&[c.intermediate_size, c.hidden_size]),
            None,
        )?)?;
        layer.down = FastLinear::from_linear(Linear::from_weights(
            &rand(&[c.hidden_size, c.intermediate_size]),
            None,
        )?)?;
        let before = FUSED_QK_NORM_ROPE_CALLS.load(Ordering::Relaxed);
        let mut state = AttentionState::default();
        layer.forward(&rand(&[1, 7, c.hidden_size]), &mut state)?; // prefill
        layer.forward(&rand(&[1, 1, c.hidden_size]), &mut state)?; // decode row
        assert_eq!(
            FUSED_QK_NORM_ROPE_CALLS.load(Ordering::Relaxed) - before,
            2,
            "forward must take the fused qk norm+rope branch for this contract"
        );
        Ok(())
    }

    /// The causal SDPA fast path must reproduce the explicit `[n, total]`
    /// causal mask `forward` used to build for every prefill, including the
    /// kv-longer-than-q continuation shape (codec/text prefix resident in
    /// cache). Covers both production geometries: talker/predictor at D=128
    /// and the codec encoder at D=64. The masked and causal calls dispatch
    /// different kernel families, so bf16 outputs may differ by rounding;
    /// compare in f32 against a bf16-scaled bound (one ulp near |x|=4 is
    /// 0.03125) instead of an absolute f32 epsilon a single ulp exceeds.
    #[test]
    #[cfg(target_os = "macos")]
    fn causal_sdpa_matches_explicit_mask() -> Result<()> {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return Ok(());
        }
        for (hq, hk, d) in [(16i64, 8i64, 128i64), (8, 8, 64)] {
            let scale = (d as f64).powf(-0.5);
            for (previous, n) in [(0i64, 7), (33, 5)] {
                let total = previous + n;
                let q = MxArray::random_normal(&[1, hq, n, d], 0.0, 1.0, Some(DType::BFloat16))?;
                let k =
                    MxArray::random_normal(&[1, hk, total, d], 0.0, 1.0, Some(DType::BFloat16))?;
                let v =
                    MxArray::random_normal(&[1, hk, total, d], 0.0, 1.0, Some(DType::BFloat16))?;
                let mut data = vec![0f32; (n * total) as usize];
                for row in 0..n {
                    for col in 0..total {
                        if col > previous + row {
                            data[(row * total + col) as usize] = f32::NEG_INFINITY;
                        }
                    }
                }
                let mask = MxArray::from_float32(&data, &[n, total])?.astype(DType::BFloat16)?;
                let masked =
                    scaled_dot_product_attention(&q, &k, &v, scale, Some(&mask))?.to_float32()?;
                let causal =
                    scaled_dot_product_attention_causal(&q, &k, &v, scale)?.to_float32()?;
                let worst = masked
                    .as_ref()
                    .iter()
                    .zip(causal.as_ref().iter())
                    .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
                    .fold(0f32, f32::max);
                assert!(
                    worst <= 0.03125,
                    "hq={hq} d={d} previous={previous} n={n}: causal SDPA diverges from explicit mask by {worst}"
                );
            }
        }
        Ok(())
    }

    fn bits_equal(a: &MxArray, b: &MxArray) -> Result<bool> {
        if a.shape()?.as_ref() != b.shape()?.as_ref() {
            return Ok(false);
        }
        let a = a.astype(DType::Float32)?.to_float32()?;
        let b = b.astype(DType::Float32)?.to_float32()?;
        Ok(a.as_ref()
            .iter()
            .zip(b.as_ref().iter())
            .all(|(x, y)| x.to_bits() == y.to_bits()))
    }

    /// `store_block` replaced `update_and_fetch` at the layer's KV append;
    /// both are documented byte-identical and this replays the TTS decode
    /// shapes through both caches: 1-row talker appends, the predictor's
    /// `reset_keep_capacity` refill cycle, and the codec's `retain_recent`
    /// trim (the [B,T,H,D]-transposed `v` view matches the forward's). The
    /// `kv_store_rows` dispatch count additionally proves the fused store
    /// engaged for these geometries — on a contract miss `store_block` falls
    /// back to the same `update_and_fetch` it is compared against, which
    /// would otherwise pass green while shipping the port as dead code.
    #[test]
    #[cfg(target_os = "macos")]
    fn kv_store_block_decode_matches_slice_update() -> Result<()> {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return Ok(());
        }
        fn block(b: i64, h: i64, d: i64, t: i64) -> Result<(MxArray, MxArray)> {
            let keys = MxArray::random_normal(&[b, h, t, d], 0.0, 1.0, Some(DType::BFloat16))?;
            let values = MxArray::random_normal(&[b, t, h, d], 0.0, 1.0, Some(DType::BFloat16))?
                .transpose(Some(&[0, 2, 1, 3]))?;
            Ok((keys, values))
        }
        fn append(sliced: &mut KVCache, stored: &mut KVCache, t: i64) -> Result<()> {
            let (keys, values) = block(1, 8, 128, t)?;
            sliced.update_and_fetch(&keys, &values)?;
            stored.store_block(&KvBlock::Bf16 { keys, values })?;
            Ok(())
        }
        let mut sliced = KVCache::new();
        let mut stored = KVCache::new();
        unsafe { mlx_sys::mlx_test_kquant_counting(true) };
        append(&mut sliced, &mut stored, 4)?; // prefill
        for _ in 0..3 {
            append(&mut sliced, &mut stored, 1)?; // talker/codec decode rows
        }
        // Predictor: same cache rewritten from offset 0 each frame.
        sliced.reset_keep_capacity();
        stored.reset_keep_capacity();
        for _ in 0..2 {
            append(&mut sliced, &mut stored, 15)?;
            sliced.reset_keep_capacity();
            stored.reset_keep_capacity();
        }
        // Codec: rows beyond the window are dropped between appends.
        for _ in 0..3 {
            append(&mut sliced, &mut stored, 1)?;
            sliced.retain_recent(6)?;
            stored.retain_recent(6)?;
        }
        // Store evaluations are lazy; eval both buffers before counting.
        let keys = stored.keys_ref().unwrap().clone();
        let values = stored.values_ref().unwrap().clone();
        MxArray::eval_arrays(&[&keys, &values])?;
        let stores = unsafe { mlx_sys::mlx_test_kquant_family_count(c"kv_store_rows".as_ptr()) };
        unsafe { mlx_sys::mlx_test_kquant_counting(false) };
        assert_eq!(stores, 9, "every append must dispatch one KvStoreRows");
        assert_eq!(sliced.get_offset(), stored.get_offset());
        assert_eq!(sliced.capacity()?, stored.capacity()?);
        for (name, a, b) in [
            ("keys", sliced.keys_ref(), stored.keys_ref()),
            ("values", sliced.values_ref(), stored.values_ref()),
        ] {
            match (a, b) {
                (Some(a), Some(b)) => assert!(bits_equal(a, b)?, "{name} buffers differ"),
                _ => panic!("{name} buffer presence differs"),
            }
        }
        Ok(())
    }

    /// `generate` reserves the talker KV bound before the loop; reservation
    /// changes only spare capacity, so a reserved cache must produce
    /// bit-identical layer outputs whether primed empty or live.
    #[test]
    fn reserve_does_not_change_talker_decode() -> Result<()> {
        let mut c = tiny_config(4);
        c.hidden_size = 16;
        c.intermediate_size = 16;
        c.num_attention_heads = 2;
        c.num_key_value_heads = 2;
        let rand =
            |shape: &[i64]| MxArray::random_normal(shape, 0.0, 1.0, Some(DType::Float32)).unwrap();
        let fl = |shape: &[i64]| {
            FastLinear::from_linear(Linear::from_weights(&rand(shape), None).unwrap()).unwrap()
        };
        let layer = DecoderLayer {
            q: fl(&[8, 16]),
            k: fl(&[8, 16]),
            v: fl(&[8, 16]),
            o: fl(&[16, 8]),
            q_norm: Some(RMSNorm::new(4, Some(1e-6))?),
            k_norm: Some(RMSNorm::new(4, Some(1e-6))?),
            norm1: Norm::Rms(RMSNorm::new(16, Some(1e-6))?),
            norm2: Norm::Rms(RMSNorm::new(16, Some(1e-6))?),
            gate: Some(fl(&[16, 16])),
            up: fl(&[16, 16]),
            down: fl(&[16, 16]),
            qkv: None,
            gate_up: None,
            attn_scale: None,
            mlp_scale: None,
            config: c,
            attention_window: None,
            rope: RoPE::new(4, Some(false), Some(1e6), None),
        };
        let prompt = rand(&[1, 5, 16]);
        let steps: Vec<MxArray> = (0..8).map(|_| rand(&[1, 1, 16])).collect();
        let bound = 5 + steps.len() as i64;

        let mut plain = AttentionState::default();
        // Small growth step so reserving past the first allocation exercises
        // the live-buffer grow, the path a prefix-cache hit takes.
        let mut reserved_empty = AttentionState {
            kv: KVCache::with_growth_step(4)?,
            position: 0,
        };
        reserved_empty.kv.reserve(bound)?;
        let mut reserved_live = AttentionState {
            kv: KVCache::with_growth_step(4)?,
            position: 0,
        };

        let reference = layer.forward(&prompt, &mut plain)?;
        assert!(bits_equal(
            &layer.forward(&prompt, &mut reserved_empty)?,
            &reference
        )?);
        assert!(bits_equal(
            &layer.forward(&prompt, &mut reserved_live)?,
            &reference
        )?);
        reserved_live.kv.reserve(bound)?;
        assert!(reserved_empty.kv.capacity()? >= bound);
        assert!(reserved_live.kv.capacity()? >= bound);

        for (i, step) in steps.iter().enumerate() {
            let expected = layer.forward(step, &mut plain)?;
            for (name, state) in [("empty", &mut reserved_empty), ("live", &mut reserved_live)] {
                let actual = layer.forward(step, state)?;
                assert!(bits_equal(&actual, &expected)?, "{name} step {i}");
                assert_eq!(
                    state.kv.get_offset(),
                    plain.kv.get_offset(),
                    "{name} step {i}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn talker_fused_plan_matches_decoder_forward_and_head() -> Result<()> {
        use std::collections::HashMap;
        let c = TransformerConfig {
            hidden_size: 128,
            intermediate_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 32,
            hidden_act: "silu".to_string(),
            rms_norm_eps: 1e-6,
            rope_theta: 1e6,
            max_position_embeddings: 256,
            attention_bias: false,
            sliding_window: None,
        };
        let vocab = 64i64;
        let make_bf16 = |shape: &[i64], seed: f32| -> MxArray {
            let n: i64 = shape.iter().product();
            let data: Vec<f32> = (0..n)
                .map(|i| ((i as f32 + seed) * 0.13).sin() * 0.1)
                .collect();
            let a = MxArray::from_float32(&data, shape)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            a.eval();
            a
        };
        let make_norm = |dim: i64, seed: f32| -> MxArray {
            let data: Vec<f32> = (0..dim)
                .map(|i| 0.9 + ((i as f32 + seed) * 0.07).cos() * 0.1)
                .collect();
            let a = MxArray::from_float32(&data, &[dim])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            a.eval();
            a
        };
        let mut tensors = HashMap::new();
        for l in 0..c.num_hidden_layers {
            let p = format!("talker.model.layers.{l}");
            let s = (l as f32 + 1.0) * 10.0;
            tensors.insert(
                format!("{p}.input_layernorm.weight"),
                make_norm(c.hidden_size, s),
            );
            tensors.insert(
                format!("{p}.post_attention_layernorm.weight"),
                make_norm(c.hidden_size, s + 1.0),
            );
            tensors.insert(
                format!("{p}.self_attn.q_proj.weight"),
                make_bf16(
                    &[c.num_attention_heads * c.head_dim, c.hidden_size],
                    s + 2.0,
                ),
            );
            tensors.insert(
                format!("{p}.self_attn.k_proj.weight"),
                make_bf16(
                    &[c.num_key_value_heads * c.head_dim, c.hidden_size],
                    s + 3.0,
                ),
            );
            tensors.insert(
                format!("{p}.self_attn.v_proj.weight"),
                make_bf16(
                    &[c.num_key_value_heads * c.head_dim, c.hidden_size],
                    s + 4.0,
                ),
            );
            tensors.insert(
                format!("{p}.self_attn.o_proj.weight"),
                make_bf16(
                    &[c.hidden_size, c.num_attention_heads * c.head_dim],
                    s + 5.0,
                ),
            );
            tensors.insert(
                format!("{p}.self_attn.q_norm.weight"),
                make_norm(c.head_dim, s + 6.0),
            );
            tensors.insert(
                format!("{p}.self_attn.k_norm.weight"),
                make_norm(c.head_dim, s + 7.0),
            );
            tensors.insert(
                format!("{p}.mlp.gate_proj.weight"),
                make_bf16(&[c.intermediate_size, c.hidden_size], s + 8.0),
            );
            tensors.insert(
                format!("{p}.mlp.up_proj.weight"),
                make_bf16(&[c.intermediate_size, c.hidden_size], s + 9.0),
            );
            tensors.insert(
                format!("{p}.mlp.down_proj.weight"),
                make_bf16(&[c.hidden_size, c.intermediate_size], s + 10.0),
            );
        }
        tensors.insert(
            "talker.model.norm.weight".into(),
            make_norm(c.hidden_size, 99.0),
        );
        tensors.insert(
            "talker.codec_head.weight".into(),
            make_bf16(&[vocab, c.hidden_size], 123.0),
        );
        let weights = Weights::from_tensors_for_test(tensors);
        let head = weights.linear("talker.codec_head")?;
        let eager = Decoder::load(&weights, "talker.model", &c, true, false)?;
        let fused =
            Decoder::load_talker_deferred(&weights, "talker.model", "talker.codec_head", &c)?;
        assert!(fused.has_fused_plan());
        assert_eq!(fused.eager_layer_count(), 0);
        assert_eq!(fused.extra_weight_bytes()?, 0);
        assert!(eager.extra_weight_bytes()? > 0);

        // Exercise prefix KV prefill, body prefill, and 3 decode steps.
        let prefix = make_bf16(&[1, 3, c.hidden_size], 200.0);
        let body = make_bf16(&[1, 4, c.hidden_size], 210.0);
        let dec0 = make_bf16(&[1, 1, c.hidden_size], 220.0);
        let dec1 = make_bf16(&[1, 1, c.hidden_size], 230.0);

        let mut e_state = eager.state();
        let mut f_state = fused.state();
        assert_eq!(f_state.len(), c.num_hidden_layers);
        eager.prefill_kv(&prefix, &mut e_state)?;
        fused.prefill_kv(&prefix, &mut f_state)?;

        for (idx, step) in [&body, &dec0, &dec1].iter().enumerate() {
            let (eh, el) = eager.forward_step_with_logits(step, &mut e_state, Some(&head), true)?;
            let (fh, fl) = fused.forward_step_with_logits(step, &mut f_state, None, true)?;
            assert_eq!(eh.shape()?.as_ref(), fh.shape()?.as_ref());
            assert_eq!(el.shape()?.as_ref(), fl.shape()?.as_ref());
            for (label, a, b) in [("hidden", &fh, &eh), ("logits", &fl, &el)] {
                let av = a.astype(DType::Float32)?.to_float32_vec()?;
                let bv = b.astype(DType::Float32)?.to_float32_vec()?;
                let max_diff = av
                    .iter()
                    .zip(&bv)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 0.03,
                    "step {idx} {label}: fused vs eager max_diff={max_diff}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn talker_fused_plan_honors_bounded_kv_reservation_and_growth_step() -> Result<()> {
        use std::collections::HashMap;
        let c = TransformerConfig {
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            hidden_act: "silu".to_string(),
            rms_norm_eps: 1e-6,
            rope_theta: 1e6,
            max_position_embeddings: 2048,
            attention_bias: false,
            sliding_window: None,
        };
        let vocab = 32i64;
        let make_bf16 = |shape: &[i64], seed: f32| -> MxArray {
            let n: i64 = shape.iter().product();
            let data: Vec<f32> = (0..n)
                .map(|i| ((i as f32 + seed) * 0.13).sin() * 0.1)
                .collect();
            let a = MxArray::from_float32(&data, shape)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            a.eval();
            a
        };
        let make_norm = |dim: i64, seed: f32| -> MxArray {
            let data: Vec<f32> = (0..dim)
                .map(|i| 0.9 + ((i as f32 + seed) * 0.07).cos() * 0.1)
                .collect();
            let a = MxArray::from_float32(&data, &[dim])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            a.eval();
            a
        };
        let mut tensors = HashMap::new();
        for l in 0..c.num_hidden_layers {
            let p = format!("talker.model.layers.{l}");
            let s = (l as f32 + 1.0) * 10.0;
            tensors.insert(
                format!("{p}.input_layernorm.weight"),
                make_norm(c.hidden_size, s),
            );
            tensors.insert(
                format!("{p}.post_attention_layernorm.weight"),
                make_norm(c.hidden_size, s + 1.0),
            );
            tensors.insert(
                format!("{p}.self_attn.q_proj.weight"),
                make_bf16(
                    &[c.num_attention_heads * c.head_dim, c.hidden_size],
                    s + 2.0,
                ),
            );
            tensors.insert(
                format!("{p}.self_attn.k_proj.weight"),
                make_bf16(
                    &[c.num_key_value_heads * c.head_dim, c.hidden_size],
                    s + 3.0,
                ),
            );
            tensors.insert(
                format!("{p}.self_attn.v_proj.weight"),
                make_bf16(
                    &[c.num_key_value_heads * c.head_dim, c.hidden_size],
                    s + 4.0,
                ),
            );
            tensors.insert(
                format!("{p}.self_attn.o_proj.weight"),
                make_bf16(
                    &[c.hidden_size, c.num_attention_heads * c.head_dim],
                    s + 5.0,
                ),
            );
            tensors.insert(
                format!("{p}.self_attn.q_norm.weight"),
                make_norm(c.head_dim, s + 6.0),
            );
            tensors.insert(
                format!("{p}.self_attn.k_norm.weight"),
                make_norm(c.head_dim, s + 7.0),
            );
            tensors.insert(
                format!("{p}.mlp.gate_proj.weight"),
                make_bf16(&[c.intermediate_size, c.hidden_size], s + 8.0),
            );
            tensors.insert(
                format!("{p}.mlp.up_proj.weight"),
                make_bf16(&[c.intermediate_size, c.hidden_size], s + 9.0),
            );
            tensors.insert(
                format!("{p}.mlp.down_proj.weight"),
                make_bf16(&[c.hidden_size, c.intermediate_size], s + 10.0),
            );
        }
        tensors.insert(
            "talker.model.norm.weight".into(),
            make_norm(c.hidden_size, 99.0),
        );
        tensors.insert(
            "talker.codec_head.weight".into(),
            make_bf16(&[vocab, c.hidden_size], 123.0),
        );
        let weights = Weights::from_tensors_for_test(tensors);
        let fused =
            Decoder::load_talker_deferred(&weights, "talker.model", "talker.codec_head", &c)?;
        assert!(fused.has_fused_plan());

        // 1. Empty-cache bounded reservation + custom growth_step (512 > C++ 256 chunk).
        let growth_step = 512usize;
        let bound = 512i64;
        let mut states = fused.state();
        for s in &mut states {
            s.kv = KVCache::with_growth_step(growth_step)?;
            s.kv.reserve(bound)?;
            assert_eq!(s.kv.pending_rows(), bound);
            assert_eq!(s.kv.capacity()?, 0);
        }

        // First step with prompt_len = 250 (< C++ default 256 chunk) must allocate
        // >= bound (512) up front and clear pending_rows.
        let prompt = make_bf16(&[1, 250, c.hidden_size], 200.0);
        let (_, _) = fused.forward_step_with_logits(&prompt, &mut states, None, true)?;
        for s in &states {
            assert_eq!(s.kv.capacity()?, bound);
            assert_eq!(s.kv.pending_rows(), 0);
            assert_eq!(s.kv.get_offset(), 250);
        }

        // Decode across the 256-row default chunk boundary with zero reallocations.
        for step in 0..10 {
            let tok = make_bf16(&[1, 1, c.hidden_size], 300.0 + step as f32);
            let (_, _) = fused.forward_step_with_logits(&tok, &mut states, None, true)?;
            for s in &states {
                assert_eq!(
                    s.kv.capacity()?,
                    bound,
                    "step {step} within reserved horizon must not reallocate KV"
                );
                assert_eq!(s.kv.get_offset(), 251 + step);
            }
        }

        // Fill right up to `bound` (260 + 252 = 512): still zero reallocations.
        let fill = make_bf16(&[1, 252, c.hidden_size], 400.0);
        let (_, _) = fused.forward_step_with_logits(&fill, &mut states, None, true)?;
        for s in &states {
            assert_eq!(s.kv.capacity()?, bound);
            assert_eq!(s.kv.get_offset(), 512);
        }

        // Exceeding `bound` (512 -> 513) must grow by `growth_step` (512 -> 1024),
        // not by C++'s 256-row default chunk (768).
        let overflow_tok = make_bf16(&[1, 1, c.hidden_size], 500.0);
        let (_, _) = fused.forward_step_with_logits(&overflow_tok, &mut states, None, true)?;
        for s in &states {
            assert_eq!(
                s.kv.capacity()?,
                bound + growth_step as i64,
                "growth past reserved horizon must advance by KVCache::growth_step"
            );
            assert_eq!(s.kv.get_offset(), 513);
        }

        // 2. Live-cache reservation (PrefixCache::prepare path): prefill a short
        //    prefix into default 256-row buffers, then `reserve(512)` grows once
        //    before decode and stays at 512 across subsequent steps.
        let mut live_states = fused.state();
        let prefix = make_bf16(&[1, 8, c.hidden_size], 600.0);
        fused.prefill_kv(&prefix, &mut live_states)?;
        for s in &live_states {
            assert_eq!(s.kv.capacity()?, 256);
            assert_eq!(s.kv.get_offset(), 8);
        }
        for s in &mut live_states {
            s.kv.reserve(512)?;
            assert_eq!(s.kv.capacity()?, 512);
        }
        let body = make_bf16(&[1, 250, c.hidden_size], 610.0);
        let (_, _) = fused.forward_step_with_logits(&body, &mut live_states, None, true)?;
        for s in &live_states {
            assert_eq!(s.kv.capacity()?, 512);
            assert_eq!(s.kv.get_offset(), 258);
        }
        Ok(())
    }

    #[test]
    fn sliding_window_fast_path_matches_explicit_mask() -> Result<()> {
        struct ResetTf32;
        impl Drop for ResetTf32 {
            fn drop(&mut self) {
                crate::array::set_thread_tf32(None);
            }
        }
        // Force true f32 on NAX GPUs (M5+) so M > 1 GEMM/SDPA matches M == 1
        // GEMV without 11-bit TF32 input truncation.
        crate::array::set_thread_tf32(Some(false));
        let _reset = ResetTf32;

        let mut c = tiny_config(16);
        c.hidden_size = 32;
        c.intermediate_size = 32;
        c.num_attention_heads = 2;
        c.num_key_value_heads = 2;
        c.sliding_window = Some(6);
        let rand = |shape: &[i64], seed: f32| {
            let n: i64 = shape.iter().product();
            let v: Vec<f32> = (0..n)
                .map(|i| ((i as f32 + seed) * 0.21).sin() * 0.25)
                .collect();
            MxArray::from_float32(&v, shape).unwrap()
        };
        let fl = |shape: &[i64], seed: f32| {
            FastLinear::from_linear(Linear::from_weights(&rand(shape, seed), None).unwrap())
                .unwrap()
        };
        let make_layer = |window: Option<usize>| -> Result<DecoderLayer> {
            Ok(DecoderLayer {
                q: fl(&[32, 32], 1.0),
                k: fl(&[32, 32], 2.0),
                v: fl(&[32, 32], 3.0),
                o: fl(&[32, 32], 4.0),
                q_norm: None,
                k_norm: None,
                norm1: Norm::Rms(RMSNorm::new(32, Some(1e-6))?),
                norm2: Norm::Rms(RMSNorm::new(32, Some(1e-6))?),
                gate: Some(fl(&[32, 32], 5.0)),
                up: fl(&[32, 32], 6.0),
                down: fl(&[32, 32], 7.0),
                qkv: None,
                gate_up: None,
                attn_scale: None,
                mlp_scale: None,
                config: c.clone(),
                attention_window: window,
                rope: RoPE::new(16, Some(false), Some(1e6), None),
            })
        };
        // Windowed decoder across total <= window (1..=6) and total > window (7..10).
        let windowed = Decoder {
            layers: vec![make_layer(Some(6))?, make_layer(Some(6))?],
            num_layers: 2,
            norm: Some(RMSNorm::new(32, Some(1e-6))?),
            fused_plan: None,
            dtype: DType::Float32,
        };
        let full_seq = rand(&[1, 10, 32], 11.0);
        let full_out = windowed
            .forward(&full_seq, &mut windowed.state())?
            .to_float32_vec()?;

        let mut chunked_state = windowed.state();
        let mut parts = Vec::new();
        let mut at = 0i64;
        for chunk in [2i64, 1, 3, 1, 3] {
            let out =
                windowed.forward(&full_seq.slice_axis(1, at, at + chunk)?, &mut chunked_state)?;
            parts.extend(out.to_float32_vec()?);
            at += chunk;
        }
        assert_eq!(parts.len(), full_out.len());
        let max_diff = parts
            .iter()
            .zip(&full_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "sliding-window chunked vs full max_diff={max_diff}"
        );
        Ok(())
    }

    #[test]
    fn sliding_window_multi_chunk_deferred_compaction_matches_full() -> Result<()> {
        struct ResetTf32;
        impl Drop for ResetTf32 {
            fn drop(&mut self) {
                crate::array::set_thread_tf32(None);
            }
        }
        crate::array::set_thread_tf32(Some(false));
        let _reset = ResetTf32;

        let mut c = tiny_config(16);
        c.hidden_size = 32;
        c.intermediate_size = 32;
        c.num_attention_heads = 2;
        c.num_key_value_heads = 2;
        c.sliding_window = Some(6);
        let rand = |shape: &[i64], seed: f32| {
            let n: i64 = shape.iter().product();
            let v: Vec<f32> = (0..n)
                .map(|i| ((i as f32 + seed) * 0.17).sin() * 0.2)
                .collect();
            MxArray::from_float32(&v, shape).unwrap()
        };
        let fl = |shape: &[i64], seed: f32| {
            FastLinear::from_linear(Linear::from_weights(&rand(shape, seed), None).unwrap())
                .unwrap()
        };
        let make_layer = || -> Result<DecoderLayer> {
            Ok(DecoderLayer {
                q: fl(&[32, 32], 1.0),
                k: fl(&[32, 32], 2.0),
                v: fl(&[32, 32], 3.0),
                o: fl(&[32, 32], 4.0),
                q_norm: None,
                k_norm: None,
                norm1: Norm::Rms(RMSNorm::new(32, Some(1e-6))?),
                norm2: Norm::Rms(RMSNorm::new(32, Some(1e-6))?),
                gate: Some(fl(&[32, 32], 5.0)),
                up: fl(&[32, 32], 6.0),
                down: fl(&[32, 32], 7.0),
                qkv: None,
                gate_up: None,
                attn_scale: None,
                mlp_scale: None,
                config: c.clone(),
                attention_window: Some(6),
                rope: RoPE::new(16, Some(false), Some(1e6), None),
            })
        };
        let windowed = Decoder {
            layers: vec![make_layer()?],
            num_layers: 1,
            norm: Some(RMSNorm::new(32, Some(1e-6))?),
            fused_plan: None,
            dtype: DType::Float32,
        };

        // Total length 160 crosses window(6) + SLIDING_TRIM_SLACK(128) = 134,
        // exercising both deferred slicing (offset > window, < 134) and compaction (>= 134).
        let total_len = 160i64;
        let full_seq = rand(&[1, total_len, 32], 29.0);
        let full_out = windowed
            .forward(&full_seq, &mut windowed.state())?
            .to_float32_vec()?;

        let mut chunked_state = windowed.state();
        let mut parts = Vec::new();
        let mut at = 0i64;
        let mut saw_deferred = false;
        let mut saw_compacted = false;
        let pattern = [4i64, 8, 2, 6];
        let mut idx = 0usize;
        while at < total_len {
            let chunk = pattern[idx % pattern.len()].min(total_len - at);
            idx += 1;
            let prev_off = chunked_state[0].kv.get_offset();
            let out =
                windowed.forward(&full_seq.slice_axis(1, at, at + chunk)?, &mut chunked_state)?;
            parts.extend(out.to_float32_vec()?);
            let cur_off = chunked_state[0].kv.get_offset();
            if cur_off > 6 {
                saw_deferred = true;
            }
            if prev_off > 6 && cur_off == 5 {
                saw_compacted = true;
            }
            at += chunk;
        }
        assert!(
            saw_deferred,
            "multi-frame chunks should defer retain_recent"
        );
        assert!(
            saw_compacted,
            "multi-frame chunks must compact back to window-1 past window + slack"
        );
        assert_eq!(parts.len(), full_out.len());
        let max_diff = parts
            .iter()
            .zip(&full_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "deferred-compaction multi-chunk vs full max_diff={max_diff}"
        );
        Ok(())
    }
}
