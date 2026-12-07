use super::{config::TransformerConfig, weights::Weights};
use crate::{
    array::{DType, MxArray, scaled_dot_product_attention, scaled_dot_product_attention_causal},
    nn::{Activations, LayerNorm, Linear, RMSNorm, RoPE},
    transformer::{KVCache, kv_cache::KvBlock},
};
use napi::{Error, Result};
use std::{ffi::CString, ptr};

/// Engagements of the fused q/k norm+rope branch in `forward`; the two
/// paths produce identical bytes, so only a counter can observe which ran.
#[cfg(any(test, feature = "test-hooks"))]
#[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
#[doc(hidden)]
pub static FUSED_QK_NORM_ROPE_CALLS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Dense-or-quantized linear wrapper whose dense `[in, out]` transposed view is
/// materialized at load time, preventing compiled graphs from capturing lazy
/// `Transpose` nodes while preserving bit-exact dense and quantized behavior.
#[doc(hidden)]
pub struct FastLinear {
    linear: Linear,
    weight_t: Option<MxArray>,
    bias: Option<MxArray>,
}

impl FastLinear {
    #[doc(hidden)]
    pub fn from_linear(linear: Linear) -> Result<Self> {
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

    #[doc(hidden)]
    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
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

    #[doc(hidden)]
    pub fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        if let Some(wt) = &self.weight_t {
            out.push(wt);
        }
    }

    #[doc(hidden)]
    pub fn is_quantized(&self) -> bool {
        self.linear.is_quantized()
    }

    #[doc(hidden)]
    pub fn get_weight(&self) -> MxArray {
        self.linear.get_weight()
    }

    #[doc(hidden)]
    pub fn get_bias(&self) -> Option<MxArray> {
        self.linear.get_bias()
    }
}

/// Safe RAII owner of `mlx_qwen3_fused_plan`, collapsing all 28 Talker layers +
/// final RMSNorm + `codec_head` into a single C++ decode/prefill FFI call.
#[doc(hidden)]
pub struct TalkerFusedPlan {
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

impl AttentionState {
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn pending_rows(&self) -> i64 {
        self.kv.pending_rows()
    }
}

#[doc(hidden)]
pub enum Norm {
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
    #[doc(hidden)]
    pub q: FastLinear,
    #[doc(hidden)]
    pub k: FastLinear,
    #[doc(hidden)]
    pub v: FastLinear,
    #[doc(hidden)]
    pub o: FastLinear,
    #[doc(hidden)]
    pub q_norm: Option<RMSNorm>,
    #[doc(hidden)]
    pub k_norm: Option<RMSNorm>,
    #[doc(hidden)]
    pub norm1: Norm,
    #[doc(hidden)]
    pub norm2: Norm,
    #[doc(hidden)]
    pub gate: Option<FastLinear>,
    #[doc(hidden)]
    pub up: FastLinear,
    #[doc(hidden)]
    pub down: FastLinear,
    /// Dense checkpoints only: `[q; k; v]` and `[gate; up]` stacked along the
    /// output axis so a decode step issues one GEMV per group instead of
    /// three and two. Each output row is the same dot product over the same
    /// K, so the slices are bit-identical to the separate projections.
    #[doc(hidden)]
    pub qkv: Option<FastLinear>,
    #[doc(hidden)]
    pub gate_up: Option<FastLinear>,
    #[doc(hidden)]
    pub attn_scale: Option<MxArray>,
    #[doc(hidden)]
    pub mlp_scale: Option<MxArray>,
    #[doc(hidden)]
    pub config: TransformerConfig,
    /// Effective attention policy can differ from checkpoint metadata: the
    /// offline Mimi encoder supplies a full causal mask explicitly.
    #[doc(hidden)]
    pub attention_window: Option<usize>,
    #[doc(hidden)]
    pub rope: RoPE,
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

    #[doc(hidden)]
    pub fn fused_qk_norm_rope(
        &self,
        q: &MxArray,
        k: &MxArray,
        position: i32,
    ) -> Option<(MxArray, MxArray)> {
        let batch = q.shape_at(0).ok()?;
        let offsets = MxArray::from_int32(&vec![position; batch as usize], &[batch]).ok()?;
        self.fused_qk_norm_rope_with_offsets(q, k, &offsets)
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    #[doc(hidden)]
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
                #[cfg(any(test, feature = "test-hooks"))]
                FUSED_QK_NORM_ROPE_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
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
    #[doc(hidden)]
    pub layers: Vec<DecoderLayer>,
    #[doc(hidden)]
    pub num_layers: usize,
    #[doc(hidden)]
    pub norm: Option<RMSNorm>,
    #[doc(hidden)]
    pub fused_plan: Option<TalkerFusedPlan>,
    pub dtype: DType,
}
impl Decoder {
    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    #[doc(hidden)]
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

    #[doc(hidden)]
    pub fn load_deferred(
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
    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    #[doc(hidden)]
    pub fn load_talker_deferred(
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

    #[doc(hidden)]
    pub fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        if self.fused_plan.is_some() {
            // The fused plan owns and evaluates its own stacked weights; avoid
            // materializing unused Rust-side fallback transposes.
            return;
        }
        for layer in &self.layers {
            layer.collect_derived(out);
        }
    }

    #[doc(hidden)]
    pub fn has_fused_plan(&self) -> bool {
        self.fused_plan.is_some()
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    #[doc(hidden)]
    pub fn eager_layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Resident bytes of derived stacked projections (`qkv`, `gate_up`) kept
    /// alongside the original per-projection weights on the eager path. Fused
    /// plans hold no eager layers and replace original Q/K/V/Gate/Up weights 1:1.
    #[doc(hidden)]
    pub fn extra_weight_bytes(&self) -> Result<u64> {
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
    #[doc(hidden)]
    pub fn prefill_kv(&self, input: &MxArray, states: &mut [AttentionState]) -> Result<()> {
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
    #[doc(hidden)]
    pub fn forward_step_with_logits(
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
