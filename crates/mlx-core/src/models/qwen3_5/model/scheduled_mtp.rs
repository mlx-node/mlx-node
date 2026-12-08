use super::*;
use crate::models::qwen3_5::gated_delta_net::GdnLayerTape;
use crate::models::qwen3_5::scheduled_mtp::{ScheduledMtpState, ScheduledMtpTarget};
use crate::transformer::paged_kv_cache_adapter::PagedRaggedRow;

impl ScheduledMtpTarget for Qwen35Inner {
    fn mtp_state(&self) -> &ScheduledMtpState {
        &self.scheduled_mtp
    }
    fn mtp_state_mut(&mut self) -> &mut ScheduledMtpState {
        &mut self.scheduled_mtp
    }
    fn mtp_adapter(&self) -> Option<&PagedKVCacheAdapter> {
        self.paged_adapter.as_ref()
    }
    fn mtp_adapter_mut(&mut self) -> Option<&mut PagedKVCacheAdapter> {
        self.paged_adapter.as_mut()
    }
    fn park_mtp_target(&mut self) -> Result<()> {
        self.park_active_scheduled_recurrent()
    }
    fn mtp_target_caches(&self, seq: u32) -> Result<&[Qwen3_5LayerCache]> {
        self.scheduled_recurrent
            .live(seq)
            .map(Vec::as_slice)
            .ok_or_else(|| {
                Error::from_reason(format!("MTP owner {seq} has no resident target state"))
            })
    }
    fn replace_mtp_target_caches(
        &mut self,
        seq: u32,
        caches: Vec<Qwen3_5LayerCache>,
    ) -> Result<()> {
        self.scheduled_recurrent
            .insert_live(seq, self.config.recurrent_state_bytes(), caches)
            .map(|_| ())
            .map_err(Error::from_reason)
    }
    fn fresh_mtp_draft_caches(&self) -> Vec<Qwen3_5LayerCache> {
        Qwen3_5MTPModule::fresh_caches(&self.config)
    }
    fn embed_mtp_token(&self, ids: &MxArray) -> Result<MxArray> {
        self.embedding.forward(ids)
    }
    fn run_mtp_draft_hidden(
        &mut self,
        hidden: &MxArray,
        embedding: &MxArray,
        caches: &mut [Qwen3_5LayerCache],
    ) -> Result<MxArray> {
        self.mtp
            .as_mut()
            .ok_or_else(|| Error::from_reason("scheduled MTP draft disappeared"))?
            .forward(hidden, embedding, Some(caches))
    }
    fn project_mtp_logits(&self, hidden: &MxArray) -> Result<MxArray> {
        super::forward::project_logits_from_hidden(hidden, &self.lm_head, &self.embedding)
    }
    #[cfg(any(test, feature = "test-hooks"))]
    fn run_reference_mtp_target(
        &mut self,
        seq: u32,
        ids: &[u32],
        caches: &mut [Qwen3_5LayerCache],
        tape: &mut Vec<Option<GdnLayerTape>>,
    ) -> Result<MxArray> {
        let adapter = self
            .paged_adapter
            .as_mut()
            .ok_or_else(|| Error::from_reason("MTP target has no paged adapter"))?;
        adapter.activate_request(seq).map_err(Error::from_reason)?;
        crate::models::qwen3_5::paged_forward::run_paged_verify_step(
            ids,
            &self.embedding,
            &mut self.layers,
            caches,
            &self.final_norm,
            &self.lm_head,
            &self.layer_kinds,
            adapter,
            tape,
            0,
        )
        .map(|output| output.logits)
    }
    fn run_mtp_target_bucket(
        &mut self,
        rows: &[(PagedRaggedRow, Vec<u32>)],
        caches: &mut [Qwen3_5LayerCache],
        tape: &mut [Option<GdnLayerTape>],
    ) -> Result<(MxArray, MxArray)> {
        if rows.is_empty()
            || caches.len() != self.layers.len()
            || tape.len() != self.layers.len()
            || self.layer_kinds.len() != self.layers.len()
        {
            return Err(Error::from_reason("invalid scheduled MTP target layout"));
        }
        let width = rows[0].1.len();
        if rows.iter().any(|(_, ids)| ids.len() != width) {
            return Err(Error::from_reason(
                "MTP GDN bucket has unequal query widths",
            ));
        }
        let ids = rows
            .iter()
            .flat_map(|(_, ids)| ids.iter().copied())
            .collect::<Vec<_>>();
        let positions = rows
            .iter()
            .map(|(row, _)| (row.seq_id, row.first_logical_position))
            .collect::<Vec<_>>();
        let ids = MxArray::from_uint32(&ids, &[rows.len() as i64, width as i64])?;
        let mut hidden = self.embedding.forward(&ids)?;
        let preserve_singleton_projection_graphs = self.is_moe();
        for index in 0..self.layers.len() {
            let adapter = self
                .paged_adapter
                .as_mut()
                .ok_or_else(|| Error::from_reason("MTP target has no paged adapter"))?;
            hidden = self.layers[index].forward_paged_batched_with_tape(
                &hidden,
                self.layer_kinds[index],
                adapter,
                &positions,
                Some(&mut caches[index]),
                preserve_singleton_projection_graphs,
                Some(&mut tape[index]),
            )?;
        }
        let hidden = self.final_norm.forward(&hidden)?;
        let logits = if preserve_singleton_projection_graphs {
            let per_row = (0..rows.len() as i64)
                .map(|row| {
                    super::forward::project_logits_from_hidden(
                        &hidden.slice_axis(0, row, row + 1)?,
                        &self.lm_head,
                        &self.embedding,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            MxArray::concatenate_many(per_row.iter().collect(), Some(0))?
        } else {
            super::forward::project_logits_from_hidden(&hidden, &self.lm_head, &self.embedding)?
        };
        Ok((logits, hidden))
    }
}

#[cfg(any(test, feature = "test-hooks"))]
#[allow(dead_code)]
#[cfg_attr(not(test), allow(clippy::unwrap_used, clippy::expect_used))]
mod test_fixtures {
    use super::*;
    use crate::array::DType;
    use crate::models::qwen3_5::decoder_layer::{AttentionType, MLPType};
    use crate::models::qwen3_5_moe::config::Qwen3_5MoeConfig;

    fn tiny_paged_forward_cfg() -> Qwen3_5Config {
        Qwen3_5Config {
            rope_scaling: None,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            vocab_size: 1024,
            hidden_size: 128,
            num_layers: 8,
            num_heads: 8,
            num_kv_heads: 2,
            intermediate_size: 256,
            rms_norm_eps: 1e-6,
            head_dim: 128,
            tie_word_embeddings: true,
            attention_bias: false,
            max_position_embeddings: 1024,
            pad_token_id: 0,
            eos_token_id: 0,
            bos_token_id: 0,
            linear_num_value_heads: 4,
            linear_num_key_heads: 2,
            linear_key_head_dim: 32,
            linear_value_head_dim: 32,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 4,
            partial_rotary_factor: 0.25,
            rope_theta: 100_000.0,
            paged_cache_memory_mb: Some(256),
            paged_block_size: Some(16),
            n_mtp_layers: 0,
        }
    }

    fn tiny_paged_forward_moe_cfg() -> Qwen3_5MoeConfig {
        Qwen3_5MoeConfig {
            rope_scaling: None,
            vocab_size: 1024,
            hidden_size: 128,
            num_layers: 8,
            num_heads: 8,
            num_kv_heads: 2,
            intermediate_size: 256,
            rms_norm_eps: 1e-6,
            head_dim: 128,
            tie_word_embeddings: true,
            attention_bias: false,
            max_position_embeddings: 1024,
            pad_token_id: 0,
            eos_token_id: 0,
            bos_token_id: 0,
            linear_num_value_heads: 4,
            linear_num_key_heads: 2,
            linear_key_head_dim: 32,
            linear_value_head_dim: 32,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 4,
            partial_rotary_factor: 0.25,
            rope_theta: 100_000.0,
            num_experts: 4,
            num_experts_per_tok: 2,
            decoder_sparse_step: 1,
            shared_expert_intermediate_size: None,
            moe_intermediate_size: None,
            norm_topk_prob: true,
            mlp_only_layers: None,
            paged_cache_memory_mb: Some(256),
            paged_block_size: Some(16),
            n_mtp_layers: 0,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
        }
    }

    fn cast_qwen35_inner_weights_bf16(inner: &mut Qwen35Inner) {
        let cast = |a: &MxArray| -> MxArray { a.astype(DType::BFloat16).expect("astype bf16") };

        let w = inner.embedding.get_weight();
        inner.embedding.set_weight(&cast(&w)).expect("set embed");

        let w = inner.final_norm.get_weight();
        inner
            .final_norm
            .set_weight(&cast(&w))
            .expect("set final_norm");

        if let Some(head) = inner.lm_head.as_mut() {
            let w = head.get_weight();
            head.set_weight(&cast(&w), "lm_head").expect("set lm_head");
        }

        for layer in inner.layers.iter_mut() {
            let w = layer.get_input_layernorm_weight();
            layer
                .set_input_layernorm_weight(&cast(&w), DType::BFloat16)
                .expect("set input_layernorm");
            let w = layer.get_post_attention_layernorm_weight();
            layer
                .set_post_attention_layernorm_weight(&cast(&w), DType::BFloat16)
                .expect("set post_attention_layernorm");

            match &mut layer.attn {
                AttentionType::Linear(gdn) => {
                    let w = gdn.get_dt_bias();
                    gdn.set_dt_bias(&cast(&w));
                    let w = gdn.get_a_log();
                    gdn.set_a_log(&cast(&w)).expect("set a_log");
                    let w = gdn.get_in_proj_qkvz_weight();
                    gdn.set_in_proj_qkvz_weight(&cast(&w))
                        .expect("set in_proj_qkvz");
                    let w = gdn.get_in_proj_ba_weight();
                    gdn.set_in_proj_ba_weight(&cast(&w))
                        .expect("set in_proj_ba");
                    let w = gdn.get_conv1d_weight();
                    gdn.set_conv1d_weight(&cast(&w), DType::BFloat16)
                        .expect("set conv1d");
                    let w = gdn.get_norm_weight();
                    gdn.set_norm_weight(&cast(&w), DType::BFloat16)
                        .expect("set gdn norm");
                    let w = gdn.get_out_proj_weight();
                    gdn.set_out_proj_weight(&cast(&w)).expect("set out_proj");
                }
                AttentionType::Full(attn) => {
                    let w = attn.get_q_proj_weight();
                    attn.set_q_proj_weight(&cast(&w)).expect("set q_proj");
                    let w = attn.get_k_proj_weight();
                    attn.set_k_proj_weight(&cast(&w)).expect("set k_proj");
                    let w = attn.get_v_proj_weight();
                    attn.set_v_proj_weight(&cast(&w)).expect("set v_proj");
                    let w = attn.get_o_proj_weight();
                    attn.set_o_proj_weight(&cast(&w)).expect("set o_proj");
                    let w = attn.get_q_norm_weight();
                    attn.set_q_norm_weight(&cast(&w), DType::BFloat16)
                        .expect("set q_norm");
                    let w = attn.get_k_norm_weight();
                    attn.set_k_norm_weight(&cast(&w), DType::BFloat16)
                        .expect("set k_norm");
                }
            }

            if let Some(mlp) = layer.mlp.as_dense_mut() {
                let w = mlp.get_gate_proj_weight();
                mlp.set_gate_proj_weight(&cast(&w)).expect("set gate_proj");
                let w = mlp.get_up_proj_weight();
                mlp.set_up_proj_weight(&cast(&w)).expect("set up_proj");
                let w = mlp.get_down_proj_weight();
                mlp.set_down_proj_weight(&cast(&w)).expect("set down_proj");
            }
        }
    }

    fn cast_moe_inner_weights_bf16(inner: &mut Qwen35Inner) {
        let cast = |a: &MxArray| -> MxArray { a.astype(DType::BFloat16).expect("astype bf16") };

        let w = inner.embedding.get_weight();
        inner.embedding.set_weight(&cast(&w)).expect("set embed");

        let w = inner.final_norm.get_weight();
        inner
            .final_norm
            .set_weight(&cast(&w))
            .expect("set final_norm");

        if let Some(head) = inner.lm_head.as_mut() {
            let w = head.get_weight();
            head.set_weight(&cast(&w), "lm_head").expect("set lm_head");
        }

        for layer in inner.layers.iter_mut() {
            let w = layer.get_input_layernorm_weight();
            layer
                .set_input_layernorm_weight_raw(&cast(&w))
                .expect("set input_layernorm");
            let w = layer.get_post_attention_layernorm_weight();
            layer
                .set_post_attention_layernorm_weight_raw(&cast(&w))
                .expect("set post_attention_layernorm");

            match &mut layer.attn {
                AttentionType::Linear(gdn) => {
                    let w = gdn.get_dt_bias();
                    gdn.set_dt_bias(&cast(&w));
                    let w = gdn.get_a_log();
                    gdn.set_a_log(&cast(&w)).expect("set a_log");
                    let w = gdn.get_in_proj_qkvz_weight();
                    gdn.set_in_proj_qkvz_weight(&cast(&w))
                        .expect("set in_proj_qkvz");
                    let w = gdn.get_in_proj_ba_weight();
                    gdn.set_in_proj_ba_weight(&cast(&w))
                        .expect("set in_proj_ba");
                    let w = gdn.get_conv1d_weight();
                    gdn.set_conv1d_weight(&cast(&w), DType::BFloat16)
                        .expect("set conv1d");
                    let w = gdn.get_norm_weight();
                    gdn.set_norm_weight(&cast(&w), DType::BFloat16)
                        .expect("set gdn norm");
                    let w = gdn.get_out_proj_weight();
                    gdn.set_out_proj_weight(&cast(&w)).expect("set out_proj");
                }
                AttentionType::Full(attn) => {
                    let w = attn.get_q_proj_weight();
                    attn.set_q_proj_weight(&cast(&w)).expect("set q_proj");
                    let w = attn.get_k_proj_weight();
                    attn.set_k_proj_weight(&cast(&w)).expect("set k_proj");
                    let w = attn.get_v_proj_weight();
                    attn.set_v_proj_weight(&cast(&w)).expect("set v_proj");
                    let w = attn.get_o_proj_weight();
                    attn.set_o_proj_weight(&cast(&w)).expect("set o_proj");
                    let w = attn.get_q_norm_weight();
                    attn.set_q_norm_weight(&cast(&w), DType::BFloat16)
                        .expect("set q_norm");
                    let w = attn.get_k_norm_weight();
                    attn.set_k_norm_weight(&cast(&w), DType::BFloat16)
                        .expect("set k_norm");
                }
            }

            match &mut layer.mlp {
                MLPType::Dense(mlp) => {
                    let w = mlp.get_gate_proj_weight();
                    mlp.set_gate_proj_weight(&cast(&w)).expect("set gate_proj");
                    let w = mlp.get_up_proj_weight();
                    mlp.set_up_proj_weight(&cast(&w)).expect("set up_proj");
                    let w = mlp.get_down_proj_weight();
                    mlp.set_down_proj_weight(&cast(&w)).expect("set down_proj");
                }
                MLPType::MoE(moe) => {
                    let w = moe.get_gate_weight();
                    moe.set_gate_weight(&cast(&w)).expect("set router gate");
                    let switch = moe.switch_mlp_mut();
                    let w = switch.get_gate_proj_weight();
                    switch.set_gate_proj_weight(&cast(&w));
                    let w = switch.get_up_proj_weight();
                    switch.set_up_proj_weight(&cast(&w));
                    let w = switch.get_down_proj_weight();
                    switch.set_down_proj_weight(&cast(&w));
                    let w = moe.get_shared_expert_gate_proj_weight();
                    moe.set_shared_expert_gate_proj_weight(&cast(&w))
                        .expect("set shared gate projection");
                    let w = moe.get_shared_expert_up_proj_weight();
                    moe.set_shared_expert_up_proj_weight(&cast(&w))
                        .expect("set shared up projection");
                    let w = moe.get_shared_expert_down_proj_weight();
                    moe.set_shared_expert_down_proj_weight(&cast(&w))
                        .expect("set shared down projection");
                    let w = moe.get_shared_expert_gate_weight();
                    moe.set_shared_expert_gate_weight(&cast(&w))
                        .expect("set shared expert gate");
                }
            }
        }
    }

    /// A full-attention layer made sharp, so the rounding of INT8 query codes
    /// moves the logits: q_norm gain 24 on one dimension and 1 elsewhere,
    /// k_norm gain 4.
    pub fn sharpen_attention(attn: &mut crate::models::qwen3_5::attention::Qwen3_5Attention) {
        let head = attn.get_q_norm_weight().shape().unwrap()[0] as usize;
        let mut q = vec![1.0f32; head];
        q[head / 3] = 24.0;
        let q = MxArray::from_float32(&q, &[head as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        attn.set_q_norm_weight(&q, DType::BFloat16).unwrap();
        let k = MxArray::from_float32(&vec![4.0f32; head], &[head as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        attn.set_k_norm_weight(&k, DType::BFloat16).unwrap();
    }

    pub fn seeded_inner(seed: u64) -> Qwen35Inner {
        seeded_inner_with_config(seed, |_| {})
    }

    /// The seeded fixture with `adjust` applied to the tiny config before the
    /// model is built (head dim, hidden size, cache format, ...).
    pub fn seeded_inner_with_config(
        seed: u64,
        adjust: impl FnOnce(&mut Qwen3_5Config),
    ) -> Qwen35Inner {
        // Tests run serially because MLX owns one shared device and PRNG.
        unsafe { mlx_sys::mlx_seed(seed) };
        let mut config = tiny_paged_forward_cfg();
        adjust(&mut config);
        config.n_mtp_layers = 1;
        config.vocab_size = 16;
        let mut inner = Qwen35Inner::new(config).unwrap();
        cast_qwen35_inner_weights_bf16(&mut inner);
        // Numerical parity is checked separately against the original verifier.
        // A fixed non-uniform head makes this fixture isolate scheduler/RNG
        // behavior from GEMV/GEMM rounding when a peer leaves the batch.
        let mut head = Linear::new(inner.config.hidden_size as u32, 16, Some(true)).unwrap();
        head.set_weight(
            &MxArray::zeros(
                &[16, inner.config.hidden_size as i64],
                Some(DType::BFloat16),
            )
            .unwrap(),
        )
        .unwrap();
        let bias =
            MxArray::from_float32(&(0..16).map(|i| i as f32 / 16.0).collect::<Vec<_>>(), &[16])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
        head.set_bias(Some(&bias)).unwrap();
        inner.lm_head = Some(LinearProj::Standard(head));
        inner.initialize_paged_adapter().unwrap();
        inner
    }

    pub fn seeded_moe_inner(seed: u64) -> Qwen35Inner {
        seeded_moe_inner_with_config(seed, |_| {})
    }

    pub fn seeded_moe_inner_with_config(
        seed: u64,
        adjust: impl FnOnce(&mut Qwen3_5MoeConfig),
    ) -> Qwen35Inner {
        unsafe { mlx_sys::mlx_seed(seed) };
        let mut config = tiny_paged_forward_moe_cfg();
        config.n_mtp_layers = 1;
        config.vocab_size = 16;
        adjust(&mut config);
        let mut inner = Qwen35Inner::new_moe(config).unwrap();
        cast_moe_inner_weights_bf16(&mut inner);
        let mut head = Linear::new(inner.config.hidden_size as u32, 16, Some(true)).unwrap();
        head.set_weight(
            &MxArray::zeros(
                &[16, inner.config.hidden_size as i64],
                Some(DType::BFloat16),
            )
            .unwrap(),
        )
        .unwrap();
        let bias =
            MxArray::from_float32(&(0..16).map(|i| i as f32 / 16.0).collect::<Vec<_>>(), &[16])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
        head.set_bias(Some(&bias)).unwrap();
        inner.lm_head = Some(LinearProj::Standard(head));
        inner.initialize_paged_adapter().unwrap();
        inner
    }
}

#[cfg(any(test, feature = "test-hooks"))]
#[cfg_attr(all(test, not(feature = "test-hooks")), allow(unused_imports))]
#[doc(hidden)]
pub use test_fixtures::{
    seeded_inner, seeded_inner_with_config, seeded_moe_inner, seeded_moe_inner_with_config,
    sharpen_attention,
};
