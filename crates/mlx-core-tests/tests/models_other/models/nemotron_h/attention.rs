use mlx_core::array::{DType, MxArray};
use mlx_core::models::nemotron_h::attention::{NemotronHAttention, PAGED_KV_IO_DTYPE};
use mlx_core::models::nemotron_h::config::NemotronHConfig;
use mlx_core::models::quantized_linear::LinearProj;
use mlx_core::nn::Linear;
use mlx_core::transformer::KVCache;

mod tests {
    use super::*;

    fn tiny_cfg() -> NemotronHConfig {
        NemotronHConfig {
            vocab_size: 32,
            hidden_size: 8,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 4,
            max_position_embeddings: 64,
            layer_norm_epsilon: 1e-5,
            layers_block_type: vec!["full_attention".into()],
            mamba_num_heads: 2,
            mamba_head_dim: 2,
            ssm_state_size: 2,
            n_groups: 1,
            conv_kernel: 4,
            chunk_size: 2,
            time_step_min: 0.001,
            time_step_limit: None,
            n_routed_experts: 2,
            num_experts_per_tok: 1,
            routed_scaling_factor: 1.0,
            norm_topk_prob: true,
            intermediate_size: 8,
            moe_shared_expert_intermediate_size: 8,
            eos_token_ids: vec![2],
            mtp_layers_block_type: Vec::new(),
            n_mtp_layers: 0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            use_block_paged_cache: None,
        }
    }

    /// A cached decode at position 4 must equal the same forward computed
    /// from the full 4-token sequence.
    #[test]
    fn attention_kv_cache_continuity() {
        let cfg = tiny_cfg();
        let attn = NemotronHAttention::new(&cfg).expect("attention builds");
        let h = cfg.hidden_size as usize;

        let x: Vec<f32> = (0..3 * h)
            .map(|i| ((i as f32) * 0.57) % 1.0 - 0.5)
            .collect();
        let mx = MxArray::from_float32(&x, &[1, 3, h as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let mut cache = KVCache::new();
        let out3 = attn.forward(&mx, None, Some(&mut cache)).unwrap();
        assert_eq!(cache.get_offset(), 3);

        // 4th token: decode via cache vs full 4-token forward.
        let x4: Vec<f32> = (0..4 * h)
            .map(|i| ((i as f32) * 0.57) % 1.0 - 0.5)
            .collect();
        let mx4 = MxArray::from_float32(&x4, &[1, 4, h as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let mut cache_full = KVCache::new();
        let _ = attn.forward(&mx4, None, Some(&mut cache_full)).unwrap();

        let last = MxArray::from_float32(&x4[3 * h..], &[1, 1, h as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let out_decode = attn.forward(&last, None, Some(&mut cache)).unwrap();
        let out_full = attn.forward(&mx4, None, None).unwrap();
        let full_last = out_full
            .slice_axis(1, 3, 4)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        let decode = out_decode.to_float32().unwrap().to_vec();
        let mut max_d = 0.0f32;
        for (a, b) in decode.iter().zip(full_last.iter()) {
            max_d = max_d.max((a - b).abs());
        }
        assert!(
            max_d <= 5e-3,
            "decode-via-cache vs full forward at position 3: max |diff| = {max_d}"
        );
        let _ = out3;
    }

    /// Regression: attention is NoPE, so the decode output depends only on the
    /// SET of cached (K, V) pairs — the same two-token history in the opposite
    /// ORDER must be bit-comparable. With RoPE the two would diverge.
    #[test]
    fn attention_has_no_positional_rotation() {
        let cfg = tiny_cfg();
        let attn = NemotronHAttention::new(&cfg).expect("attention builds");
        let h = cfg.hidden_size as i64;
        let tok = |seed: f32| -> Vec<f32> {
            (0..h)
                .map(|i| ((i as f32 + seed) * 0.29) % 1.0 - 0.5)
                .collect()
        };
        let (a, b, q) = (tok(0.0), tok(3.0), tok(7.0));

        let pair = |first: &[f32], second: &[f32]| -> MxArray {
            let mut buf = first.to_vec();
            buf.extend_from_slice(second);
            MxArray::from_float32(&buf, &[1, 2, h]).unwrap()
        };
        let query = MxArray::from_float32(&q, &[1, 1, h]).unwrap();

        let run = |hist: MxArray| -> Vec<f32> {
            let mut cache = KVCache::new();
            let _ = attn.forward(&hist, None, Some(&mut cache)).unwrap();
            assert_eq!(cache.get_offset(), 2);
            attn.forward(&query, None, Some(&mut cache))
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec()
        };

        let ab = run(pair(&a, &b));
        let ba = run(pair(&b, &a));
        let mut max_d = 0.0f32;
        for (l, r) in ab.iter().zip(ba.iter()) {
            max_d = max_d.max((l - r).abs());
        }
        assert!(
            max_d <= 1e-5,
            "attention is order-sensitive, i.e. a positional rotation is applied: max |diff| = {max_d}"
        );
    }

    /// Attention with dense BF16 projections, as the checkpoint ships.
    fn bf16_attention(cfg: &NemotronHConfig) -> NemotronHAttention {
        let mut attn = NemotronHAttention::new(cfg).expect("attention builds");
        let h = cfg.hidden_size as i64;
        let q_dim = (cfg.num_attention_heads * cfg.head_dim) as i64;
        let kv_dim = (cfg.num_key_value_heads * cfg.head_dim) as i64;
        let mk = |rows: i64, cols: i64, seed: f32| -> LinearProj {
            let w: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32 + seed) * 0.13) % 1.0 - 0.5)
                .collect();
            let w = MxArray::from_float32(&w, &[rows, cols])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            LinearProj::Standard(Linear::from_weights(&w, None).unwrap())
        };
        attn.q_proj = mk(q_dim, h, 0.0);
        attn.k_proj = mk(kv_dim, h, 5.0);
        attn.v_proj = mk(kv_dim, h, 11.0);
        attn.o_proj = mk(h, q_dim, 17.0);
        attn
    }

    /// Pins the flat/paged KV dtype seam: the flat cache stores whatever
    /// `k_proj` produced while the paged lane always casts to
    /// `PAGED_KV_IO_DTYPE`, so an upstream f32 promotion makes the two lanes
    /// silently run different attention arithmetic.
    ///
    /// Mutation caught: any `astype(Float32)` in this forward, or a pool dtype
    /// that stops matching what the flat lane stores. The upstream promotion
    /// is guarded separately by `mamba_mixer_is_dtype_transparent`.
    #[test]
    fn flat_kv_cache_stores_the_paged_pool_dtype() {
        let cfg = tiny_cfg();
        let h = cfg.hidden_size as i64;
        let xs: Vec<f32> = (0..3 * h)
            .map(|i| ((i as f32) * 0.57) % 1.0 - 0.5)
            .collect();

        let attn = bf16_attention(&cfg);
        let x = MxArray::from_float32(&xs, &[1, 3, h])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let mut cache = KVCache::new();
        let out = attn.forward(&x, None, Some(&mut cache)).unwrap();

        assert_eq!(
            out.dtype().unwrap(),
            DType::BFloat16,
            "attention must be dtype-transparent: a bf16 stream in, a bf16 stream out"
        );
        assert_eq!(
            cache
                .keys_ref()
                .expect("the forward must populate the cache")
                .dtype()
                .unwrap(),
            PAGED_KV_IO_DTYPE,
            "the flat KV cache must hold the same dtype the paged pool stores"
        );
        assert_eq!(
            cache
                .values_ref()
                .expect("the forward must populate the cache")
                .dtype()
                .unwrap(),
            PAGED_KV_IO_DTYPE,
            "the flat KV cache must hold the same dtype the paged pool stores"
        );

        // Teeth: the same forward on an f32 stream stores f32. Do NOT "fix"
        // that with a cast at the flat write — it would leave `out_proj`, the
        // MoE and `lm_head` in f32; the fix belongs at the mixer boundary.
        let attn_f32 = NemotronHAttention::new(&cfg).expect("attention builds");
        let x32 = MxArray::from_float32(&xs, &[1, 3, h]).unwrap();
        let mut cache_f32 = KVCache::new();
        let _ = attn_f32.forward(&x32, None, Some(&mut cache_f32)).unwrap();
        assert_eq!(
            cache_f32
                .keys_ref()
                .expect("the forward must populate the cache")
                .dtype()
                .unwrap(),
            DType::Float32,
            "the flat cache adopts the projection dtype, so the bf16 assertion \
             above is not vacuous"
        );
    }
}
