use mlx_core::array::MxArray;
use mlx_core::models::lfm2::config::Lfm2Config;
use mlx_core::models::lfm2::conv_sidecar::{
    conv_layers, decode_caches, encode_tensors, geometry, layout_at, policy,
};
use mlx_core::models::lfm2::layer_cache::Lfm2LayerCache;
use mlx_core::models::lfm2::model::init_caches;
use mlx_paged_attn::ColdGroup;

mod tests {
    use super::*;

    fn config() -> Lfm2Config {
        Lfm2Config {
            vocab_size: 32,
            hidden_size: 4,
            num_hidden_layers: 4,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            max_position_embeddings: 128,
            norm_eps: 1e-5,
            conv_bias: false,
            conv_l_cache: 3,
            block_dim: 4,
            block_ff_dim: 8,
            block_multiple_of: 1,
            block_ffn_dim_multiplier: 1.0,
            block_auto_adjust_ff_dim: false,
            rope_theta: 10_000.0,
            layer_types: vec![
                "conv".into(),
                "full_attention".into(),
                "conv".into(),
                "full_attention".into(),
            ],
            tie_embedding: true,
            eos_token_id: 1,
            bos_token_id: 2,
            pad_token_id: 0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            use_block_paged_cache: None,
            persist_paged_cache: None,
            intermediate_size: None,
            moe_intermediate_size: None,
            num_experts: None,
            num_experts_per_tok: None,
            num_dense_layers: None,
            norm_topk_prob: None,
            use_expert_bias: None,
            routed_scaling_factor: None,
        }
    }

    #[test]
    fn layout_pins_the_out_of_pool_geometry() {
        let geometry = geometry(&config(), "BFloat16").expect("geometry");
        assert_eq!(geometry.conv_layers, 2);
        assert_eq!(layout_at(&geometry, 32).dims, vec![2, 4]);
        assert_eq!(layout_at(&geometry, 32).bytes_per_tensor, 16);
        assert_eq!(
            policy(&config(), "BFloat16").unwrap().group(),
            ColdGroup::ConvState
        );
    }

    #[test]
    fn conv_state_round_trips_bit_exact() {
        let config = config();
        let geometry = geometry(&config, "BFloat16").unwrap();
        let mut caches = init_caches(&config);
        for (ordinal, layer) in conv_layers(&config).into_iter().enumerate() {
            let raw = (0..8)
                .map(|index| (ordinal as u16 * 100).wrapping_add(index))
                .collect::<Vec<_>>();
            caches[layer]
                .as_conv_cache_mut()
                .unwrap()
                .set(0, MxArray::from_bfloat16(&raw, &[1, 2, 4]).unwrap())
                .unwrap();
        }
        let tensors = encode_tensors(&config, &geometry, &caches)
            .unwrap()
            .expect("encode");
        let restored = decode_caches(&config, &geometry, &tensors)
            .unwrap()
            .expect("decode");
        for layer in conv_layers(&config) {
            let before = match &caches[layer] {
                Lfm2LayerCache::Conv(cache) => cache.get(0).unwrap(),
                _ => unreachable!(),
            };
            let after = match &restored[layer] {
                Lfm2LayerCache::Conv(cache) => cache.get(0).unwrap(),
                _ => unreachable!(),
            };
            assert_eq!(
                before.to_uint16_native().unwrap(),
                after.to_uint16_native().unwrap()
            );
        }
    }

    #[test]
    fn missing_or_wrong_dtype_state_fails_closed() {
        let config = config();
        let geometry = geometry(&config, "BFloat16").unwrap();
        let mut caches = init_caches(&config);
        assert!(
            encode_tensors(&config, &geometry, &caches)
                .unwrap()
                .is_none()
        );
        caches[0]
            .as_conv_cache_mut()
            .unwrap()
            .set(0, MxArray::from_float16(&[0; 8], &[1, 2, 4]).unwrap())
            .unwrap();
        assert!(
            encode_tensors(&config, &geometry, &caches)
                .unwrap()
                .is_none()
        );
    }
}
