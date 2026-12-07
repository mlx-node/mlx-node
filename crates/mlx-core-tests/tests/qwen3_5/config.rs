pub(crate) use mlx_core::models::qwen3_5::config::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

mod tests {
    use super::{Qwen3_5Config, Qwen3_5MultimodalTokens, parse_multimodal_tokens};

    #[test]
    fn parse_multimodal_tokens_defaults_and_overrides() {
        let empty = serde_json::json!({});
        assert_eq!(
            parse_multimodal_tokens(&empty),
            Qwen3_5MultimodalTokens::default()
        );

        let custom = serde_json::json!({
            "image_token_id": 151655,
            "vision_end_token_id": 151653,
            "text_config": {
                "rope_parameters": {
                    "mrope_section": [16, 8, 8]
                }
            }
        });
        assert_eq!(
            parse_multimodal_tokens(&custom),
            Qwen3_5MultimodalTokens {
                image_token_id: 151655,
                vision_end_token_id: 151653,
                mrope_section: vec![16, 8, 8],
            }
        );
    }

    #[test]
    fn gdn_state_bytes_follow_the_real_conv_and_recurrent_shapes() {
        let config = Qwen3_5Config {
            rope_scaling: None,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            vocab_size: 32,
            hidden_size: 16,
            num_layers: 4,
            num_heads: 2,
            num_kv_heads: 1,
            intermediate_size: 32,
            rms_norm_eps: 1e-6,
            head_dim: 8,
            tie_word_embeddings: true,
            attention_bias: false,
            max_position_embeddings: 128,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 2,
            linear_num_value_heads: 2,
            linear_num_key_heads: 1,
            linear_key_head_dim: 4,
            linear_value_head_dim: 3,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 2,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
        };
        // Two linear layers. conv=[3, (1*4)*2 + (2*3)=14] bf16, recurrent=[2,3,4] f32.
        assert_eq!(
            config.recurrent_state_bytes(),
            2 * (3 * 14 * 2 + 2 * 3 * 4 * 4)
        );
    }
}
