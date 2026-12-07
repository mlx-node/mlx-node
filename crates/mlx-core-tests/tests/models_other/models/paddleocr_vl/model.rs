use mlx_core::array::MxArray;
use mlx_core::models::paddleocr_vl::chat::{ChatRole, VLMChatMessage};
use mlx_core::models::paddleocr_vl::config::ModelConfig;
use mlx_core::models::paddleocr_vl::model::{
    VLModel, expand_paddle_image_tokens, template_messages,
};

mod tests {
    use super::*;

    #[test]
    fn template_messages_attach_images_to_first_user() {
        let messages = vec![
            VLMChatMessage {
                role: ChatRole::System,
                content: "system".to_string(),
            },
            VLMChatMessage {
                role: ChatRole::User,
                content: "read".to_string(),
            },
        ];
        let converted = template_messages(&messages, 2).unwrap();
        assert!(converted[0].images.is_none());
        assert_eq!(converted[1].images.as_ref().map(Vec::len), Some(2));
    }

    #[test]
    fn template_messages_reject_images_without_user_turn() {
        let messages = vec![VLMChatMessage {
            role: ChatRole::System,
            content: "system".to_string(),
        }];
        let err = template_messages(&messages, 1).expect_err("images need a user turn");
        assert!(err.reason.contains("at least one user message"));
    }

    #[test]
    fn image_expansion_uses_template_marker_positions() {
        let expanded = expand_paddle_image_tokens(&[1, 42, 2, 42, 3], &[2, 3], 42).unwrap();
        assert_eq!(expanded, vec![1, 42, 42, 2, 42, 42, 42, 3]);
    }

    #[test]
    fn image_expansion_rejects_marker_count_mismatch() {
        let err = expand_paddle_image_tokens(&[1, 42, 2], &[2, 3], 42)
            .expect_err("one marker cannot represent two images");
        assert!(err.reason.contains("emitted 1 image marker"));
    }

    #[test]
    fn test_model_creation() {
        let config = ModelConfig::default();
        let model = VLModel::new(config).unwrap();

        assert!(!model.is_initialized());
    }

    #[test]
    fn test_model_not_initialized_by_default() {
        let config = ModelConfig::default();
        let model = VLModel::new(config).unwrap();

        // Model should not be initialized without vision and language models
        assert!(!model.is_initialized());
    }

    #[test]
    fn test_model_config_accessible() {
        let config = ModelConfig::default();
        let model = VLModel::new(config).unwrap();

        // Config should be accessible after creation
        let cfg = model.config();
        assert_eq!(cfg.image_token_id, 100295);
        assert_eq!(cfg.model_type, "paddleocr_vl");
        assert_eq!(cfg.vision_config.hidden_size, 1152);
        assert_eq!(cfg.text_config.hidden_size, 1024);
    }

    #[test]
    fn test_model_config_special_tokens() {
        let config = ModelConfig::default();
        let model = VLModel::new(config).unwrap();

        let cfg = model.config();
        assert_eq!(cfg.image_token_id, 100295);
        assert_eq!(cfg.video_token_id, 100296);
        assert_eq!(cfg.vision_start_token_id, 101305);
        assert_eq!(cfg.vision_end_token_id, 101306);
        assert_eq!(cfg.eos_token_id, 2);
    }

    #[test]
    fn test_model_config_mrope_section() {
        let config = ModelConfig::default();

        // mRoPE section should sum to head_dim when doubled
        // [16, 24, 24] * 2 = [32, 48, 48] -> total = 128 = head_dim
        assert_eq!(config.text_config.mrope_section, vec![16, 24, 24]);
        let total: i32 = config.text_config.mrope_section.iter().map(|x| x * 2).sum();
        assert_eq!(total, config.text_config.head_dim);
    }

    #[test]
    fn test_model_config_vision_defaults() {
        let config = ModelConfig::default();

        assert_eq!(config.vision_config.hidden_size, 1152);
        assert_eq!(config.vision_config.num_hidden_layers, 27);
        assert_eq!(config.vision_config.num_attention_heads, 16);
        assert_eq!(config.vision_config.patch_size, 14);
        assert_eq!(config.vision_config.spatial_merge_size, 2);
    }

    #[test]
    fn test_model_config_text_defaults() {
        let config = ModelConfig::default();

        assert_eq!(config.text_config.hidden_size, 1024);
        assert_eq!(config.text_config.num_hidden_layers, 18);
        assert_eq!(config.text_config.num_attention_heads, 16);
        assert_eq!(config.text_config.head_dim, 128);
    }

    /// Regression test: batch decode must filter next_tokens when items are deactivated.
    ///
    /// Before the fix, after EOS filtering removed batch items from active_indices
    /// and KV caches, next_tokens was NOT filtered. On the next iteration,
    /// tok_vals[local_idx] would read tokens from deactivated items, causing
    /// cross-item contamination.
    ///
    /// This test simulates the exact control flow from generate_batch's decode loop:
    ///   1. Start with 3 active items producing tokens [10, 20, 30]
    ///   2. Item 1 (middle) hits EOS -> deactivated
    ///   3. Verify remaining items [0, 2] read correct tokens [10, 30] not [10, 20]
    #[test]
    fn test_batch_decode_eos_filter_tokens() {
        // Simulate next_tokens = [tok_A, tok_B, tok_C] from batch of 3
        let next_tokens = MxArray::from_int32(&[10, 20, 30], &[3]).unwrap();

        // Item B (local_idx=1) hits EOS. filter_indices keeps items 0 and 2.
        let filter_indices = MxArray::from_int32(&[0, 2], &[2]).unwrap();

        // The fix: filter next_tokens before assigning to current_tokens
        let filtered = next_tokens.take(&filter_indices, 0).unwrap();
        filtered.eval();
        let vals = filtered.to_int32().unwrap();

        // After filtering, position 0 should be tok_A (10), position 1 should be tok_C (30)
        assert_eq!(vals.len(), 2);
        assert_eq!(vals[0], 10, "local_idx=0 should map to item A's token");
        assert_eq!(
            vals[1], 30,
            "local_idx=1 should map to item C's token (not B's)"
        );
    }

    /// Regression test: KV cache filtering must stay aligned with token filtering.
    ///
    /// Simulates the batch decode scenario where KV caches [batch, heads, seq, dim]
    /// and next_tokens [batch] must both be filtered by the same indices when
    /// items are deactivated.
    #[test]
    fn test_batch_decode_kv_and_token_alignment() {
        // Simulate KV cache: [3 items, 2 heads, 4 seq positions, 2 dim]
        // Each item has distinguishable values: item0=1.0, item1=2.0, item2=3.0
        let kv = MxArray::from_float32(
            &[
                // item 0: all 1s
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                // item 1: all 2s
                2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0,
                // item 2: all 3s
                3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0,
            ],
            &[3, 2, 4, 2],
        )
        .unwrap();
        let tokens = MxArray::from_int32(&[100, 200, 300], &[3]).unwrap();

        // Remove item 1 (middle)
        let filter = MxArray::from_int32(&[0, 2], &[2]).unwrap();
        let filtered_kv = kv.take(&filter, 0).unwrap();
        let filtered_tokens = tokens.take(&filter, 0).unwrap();

        filtered_kv.eval();
        filtered_tokens.eval();

        let kv_shape: Vec<i64> = filtered_kv.shape().unwrap().to_vec();
        assert_eq!(
            kv_shape,
            vec![2, 2, 4, 2],
            "KV batch dim should shrink to 2"
        );

        let tok_vals: Vec<i32> = filtered_tokens.to_int32().unwrap().to_vec();
        assert_eq!(
            tok_vals,
            vec![100, 300],
            "tokens should match filtered KV rows"
        );

        // Verify KV content: row 0 should be item 0 (1.0), row 1 should be item 2 (3.0)
        let kv_data = filtered_kv.to_float32().unwrap();
        assert_eq!(kv_data[0], 1.0, "KV row 0 should be item 0");
        assert_eq!(kv_data[16], 3.0, "KV row 1 should be item 2 (not item 1)");
    }
}
