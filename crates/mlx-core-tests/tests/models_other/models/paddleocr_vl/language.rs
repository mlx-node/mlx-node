use mlx_core::array::{DType, MxArray};
use mlx_core::models::paddleocr_vl::config::TextConfig;
use mlx_core::models::paddleocr_vl::language::{
    ERNIELanguageModel, PaddleOCRAttention, PaddleOCRDecoderLayer,
};

mod tests {
    use super::*;

    // Helper to create a test TextConfig with smaller dimensions
    fn test_text_config() -> TextConfig {
        TextConfig {
            model_type: "paddleocr_vl".to_string(),
            hidden_size: 256,
            num_hidden_layers: 2,
            intermediate_size: 512,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            rms_norm_eps: 1e-5,
            vocab_size: 1000,
            max_position_embeddings: 1024,
            rope_theta: 500000.0,
            rope_traditional: false,
            use_bias: false,
            head_dim: 64,
            mrope_section: vec![8, 12, 12],
        }
    }

    #[test]
    fn test_mrope_section_sum() {
        let config = TextConfig::default();
        // [16, 24, 24] * 2 = [32, 48, 48] -> total = 128 = head_dim
        let total: i32 = config.mrope_section.iter().map(|&x| x * 2).sum();
        assert_eq!(total, config.head_dim);
    }

    #[test]
    fn test_ernie_language_model_creation() {
        // Test creating ERNIELanguageModel
        let config = test_text_config();

        let embed_weight =
            MxArray::random_uniform(&[1000, 256], 0.0, 1.0, Some(DType::Float32)).unwrap();
        let norm_weight = MxArray::ones(&[256], Some(DType::Float32)).unwrap();
        let lm_head_weight =
            MxArray::random_uniform(&[1000, 256], 0.0, 1.0, Some(DType::Float32)).unwrap();

        let lm =
            ERNIELanguageModel::new(config, &embed_weight, &norm_weight, &lm_head_weight).unwrap();

        assert_eq!(lm.num_layers(), 0); // No layers added yet
    }

    #[test]
    fn test_ernie_language_model_add_layers() {
        // Test adding decoder layers to ERNIELanguageModel
        let config = test_text_config();

        let embed_weight =
            MxArray::random_uniform(&[1000, 256], 0.0, 1.0, Some(DType::Float32)).unwrap();
        let norm_weight = MxArray::ones(&[256], Some(DType::Float32)).unwrap();
        let lm_head_weight =
            MxArray::random_uniform(&[1000, 256], 0.0, 1.0, Some(DType::Float32)).unwrap();

        let mut lm =
            ERNIELanguageModel::new(config.clone(), &embed_weight, &norm_weight, &lm_head_weight)
                .unwrap();

        // Create decoder layer weights
        // Q: [num_heads * head_dim, hidden_size] = [4 * 64, 256] = [256, 256]
        // K/V: [num_kv_heads * head_dim, hidden_size] = [2 * 64, 256] = [128, 256]
        let q_weight =
            MxArray::random_uniform(&[256, 256], 0.0, 0.1, Some(DType::Float32)).unwrap();
        let k_weight =
            MxArray::random_uniform(&[128, 256], 0.0, 0.1, Some(DType::Float32)).unwrap();
        let v_weight =
            MxArray::random_uniform(&[128, 256], 0.0, 0.1, Some(DType::Float32)).unwrap();
        let o_weight =
            MxArray::random_uniform(&[256, 256], 0.0, 0.1, Some(DType::Float32)).unwrap();
        let gate_weight =
            MxArray::random_uniform(&[512, 256], 0.0, 0.1, Some(DType::Float32)).unwrap();
        let up_weight =
            MxArray::random_uniform(&[512, 256], 0.0, 0.1, Some(DType::Float32)).unwrap();
        let down_weight =
            MxArray::random_uniform(&[256, 512], 0.0, 0.1, Some(DType::Float32)).unwrap();
        let input_norm_weight = MxArray::ones(&[256], Some(DType::Float32)).unwrap();
        let post_attn_norm_weight = MxArray::ones(&[256], Some(DType::Float32)).unwrap();

        let layer = PaddleOCRDecoderLayer::new(
            config,
            &q_weight,
            &k_weight,
            &v_weight,
            &o_weight,
            &gate_weight,
            &up_weight,
            &down_weight,
            &input_norm_weight,
            &post_attn_norm_weight,
        )
        .unwrap();

        lm.add_layer(&layer);
        assert_eq!(lm.num_layers(), 1);

        // Add another layer
        lm.add_layer(&layer);
        assert_eq!(lm.num_layers(), 2);
    }

    #[test]
    fn test_ernie_language_model_get_embeddings() {
        // Test getting token embeddings
        let config = test_text_config();

        let embed_weight =
            MxArray::random_uniform(&[1000, 256], 0.0, 1.0, Some(DType::Float32)).unwrap();
        let norm_weight = MxArray::ones(&[256], Some(DType::Float32)).unwrap();
        let lm_head_weight =
            MxArray::random_uniform(&[1000, 256], 0.0, 1.0, Some(DType::Float32)).unwrap();

        let lm =
            ERNIELanguageModel::new(config, &embed_weight, &norm_weight, &lm_head_weight).unwrap();

        // Create input token IDs [batch=1, seq_len=4]
        let input_ids = MxArray::from_int32(&[1, 2, 3, 4], &[1, 4]).unwrap();

        let embeddings = lm.get_embeddings(&input_ids).unwrap();
        let shape: Vec<i64> = embeddings.shape().unwrap().as_ref().to_vec();

        // Output shape should be [1, 4, 256] (batch, seq_len, hidden_size)
        assert_eq!(shape, vec![1, 4, 256]);
    }

    #[test]
    fn test_ernie_language_model_position_state() {
        // Test position state management for multimodal generation
        let config = test_text_config();

        let embed_weight =
            MxArray::random_uniform(&[1000, 256], 0.0, 1.0, Some(DType::Float32)).unwrap();
        let norm_weight = MxArray::ones(&[256], Some(DType::Float32)).unwrap();
        let lm_head_weight =
            MxArray::random_uniform(&[1000, 256], 0.0, 1.0, Some(DType::Float32)).unwrap();

        let mut lm =
            ERNIELanguageModel::new(config, &embed_weight, &norm_weight, &lm_head_weight).unwrap();

        // Initially no rope_deltas
        assert!(lm.get_rope_deltas().is_none());

        // Set position state
        let pos_ids = MxArray::zeros(&[3, 1, 4], Some(DType::Float32)).unwrap();
        lm.set_position_state(pos_ids, 42);
        assert_eq!(lm.get_rope_deltas(), Some(42));

        // Reset position state
        lm.reset_position_state();
        assert!(lm.get_rope_deltas().is_none());
    }

    #[test]
    fn test_decoder_layer_creation() {
        // Test creating PaddleOCRDecoderLayer
        let config = test_text_config();

        let q_weight =
            MxArray::random_uniform(&[256, 256], 0.0, 0.1, Some(DType::Float32)).unwrap();
        let k_weight =
            MxArray::random_uniform(&[128, 256], 0.0, 0.1, Some(DType::Float32)).unwrap();
        let v_weight =
            MxArray::random_uniform(&[128, 256], 0.0, 0.1, Some(DType::Float32)).unwrap();
        let o_weight =
            MxArray::random_uniform(&[256, 256], 0.0, 0.1, Some(DType::Float32)).unwrap();
        let gate_weight =
            MxArray::random_uniform(&[512, 256], 0.0, 0.1, Some(DType::Float32)).unwrap();
        let up_weight =
            MxArray::random_uniform(&[512, 256], 0.0, 0.1, Some(DType::Float32)).unwrap();
        let down_weight =
            MxArray::random_uniform(&[256, 512], 0.0, 0.1, Some(DType::Float32)).unwrap();
        let input_norm_weight = MxArray::ones(&[256], Some(DType::Float32)).unwrap();
        let post_attn_norm_weight = MxArray::ones(&[256], Some(DType::Float32)).unwrap();

        let layer = PaddleOCRDecoderLayer::new(
            config,
            &q_weight,
            &k_weight,
            &v_weight,
            &o_weight,
            &gate_weight,
            &up_weight,
            &down_weight,
            &input_norm_weight,
            &post_attn_norm_weight,
        );

        assert!(layer.is_ok());
    }

    #[test]
    fn test_attention_creation() {
        // Test creating PaddleOCRAttention
        let config = test_text_config();

        let q_weight =
            MxArray::random_uniform(&[256, 256], 0.0, 0.1, Some(DType::Float32)).unwrap();
        let k_weight =
            MxArray::random_uniform(&[128, 256], 0.0, 0.1, Some(DType::Float32)).unwrap();
        let v_weight =
            MxArray::random_uniform(&[128, 256], 0.0, 0.1, Some(DType::Float32)).unwrap();
        let o_weight =
            MxArray::random_uniform(&[256, 256], 0.0, 0.1, Some(DType::Float32)).unwrap();

        let attn = PaddleOCRAttention::new(config, &q_weight, &k_weight, &v_weight, &o_weight);

        assert!(attn.is_ok());
    }
}
