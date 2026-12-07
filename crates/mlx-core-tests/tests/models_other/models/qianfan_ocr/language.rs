use std::collections::HashMap;

use mlx_core::array::{DType, MxArray};
use mlx_core::models::qianfan_ocr::config::Qwen3LMConfig;
use mlx_core::models::qianfan_ocr::language::InternVLLanguageModel;
use mlx_core::transformer::kv_cache::KVCache;

mod tests {
    use super::*;

    /// Create minimal dummy weights for testing.
    fn make_dummy_weights(prefix: &str, config: &Qwen3LMConfig) -> HashMap<String, MxArray> {
        let mut w = HashMap::new();
        let h = config.hidden_size as i64;
        let inter = config.intermediate_size as i64;
        let n_heads = config.num_attention_heads as i64;
        let n_kv = config.num_key_value_heads as i64;
        let head_dim = config.head_dim as i64;
        let vocab = config.vocab_size as i64;

        // Embedding
        w.insert(
            format!("{prefix}.embedding.weight"),
            MxArray::zeros(&[vocab, h], None).unwrap(),
        );

        // Layers
        for i in 0..config.num_hidden_layers {
            let lp = format!("{prefix}.layers.{i}");
            w.insert(
                format!("{lp}.self_attn.q_proj.weight"),
                MxArray::zeros(&[n_heads * head_dim, h], None).unwrap(),
            );
            w.insert(
                format!("{lp}.self_attn.k_proj.weight"),
                MxArray::zeros(&[n_kv * head_dim, h], None).unwrap(),
            );
            w.insert(
                format!("{lp}.self_attn.v_proj.weight"),
                MxArray::zeros(&[n_kv * head_dim, h], None).unwrap(),
            );
            w.insert(
                format!("{lp}.self_attn.o_proj.weight"),
                MxArray::zeros(&[h, n_heads * head_dim], None).unwrap(),
            );
            if config.use_qk_norm {
                w.insert(
                    format!("{lp}.self_attn.q_norm.weight"),
                    MxArray::ones(&[head_dim], None).unwrap(),
                );
                w.insert(
                    format!("{lp}.self_attn.k_norm.weight"),
                    MxArray::ones(&[head_dim], None).unwrap(),
                );
            }
            w.insert(
                format!("{lp}.mlp.gate_proj.weight"),
                MxArray::zeros(&[inter, h], None).unwrap(),
            );
            w.insert(
                format!("{lp}.mlp.up_proj.weight"),
                MxArray::zeros(&[inter, h], None).unwrap(),
            );
            w.insert(
                format!("{lp}.mlp.down_proj.weight"),
                MxArray::zeros(&[h, inter], None).unwrap(),
            );
            w.insert(
                format!("{lp}.input_layernorm.weight"),
                MxArray::ones(&[h], None).unwrap(),
            );
            w.insert(
                format!("{lp}.post_attention_layernorm.weight"),
                MxArray::ones(&[h], None).unwrap(),
            );
        }

        // Final norm
        w.insert(
            format!("{prefix}.final_norm.weight"),
            MxArray::ones(&[h], None).unwrap(),
        );

        // LM head (only if not tied)
        if !config.tie_word_embeddings {
            w.insert(
                format!("{prefix}.lm_head.weight"),
                MxArray::zeros(&[vocab, h], None).unwrap(),
            );
        }

        w
    }

    /// Small config for fast tests (2 layers, small dimensions).
    fn small_config() -> Qwen3LMConfig {
        Qwen3LMConfig {
            hidden_size: 64,
            num_hidden_layers: 2,
            intermediate_size: 128,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            rms_norm_eps: 1e-6,
            vocab_size: 32,
            max_position_embeddings: 128,
            rope_theta: 5_000_000.0,
            use_qk_norm: true,
            tie_word_embeddings: false,
        }
    }

    #[test]
    fn test_build_layer_count() {
        let config = small_config();
        let weights = make_dummy_weights("lm", &config);
        let model = InternVLLanguageModel::build(&weights, "lm", &config).unwrap();
        assert_eq!(model.num_layers(), 2);
    }

    #[test]
    fn test_build_tied_embeddings() {
        let mut config = small_config();
        config.tie_word_embeddings = true;
        let weights = make_dummy_weights("lm", &config);
        let model = InternVLLanguageModel::build(&weights, "lm", &config).unwrap();
        assert!(model.lm_head.is_none());
        assert!(model.tie_word_embeddings);
    }

    #[test]
    fn test_get_embeddings_shape() {
        let config = small_config();
        let weights = make_dummy_weights("lm", &config);
        let model = InternVLLanguageModel::build(&weights, "lm", &config).unwrap();

        let input_ids = MxArray::zeros(&[1, 4], Some(DType::Int32)).unwrap();
        let embeds = model.get_embeddings(&input_ids).unwrap();
        embeds.eval();

        let shape = embeds.shape().unwrap();
        assert_eq!(shape.as_ref(), &[1, 4, 64]);
    }

    #[test]
    fn test_forward_output_shape() {
        let config = small_config();
        let weights = make_dummy_weights("lm", &config);
        let mut model = InternVLLanguageModel::build(&weights, "lm", &config).unwrap();

        let input_ids = MxArray::zeros(&[1, 4], Some(DType::Int32)).unwrap();
        let mut cache = None;
        let logits = model.forward(&input_ids, &mut cache).unwrap();
        logits.eval();

        let shape = logits.shape().unwrap();
        assert_eq!(shape.as_ref(), &[1, 4, 32]); // [B, seq_len, vocab_size]
    }

    #[test]
    fn test_forward_from_embeddings_output_shape() {
        let config = small_config();
        let weights = make_dummy_weights("lm", &config);
        let mut model = InternVLLanguageModel::build(&weights, "lm", &config).unwrap();

        let hidden = MxArray::zeros(&[1, 4, 64], None).unwrap();
        let mut cache = None;
        let logits = model.forward_from_embeddings(&hidden, &mut cache).unwrap();
        logits.eval();

        let shape = logits.shape().unwrap();
        assert_eq!(shape.as_ref(), &[1, 4, 32]); // [B, seq_len, vocab_size]
    }

    #[test]
    fn test_forward_tied_embeddings() {
        let mut config = small_config();
        config.tie_word_embeddings = true;
        let weights = make_dummy_weights("lm", &config);
        let mut model = InternVLLanguageModel::build(&weights, "lm", &config).unwrap();

        let hidden = MxArray::zeros(&[1, 4, 64], None).unwrap();
        let mut cache = None;
        let logits = model.forward_from_embeddings(&hidden, &mut cache).unwrap();
        logits.eval();

        let shape = logits.shape().unwrap();
        assert_eq!(shape.as_ref(), &[1, 4, 32]); // [B, seq_len, vocab_size]
    }

    #[test]
    fn test_forward_with_kv_cache() {
        let config = small_config();
        let weights = make_dummy_weights("lm", &config);
        let mut model = InternVLLanguageModel::build(&weights, "lm", &config).unwrap();

        // Create separate caches to pass into forward
        let mut caches: Option<Vec<KVCache>> = Some(
            (0..config.num_hidden_layers)
                .map(|_| KVCache::new())
                .collect(),
        );

        // Prefill with 4 tokens
        let input_ids = MxArray::zeros(&[1, 4], Some(DType::Int32)).unwrap();
        let logits = model.forward(&input_ids, &mut caches).unwrap();
        logits.eval();

        let shape = logits.shape().unwrap();
        assert_eq!(shape.as_ref(), &[1, 4, 32]);

        // Verify cache was populated
        let offset = caches.as_ref().unwrap()[0].get_offset();
        assert_eq!(offset, 4);
    }

    #[test]
    fn test_build_missing_weight_fails() {
        let config = small_config();
        let weights: HashMap<String, MxArray> = HashMap::new(); // empty
        let result = InternVLLanguageModel::build(&weights, "lm", &config);
        assert!(result.is_err());
    }
}
