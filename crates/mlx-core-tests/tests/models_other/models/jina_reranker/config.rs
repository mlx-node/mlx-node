use mlx_core::models::jina_reranker::config::{Config, Profile};
use serde_json::Value;

mod tests {
    use super::*;

    fn raw() -> Value {
        serde_json::json!({"architectures":["JinaForRanking"],"hidden_size":24,"intermediate_size":48,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"vocab_size":100,"rms_norm_eps":0.000001,"rope_theta":10000,"max_position_embeddings":128})
    }

    #[test]
    fn detects_geometry_without_model_names() {
        let (c, p) = Config::parse(&raw()).unwrap();
        assert_eq!(c.head_dim, 8);
        assert_eq!(p, Profile::V3);
        let mut r = raw();
        r["use_sliding_window"] = true.into();
        r["sliding_window"] = 16.into();
        r["layer_types"] = serde_json::json!(["sliding_attention", "full_attention"]);
        assert_eq!(Config::parse(&r).unwrap().1, Profile::V35);
        r["reranker"] = serde_json::json!({"version":1,"profile":"jina-v3"});
        assert!(Config::parse(&r).is_err());
    }

    #[test]
    fn refuses_unknown_or_incomplete_layout() {
        let mut r = raw();
        r["layer_types"] = serde_json::json!(["full_attention"]);
        assert!(Config::parse(&r).is_err());
        r = raw();
        r["use_sliding_window"] = true.into();
        assert!(Config::parse(&r).is_err());
    }
}
