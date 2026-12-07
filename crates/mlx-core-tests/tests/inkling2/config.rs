#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::config::*;
#[allow(unused_imports)]
pub(crate) use mlx_core::utils::gguf::GgufMetaValue;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};
#[allow(unused_imports)]
pub(crate) use serde::{Deserialize, Serialize};
#[allow(unused_imports)]
pub(crate) use std::collections::HashMap;

mod tests {
    use super::*;

    #[test]
    fn mini_visit_schedule_and_swa_pattern() {
        let raw = serde_json::json!({
            "model_type": "inkling2",
            "hidden_size": 2304,
            "num_hidden_layers": 48,
            "num_physical_layers": 24,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 201024,
            "unpadded_vocab_size": 200058,
            "sliding_window": 1024,
            "n_layers_per_attn_res_block": 6,
            "loop_config": {
                "core_start": 6,
                "core_end": 18,
                "num_passes": 3,
                "gate_rank": 64,
                "is_varloop": false
            }
        })
        .to_string();

        let cfg = Inkling2Config::from_json_str(&raw, true).unwrap();
        assert_eq!(cfg.num_physical_layers(), 24);
        assert_eq!(cfg.num_layer_visits(), 48);

        let visits = cfg.visits();
        assert_eq!(visits.len(), 48);
        // Prelude
        assert_eq!(visits[0].phys_layer, 0);
        assert_eq!(visits[5].phys_layer, 5);
        assert!(!visits[5].is_local);
        // Core pass 0, 1, 2
        assert_eq!((visits[6].phys_layer, visits[6].pass_idx), (6, 0));
        assert_eq!((visits[18].phys_layer, visits[18].pass_idx), (6, 1));
        assert_eq!((visits[30].phys_layer, visits[30].pass_idx), (6, 2));
        assert_eq!((visits[41].phys_layer, visits[41].pass_idx), (17, 2));
        // Coda
        assert_eq!((visits[42].phys_layer, visits[42].pass_idx), (18, 0));
        assert_eq!((visits[47].phys_layer, visits[47].pass_idx), (23, 0));

        let global_visits: Vec<usize> = visits
            .iter()
            .filter(|v| !v.is_local)
            .map(|v| v.visit_idx)
            .collect();
        assert_eq!(global_visits, vec![5, 11, 17, 23, 29, 35, 41, 47]);
        assert_eq!(visits.iter().filter(|v| v.is_local).count(), 40);
    }

    #[test]
    fn hf_composite_config_normalizes_loop_and_interleaved() {
        let raw = serde_json::json!({
            "text_config": {
                "model_type": "inkling2_loop",
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "n_routed_experts": 128,
                "num_experts_per_tok": 8,
                "intermediate_size": 1152,
                "loop_config": {
                    "core_start": 6,
                    "core_end": 18,
                    "num_passes": 3,
                    "gate_rank": 64,
                    "is_varloop": false
                }
            },
            "vision_config": {
                "hidden_size": 1024,
                "num_hidden_layers": 23,
                "num_attention_heads": 16,
                "patch_size": 20,
                "spatial_merge_size": 2,
                "projection_dim": 2304
            }
        })
        .to_string();

        let cfg = Inkling2Config::from_json_str(&raw, false).unwrap();
        assert_eq!(cfg.num_physical_layers(), 24);
        assert_eq!(cfg.num_layer_visits(), 48);
        // Tensor layout in persistence.rs is authoritative; config.rs does not guess from text_config.
        assert!(!cfg.gate_up_interleaved);
        assert_eq!(cfg.vision_config.as_ref().unwrap().num_hidden_layers, 23);
    }

    #[test]
    fn hf_original_safetensors_config_parses_vision_mtp_and_max_length() {
        let raw = serde_json::json!({
            "model_type": "inkling2_loop",
            "eos_token_id": 200006,
            "text_config": {
                "model_type": "inkling2_loop_text",
                "model_max_length": 1048576,
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "vocab_size": 201024,
                "unpadded_vocab_size": 200058,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "sliding_window_size": 1024,
                "n_routed_experts": 128,
                "num_experts_per_tok": 8,
                "intermediate_size": 1152,
                "loop_config": {
                    "core_start": 6,
                    "core_end": 18,
                    "num_passes": 3,
                    "gate_rank": 64,
                    "is_varloop": false
                }
            },
            "vision_config": {
                "model_type": "inkling2_vision",
                "text_hidden_size": 2304,
                "native_patch_size": 20,
                "adapter_merge_size": 2,
                "hidden_size": 1024,
                "num_hidden_layers": 23,
                "num_attention_heads": 16,
                "mlp_ratio": 4.0,
                "posemb_grid_size": 32,
                "layer_norm_eps": 1e-5
            },
            "mtp_config": {
                "num_hidden_layers": 3,
                "block_size": 8,
                "markov_rank": 256,
                "target_layer_ids": [5, 23, 41, 48]
            }
        })
        .to_string();

        let cfg = Inkling2Config::from_json_str(&raw, false).unwrap();
        assert_eq!(cfg.num_physical_layers(), 24);
        assert_eq!(cfg.num_layer_visits(), 48);
        assert_eq!(cfg.max_position_embeddings, 1_048_576);
        assert_eq!(cfg.eos_token_id, 200_006);
        assert!(!cfg.gate_up_interleaved);

        let vc = cfg.vision_config.as_ref().unwrap();
        assert_eq!(vc.projection_dim, 2304);
        assert_eq!(vc.patch_size, 20);
        assert_eq!(vc.spatial_merge_size, 2);
        assert_eq!(vc.image_size, 640);
        assert_eq!(vc.intermediate_size, 4096);
        assert_eq!(vc.posemb_grid_size(), 32);

        let dc = cfg.dspark_config.as_ref().unwrap();
        assert_eq!(dc.num_hidden_layers, 3);
        assert_eq!(dc.block_size, 8);
        assert_eq!(dc.markov_rank, 256);
        assert_eq!(dc.target_layer_ids, vec![5, 23, 41, 48]);
    }

    #[test]
    fn eos_and_pad_token_id_accept_scalar_array_and_null() {
        // Array eos_token_id and null pad_token_id inside text_config + root fallback
        let raw_array = serde_json::json!({
            "eos_token_id": [200010, 200011],
            "pad_token_id": [199990],
            "text_config": {
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "eos_token_id": [200006, 200007],
                "pad_token_id": null
            }
        })
        .to_string();
        let cfg = Inkling2Config::from_json_str(&raw_array, false).unwrap();
        assert_eq!(cfg.eos_token_id, 200_006);
        assert_eq!(cfg.pad_token_id, 199_990);
        assert!(!cfg.gate_up_interleaved);

        // Both null -> falls back to defaults
        let raw_null = serde_json::json!({
            "eos_token_id": null,
            "pad_token_id": null,
            "hidden_size": 2304,
            "num_hidden_layers": 24
        })
        .to_string();
        let cfg_null = Inkling2Config::from_json_str(&raw_null, false).unwrap();
        assert_eq!(cfg_null.eos_token_id, default_eos_token_id());
        assert_eq!(cfg_null.pad_token_id, default_pad_token_id());

        // Empty array in text_config falls back to root scalar; explicit gate_up_interleaved honored
        let raw_empty = serde_json::json!({
            "eos_token_id": 42,
            "pad_token_id": 7,
            "text_config": {
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "eos_token_id": [],
                "pad_token_id": [],
                "gate_up_interleaved": true
            }
        })
        .to_string();
        let cfg_empty = Inkling2Config::from_json_str(&raw_empty, false).unwrap();
        assert_eq!(cfg_empty.eos_token_id, 42);
        assert_eq!(cfg_empty.pad_token_id, 7);
        assert!(cfg_empty.gate_up_interleaved);

        // Root-level `gate_up_interleaved: true` honored when `text_config` omits it
        let raw_root_il = serde_json::json!({
            "gate_up_interleaved": true,
            "text_config": {
                "hidden_size": 2304,
                "num_hidden_layers": 24
            }
        })
        .to_string();
        let cfg_root_il = Inkling2Config::from_json_str(&raw_root_il, false).unwrap();
        assert!(cfg_root_il.gate_up_interleaved);
    }

    #[test]
    fn flat_config_derives_vision_image_size_intermediate_size_and_merge_size_alias() {
        let raw = serde_json::json!({
            "model_type": "inkling2",
            "hidden_size": 2048,
            "num_hidden_layers": 24,
            "vision_config": {
                "hidden_size": 768,
                "mlp_ratio": 3.5,
                "native_patch_size": 16,
                "posemb_grid_size": 24,
                "merge_size": 4
            }
        })
        .to_string();

        let cfg = Inkling2Config::from_json_str(&raw, false).unwrap();
        let vc = cfg.vision_config.as_ref().expect("vision_config present");
        assert_eq!(vc.spatial_merge_size, 4);
        assert_eq!(vc.patch_size, 16);
        assert_eq!(vc.image_size, 384);
        assert_eq!(vc.intermediate_size, 2688);
        assert_eq!(vc.posemb_grid_size(), 24);
        assert_eq!(vc.projection_dim, 2048);
    }
}
