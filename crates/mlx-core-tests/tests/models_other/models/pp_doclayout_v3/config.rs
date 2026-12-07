use mlx_core::models::pp_doclayout_v3::config::{HGNetV2Config, PPDocLayoutV3Config};

mod tests {
    use super::*;

    #[test]
    fn test_default_hgnetv2_config() {
        let config = HGNetV2Config::default();
        assert_eq!(config.model_type, "hgnet_v2");
        assert_eq!(config.num_channels, 3);
        assert_eq!(config.embedding_size, 48);
        assert_eq!(config.stem_channels, vec![3, 32, 48]);
        assert_eq!(config.stage_in_channels, vec![48, 128, 512, 1024]);
        assert_eq!(config.stage_mid_channels, vec![48, 96, 192, 384]);
        assert_eq!(config.stage_out_channels, vec![128, 512, 1024, 2048]);
        assert_eq!(config.stage_num_blocks, vec![1, 1, 3, 1]);
        assert_eq!(config.stage_downsample, vec![false, true, true, true]);
        assert_eq!(config.stage_light_block, vec![false, false, true, true]);
        assert_eq!(config.stage_kernel_size, vec![3, 3, 5, 5]);
        assert_eq!(config.stage_numb_of_layers, vec![6, 6, 6, 6]);
        assert!(!config.use_learnable_affine_block);
        assert_eq!(config.hidden_act, "relu");
        assert_eq!(config.num_stages(), 4);
    }

    #[test]
    fn test_hgnetv2_output_channels() {
        let config = HGNetV2Config::default();
        let channels = config.output_channels();
        assert_eq!(channels, vec![128, 512, 1024, 2048]);
    }

    #[test]
    fn test_default_pp_doclayout_v3_config() {
        let config = PPDocLayoutV3Config::default();
        assert_eq!(config.encoder_hidden_dim, 256);
        assert_eq!(config.encoder_in_channels, vec![512, 1024, 2048]);
        assert_eq!(config.feat_strides, vec![8, 16, 32]);
        assert_eq!(config.encoder_layers, 1);
        assert_eq!(config.encoder_ffn_dim, 1024);
        assert_eq!(config.encoder_attention_heads, 8);
        assert_eq!(config.d_model, 256);
        assert_eq!(config.num_queries, 300);
        assert_eq!(config.decoder_layers, 6);
        assert_eq!(config.decoder_attention_heads, 8);
        assert_eq!(config.decoder_ffn_dim, 1024);
        assert_eq!(config.decoder_n_points, 4);
        assert_eq!(config.num_feature_levels, 3);
        assert_eq!(config.num_labels, 25);
        assert_eq!(config.num_prototypes, 32);
        assert_eq!(config.global_pointer_head_size, 64);
        assert_eq!(config.layer_norm_eps, 1e-5);
        assert_eq!(config.batch_norm_eps, 1e-5);
        assert!(config.freeze_backbone_batch_norms);
        assert!(config.mask_enhanced);
        assert_eq!(config.activation_function, "silu");
        assert_eq!(config.encoder_activation_function, "gelu");
        assert_eq!(config.decoder_activation_function, "relu");
    }

    #[test]
    fn test_id2label_mapping() {
        let config = PPDocLayoutV3Config::default();
        assert_eq!(config.id2label.len(), 25);
        assert_eq!(config.id2label.get("0"), Some(&"abstract".to_string()));
        assert_eq!(
            config.id2label.get("17"),
            Some(&"paragraph_title".to_string())
        );
        assert_eq!(config.id2label.get("21"), Some(&"table".to_string()));
        assert_eq!(config.id2label.get("22"), Some(&"text".to_string()));
        assert_eq!(
            config.id2label.get("24"),
            Some(&"vision_footnote".to_string())
        );
    }

    #[test]
    fn test_backbone_output_channels() {
        let config = PPDocLayoutV3Config::default();
        let channels = config.backbone_config.output_channels();
        assert_eq!(channels, vec![128, 512, 1024, 2048]);
    }

    #[test]
    fn test_deserialize_hgnetv2_config() {
        let json = r#"{
            "model_type": "hgnet_v2",
            "num_channels": 3,
            "stem_channels": [3, 32, 48],
            "stage_in_channels": [48, 128, 512, 1024],
            "stage_mid_channels": [48, 96, 192, 384],
            "stage_out_channels": [128, 512, 1024, 2048],
            "stage_num_blocks": [1, 1, 3, 1],
            "stage_downsample": [false, true, true, true],
            "stage_light_block": [false, false, true, true],
            "stage_kernel_size": [3, 3, 5, 5],
            "stage_numb_of_layers": [6, 6, 6, 6],
            "out_features": ["stage1", "stage2", "stage3", "stage4"]
        }"#;
        let config: HGNetV2Config = serde_json::from_str(json).unwrap();
        assert_eq!(config.model_type, "hgnet_v2");
        assert_eq!(config.stem_channels, vec![3, 32, 48]);
        assert_eq!(config.stage_out_channels, vec![128, 512, 1024, 2048]);
    }

    #[test]
    fn test_deserialize_full_config() {
        let json = r#"{
            "encoder_hidden_dim": 256,
            "d_model": 256,
            "num_queries": 300,
            "num_labels": 25,
            "backbone_config": {
                "model_type": "hgnet_v2",
                "stem_channels": [3, 32, 48],
                "stage_out_channels": [128, 512, 1024, 2048]
            }
        }"#;
        let config: PPDocLayoutV3Config = serde_json::from_str(json).unwrap();
        assert_eq!(config.encoder_hidden_dim, 256);
        assert_eq!(config.d_model, 256);
        assert_eq!(config.num_queries, 300);
        assert_eq!(config.num_labels, 25);
        assert_eq!(
            config.backbone_config.stage_out_channels,
            vec![128, 512, 1024, 2048]
        );
    }

    #[test]
    fn test_fixup_derives_num_labels_from_id2label() {
        // Simulate the actual PP-DocLayoutV3 config.json which has id2label but no num_labels.
        let json = r#"{
            "id2label": {
                "0": "abstract",
                "1": "algorithm",
                "2": "aside_text"
            }
        }"#;
        let mut config: PPDocLayoutV3Config = serde_json::from_str(json).unwrap();
        // Before fixup, num_labels is the default (25) but id2label has only 3 entries
        assert_eq!(config.num_labels, 25);
        assert_eq!(config.id2label.len(), 3);

        config.fixup_after_load();
        // After fixup, num_labels should match id2label length
        assert_eq!(config.num_labels, 3);
    }

    #[test]
    fn test_feature_strides_alias() {
        // The actual model config.json uses "feature_strides" instead of "feat_strides"
        let json = r#"{
            "feature_strides": [8, 16, 32]
        }"#;
        let config: PPDocLayoutV3Config = serde_json::from_str(json).unwrap();
        assert_eq!(config.feat_strides, vec![8, 16, 32]);
    }
}
