mod tests {
    use mlx_core::models::muse_glimmer::cold_sidecar::{
        anchor_rungs, geometry_for_test as geometry, policy,
    };
    use mlx_core::models::muse_glimmer::config::MuseGlimmerConfig;
    use mlx_core::models::muse_glimmer::config::fixtures::{config_json, text_config_json};

    #[test]
    fn checkpoint_geometry_covers_every_sliding_layer() {
        let config = MuseGlimmerConfig::from_json_str(&config_json(&text_config_json(52)))
            .expect("checkpoint config");
        let geometry = geometry(&config).expect("hybrid sidecar geometry");
        assert_eq!(geometry.window, 2048);
        assert_eq!(geometry.physical_layers, 39);
        assert_eq!(geometry.kv_heads, 2);
        assert_eq!(geometry.head_dim, 128);
        assert!(policy(&config).is_some());
    }

    #[test]
    fn anchor_ladder_is_stable_and_block_aligned() {
        assert_eq!(anchor_rungs(16), vec![16, 64, 256, 1024, 4096]);
        assert!(anchor_rungs(0).is_empty());
    }
}
