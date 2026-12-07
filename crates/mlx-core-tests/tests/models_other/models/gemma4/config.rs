mod tests {
    use mlx_core::models::gemma4::config::Gemma4Config;

    #[test]
    fn sliding_state_bytes_exclude_global_and_shared_alias_layers() {
        let config = Gemma4Config {
            num_hidden_layers: 5,
            num_key_value_heads: 2,
            head_dim: 8,
            sliding_window: 16,
            layer_types: vec![
                "sliding_attention".into(),
                "full_attention".into(),
                "sliding_attention".into(),
                "sliding_attention".into(),
                "full_attention".into(),
            ],
            num_kv_shared_layers: Some(2),
            ..Gemma4Config::default()
        };
        // Physical sliding layers are 0 and 2. Layers 3/4 are shared aliases.
        assert_eq!(config.recurrent_state_bytes(), 2 * 16 * 2 * 8 * 2 * 2);
    }
}
