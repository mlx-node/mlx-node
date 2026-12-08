mod tests {
    use mlx_core::models::muse_glimmer::decode_tuning::capped_stripes;

    #[test]
    fn forced_stripes_respect_the_live_cap() {
        // (forced, cap) -> launched
        for (forced, cap, expected) in [
            (1_024, 32, 32),
            (1_024, 1_024, 1_024),
            (16, 1_024, 16),
            (4, 4, 4),
            (64, 0, 0),
            (64, 2, 0),
            (0, 1_024, 0),
        ] {
            assert_eq!(
                capped_stripes(forced, cap),
                expected,
                "forced={forced} cap={cap}"
            );
        }
    }
}
