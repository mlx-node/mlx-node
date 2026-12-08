mod image_placeholder_tests;
mod rope_index_tests;

mod custom_token_id_tests {
    use mlx_core::vision::qwen::prompt::{
        expanded_image_prompt_len_with_token_id, inject_image_placeholders_with_token_id,
    };

    #[test]
    fn custom_image_token_id_expands_placeholders() {
        let custom_id = 151655;
        let tokens = vec![1u32, 2, custom_id as u32, 3, custom_id as u32, 4];
        let counts = vec![3usize, 2usize];
        assert_eq!(
            expanded_image_prompt_len_with_token_id(&tokens, &counts, custom_id).unwrap(),
            9
        );
        let expanded =
            inject_image_placeholders_with_token_id(&tokens, &counts, custom_id).unwrap();
        assert_eq!(
            expanded,
            vec![
                1,
                2,
                custom_id as u32,
                custom_id as u32,
                custom_id as u32,
                3,
                custom_id as u32,
                custom_id as u32,
                4,
            ]
        );
        assert!(expanded_image_prompt_len_with_token_id(&tokens, &counts, -1).is_err());
    }
}
