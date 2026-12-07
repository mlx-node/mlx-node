use mlx_core::models::pp_text_rec::dictionary::CharDictionary;

mod tests {
    use super::*;

    #[test]
    fn test_decode() {
        let dict = CharDictionary::from_chars(vec![
            "".to_string(), // blank
            "a".to_string(),
            "b".to_string(),
            "c".to_string(),
        ]);
        assert_eq!(dict.num_classes(), 4);
        assert_eq!(dict.decode(&[1, 2, 3]), "abc");
        assert_eq!(dict.decode(&[0, 1, 0, 2]), "ab"); // blanks skipped
        assert_eq!(dict.decode(&[]), "");
    }

    #[test]
    fn test_decode_with_score() {
        let dict =
            CharDictionary::from_chars(vec!["".to_string(), "h".to_string(), "i".to_string()]);
        let (text, score) = dict.decode_with_score(&[1, 2], &[0.9, 0.8]);
        assert_eq!(text, "hi");
        assert!((score - 0.85).abs() < 1e-6);
    }
}
