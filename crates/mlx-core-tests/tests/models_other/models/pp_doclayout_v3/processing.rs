use mlx_core::models::pp_doclayout_v3::processing::PPDocLayoutV3ImageProcessor;

mod tests {
    use super::*;

    #[test]
    fn test_image_processor_creation() {
        let processor = PPDocLayoutV3ImageProcessor::new();
        assert_eq!(processor.target_height, 800);
        assert_eq!(processor.target_width, 800);
    }
}
