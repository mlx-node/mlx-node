use mlx_core::models::paddleocr_vl::processing::ImageProcessor;

mod tests {
    use super::*;

    #[test]
    fn test_image_processor() {
        let processor = ImageProcessor::new(None);
        assert_eq!(processor.resize_factor(), 28); // 14 * 2
    }
}
