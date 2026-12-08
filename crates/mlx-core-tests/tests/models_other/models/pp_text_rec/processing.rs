use mlx_core::models::pp_text_rec::processing::TextRecImageProcessor;

mod tests {
    use super::*;

    #[test]
    fn test_processor_creation() {
        let proc = TextRecImageProcessor::new(48, 960);
        assert_eq!(proc.target_height, 48);
        assert_eq!(proc.max_width, 960);
    }

    #[test]
    fn test_compute_resized_width_narrow() {
        let proc = TextRecImageProcessor::new(48, 960);
        // Image 100x48 (ratio=2.08), new_w = ceil(48*100/48) = 100
        assert_eq!(proc.compute_resized_width(100, 48, 960), 100);
    }

    #[test]
    fn test_compute_resized_width_wide() {
        let proc = TextRecImageProcessor::new(48, 960);
        // Image 2000x48 (ratio=41.67), new_w = ceil(48*2000/48) = 2000 -> clamped to 960
        assert_eq!(proc.compute_resized_width(2000, 48, 960), 960);
    }

    #[test]
    fn test_compute_resized_width_tall() {
        let proc = TextRecImageProcessor::new(48, 960);
        // Image 320x96 (ratio=3.33), new_w = ceil(48*3.33) = 160
        assert_eq!(proc.compute_resized_width(320, 96, 960), 160);
    }
}
