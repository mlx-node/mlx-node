use mlx_core::models::pp_text_det::processing::{LimitType, TextDetImageProcessor};

mod tests {
    use super::*;

    #[test]
    fn test_processor_creation() {
        let proc = TextDetImageProcessor::new();
        assert_eq!(proc.limit_side_len, 960);
        assert_eq!(proc.limit_type, LimitType::Max);
    }

    #[test]
    fn test_processor_with_config() {
        let proc = TextDetImageProcessor::with_config(960, LimitType::Max);
        assert_eq!(proc.limit_side_len, 960);
        assert_eq!(proc.limit_type, LimitType::Max);
    }

    #[test]
    fn test_compute_ratio_max_type() {
        let proc = TextDetImageProcessor::with_config(960, LimitType::Max);
        // Image 1920x1080: max=1920 > 960, ratio = 960/1920 = 0.5
        let ratio = proc.compute_ratio(1080, 1920);
        assert!((ratio - 0.5).abs() < 1e-6);
        // Image 640x480: max=640 < 960, ratio = 1.0
        let ratio = proc.compute_ratio(480, 640);
        assert!((ratio - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_compute_ratio_min_type() {
        let proc = TextDetImageProcessor::with_config(736, LimitType::Min);
        // Image 1920x1080: min=1080 > 736, ratio = 1.0
        let ratio = proc.compute_ratio(1080, 1920);
        assert!((ratio - 1.0).abs() < 1e-6);
        // Image 640x480: min=480 < 736, ratio = 736/480
        let ratio = proc.compute_ratio(480, 640);
        assert!((ratio - 736.0 / 480.0).abs() < 1e-6);
        // Image 320x240: min=240 < 736, ratio = 736/240
        let ratio = proc.compute_ratio(240, 320);
        assert!((ratio - 736.0 / 240.0).abs() < 1e-6);
    }
}
