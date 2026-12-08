use mlx_core::models::pp_doc_ori::processing::correction_angle;

mod tests {
    use super::*;

    #[test]
    fn test_correction_angle() {
        assert_eq!(correction_angle(0), 0);
        assert_eq!(correction_angle(90), 270);
        assert_eq!(correction_angle(180), 180);
        assert_eq!(correction_angle(270), 90);
    }
}
