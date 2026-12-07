use mlx_core::models::pp_text_det::postprocessing::{connected_components, postprocess_db};

mod tests {
    use super::*;

    #[test]
    fn test_connected_components_simple() {
        // 4x4 binary image with two components (no diagonal connection between them)
        #[rustfmt::skip]
        let binary = vec![
            true,  true,  false, false,
            true,  false, false, false,
            false, false, true,  true,
            false, false, true,  true,
        ];
        let labels = connected_components(&binary, 4, 4);
        // First component (top-left L-shape) should have same label
        assert_eq!(labels[0], labels[1]);
        assert_eq!(labels[0], labels[4]);
        // Second component (bottom-right square) should have same label
        assert_eq!(labels[10], labels[11]);
        assert_eq!(labels[10], labels[14]);
        assert_eq!(labels[10], labels[15]);
        // Two components should have different labels
        assert_ne!(labels[0], labels[10]);
        // Background should be 0
        assert_eq!(labels[2], 0);
    }

    #[test]
    fn test_connected_components_8_connectivity() {
        // 3x3 binary image where pixels are only connected diagonally.
        // With 4-connectivity these would be separate; with 8-connectivity
        // they should be the same component.
        #[rustfmt::skip]
        let binary = vec![
            true,  false, false,
            false, true,  false,
            false, false, true,
        ];
        let labels = connected_components(&binary, 3, 3);
        // All three diagonal pixels should be in the same component (8-connected)
        assert_ne!(labels[0], 0);
        assert_eq!(labels[0], labels[4]); // (0,0) and (1,1)
        assert_eq!(labels[0], labels[8]); // (0,0) and (2,2)
    }

    #[test]
    fn test_postprocess_empty() {
        let prob_map = vec![0.0f32; 100];
        let boxes = postprocess_db(
            &prob_map, 10, 10, 100, 100, 10, 10, 0.3, 0.6, 1.5, 1000, 3.0,
        );
        assert!(boxes.is_empty());
    }

    #[test]
    fn test_postprocess_single_box() {
        let mut prob_map = vec![0.0f32; 400]; // 20x20
        // Place a high-probability region
        for y in 5..15 {
            for x in 5..15 {
                prob_map[y * 20 + x] = 0.9;
            }
        }
        let boxes = postprocess_db(
            &prob_map, 20, 20, 200, 200, 20, 20, 0.3, 0.6, 1.5, 1000, 3.0,
        );
        assert!(!boxes.is_empty());
        assert!(boxes[0].score > 0.8);
    }
}
