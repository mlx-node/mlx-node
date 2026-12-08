use std::sync::OnceLock;

use mlx_core::array::{DType, MxArray};
use mlx_core::models::pp_doclayout_v3::model::{generate_anchors, get_or_compute_anchors};

mod tests {
    use super::*;

    #[test]
    fn test_generate_anchors() {
        let shapes = vec![(100, 100), (50, 50), (25, 25)];
        let (anchors, valid_mask) = generate_anchors(&shapes, 0.05).unwrap();

        let a_shape: Vec<i64> = anchors.shape().unwrap().as_ref().to_vec();
        let total = 100 * 100 + 50 * 50 + 25 * 25;
        assert_eq!(a_shape, vec![1, total, 4]);

        let v_shape: Vec<i64> = valid_mask.shape().unwrap().as_ref().to_vec();
        assert_eq!(v_shape, vec![1, total, 1]);
    }

    /// Regression test for the anchor cache: simulates two `detect()` calls (as
    /// would happen for two different images, both resized to the fixed 800x800
    /// target so `spatial_shapes_list` is identical) and asserts:
    /// 1. The second call reuses the exact same cached MLX arrays (proving
    ///    `generate_anchors` was not invoked again on cache hit), and
    /// 2. The cached values are byte-for-byte identical to a fresh, uncached
    ///    `generate_anchors` computation, so caching introduces no drift in the
    ///    layout results.
    #[test]
    fn test_anchor_cache_reuses_across_calls_without_drift() {
        let shapes = vec![(100, 100), (50, 50), (25, 25)];
        let cache: OnceLock<(MxArray, MxArray)> = OnceLock::new();

        // First "detect() call": cache is empty, computes and stores.
        let (anchors1, valid1) = get_or_compute_anchors(&cache, &shapes, 0.05).unwrap();
        // Second "detect() call" for a different image, same fixed target shapes.
        let (anchors2, valid2) = get_or_compute_anchors(&cache, &shapes, 0.05).unwrap();

        // Same underlying MLX array handle reused on cache hit.
        assert_eq!(anchors1.as_raw_ptr(), anchors2.as_raw_ptr());
        assert_eq!(valid1.as_raw_ptr(), valid2.as_raw_ptr());

        // Cached values match a fresh, uncached computation exactly.
        let (fresh_anchors, fresh_valid) = generate_anchors(&shapes, 0.05).unwrap();
        assert_eq!(
            anchors1.to_float32().unwrap().to_vec(),
            fresh_anchors.to_float32().unwrap().to_vec()
        );
        let cached_valid_f32 = valid1.astype(DType::Float32).unwrap().to_float32().unwrap();
        let fresh_valid_f32 = fresh_valid
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        assert_eq!(cached_valid_f32.to_vec(), fresh_valid_f32.to_vec());
    }
}
