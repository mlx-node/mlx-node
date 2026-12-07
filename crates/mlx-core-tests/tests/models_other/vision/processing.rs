use mlx_core::vision::processing::smart_resize;

#[test]
fn test_smart_resize_normal() {
    // Normal case - within bounds
    let (h, w) = smart_resize(384, 384, 28, 147384, 2822400).unwrap();
    assert_eq!(h % 28, 0);
    assert_eq!(w % 28, 0);
    assert!(h * w >= 147384);
    assert!(h * w <= 2822400);
}

#[test]
fn test_smart_resize_too_small() {
    // Image too small - should be scaled up
    let (h, w) = smart_resize(100, 100, 28, 147384, 2822400).unwrap();
    assert!(h * w >= 147384);
}

#[test]
fn test_smart_resize_too_large() {
    // Image too large - should be scaled down
    let (h, w) = smart_resize(4000, 4000, 28, 147384, 2822400).unwrap();
    assert!(h * w <= 2822400);
}

#[test]
fn test_smart_resize_aspect_ratio() {
    // Very wide image
    let result = smart_resize(100, 30000, 28, 147384, 2822400);
    // Should fail due to aspect ratio > 200
    assert!(result.is_err());
}

#[test]
fn test_smart_resize_divisibility() {
    // Result should always be divisible by factor
    let (h, w) = smart_resize(500, 700, 28, 147384, 2822400).unwrap();
    assert_eq!(h % 28, 0);
    assert_eq!(w % 28, 0);
}

#[test]
fn test_smart_resize_zero_height() {
    // Zero height should return error, not panic
    let result = smart_resize(0, 100, 28, 147384, 2822400);
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(err.to_string().contains("height must be positive"));
}

#[test]
fn test_smart_resize_zero_width() {
    // Zero width should return error, not panic
    let result = smart_resize(100, 0, 28, 147384, 2822400);
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(err.to_string().contains("width must be positive"));
}

#[test]
fn test_smart_resize_zero_factor() {
    // Zero factor should return error, not panic
    let result = smart_resize(100, 100, 0, 147384, 2822400);
    assert!(result.is_err());
    let err = result.unwrap_err();
    assert!(err.to_string().contains("factor must be positive"));
}

#[test]
fn test_smart_resize_negative_inputs() {
    // Negative values should also return errors
    assert!(smart_resize(-100, 100, 28, 147384, 2822400).is_err());
    assert!(smart_resize(100, -100, 28, 147384, 2822400).is_err());
    assert!(smart_resize(100, 100, -28, 147384, 2822400).is_err());
}
