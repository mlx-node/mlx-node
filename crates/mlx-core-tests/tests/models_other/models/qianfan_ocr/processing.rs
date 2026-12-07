use image::{DynamicImage, GenericImageView};

use mlx_core::array::DType;
use mlx_core::models::qianfan_ocr::config::QianfanOCRConfig;
use mlx_core::models::qianfan_ocr::processing::{
    QianfanImageProcessor, dynamic_preprocess, find_closest_aspect_ratio,
};

mod tests {
    use super::*;

    /// Convert BigInt64Array from shape() to Vec<i64> for easy assertion.
    fn shape_to_vec(shape: napi::bindgen_prelude::BigInt64Array) -> Vec<i64> {
        shape.as_ref().to_vec()
    }

    // -- find_closest_aspect_ratio tests --

    #[test]
    fn test_find_closest_aspect_ratio_square() {
        // 1:1 image -> should pick (1, 1) since target ratio 1/1 = 1.0 matches exactly
        let (rows, cols) = find_closest_aspect_ratio(1.0, 1, 12, 448, 448, 448);
        assert_eq!((rows, cols), (1, 1));
    }

    #[test]
    fn test_find_closest_aspect_ratio_landscape_2_1() {
        // 2:1 landscape -> target ratio 2.0 -> best is (1, 2) since 2/1 = 2.0
        let (rows, cols) = find_closest_aspect_ratio(2.0, 1, 12, 448, 896, 448);
        assert_eq!(cols as f64 / rows as f64, 2.0);
        assert_eq!((rows, cols), (1, 2));
    }

    #[test]
    fn test_find_closest_aspect_ratio_portrait_1_3() {
        // 1:3 portrait -> aspect_ratio = 1/3 ≈ 0.333
        // Best should be (3, 1) since 1/3 = 0.333
        let (rows, cols) = find_closest_aspect_ratio(1.0 / 3.0, 1, 12, 448, 448, 1344);
        assert_eq!((rows, cols), (3, 1));
    }

    #[test]
    fn test_find_closest_aspect_ratio_extreme_wide() {
        // Very wide: 10:1 aspect ratio
        // Max tiles = 12, so best could be (1, 10), (1, 11), (1, 12), (2, 5), (2, 6), etc.
        // (1, 10) gives ratio 10.0 — exact match
        let (rows, cols) = find_closest_aspect_ratio(10.0, 1, 12, 448, 4480, 448);
        assert_eq!((rows, cols), (1, 10));
    }

    #[test]
    fn test_find_closest_aspect_ratio_extreme_tall() {
        // Very tall: 1:10 aspect ratio = 0.1
        // (10, 1) gives ratio 1/10 = 0.1 — exact match
        let (rows, cols) = find_closest_aspect_ratio(0.1, 1, 12, 448, 448, 4480);
        assert_eq!((rows, cols), (10, 1));
    }

    #[test]
    fn test_find_closest_aspect_ratio_4_3() {
        // 4:3 aspect ratio ≈ 1.333
        // Candidates: (3, 4) -> 4/3 = 1.333 — exact match
        let (rows, cols) = find_closest_aspect_ratio(4.0 / 3.0, 1, 12, 448, 1200, 900);
        assert_eq!(cols as f64 / rows as f64, 4.0 / 3.0);
    }

    #[test]
    fn test_find_closest_aspect_ratio_min_num_respected() {
        // With min_num = 1, a tiny image should still get (1,1)
        let (rows, cols) = find_closest_aspect_ratio(1.0, 1, 12, 448, 100, 100);
        assert!(rows * cols >= 1);
    }

    #[test]
    fn test_find_closest_aspect_ratio_tie_break_area() {
        // When two ratios tie, the one whose area covers more of the original wins.
        // 1.5 aspect ratio: (2, 3) -> 3/2 = 1.5, (4, 6) -> 6/4 = 1.5
        // Both match exactly. For a large image, the larger grid should win.
        let (rows, cols) = find_closest_aspect_ratio(1.5, 1, 12, 448, 2000, 1333);
        // Both (2,3) and (4,6) are 1.5 — area decides
        // Original area = 2000*1333 = 2,666,000
        // (2,3) grid area = 6 * 448^2 = 1,203,264 -> 0.5 * 1,203,264 = 601,632 < 2,666,000 -> upgrade
        // (4,6) would have product 24 which exceeds max_num=12, so (2,3) is the largest valid match
        assert_eq!(cols as f64 / rows as f64, 1.5);
    }

    // -- dynamic_preprocess tests --

    #[test]
    fn test_dynamic_preprocess_exact_single_tile() {
        // 448x448 image -> (1,1) grid -> 1 tile, no thumbnail (only 1 tile)
        let img = DynamicImage::new_rgb8(448, 448);
        let tiles = dynamic_preprocess(&img, 1, 12, 448, true);
        // 1 tile, thumbnail not added because tiles.len() == 1
        assert_eq!(tiles.len(), 1);
        let (w, h) = tiles[0].dimensions();
        assert_eq!((w, h), (448, 448));
    }

    #[test]
    fn test_dynamic_preprocess_landscape_with_thumbnail() {
        // 896x448 image -> aspect 2.0 -> (1,2) grid -> 2 tiles + 1 thumbnail = 3
        let img = DynamicImage::new_rgb8(896, 448);
        let tiles = dynamic_preprocess(&img, 1, 12, 448, true);
        assert_eq!(tiles.len(), 3); // 2 tiles + 1 thumbnail
        for tile in &tiles {
            let (w, h) = tile.dimensions();
            assert_eq!((w, h), (448, 448));
        }
    }

    #[test]
    fn test_dynamic_preprocess_no_thumbnail() {
        // Same image but use_thumbnail = false -> 2 tiles only
        let img = DynamicImage::new_rgb8(896, 448);
        let tiles = dynamic_preprocess(&img, 1, 12, 448, false);
        assert_eq!(tiles.len(), 2);
    }

    #[test]
    fn test_dynamic_preprocess_portrait() {
        // 448x1344 image -> aspect 1/3 -> (3,1) grid -> 3 tiles + thumbnail = 4
        let img = DynamicImage::new_rgb8(448, 1344);
        let tiles = dynamic_preprocess(&img, 1, 12, 448, true);
        assert_eq!(tiles.len(), 4); // 3 tiles + 1 thumbnail
    }

    #[test]
    fn test_dynamic_preprocess_small_image_upscaled() {
        // Small 100x100 image -> aspect 1.0 -> (1,1) -> 1 tile, no thumbnail
        let img = DynamicImage::new_rgb8(100, 100);
        let tiles = dynamic_preprocess(&img, 1, 12, 448, true);
        assert_eq!(tiles.len(), 1);
        let (w, h) = tiles[0].dimensions();
        assert_eq!((w, h), (448, 448));
    }

    #[test]
    fn test_dynamic_preprocess_tile_dimensions() {
        // 2x2 grid -> 4 tiles, all must be exactly image_size x image_size
        let img = DynamicImage::new_rgb8(896, 896);
        let tiles = dynamic_preprocess(&img, 1, 12, 448, false);
        // aspect 1.0 -> (1,1) or could be (2,2) depending on area tie-break
        // (1,1) ratio=1.0, (2,2) ratio=1.0 — tie, area decides
        // original 896*896 = 802,816. (2,2) grid_area = 4*448^2 = 802,816.
        // 0.5 * 802,816 = 401,408 < 802,816 -> pick (2,2)
        assert_eq!(tiles.len(), 4);
        for tile in &tiles {
            let (w, h) = tile.dimensions();
            assert_eq!((w, h), (448, 448));
        }
    }

    // -- QianfanImageProcessor tests --

    #[test]
    fn test_processor_from_config() {
        let config = QianfanOCRConfig::default();
        let processor = QianfanImageProcessor::new(&config);
        assert_eq!(processor.image_size, 448);
        assert_eq!(processor.min_dynamic_patch, 1);
        assert_eq!(processor.max_dynamic_patch, 12);
        assert!(processor.use_thumbnail);
        assert_eq!(processor.mean, [0.485, 0.456, 0.406]);
        assert_eq!(processor.std, [0.229, 0.224, 0.225]);
    }

    #[test]
    fn test_process_synthetic_image() {
        // Create a minimal valid PNG in memory
        let img = DynamicImage::new_rgb8(448, 448);
        let mut png_bytes: Vec<u8> = Vec::new();
        img.write_to(
            &mut std::io::Cursor::new(&mut png_bytes),
            image::ImageFormat::Png,
        )
        .unwrap();

        let config = QianfanOCRConfig::default();
        let processor = QianfanImageProcessor::new(&config);
        let result = processor.process(&png_bytes).unwrap();

        // 448x448 -> 1 tile (no thumbnail for single tile)
        assert_eq!(result.num_tiles, 1);
        assert_eq!(
            shape_to_vec(result.pixel_values.shape().unwrap()),
            vec![1, 448, 448, 3]
        ); // NHWC
    }

    #[test]
    fn test_process_landscape_image() {
        // 896x448 -> should produce 3 tiles (2 grid + 1 thumbnail)
        let img = DynamicImage::new_rgb8(896, 448);
        let mut png_bytes: Vec<u8> = Vec::new();
        img.write_to(
            &mut std::io::Cursor::new(&mut png_bytes),
            image::ImageFormat::Png,
        )
        .unwrap();

        let config = QianfanOCRConfig::default();
        let processor = QianfanImageProcessor::new(&config);
        let result = processor.process(&png_bytes).unwrap();

        assert_eq!(result.num_tiles, 3);
        assert_eq!(
            shape_to_vec(result.pixel_values.shape().unwrap()),
            vec![3, 448, 448, 3]
        );
    }

    #[test]
    fn test_process_invalid_bytes() {
        let config = QianfanOCRConfig::default();
        let processor = QianfanImageProcessor::new(&config);
        let result = processor.process(b"not an image");
        assert!(result.is_err());
    }

    #[test]
    fn test_process_many() {
        let img1 = DynamicImage::new_rgb8(448, 448);
        let img2 = DynamicImage::new_rgb8(896, 448);

        let mut bytes1: Vec<u8> = Vec::new();
        img1.write_to(
            &mut std::io::Cursor::new(&mut bytes1),
            image::ImageFormat::Png,
        )
        .unwrap();

        let mut bytes2: Vec<u8> = Vec::new();
        img2.write_to(
            &mut std::io::Cursor::new(&mut bytes2),
            image::ImageFormat::Png,
        )
        .unwrap();

        let config = QianfanOCRConfig::default();
        let processor = QianfanImageProcessor::new(&config);
        let results = processor
            .process_many(&[bytes1.as_slice(), bytes2.as_slice()])
            .unwrap();

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].num_tiles, 1); // 448x448 -> 1 tile
        assert_eq!(results[1].num_tiles, 3); // 896x448 -> 2+1 tiles
    }

    #[test]
    fn test_process_output_dtype() {
        let img = DynamicImage::new_rgb8(448, 448);
        let mut png_bytes: Vec<u8> = Vec::new();
        img.write_to(
            &mut std::io::Cursor::new(&mut png_bytes),
            image::ImageFormat::Png,
        )
        .unwrap();

        let config = QianfanOCRConfig::default();
        let processor = QianfanImageProcessor::new(&config);
        let result = processor.process(&png_bytes).unwrap();

        // Should be bf16
        let dtype = result.pixel_values.dtype().unwrap();
        assert_eq!(dtype, DType::BFloat16);
    }
}
