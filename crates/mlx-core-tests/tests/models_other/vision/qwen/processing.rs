use std::io::Cursor;

use image::{DynamicImage, ImageFormat, RgbImage};
use mlx_core::models::gemma4::image_processor::Gemma4ImageProcessor;
use mlx_core::vision::processing::ImageProcessorConfig;
use mlx_core::vision::qwen::processing::QwenImageProcessor;

// Valid 1x1 GIF89a image with a two-entry global color table.
const ONE_PIXEL_GIF: &[u8] = &[
    0x47, 0x49, 0x46, 0x38, 0x39, 0x61, 0x01, 0x00, 0x01, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00,
    0xff, 0xff, 0xff, 0x21, 0xf9, 0x04, 0x01, 0x00, 0x00, 0x00, 0x00, 0x2c, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x01, 0x00, 0x00, 0x02, 0x02, 0x44, 0x01, 0x00, 0x3b,
];

#[test]
fn qwen35_and_gemma4_processors_accept_gif_bytes() {
    let qwen = QwenImageProcessor::new(Some(ImageProcessorConfig {
        min_pixels: 16 * 16,
        max_pixels: 16 * 16,
        patch_size: 16,
        temporal_patch_size: 2,
        merge_size: 1,
        image_mean: vec![0.5; 3],
        image_std: vec![0.5; 3],
        do_rescale: true,
        do_normalize: true,
    }));
    let qwen_image = qwen
        .process_bytes(ONE_PIXEL_GIF)
        .expect("Qwen3.5 GIF decode");
    assert_eq!(qwen_image.image_grid_thw(), vec![1, 1, 1]);

    let gemma = Gemma4ImageProcessor::new(1, 1, 1);
    let gemma_image = gemma
        .process_bytes(ONE_PIXEL_GIF)
        .expect("Gemma4 GIF decode");
    assert_eq!(gemma_image.num_soft_tokens, 1);
}

fn png(width: u32, height: u32) -> Vec<u8> {
    let image = DynamicImage::ImageRgb8(RgbImage::new(width, height));
    let mut encoded = Cursor::new(Vec::new());
    image
        .write_to(&mut encoded, ImageFormat::Png)
        .expect("encode test PNG");
    encoded.into_inner()
}

#[test]
fn cpu_geometry_plan_matches_real_processing_grids() {
    let processor = QwenImageProcessor::new(Some(ImageProcessorConfig {
        min_pixels: 32 * 32,
        max_pixels: 64 * 64,
        patch_size: 16,
        temporal_patch_size: 2,
        merge_size: 2,
        image_mean: vec![0.5; 3],
        image_std: vec![0.5; 3],
        do_rescale: true,
        do_normalize: true,
    }));
    let wide = png(64, 32);
    let square = png(32, 32);
    let planned = processor
        .plan_merged_token_counts(&[&wide, &square], 2)
        .expect("plan image tokens");

    let wide_processed = processor.process_bytes(&wide).expect("process wide image");
    let square_processed = processor
        .process_bytes(&square)
        .expect("process square image");

    assert_eq!(wide_processed.image_grid_thw(), vec![1, 2, 4]);
    assert_eq!(square_processed.image_grid_thw(), vec![1, 2, 2]);
    assert_eq!(planned, vec![2, 1]);
}

#[test]
fn process_rgb_matches_encoded_png() {
    let processor = QwenImageProcessor::new(Some(ImageProcessorConfig {
        min_pixels: 32 * 32,
        max_pixels: 64 * 64,
        patch_size: 16,
        temporal_patch_size: 2,
        merge_size: 2,
        image_mean: vec![0.5; 3],
        image_std: vec![0.5; 3],
        do_rescale: true,
        do_normalize: true,
    }));
    let mut rgb = RgbImage::new(64, 32);
    for (x, y, p) in rgb.enumerate_pixels_mut() {
        *p = image::Rgb([(x * 3) as u8, (y * 7) as u8, ((x + y) * 5) as u8]);
    }
    let mut encoded = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(rgb.clone())
        .write_to(&mut encoded, ImageFormat::Png)
        .expect("encode PNG");
    let from_png = processor
        .process_bytes(&encoded.into_inner())
        .expect("process PNG");
    let from_rgb = processor.process_rgb_image(&rgb).expect("process RGB");

    assert_eq!(from_png.image_grid_thw(), from_rgb.image_grid_thw());
    assert_eq!(
        from_png.pixel_values().to_float32().unwrap().as_ref(),
        from_rgb.pixel_values().to_float32().unwrap().as_ref()
    );

    let batch = processor
        .process_many_rgb(&[rgb.clone(), rgb])
        .expect("process many RGB");
    assert_eq!(
        batch.grid_thw().to_int32().unwrap().as_ref(),
        &[1, 2, 4, 1, 2, 4]
    );
}

#[test]
fn plan_grid_thw_matches_process_rgb_image() -> napi::Result<()> {
    let processor = QwenImageProcessor::new(Some(ImageProcessorConfig {
        min_pixels: 32 * 32,
        max_pixels: 64 * 64,
        patch_size: 16,
        temporal_patch_size: 2,
        merge_size: 2,
        image_mean: vec![0.5; 3],
        image_std: vec![0.5; 3],
        do_rescale: true,
        do_normalize: true,
    }));
    let rgb = RgbImage::new(64, 32);
    let planned = processor.plan_grid_thw(rgb.width(), rgb.height())?;
    let processed = processor.process_rgb_image(&rgb)?;
    assert_eq!(planned.as_slice(), processed.image_grid_thw().as_slice());
    Ok(())
}

fn patterned_rgb(width: u32, height: u32, seed: u32) -> RgbImage {
    let mut rgb = RgbImage::new(width, height);
    for (x, y, p) in rgb.enumerate_pixels_mut() {
        *p = image::Rgb([
            ((x * 5 + y * 3 + seed * 17) & 0xff) as u8,
            ((x * 7 + y * 11 + seed * 31) & 0xff) as u8,
            ((x * 13 + y * 2 + seed * 43) & 0xff) as u8,
        ]);
    }
    rgb
}

fn encode_png_dynamic(img: &DynamicImage) -> Vec<u8> {
    let mut encoded = Cursor::new(Vec::new());
    img.write_to(&mut encoded, ImageFormat::Png)
        .expect("encode test PNG");
    encoded.into_inner()
}

#[test]
fn process_many_with_decoded_parallel_matches_sequential_and_propagates_errors() {
    use mlx_core::vision::processing::aggregate_processed_images;

    let processor = QwenImageProcessor::new(Some(ImageProcessorConfig {
        min_pixels: 32 * 32,
        max_pixels: 96 * 96,
        patch_size: 16,
        temporal_patch_size: 2,
        merge_size: 2,
        image_mean: vec![0.5; 3],
        image_std: vec![0.5; 3],
        do_rescale: true,
        do_normalize: true,
    }));

    // 4 varied images: RGB8, RGB8 non-square, RGBA8, wide RGB8
    let img0 = DynamicImage::ImageRgb8(patterned_rgb(64, 48, 1));
    let img1 = DynamicImage::ImageRgb8(patterned_rgb(48, 64, 2));
    let mut rgba2 = image::RgbaImage::new(50, 50);
    for (x, y, p) in rgba2.enumerate_pixels_mut() {
        *p = image::Rgba([
            ((x * 9 + y) & 0xff) as u8,
            ((y * 7 + x) & 0xff) as u8,
            ((x + y * 5) & 0xff) as u8,
            255,
        ]);
    }
    let img2 = DynamicImage::ImageRgba8(rgba2);
    let img3 = DynamicImage::ImageRgb8(patterned_rgb(96, 32, 4));

    let raw0 = encode_png_dynamic(&img0);
    let raw1 = encode_png_dynamic(&img1);
    let raw2 = encode_png_dynamic(&img2);
    let raw3 = encode_png_dynamic(&img3);

    // Sequential reference via single-image APIs + aggregate_processed_images
    let seq = aggregate_processed_images(vec![
        processor.process_bytes(&raw0).unwrap(),
        processor.process_bytes(&raw1).unwrap(),
        processor.process_bytes(&raw2).unwrap(),
        processor.process_bytes(&raw3).unwrap(),
    ])
    .unwrap();
    let seq_pixels: Vec<f32> = seq.pixel_values().to_float32().unwrap().to_vec();
    let seq_shape: Vec<i64> = seq.pixel_values().shape().unwrap().to_vec();
    let seq_grid: Vec<i32> = seq.grid_thw().to_int32().unwrap().to_vec();

    let assert_matches_seq = |actual: &mlx_core::vision::processing::ProcessedImages,
                              label: &str| {
        assert_eq!(
            actual.pixel_values().shape().unwrap().as_ref(),
            seq_shape.as_slice(),
            "{label}: shape mismatch"
        );
        assert_eq!(
            actual.pixel_values().to_float32().unwrap().as_ref(),
            seq_pixels.as_slice(),
            "{label}: pixel values must be bit-identical to sequential processing"
        );
        let actual_grid: Vec<i32> = actual.grid_thw().to_int32().unwrap().to_vec();
        assert_eq!(actual_grid, seq_grid, "{label}: grid_thw mismatch");
        let actual_raw_flat: Vec<i32> = actual
            .grids_thw_raw()
            .iter()
            .flat_map(|g| g.iter().copied())
            .collect();
        assert_eq!(
            actual_raw_flat, actual_grid,
            "{label}: grids_thw_raw mismatch"
        );
        assert_eq!(
            actual.grids_thw_raw(),
            seq.grids_thw_raw(),
            "{label}: grids_thw_raw vs seq"
        );
    };

    // 1. All-predecoded multi-image batch (exercises parallel worker-thread path).
    // Empty raw slices prove raw bytes are untouched when decoded images are provided.
    let all_decoded_par = processor
        .process_many_with_decoded(vec![
            (&[][..], Some(img0.clone())),
            (&[][..], Some(img1.clone())),
            (&[][..], Some(img2.clone())),
            (&[][..], Some(img3.clone())),
        ])
        .unwrap();
    assert_matches_seq(&all_decoded_par, "all-predecoded parallel");

    // 2. Mixed Some(DynamicImage) + None raw bytes (falls back to sequential decode
    //    while keeping single upload + CPU grids_thw_raw).
    let mixed_seq = processor
        .process_many_with_decoded(vec![
            (&[][..], Some(img0.clone())),
            (raw1.as_slice(), None),
            (&[][..], Some(img2.clone())),
            (raw3.as_slice(), None),
        ])
        .unwrap();
    assert_matches_seq(&mixed_seq, "mixed sequential fallback");

    // 3. Encoded `process_many` multi-image batch (sequential decode path with
    //    single MxArray upload + CPU grids_thw_raw).
    let encoded_many = processor
        .process_many(&[
            raw0.as_slice(),
            raw1.as_slice(),
            raw2.as_slice(),
            raw3.as_slice(),
        ])
        .unwrap();
    assert_matches_seq(&encoded_many, "encoded process_many sequential");

    // Single-image fast path (no thread spawn) for both APIs
    let single_seq = processor.process_bytes(&raw1).unwrap();
    let expected_single_grid = [[
        single_seq.image_grid_thw()[0],
        single_seq.image_grid_thw()[1],
        single_seq.image_grid_thw()[2],
    ]];
    let single_decoded = processor
        .process_many_with_decoded(vec![(&[][..], Some(img1.clone()))])
        .unwrap();
    assert_eq!(
        single_decoded.pixel_values().to_float32().unwrap().as_ref(),
        single_seq.pixel_values().to_float32().unwrap().as_ref()
    );
    assert_eq!(single_decoded.grids_thw_raw(), &expected_single_grid);

    let single_encoded = processor.process_many(&[raw1.as_slice()]).unwrap();
    assert_eq!(
        single_encoded.pixel_values().to_float32().unwrap().as_ref(),
        single_seq.pixel_values().to_float32().unwrap().as_ref()
    );
    assert_eq!(single_encoded.grids_thw_raw(), &expected_single_grid);

    // Empty input rejected with InvalidArg
    assert!(
        processor
            .process_many_with_decoded(std::iter::empty::<(&[u8], Option<DynamicImage>)>())
            .is_err()
    );
    assert!(processor.process_many(&[]).is_err());

    // Error ordering on the ALL-PREDECODED PARALLEL path:
    // index 1 has zero width (`width must be positive`), index 3 has zero height
    // (`height must be positive`). Parallel execution must deterministically
    // propagate the lowest failing index's error.
    let zero_w = DynamicImage::ImageRgb8(RgbImage::new(0, 10));
    let zero_h = DynamicImage::ImageRgb8(RgbImage::new(10, 0));
    let zero_w_err = processor
        .process_many_with_decoded(vec![(&[][..], Some(zero_w.clone()))])
        .err()
        .expect("0x10 image must fail");
    let zero_h_err = processor
        .process_many_with_decoded(vec![(&[][..], Some(zero_h.clone()))])
        .err()
        .expect("10x0 image must fail");
    assert_ne!(
        zero_w_err.reason, zero_h_err.reason,
        "distinct invalid decoded images must produce distinct errors"
    );

    let par_multi_err_w_first = processor
        .process_many_with_decoded(vec![
            (&[][..], Some(img0.clone())),
            (&[][..], Some(zero_w.clone())),
            (&[][..], Some(img2.clone())),
            (&[][..], Some(zero_h.clone())),
        ])
        .err()
        .expect("parallel batch with multiple invalid decoded images must fail");
    assert_eq!(par_multi_err_w_first.reason, zero_w_err.reason);

    let par_multi_err_h_first = processor
        .process_many_with_decoded(vec![
            (&[][..], Some(img0.clone())),
            (&[][..], Some(zero_h.clone())),
            (&[][..], Some(img2.clone())),
            (&[][..], Some(zero_w)),
        ])
        .err()
        .expect("parallel batch with reversed invalid decoded images must fail");
    assert_eq!(par_multi_err_h_first.reason, zero_h_err.reason);

    // Error propagation & lowest-index ordering on ENCODED `process_many` (sequential path):
    // corrupt bytes vs valid-PNG extreme aspect ratio (> 200:1) have distinct errors.
    let corrupt_bytes: &[u8] = b"not a valid image payload";
    let extreme_aspect_png = png(300, 1);
    let corrupt_err = processor.process_bytes(corrupt_bytes).err().unwrap();
    let aspect_err = processor.process_bytes(&extreme_aspect_png).err().unwrap();
    assert_ne!(
        corrupt_err.reason, aspect_err.reason,
        "corrupt payload and extreme-aspect PNG must produce distinct errors"
    );

    let encoded_corrupt_err = processor
        .process_many(&[
            raw0.as_slice(),
            raw1.as_slice(),
            corrupt_bytes,
            raw3.as_slice(),
        ])
        .err()
        .expect("corrupt image in process_many must fail");
    assert_eq!(encoded_corrupt_err.reason, corrupt_err.reason);

    let encoded_corrupt_first = processor
        .process_many(&[
            raw0.as_slice(),
            corrupt_bytes,
            raw2.as_slice(),
            extreme_aspect_png.as_slice(),
        ])
        .err()
        .expect("process_many with multiple invalid images must fail");
    assert_eq!(encoded_corrupt_first.reason, corrupt_err.reason);

    let encoded_aspect_first = processor
        .process_many(&[
            raw0.as_slice(),
            extreme_aspect_png.as_slice(),
            raw2.as_slice(),
            corrupt_bytes,
        ])
        .err()
        .expect("process_many with reversed invalid images must fail");
    assert_eq!(encoded_aspect_first.reason, aspect_err.reason);

    // Mixed batch (falls back to sequential) also returns lowest failing index's error.
    let mixed_multi_err = processor
        .process_many_with_decoded(vec![
            (&[][..], Some(img0)),
            (corrupt_bytes, None),
            (raw1.as_slice(), None),
            (&[][..], Some(zero_h)),
        ])
        .err()
        .expect("mixed batch with multiple invalid images must fail");
    assert_eq!(mixed_multi_err.reason, corrupt_err.reason);
}

#[test]
fn with_max_pixels_caps_resize_geometry_and_processing() {
    // Default Qwen3.5-VL processor: min_pixels = 147384, max_pixels = 2822400,
    // patch_size = 16, merge_size = 2 (resize factor = 32).
    let base = QwenImageProcessor::new(None);
    let large = png(2048, 2048);

    let (base_grids, base_counts) = base
        .plan_grids_and_token_counts(&[large.as_slice()], 2)
        .expect("base geometry plan");
    let base_pixels = (base_grids[0][1] * 16) as u64 * (base_grids[0][2] * 16) as u64;
    assert!(
        base_pixels > 1024 * 1024,
        "default Qwen3.5-VL max_pixels (2822400) should exceed 1024*1024 for a 2048x2048 image, got {base_pixels}"
    );

    // Cap to upstream pe_core.py IMAGE_MAX_PIXELS = 1024 * 1024.
    let cap = 1024u32 * 1024;
    let capped = base.with_max_pixels(Some(cap));
    let (capped_grids, capped_counts) = capped
        .plan_grids_and_token_counts(&[large.as_slice()], 2)
        .expect("capped geometry plan");
    let capped_pixels = (capped_grids[0][1] * 16) as u64 * (capped_grids[0][2] * 16) as u64;
    assert!(
        capped_pixels <= u64::from(cap),
        "capped resized pixels ({capped_pixels}) must be <= {cap}"
    );
    assert_eq!(capped_grids[0], [1, 64, 64]);
    assert_eq!(capped_counts[0], 1024);
    assert!(capped_counts[0] < base_counts[0]);

    // Real image processing stays 100% consistent with capacity planning.
    let processed = capped
        .process_bytes(&large)
        .expect("process capped large image");
    assert_eq!(processed.image_grid_thw(), vec![1, 64, 64]);

    // `None` and `Some(0)` leave the default cap unchanged.
    assert_eq!(
        base.with_max_pixels(None)
            .plan_grid_thw(2048, 2048)
            .unwrap(),
        base_grids[0]
    );
    assert_eq!(
        base.with_max_pixels(Some(0))
            .plan_grid_thw(2048, 2048)
            .unwrap(),
        base_grids[0]
    );

    // Caps larger than processor default never raise above processor default.
    assert_eq!(
        base.with_max_pixels(Some(10_000_000))
            .plan_grid_thw(2048, 2048)
            .unwrap(),
        base_grids[0]
    );

    // Caps smaller than `min_pixels` clamp up to `min_pixels` so resize stays valid.
    let tiny_cap = base.with_max_pixels(Some(100));
    let tiny_grid = tiny_cap.plan_grid_thw(2048, 2048).unwrap();
    let tiny_pixels = (tiny_grid[1] * 16) as i32 * (tiny_grid[2] * 16) as i32;
    assert!(tiny_pixels > 0 && tiny_pixels <= 147384);
}
