use std::io::Cursor;

use image::{DynamicImage, ImageFormat, RgbImage};
use mlx_core::models::gemma4::image_processor::Gemma4ImageProcessor;
use mlx_core::vision::processing::ImageProcessorConfig;
use mlx_core::vision::qwen::processing::{
    QwenImageProcessor, parallel_raw_decode_workers_for_test,
};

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

    // 3. Encoded `process_many` multi-image batch (parallel bounded-memory
    //    decode path with single MxArray upload + CPU grids_thw_raw).
    let encoded_many = processor
        .process_many(&[
            raw0.as_slice(),
            raw1.as_slice(),
            raw2.as_slice(),
            raw3.as_slice(),
        ])
        .unwrap();
    assert_matches_seq(&encoded_many, "encoded process_many parallel");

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

    // Error propagation & lowest-index ordering on ENCODED `process_many`:
    // both corrupt bytes (falls back to sequential) and valid-PNG extreme
    // aspect ratios (> 200:1, exercises the parallel worker path) must
    // deterministically propagate the lowest failing index's error.
    let corrupt_bytes: &[u8] = b"not a valid image payload";
    let extreme_aspect_png = png(300, 1);
    let extreme_aspect_tall_png = png(1, 400);
    let corrupt_err = processor.process_bytes(corrupt_bytes).err().unwrap();
    let aspect_err = processor.process_bytes(&extreme_aspect_png).err().unwrap();
    let aspect_tall_err = processor
        .process_bytes(&extreme_aspect_tall_png)
        .err()
        .unwrap();
    assert_ne!(
        corrupt_err.reason, aspect_err.reason,
        "corrupt payload and extreme-aspect PNG must produce distinct errors"
    );
    assert_ne!(
        aspect_err.reason, aspect_tall_err.reason,
        "distinct extreme-aspect PNGs must produce distinct errors"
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

    // Parallel encoded decode error ordering (all PNG headers valid -> workers run in parallel).
    let encoded_par_wide_first = processor
        .process_many(&[
            raw0.as_slice(),
            extreme_aspect_png.as_slice(),
            raw2.as_slice(),
            extreme_aspect_tall_png.as_slice(),
        ])
        .err()
        .expect("parallel encoded process_many with two invalid aspect PNGs must fail");
    assert_eq!(encoded_par_wide_first.reason, aspect_err.reason);

    let encoded_par_tall_first = processor
        .process_many(&[
            raw0.as_slice(),
            extreme_aspect_tall_png.as_slice(),
            raw2.as_slice(),
            extreme_aspect_png.as_slice(),
        ])
        .err()
        .expect("parallel encoded process_many with reversed invalid aspect PNGs must fail");
    assert_eq!(encoded_par_tall_first.reason, aspect_tall_err.reason);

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
    let tiny_pixels = (tiny_grid[1] * 16) * (tiny_grid[2] * 16);
    assert!(tiny_pixels > 0 && tiny_pixels <= 147384);
}

fn png_crc32(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn png_ihdr(width: u32, height: u32, bit_depth: u8, color_type: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(33);
    out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    out.extend_from_slice(&13u32.to_be_bytes());
    let mut ihdr = Vec::with_capacity(17);
    ihdr.extend_from_slice(b"IHDR");
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(bit_depth);
    ihdr.push(color_type);
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    let crc = png_crc32(&ihdr);
    out.extend_from_slice(&ihdr);
    out.extend_from_slice(&crc.to_be_bytes());
    out
}

#[test]
fn parallel_raw_decode_workers_budgets_16bit_png_bpp() {
    let default_proc = QwenImageProcessor::new(None);
    let capped_1024 = default_proc.with_max_pixels(Some(1024 * 1024));
    let no_resize_4096 = QwenImageProcessor::new(Some(ImageProcessorConfig {
        min_pixels: 32 * 32,
        max_pixels: 4096 * 4096,
        patch_size: 16,
        temporal_patch_size: 2,
        merge_size: 2,
        image_mean: vec![0.5; 3],
        image_std: vec![0.5; 3],
        do_rescale: true,
        do_normalize: true,
    }));

    // Codex R3-#4 regression: two 4096x4096 16-bit gray-alpha PNGs resized to
    // ~1024x1024 allocate decoded 64 MiB + vertical_sample Rgba32FImage
    // (4096*1024*16 = 64 MiB) + resized 4 MiB = 132 MiB > 128 MiB -> 1 worker!
    let gray_alpha16_4096 = png_ihdr(4096, 4096, 16, 4);
    assert_eq!(
        parallel_raw_decode_workers_for_test(
            &capped_1024,
            &[&gray_alpha16_4096, &gray_alpha16_4096]
        ),
        1
    );
    assert_eq!(
        parallel_raw_decode_workers_for_test(
            &capped_1024,
            &[
                &gray_alpha16_4096,
                &gray_alpha16_4096,
                &gray_alpha16_4096,
                &gray_alpha16_4096
            ]
        ),
        1
    );
    // Under the default Qwen3.5-VL processor (dst 1664x1664), vertical_sample
    // is even larger (4096*1664*16 = 104 MiB, total ~178.6 MiB) -> 1 worker.
    assert_eq!(
        parallel_raw_decode_workers_for_test(
            &default_proc,
            &[&gray_alpha16_4096, &gray_alpha16_4096]
        ),
        1
    );

    // 4096x4096 16-bit grayscale, 8-bit RGBA, 16-bit RGB, and 16-bit RGBA all
    // exceed 128 MiB once resize workspace is included -> 1 worker.
    let gray16_4096 = png_ihdr(4096, 4096, 16, 0);
    let rgba8_4096 = png_ihdr(4096, 4096, 8, 6);
    let rgb16_4096 = png_ihdr(4096, 4096, 16, 2);
    let rgba16_4096 = png_ihdr(4096, 4096, 16, 6);
    for raw in [&gray16_4096, &rgba8_4096, &rgb16_4096, &rgba16_4096] {
        assert_eq!(
            parallel_raw_decode_workers_for_test(&capped_1024, &[raw, raw]),
            1
        );
        assert_eq!(
            parallel_raw_decode_workers_for_test(&default_proc, &[raw, raw, raw, raw]),
            1
        );
    }

    // Normal 1024x1024 8-bit PNGs get full 4-worker parallelism both when
    // exact-size (resize skipped: 4 MiB) and when resized (e.g. 1024x1020 ->
    // 1024x1024: ~4 MiB + 16 MiB + 4 MiB = ~24 MiB -> 4 workers).
    let rgba8_1024_exact = png_ihdr(1024, 1024, 8, 6);
    let rgba8_1024_resized = png_ihdr(1024, 1020, 8, 6);
    assert_eq!(
        parallel_raw_decode_workers_for_test(
            &capped_1024,
            &[
                &rgba8_1024_exact,
                &rgba8_1024_exact,
                &rgba8_1024_exact,
                &rgba8_1024_exact
            ]
        ),
        4
    );
    assert_eq!(
        parallel_raw_decode_workers_for_test(
            &capped_1024,
            &[
                &rgba8_1024_resized,
                &rgba8_1024_resized,
                &rgba8_1024_resized,
                &rgba8_1024_resized
            ]
        ),
        4
    );
    assert_eq!(
        parallel_raw_decode_workers_for_test(
            &default_proc,
            &[
                &rgba8_1024_resized,
                &rgba8_1024_resized,
                &rgba8_1024_resized,
                &rgba8_1024_resized
            ]
        ),
        4
    );

    // 2048x2048 resized to 1024x1024 (`capped_1024`):
    // - 8-bit RGBA: 16 MiB + 32 MiB + 4 MiB = 52 MiB -> 2 workers.
    // - 16-bit RGBA: 32 MiB + 32 MiB + 8 MiB = 72 MiB -> 1 worker.
    let rgba8_2048 = png_ihdr(2048, 2048, 8, 6);
    let rgba16_2048 = png_ihdr(2048, 2048, 16, 6);
    assert_eq!(
        parallel_raw_decode_workers_for_test(
            &capped_1024,
            &[&rgba8_2048, &rgba8_2048, &rgba8_2048, &rgba8_2048]
        ),
        2
    );
    assert_eq!(
        parallel_raw_decode_workers_for_test(
            &capped_1024,
            &[&rgba16_2048, &rgba16_2048, &rgba16_2048, &rgba16_2048]
        ),
        1
    );

    // 1500x1500 resized to 1024x1024 (`capped_1024`):
    // - 8-bit RGBA: ~8.6 + ~23.4 + 4 = ~36.0 MiB -> 3 workers.
    // - 16-bit RGBA: ~17.2 + ~23.4 + 8 = ~48.6 MiB -> 2 workers.
    let rgba8_1500 = png_ihdr(1500, 1500, 8, 6);
    let rgba16_1500 = png_ihdr(1500, 1500, 16, 6);
    assert_eq!(
        parallel_raw_decode_workers_for_test(
            &capped_1024,
            &[&rgba8_1500, &rgba8_1500, &rgba8_1500, &rgba8_1500]
        ),
        3
    );
    assert_eq!(
        parallel_raw_decode_workers_for_test(
            &capped_1024,
            &[&rgba16_1500, &rgba16_1500, &rgba16_1500, &rgba16_1500]
        ),
        2
    );

    // When source dimensions already match planned dimensions (no resize),
    // resize workspace is 0: 4096x4096 8-bit RGBA is 64 MiB (2 workers),
    // while 4096x4096 16-bit RGBA is 128 MiB (1 worker).
    assert_eq!(
        parallel_raw_decode_workers_for_test(
            &no_resize_4096,
            &[&rgba8_4096, &rgba8_4096, &rgba8_4096, &rgba8_4096]
        ),
        2
    );
    assert_eq!(
        parallel_raw_decode_workers_for_test(&no_resize_4096, &[&rgba16_4096, &rgba16_4096]),
        1
    );

    // Mixed batch uses worst-case image footprint; invalid headers and
    // `plan_geometry` errors (extreme aspect ratio) fall back to 1 worker.
    let small_rgb8 = png_ihdr(64, 64, 8, 2);
    let extreme_aspect = png_ihdr(300, 1, 8, 2);
    assert_eq!(
        parallel_raw_decode_workers_for_test(&capped_1024, &[&small_rgb8, &rgba16_2048]),
        1
    );
    assert_eq!(
        parallel_raw_decode_workers_for_test(
            &capped_1024,
            &[small_rgb8.as_slice(), &b"not a valid image"[..]]
        ),
        1
    );
    assert_eq!(
        parallel_raw_decode_workers_for_test(&capped_1024, &[&small_rgb8, &extreme_aspect]),
        1
    );
    assert_eq!(
        parallel_raw_decode_workers_for_test(
            &default_proc,
            &[ONE_PIXEL_GIF, ONE_PIXEL_GIF, ONE_PIXEL_GIF, ONE_PIXEL_GIF]
        ),
        4
    );
}

#[test]
fn process_many_16bit_rgba_png_matches_sequential() {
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

    let make_rgba16_png = |width: u32, height: u32, seed: u32| -> Vec<u8> {
        let img = image::ImageBuffer::from_fn(width, height, |x, y| {
            image::Rgba([
                ((x * 1021 + y * 509 + seed * 4099) & 0xffff) as u16,
                ((x * 733 + y * 1423 + seed * 6151) & 0xffff) as u16,
                ((x * 1871 + y * 311 + seed * 8191) & 0xffff) as u16,
                u16::MAX,
            ])
        });
        let raw = encode_png_dynamic(&DynamicImage::ImageRgba16(img));
        // Confirm the encoded PNG header really is 16-bit RGBA (bit_depth=16, color_type=6).
        assert_eq!(raw[24], 16);
        assert_eq!(raw[25], 6);
        raw
    };

    let raw0 = make_rgba16_png(64, 64, 1);
    let raw1 = make_rgba16_png(64, 48, 2);
    let raw2 = make_rgba16_png(48, 64, 3);
    let raw3 = make_rgba16_png(50, 50, 4);
    let batch_refs = [
        raw0.as_slice(),
        raw1.as_slice(),
        raw2.as_slice(),
        raw3.as_slice(),
    ];

    assert_eq!(
        parallel_raw_decode_workers_for_test(&processor, &batch_refs),
        4
    );

    let seq = aggregate_processed_images(vec![
        processor.process_bytes(&raw0).unwrap(),
        processor.process_bytes(&raw1).unwrap(),
        processor.process_bytes(&raw2).unwrap(),
        processor.process_bytes(&raw3).unwrap(),
    ])
    .unwrap();
    let par = processor.process_many(&batch_refs).unwrap();

    assert_eq!(
        par.pixel_values().shape().unwrap().as_ref(),
        seq.pixel_values().shape().unwrap().as_ref()
    );
    assert_eq!(
        par.pixel_values().to_float32().unwrap().as_ref(),
        seq.pixel_values().to_float32().unwrap().as_ref()
    );
    assert_eq!(
        par.grid_thw().to_int32().unwrap().as_ref(),
        seq.grid_thw().to_int32().unwrap().as_ref()
    );
    assert_eq!(par.grids_thw_raw(), seq.grids_thw_raw());
}
