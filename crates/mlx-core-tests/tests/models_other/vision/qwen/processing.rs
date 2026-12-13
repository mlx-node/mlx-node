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

    // 4 mixed images: RGB8 decoded, raw PNG bytes, RGBA8 decoded, non-square raw PNG bytes
    let img0 = DynamicImage::ImageRgb8(patterned_rgb(64, 48, 1));
    let img1_dyn = DynamicImage::ImageRgb8(patterned_rgb(48, 64, 2));
    let raw1 = encode_png_dynamic(&img1_dyn);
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
    let img3_dyn = DynamicImage::ImageRgb8(patterned_rgb(96, 32, 4));
    let raw3 = encode_png_dynamic(&img3_dyn);

    // Sequential reference via single-image APIs + aggregate_processed_images
    let raw0 = encode_png_dynamic(&img0);
    let raw2 = encode_png_dynamic(&img2);
    let seq = aggregate_processed_images(vec![
        processor.process_bytes(&raw0).unwrap(),
        processor.process_bytes(&raw1).unwrap(),
        processor.process_bytes(&raw2).unwrap(),
        processor.process_bytes(&raw3).unwrap(),
    ])
    .unwrap();

    // Parallel process_many_with_decoded mixing Some(DynamicImage) (with empty raw slice
    // to prove raw bytes are untouched when decoded is provided) and None raw bytes.
    let par = processor
        .process_many_with_decoded(vec![
            (&[][..], Some(img0.clone())),
            (raw1.as_slice(), None),
            (&[][..], Some(img2.clone())),
            (raw3.as_slice(), None),
        ])
        .unwrap();

    assert_eq!(
        par.pixel_values().shape().unwrap().as_ref(),
        seq.pixel_values().shape().unwrap().as_ref()
    );
    assert_eq!(
        par.pixel_values().to_float32().unwrap().as_ref(),
        seq.pixel_values().to_float32().unwrap().as_ref(),
        "parallel process_many_with_decoded must be bit-identical to sequential processing"
    );
    let seq_grid: Vec<i32> = seq.grid_thw().to_int32().unwrap().to_vec();
    let par_grid: Vec<i32> = par.grid_thw().to_int32().unwrap().to_vec();
    assert_eq!(par_grid, seq_grid);
    let par_raw_flat: Vec<i32> = par
        .grids_thw_raw()
        .iter()
        .flat_map(|g| g.iter().copied())
        .collect();
    assert_eq!(par_raw_flat, par_grid);
    assert_eq!(par.grids_thw_raw(), seq.grids_thw_raw());

    // Single-image fast path (no thread spawn)
    let single_par = processor
        .process_many_with_decoded(vec![(raw1.as_slice(), None)])
        .unwrap();
    let single_seq = processor.process_bytes(&raw1).unwrap();
    assert_eq!(
        single_par.pixel_values().to_float32().unwrap().as_ref(),
        single_seq.pixel_values().to_float32().unwrap().as_ref()
    );
    assert_eq!(
        single_par.grids_thw_raw(),
        &[[
            single_seq.image_grid_thw()[0],
            single_seq.image_grid_thw()[1],
            single_seq.image_grid_thw()[2],
        ]]
    );

    // Empty input rejected with InvalidArg
    assert!(
        processor
            .process_many_with_decoded(std::iter::empty::<(&[u8], Option<DynamicImage>)>())
            .is_err()
    );

    // Single corrupt image at index 2 propagates exact decode error
    let corrupt_bytes: &[u8] = b"not a valid image payload";
    let seq_err = processor.process_bytes(corrupt_bytes).err().unwrap();
    let par_err = processor
        .process_many_with_decoded(vec![
            (&[][..], Some(img0.clone())),
            (raw1.as_slice(), None),
            (corrupt_bytes, None),
            (raw3.as_slice(), None),
        ])
        .err()
        .expect("corrupt image in batch must fail");
    assert_eq!(par_err.reason, seq_err.reason);

    // Multiple failing images (index 1: corrupt bytes, index 3: 0x0 image)
    // must deterministically return the lowest failing index's error.
    let zero_img = DynamicImage::ImageRgb8(RgbImage::new(0, 0));
    let multi_err = processor
        .process_many_with_decoded(vec![
            (&[][..], Some(img0)),
            (corrupt_bytes, None),
            (raw1.as_slice(), None),
            (&[][..], Some(zero_img)),
        ])
        .err()
        .expect("batch with multiple invalid images must fail");
    assert_eq!(multi_err.reason, seq_err.reason);
}
