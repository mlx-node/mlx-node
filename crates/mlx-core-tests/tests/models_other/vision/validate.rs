use std::io::Cursor;

use image::codecs::jpeg::JpegEncoder;
use image::{ExtendedColorType, ImageEncoder, ImageFormat, Rgb, RgbImage};
use mlx_core::vision::validate::{
    IMAGE_PROCESSING_ERROR_MESSAGE, MAX_IMAGE_BYTES, ValidateImageBytesTask,
    validate_and_decode_image_bytes_slice, validate_image_bytes, validate_image_bytes_slice,
    validate_image_header_dimensions,
};
use napi::bindgen_prelude::{Task, Uint8Array};

const ONE_PIXEL_GIF: &[u8] = &[
    0x47, 0x49, 0x46, 0x38, 0x39, 0x61, 0x01, 0x00, 0x01, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00,
    0xff, 0xff, 0xff, 0x21, 0xf9, 0x04, 0x01, 0x00, 0x00, 0x00, 0x00, 0x2c, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x01, 0x00, 0x00, 0x02, 0x02, 0x44, 0x01, 0x00, 0x3b,
];

fn encode_test_image(w: u32, h: u32, fmt: ImageFormat) -> Vec<u8> {
    let img = RgbImage::from_pixel(w, h, Rgb([12, 34, 56]));
    let mut cursor = Cursor::new(Vec::new());
    img.write_to(&mut cursor, fmt).unwrap();
    cursor.into_inner()
}

#[test]
fn accepts_valid_png_jpeg_gif_webp() {
    let png = encode_test_image(4, 4, ImageFormat::Png);
    let jpeg = encode_test_image(4, 4, ImageFormat::Jpeg);
    let webp = encode_test_image(4, 4, ImageFormat::WebP);

    validate_image_bytes_slice(&png).expect("valid PNG");
    validate_image_bytes_slice(&jpeg).expect("valid JPEG");
    validate_image_bytes_slice(ONE_PIXEL_GIF).expect("valid GIF");
    validate_image_bytes_slice(&webp).expect("valid WebP");
    assert_eq!(
        (
            validate_and_decode_image_bytes_slice(&png).unwrap().width(),
            validate_and_decode_image_bytes_slice(&png)
                .unwrap()
                .height(),
        ),
        (4, 4)
    );
    validate_image_bytes(Uint8Array::from(png)).expect("NAPI wrapper accepts valid PNG");
}

#[test]
fn rejects_empty_garbage_truncated_and_oversized_payloads() {
    // Empty
    let err = validate_image_bytes_slice(&[]).unwrap_err();
    assert_eq!(err.reason, IMAGE_PROCESSING_ERROR_MESSAGE);

    // Random garbage
    let err = validate_image_bytes_slice(b"not an image payload").unwrap_err();
    assert_eq!(err.reason, IMAGE_PROCESSING_ERROR_MESSAGE);

    // Truncated PNG (valid IHDR header, truncated body)
    let png = encode_test_image(16, 16, ImageFormat::Png);
    let truncated = &png[..png.len() / 2];
    let err = validate_image_bytes_slice(truncated).unwrap_err();
    assert_eq!(err.reason, IMAGE_PROCESSING_ERROR_MESSAGE);

    // Truncated JPEG (SOI + header only, no SOS/EOI)
    let jpeg = encode_test_image(16, 16, ImageFormat::Jpeg);
    let err = validate_image_bytes_slice(&jpeg[..jpeg.len() / 2]).unwrap_err();
    assert_eq!(err.reason, IMAGE_PROCESSING_ERROR_MESSAGE);

    // > 32 MiB payload
    let too_big = vec![0u8; MAX_IMAGE_BYTES + 1];
    let err = validate_image_bytes_slice(&too_big).unwrap_err();
    assert_eq!(err.reason, IMAGE_PROCESSING_ERROR_MESSAGE);
}

#[test]
fn rejects_bmp_tiff_and_heic() {
    // Valid 1x1 24-bit BMP
    let bmp: &[u8] = &[
        0x42, 0x4d, 0x3a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x36, 0x00, 0x00, 0x00, 0x28,
        0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x18, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0x00, 0x00,
    ];
    let err = validate_image_bytes_slice(bmp).unwrap_err();
    assert_eq!(err.reason, IMAGE_PROCESSING_ERROR_MESSAGE);

    // Little-endian TIFF header
    let tiff: &[u8] = &[
        0x49, 0x49, 0x2a, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ];
    let err = validate_image_bytes_slice(tiff).unwrap_err();
    assert_eq!(err.reason, IMAGE_PROCESSING_ERROR_MESSAGE);

    // HEIC ISO-BMFF `ftypheic` box
    let heic: &[u8] = &[
        0x00, 0x00, 0x00, 0x18, b'f', b't', b'y', b'p', b'h', b'e', b'i', b'c', 0x00, 0x00, 0x00,
        0x00, b'm', b'i', b'f', b'1', b'h', b'e', b'i', b'c',
    ];
    let err = validate_image_bytes_slice(heic).unwrap_err();
    assert_eq!(err.reason, IMAGE_PROCESSING_ERROR_MESSAGE);
}

#[test]
fn rejects_zero_and_over_32mp_dimensions() {
    // Craft a minimal PNG IHDR with 8000x5000 = 40 MP (> 32 MP cap)
    let mut png = encode_test_image(1, 1, ImageFormat::Png);
    // IHDR width at bytes 16..20, height at bytes 20..24 (big-endian)
    png[16..20].copy_from_slice(&8000u32.to_be_bytes());
    png[20..24].copy_from_slice(&5000u32.to_be_bytes());
    let err = validate_image_bytes_slice(&png).unwrap_err();
    assert_eq!(err.reason, IMAGE_PROCESSING_ERROR_MESSAGE);

    // Zero width
    let mut zero_png = encode_test_image(1, 1, ImageFormat::Png);
    zero_png[16..20].copy_from_slice(&0u32.to_be_bytes());
    let err = validate_image_bytes_slice(&zero_png).unwrap_err();
    assert_eq!(err.reason, IMAGE_PROCESSING_ERROR_MESSAGE);
}

#[test]
fn async_task_matches_sync_validation() {
    let png = encode_test_image(4, 4, ImageFormat::Png);
    let jpeg = encode_test_image(4, 4, ImageFormat::Jpeg);
    let webp = encode_test_image(4, 4, ImageFormat::WebP);

    ValidateImageBytesTask::from_slice_for_test(&png)
        .compute()
        .expect("async task accepts valid PNG");
    ValidateImageBytesTask::from_slice_for_test(&jpeg)
        .compute()
        .expect("async task accepts valid JPEG");
    ValidateImageBytesTask::from_slice_for_test(ONE_PIXEL_GIF)
        .compute()
        .expect("async task accepts valid GIF");
    ValidateImageBytesTask::from_slice_for_test(&webp)
        .compute()
        .expect("async task accepts valid WebP");

    // Empty and > 32 MiB short-circuit without allocating and reject in compute()
    let mut empty_task = ValidateImageBytesTask::from_slice_for_test(&[]);
    assert!(!empty_task.has_bytes_for_test());
    assert_eq!(
        empty_task.compute().unwrap_err().reason,
        IMAGE_PROCESSING_ERROR_MESSAGE
    );

    let too_big = vec![0u8; MAX_IMAGE_BYTES + 1];
    let mut oversized_task = ValidateImageBytesTask::from_slice_for_test(&too_big);
    assert!(!oversized_task.has_bytes_for_test());
    assert_eq!(
        oversized_task.compute().unwrap_err().reason,
        IMAGE_PROCESSING_ERROR_MESSAGE
    );

    // Corrupt / truncated payloads reject with structured error
    let truncated = &png[..png.len() / 2];
    assert_eq!(
        ValidateImageBytesTask::from_slice_for_test(truncated)
            .compute()
            .unwrap_err()
            .reason,
        IMAGE_PROCESSING_ERROR_MESSAGE
    );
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

fn craft_header_only_png(width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(45);
    out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    out.extend_from_slice(&13u32.to_be_bytes());
    let mut ihdr = Vec::with_capacity(17);
    ihdr.extend_from_slice(b"IHDR");
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(2); // RGB
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    let crc = png_crc32(&ihdr);
    out.extend_from_slice(&ihdr);
    out.extend_from_slice(&crc.to_be_bytes());
    // Header of IDAT stops `png::Decoder::read_info` with zero pixel data present.
    out.extend_from_slice(&4u32.to_be_bytes());
    out.extend_from_slice(b"IDAT");
    out
}

#[test]
fn header_dimensions_validates_without_decoding_and_handles_exif() {
    let png = encode_test_image(12, 8, ImageFormat::Png);
    let jpeg = encode_test_image(32, 16, ImageFormat::Jpeg);
    let webp = encode_test_image(10, 6, ImageFormat::WebP);

    assert_eq!(
        validate_image_header_dimensions(&png, true).unwrap(),
        (12, 8)
    );
    assert_eq!(
        validate_image_header_dimensions(&jpeg, true).unwrap(),
        (32, 16)
    );
    assert_eq!(
        validate_image_header_dimensions(ONE_PIXEL_GIF, true).unwrap(),
        (1, 1)
    );
    assert_eq!(
        validate_image_header_dimensions(&webp, true).unwrap(),
        (10, 6)
    );

    // EXIF Orientation 6 (Rotate90): swaps (32, 16) -> (16, 32) only when apply_exif_orientation=true.
    let mut plain_jpeg = Vec::new();
    let stored = RgbImage::from_pixel(32, 16, Rgb([10, 20, 30]));
    JpegEncoder::new_with_quality(Cursor::new(&mut plain_jpeg), 90)
        .write_image(stored.as_raw(), 32, 16, ExtendedColorType::Rgb8)
        .unwrap();
    let exif = b"Exif\0\0MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0";
    let mut rotated_jpeg = plain_jpeg[..2].to_vec();
    rotated_jpeg.extend([0xff, 0xe1]);
    rotated_jpeg.extend((exif.len() as u16 + 2).to_be_bytes());
    rotated_jpeg.extend(exif);
    rotated_jpeg.extend(&plain_jpeg[2..]);

    assert_eq!(
        validate_image_header_dimensions(&rotated_jpeg, false).unwrap(),
        (32, 16)
    );
    assert_eq!(
        validate_image_header_dimensions(&rotated_jpeg, true).unwrap(),
        (16, 32)
    );

    // Header-only PNG (6000x5000 = 30 MP <= 32 MP) succeeds without decoding pixels.
    let hdr_30mp = craft_header_only_png(6000, 5000);
    assert_eq!(
        validate_image_header_dimensions(&hdr_30mp, true).unwrap(),
        (6000, 5000)
    );
    assert!(validate_image_bytes_slice(&hdr_30mp).is_err());

    // Header-only PNG over 32 MP (6000x6000 = 36 MP) or zero-dim is rejected immediately.
    let hdr_36mp = craft_header_only_png(6000, 6000);
    assert_eq!(
        validate_image_header_dimensions(&hdr_36mp, true)
            .unwrap_err()
            .reason,
        IMAGE_PROCESSING_ERROR_MESSAGE
    );
    let hdr_zero = craft_header_only_png(0, 100);
    assert_eq!(
        validate_image_header_dimensions(&hdr_zero, true)
            .unwrap_err()
            .reason,
        IMAGE_PROCESSING_ERROR_MESSAGE
    );

    // Empty, garbage, and oversized payloads are rejected.
    assert_eq!(
        validate_image_header_dimensions(&[], true)
            .unwrap_err()
            .reason,
        IMAGE_PROCESSING_ERROR_MESSAGE
    );
    assert_eq!(
        validate_image_header_dimensions(b"garbage", true)
            .unwrap_err()
            .reason,
        IMAGE_PROCESSING_ERROR_MESSAGE
    );
}
