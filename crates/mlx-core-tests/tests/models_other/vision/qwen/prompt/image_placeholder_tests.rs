use mlx_core::tokenizer::ChatMessage;
use mlx_core::vision::qwen::prompt::{
    IMAGE_TOKEN_ID, ImageLimits, expanded_image_prompt_len, inject_image_placeholders,
};

const BOS: u32 = 1;
const USER: u32 = 100;
const TEXT: u32 = 200;
const IMG: u32 = IMAGE_TOKEN_ID as u32;

#[test]
fn expands_single_placeholder_per_image_inline() {
    // Template emitted: BOS, USER, <|image_pad|>, TEXT
    // Expected: BOS, USER, <|image_pad|>×5, TEXT  (vision wrapper stays
    // INSIDE the user turn instead of getting spliced after BOS).
    let tokens = vec![BOS, USER, IMG, TEXT];
    let out = inject_image_placeholders(&tokens, &[5]).unwrap();
    assert_eq!(out, vec![BOS, USER, IMG, IMG, IMG, IMG, IMG, TEXT]);
}

#[test]
fn expands_distinct_grid_counts_for_multiple_images_in_order() {
    // Two images with different grid sizes — each placeholder must be
    // replaced by its own image's count, not the other way around.
    let tokens = vec![BOS, IMG, TEXT, IMG];
    let out = inject_image_placeholders(&tokens, &[2, 3]).unwrap();
    assert_eq!(out, vec![BOS, IMG, IMG, TEXT, IMG, IMG, IMG]);
}

#[test]
fn empty_counts_is_passthrough() {
    let tokens = vec![BOS, USER, TEXT];
    let out = inject_image_placeholders(&tokens, &[]).unwrap();
    assert_eq!(out, tokens);
}

#[test]
fn rejects_template_that_emits_no_image_markers() {
    let tokens = vec![BOS, USER, TEXT];
    let error = inject_image_placeholders(&tokens, &[3]).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("model chat template emitted no image placeholder tokens"),
        "unexpected error: {error}",
    );
    assert!(expanded_image_prompt_len(&tokens, &[3]).is_err());
}

#[test]
fn fully_expanded_input_passes_through_unchanged() {
    // Case 2: template already emitted the full 5-token run. `existing`
    // (5) != `per_image.len()` (1) so the "one-per-image" branch
    // doesn't fire; total (5) matches, so the input is preserved.
    let tokens = vec![BOS, USER, IMG, IMG, IMG, IMG, IMG, TEXT];
    let out = inject_image_placeholders(&tokens, &[5]).unwrap();
    assert_eq!(out, tokens);
}

#[test]
fn preserves_relative_position_of_surrounding_tokens() {
    // Regression guard: every non-IMG token must survive in its
    // original relative order.
    let tokens = vec![BOS, USER, 10, 11, IMG, 12, 13];
    let out = inject_image_placeholders(&tokens, &[4]).unwrap();
    assert_eq!(out, vec![BOS, USER, 10, 11, IMG, IMG, IMG, IMG, 12, 13]);
}

#[test]
fn rejects_mismatched_image_marker_count() {
    let tokens = vec![BOS, IMG, IMG, TEXT];
    let error = inject_image_placeholders(&tokens, &[3]).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("emitted 2 image placeholder token(s)"),
        "unexpected error: {message}",
    );
    assert!(
        message.contains("expected 1 unexpanded marker(s) or 3 already-expanded marker(s)"),
        "unexpected error: {message}",
    );
    assert!(expanded_image_prompt_len(&tokens, &[3]).is_err());
}

#[test]
fn non_allocating_length_plan_matches_placeholder_injection() {
    let cases = [
        (vec![BOS, USER, IMG, TEXT], vec![5]),
        (vec![BOS, IMG, TEXT, IMG], vec![2, 3]),
        (vec![BOS, USER, TEXT], Vec::new()),
        (vec![BOS, USER, IMG, IMG, IMG, IMG, IMG, TEXT], vec![5]),
    ];

    for (tokens, counts) in cases {
        let planned = expanded_image_prompt_len(&tokens, &counts).expect("plan prompt length");
        let expanded =
            inject_image_placeholders(&tokens, &counts).expect("expand image placeholders");
        assert_eq!(
            planned,
            expanded.len(),
            "tokens={tokens:?}, counts={counts:?}"
        );
    }
}

#[test]
fn zero_sized_image_does_not_shift_later_placeholders() {
    assert_eq!(
        inject_image_placeholders(&[BOS, IMG, TEXT, IMG], &[0, 2]).unwrap(),
        vec![BOS, TEXT, IMG, IMG]
    );
}

#[test]
fn image_limits_check_headers_without_decoding_pixels() {
    let mut png = std::io::Cursor::new(Vec::new());
    image::DynamicImage::new_rgb8(32, 64)
        .write_to(&mut png, image::ImageFormat::Png)
        .unwrap();
    let bytes = png.into_inner();
    let limits = ImageLimits {
        max_images: 2,
        max_pixels: 2048,
        max_total_pixels: 4096,
        max_encoded_bytes: bytes.len(),
        max_total_encoded_bytes: bytes.len() * 2,
    };
    limits.validate(&[bytes.clone(), bytes.clone()]).unwrap();
    assert!(
        limits
            .validate(&[bytes.clone(), bytes.clone(), bytes.clone()])
            .is_err()
    );
    assert!(
        ImageLimits {
            max_pixels: 2047,
            ..limits
        }
        .validate(std::slice::from_ref(&bytes))
        .is_err()
    );
    let total_px_err = ImageLimits {
        max_total_pixels: 4095,
        ..limits
    }
    .validate(&[bytes.clone(), bytes.clone()])
    .unwrap_err();
    assert!(
        total_px_err.reason.contains("image_processing_error:")
            && total_px_err
                .reason
                .contains("total image pixel area exceeds the pixel budget"),
        "unexpected aggregate pixel budget error: {}",
        total_px_err.reason
    );
    assert!(
        ImageLimits {
            max_encoded_bytes: bytes.len() - 1,
            ..limits
        }
        .validate(std::slice::from_ref(&bytes))
        .is_err()
    );
    let agg_err = ImageLimits {
        max_total_encoded_bytes: bytes.len() * 2 - 1,
        ..limits
    }
    .validate(&[bytes.clone(), bytes.clone()])
    .unwrap_err();
    assert!(
        agg_err.reason.contains("image_processing_error:")
            && agg_err
                .reason
                .contains("total image payload exceeds the encoded byte budget"),
        "unexpected aggregate byte budget error: {}",
        agg_err.reason
    );
    assert!(limits.validate(&[vec![0, 1, 2]]).is_err());

    // Unsupported format (valid 1x1 24-bit BMP) fails fast on header check with image_processing_error:.
    let bmp_bytes: Vec<u8> = vec![
        0x42, 0x4d, 0x3a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x36, 0x00, 0x00, 0x00, 0x28,
        0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x18, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0x00, 0x00,
    ];
    let bmp_err = ImageLimits {
        max_encoded_bytes: bmp_bytes.len().max(bytes.len()),
        max_total_encoded_bytes: bmp_bytes.len().max(bytes.len()) * 2,
        ..limits
    }
    .validate(&[bmp_bytes])
    .unwrap_err();
    assert!(
        bmp_err.reason.contains("image_processing_error:")
            && bmp_err.reason.contains("unsupported image format"),
        "unexpected BMP header error: {}",
        bmp_err.reason
    );

    // Zero-copy message byte-budget validation checks count, per-image, and
    // aggregate caps directly over borrowed `ChatMessage::images` buffers.
    let make_msg = |imgs: Vec<Vec<u8>>| ChatMessage {
        role: "user".into(),
        content: "describe".into(),
        tool_calls: None,
        tool_call_id: None,
        is_error: None,
        reasoning_content: None,
        thinking_enabled: None,
        images: Some(imgs.into_iter().map(Into::into).collect()),
        audio: None,
    };
    limits
        .validate_message_byte_budget(&[make_msg(vec![bytes.clone(), bytes.clone()])])
        .unwrap();
    let msg_agg_err = ImageLimits {
        max_total_encoded_bytes: bytes.len() * 2 - 1,
        ..limits
    }
    .validate_message_byte_budget(&[make_msg(vec![bytes.clone()]), make_msg(vec![bytes.clone()])])
    .unwrap_err();
    assert!(
        msg_agg_err.reason.contains("image_processing_error:")
            && msg_agg_err
                .reason
                .contains("total image payload exceeds the encoded byte budget"),
        "unexpected message aggregate byte budget error: {}",
        msg_agg_err.reason
    );
    let msg_count_err = limits
        .validate_message_byte_budget(&[
            make_msg(vec![bytes.clone(), bytes.clone()]),
            make_msg(vec![bytes.clone()]),
        ])
        .unwrap_err();
    assert!(
        msg_count_err
            .reason
            .contains("image count exceeds the 2 image conversation budget"),
        "unexpected message count error: {}",
        msg_count_err.reason
    );
    let msg_per_img_err = ImageLimits {
        max_encoded_bytes: bytes.len() - 1,
        ..limits
    }
    .validate_message_byte_budget(&[make_msg(vec![bytes])])
    .unwrap_err();
    assert!(
        msg_per_img_err
            .reason
            .contains("image exceeds the encoded byte budget"),
        "unexpected message per-image error: {}",
        msg_per_img_err.reason
    );
}

#[test]
fn png_header_probe_parses_ihdr_without_inflating_iccp_and_rejects_malformed_headers() {
    // Build a minimal valid 33-byte PNG signature + IHDR for 123x456 followed
    // by a bogus/corrupt `iCCP` chunk before `IEND`: `image::ImageReader::into_dimensions`
    // would attempt to parse/inflate `iCCP` up to `IDAT`, whereas `validate_dimensions`
    // reads the 33-byte IHDR directly without inflating metadata chunks.
    let mut png_with_bogus_iccp: Vec<u8> = Vec::new();
    png_with_bogus_iccp.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    png_with_bogus_iccp.extend_from_slice(&13u32.to_be_bytes());
    png_with_bogus_iccp.extend_from_slice(b"IHDR");
    png_with_bogus_iccp.extend_from_slice(&123u32.to_be_bytes());
    png_with_bogus_iccp.extend_from_slice(&456u32.to_be_bytes());
    png_with_bogus_iccp.extend_from_slice(&[8, 2, 0, 0, 0]); // bit_depth, color_type, etc.
    png_with_bogus_iccp.extend_from_slice(&0u32.to_be_bytes()); // IHDR CRC placeholder
    // Bogus compressed iCCP chunk (would fail zlib inflation if read).
    let iccp_payload: Vec<u8> = b"bomb\0\0\x78\x9c\xff\xff\xff\xff\xff\xff".to_vec();
    png_with_bogus_iccp.extend_from_slice(&(iccp_payload.len() as u32).to_be_bytes());
    png_with_bogus_iccp.extend_from_slice(b"iCCP");
    png_with_bogus_iccp.extend_from_slice(&iccp_payload);
    png_with_bogus_iccp.extend_from_slice(&0u32.to_be_bytes());

    let limits = ImageLimits {
        max_images: 4,
        max_pixels: 1_000_000,
        max_total_pixels: 4_000_000,
        max_encoded_bytes: 1 << 20,
        max_total_encoded_bytes: 4 << 20,
    };
    let dims = limits
        .validate_dimensions(std::slice::from_ref(&png_with_bogus_iccp))
        .expect("PNG IHDR probe must succeed without reading or inflating iCCP");
    assert_eq!(dims, vec![(123, 456)]);

    // Truncated < 33-byte PNG fails cleanly with image_processing_error:.
    let truncated = png_with_bogus_iccp[..32].to_vec();
    let trunc_err = limits
        .validate_dimensions(&[truncated])
        .expect_err("truncated < 33-byte PNG must fail header probe");
    assert!(
        trunc_err.reason.contains("image_processing_error:"),
        "unexpected truncated PNG error: {}",
        trunc_err.reason
    );

    // Non-IHDR first chunk fails cleanly with image_processing_error:.
    let mut non_ihdr = png_with_bogus_iccp.clone();
    non_ihdr[12..16].copy_from_slice(b"iCCP");
    let non_ihdr_err = limits
        .validate_dimensions(&[non_ihdr])
        .expect_err("PNG whose first chunk is not IHDR must fail header probe");
    assert!(
        non_ihdr_err.reason.contains("image_processing_error:"),
        "unexpected non-IHDR PNG error: {}",
        non_ihdr_err.reason
    );

    // Zero-dimension PNG fails cleanly with image_processing_error:.
    let mut zero_dim = png_with_bogus_iccp;
    zero_dim[16..20].copy_from_slice(&0u32.to_be_bytes());
    let zero_err = limits
        .validate_dimensions(&[zero_dim])
        .expect_err("zero-width PNG must fail header probe");
    assert!(
        zero_err.reason.contains("image_processing_error:"),
        "unexpected zero-dim PNG error: {}",
        zero_err.reason
    );
}
