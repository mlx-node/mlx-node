use mlx_core::quant::mxfp4_weight::{
    MXFP4_GROUP_SIZE, encode_one_block_mlx_rounded, test_hooks::e2m1_code,
};

/// `fp4.h` rounds midpoints to the even code; MLX's CPU argmin fallback
/// rounds them down. Matching the wrong one silently re-encodes every
/// shipped checkpoint.
#[test]
fn e2m1_breaks_midpoint_ties_toward_the_even_code() {
    assert_eq!(e2m1_code(0.25), 0x0);
    assert_eq!(e2m1_code(0.75), 0x2);
    assert_eq!(e2m1_code(1.25), 0x2);
    assert_eq!(e2m1_code(1.75), 0x4);
    assert_eq!(e2m1_code(2.5), 0x4);
    assert_eq!(e2m1_code(3.5), 0x6);
    assert_eq!(e2m1_code(5.0), 0x6);
    assert_eq!(e2m1_code(-0.75), 0xA);
    assert_eq!(e2m1_code(-0.0), 0x8);
    assert_eq!(e2m1_code(1e9), 0x7);
}

/// A subnormal element under a NORMAL block scale still carries a real
/// code, and this encoder writes it.
///
/// `mlx_quantize` does not agree, and cannot be made to: its Metal kernel
/// reads these inputs already flushed to -0.0 and writes the zero code,
/// while its CPU path gives a third answer. So the bit-identity fixture in
/// `convert.rs` deliberately excludes this band, and the codes live here
/// instead — asserted against the encoder directly, with no `MxArray`, no
/// MLX op and no device, so the result cannot depend on the GPU.
///
/// These are the exact elements that made the CI-only failure: block
/// `amax = 6*2^-126`, scale `2^-126` (byte 1, a normal scale), and the
/// three elements below `2^-126`.
#[test]
fn a_subnormal_element_under_a_normal_scale_keeps_its_code() {
    let amax = 6.0f32 * (-126.0f32).exp2();
    let mut block = [0.0f32; MXFP4_GROUP_SIZE as usize];
    block[0] = amax;
    block[1] = -amax;
    // -0.867, -0.680, -0.484 of the scale: all f32 subnormals.
    block[2] = f32::from_bits(0x806f_0000);
    block[3] = f32::from_bits(0x8057_0000);
    block[4] = f32::from_bits(0x803e_0000);
    for value in &block[2..5] {
        assert!(
            value.abs() < f32::MIN_POSITIVE && *value != 0.0,
            "fixture element must be an f32 subnormal, got {value:e}"
        );
    }

    let mut codes = [0u8; MXFP4_GROUP_SIZE as usize];
    let byte = encode_one_block_mlx_rounded(&block, &mut codes);

    assert_eq!(byte, 1, "amax/6 = 2^-126 is the smallest NORMAL scale");
    assert_eq!(codes[0], 0x7, "+amax is the top E2M1 magnitude");
    assert_eq!(codes[1], 0xF, "-amax is the top negative magnitude");
    assert_eq!(
        [codes[2], codes[3], codes[4]],
        [0xA, 0x9, 0x9],
        "subnormal elements must keep their codes, not flush to the zero \
         code Metal writes"
    );
}
