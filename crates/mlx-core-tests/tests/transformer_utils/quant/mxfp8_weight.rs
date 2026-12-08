use mlx_core::array::{DType, MxArray};
use mlx_core::quant::mx_common::e8m0_decode;
use mlx_core::quant::mxfp8_weight::{
    MXFP8_GROUP_SIZE, block_scale_byte_mlx_rounded, e4m3_magnitude,
    test_hooks::{E4M3_MAX, E4M3_MAX_BITS, block_scale_byte, e4m3_code},
};

/// `fp8.h` saturates at 448 instead of overflowing to infinity or NaN, and
/// the saturation boundary is the f32 value 448 itself, not the midpoint
/// above it.
#[test]
fn e4m3_saturates_at_the_top_of_the_grid() {
    assert_eq!(E4M3_MAX_BITS, 448.0f32.to_bits());
    assert_eq!(e4m3_code(448.0), 0x7E);
    assert_eq!(e4m3_code(447.0), 0x7E);
    assert_eq!(e4m3_code(432.0), 0x7E); // midpoint of 416 and 448, ties even
    assert_eq!(e4m3_code(431.9), 0x7D);
    assert_eq!(e4m3_code(1e9), 0x7E);
    assert_eq!(e4m3_code(f32::INFINITY), 0x7E);
    assert_eq!(e4m3_code(f32::NAN), 0x7E);
    assert_eq!(e4m3_code(-1e9), 0xFE);
    assert_eq!(e4m3_code(-0.0), 0x80);
    // 0x7F is E4M3's NaN slot; the saturating cast must never reach it.
    for step in 0..100_000u32 {
        let x = 400.0 + step as f32 / 100.0;
        assert_ne!(e4m3_code(x) & 0x7F, 0x7F, "{x} reached the NaN code");
    }
}

/// The subnormal branch rounds half to even onto a uniform 2^-9 grid, and
/// the normal branch rounds half to even inside each binade.
#[test]
fn e4m3_rounds_half_to_even() {
    assert_eq!(e4m3_code(1.0), 0x38);
    assert_eq!(e4m3_code(1.0625), 0x38); // midpoint of 1.0 and 1.125
    assert_eq!(e4m3_code(1.1875), 0x3A); // midpoint of 1.125 and 1.25
    assert_eq!(e4m3_code(0.001953125), 0x01); // 2^-9, the subnormal step
    assert_eq!(e4m3_code(0.0009765625), 0x00); // half a step, ties to even
    assert_eq!(e4m3_code(0.0029296875), 0x02); // 1.5 steps, ties to even
    assert_eq!(e4m3_code(0.015625), 0x08); // 2^-6, the smallest normal
    assert_eq!(e4m3_code(0.0), 0x00);
}

/// Encode then decode has to be the identity on every code the encoder can
/// emit, or the error the search compares is measuring the wrong thing.
#[test]
fn e4m3_magnitude_inverts_every_reachable_code() {
    for code in 0u8..=0x7E {
        let magnitude = e4m3_magnitude(code);
        assert_eq!(
            e4m3_code(magnitude),
            code,
            "code {code:#04x} decoded to {magnitude} and did not come back"
        );
    }
    assert_eq!(e4m3_magnitude(0x7E), 448.0);
    assert_eq!(e4m3_magnitude(0x01), 2.0f32.powi(-9));
    assert_eq!(e4m3_magnitude(0x08), 2.0f32.powi(-6));
}

/// The defect, stated as a test: round-to-nearest, MLX's rule through pin
/// 053e43fec, leaves the block maximum past E4M3's top code on exactly
/// half of all blocks, and the ceiling never does.
///
/// Half is not a measurement, it is forced: rounding lands the exponent
/// within sqrt(2) either side of `amax / 448`, and every landing below
/// saturates. The only thing the weight distribution decides is where
/// `log2(amax)` sits inside its binade, so the block rescale below spreads
/// that uniformly and the split comes out at the analytic value.
#[test]
fn rounding_saturates_half_the_blocks_and_ceiling_saturates_none() {
    let blocks = 20_000i64;
    let w = MxArray::random_normal(&[blocks, MXFP8_GROUP_SIZE], 0.0, 0.02, Some(DType::Float32))
        .unwrap();
    w.eval();
    let values: Vec<f32> = w.to_float32().unwrap().to_vec();

    let mut saturated_by_rounding = 0usize;
    let mut saturated_by_ceiling = 0usize;
    for (index, block) in values
        .as_chunks::<{ MXFP8_GROUP_SIZE as usize }>()
        .0
        .iter()
        .enumerate()
    {
        // Rescale each block by 2^u with u walking one octave in equal
        // steps. Convolving with a full period of the log makes
        // frac(log2(amax)) uniform whatever the source distribution was.
        let factor = (((index as f64 * 0.618_033_988_749_894_9) % 1.0) as f32).exp2();
        let block: Vec<f32> = block.iter().map(|value| value * factor).collect();
        let amax = block.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
        for (byte, counter) in [
            (
                block_scale_byte_mlx_rounded(&block),
                &mut saturated_by_rounding,
            ),
            (block_scale_byte(&block), &mut saturated_by_ceiling),
        ] {
            let scale = e8m0_decode(byte);
            if amax / scale > E4M3_MAX {
                *counter += 1;
            }
        }
    }
    let rounded_share = 100.0 * saturated_by_rounding as f64 / blocks as f64;
    eprintln!(
        "saturating blocks: rounding {rounded_share:.2}%, ceiling {:.2}%",
        100.0 * saturated_by_ceiling as f64 / blocks as f64
    );
    assert_eq!(
        saturated_by_ceiling, 0,
        "the ceiling must never leave the block maximum above 448"
    );
    assert!(
        (48.0..52.0).contains(&rounded_share),
        "round-to-nearest saturates half the blocks by construction, got {rounded_share:.2}%"
    );
}
