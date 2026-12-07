use mlx_core::quant::mx_common::{e8m0_ceil_exponent, e8m0_decode, e8m0_exponent, log2_floor};

/// The exponent has to agree with `metal::round(metal::log2(x))` without
/// evaluating either.
#[test]
fn e8m0_exponent_switches_at_the_square_root_of_two() {
    assert_eq!(e8m0_exponent(1.0), 0);
    assert_eq!(e8m0_exponent(1.414), 0);
    assert_eq!(e8m0_exponent(1.4143), 1);
    assert_eq!(e8m0_exponent(2.0), 1);
    assert_eq!(e8m0_exponent(0.7), -1);
    assert_eq!(e8m0_exponent(0.71), 0);
    assert_eq!(log2_floor(1.9), 0);
    assert_eq!(log2_floor(0.5), -1);
    for byte in 1u8..=255 {
        assert_eq!(
            e8m0_exponent(e8m0_decode(byte)) + 127,
            byte as i32,
            "byte {byte} did not round-trip"
        );
    }
}

/// Ceil only agrees with the rounding on an exact power of two; everywhere
/// else it is one exponent higher than the floor, by definition.
#[test]
fn e8m0_ceil_only_agrees_with_floor_on_a_power_of_two() {
    assert_eq!(e8m0_ceil_exponent(1.0), 0);
    assert_eq!(e8m0_ceil_exponent(1.0000001), 1);
    assert_eq!(e8m0_ceil_exponent(1.9999999), 1);
    assert_eq!(e8m0_ceil_exponent(2.0), 1);
    assert_eq!(e8m0_ceil_exponent(0.5), -1);
    assert_eq!(e8m0_ceil_exponent(0.500001), 0);
    for byte in 1u8..=255 {
        // A power of two is its own ceiling.
        assert_eq!(e8m0_ceil_exponent(e8m0_decode(byte)) + 127, byte as i32);
    }
}

/// `2^ceil(log2(x)) >= x` is the whole point: the scale can never be too
/// small for the block it came from.
#[test]
fn e8m0_ceil_never_lands_below_its_input() {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    for _ in 0..200_000 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        // Any finite positive f32 with a normal exponent.
        let bits = (state as u32 & 0x007F_FFFF) | (((state >> 40) as u32 % 250 + 3) << 23);
        let x = f32::from_bits(bits);
        let ceil = e8m0_ceil_exponent(x);
        assert!(
            e8m0_decode((ceil + 127) as u8) >= x,
            "ceil {ceil} is below {x:e}"
        );
        assert!(
            e8m0_decode((ceil + 126) as u8) < x,
            "ceil {ceil} is not the smallest such exponent for {x:e}"
        );
    }
}
