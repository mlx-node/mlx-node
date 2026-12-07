use mlx_core::array::{DType, MxArray};
use mlx_core::models::quantized_linear::QuantizedSwitchLinear;
use mlx_core::moe::splash::{RoutedGroupedStatic, grouped_format};
use mlx_core::moe::switch::SwitchGLU;
use mlx_core::moe::{RoutingMode, topk_from_logits};

fn make_kquant_qsl(
    experts: i64,
    n: i64,
    k: i64,
    mode: &str,
    bits: i32,
    group_size: i32,
) -> QuantizedSwitchLinear {
    let w_cols = k * i64::from(bits) / 32;
    let s_cols = k / 256 * 16;
    let b_cols = k / 256 * if bits == 6 { 1 } else { 2 };
    let w = MxArray::from_uint32(
        &vec![0x1111_2222u32; (experts * n * w_cols) as usize],
        &[experts, n, w_cols],
    )
    .unwrap();
    let s = if bits == 6 {
        MxArray::zeros(&[experts, n, s_cols], Some(DType::Int8)).unwrap()
    } else {
        MxArray::zeros(&[experts, n, s_cols], Some(DType::Uint8)).unwrap()
    };
    let b = MxArray::ones(&[experts, n, b_cols], Some(DType::Float16))
        .unwrap()
        .mul_scalar(0.01)
        .unwrap()
        .astype(DType::Float16)
        .unwrap();
    QuantizedSwitchLinear::new(w, s, Some(b), group_size, bits, mode.to_string())
}

fn make_routed_switch_glu(experts: i64, hidden: i64, intermediate: i64) -> SwitchGLU {
    SwitchGLU::new_quantized(
        make_kquant_qsl(experts, intermediate, hidden, "q4k", 4, 32),
        make_kquant_qsl(experts, intermediate, hidden, "q5k", 5, 32),
        make_kquant_qsl(experts, hidden, intermediate, "q6k", 6, 16),
    )
}

#[test]
fn grouped_format_parses_row_major_and_tiled_kquants() {
    assert_eq!(grouped_format("q4k"), Some(4));
    assert_eq!(grouped_format("q5k"), Some(5));
    assert_eq!(grouped_format("q6k"), Some(6));
    assert_eq!(grouped_format("q4k@t64"), Some(4 | 256));
    assert_eq!(grouped_format("q5k@t64"), Some(5 | 256));
    assert_eq!(grouped_format("q6k@t64"), Some(6 | 256));
    assert_eq!(grouped_format("q3k"), None);
    assert_eq!(grouped_format("affine"), None);
    assert_eq!(grouped_format("mxfp4"), None);
}

#[test]
fn routed_geometry_rejects_invalid_shapes_and_outer_scale() {
    // Dense SwitchGLU is ineligible.
    let dense = SwitchGLU::new(256, 256, 4).unwrap();
    assert_eq!(dense.routed_grouped_geometry().unwrap(), None);

    // Valid mixed q4k/q5k/q6k geometry passes.
    let valid = make_routed_switch_glu(8, 512, 256);
    assert_eq!(
        valid.routed_grouped_geometry().unwrap(),
        Some((8, 512, 256))
    );

    // Outer scale disqualifies the projection.
    let scale = MxArray::ones(&[8], Some(DType::Float32)).unwrap();
    let with_outer = SwitchGLU::new_quantized(
        make_kquant_qsl(8, 256, 512, "q4k", 4, 32).with_outer_scale(scale),
        make_kquant_qsl(8, 256, 512, "q5k", 5, 32),
        make_kquant_qsl(8, 512, 256, "q6k", 6, 16),
    );
    assert_eq!(with_outer.routed_grouped_geometry().unwrap(), None);

    // Intermediate not divisible by 256 is rejected.
    let bad_i = make_routed_switch_glu(8, 256, 128);
    assert_eq!(bad_i.routed_grouped_geometry().unwrap(), None);

    // Non-BF16 activation or hidden mismatch is rejected.
    let x_f32 = MxArray::zeros(&[2, 512], Some(DType::Float32)).unwrap();
    assert!(!valid.supports_grouped_routed(&x_f32).unwrap());
    let x_wrong_h = MxArray::zeros(&[2, 256], Some(DType::BFloat16)).unwrap();
    assert!(!valid.supports_grouped_routed(&x_wrong_h).unwrap());
}

#[test]
fn routed_splash_tile_and_forward_match_switch_glu_when_available() {
    if !unsafe { mlx_sys::mlx_splash_moe_available() } {
        return;
    }
    let mut switch = make_routed_switch_glu(8, 256, 256);
    let x = MxArray::ones(&[4, 256], Some(DType::BFloat16)).unwrap();
    let logits = MxArray::from_float32(
        &(0..32).map(|i| (i as f32 * 0.23).sin()).collect::<Vec<_>>(),
        &[4, 8],
    )
    .unwrap();
    assert!(switch.supports_grouped_routed(&x).unwrap());
    assert!(switch.tile_grouped_routed_layout().unwrap());
    assert!(switch.supports_grouped_routed(&x).unwrap());

    let got = switch
        .forward_grouped_routed(&x, &logits, 2, true, None)
        .unwrap();
    assert_eq!(got.dtype().unwrap(), DType::BFloat16);
    assert_eq!(got.shape().unwrap().as_ref(), &[4, 256]);

    let (weights, ids) = topk_from_logits(
        &logits,
        8,
        2,
        RoutingMode::Qwen3Moe {
            renormalize_topk: true,
        },
    )
    .unwrap();
    let ref_out = switch
        .forward(&x, &ids)
        .unwrap()
        .mul(&weights.reshape(&[4, 2, 1]).unwrap())
        .unwrap()
        .sum(Some(&[1]), None)
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();

    let got_f32 = got.astype(DType::Float32).unwrap().to_float32().unwrap();
    let ref_f32 = ref_out
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();
    for (&a, &b) in got_f32.iter().zip(ref_f32.iter()) {
        assert!((a - b).abs() < 1e-2, "routed splash {a} vs switch_glu {b}");
    }

    // Invalid row budget dtype must return Err before FFI.
    let bad_budget = MxArray::from_float32(&[2.0], &[]).unwrap();
    assert!(
        switch
            .forward_grouped_routed(&x, &logits, 2, true, Some(&bad_budget))
            .is_err()
    );
}

#[test]
fn routed_grouped_static_cache_and_fast_check_match_full_check() {
    let dense = SwitchGLU::new(512, 512, 4).unwrap();
    assert_eq!(dense.routed_grouped_static().unwrap(), None);
    assert!(!dense.routed_grouped_static_compatible().unwrap());

    let x_bf16_m1 = MxArray::zeros(&[1, 512], Some(DType::BFloat16)).unwrap();
    let x_bf16_m4 = MxArray::zeros(&[4, 512], Some(DType::BFloat16)).unwrap();
    let x_wrong_h = MxArray::zeros(&[2, 256], Some(DType::BFloat16)).unwrap();
    let x_3d = MxArray::zeros(&[1, 2, 512], Some(DType::BFloat16)).unwrap();
    let x_f32 = MxArray::zeros(&[2, 512], Some(DType::Float32)).unwrap();

    assert!(
        !dense
            .supports_grouped_routed_fast(None, &x_bf16_m4)
            .unwrap()
    );

    // Untiled H=512, I=512 -> exact_m1 is false before tiling.
    let mut s512 = make_routed_switch_glu(4, 512, 512);
    let static_before = s512.routed_grouped_static().unwrap();
    assert_eq!(
        static_before,
        Some(RoutedGroupedStatic {
            expected_hidden: 512,
            exact_m1: false,
        })
    );
    assert!(s512.routed_grouped_static_compatible().unwrap());

    // Fast check matches full check across valid and invalid activations.
    for x in [&x_bf16_m1, &x_bf16_m4, &x_wrong_h, &x_3d, &x_f32] {
        assert_eq!(
            s512.supports_grouped_routed_fast(static_before, x).unwrap(),
            s512.supports_grouped_routed(x).unwrap()
        );
    }
    assert!(!SwitchGLU::supports_grouped_routed_fast_dims(
        static_before,
        0,
        512,
        DType::BFloat16
    ));
    assert!(!SwitchGLU::supports_grouped_routed_fast_dims(
        static_before,
        2049,
        512,
        DType::BFloat16
    ));

    // Qwen3-30B-A3B intermediate divisibility (I=768, 768 % 512 != 0):
    // even after tiling, exact_m1 stays false so MLX_MOE_T64_M1 is never queried.
    let mut s768 = make_routed_switch_glu(4, 512, 768);
    if unsafe { mlx_sys::mlx_splash_moe_available() } {
        assert!(s512.tile_grouped_routed_layout().unwrap());
        let static_after_512 = s512.routed_grouped_static().unwrap();
        assert_eq!(
            static_after_512,
            Some(RoutedGroupedStatic {
                expected_hidden: 512,
                exact_m1: true,
            })
        );
        assert!(s768.tile_grouped_routed_layout().unwrap());
        let static_after_768 = s768.routed_grouped_static().unwrap();
        assert_eq!(
            static_after_768,
            Some(RoutedGroupedStatic {
                expected_hidden: 512,
                exact_m1: false,
            })
        );
        assert_eq!(
            s768.supports_grouped_routed_fast(static_after_768, &x_bf16_m1)
                .unwrap(),
            s768.supports_grouped_routed(&x_bf16_m1).unwrap()
        );
    }
}
