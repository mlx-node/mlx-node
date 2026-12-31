use mlx_core::array::DType;
use mlx_core::array::MxArray;
use mlx_core::models::qwen4_exp::prefix_disk::*;
use mlx_core::models::qwen4_exp::prefix_state::Cell;
use mlx_core::models::qwen4_exp::prefix_state::LayerCell;
use mlx_core::models::qwen4_exp::prefix_state::RecurrentCell;

/// Q4PS v5 roundtrip for Int8, F32, and None recurrent layers; rejects v4
/// format tags, invalid Int8 scale geometry, unknown recurrent tags; and
/// changes fingerprint when `gpu_cores` changes.
#[test]
fn prefix_disk_v5_roundtrip_and_fingerprint_epoch() {
    let conv = MxArray::from_bfloat16(&[0x3f80u16; 16], &[1, 4, 4]).unwrap();
    let codes_in: Vec<i8> = (-64..64i8).collect();
    let scales_in: Vec<u16> = vec![0x3f80, 0x4000, 0x7fc0, 0x3c00];
    let codes = MxArray::from_int8(&codes_in, &[1, 2, 2, 32]).unwrap();
    let scales = MxArray::from_bfloat16(&scales_in, &[1, 2, 2, 1]).unwrap();
    let f32_in = vec![1.25f32, -0.5, 0.0, 4.0];
    let f32_rec = MxArray::from_float32(&f32_in, &[1, 1, 2, 2]).unwrap();

    let cell = Cell {
        grid: 1024,
        layers: vec![
            LayerCell {
                conv: Some(conv),
                recurrent: Some(RecurrentCell::Int8 {
                    codes: codes.clone(),
                    scales,
                }),
                ple_conv: None,
                index_blocks: 0,
            },
            LayerCell {
                conv: None,
                recurrent: Some(RecurrentCell::F32(f32_rec)),
                ple_conv: None,
                index_blocks: 0,
            },
            LayerCell {
                conv: None,
                recurrent: None,
                ple_conv: None,
                index_blocks: 7,
            },
        ],
        draft: None,
        is_media: false,
        rope_delta: 0,
        media_digests: Vec::new(),
        media_prompt_len: 0,
        media_splits_image: false,
    };

    let len = encoded_len(&cell);
    let mut buf = vec![0u8; len + 64];
    assert!(encode_cell_into(&cell, &mut buf).unwrap());
    assert_eq!(&buf[0..4], b"Q4PS");
    assert_eq!(u32::from_le_bytes(buf[4..8].try_into().unwrap()), 5);

    let decoded = decode_cell(&buf, 3, false, Vec::new()).unwrap();
    assert_eq!(decoded.grid, 1024);
    assert_eq!(decoded.layers.len(), 3);
    match decoded.layers[0].recurrent.as_ref().unwrap() {
        RecurrentCell::Int8 { codes, scales } => {
            assert_eq!(codes.dtype().unwrap(), DType::Int8);
            assert_eq!(scales.dtype().unwrap(), DType::BFloat16);
            assert_eq!(codes.to_int8().unwrap(), codes_in);
            assert_eq!(scales.to_uint16_native().unwrap(), scales_in);
        }
        RecurrentCell::F32(_) => panic!("expected Int8 recurrent cell"),
    }
    match decoded.layers[1].recurrent.as_ref().unwrap() {
        RecurrentCell::F32(arr) => {
            assert_eq!(arr.to_float32_vec().unwrap(), f32_in);
        }
        RecurrentCell::Int8 { .. } => panic!("expected F32 recurrent cell"),
    }
    assert!(decoded.layers[2].recurrent.is_none());
    assert_eq!(decoded.layers[2].index_blocks, 7);

    // Reject FORMAT == 4 payload.
    let mut v4_buf = buf.clone();
    v4_buf[4..8].copy_from_slice(&4u32.to_le_bytes());
    assert!(decode_cell(&v4_buf, 3, false, Vec::new()).is_none());

    // Reject unknown recurrent tag (byte immediately after 3*8 index_blocks).
    let tags_offset = 4 + 4 + 8 + 4 + 1 + 1 + 8 + 8 + 4 + 3 * 8;
    let mut bad_tag = buf.clone();
    bad_tag[tags_offset] = 9;
    assert!(decode_cell(&bad_tag, 3, false, Vec::new()).is_none());

    // Reject invalid Int8 scale geometry during encode too.
    let bad_scales = MxArray::from_bfloat16(&[0x3f80u16; 8], &[1, 2, 2, 2]).unwrap();
    let bad_cell = Cell {
        grid: 1024,
        layers: vec![LayerCell {
            conv: None,
            recurrent: Some(RecurrentCell::Int8 {
                codes,
                scales: bad_scales,
            }),
            ple_conv: None,
            index_blocks: 0,
        }],
        draft: None,
        is_media: false,
        rope_delta: 0,
        media_digests: Vec::new(),
        media_prompt_len: 0,
        media_splits_image: false,
    };
    let mut bad_buf = vec![0u8; 4096];
    assert!(!encode_cell_into(&bad_cell, &mut bad_buf).unwrap());

    // Fingerprint changes when gpu_cores changes (e.g. 10-core vs 40-core Mac).
    let cfg = mlx_core::models::qwen4_exp::memory::flash_next_config();
    let pool_cfg = mlx_paged_attn::PagedAttentionConfig {
        block_size: 32,
        num_kv_heads: 2,
        head_size: 256,
        num_layers: 1,
        gpu_memory_mb: 64,
        max_seq_len: Some(64),
        max_batch_size: Some(1),
    };
    if let Ok(pool) = mlx_paged_attn::LayerKVPool::new(
        pool_cfg.clone(),
        2,
        2,
        mlx_paged_attn::metal::MetalDtype::BFloat16,
    ) {
        let fp = |cores| {
            fingerprint_with_gpu_cores(
                "ckpt",
                None,
                None,
                &cfg,
                &pool,
                1024,
                &[],
                None,
                false,
                cores,
            )
            .unwrap()
        };
        assert_ne!(fp(10), fp(40), "fingerprint must bind gpu_cores");

        let fp_int8 = {
            let _g = mlx_core::models::qwen4_exp::decoder::scoped_prefix_state_fp32(false);
            fp(40)
        };
        let fp_fp32 = {
            let _g = mlx_core::models::qwen4_exp::decoder::scoped_prefix_state_fp32(true);
            fp(40)
        };
        assert_ne!(
            fp_int8, fp_fp32,
            "fingerprint must bind prefix_state_fp32_enabled"
        );
    }

    // NVFP4 + FP8 index pool must produce a distinct fingerprint from BF16 + BF16
    // while leaving BF16 + BF16 unchanged.
    #[cfg(not(target_os = "macos"))]
    {
        let layout = mlx_paged_attn::PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 8,
            index_dimension: 128,
        };
        if let (Ok(bf16_pool), Ok(nvfp4_pool), Ok(bf16_fp8_pool)) = (
            mlx_paged_attn::LayerKVPool::new_with_index_dtype(
                pool_cfg.clone(),
                2,
                2,
                mlx_paged_attn::metal::MetalDtype::BFloat16,
                layout,
                mlx_paged_attn::metal::MetalDtype::BFloat16,
            ),
            mlx_paged_attn::LayerKVPool::new_with_index_dtype(
                pool_cfg.clone(),
                2,
                2,
                mlx_paged_attn::metal::MetalDtype::Nvfp4,
                layout,
                mlx_paged_attn::metal::MetalDtype::Fp8E4M3,
            ),
            mlx_paged_attn::LayerKVPool::new_with_index_dtype(
                pool_cfg,
                2,
                2,
                mlx_paged_attn::metal::MetalDtype::BFloat16,
                layout,
                mlx_paged_attn::metal::MetalDtype::Fp8E4M3,
            ),
        ) {
            let fp_bf16 = fingerprint_with_gpu_cores(
                "ckpt",
                None,
                None,
                &cfg,
                &bf16_pool,
                1024,
                &[],
                None,
                false,
                0,
            )
            .unwrap();
            let fp_nvfp4 = fingerprint_with_gpu_cores(
                "ckpt",
                None,
                None,
                &cfg,
                &nvfp4_pool,
                1024,
                &[],
                None,
                false,
                0,
            )
            .unwrap();
            let fp_bf16_fp8 = fingerprint_with_gpu_cores(
                "ckpt",
                None,
                None,
                &cfg,
                &bf16_fp8_pool,
                1024,
                &[],
                None,
                false,
                0,
            )
            .unwrap();
            assert_ne!(
                fp_bf16, fp_nvfp4,
                "NVFP4+FP8 must not collide with BF16+BF16"
            );
            assert_ne!(
                fp_bf16, fp_bf16_fp8,
                "FP8 index plane must not collide with BF16 index plane"
            );
            assert_ne!(
                fp_nvfp4, fp_bf16_fp8,
                "NVFP4+FP8 must not collide with BF16+FP8"
            );
        }
    }

    // macOS Metal Int8 + FP8 E4M3 index pool must produce a distinct prefix-disk
    // fingerprint from Int8 + BF16 index pool so persisted prefix files never
    // alias across index dtypes.
    #[cfg(target_os = "macos")]
    {
        let mut metal_pool_cfg = pool_cfg;
        metal_pool_cfg.gpu_memory_mb = mlx_paged_attn::MIN_GPU_MEMORY_MB;
        let layout = mlx_paged_attn::PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 8,
            index_dimension: 128,
        };
        let int8_bf16_pool = mlx_paged_attn::LayerKVPool::new_with_index_dtype(
            metal_pool_cfg.clone(),
            2,
            2,
            mlx_paged_attn::metal::MetalDtype::Int8,
            layout,
            mlx_paged_attn::metal::MetalDtype::BFloat16,
        )
        .expect("macOS Metal Int8+BF16 LayerKVPool must build");
        let int8_fp8_pool = mlx_paged_attn::LayerKVPool::new_with_index_dtype(
            metal_pool_cfg,
            2,
            2,
            mlx_paged_attn::metal::MetalDtype::Int8,
            layout,
            mlx_paged_attn::metal::MetalDtype::Fp8E4M3,
        )
        .expect("macOS Metal Int8+FP8 LayerKVPool must build");
        let fp_int8_bf16 = fingerprint_with_gpu_cores(
            "ckpt",
            None,
            None,
            &cfg,
            &int8_bf16_pool,
            1024,
            &[],
            None,
            false,
            40,
        )
        .unwrap();
        let fp_int8_fp8 = fingerprint_with_gpu_cores(
            "ckpt",
            None,
            None,
            &cfg,
            &int8_fp8_pool,
            1024,
            &[],
            None,
            false,
            40,
        )
        .unwrap();
        assert_ne!(
            fp_int8_bf16, fp_int8_fp8,
            "Int8+FP8 index pool must not collide with Int8+BF16 prefix-disk fingerprint"
        );
    }
}
