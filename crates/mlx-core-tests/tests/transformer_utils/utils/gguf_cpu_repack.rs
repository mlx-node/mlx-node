use std::collections::HashMap;
use std::time::Instant;

use mlx_core::array::alloc::{DstPtrs, OutLayout, SendPtr};
use mlx_core::array::{DType, MxArray};
use mlx_core::models::quant_dispatch::kquant_tile_rows;
use mlx_core::utils::gguf::{GgufFile, GgufTensorInfo, GgufTensorType};
use mlx_core::utils::gguf_cpu_repack::{
    decode_affine_band_into, load_quantized_tensor_for_test as load_quantized_tensor,
    tile_rows_into,
};
use mlx_core::utils::gguf_gpu::RepackDst;

fn random_bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

fn info(ty: GgufTensorType, rows: usize, k: usize) -> GgufTensorInfo {
    GgufTensorInfo {
        name: "blk.0.ffn_down.weight".to_string(),
        n_dims: 2,
        dims: vec![k as u64, rows as u64],
        tensor_type: ty,
        offset: 0,
    }
}

fn le_bytes(a: &MxArray) -> Vec<u8> {
    MxArray::eval_arrays_with_context(&[a], "gguf_cpu_repack test").unwrap();
    match a.dtype().unwrap() {
        DType::Uint32 => a
            .to_uint32()
            .unwrap()
            .to_vec()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect(),
        DType::Uint8 => a.to_uint8().unwrap(),
        DType::Int8 => a.to_int8().unwrap().into_iter().map(|v| v as u8).collect(),
        DType::Float16 | DType::BFloat16 => a
            .to_uint16_native()
            .unwrap()
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect(),
        other => panic!("unexpected dtype {other:?}"),
    }
}

#[test]
fn decode_affine_band_equals_load_quantized_tensor() {
    let (rows, k) = (7usize, 96usize);
    for (i, ty) in [
        GgufTensorType::Q4_0,
        GgufTensorType::Q4_1,
        GgufTensorType::Q5_0,
        GgufTensorType::Q5_1,
        GgufTensorType::Q8_0,
        GgufTensorType::MXFP4,
    ]
    .into_iter()
    .enumerate()
    {
        let t = info(ty, rows, k);
        let row_bytes = k / ty.block_size() * ty.type_size();
        let blocks = random_bytes(rows * row_bytes, 11 + i as u64);
        let gguf = GgufFile {
            version: 3,
            tensor_count: 1,
            metadata: HashMap::new(),
            tensors: vec![t.clone()],
            alignment: 32,
            data_offset: 0,
        };
        let want = load_quantized_tensor(&mut std::io::Cursor::new(&blocks), &gguf, &t).unwrap();
        let (dst, ptrs) = RepackDst::alloc(&t, OutLayout::RowMajor).unwrap();
        for (row0, n) in [(5usize, 2usize), (0, 2), (2, 3)] {
            decode_affine_band_into(
                ty,
                &blocks[row0 * row_bytes..(row0 + n) * row_bytes],
                row0,
                n,
                k,
                &ptrs,
            )
            .unwrap();
        }
        let got: Vec<(&str, &MxArray)> = [(".weight", Some(&dst.weight))]
            .into_iter()
            .chain([
                (".scales", dst.scales.as_ref()),
                (".biases", dst.biases.as_ref()),
            ])
            .filter_map(|(s, a)| a.map(|a| (s, a)))
            .collect();
        assert_eq!(got.len(), want.len(), "{ty:?}: array count");
        for (suffix, a) in got {
            let (_, w) = want
                .iter()
                .find(|(name, _)| name.ends_with(suffix))
                .unwrap_or_else(|| panic!("{ty:?}: oracle has no {suffix}"));
            assert_eq!(
                a.dtype().unwrap(),
                w.dtype().unwrap(),
                "{ty:?}{suffix} dtype"
            );
            assert_eq!(
                a.shape().unwrap().to_vec(),
                w.shape().unwrap().to_vec(),
                "{ty:?}{suffix} shape"
            );
            let (g, e) = (le_bytes(a), le_bytes(w));
            let bad = g.iter().zip(&e).filter(|(x, y)| x != y).count();
            assert_eq!(
                (g.len(), bad),
                (e.len(), 0),
                "{ty:?}{suffix}: (bytes, mismatched)"
            );
        }
    }
}

/// Reference GGML `ggml_ue4m3_to_fp32` (ggml-impl.h:502) and
/// `dequantize_row_nvfp4` (ggml-quants.c:589).
fn ggml_dequantize_nvfp4_ref(blocks: &[u8], rows: usize, k: usize) -> Vec<f32> {
    const KVALUES_FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    fn ue4m3_to_f32(x: u8) -> f32 {
        if x == 0 || x == 0x7F {
            return 0.0;
        }
        let exp = i32::from((x >> 3) & 0xF);
        let man = f32::from(x & 0x7);
        let raw = if exp == 0 {
            man * 2.0f32.powi(-9)
        } else {
            (1.0 + man / 8.0) * 2.0f32.powi(exp - 7)
        };
        raw * 0.5
    }
    let mut out = vec![0.0f32; rows * k];
    for (bi, block) in blocks.as_chunks::<36>().0.iter().enumerate() {
        let base = bi * 64;
        for s in 0..4 {
            let d = ue4m3_to_f32(block[s]);
            let yb = &mut out[base + s * 16..base + (s + 1) * 16];
            for j in 0..8 {
                let q = block[4 + s * 8 + j];
                yb[j] = f32::from(KVALUES_FP4[(q & 0x0F) as usize]) * d;
                yb[j + 8] = f32::from(KVALUES_FP4[(q >> 4) as usize]) * d;
            }
        }
    }
    out
}

#[test]
fn decode_nvfp4_band_matches_load_quantized_tensor_and_ggml_dequant() {
    let (rows, k) = (7usize, 128usize);
    let ty = GgufTensorType::NVFP4;
    let t = info(ty, rows, k);
    let row_bytes = k / ty.block_size() * ty.type_size();
    let mut blocks = random_bytes(rows * row_bytes, 40);
    // Clamp UE4M3 scales into the valid unsigned finite domain 0x00..=0x7E
    // (matching `ggml_fp32_to_ue4m3`), so neither GGML nor MLX sees NaN/signed scales.
    for block in blocks.as_chunks_mut::<36>().0 {
        for d in &mut block[0..4] {
            *d &= 0x7F;
            if *d == 0x7F {
                *d = 0x7E;
            }
        }
    }
    let gguf = GgufFile {
        version: 3,
        tensor_count: 1,
        metadata: HashMap::new(),
        tensors: vec![t.clone()],
        alignment: 32,
        data_offset: 0,
    };
    let want = load_quantized_tensor(&mut std::io::Cursor::new(&blocks), &gguf, &t).unwrap();
    let (dst, ptrs) = RepackDst::alloc(&t, OutLayout::RowMajor).unwrap();
    for (row0, n) in [(5usize, 2usize), (0, 2), (2, 3)] {
        decode_affine_band_into(
            ty,
            &blocks[row0 * row_bytes..(row0 + n) * row_bytes],
            row0,
            n,
            k,
            &ptrs,
        )
        .unwrap();
    }
    assert!(dst.biases.is_none(), "NVFP4 has no biases");
    assert_eq!(want.len(), 2, "NVFP4 yields weight + scales");
    let scales = dst.scales.as_ref().unwrap();
    for (suffix, a) in [(".weight", &dst.weight), (".scales", scales)] {
        let (_, w) = want
            .iter()
            .find(|(name, _)| name.ends_with(suffix))
            .unwrap();
        assert_eq!(
            a.dtype().unwrap(),
            w.dtype().unwrap(),
            "NVFP4{suffix} dtype"
        );
        assert_eq!(
            a.shape().unwrap().to_vec(),
            w.shape().unwrap().to_vec(),
            "NVFP4{suffix} shape"
        );
        assert_eq!(le_bytes(a), le_bytes(w), "NVFP4{suffix} bytes");
    }
    // Verify MLX native `"nvfp4"` dequantization matches GGML `dequantize_row_nvfp4` bit-for-bit.
    let mode = std::ffi::CString::new("nvfp4").unwrap();
    let handle = unsafe {
        mlx_sys::mlx_dequantize(
            dst.weight.as_raw_ptr(),
            scales.as_raw_ptr(),
            std::ptr::null_mut(),
            16,
            4,
            DType::Float32 as i32,
            mode.as_ptr(),
        )
    };
    assert!(!handle.is_null(), "MLX nvfp4 dequantize failed");
    let deq = MxArray::from_handle(handle, "nvfp4_dequant").unwrap();
    deq.eval();
    let got_f32: Vec<f32> = deq.to_float32().unwrap().to_vec();
    let ref_f32 = ggml_dequantize_nvfp4_ref(&blocks, rows, k);
    assert_eq!(got_f32.len(), ref_f32.len());
    for (idx, (&g, &r)) in got_f32.iter().zip(&ref_f32).enumerate() {
        assert_eq!(
            g,
            r,
            "NVFP4 dequant mismatch at elem {idx}: mlx={g} ({:#x}) vs ggml={r} ({:#x})",
            g.to_bits(),
            r.to_bits()
        );
    }
}

fn tile_case<T: Copy + PartialEq + std::fmt::Debug>(
    name: &str,
    data: Vec<T>,
    whole: MxArray,
    read: impl Fn(&MxArray) -> Vec<T>,
    rows: usize,
    cols: usize,
    unit: usize,
) {
    let want = read(&kquant_tile_rows(&whole, unit as i64).unwrap());
    let mut dst = vec![data[0]; rows * cols];
    let mut row0 = 0;
    for band in [64usize, 128, 64] {
        tile_rows_into(
            &mut dst,
            &data[row0 * cols..(row0 + band) * cols],
            row0,
            band,
            cols,
            unit,
        );
        row0 += band;
    }
    assert_eq!(row0, rows);
    let bad = dst.iter().zip(&want).filter(|(a, b)| a != b).count();
    assert_eq!(
        (dst.len(), bad),
        (want.len(), 0),
        "{name}: (len, mismatched)"
    );
}

#[test]
fn tile_rows_into_equals_kquant_tile_rows() {
    let rows = 256usize;
    let bytes = random_bytes(rows * 48 * 4, 5);
    let u32s: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let w = MxArray::from_uint32(&u32s, &[rows as i64, 48]).unwrap();
    tile_case(
        "u32",
        u32s,
        w,
        |a| a.to_uint32().unwrap().to_vec(),
        rows,
        48,
        4,
    );
    let u8s = random_bytes(rows * 24, 6);
    let s = MxArray::from_uint8(&u8s, &[rows as i64, 24]).unwrap();
    tile_case("u8", u8s, s, |a| a.to_uint8().unwrap(), rows, 24, 12);
    let u16s: Vec<u16> = random_bytes(rows * 16 * 2, 7)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c) & 0x3BFF)
        .collect();
    let b = MxArray::from_float16(&u16s, &[rows as i64, 16]).unwrap();
    tile_case(
        "u16",
        u16s,
        b,
        |a| a.to_uint16_native().unwrap(),
        rows,
        16,
        2,
    );
}

#[test]
#[ignore = "bench: 1 GiB Q4_0 CPU decode"]
fn bench_q4_0_cpu_decode() {
    let k = 4096usize;
    let ty = GgufTensorType::Q4_0;
    let row_bytes = k / 32 * 18;
    let rows = (1usize << 30) / row_bytes;
    let mut src = random_bytes(rows * row_bytes, 3);
    for b in src.as_chunks_mut::<18>().0 {
        b[0..2].copy_from_slice(&0x2000u16.to_le_bytes());
    }
    let mut weight = vec![0u32; rows * k / 32 * 4];
    let mut scales = vec![0u16; rows * k / 32];
    let ptrs = DstPtrs {
        weight: SendPtr(weight.as_mut_ptr().cast()),
        scales: Some(SendPtr(scales.as_mut_ptr().cast())),
        biases: None,
        rows,
        k,
        layout: OutLayout::RowMajor,
    };
    let threads = 8;
    let per = rows.div_ceil(threads);
    let mut best = f64::MAX;
    for _ in 0..3 {
        let t0 = Instant::now();
        std::thread::scope(|s| {
            for i in 0..threads {
                let (row0, src) = (i * per, &src);
                let n = per.min(rows - row0);
                let ptrs = &ptrs;
                s.spawn(move || {
                    let band = &src[row0 * row_bytes..(row0 + n) * row_bytes];
                    decode_affine_band_into(ty, band, row0, n, k, ptrs).unwrap();
                });
            }
        });
        best = best.min(t0.elapsed().as_secs_f64());
    }
    let gbs = (rows * row_bytes) as f64 / best / 1e9;
    println!(
        "BENCH q4_0 cpu decode: {} B, {threads} threads, best {best:.3} s, {gbs:.2} GB/s",
        rows * row_bytes
    );
    assert!(weight.iter().any(|&w| w != 0) && scales.iter().all(|&s| s == 0x2000));
}

#[test]
fn mxfp8_cpu_repack_matches_load_quantized_tensor_and_c_dequant() {
    use std::ffi::CString;
    use std::io::Cursor;

    // Test 2D [128, 64], 3D [4, 64, 64], and small [32, 32] with E4M3 edge codes & E8M0 e=0..254.
    for (name, dims) in [
        ("blk.20.attn_q.weight", vec![64u64, 128]),
        ("blk.20.ffn_down_exps.weight", vec![64u64, 64, 4]),
        ("blk.20.small.weight", vec![32u64, 32]),
    ] {
        let k = dims[0] as usize;
        let rows: usize = dims[1..].iter().map(|&d| d as usize).product();
        let blocks_per_row = k / 32;
        let total_blocks = rows * blocks_per_row;
        let mut raw = vec![0u8; total_blocks * 33];
        for b in 0..total_blocks {
            let off = b * 33;
            // Cover E8M0 e = 0..=254 (avoid 255 NaN)
            raw[off] = ((b * 7) % 255) as u8;
            for j in 0..32 {
                // Cover E4M3 edge codes (0x00, 0x80, 0x01, 0x38=1.0, 0x7E=448, 0xFE=-448, avoiding 0x7F/0xFF NaN)
                let code = ((b * 13 + j * 11) % 254) as u8;
                let code = if code == 0x7F { 0x7E } else { code };
                raw[off + 1 + j] = code;
            }
        }

        let info = GgufTensorInfo {
            name: name.into(),
            n_dims: dims.len() as u32,
            dims: dims.clone(),
            tensor_type: GgufTensorType::MXFP8,
            offset: 0,
        };
        let gguf = GgufFile {
            version: 3,
            tensor_count: 1,
            metadata: HashMap::new(),
            tensors: vec![info.clone()],
            data_offset: 0,
            alignment: 32,
        };

        let loaded: HashMap<String, MxArray> =
            load_quantized_tensor(&mut Cursor::new(&raw), &gguf, &info)
                .unwrap()
                .into_iter()
                .collect();
        let w_ref = &loaded[name];
        let s_ref = &loaded[&format!("{}.scales", name.strip_suffix(".weight").unwrap())];
        assert_eq!(w_ref.dtype().unwrap(), DType::Uint32);
        assert_eq!(s_ref.dtype().unwrap(), DType::Uint8);

        // Repack via decode_affine_band_into across split row bands
        let mut w_dst = vec![0u32; rows * blocks_per_row * 8];
        let mut s_dst = vec![0u8; rows * blocks_per_row];
        let ptrs = DstPtrs {
            weight: SendPtr(w_dst.as_mut_ptr().cast()),
            scales: Some(SendPtr(s_dst.as_mut_ptr())),
            biases: None,
            rows,
            k,
            layout: OutLayout::RowMajor,
        };
        let row_bytes = blocks_per_row * 33;
        let split = rows / 2;
        decode_affine_band_into(
            GgufTensorType::MXFP8,
            &raw[..split * row_bytes],
            0,
            split,
            k,
            &ptrs,
        )
        .unwrap();
        decode_affine_band_into(
            GgufTensorType::MXFP8,
            &raw[split * row_bytes..],
            split,
            rows - split,
            k,
            &ptrs,
        )
        .unwrap();
        assert_eq!(w_dst, w_ref.to_uint32().unwrap().to_vec());
        assert_eq!(s_dst, s_ref.to_uint8().unwrap());

        // Verify MLX `mlx_dequantize("mxfp8")` matches `decode_mxfp8_rows` bit-for-bit!
        let mode_c = CString::new("mxfp8").unwrap();
        let w_2d = w_ref
            .reshape(&[rows as i64, (blocks_per_row * 8) as i64])
            .unwrap();
        let s_2d = s_ref
            .reshape(&[rows as i64, blocks_per_row as i64])
            .unwrap();
        let handle = unsafe {
            mlx_sys::mlx_dequantize(
                w_2d.as_raw_ptr(),
                s_2d.as_raw_ptr(),
                std::ptr::null_mut(),
                32,
                8,
                DType::Float32 as i32,
                mode_c.as_ptr(),
            )
        };
        let mlx_f32 = MxArray::from_handle(handle, "mxfp8_dequant_test")
            .unwrap()
            .to_float32()
            .unwrap();
        let mut ref_f32 = vec![0.0f32; rows * k];
        mlx_core::utils::gguf::decode_mxfp8_rows(&raw, &mut ref_f32).unwrap();
        let mut normal_checked = 0usize;
        let mut zero_scale_checked = 0usize;
        for (idx, (&a, &b)) in mlx_f32.iter().zip(ref_f32.iter()).enumerate() {
            let block_e = raw[(idx / 32) * 33];
            if block_e == 0 {
                // Upstream MLX `e8m0_to_float` uses `as_type<float>(uint32_t(e) << 23)`,
                // which produces 0.0f for e == 0, whereas ggml special-cases e == 0 to 2^-127.
                assert_eq!(a, 0.0, "{name} idx={idx} (e=0): expected MLX 0.0, got {a}");
                zero_scale_checked += 1;
                continue;
            }
            if (a == 0.0 && b == 0.0) || (a == 0.0 && b.abs() < f32::MIN_POSITIVE) {
                continue;
            }
            normal_checked += 1;
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{name} idx={idx} (e={block_e}): mlx={a} ({:#010x}) vs ref={b} ({:#010x})",
                a.to_bits(),
                b.to_bits()
            );
        }
        assert!(
            normal_checked > 0 && zero_scale_checked > 0,
            "{name}: expected both normal ({normal_checked}) and e=0 ({zero_scale_checked}) values checked"
        );
    }
}
