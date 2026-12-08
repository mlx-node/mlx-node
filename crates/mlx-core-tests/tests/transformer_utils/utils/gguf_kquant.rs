use mlx_core::utils::gguf_kquant::{
    KQUANT_FORMATS, KQuantFormat, KQuantRepacker, KQuantScales, QK_K, repack_kquant,
};

#[test]
fn repack_shapes_follow_the_array_contract() {
    for (format, k) in [
        (KQuantFormat::Q2K, 512),
        (KQuantFormat::Q3K, 256),
        (KQuantFormat::Q4K, 256),
        (KQuantFormat::Q5K, 512),
        (KQuantFormat::Q6K, 1024),
        (KQuantFormat::IQ4NL, 64),
        (KQuantFormat::IQ4XS, 512),
        (KQuantFormat::IQ3S, 256),
        (KQuantFormat::IQ2XXS, 512),
        (KQuantFormat::IQ2XS, 256),
        (KQuantFormat::IQ2S, 512),
        (KQuantFormat::IQ3XXS, 256),
        (KQuantFormat::IQ1S, 512),
        (KQuantFormat::IQ1M, 256),
    ] {
        let rows = 3;
        let blocks = vec![0u8; rows * (k / format.block_size()) * format.block_bytes()];
        let out = repack_kquant(format, &blocks, rows, k).expect("repack");
        assert_eq!(out.weight.len(), rows * format.weight_cols(k));
        assert_eq!(out.biases.len(), rows * format.biases_cols(k));
        let scales_len = match &out.scales {
            KQuantScales::Signed(v) => v.len(),
            KQuantScales::Unsigned(v) => v.len(),
        };
        assert_eq!(scales_len, rows * format.scales_cols(k));
    }
}

/// The grid formats keep ggml's bytes: `.weight` + `.scales` + `.biases`
/// per 256 values equal the ggml block, except IQ1_M's 2 extra bytes for
/// the f16 `d` the contract makes explicit and IQ3_S's 4 for its scale
/// nibbles stored one per byte.
#[test]
fn grid_formats_keep_ggml_bytes_per_block() {
    for (format, extra) in [
        (KQuantFormat::IQ2XXS, 0),
        (KQuantFormat::IQ2XS, 0),
        (KQuantFormat::IQ2S, 0),
        (KQuantFormat::IQ3XXS, 0),
        (KQuantFormat::IQ1S, 0),
        (KQuantFormat::IQ1M, 2),
        (KQuantFormat::IQ3S, 4),
    ] {
        let k = QK_K;
        let ours = format.weight_cols(k) * 4 + format.scales_cols(k) + format.biases_cols(k) * 2;
        assert_eq!(
            ours,
            format.block_bytes() + extra,
            "{}: {ours} bytes per 256 values vs ggml {}",
            format.mlx_mode(),
            format.block_bytes()
        );
        assert!(format.is_grid() && !format.scales_are_signed());
    }
    assert_eq!(KQUANT_FORMATS.len(), 14);
    for f in KQUANT_FORMATS {
        assert!(
            KQUANT_FORMATS
                .iter()
                .filter(|g| g.gguf_type() == f.gguf_type())
                .count()
                == 1
        );
    }
}

#[test]
fn repack_rejects_a_truncated_payload() {
    let blocks = vec![0u8; 209];
    let err = repack_kquant(KQuantFormat::Q6K, &blocks, 1, 256).expect_err("short payload");
    assert!(err.reason.contains("expected 210 bytes"), "{}", err.reason);
}

#[test]
fn repack_rejects_a_k_that_is_not_a_super_block_multiple() {
    let blocks = vec![0u8; 210];
    let err = repack_kquant(KQuantFormat::Q6K, &blocks, 1, 128).expect_err("bad K");
    assert!(err.reason.contains("multiple of 256"), "{}", err.reason);
}

/// Deterministic block bytes: fixed-seed LCG, no wall clock and no `rand`.
fn lcg_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u8
        })
        .collect()
}

#[test]
fn chunked_repack_equals_whole_tensor_repack() {
    for (format, k) in [
        (KQuantFormat::Q2K, 768),
        (KQuantFormat::Q3K, 512),
        (KQuantFormat::Q4K, 512),
        (KQuantFormat::Q5K, 256),
        (KQuantFormat::Q6K, 768),
        (KQuantFormat::IQ4NL, 96),
        (KQuantFormat::IQ4XS, 512),
        (KQuantFormat::IQ3S, 768),
        (KQuantFormat::IQ2XXS, 512),
        (KQuantFormat::IQ2XS, 768),
        (KQuantFormat::IQ2S, 256),
        (KQuantFormat::IQ3XXS, 512),
        (KQuantFormat::IQ1S, 768),
        (KQuantFormat::IQ1M, 512),
    ] {
        let rows = 5;
        let row_bytes = format.row_bytes(k);
        let blocks = lcg_bytes(u64::from(format.gguf_type()), rows * row_bytes);
        let whole = repack_kquant(format, &blocks, rows, k).expect("whole-tensor repack");

        for chunk_rows in [1, 2, 5] {
            let mut repacker = KQuantRepacker::new(format, k, rows).expect("repacker");
            let mut done = 0;
            while done < rows {
                let n = chunk_rows.min(rows - done);
                let at = done * row_bytes;
                repacker
                    .push_rows(&blocks[at..at + n * row_bytes], n)
                    .expect("push chunk");
                done += n;
            }
            assert_eq!(repacker.rows(), rows);
            assert_eq!(
                repacker.finish(),
                whole,
                "{} chunked {chunk_rows} rows at a time",
                format.mlx_mode()
            );
        }
    }
}

#[test]
fn repacker_grows_past_its_row_hint() {
    let (format, k) = (KQuantFormat::Q5K, 256);
    let blocks = lcg_bytes(7, 4 * format.row_bytes(k));
    let mut repacker = KQuantRepacker::new(format, k, 0).expect("repacker");
    repacker.push_rows(&blocks, 4).expect("push rows");
    assert_eq!(repacker.rows(), 4);
    assert_eq!(
        repacker.finish(),
        repack_kquant(format, &blocks, 4, k).expect("whole-tensor repack")
    );
}

#[test]
fn push_rows_rejects_a_chunk_that_is_not_whole_rows() {
    let mut repacker = KQuantRepacker::new(KQuantFormat::Q4K, 256, 2).expect("repacker");
    let err = repacker.push_rows(&[0u8; 143], 1).expect_err("partial row");
    assert!(err.reason.contains("expected 144 bytes"), "{}", err.reason);
}
