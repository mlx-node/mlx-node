use mlx_core::array::{DType, MxArray};
use mlx_core::nn::embedding::{Embedding, dequantize};
use mlx_sys as sys;

/// Affine-quantize a 2D bf16 weight via `mlx_quantize`, returning
/// `(packed_weight, scales, biases)`.
fn quantize_affine(weight: &MxArray, group_size: i32, bits: i32) -> (MxArray, MxArray, MxArray) {
    let mut out_q: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_s: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_b: *mut sys::mlx_array = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_quantize(
            weight.as_raw_ptr(),
            group_size,
            bits,
            c"affine".as_ptr(),
            &mut out_q,
            &mut out_s,
            &mut out_b,
        )
    };
    assert!(ok, "mlx_quantize affine failed");
    assert!(!out_b.is_null(), "affine quantize must return biases");
    (
        MxArray::from_handle(out_q, "q").expect("q"),
        MxArray::from_handle(out_s, "s").expect("s"),
        MxArray::from_handle(out_b, "b").expect("b"),
    )
}

/// MXFP8-quantize a 2D bf16 weight, returning `(packed_weight, scales)`
/// (mxfp8 has no biases).
fn quantize_mxfp8(weight: &MxArray) -> (MxArray, MxArray) {
    let mut out_q: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_s: *mut sys::mlx_array = std::ptr::null_mut();
    let mut out_b: *mut sys::mlx_array = std::ptr::null_mut();
    let ok = unsafe {
        sys::mlx_quantize(
            weight.as_raw_ptr(),
            32, // mxfp8 group_size
            8,  // mxfp8 bits
            c"mxfp8".as_ptr(),
            &mut out_q,
            &mut out_s,
            &mut out_b,
        )
    };
    assert!(ok, "mlx_quantize mxfp8 failed");
    (
        MxArray::from_handle(out_q, "q").expect("q"),
        MxArray::from_handle(out_s, "s").expect("s"),
    )
}

fn to_f32_vec(a: &MxArray) -> Vec<f32> {
    a.astype(DType::Float32)
        .expect("astype f32")
        .to_float32()
        .expect("to_float32")
        .to_vec()
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// PACKED affine embedding: `forward(indices)` (gather-then-dequant) must
/// equal dequantize-full-table-THEN-gather within quant tolerance.
#[test]
fn packed_affine_forward_matches_dequant_full_then_gather() {
    let vocab = 8i64;
    let hidden = 64i64; // one affine group of 64
    let n = (vocab * hidden) as usize;
    let data: Vec<f32> = (0..n).map(|i| ((i % 13) as f32 - 6.0) * 0.02).collect();
    let dense = MxArray::from_float32(&data, &[vocab, hidden])
        .expect("from_float32")
        .astype(DType::BFloat16)
        .expect("bf16");
    let (qw, qs, qb) = quantize_affine(&dense, 64, 4);

    let mut emb = Embedding::new(vocab as u32, hidden as u32).expect("new");
    emb.load_quantized_packed(&qw, &qs, Some(&qb), 64, 4, "affine")
        .expect("load packed affine");
    assert!(emb.is_packed_quantized());

    let idx = MxArray::from_int32(&[0, 3, 7, 1], &[4]).expect("idx");

    // gather-then-dequant (our forward)
    let got = emb.forward(&idx).expect("forward");
    assert_eq!(
        emb.packed_full_dequant_calls(),
        0,
        "packed forward must not request a full-table dequantization"
    );
    // dequant-full-table-then-gather (reference)
    let full = dequantize(&qw, &qs, Some(&qb), 64, 4, "affine").expect("dequant full");
    let ref_rows = full.take(&idx, 0).expect("gather ref");

    let max_err = max_abs_err(&to_f32_vec(&got), &to_f32_vec(&ref_rows));
    assert!(
        max_err < 1e-3,
        "packed affine forward must match dequant-then-gather: max_err={max_err}"
    );
}

/// Gemma4 untied `embed_tokens` footprint optimization: loading the quantized
/// table via `load_quantized_packed` (gather-then-dequant, ~168 MiB packed)
/// instead of the legacy dense `load_quantized` (dequant-whole-table-then-
/// gather, ~1.34 GiB bf16) must be BYTE-IDENTICAL at the lookup — at gemma4's
/// 2-bit affine `embed_tokens` shape class. Unlike
/// `packed_affine_forward_matches_dequant_full_then_gather` (max_err < 1e-3),
/// this asserts EXACT equality: affine dequant is per-element with no
/// cross-row reduction, so gather-then-dequant equals dequant-then-gather
/// bit-for-bit. Guards the `persistence.rs` untied embed_tokens packed-load
/// change.
#[test]
fn packed_affine_2bit_lookup_byte_identical_to_legacy_dense() {
    let vocab = 16i64;
    let hidden = 64i64; // one affine group of 64 at 2-bit (gemma4 embed_tokens class)
    let n = (vocab * hidden) as usize;
    let data: Vec<f32> = (0..n).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
    let dense = MxArray::from_float32(&data, &[vocab, hidden])
        .expect("from_float32")
        .astype(DType::BFloat16)
        .expect("bf16");
    let (qw, qs, qb) = quantize_affine(&dense, 64, 2);

    let idx = MxArray::from_int32(&[0, 5, 15, 3, 8], &[5]).expect("idx");

    // Legacy dense path: load_quantized dequantizes the whole table, then forward gathers.
    let mut emb_dense = Embedding::new(vocab as u32, hidden as u32).expect("new dense");
    emb_dense
        .load_quantized(&qw, &qs, Some(&qb), 64, 2, "affine")
        .expect("load dense");
    let out_dense = emb_dense.forward(&idx).expect("forward dense");

    // Packed path: load_quantized_packed keeps it packed; forward gathers rows then dequantizes.
    let mut emb_packed = Embedding::new(vocab as u32, hidden as u32).expect("new packed");
    emb_packed
        .load_quantized_packed(&qw, &qs, Some(&qb), 64, 2, "affine")
        .expect("load packed");
    assert!(emb_packed.is_packed_quantized());
    let out_packed = emb_packed.forward(&idx).expect("forward packed");

    let a = to_f32_vec(&out_dense);
    let b = to_f32_vec(&out_packed);
    assert_eq!(a.len(), b.len(), "lookup shape mismatch");
    let max_err = max_abs_err(&a, &b);
    assert_eq!(
        max_err, 0.0,
        "packed 2-bit affine lookup must be byte-identical to legacy dense: max_err={max_err}"
    );
}

/// PACKED embedding must NOT keep the full `[vocab, hidden]` dense table from
/// `new()` resident: `load_quantized_packed` replaces `self.weight` with a
/// tiny placeholder, and `get_weight()` dequantizes the FULL table on demand
/// from the packed backend — returning correct `[vocab, hidden]` data, never
/// the placeholder or the stale random init. (Regression for the Codex [high]
/// finding: the packed path previously left the full random table installed.)
#[test]
fn packed_get_weight_dequantizes_not_placeholder() {
    let vocab = 8i64;
    let hidden = 64i64; // one affine group of 64
    let n = (vocab * hidden) as usize;
    let data: Vec<f32> = (0..n).map(|i| ((i % 11) as f32 - 5.0) * 0.02).collect();
    let dense = MxArray::from_float32(&data, &[vocab, hidden])
        .expect("from_float32")
        .astype(DType::BFloat16)
        .expect("bf16");
    let (qw, qs, qb) = quantize_affine(&dense, 64, 4);

    let mut emb = Embedding::new(vocab as u32, hidden as u32).expect("new");
    emb.load_quantized_packed(&qw, &qs, Some(&qb), 64, 4, "affine")
        .expect("load packed affine");
    assert!(emb.is_packed_quantized());

    // The on-disk placeholder is tiny — the full dense table is NOT resident.
    assert_eq!(
        emb.raw_weight_for_test()
            .shape()
            .expect("placeholder shape")
            .as_ref(),
        &[1, 1],
        "packed load must replace self.weight with a [1,1] placeholder"
    );

    // get_weight() must return the CORRECT full table (shape + values), via
    // on-demand dequant — NOT the [1,1] placeholder, NOT stale random init.
    let got = emb.get_weight();
    assert_eq!(
        emb.packed_full_dequant_calls(),
        1,
        "the tripwire must observe an explicit packed get_weight() call"
    );
    assert_eq!(
        got.shape().expect("get_weight shape").as_ref(),
        &[vocab, hidden],
        "packed get_weight() must return the full [vocab, hidden] table"
    );
    let full = dequantize(&qw, &qs, Some(&qb), 64, 4, "affine").expect("dequant full");
    let max_err = max_abs_err(&to_f32_vec(&got), &to_f32_vec(&full));
    assert!(
        max_err < 1e-6,
        "packed get_weight() must equal the on-demand dequantized table: max_err={max_err}"
    );
}

/// PACKED mxfp8 embedding: same gather-then-dequant equivalence (mode-aware,
/// no biases).
#[test]
fn packed_mxfp8_forward_matches_dequant_full_then_gather() {
    let vocab = 8i64;
    let hidden = 64i64; // two mxfp8 groups of 32
    let n = (vocab * hidden) as usize;
    let data: Vec<f32> = (0..n).map(|i| ((i % 9) as f32 - 4.0) * 0.03).collect();
    let dense = MxArray::from_float32(&data, &[vocab, hidden])
        .expect("from_float32")
        .astype(DType::BFloat16)
        .expect("bf16");
    let (qw, qs) = quantize_mxfp8(&dense);

    let mut emb = Embedding::new(vocab as u32, hidden as u32).expect("new");
    emb.load_quantized_packed(&qw, &qs, None, 32, 8, "mxfp8")
        .expect("load packed mxfp8");

    let idx = MxArray::from_int32(&[2, 5, 0], &[3]).expect("idx");
    let got = emb.forward(&idx).expect("forward");
    let full = dequantize(&qw, &qs, None, 32, 8, "mxfp8").expect("dequant full");
    let ref_rows = full.take(&idx, 0).expect("gather ref");

    let max_err = max_abs_err(&to_f32_vec(&got), &to_f32_vec(&ref_rows));
    assert!(
        max_err < 1e-3,
        "packed mxfp8 forward must match dequant-then-gather: max_err={max_err}"
    );
}

/// PACKED q4k/q6k/q2k/iq2xxs/iq1m embeddings (the GGUF K-quant import path): a repacked
/// `token_embd` group loaded via `load_quantized_packed` must
/// gather-then-dequant in `forward` and quantized-matmul in `as_linear`,
/// both returning finite values that match a reference `mlx_dequantize` in
/// the corresponding K-quant mode. Regression guard for this branch: the embedding
/// consumers used to hardcode "affine", which cannot decode a K-quant group
/// (its integer `.scales` fail affine's floating-scale check), so a K-quant
/// embedding could not load end-to-end. Q4_K is the exact UD-Q4_K_XL input
/// embedding format; Q6_K covers the tied-head-capable symmetric layout;
/// IQ2_XXS, IQ1_M and IQ3_S cover the grid formats (the Unsloth UD-IQ*
/// mixes' `token_embd`), whose `.weight` is native grid-index words
/// (IQ3_S: three words per unit, the third its sign bits).
/// Q2_K is the 2-bit mix's `token_embd` candidate (two 16-value groups per
/// 32-code unit, (sc, m) nibble pairs). All groups are built through the
/// production repacker from synthetic ggml super-block bytes, so the whole
/// import→decode chain is exercised.
#[test]
fn packed_q4k_q6k_q2k_and_grid_forward_and_as_linear_match_reference_dequant() {
    use mlx_core::utils::gguf_kquant::{KQuantFormat, KQuantScales, QK_K, repack_kquant};

    let vocab = 6i64;
    let hidden = 256i64; // one K-quant super-block per row
    let k = hidden as usize;
    let rows = vocab as usize;
    for (fmt, group_size, bits) in [
        (KQuantFormat::Q4K, 32, 4),
        (KQuantFormat::Q6K, 16, 6),
        (KQuantFormat::Q2K, 16, 2),
        (KQuantFormat::IQ2XXS, 32, 1),
        (KQuantFormat::IQ1M, 32, 1),
        (KQuantFormat::IQ3S, 32, 3),
    ] {
        let mode = fmt.mlx_mode();
        let block_bytes = fmt.block_bytes();
        let sb_per_row = k / QK_K;

        // A fixed-seed LCG fills the code planes and sub-scales. Force
        // each floating super-block scale to a small finite value: Q4_K
        // stores `(d,dmin)` at bytes 0..4, Q6_K stores `d` at 208 and
        // Q2_K `(d,dmin)` at 80..84.
        let mut blocks: Vec<u8> = {
            let mut state = 0xC0FFEEu64 ^ fmt.gguf_type() as u64;
            (0..rows * sb_per_row * block_bytes)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (state >> 33) as u8
                })
                .collect()
        };
        for sb in 0..(rows * sb_per_row) {
            let base = sb * block_bytes;
            match fmt {
                KQuantFormat::Q4K => {
                    blocks[base] = 0x00;
                    blocks[base + 1] = 0x34; // d = f16 0.25
                    blocks[base + 2] = 0x00;
                    blocks[base + 3] = 0x30; // dmin = f16 0.125
                }
                KQuantFormat::Q6K => {
                    blocks[base + 208] = 0x00;
                    blocks[base + 209] = 0x34; // d = f16 0.25
                }
                KQuantFormat::Q2K => {
                    blocks[base + 80] = 0x00;
                    blocks[base + 81] = 0x34; // d = f16 0.25
                    blocks[base + 82] = 0x00;
                    blocks[base + 83] = 0x30; // dmin = f16 0.125
                }
                KQuantFormat::IQ2XXS | KQuantFormat::IQ3S => {
                    blocks[base] = 0x00;
                    blocks[base + 1] = 0x34; // d = f16 0.25
                }
                KQuantFormat::IQ1M => {
                    // d = f16 0.25 (0x3400) spread over the top nibbles
                    // of the four scale halfwords at 48..56.
                    for i in 0..4 {
                        let at = base + 48 + 2 * i;
                        let sc = u16::from_le_bytes([blocks[at], blocks[at + 1]]) & 0x0FFF;
                        let sc = sc | (((0x3400u16 >> (4 * i)) & 0xF) << 12);
                        blocks[at..at + 2].copy_from_slice(&sc.to_le_bytes());
                    }
                }
                _ => unreachable!(),
            }
        }
        let arrays = repack_kquant(fmt, &blocks, rows, k)
            .unwrap_or_else(|err| panic!("repack {mode}: {err}"));
        let weight = MxArray::from_uint32(&arrays.weight, &[vocab, fmt.weight_cols(k) as i64])
            .expect("weight");
        let scales = match &arrays.scales {
            KQuantScales::Signed(v) => MxArray::from_int8(v, &[vocab, fmt.scales_cols(k) as i64]),
            KQuantScales::Unsigned(v) => {
                MxArray::from_uint8(v, &[vocab, fmt.scales_cols(k) as i64])
            }
        }
        .expect("scales");
        let biases = MxArray::from_float16(&arrays.biases, &[vocab, fmt.biases_cols(k) as i64])
            .expect("biases");

        let mut emb = Embedding::new(vocab as u32, hidden as u32).expect("new");
        emb.load_quantized_packed(&weight, &scales, Some(&biases), group_size, bits, mode)
            .unwrap_or_else(|err| panic!("load packed {mode}: {err}"));
        assert!(emb.is_packed_quantized());

        // Reference: dequantize the full table once in the same mode.
        let full = dequantize(&weight, &scales, Some(&biases), group_size, bits, mode)
            .unwrap_or_else(|err| panic!("dequant full {mode}: {err}"));

        // K-quant dequant is row-independent, so gather-then-dequant must
        // equal dequant-then-gather bit-for-bit.
        let idx = MxArray::from_int32(&[0, 3, 5, 1], &[4]).expect("idx");
        let got = emb
            .forward(&idx)
            .unwrap_or_else(|err| panic!("forward {mode}: {err}"));
        let got_v = to_f32_vec(&got);
        assert!(
            got_v.iter().all(|v| v.is_finite()),
            "{mode} forward produced non-finite values"
        );
        let ref_rows = full.take(&idx, 0).expect("gather ref");
        let max_err = max_abs_err(&got_v, &to_f32_vec(&ref_rows));
        assert_eq!(
            max_err, 0.0,
            "packed {mode} gather-dequant must equal dequant-then-gather: max_err={max_err}"
        );

        // Also exercise the tied-head path. The exact target is untied,
        // but this proves that keeping Q4_K packed does not strand a tied
        // checkpoint on an unsupported backend.
        let xdata: Vec<f32> = (0..(2 * hidden))
            .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
            .collect();
        let x = MxArray::from_float32(&xdata, &[2, hidden])
            .expect("x")
            .astype(DType::BFloat16)
            .expect("x bf16");
        let logits = emb
            .as_linear(&x)
            .unwrap_or_else(|err| panic!("as_linear {mode}: {err}"));
        let logits_v = to_f32_vec(&logits);
        assert_eq!(logits_v.len(), (2 * vocab) as usize, "logits shape");
        assert!(
            logits_v.iter().all(|v| v.is_finite()),
            "{mode} as_linear produced non-finite values"
        );

        // The reference side is a bf16 GEMM, so skip only on hosts whose
        // half-GEMM canary is broken. Use a relative tolerance because the
        // dense table is rounded to bf16 before the K=256 matmul.
        if !mlx_core::test_support::half_gemm_untrustworthy() {
            let full_t = full.transpose(Some(&[1, 0])).expect("transpose");
            let ref_logits = x.matmul(&full_t).expect("ref matmul");
            let ref_v = to_f32_vec(&ref_logits);
            let scale = ref_v.iter().fold(0f32, |m, v| m.max(v.abs())).max(1.0);
            let lmax = max_abs_err(&logits_v, &ref_v);
            assert!(
                lmax <= 5e-2 * scale,
                "packed {mode} as_linear must match x @ dequant(table)^T within bf16 \
                 GEMM tolerance: max_err={lmax}, ref_scale={scale}"
            );
        }
    }
}

/// PACKED affine embedding: `as_linear(x)` must match `x @ dequant(table)^T`
/// within quantized_matmul tolerance (the tied-head path).
///
/// Skips on hosts whose half-precision GEMM fails the
/// `test_support::half_gemm_untrustworthy` canary: the REFERENCE side of
/// this parity — `x @ dequant(table)^T`, a bf16 `[2,64] @ [64,8]` GEMM
/// with K=64 — is exactly the NAX unaligned-K garbage class on gen>=17
/// GPUs. Probed against a host-f64 truth built from the dequantized
/// table and bf16-rounded x: the bf16 GEMM reference errs 0.0825 (the
/// entire observed test failure of max_err=0.08248; truth max |logit| is
/// only 0.024) while `as_linear`'s quantized_matmul errs 1.6e-4. The
/// packed as_linear path under test is CORRECT here — the oracle it is
/// compared against is the broken side — so skipping is honest and the
/// tied-head guarantee is unaffected.
#[test]
fn packed_affine_as_linear_matches_dense_matmul() {
    if mlx_core::test_support::half_gemm_untrustworthy() {
        eprintln!(
            "skipping packed_affine_as_linear_matches_dense_matmul: \
             half-precision GEMM fails the K=64/N=64 canary on this host \
             (vendored-MLX NAX unaligned-K bug); the bf16 dense-matmul \
             REFERENCE side of this parity is garbage here while \
             as_linear itself matches a host-f64 truth to 1.6e-4"
        );
        return;
    }
    let vocab = 8i64;
    let hidden = 64i64;
    let n = (vocab * hidden) as usize;
    let data: Vec<f32> = (0..n).map(|i| ((i % 13) as f32 - 6.0) * 0.02).collect();
    let dense = MxArray::from_float32(&data, &[vocab, hidden])
        .expect("from_float32")
        .astype(DType::BFloat16)
        .expect("bf16");
    let (qw, qs, qb) = quantize_affine(&dense, 64, 4);

    let mut emb = Embedding::new(vocab as u32, hidden as u32).expect("new");
    emb.load_quantized_packed(&qw, &qs, Some(&qb), 64, 4, "affine")
        .expect("load packed affine");

    // x: [batch=2, hidden]
    let xdata: Vec<f32> = (0..(2 * hidden))
        .map(|i| ((i % 5) as f32 - 2.0) * 0.1)
        .collect();
    let x = MxArray::from_float32(&xdata, &[2, hidden])
        .expect("x")
        .astype(DType::BFloat16)
        .expect("x bf16");

    let got = emb.as_linear(&x).expect("as_linear"); // [2, vocab]
    assert_eq!(
        emb.packed_full_dequant_calls(),
        0,
        "packed tied-head projection must not request a full-table dequantization"
    );
    // Reference: x @ dequant(table)^T
    let full = dequantize(&qw, &qs, Some(&qb), 64, 4, "affine").expect("dequant full");
    let full_t = full.transpose(Some(&[1, 0])).expect("transpose");
    let ref_logits = x.matmul(&full_t).expect("ref matmul");

    let max_err = max_abs_err(&to_f32_vec(&got), &to_f32_vec(&ref_logits));
    // quantized_matmul vs dense-dequant matmul differ only by kernel
    // rounding; a loose ceiling still catches a wrong transpose/mode.
    assert!(
        max_err < 5e-2,
        "packed affine as_linear must match x @ dequant(table)^T: max_err={max_err}"
    );
}

/// DENSE embedding: `as_linear(x)` must EQUAL `x @ get_weight()^T` exactly
/// (same op graph). This is the tied-head equivalence the lfm2 logits path
/// relies on whenever the embedding is plain bf16.
#[test]
fn dense_as_linear_equals_get_weight_matmul() {
    let vocab = 8i64;
    let hidden = 16i64;
    let n = (vocab * hidden) as usize;
    let data: Vec<f32> = (0..n).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
    let table = MxArray::from_float32(&data, &[vocab, hidden])
        .expect("table")
        .astype(DType::BFloat16)
        .expect("bf16");

    let mut emb = Embedding::new(vocab as u32, hidden as u32).expect("new");
    emb.load_weight(&table).expect("load dense");
    assert!(!emb.is_packed_quantized());

    let xdata: Vec<f32> = (0..(3 * hidden))
        .map(|i| ((i % 4) as f32 - 1.5) * 0.2)
        .collect();
    let x = MxArray::from_float32(&xdata, &[3, hidden])
        .expect("x")
        .astype(DType::BFloat16)
        .expect("x bf16");

    let got = emb.as_linear(&x).expect("as_linear");
    // Previous tied-head computation: x @ get_weight()^T.
    let w = emb.get_weight();
    let w_t = w.transpose(Some(&[1, 0])).expect("transpose");
    let prev = x.matmul(&w_t).expect("prev matmul");

    let got_v = to_f32_vec(&got);
    let prev_v = to_f32_vec(&prev);
    assert_eq!(
        got_v, prev_v,
        "dense as_linear must EQUAL x @ get_weight()^T"
    );
}

/// Sharded gather must be BYTE-IDENTICAL to a dense `take(weight, ids, 0)`,
/// including for special bf16 bit patterns (NaN / ±0 / ±Inf) that any
/// value-domain op (e.g. a mask-multiply-sum) would perturb. Stresses shard
/// boundaries, repeats, out-of-order ids, and a short final shard.
///
/// bf16 denormals are intentionally excluded: Metal's `where_` flushes them
/// to zero (see `forward_sharded`), they don't occur in real weights, and
/// the PLE forward's `* sqrt(ple_dim)` would flush them anyway.
#[test]
fn sharded_forward_matches_dense_take_byte_identical() {
    const V: usize = 7;
    const C: usize = 3;
    // Row-major [V, C] bf16 bit patterns; rows 3 and 5 carry NaN/±Inf/-0 so
    // a bitwise mistake (e.g. mask-multiply-sum) would show up.
    let w: Vec<u16> = vec![
        0x3f00, 0x3f80, 0x4000, // row 0: 0.5, 1.0, 2.0
        0x4040, 0x40a0, 0xc080, // row 1
        0x4110, 0x4150, 0x4190, // row 2
        0x7fc0, 0x7f80, 0xff80, // row 3: NaN, +Inf, -Inf
        0x41f0, 0x4210, 0x4230, // row 4
        0x8000, 0x3e80, 0xbf80, // row 5: -0, 0.25, -1.0
        0x4310, 0x4330, 0x4350, // row 6
    ];
    let full = MxArray::from_bfloat16(&w, &[V as i64, C as i64]).expect("full");

    // Shard along axis 0 with stride 2: rows [0,1] [2,3] [4,5] [6].
    let rows_per_shard = 2usize;
    let mut shards = Vec::new();
    let mut base = 0usize;
    while base < V {
        let rows_s = (V - base).min(rows_per_shard);
        let slice = &w[base * C..(base + rows_s) * C];
        shards.push(MxArray::from_bfloat16(slice, &[rows_s as i64, C as i64]).expect("shard"));
        base += rows_s;
    }
    assert_eq!(shards.len(), 4, "expected 4 shards (last short)");

    let mut emb = Embedding::new(V as u32, C as u32).expect("emb");
    emb.set_sharded(shards, rows_per_shard as i64)
        .expect("set_sharded");

    // Cover every shard, both boundary rows of each, repeats, reverse order,
    // and the special-pattern rows 3 and 5.
    let ids_i32: Vec<i32> = vec![0, 6, 3, 5, 2, 1, 4, 6, 0, 3, 5];
    let ids = MxArray::from_int32(&ids_i32, &[ids_i32.len() as i64]).expect("ids");

    let dense = full.take(&ids, 0).expect("dense take");
    let got = emb.forward(&ids).expect("sharded forward");

    let dense_u16 = dense.to_uint16_native().expect("dense bytes");
    let got_u16 = got.to_uint16_native().expect("sharded bytes");
    assert_eq!(
        got_u16, dense_u16,
        "sharded gather must be byte-identical to dense take"
    );
}

/// `set_sharded` must reject shards that don't reconstruct the configured
/// `[num_embeddings, embedding_dim]` table — the dense `load_weight` shape
/// check is skipped on the sharded path, so a drifted checkpoint would
/// otherwise install silently and gather wrong rows.
#[test]
fn set_sharded_rejects_shape_mismatch() {
    let z = |rows: i64, cols: i64| MxArray::zeros(&[rows, cols], Some(DType::BFloat16)).expect("z");

    // Row count short of num_embeddings (2 + 2 = 4, expected 7).
    let mut emb = Embedding::new(7, 3).expect("emb");
    let err = emb.set_sharded(vec![z(2, 3), z(2, 3)], 2).unwrap_err();
    assert!(
        err.reason.contains("rows sum to 4"),
        "row-coverage mismatch must error, got: {}",
        err.reason
    );

    // Wrong column width (4 != embedding_dim 3).
    let mut emb = Embedding::new(4, 3).expect("emb");
    let err = emb.set_sharded(vec![z(2, 4), z(2, 4)], 2).unwrap_err();
    assert!(
        err.reason.contains("columns, expected 3"),
        "column mismatch must error, got: {}",
        err.reason
    );

    // Non-final shard not equal to the stride breaks the base-row math.
    let mut emb = Embedding::new(5, 3).expect("emb");
    let err = emb.set_sharded(vec![z(3, 3), z(2, 3)], 2).unwrap_err();
    assert!(
        err.reason.contains("non-final shard 0 has 3 rows"),
        "non-final stride mismatch must error, got: {}",
        err.reason
    );

    // The well-formed [2,2,1] partition of 5 rows still passes.
    let mut emb = Embedding::new(5, 3).expect("emb");
    emb.set_sharded(vec![z(2, 3), z(2, 3), z(1, 3)], 2)
        .expect("well-formed shards must install");
}

#[test]
fn resident_weight_arrays_never_dequantizes_packed_embeddings() {
    let vocab = 8i64;
    let hidden = 64i64;
    let n = (vocab * hidden) as usize;
    let data: Vec<f32> = (0..n).map(|i| ((i % 11) as f32 - 5.0) * 0.02).collect();
    let dense = MxArray::from_float32(&data, &[vocab, hidden])
        .expect("from_float32")
        .astype(DType::BFloat16)
        .expect("bf16");
    let (qw, qs, qb) = quantize_affine(&dense, 64, 4);

    let mut emb = Embedding::new(vocab as u32, hidden as u32).expect("new");
    emb.load_quantized_packed(&qw, &qs, Some(&qb), 64, 4, "affine")
        .expect("load packed affine");

    let arrays = emb.resident_weight_arrays();
    assert_eq!(
        arrays.len(),
        3,
        "packed affine returns weight+scales+biases"
    );
    assert_eq!(
        emb.packed_full_dequant_calls(),
        0,
        "resident_weight_arrays must never call get_weight() or trigger full dequant"
    );

    let mut dense_emb = Embedding::new(vocab as u32, hidden as u32).expect("new dense");
    dense_emb.load_weight(&dense).expect("load dense");
    assert_eq!(dense_emb.resident_weight_arrays().len(), 1);
}

/// PACKED symmetric Q8_0 embedding (`mode = "affine"`, `bits = 8`,
/// `group_size = 32`, `biases = None`, `scales: Float16`, XOR-0x80 packed
/// signed int8 bytes in `Uint32`, `output_dtype = BFloat16`):
/// - `forward(indices)` returns `BFloat16` matching the exact dense BF16
///   reference `((q_u8 - 128) * scale_f16) as bf16` without full dequant.
/// - `as_linear(x)` returns `BFloat16` matching `x @ ref_dense^T` across:
///   - 2D small-row `[2, 128]` (CUDA `mlx_affine_q8_few_cuda`)
///   - 2D prefill `[40, 128]` (CUDA `mlx_qwen4_q8_prefill_cuda` / Metal NAX
///     `mlx_inkling2_q8_sym_matmul_bf16`)
///   - 3D `[2, 20, 128]` (3D shape preservation & Metal NAX 2D flattening)
/// - `get_weight()` returns `BFloat16` matching the full dense reference.
#[test]
fn packed_symmetric_q8_forward_as_linear_and_get_weight_match_reference() {
    let vocab = 96i64;
    let hidden = 128i64;
    let group_size = 32usize;
    let groups_per_row = (hidden as usize) / group_size;
    let words_per_row = (hidden as usize) / 4;

    let mut rng = 0x51A7_E801_9E37_79B9u64;
    let mut next_u32 = || -> u32 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (rng >> 32) as u32
    };

    let mut scales_u16 = Vec::with_capacity((vocab as usize) * groups_per_row);
    let mut scales_f32 = Vec::with_capacity((vocab as usize) * groups_per_row);
    for g in 0..(vocab as usize * groups_per_row) {
        let u01 = (next_u32() >> 8) as f32 * (1.0 / ((1u32 << 24) as f32));
        // Include small scales (~1e-4, including f16 subnormals on row 0) where
        // intermediate FP16 dequantization would lose precision before BF16 cast.
        let raw_scale = if g == 0 {
            1.5e-5
        } else if g % 5 == 0 {
            1e-4 + u01 * 5e-4
        } else {
            0.004 + u01 * 0.016
        };
        let f16_val = half::f16::from_f32(raw_scale);
        scales_u16.push(f16_val.to_bits());
        scales_f32.push(f16_val.to_f32());
    }

    let mut packed_w = Vec::with_capacity((vocab as usize) * words_per_row);
    let mut ref_dense_f32 = Vec::with_capacity((vocab * hidden) as usize);
    for r in 0..(vocab as usize) {
        for w in 0..words_per_row {
            let raw_bytes = next_u32().to_le_bytes();
            let mut packed_bytes = [0u8; 4];
            for (lane, (&raw_b, dst)) in raw_bytes.iter().zip(packed_bytes.iter_mut()).enumerate() {
                let q_i8 = raw_b as i8;
                let q_u8 = (q_i8 as u8) ^ 0x80;
                *dst = q_u8;
                let col = w * 4 + lane;
                let scale = scales_f32[r * groups_per_row + col / group_size];
                ref_dense_f32.push((i32::from(q_u8) - 128) as f32 * scale);
            }
            packed_w.push(u32::from_le_bytes(packed_bytes));
        }
    }

    let weight = MxArray::from_uint32(&packed_w, &[vocab, words_per_row as i64]).expect("weight");
    let scales =
        MxArray::from_float16(&scales_u16, &[vocab, groups_per_row as i64]).expect("scales");
    let ref_dense = MxArray::from_float32(&ref_dense_f32, &[vocab, hidden])
        .expect("ref_dense f32")
        .astype(DType::BFloat16)
        .expect("ref_dense bf16");

    let mut emb = Embedding::new(vocab as u32, hidden as u32).expect("new");
    emb.load_quantized_packed(&weight, &scales, None, 32, 8, "affine")
        .expect("load packed sym q8");
    emb.set_packed_output_dtype(DType::BFloat16);
    assert!(emb.is_packed_quantized());

    // 1. forward(&indices): gather-then-dequant must return BF16 and match dense lookup.
    let idx = MxArray::from_int32(&[0, 17, 45, 95, 3, 64], &[6]).expect("idx");
    let got_fwd = emb.forward(&idx).expect("forward");
    assert_eq!(
        got_fwd.dtype().expect("forward dtype"),
        DType::BFloat16,
        "symmetric Q8_0 forward must output BFloat16"
    );
    assert_eq!(
        got_fwd.shape().expect("forward shape").as_ref(),
        &[6, hidden]
    );
    assert_eq!(
        emb.packed_full_dequant_calls(),
        0,
        "packed forward must not trigger full-table dequantization"
    );
    let ref_rows = ref_dense.take(&idx, 0).expect("ref take");
    let got_fwd_v = to_f32_vec(&got_fwd);
    let ref_rows_v = to_f32_vec(&ref_rows);
    assert!(
        got_fwd_v.iter().all(|v| v.is_finite()),
        "symmetric Q8_0 forward produced non-finite values"
    );
    let got_fwd_bits: Vec<u32> = got_fwd_v.iter().map(|v| v.to_bits()).collect();
    let ref_rows_bits: Vec<u32> = ref_rows_v.iter().map(|v| v.to_bits()).collect();
    assert_eq!(
        got_fwd_bits, ref_rows_bits,
        "symmetric Q8_0 forward must be bit-exact with FP32 (q_u8 - 128) * scale -> BF16"
    );

    // 2. as_linear(&x): verify 2D small-row, 2D prefill, and 3D prefill against x @ ref_dense^T.
    // Compute the reference matmul in FP32 so parity runs cleanly even on hosts where
    // half-precision GEMM fails the K=128 NAX canary.
    let ref_dense_t_f32 = ref_dense
        .astype(DType::Float32)
        .expect("ref_dense f32")
        .transpose(Some(&[1, 0]))
        .expect("ref_dense transpose");
    for (label, x_shape, out_shape) in [
        ("2d_small_row", &[2i64, hidden][..], &[2i64, vocab][..]),
        ("2d_prefill", &[40i64, hidden][..], &[40i64, vocab][..]),
        (
            "3d_prefill",
            &[2i64, 20, hidden][..],
            &[2i64, 20, vocab][..],
        ),
    ] {
        let x_elems = x_shape.iter().copied().product::<i64>() as usize;
        let x_data: Vec<f32> = (0..x_elems)
            .map(|_| {
                let u01 = (next_u32() >> 8) as f32 * (1.0 / ((1u32 << 24) as f32));
                u01 * 0.5 - 0.2 // non-zero mean to catch a missing -128 offset
            })
            .collect();
        let x = MxArray::from_float32(&x_data, x_shape)
            .expect("x f32")
            .astype(DType::BFloat16)
            .expect("x bf16");

        let got = emb
            .as_linear(&x)
            .unwrap_or_else(|err| panic!("as_linear {label}: {err}"));
        assert_eq!(
            got.dtype().expect("as_linear dtype"),
            DType::BFloat16,
            "symmetric Q8_0 as_linear {label} must output BFloat16"
        );
        assert_eq!(
            got.shape().expect("as_linear shape").as_ref(),
            out_shape,
            "symmetric Q8_0 as_linear {label} shape mismatch"
        );
        assert_eq!(
            emb.packed_full_dequant_calls(),
            0,
            "packed as_linear {label} must not trigger full-table dequantization"
        );

        let ref_logits = x
            .astype(DType::Float32)
            .expect("x f32")
            .matmul(&ref_dense_t_f32)
            .expect("ref matmul");
        let got_v = to_f32_vec(&got);
        let ref_v = to_f32_vec(&ref_logits);
        assert!(
            got_v.iter().all(|v| v.is_finite()),
            "symmetric Q8_0 as_linear {label} produced non-finite values"
        );
        let scale = mlx_core::test_support::max_abs(&ref_v).max(1.0);
        let lmax = max_abs_err(&got_v, &ref_v);
        assert!(
            lmax <= 5e-2 * scale,
            "symmetric Q8_0 as_linear {label} mismatch: max_err={lmax}, ref_scale={scale}"
        );
    }

    // 3. get_weight(): on-demand full dequant must return BF16 and match dense reference.
    let got_w = emb.get_weight();
    assert_eq!(
        emb.packed_full_dequant_calls(),
        1,
        "get_weight() must record one on-demand full dequant call"
    );
    assert_eq!(
        got_w.dtype().expect("get_weight dtype"),
        DType::BFloat16,
        "symmetric Q8_0 get_weight() must output BFloat16"
    );
    assert_eq!(
        got_w.shape().expect("get_weight shape").as_ref(),
        &[vocab, hidden],
        "symmetric Q8_0 get_weight() shape mismatch"
    );
    let got_w_v = to_f32_vec(&got_w);
    let ref_w_v = to_f32_vec(&ref_dense);
    assert!(
        got_w_v.iter().all(|v| v.is_finite()),
        "symmetric Q8_0 get_weight() produced non-finite values"
    );
    let got_w_bits: Vec<u32> = got_w_v.iter().map(|v| v.to_bits()).collect();
    let ref_w_bits: Vec<u32> = ref_w_v.iter().map(|v| v.to_bits()).collect();
    assert_eq!(
        got_w_bits, ref_w_bits,
        "symmetric Q8_0 get_weight() must be bit-exact with FP32 (q_u8 - 128) * scale -> BF16"
    );

    // 4. Large-scale FP16 fallback regression: scale=1024.0 overflows `-128 * scale`
    //    in FP16 (-131072 -> -inf), so the affine fallback must promote scales &
    //    derived bias to FP32 and stay finite (q_u8=129 => weight +1024.0).
    let big_w = MxArray::from_uint32(&[0x8181_8181u32; 8], &[1, 8]).expect("big_w");
    let big_s =
        MxArray::from_float16(&[half::f16::from_f32(1024.0).to_bits()], &[1, 1]).expect("big_s");
    let mut big_emb = Embedding::new(1, 32).expect("big_emb");
    big_emb
        .load_quantized_packed(&big_w, &big_s, None, 32, 8, "affine")
        .expect("load big sym q8");
    let mut x_one = vec![0.0f32; 32];
    x_one[0] = 1.0;
    let x_f32 = MxArray::from_float32(&x_one, &[1, 32]).expect("x_f32");
    let big_out = big_emb.as_linear(&x_f32).expect("big as_linear fallback");
    let big_val = to_f32_vec(&big_out)[0];
    assert!(
        big_val.is_finite() && (big_val - 1024.0).abs() < 1e-2,
        "large-scale symmetric Q8 fallback must stay finite (expected 1024.0, got {big_val})"
    );
}
