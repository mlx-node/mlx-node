use super::tests::{Rng, bf16_array, f32_to_bf16_bits};
use mlx_core::accelerator::{ActiveBackend, active_backend};
use mlx_core::array::{DType, MxArray};
use mlx_core::kernels::qwen4::metal::test_hooks::sparse_qsa_qkv_prep_store_indexed;
use mlx_core::kernels::qwen4::metal::*;

fn metal_available() -> bool {
    active_backend() == ActiveBackend::MetalGpu
}

fn assert_bf16_bit_exact(label: &str, got: &MxArray, want: &MxArray) {
    assert_eq!(
        got.shape().unwrap().as_ref(),
        want.shape().unwrap().as_ref(),
        "{label}: shape mismatch"
    );
    got.eval();
    want.eval();
    let got_bits = got.to_uint16_native().unwrap();
    let want_bits = want.to_uint16_native().unwrap();
    assert!(!got_bits.is_empty(), "{label}: empty output");
    assert!(
        got_bits.iter().any(|&b| (b & 0x7fff) != 0),
        "{label}: output is all zero"
    );
    for (idx, &b) in got_bits.iter().enumerate() {
        assert_ne!(
            b & 0x7f80,
            0x7f80,
            "{label}: non-finite bf16 bit pattern 0x{b:04x} at index {idx}"
        );
    }
    if got_bits != want_bits {
        let first = got_bits
            .iter()
            .zip(want_bits.iter())
            .position(|(a, b)| a != b)
            .unwrap();
        let mismatches = got_bits
            .iter()
            .zip(want_bits.iter())
            .filter(|(a, b)| a != b)
            .count();
        panic!(
            "{label}: BF16 bit mismatch ({mismatches}/{} elems); first at {first}: got=0x{:04x} want=0x{:04x}",
            got_bits.len(),
            got_bits[first],
            want_bits[first]
        );
    }
}

/// Build a deterministic non-identity permuted page table (`table[i] != i` for all `i`)
/// picking `logical_pages` distinct physical pages from `0..pool_blocks`.
fn make_permuted_block_table(rng: &mut Rng, logical_pages: usize, pool_blocks: usize) -> Vec<i32> {
    assert!(pool_blocks >= logical_pages && pool_blocks >= 2);
    let mut perm: Vec<i32> = (0..pool_blocks as i32).collect();
    for i in (1..pool_blocks).rev() {
        let j = (rng.next_u32() as usize) % (i + 1);
        perm.swap(i, j);
    }
    // Guarantee non-identity at every mapped index so any page_idx bug hits wrong data.
    for i in 0..logical_pages {
        if perm[i] == i as i32 {
            let swap_idx = (i + 1) % pool_blocks;
            perm.swap(i, swap_idx);
        }
    }
    perm.truncate(logical_pages);
    assert!(
        perm.iter().enumerate().any(|(i, &p)| p != i as i32),
        "block table must be non-identity"
    );
    perm
}

struct PagedPool {
    k_pool: MxArray,
    v_pool: MxArray,
    k_scales: Option<MxArray>,
    v_scales: Option<MxArray>,
}

/// Allocate a fresh contiguous paged KV pool initialized with finite non-zero poison values
/// so any mis-indexed page or offset read immediately diverges.
fn alloc_poisoned_pool(
    pool_blocks: usize,
    kv_heads: usize,
    page_size: usize,
    head_dim: usize,
    is_int8: bool,
) -> PagedPool {
    let pool_shape = [
        pool_blocks as i64,
        kv_heads as i64,
        page_size as i64,
        head_dim as i64,
    ];
    let elems = pool_blocks * kv_heads * page_size * head_dim;
    if is_int8 {
        let scale_shape = [pool_blocks as i64, kv_heads as i64, page_size as i64];
        let scale_elems = pool_blocks * kv_heads * page_size;
        PagedPool {
            k_pool: MxArray::from_int8(&vec![41i8; elems], &pool_shape).unwrap(),
            v_pool: MxArray::from_int8(&vec![-37i8; elems], &pool_shape).unwrap(),
            k_scales: Some(
                MxArray::from_float32(&vec![0.25f32; scale_elems], &scale_shape).unwrap(),
            ),
            v_scales: Some(
                MxArray::from_float32(&vec![0.3125f32; scale_elems], &scale_shape).unwrap(),
            ),
        }
    } else {
        let k_poison = f32_to_bf16_bits(0.75);
        let v_poison = f32_to_bf16_bits(-0.625);
        PagedPool {
            k_pool: MxArray::from_bfloat16(&vec![k_poison; elems], &pool_shape).unwrap(),
            v_pool: MxArray::from_bfloat16(&vec![v_poison; elems], &pool_shape).unwrap(),
            k_scales: None,
            v_scales: None,
        }
    }
}

fn make_cos_sin(base: usize, rows: usize, rope_dims: usize, theta: f64) -> (MxArray, MxArray) {
    let half = rope_dims / 2;
    let mut cos_vals = Vec::with_capacity(rows * half);
    let mut sin_vals = Vec::with_capacity(rows * half);
    for t in 0..rows {
        let pos = (base + t) as f64;
        for j in 0..half {
            let inv_freq = theta.powf(-(2.0 * j as f64) / (rope_dims as f64));
            let angle = (pos * inv_freq) as f32;
            cos_vals.push(angle.cos());
            sin_vals.push(angle.sin());
        }
    }
    let shape = [rows as i64, half as i64];
    (bf16_array(&cos_vals, &shape), bf16_array(&sin_vals, &shape))
}

fn make_qkv_inputs(
    rng: &mut Rng,
    rows: usize,
    num_q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> (MxArray, MxArray, MxArray) {
    let qg_vals: Vec<f32> = (0..rows * num_q_heads * 2 * head_dim)
        .map(|_| rng.uniform(-1.25, 1.25))
        .collect();
    let k_vals: Vec<f32> = (0..rows * kv_heads * head_dim)
        .map(|_| rng.uniform(-1.25, 1.25))
        .collect();
    let v_vals: Vec<f32> = (0..rows * kv_heads * head_dim)
        .map(|_| rng.uniform(-1.25, 1.25))
        .collect();
    (
        bf16_array(
            &qg_vals,
            &[1, rows as i64, (num_q_heads * 2 * head_dim) as i64],
        ),
        bf16_array(&k_vals, &[1, rows as i64, (kv_heads * head_dim) as i64]),
        bf16_array(&v_vals, &[1, rows as i64, (kv_heads * head_dim) as i64]),
    )
}

/// Build realistic per-row sorted ascending `selected` `[rows, topk]` and `query_ends` `[rows]`
/// covering both prefix and chunk blocks across multiple 4-token and 32-token page boundaries.
fn make_sparse_selection(
    rng: &mut Rng,
    base: usize,
    rows: usize,
    ratio: usize,
    topk: usize,
) -> (MxArray, MxArray) {
    let mut selected = vec![-1i32; rows * topk];
    let mut query_ends = vec![0i32; rows];
    for r in 0..rows {
        let qe = base + r + 1;
        query_ends[r] = qe as i32;
        let num_complete = qe / ratio;
        if num_complete == 0 {
            continue;
        }
        let mut picks: Vec<i32> = Vec::with_capacity(topk);
        picks.push(0);
        picks.push((num_complete - 1) as i32);
        if num_complete > 2 {
            picks.push((num_complete / 2) as i32);
        }
        while picks.len() < topk.min(num_complete) {
            let candidate = (rng.next_u32() as usize % num_complete) as i32;
            if !picks.contains(&candidate) {
                picks.push(candidate);
            }
        }
        picks.sort_unstable();
        picks.dedup();
        for (j, &blk) in picks.iter().take(topk).enumerate() {
            selected[r * topk + j] = blk;
        }
    }
    (
        MxArray::from_int32(&selected, &[rows as i64, topk as i64]).unwrap(),
        MxArray::from_int32(&query_ends, &[rows as i64]).unwrap(),
    )
}

#[test]
fn sparse_qsa_page_size_4_matches_page_size_32_bit_exact() {
    if !metal_available() {
        return;
    }
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 256;
    const ROPE_DIMS: usize = 64;
    const RATIO: usize = 4;
    const EPS: f32 = 1e-6;
    const ROPE_THETA: f32 = 1_000_000.0;
    const SCALE: f32 = 0.0625; // 1 / sqrt(256)
    const ROWS: usize = 64;
    const DECODE_ROWS: usize = 6;
    const TOPK: usize = 8;

    let mut rng = Rng::new(0x05A4_0032);
    let dummy_scale = MxArray::from_float32(&[1.0f32], &[1]).unwrap();

    for &num_q_heads in &[16usize, 24] {
        let group = num_q_heads / KV_HEADS;
        for &is_int8 in &[true, false] {
            assert!(
                sparse_qsa_prefill_supported(num_q_heads as i32, is_int8),
                "sparse_qsa_prefill_supported({num_q_heads}, {is_int8}) must be true on Metal"
            );
            let qnw_vals: Vec<f32> = (0..HEAD_DIM).map(|_| rng.uniform(0.5, 1.5)).collect();
            let knw_vals: Vec<f32> = (0..HEAD_DIM).map(|_| rng.uniform(0.5, 1.5)).collect();
            let q_norm_w = MxArray::from_float32(&qnw_vals, &[HEAD_DIM as i64]).unwrap();
            let k_norm_w = MxArray::from_float32(&knw_vals, &[HEAD_DIM as i64]).unwrap();

            for &base in &[0usize, 37] {
                let weight_offset = if base == 0 { 0.0f32 } else { 1.0f32 };
                let tag = format!("H={num_q_heads} int8={is_int8} base={base}");
                let total_with_decode = base + ROWS + DECODE_ROWS;

                // Size both page tables to the exact same token capacity (`pages_32 * 32 == pages_4 * 4`)
                // so `paged_qsa_attention_batch` chooses identical `k_splits` for both page sizes.
                let pages_32 = total_with_decode.div_ceil(32);
                let pages_4 = pages_32 * 8;
                let pool_blocks_32 = pages_32 + 3;
                let pool_blocks_4 = pages_4 + 9;

                let bt_32_vec = make_permuted_block_table(&mut rng, pages_32, pool_blocks_32);
                let bt_4_vec = make_permuted_block_table(&mut rng, pages_4, pool_blocks_4);
                let bt_32 = MxArray::from_int32(&bt_32_vec, &[pages_32 as i64]).unwrap();
                let bt_4 = MxArray::from_int32(&bt_4_vec, &[pages_4 as i64]).unwrap();

                let mut pool_32 =
                    alloc_poisoned_pool(pool_blocks_32, KV_HEADS, 32, HEAD_DIM, is_int8);
                let mut pool_4 = alloc_poisoned_pool(pool_blocks_4, KV_HEADS, 4, HEAD_DIM, is_int8);

                // Populate prefix `[0..base)` first when `base > 0`, crossing page & block boundaries.
                if base > 0 {
                    let (qg_pre, k_pre, v_pre) =
                        make_qkv_inputs(&mut rng, base, num_q_heads, KV_HEADS, HEAD_DIM);
                    let (cos_pre, sin_pre) = make_cos_sin(0, base, ROPE_DIMS, ROPE_THETA as f64);

                    let p32 = sparse_qsa_qkv_prep_store(
                        &qg_pre,
                        &k_pre,
                        &v_pre,
                        &q_norm_w,
                        &k_norm_w,
                        &cos_pre,
                        &sin_pre,
                        &bt_32,
                        &pool_32.k_pool,
                        &pool_32.v_pool,
                        pool_32.k_scales.as_ref(),
                        pool_32.v_scales.as_ref(),
                        0,
                        32,
                        ROPE_DIMS,
                        EPS,
                        weight_offset,
                    )
                    .unwrap()
                    .expect("prefix prep_store page_size=32");
                    let p4 = sparse_qsa_qkv_prep_store(
                        &qg_pre,
                        &k_pre,
                        &v_pre,
                        &q_norm_w,
                        &k_norm_w,
                        &cos_pre,
                        &sin_pre,
                        &bt_4,
                        &pool_4.k_pool,
                        &pool_4.v_pool,
                        pool_4.k_scales.as_ref(),
                        pool_4.v_scales.as_ref(),
                        0,
                        4,
                        ROPE_DIMS,
                        EPS,
                        weight_offset,
                    )
                    .unwrap()
                    .expect("prefix prep_store page_size=4");

                    assert_bf16_bit_exact(
                        &format!("{tag} prefix q_staged"),
                        &p4.q_staged,
                        &p32.q_staged,
                    );
                    pool_32 = PagedPool {
                        k_pool: p32.k_pool,
                        v_pool: p32.v_pool,
                        k_scales: p32.k_scales,
                        v_scales: p32.v_scales,
                    };
                    pool_4 = PagedPool {
                        k_pool: p4.k_pool,
                        v_pool: p4.v_pool,
                        k_scales: p4.k_scales,
                        v_scales: p4.v_scales,
                    };
                }

                // Main prefill chunk `[base .. base + ROWS)`.
                let (qg, k_in, v_in) =
                    make_qkv_inputs(&mut rng, ROWS, num_q_heads, KV_HEADS, HEAD_DIM);
                let (cos_tbl, sin_tbl) = make_cos_sin(base, ROWS, ROPE_DIMS, ROPE_THETA as f64);

                let prep_32 = sparse_qsa_qkv_prep_store(
                    &qg,
                    &k_in,
                    &v_in,
                    &q_norm_w,
                    &k_norm_w,
                    &cos_tbl,
                    &sin_tbl,
                    &bt_32,
                    &pool_32.k_pool,
                    &pool_32.v_pool,
                    pool_32.k_scales.as_ref(),
                    pool_32.v_scales.as_ref(),
                    base,
                    32,
                    ROPE_DIMS,
                    EPS,
                    weight_offset,
                )
                .unwrap()
                .expect("chunk prep_store page_size=32");
                let prep_4 = sparse_qsa_qkv_prep_store(
                    &qg,
                    &k_in,
                    &v_in,
                    &q_norm_w,
                    &k_norm_w,
                    &cos_tbl,
                    &sin_tbl,
                    &bt_4,
                    &pool_4.k_pool,
                    &pool_4.v_pool,
                    pool_4.k_scales.as_ref(),
                    pool_4.v_scales.as_ref(),
                    base,
                    4,
                    ROPE_DIMS,
                    EPS,
                    weight_offset,
                )
                .unwrap()
                .expect("chunk prep_store page_size=4");

                assert_bf16_bit_exact(
                    &format!("{tag} chunk q_staged"),
                    &prep_4.q_staged,
                    &prep_32.q_staged,
                );

                let (sel, qe) = make_sparse_selection(&mut rng, base, ROWS, RATIO, TOPK);

                // 1. Dense ungated
                let dense_ug_32 = sparse_qsa_prefill(
                    &prep_32.q_staged,
                    &prep_32.k_pool,
                    &prep_32.v_pool,
                    prep_32.k_scales.as_ref(),
                    prep_32.v_scales.as_ref(),
                    &bt_32,
                    None,
                    None,
                    None,
                    base,
                    ROWS,
                    32,
                    RATIO,
                    SCALE,
                )
                .unwrap()
                .expect("dense ungated page_size=32");
                let dense_ug_4 = sparse_qsa_prefill(
                    &prep_4.q_staged,
                    &prep_4.k_pool,
                    &prep_4.v_pool,
                    prep_4.k_scales.as_ref(),
                    prep_4.v_scales.as_ref(),
                    &bt_4,
                    None,
                    None,
                    None,
                    base,
                    ROWS,
                    4,
                    RATIO,
                    SCALE,
                )
                .unwrap()
                .expect("dense ungated page_size=4");
                assert_bf16_bit_exact(
                    &format!("{tag} prefill dense ungated"),
                    &dense_ug_4,
                    &dense_ug_32,
                );

                // 2. Dense gated
                let dense_g_32 = sparse_qsa_prefill(
                    &prep_32.q_staged,
                    &prep_32.k_pool,
                    &prep_32.v_pool,
                    prep_32.k_scales.as_ref(),
                    prep_32.v_scales.as_ref(),
                    &bt_32,
                    None,
                    None,
                    Some(&qg),
                    base,
                    ROWS,
                    32,
                    RATIO,
                    SCALE,
                )
                .unwrap()
                .expect("dense gated page_size=32");
                let dense_g_4 = sparse_qsa_prefill(
                    &prep_4.q_staged,
                    &prep_4.k_pool,
                    &prep_4.v_pool,
                    prep_4.k_scales.as_ref(),
                    prep_4.v_scales.as_ref(),
                    &bt_4,
                    None,
                    None,
                    Some(&qg),
                    base,
                    ROWS,
                    4,
                    RATIO,
                    SCALE,
                )
                .unwrap()
                .expect("dense gated page_size=4");
                assert_bf16_bit_exact(
                    &format!("{tag} prefill dense gated"),
                    &dense_g_4,
                    &dense_g_32,
                );

                // 3. Sparse ungated
                let sparse_ug_32 = sparse_qsa_prefill(
                    &prep_32.q_staged,
                    &prep_32.k_pool,
                    &prep_32.v_pool,
                    prep_32.k_scales.as_ref(),
                    prep_32.v_scales.as_ref(),
                    &bt_32,
                    Some(&sel),
                    Some(&qe),
                    None,
                    base,
                    ROWS,
                    32,
                    RATIO,
                    SCALE,
                )
                .unwrap()
                .expect("sparse ungated page_size=32");
                let sparse_ug_4 = sparse_qsa_prefill(
                    &prep_4.q_staged,
                    &prep_4.k_pool,
                    &prep_4.v_pool,
                    prep_4.k_scales.as_ref(),
                    prep_4.v_scales.as_ref(),
                    &bt_4,
                    Some(&sel),
                    Some(&qe),
                    None,
                    base,
                    ROWS,
                    4,
                    RATIO,
                    SCALE,
                )
                .unwrap()
                .expect("sparse ungated page_size=4");
                assert_bf16_bit_exact(
                    &format!("{tag} prefill sparse ungated"),
                    &sparse_ug_4,
                    &sparse_ug_32,
                );

                // 4. Sparse gated
                let sparse_g_32 = sparse_qsa_prefill(
                    &prep_32.q_staged,
                    &prep_32.k_pool,
                    &prep_32.v_pool,
                    prep_32.k_scales.as_ref(),
                    prep_32.v_scales.as_ref(),
                    &bt_32,
                    Some(&sel),
                    Some(&qe),
                    Some(&qg),
                    base,
                    ROWS,
                    32,
                    RATIO,
                    SCALE,
                )
                .unwrap()
                .expect("sparse gated page_size=32");
                let sparse_g_4 = sparse_qsa_prefill(
                    &prep_4.q_staged,
                    &prep_4.k_pool,
                    &prep_4.v_pool,
                    prep_4.k_scales.as_ref(),
                    prep_4.v_scales.as_ref(),
                    &bt_4,
                    Some(&sel),
                    Some(&qe),
                    Some(&qg),
                    base,
                    ROWS,
                    4,
                    RATIO,
                    SCALE,
                )
                .unwrap()
                .expect("sparse gated page_size=4");
                assert_bf16_bit_exact(
                    &format!("{tag} prefill sparse gated"),
                    &sparse_g_4,
                    &sparse_g_32,
                );

                // 5. Query-row sub-tiling slice of `q_staged` (non-contiguous axis-1 slice
                //    with non-multiple-of-8 active `sub_rows = 21` and padded slice `24`).
                let sub_start: usize = 16;
                let sub_rows: usize = 21;
                let sub_stride: usize = sub_rows.div_ceil(8) * 8; // 24
                let q_sub_32 = prep_32
                    .q_staged
                    .slice(
                        &[0, sub_start as i64, 0, 0],
                        &[
                            2,
                            (sub_start + sub_stride) as i64,
                            group as i64,
                            HEAD_DIM as i64,
                        ],
                    )
                    .unwrap();
                let q_sub_4 = prep_4
                    .q_staged
                    .slice(
                        &[0, sub_start as i64, 0, 0],
                        &[
                            2,
                            (sub_start + sub_stride) as i64,
                            group as i64,
                            HEAD_DIM as i64,
                        ],
                    )
                    .unwrap();
                let qg_sub = qg
                    .slice(
                        &[0, sub_start as i64, 0],
                        &[1, (sub_start + sub_rows) as i64, (num_q_heads * 512) as i64],
                    )
                    .unwrap();
                let sel_sub = sel
                    .slice(
                        &[sub_start as i64, 0],
                        &[(sub_start + sub_rows) as i64, TOPK as i64],
                    )
                    .unwrap();
                let qe_sub = qe
                    .slice(&[sub_start as i64], &[(sub_start + sub_rows) as i64])
                    .unwrap();

                let sub_dense_32 = sparse_qsa_prefill(
                    &q_sub_32,
                    &prep_32.k_pool,
                    &prep_32.v_pool,
                    prep_32.k_scales.as_ref(),
                    prep_32.v_scales.as_ref(),
                    &bt_32,
                    None,
                    None,
                    Some(&qg_sub),
                    base + sub_start,
                    sub_rows,
                    32,
                    RATIO,
                    SCALE,
                )
                .unwrap()
                .expect("sub-tile dense gated page_size=32");
                let sub_dense_4 = sparse_qsa_prefill(
                    &q_sub_4,
                    &prep_4.k_pool,
                    &prep_4.v_pool,
                    prep_4.k_scales.as_ref(),
                    prep_4.v_scales.as_ref(),
                    &bt_4,
                    None,
                    None,
                    Some(&qg_sub),
                    base + sub_start,
                    sub_rows,
                    4,
                    RATIO,
                    SCALE,
                )
                .unwrap()
                .expect("sub-tile dense gated page_size=4");
                assert_bf16_bit_exact(
                    &format!("{tag} sub-tile dense gated"),
                    &sub_dense_4,
                    &sub_dense_32,
                );

                let sub_sparse_32 = sparse_qsa_prefill(
                    &q_sub_32,
                    &prep_32.k_pool,
                    &prep_32.v_pool,
                    prep_32.k_scales.as_ref(),
                    prep_32.v_scales.as_ref(),
                    &bt_32,
                    Some(&sel_sub),
                    Some(&qe_sub),
                    Some(&qg_sub),
                    base + sub_start,
                    sub_rows,
                    32,
                    RATIO,
                    SCALE,
                )
                .unwrap()
                .expect("sub-tile sparse gated page_size=32");
                let sub_sparse_4 = sparse_qsa_prefill(
                    &q_sub_4,
                    &prep_4.k_pool,
                    &prep_4.v_pool,
                    prep_4.k_scales.as_ref(),
                    prep_4.v_scales.as_ref(),
                    &bt_4,
                    Some(&sel_sub),
                    Some(&qe_sub),
                    Some(&qg_sub),
                    base + sub_start,
                    sub_rows,
                    4,
                    RATIO,
                    SCALE,
                )
                .unwrap()
                .expect("sub-tile sparse gated page_size=4");
                assert_bf16_bit_exact(
                    &format!("{tag} sub-tile sparse gated"),
                    &sub_sparse_4,
                    &sub_sparse_32,
                );

                // 6. Decode/verify path: `sparse_qsa_qkv_prep_store_indexed` +
                //    `paged_qsa_attention_batch` + `paged_qsa_attention_gated_batch`
                let dec_base = base + ROWS;
                let (qg_dec, k_dec, v_dec) =
                    make_qkv_inputs(&mut rng, DECODE_ROWS, num_q_heads, KV_HEADS, HEAD_DIM);
                let positions_vec: Vec<i32> =
                    (0..DECODE_ROWS).map(|t| (dec_base + t) as i32).collect();
                let positions = MxArray::from_int32(&positions_vec, &[DECODE_ROWS as i64]).unwrap();
                let (cos_dec, sin_dec) =
                    make_cos_sin(dec_base, DECODE_ROWS, ROPE_DIMS, ROPE_THETA as f64);
                let use_cos_sin = base == 0;

                let slots_32_vec: Vec<i32> = positions_vec
                    .iter()
                    .map(|&pos| {
                        let p = pos as usize;
                        bt_32_vec[p / 32] * 32 + (p % 32) as i32
                    })
                    .collect();
                let slots_4_vec: Vec<i32> = positions_vec
                    .iter()
                    .map(|&pos| {
                        let p = pos as usize;
                        bt_4_vec[p / 4] * 4 + (p % 4) as i32
                    })
                    .collect();
                let slots_32 = MxArray::from_int32(&slots_32_vec, &[DECODE_ROWS as i64]).unwrap();
                let slots_4 = MxArray::from_int32(&slots_4_vec, &[DECODE_ROWS as i64]).unwrap();

                let idx_32 = sparse_qsa_qkv_prep_store_indexed(
                    &qg_dec,
                    &k_dec,
                    &v_dec,
                    &q_norm_w,
                    &k_norm_w,
                    (!use_cos_sin).then_some(&positions),
                    use_cos_sin.then_some(&cos_dec),
                    use_cos_sin.then_some(&sin_dec),
                    &slots_32,
                    &prep_32.k_pool,
                    &prep_32.v_pool,
                    prep_32.k_scales.as_ref(),
                    prep_32.v_scales.as_ref(),
                    32,
                    ROPE_DIMS,
                    ROPE_THETA,
                    EPS,
                    weight_offset,
                )
                .unwrap()
                .expect("indexed prep_store page_size=32");
                let idx_4 = sparse_qsa_qkv_prep_store_indexed(
                    &qg_dec,
                    &k_dec,
                    &v_dec,
                    &q_norm_w,
                    &k_norm_w,
                    (!use_cos_sin).then_some(&positions),
                    use_cos_sin.then_some(&cos_dec),
                    use_cos_sin.then_some(&sin_dec),
                    &slots_4,
                    &prep_4.k_pool,
                    &prep_4.v_pool,
                    prep_4.k_scales.as_ref(),
                    prep_4.v_scales.as_ref(),
                    4,
                    ROPE_DIMS,
                    ROPE_THETA,
                    EPS,
                    weight_offset,
                )
                .unwrap()
                .expect("indexed prep_store page_size=4");

                assert_bf16_bit_exact(
                    &format!("{tag} indexed prep q_out"),
                    &idx_4.q_staged,
                    &idx_32.q_staged,
                );

                let bt_32_2d = MxArray::from_int32(&bt_32_vec, &[1, pages_32 as i64]).unwrap();
                let bt_4_2d = MxArray::from_int32(&bt_4_vec, &[1, pages_4 as i64]).unwrap();
                let row_to_lane =
                    MxArray::from_int32(&[0i32; DECODE_ROWS], &[DECODE_ROWS as i64]).unwrap();
                let dense_mode =
                    MxArray::from_int32(&[1, 0, 1, 0, 1, 0], &[DECODE_ROWS as i64]).unwrap();
                let (sel_dec, qe_dec) =
                    make_sparse_selection(&mut rng, dec_base, DECODE_ROWS, RATIO, TOPK);

                let ks_32_ref = idx_32.k_scales.as_ref().unwrap_or(&dummy_scale);
                let vs_32_ref = idx_32.v_scales.as_ref().unwrap_or(&dummy_scale);
                let ks_4_ref = idx_4.k_scales.as_ref().unwrap_or(&dummy_scale);
                let vs_4_ref = idx_4.v_scales.as_ref().unwrap_or(&dummy_scale);

                let batch_32 = paged_qsa_attention_batch(
                    &idx_32.q_staged,
                    &idx_32.k_pool,
                    &idx_32.v_pool,
                    ks_32_ref,
                    vs_32_ref,
                    &bt_32_2d,
                    &row_to_lane,
                    &qe_dec,
                    &sel_dec,
                    &dense_mode,
                    SCALE,
                    32,
                    RATIO,
                )
                .unwrap()
                .expect("paged_qsa_attention_batch page_size=32");
                let batch_4 = paged_qsa_attention_batch(
                    &idx_4.q_staged,
                    &idx_4.k_pool,
                    &idx_4.v_pool,
                    ks_4_ref,
                    vs_4_ref,
                    &bt_4_2d,
                    &row_to_lane,
                    &qe_dec,
                    &sel_dec,
                    &dense_mode,
                    SCALE,
                    4,
                    RATIO,
                )
                .unwrap()
                .expect("paged_qsa_attention_batch page_size=4");
                assert_bf16_bit_exact(
                    &format!("{tag} paged_qsa_attention_batch"),
                    &batch_4,
                    &batch_32,
                );

                let gated_32 = paged_qsa_attention_gated_batch(
                    &idx_32.q_staged,
                    &idx_32.k_pool,
                    &idx_32.v_pool,
                    ks_32_ref,
                    vs_32_ref,
                    &bt_32_2d,
                    &row_to_lane,
                    &qe_dec,
                    &sel_dec,
                    &dense_mode,
                    SCALE,
                    32,
                    RATIO,
                    &qg_dec,
                    PAGED_QSA_GATE_INTERLEAVED_QG,
                )
                .unwrap()
                .expect("paged_qsa_attention_gated_batch page_size=32");
                let gated_4 = paged_qsa_attention_gated_batch(
                    &idx_4.q_staged,
                    &idx_4.k_pool,
                    &idx_4.v_pool,
                    ks_4_ref,
                    vs_4_ref,
                    &bt_4_2d,
                    &row_to_lane,
                    &qe_dec,
                    &sel_dec,
                    &dense_mode,
                    SCALE,
                    4,
                    RATIO,
                    &qg_dec,
                    PAGED_QSA_GATE_INTERLEAVED_QG,
                )
                .unwrap()
                .expect("paged_qsa_attention_gated_batch page_size=4");
                assert_bf16_bit_exact(
                    &format!("{tag} paged_qsa_attention_gated_batch"),
                    &gated_4,
                    &gated_32,
                );
            }

            // 7. Split-K (`splits > 1` + reduce kernel) parity at long prefix (`base = 384, rows = 8`
            //    -> `total_blocks = 98 >= 96`, triggering `splits >= 2` on MPP) AND power-of-2
            //    `page_size = 8` / `16` check.
            {
                const SPLIT_BASE: usize = 384;
                const SPLIT_ROWS: usize = 8;
                const SPLIT_TOPK: usize = 64;
                let total = SPLIT_BASE + SPLIT_ROWS;
                let pages_32 = total.div_ceil(32);
                let bt_32_vec = make_permuted_block_table(&mut rng, pages_32, pages_32 + 2);
                let bt_32 = MxArray::from_int32(&bt_32_vec, &[pages_32 as i64]).unwrap();
                let pool_32 = alloc_poisoned_pool(pages_32 + 2, KV_HEADS, 32, HEAD_DIM, is_int8);

                let (qg_pre, k_pre, v_pre) =
                    make_qkv_inputs(&mut rng, SPLIT_BASE, num_q_heads, KV_HEADS, HEAD_DIM);
                let (cos_pre, sin_pre) = make_cos_sin(0, SPLIT_BASE, ROPE_DIMS, ROPE_THETA as f64);
                let (qg_chk, k_chk, v_chk) =
                    make_qkv_inputs(&mut rng, SPLIT_ROWS, num_q_heads, KV_HEADS, HEAD_DIM);
                let (cos_chk, sin_chk) =
                    make_cos_sin(SPLIT_BASE, SPLIT_ROWS, ROPE_DIMS, ROPE_THETA as f64);
                let (sel_s, qe_s) =
                    make_sparse_selection(&mut rng, SPLIT_BASE, SPLIT_ROWS, RATIO, SPLIT_TOPK);

                let pre_32 = sparse_qsa_qkv_prep_store(
                    &qg_pre,
                    &k_pre,
                    &v_pre,
                    &q_norm_w,
                    &k_norm_w,
                    &cos_pre,
                    &sin_pre,
                    &bt_32,
                    &pool_32.k_pool,
                    &pool_32.v_pool,
                    pool_32.k_scales.as_ref(),
                    pool_32.v_scales.as_ref(),
                    0,
                    32,
                    ROPE_DIMS,
                    EPS,
                    0.0,
                )
                .unwrap()
                .unwrap();
                let chk_32 = sparse_qsa_qkv_prep_store(
                    &qg_chk,
                    &k_chk,
                    &v_chk,
                    &q_norm_w,
                    &k_norm_w,
                    &cos_chk,
                    &sin_chk,
                    &bt_32,
                    &pre_32.k_pool,
                    &pre_32.v_pool,
                    pre_32.k_scales.as_ref(),
                    pre_32.v_scales.as_ref(),
                    SPLIT_BASE,
                    32,
                    ROPE_DIMS,
                    EPS,
                    0.0,
                )
                .unwrap()
                .unwrap();
                let ref_dense = sparse_qsa_prefill(
                    &chk_32.q_staged,
                    &chk_32.k_pool,
                    &chk_32.v_pool,
                    chk_32.k_scales.as_ref(),
                    chk_32.v_scales.as_ref(),
                    &bt_32,
                    None,
                    None,
                    Some(&qg_chk),
                    SPLIT_BASE,
                    SPLIT_ROWS,
                    32,
                    RATIO,
                    SCALE,
                )
                .unwrap()
                .unwrap();
                let ref_sparse = sparse_qsa_prefill(
                    &chk_32.q_staged,
                    &chk_32.k_pool,
                    &chk_32.v_pool,
                    chk_32.k_scales.as_ref(),
                    chk_32.v_scales.as_ref(),
                    &bt_32,
                    Some(&sel_s),
                    Some(&qe_s),
                    Some(&qg_chk),
                    SPLIT_BASE,
                    SPLIT_ROWS,
                    32,
                    RATIO,
                    SCALE,
                )
                .unwrap()
                .unwrap();

                for &ps in &[4usize, 8, 16] {
                    let pages_ps = total.div_ceil(ps);
                    let bt_ps_vec = make_permuted_block_table(&mut rng, pages_ps, pages_ps + 5);
                    let bt_ps = MxArray::from_int32(&bt_ps_vec, &[pages_ps as i64]).unwrap();
                    let pool_ps =
                        alloc_poisoned_pool(pages_ps + 5, KV_HEADS, ps, HEAD_DIM, is_int8);
                    let pre_ps = sparse_qsa_qkv_prep_store(
                        &qg_pre,
                        &k_pre,
                        &v_pre,
                        &q_norm_w,
                        &k_norm_w,
                        &cos_pre,
                        &sin_pre,
                        &bt_ps,
                        &pool_ps.k_pool,
                        &pool_ps.v_pool,
                        pool_ps.k_scales.as_ref(),
                        pool_ps.v_scales.as_ref(),
                        0,
                        ps,
                        ROPE_DIMS,
                        EPS,
                        0.0,
                    )
                    .unwrap()
                    .unwrap();
                    let chk_ps = sparse_qsa_qkv_prep_store(
                        &qg_chk,
                        &k_chk,
                        &v_chk,
                        &q_norm_w,
                        &k_norm_w,
                        &cos_chk,
                        &sin_chk,
                        &bt_ps,
                        &pre_ps.k_pool,
                        &pre_ps.v_pool,
                        pre_ps.k_scales.as_ref(),
                        pre_ps.v_scales.as_ref(),
                        SPLIT_BASE,
                        ps,
                        ROPE_DIMS,
                        EPS,
                        0.0,
                    )
                    .unwrap()
                    .unwrap();
                    let out_dense = sparse_qsa_prefill(
                        &chk_ps.q_staged,
                        &chk_ps.k_pool,
                        &chk_ps.v_pool,
                        chk_ps.k_scales.as_ref(),
                        chk_ps.v_scales.as_ref(),
                        &bt_ps,
                        None,
                        None,
                        Some(&qg_chk),
                        SPLIT_BASE,
                        SPLIT_ROWS,
                        ps,
                        RATIO,
                        SCALE,
                    )
                    .unwrap()
                    .unwrap();
                    let out_sparse = sparse_qsa_prefill(
                        &chk_ps.q_staged,
                        &chk_ps.k_pool,
                        &chk_ps.v_pool,
                        chk_ps.k_scales.as_ref(),
                        chk_ps.v_scales.as_ref(),
                        &bt_ps,
                        Some(&sel_s),
                        Some(&qe_s),
                        Some(&qg_chk),
                        SPLIT_BASE,
                        SPLIT_ROWS,
                        ps,
                        RATIO,
                        SCALE,
                    )
                    .unwrap()
                    .unwrap();
                    assert_bf16_bit_exact(
                        &format!("H={num_q_heads} int8={is_int8} split-K page_size={ps} dense"),
                        &out_dense,
                        &ref_dense,
                    );
                    assert_bf16_bit_exact(
                        &format!("H={num_q_heads} int8={is_int8} split-K page_size={ps} sparse"),
                        &out_sparse,
                        &ref_sparse,
                    );
                }
            }
        }
    }

    // 8. Non-power-of-2 and <4 `page_size` must be cleanly rejected.
    let (qg_bad, k_bad, v_bad) = make_qkv_inputs(&mut rng, 8, 24, KV_HEADS, HEAD_DIM);
    let (cos_bad, sin_bad) = make_cos_sin(0, 8, ROPE_DIMS, ROPE_THETA as f64);
    let nw_bad = MxArray::from_float32(&vec![1.0f32; HEAD_DIM], &[HEAD_DIM as i64]).unwrap();
    let q_staged_bad = MxArray::zeros(&[2, 8, 12, HEAD_DIM as i64], Some(DType::BFloat16)).unwrap();
    for &bad_ps in &[1usize, 2, 3, 6, 12, 24] {
        let pages = 8usize.div_ceil(bad_ps);
        let bt =
            MxArray::from_int32(&(0..pages as i32).collect::<Vec<_>>(), &[pages as i64]).unwrap();
        let pool = alloc_poisoned_pool(pages, KV_HEADS, bad_ps, HEAD_DIM, false);
        assert!(
            sparse_qsa_qkv_prep_store(
                &qg_bad,
                &k_bad,
                &v_bad,
                &nw_bad,
                &nw_bad,
                &cos_bad,
                &sin_bad,
                &bt,
                &pool.k_pool,
                &pool.v_pool,
                None,
                None,
                0,
                bad_ps,
                ROPE_DIMS,
                EPS,
                0.0,
            )
            .unwrap()
            .is_none(),
            "prep_store must reject invalid page_size={bad_ps}"
        );
        assert!(
            sparse_qsa_prefill(
                &q_staged_bad,
                &pool.k_pool,
                &pool.v_pool,
                None,
                None,
                &bt,
                None,
                None,
                None,
                0,
                8,
                bad_ps,
                RATIO,
                SCALE,
            )
            .unwrap()
            .is_none(),
            "prefill must reject invalid page_size={bad_ps}"
        );
    }
}

/// Build `rows` sorted ascending unique sparse selections of width `topk`
/// in `O(rows * topk)` time via partial Fisher-Yates (fast for production
/// `topk = 512` over `1000+` history blocks).
fn make_large_sparse_selection(
    rng: &mut Rng,
    base: usize,
    rows: usize,
    ratio: usize,
    topk: usize,
) -> (MxArray, MxArray) {
    let max_blocks = (base + rows).div_ceil(ratio);
    let mut perm: Vec<i32> = (0..max_blocks as i32).collect();
    let mut selected = vec![-1i32; rows * topk];
    let mut query_ends = vec![0i32; rows];
    for r in 0..rows {
        let qe = base + r + 1;
        query_ends[r] = qe as i32;
        let num_complete = qe / ratio;
        let take = topk.min(num_complete);
        if take == 0 {
            continue;
        }
        for i in 0..take {
            let j = i + (rng.next_u32() as usize % (num_complete - i));
            perm.swap(i, j);
        }
        let row_slice = &mut selected[r * topk..r * topk + take];
        row_slice.copy_from_slice(&perm[..take]);
        row_slice.sort_unstable();
        // Restore `perm[..num_complete]` only where swapped is unnecessary
        // because every prefix `[0..num_complete)` stays a permutation of
        // `0..num_complete` across rows as long as we reset or only swap
        // within `0..num_complete` when `num_complete` grows monotonically:
        // `perm[num_complete - 1]` is always initialized to `num_complete - 1`
        // because earlier rows had smaller `num_complete` and never touched
        // indices `>= old_num_complete`.
    }
    (
        MxArray::from_int32(&selected, &[rows as i64, topk as i64]).unwrap(),
        MxArray::from_int32(&query_ends, &[rows as i64]).unwrap(),
    )
}

#[test]
fn sparse_qsa_prefill_split_window_matches_full_window_bit_exact() {
    if !metal_available() {
        return;
    }
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 256;
    const ROPE_DIMS: usize = 64;
    const RATIO: usize = 4;
    const PAGE_SIZE: usize = 4;
    const EPS: f32 = 1e-6;
    const ROPE_THETA: f32 = 1_000_000.0;
    const SCALE: f32 = 0.0625;
    // Production `topk = 512`, `base = 4096`, `rows = 256` -> `total_blocks = 1088`
    // so `block_stride = min(1088, tile_rows * 513) = 1088` exercises split-K on MPP.
    const BASE: usize = 4096;
    const FULL_ROWS: usize = 256;
    const TOPK: usize = 512;

    let total_blocks = (BASE + FULL_ROWS).div_ceil(RATIO);
    assert_eq!(total_blocks, 1088);
    let pool_blocks = total_blocks + 17;

    let mut rng = Rng::new(0x5B17_0512);
    let bt_vec = make_permuted_block_table(&mut rng, total_blocks, pool_blocks);
    let bt = MxArray::from_int32(&bt_vec, &[total_blocks as i64]).unwrap();

    // Populate Int8 KV pool `[pool_blocks, 2, 4, 256]` + F32 scales directly
    // with varied non-uniform values so differing split-K reduction orders
    // would visibly perturb online-softmax accumulation.
    let kv_elems = pool_blocks * KV_HEADS * PAGE_SIZE * HEAD_DIM;
    let k_vals: Vec<i8> = (0..kv_elems)
        .map(|_| ((rng.next_u32() % 253) as i32 - 126) as i8)
        .collect();
    let v_vals: Vec<i8> = (0..kv_elems)
        .map(|_| ((rng.next_u32() % 253) as i32 - 126) as i8)
        .collect();
    let scale_elems = pool_blocks * KV_HEADS * PAGE_SIZE;
    let ks_vals: Vec<f32> = (0..scale_elems)
        .map(|_| rng.uniform(0.002, 0.025))
        .collect();
    let vs_vals: Vec<f32> = (0..scale_elems)
        .map(|_| rng.uniform(0.002, 0.025))
        .collect();

    let pool_shape = [
        pool_blocks as i64,
        KV_HEADS as i64,
        PAGE_SIZE as i64,
        HEAD_DIM as i64,
    ];
    let scale_shape = [pool_blocks as i64, KV_HEADS as i64, PAGE_SIZE as i64];
    let base_k_pool = MxArray::from_int8(&k_vals, &pool_shape).unwrap();
    let base_v_pool = MxArray::from_int8(&v_vals, &pool_shape).unwrap();
    let base_k_scales = MxArray::from_float32(&ks_vals, &scale_shape).unwrap();
    let base_v_scales = MxArray::from_float32(&vs_vals, &scale_shape).unwrap();

    let (sel_full, qe_full) = make_large_sparse_selection(&mut rng, BASE, FULL_ROWS, RATIO, TOPK);
    let qnw_vals: Vec<f32> = (0..HEAD_DIM).map(|_| rng.uniform(0.5, 1.5)).collect();
    let knw_vals: Vec<f32> = (0..HEAD_DIM).map(|_| rng.uniform(0.5, 1.5)).collect();
    let q_norm_w = MxArray::from_float32(&qnw_vals, &[HEAD_DIM as i64]).unwrap();
    let k_norm_w = MxArray::from_float32(&knw_vals, &[HEAD_DIM as i64]).unwrap();
    let (cos_tbl, sin_tbl) = make_cos_sin(BASE, FULL_ROWS, ROPE_DIMS, ROPE_THETA as f64);

    for &num_q_heads in &[16usize, 24] {
        assert!(
            sparse_qsa_prefill_supported(num_q_heads as i32, true),
            "sparse_qsa_prefill_supported({num_q_heads}, true) must be true on Metal"
        );
        let group = num_q_heads / KV_HEADS;
        let (qg, k_in, v_in) =
            make_qkv_inputs(&mut rng, FULL_ROWS, num_q_heads, KV_HEADS, HEAD_DIM);
        let prep = sparse_qsa_qkv_prep_store(
            &qg,
            &k_in,
            &v_in,
            &q_norm_w,
            &k_norm_w,
            &cos_tbl,
            &sin_tbl,
            &bt,
            &base_k_pool,
            &base_v_pool,
            Some(&base_k_scales),
            Some(&base_v_scales),
            BASE,
            PAGE_SIZE,
            ROPE_DIMS,
            EPS,
            0.0,
        )
        .unwrap()
        .expect("sparse_qsa_qkv_prep_store page_size=4");

        let full_sparse = sparse_qsa_prefill(
            &prep.q_staged,
            &prep.k_pool,
            &prep.v_pool,
            prep.k_scales.as_ref(),
            prep.v_scales.as_ref(),
            &bt,
            Some(&sel_full),
            Some(&qe_full),
            Some(&qg),
            BASE,
            FULL_ROWS,
            PAGE_SIZE,
            RATIO,
            SCALE,
        )
        .unwrap()
        .expect("full-window sparse prefill");

        let full_dense = sparse_qsa_prefill(
            &prep.q_staged,
            &prep.k_pool,
            &prep.v_pool,
            prep.k_scales.as_ref(),
            prep.v_scales.as_ref(),
            &bt,
            None,
            None,
            Some(&qg),
            BASE,
            FULL_ROWS,
            PAGE_SIZE,
            RATIO,
            SCALE,
        )
        .unwrap()
        .expect("full-window dense prefill");

        let chunk_stride = prep.q_staged.shape_at(1).unwrap() as usize;

        // Helper to slice `[r0..r1)` matching SSD KV Case B sub-tiling and
        // run `sparse_qsa_prefill_with_split_window(..., BASE, FULL_ROWS)`.
        let run_subtile = |r0: usize, r1: usize, sparse: bool| -> MxArray {
            let sub_rows = r1 - r0;
            let sub_stride = sub_rows.div_ceil(8) * 8;
            let q_sub = if r0 + sub_stride <= chunk_stride {
                prep.q_staged
                    .slice_axis(1, r0 as i64, (r0 + sub_stride) as i64)
                    .unwrap()
            } else {
                let tail = prep
                    .q_staged
                    .slice_axis(1, r0 as i64, chunk_stride as i64)
                    .unwrap();
                let pad = MxArray::zeros(
                    &[
                        2,
                        (r0 + sub_stride - chunk_stride) as i64,
                        group as i64,
                        HEAD_DIM as i64,
                    ],
                    Some(DType::BFloat16),
                )
                .unwrap();
                MxArray::concatenate(&tail, &pad, 1).unwrap()
            };
            let qg_sub = qg.slice_axis(1, r0 as i64, r1 as i64).unwrap();
            let sel_sub = sparse.then(|| sel_full.slice_axis(0, r0 as i64, r1 as i64).unwrap());
            let qe_sub = sparse.then(|| qe_full.slice_axis(0, r0 as i64, r1 as i64).unwrap());
            sparse_qsa_prefill_with_split_window(
                &q_sub,
                &prep.k_pool,
                &prep.v_pool,
                prep.k_scales.as_ref(),
                prep.v_scales.as_ref(),
                &bt,
                sel_sub.as_ref(),
                qe_sub.as_ref(),
                Some(&qg_sub),
                BASE + r0,
                sub_rows,
                PAGE_SIZE,
                RATIO,
                SCALE,
                BASE,
                FULL_ROWS,
            )
            .unwrap()
            .expect("sub-tile sparse_qsa_prefill_with_split_window")
        };

        // Tile-aligned sub-tile sizes:
        //   G=8  (16 Q heads, tile_rows=4): 4, 8, 16, 36 (all multiples of 4)
        //   G=12 (24 Q heads, tile_rows=8): 8, 16, 32, 40 (all multiples of 8)
        let sub_sizes: &[usize] = if num_q_heads == 16 {
            &[4, 8, 16, 36]
        } else {
            &[8, 16, 32, 40]
        };

        for &sub_size in sub_sizes {
            let mut sparse_parts = Vec::new();
            let mut dense_parts = Vec::new();
            let mut r0 = 0usize;
            while r0 < FULL_ROWS {
                let r1 = (r0 + sub_size).min(FULL_ROWS);
                sparse_parts.push(run_subtile(r0, r1, true));
                dense_parts.push(run_subtile(r0, r1, false));
                r0 = r1;
            }
            let stitched_sparse =
                MxArray::concatenate_many(sparse_parts.iter().collect(), Some(1)).unwrap();
            let stitched_dense =
                MxArray::concatenate_many(dense_parts.iter().collect(), Some(1)).unwrap();
            assert_bf16_bit_exact(
                &format!("H={num_q_heads} split-window sparse topk=512 sub_rows={sub_size}"),
                &stitched_sparse,
                &full_sparse,
            );
            assert_bf16_bit_exact(
                &format!("H={num_q_heads} split-window dense sub_rows={sub_size}"),
                &stitched_dense,
                &full_dense,
            );
        }

        // Also verify G=12 partial-tile tail windows (e.g. `tail_full_rows = 100`,
        // ending on a 4-row partial tile `[96..100)`): sub-tiles of 36 rows
        // (`[64..100)`) and 4 rows (`[96..100)`) must match the 100-row window
        // bit-exact when aligned to `tile_rows = 8`.
        if num_q_heads == 24 {
            const TAIL_FULL_ROWS: usize = 100;
            let tail_stride = TAIL_FULL_ROWS.div_ceil(8) * 8;
            let q_tail_full = prep.q_staged.slice_axis(1, 0, tail_stride as i64).unwrap();
            let qg_tail_full = qg.slice_axis(1, 0, TAIL_FULL_ROWS as i64).unwrap();
            let sel_tail_full = sel_full.slice_axis(0, 0, TAIL_FULL_ROWS as i64).unwrap();
            let qe_tail_full = qe_full.slice_axis(0, 0, TAIL_FULL_ROWS as i64).unwrap();
            let ref_tail = sparse_qsa_prefill(
                &q_tail_full,
                &prep.k_pool,
                &prep.v_pool,
                prep.k_scales.as_ref(),
                prep.v_scales.as_ref(),
                &bt,
                Some(&sel_tail_full),
                Some(&qe_tail_full),
                Some(&qg_tail_full),
                BASE,
                TAIL_FULL_ROWS,
                PAGE_SIZE,
                RATIO,
                SCALE,
            )
            .unwrap()
            .expect("100-row G=12 sparse prefill");

            for &splits_ranges in &[
                &[(0usize, 64usize), (64, 100)][..],
                &[(0, 96), (96, 100)][..],
            ] {
                let mut parts = Vec::new();
                for &(r0, r1) in splits_ranges {
                    let sub_rows = r1 - r0;
                    let sub_stride = sub_rows.div_ceil(8) * 8;
                    let q_sub = prep
                        .q_staged
                        .slice_axis(1, r0 as i64, (r0 + sub_stride) as i64)
                        .unwrap();
                    let qg_sub = qg.slice_axis(1, r0 as i64, r1 as i64).unwrap();
                    let sel_sub = sel_full.slice_axis(0, r0 as i64, r1 as i64).unwrap();
                    let qe_sub = qe_full.slice_axis(0, r0 as i64, r1 as i64).unwrap();
                    let out = sparse_qsa_prefill_with_split_window(
                        &q_sub,
                        &prep.k_pool,
                        &prep.v_pool,
                        prep.k_scales.as_ref(),
                        prep.v_scales.as_ref(),
                        &bt,
                        Some(&sel_sub),
                        Some(&qe_sub),
                        Some(&qg_sub),
                        BASE + r0,
                        sub_rows,
                        PAGE_SIZE,
                        RATIO,
                        SCALE,
                        BASE,
                        TAIL_FULL_ROWS,
                    )
                    .unwrap()
                    .expect("G=12 tail sub-tile prefill");
                    parts.push(out);
                }
                let stitched = MxArray::concatenate_many(parts.iter().collect(), Some(1)).unwrap();
                assert_bf16_bit_exact(
                    &format!("H=24 tail-100 split-window ranges={splits_ranges:?}"),
                    &stitched,
                    &ref_tail,
                );
            }
        }

        // Validation: invalid `split_rows` (0 or > 65535) must return `Ok(None)`.
        for &bad_split_rows in &[0usize, 65536] {
            assert!(
                sparse_qsa_prefill_with_split_window(
                    &prep.q_staged,
                    &prep.k_pool,
                    &prep.v_pool,
                    prep.k_scales.as_ref(),
                    prep.v_scales.as_ref(),
                    &bt,
                    Some(&sel_full),
                    Some(&qe_full),
                    Some(&qg),
                    BASE,
                    FULL_ROWS,
                    PAGE_SIZE,
                    RATIO,
                    SCALE,
                    BASE,
                    bad_split_rows,
                )
                .unwrap()
                .is_none(),
                "must reject invalid split_rows={bad_split_rows}"
            );
        }
    }
}

#[test]
fn sparse_qsa_varpage_supported_reports_metallib_capability_and_respects_override() {
    if metal_available() {
        assert!(
            sparse_qsa_varpage_supported(),
            "rebuilt paged_attn.metallib must export qwen4_sparse_qsa_varpage_v1"
        );
    } else {
        assert!(!sparse_qsa_varpage_supported());
    }
    let baseline = sparse_qsa_varpage_supported();
    {
        let _off = scoped_sparse_qsa_varpage_override(Some(false));
        assert!(!sparse_qsa_varpage_supported());
        {
            let _on = scoped_sparse_qsa_varpage_override(Some(true));
            assert!(sparse_qsa_varpage_supported());
        }
        assert!(!sparse_qsa_varpage_supported());
    }
    assert_eq!(sparse_qsa_varpage_supported(), baseline);
}
