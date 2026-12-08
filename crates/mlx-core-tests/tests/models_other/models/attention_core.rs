use mlx_core::accelerator::{ActiveBackend, active_backend};
use mlx_core::array::{DType, MxArray};
use mlx_core::models::attention_core::{CacheHitPrefillRoute, PagedAttentionCore};
use mlx_core::models::quantized_linear::LinearProj;
use mlx_core::nn::{Linear, RMSNorm, RoPE};
use mlx_core::transformer::KVCache;
use mlx_core::transformer::paged_kv_cache_adapter::test_hooks::device_prefill_mpp_builds;
use mlx_core::transformer::paged_kv_cache_adapter::{PagedDecodeRouteHint, PagedKVCacheAdapter};

fn make_linear_proj(in_dim: i64, out_dim: i64, dtype: DType, seed: u32) -> LinearProj {
    let len = (out_dim * in_dim) as usize;
    let vals: Vec<f32> = (0..len)
        .map(|i| {
            (((i as u32).wrapping_mul(2654435761).wrapping_add(seed) & 0xFFFF) as f32 / 32768.0
                - 1.0)
                * 0.05
        })
        .collect();
    let w = MxArray::from_float32(&vals, &[out_dim, in_dim])
        .unwrap()
        .astype(dtype)
        .unwrap();
    LinearProj::Standard(Linear::from_weights(&w, None).unwrap())
}

fn make_rmsnorm(dim: i64, eps: f64, dtype: DType, offset: f32) -> RMSNorm {
    let vals: Vec<f32> = (0..dim as usize)
        .map(|i| 0.85 + ((i as f32 + offset) * 0.17).sin() * 0.3)
        .collect();
    let w = MxArray::from_float32(&vals, &[dim])
        .unwrap()
        .astype(dtype)
        .unwrap();
    RMSNorm::from_weight(&w, Some(eps)).unwrap()
}

fn sample_tensor(shape: &[i64], dtype: DType, seed: f32) -> MxArray {
    let n: usize = shape.iter().map(|&d| d as usize).product();
    let vals: Vec<f32> = (0..n)
        .map(|i| ((i as f32 + seed) * 0.31).sin() * 1.75)
        .collect();
    MxArray::from_float32(&vals, shape)
        .unwrap()
        .astype(dtype)
        .unwrap()
}

fn read_raw_bits(arr: &MxArray) -> Vec<u32> {
    arr.eval();
    match arr.dtype().unwrap() {
        DType::Float32 => arr
            .to_float32()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect(),
        DType::BFloat16 | DType::Float16 => arr
            .to_uint16_native()
            .unwrap()
            .iter()
            .map(|&v| u32::from(v))
            .collect(),
        other => panic!("unexpected dtype {other:?}"),
    }
}

fn unfused_qk_norm_rope(
    queries_bthd: &MxArray,
    keys_bthd: &MxArray,
    q_norm: &RMSNorm,
    k_norm: &RMSNorm,
    rope: &RoPE,
    offsets: &MxArray,
    scalar_offset: Option<i32>,
) -> (MxArray, MxArray) {
    let q = q_norm
        .forward(queries_bthd)
        .unwrap()
        .transpose(Some(&[0, 2, 1, 3]))
        .unwrap();
    let k = k_norm
        .forward(keys_bthd)
        .unwrap()
        .transpose(Some(&[0, 2, 1, 3]))
        .unwrap();
    match scalar_offset {
        Some(off) => (
            rope.forward(&q, Some(off)).unwrap(),
            rope.forward(&k, Some(off)).unwrap(),
        ),
        None => (
            rope.forward_with_offsets(&q, offsets).unwrap(),
            rope.forward_with_offsets(&k, offsets).unwrap(),
        ),
    }
}

/// Verify fused `qk_norm_rope_offsets` in `PagedAttentionCore` matches the
/// unfused `RMSNorm -> transpose -> RoPE` chain bit-for-bit at Qwen3-30B-A3B
/// geometry (`D=128`, `32q/4kv`) across scalar decode (`T=1`), prefill
/// (`T=16`), and batched per-row decode (`B=4, T=1`).
#[test]
fn fused_qk_norm_rope_matches_unfused_bit_exact_qwen3_moe_geometry() {
    const NUM_HEADS: i32 = 32;
    const NUM_KV_HEADS: i32 = 4;
    const HEAD_DIM: i32 = 128;
    const HIDDEN: i64 = 256;
    const EPS: f64 = 1e-6;
    const BASE: f64 = 1_000_000.0;

    let on_gpu = matches!(
        active_backend(),
        ActiveBackend::MetalGpu | ActiveBackend::CudaGpu
    );

    for dtype in [DType::BFloat16, DType::Float16, DType::Float32] {
        let q_proj = make_linear_proj(HIDDEN, i64::from(NUM_HEADS * HEAD_DIM), dtype, 11);
        let k_proj = make_linear_proj(HIDDEN, i64::from(NUM_KV_HEADS * HEAD_DIM), dtype, 23);
        let v_proj = make_linear_proj(HIDDEN, i64::from(NUM_KV_HEADS * HEAD_DIM), dtype, 37);
        let o_proj = make_linear_proj(i64::from(NUM_HEADS * HEAD_DIM), HIDDEN, dtype, 53);
        let q_norm = make_rmsnorm(i64::from(HEAD_DIM), EPS, dtype, 0.0);
        let k_norm = make_rmsnorm(i64::from(HEAD_DIM), EPS, dtype, 1.5);

        for rope_dims in [HEAD_DIM, 64] {
            let rope = RoPE::new(rope_dims, Some(false), Some(BASE), Some(1.0));
            let core = PagedAttentionCore {
                q_proj: &q_proj,
                k_proj: &k_proj,
                v_proj: &v_proj,
                o_proj: &o_proj,
                fused_qkv: None,
                fused_qk: None,
                fused_kv: None,
                num_heads: NUM_HEADS,
                num_kv_heads: NUM_KV_HEADS,
                head_dim: HEAD_DIM,
                scale: 1.0 / (HEAD_DIM as f64).sqrt(),
                qk_norm: Some((&q_norm, &k_norm)),
                rope: Some(&rope),
                prebuilt_rope_offset: None,
                kv_io_dtype: None,
                decode_route_hint: PagedDecodeRouteHint::Auto,
                cache_hit_prefill: CacheHitPrefillRoute::GraphSdpa,
                family: "qwen3_moe",
            };

            // 1. Scalar offset decode (T=1) & prefill (T=16), testing both
            //    1-D `[1]` and 0-D scalar `[]` offsets.
            for (seq_len, rope_offset, scalar_0d) in [
                (1i64, 0i32, false),
                (1, 17, true),
                (16, 0, false),
                (16, 33, false),
            ] {
                let q_bthd = sample_tensor(
                    &[1, seq_len, i64::from(NUM_HEADS), i64::from(HEAD_DIM)],
                    dtype,
                    seq_len as f32 + rope_offset as f32,
                );
                let k_bthd = sample_tensor(
                    &[1, seq_len, i64::from(NUM_KV_HEADS), i64::from(HEAD_DIM)],
                    dtype,
                    100.0 + seq_len as f32 + rope_offset as f32,
                );
                let offsets = if scalar_0d {
                    MxArray::from_int32(&[rope_offset], &[]).unwrap()
                } else {
                    MxArray::from_int32(&[rope_offset], &[1]).unwrap()
                };

                let fused = core
                    .try_fused_qk_norm_rope(&q_bthd, &k_bthd, &offsets)
                    .unwrap();
                let (q_ref, k_ref) = unfused_qk_norm_rope(
                    &q_bthd,
                    &k_bthd,
                    &q_norm,
                    &k_norm,
                    &rope,
                    &offsets,
                    Some(rope_offset),
                );
                if on_gpu {
                    let (q_fused, k_fused) = fused.expect(
                        "try_fused_qk_norm_rope must dispatch on GPU for valid D=128 contract",
                    );
                    assert_eq!(q_fused.dtype().unwrap(), dtype);
                    assert_eq!(k_fused.dtype().unwrap(), dtype);
                    assert_eq!(
                        q_fused.shape().unwrap().as_ref(),
                        &[1, i64::from(NUM_HEADS), seq_len, i64::from(HEAD_DIM)]
                    );
                    assert_eq!(
                        k_fused.shape().unwrap().as_ref(),
                        &[1, i64::from(NUM_KV_HEADS), seq_len, i64::from(HEAD_DIM)]
                    );
                    assert_eq!(
                        read_raw_bits(&q_fused),
                        read_raw_bits(&q_ref),
                        "Q mismatch dtype={dtype:?} T={seq_len} offset={rope_offset} rot={rope_dims}"
                    );
                    assert_eq!(
                        read_raw_bits(&k_fused),
                        read_raw_bits(&k_ref),
                        "K mismatch dtype={dtype:?} T={seq_len} offset={rope_offset} rot={rope_dims}"
                    );
                }
            }

            // 2. Batched per-row offsets (B=4, T=1) matching forward_paged_batched.
            let batch = 4i64;
            let q_bthd = sample_tensor(
                &[batch, 1, i64::from(NUM_HEADS), i64::from(HEAD_DIM)],
                dtype,
                200.0,
            );
            let k_bthd = sample_tensor(
                &[batch, 1, i64::from(NUM_KV_HEADS), i64::from(HEAD_DIM)],
                dtype,
                300.0,
            );
            let offsets = MxArray::from_int32(&[0, 7, 19, 513], &[batch]).unwrap();
            let fused = core
                .try_fused_qk_norm_rope(&q_bthd, &k_bthd, &offsets)
                .unwrap();
            let (q_ref, k_ref) =
                unfused_qk_norm_rope(&q_bthd, &k_bthd, &q_norm, &k_norm, &rope, &offsets, None);
            if on_gpu {
                let (q_fused, k_fused) = fused
                    .expect("try_fused_qk_norm_rope must dispatch on GPU for B=4 per-row offsets");
                assert_eq!(
                    q_fused.shape().unwrap().as_ref(),
                    &[batch, i64::from(NUM_HEADS), 1, i64::from(HEAD_DIM)]
                );
                assert_eq!(
                    k_fused.shape().unwrap().as_ref(),
                    &[batch, i64::from(NUM_KV_HEADS), 1, i64::from(HEAD_DIM)]
                );
                assert_eq!(
                    read_raw_bits(&q_fused),
                    read_raw_bits(&q_ref),
                    "batched Q mismatch dtype={dtype:?} rot={rope_dims}"
                );
                assert_eq!(
                    read_raw_bits(&k_fused),
                    read_raw_bits(&k_ref),
                    "batched K mismatch dtype={dtype:?} rot={rope_dims}"
                );
            }

            // 3. End-to-end project_qkv_bhtd matches unfused projections
            //    both with and without `prebuilt_rope_offset`.
            let x = sample_tensor(&[1, 16, HIDDEN], dtype, 400.0);
            let (q_proj_out, k_proj_out, _) = core.project_qkv_bhtd(&x, 1, 16, 11, false).unwrap();
            let prebuilt_off = MxArray::from_int32(&[11], &[1]).unwrap();
            let core_prebuilt = PagedAttentionCore {
                prebuilt_rope_offset: Some(&prebuilt_off),
                ..core
            };
            let (q_pre_out, k_pre_out, _) = core_prebuilt
                .project_qkv_bhtd(&x, 1, 16, 11, false)
                .unwrap();
            let q_raw = q_proj
                .forward(&x)
                .unwrap()
                .reshape(&[1, 16, i64::from(NUM_HEADS), i64::from(HEAD_DIM)])
                .unwrap();
            let k_raw = k_proj
                .forward(&x)
                .unwrap()
                .reshape(&[1, 16, i64::from(NUM_KV_HEADS), i64::from(HEAD_DIM)])
                .unwrap();
            let (q_ref_e2e, k_ref_e2e) = unfused_qk_norm_rope(
                &q_raw,
                &k_raw,
                &q_norm,
                &k_norm,
                &rope,
                &prebuilt_off,
                Some(11),
            );
            assert_eq!(read_raw_bits(&q_proj_out), read_raw_bits(&q_ref_e2e));
            assert_eq!(read_raw_bits(&k_proj_out), read_raw_bits(&k_ref_e2e));
            assert_eq!(read_raw_bits(&q_pre_out), read_raw_bits(&q_ref_e2e));
            assert_eq!(read_raw_bits(&k_pre_out), read_raw_bits(&k_ref_e2e));
        }
    }
}

#[test]
fn fused_qk_norm_rope_declines_contract_misses_and_falls_back() {
    let dtype = DType::BFloat16;
    let q_proj = make_linear_proj(128, 256, dtype, 1);
    let k_proj = make_linear_proj(128, 128, dtype, 2);
    let v_proj = make_linear_proj(128, 128, dtype, 3);
    let o_proj = make_linear_proj(256, 128, dtype, 4);
    let q_norm = make_rmsnorm(128, 1e-6, dtype, 0.0);
    let k_norm = make_rmsnorm(128, 1e-6, dtype, 1.0);
    let k_norm_diff_eps = make_rmsnorm(128, 1e-5, dtype, 1.0);
    let mut q_norm_precise = make_rmsnorm(128, 1e-6, dtype, 0.0);
    q_norm_precise.set_precise_f32();
    let q_norm_f32 = make_rmsnorm(128, 1e-6, DType::Float32, 0.0);
    let k_norm_f32 = make_rmsnorm(128, 1e-6, DType::Float32, 1.0);
    let rope = RoPE::new(128, Some(false), Some(10_000.0), Some(1.0));
    let rope_trad = RoPE::new(128, Some(true), Some(10_000.0), Some(1.0));
    let freqs = MxArray::ones(&[64], Some(DType::Float32)).unwrap();
    let rope_custom = RoPE::with_freqs(128, false, freqs, None);

    let q_bthd = sample_tensor(&[1, 4, 2, 128], dtype, 1.0);
    let k_bthd = sample_tensor(&[1, 4, 1, 128], dtype, 2.0);
    let offsets = MxArray::from_int32(&[3], &[1]).unwrap();

    let make_core = |qk_norm, rope, head_dim| PagedAttentionCore {
        q_proj: &q_proj,
        k_proj: &k_proj,
        v_proj: &v_proj,
        o_proj: &o_proj,
        fused_qkv: None,
        fused_qk: None,
        fused_kv: None,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim,
        scale: 1.0 / (head_dim as f64).sqrt(),
        qk_norm,
        rope,
        prebuilt_rope_offset: None,
        kv_io_dtype: None,
        decode_route_hint: PagedDecodeRouteHint::Auto,
        cache_hit_prefill: CacheHitPrefillRoute::GraphSdpa,
        family: "test",
    };

    // No qk_norm, no rope, traditional rope, custom freqs, mismatched eps,
    // precise_f32, head_dim not multiple of 128, mismatched weight dtype.
    assert!(
        make_core(None, Some(&rope), 128)
            .try_fused_qk_norm_rope(&q_bthd, &k_bthd, &offsets)
            .unwrap()
            .is_none()
    );
    assert!(
        make_core(Some((&q_norm, &k_norm)), None, 128)
            .try_fused_qk_norm_rope(&q_bthd, &k_bthd, &offsets)
            .unwrap()
            .is_none()
    );
    assert!(
        make_core(Some((&q_norm, &k_norm)), Some(&rope_trad), 128)
            .try_fused_qk_norm_rope(&q_bthd, &k_bthd, &offsets)
            .unwrap()
            .is_none()
    );
    assert!(
        make_core(Some((&q_norm, &k_norm)), Some(&rope_custom), 128)
            .try_fused_qk_norm_rope(&q_bthd, &k_bthd, &offsets)
            .unwrap()
            .is_none()
    );
    assert!(
        make_core(Some((&q_norm, &k_norm_diff_eps)), Some(&rope), 128)
            .try_fused_qk_norm_rope(&q_bthd, &k_bthd, &offsets)
            .unwrap()
            .is_none()
    );
    assert!(
        make_core(Some((&q_norm_precise, &k_norm)), Some(&rope), 128)
            .try_fused_qk_norm_rope(&q_bthd, &k_bthd, &offsets)
            .unwrap()
            .is_none()
    );
    assert!(
        make_core(Some((&q_norm_f32, &k_norm_f32)), Some(&rope), 128)
            .try_fused_qk_norm_rope(&q_bthd, &k_bthd, &offsets)
            .unwrap()
            .is_none()
    );
    let q_64 = sample_tensor(&[1, 4, 2, 64], dtype, 1.0);
    let k_64 = sample_tensor(&[1, 4, 1, 64], dtype, 2.0);
    let q_norm_64 = make_rmsnorm(64, 1e-6, dtype, 0.0);
    let k_norm_64 = make_rmsnorm(64, 1e-6, dtype, 1.0);
    let rope_64 = RoPE::new(64, Some(false), Some(10_000.0), Some(1.0));
    assert!(
        make_core(Some((&q_norm_64, &k_norm_64)), Some(&rope_64), 64)
            .try_fused_qk_norm_rope(&q_64, &k_64, &offsets)
            .unwrap()
            .is_none()
    );

    // Fallback path in project_qkv_bhtd still works seamlessly when declined.
    let x = sample_tensor(&[1, 4, 128], dtype, 9.0);
    let (q_out, k_out, v_out) = make_core(Some((&q_norm_precise, &k_norm)), Some(&rope), 128)
        .project_qkv_bhtd(&x, 1, 4, 3, false)
        .unwrap();
    assert_eq!(q_out.shape().unwrap().as_ref(), &[1, 2, 4, 128]);
    assert_eq!(k_out.shape().unwrap().as_ref(), &[1, 1, 4, 128]);
    assert_eq!(v_out.shape().unwrap().as_ref(), &[1, 1, 4, 128]);
}

fn make_test_paged_adapter(num_kv_heads: u32, head_size: u32) -> PagedKVCacheAdapter {
    let block_size = 16u32;
    let num_blocks = 32u32;
    let pa_config = mlx_paged_attn::PagedAttentionConfig {
        block_size,
        gpu_memory_mb: 256,
        head_size,
        num_kv_heads,
        num_layers: 1,
        max_seq_len: Some(256),
        max_batch_size: Some(4),
    };
    let allocator = std::sync::Arc::new(std::sync::Mutex::new(
        mlx_paged_attn::BlockAllocator::new(num_blocks, num_blocks, block_size),
    ));
    let pool = mlx_paged_attn::LayerKVPool::new(
        pa_config,
        num_blocks,
        num_blocks,
        mlx_paged_attn::metal::MetalDtype::BFloat16,
    )
    .expect("build attention_core_test KV pool");
    PagedKVCacheAdapter::new(allocator, std::sync::Arc::new(pool), block_size)
        .expect("build paged adapter")
}

/// Verify `CacheHitPrefillRoute::PagedPrefillMppThenGraphSdpa` matches
/// `GraphSdpa` AND flat SDPA on a cache-hit multi-chunk prefill at
/// Qwen3-30B-A3B (`32q/4kv, D=128`, GQA=8) and Qwen3-8B (`32q/8kv, D=128`,
/// GQA=4) geometries, and falls back cleanly to `GraphSdpa` on ineligible
/// GQA=2 (`8q/4kv, D=128`).
#[test]
fn paged_prefill_mpp_matches_graph_sdpa_and_flat_qwen3_geometries() {
    if !mlx_core::engine::persistence::paged_kv_backend_available() {
        return;
    }
    const HIDDEN: i64 = 256;
    const HEAD_DIM: i32 = 128;
    const EPS: f64 = 1e-6;
    const BASE: f64 = 1_000_000.0;
    const CHUNK1: usize = 24;
    const CHUNK2: usize = 19;
    let dtype = DType::BFloat16;

    for (label, num_heads, num_kv_heads, expect_mpp) in [
        ("qwen3_30b_a3b_32q_4kv", 32i32, 4i32, true),
        ("qwen3_8b_32q_8kv", 32, 8, true),
        ("ineligible_gqa2_8q_4kv", 8, 4, false),
    ] {
        let q_proj = make_linear_proj(HIDDEN, i64::from(num_heads * HEAD_DIM), dtype, 101);
        let k_proj = make_linear_proj(HIDDEN, i64::from(num_kv_heads * HEAD_DIM), dtype, 202);
        let v_proj = make_linear_proj(HIDDEN, i64::from(num_kv_heads * HEAD_DIM), dtype, 303);
        let o_proj = make_linear_proj(i64::from(num_heads * HEAD_DIM), HIDDEN, dtype, 404);
        let q_norm = make_rmsnorm(i64::from(HEAD_DIM), EPS, dtype, 0.0);
        let k_norm = make_rmsnorm(i64::from(HEAD_DIM), EPS, dtype, 1.0);
        let rope = RoPE::new(HEAD_DIM, Some(false), Some(BASE), Some(1.0));

        let x_full = sample_tensor(&[1, (CHUNK1 + CHUNK2) as i64, HIDDEN], dtype, 13.0);
        let x1 = x_full.slice_axis(1, 0, CHUNK1 as i64).unwrap();
        let x2 = x_full
            .slice_axis(1, CHUNK1 as i64, (CHUNK1 + CHUNK2) as i64)
            .unwrap();

        let build_core = |route| PagedAttentionCore {
            q_proj: &q_proj,
            k_proj: &k_proj,
            v_proj: &v_proj,
            o_proj: &o_proj,
            fused_qkv: None,
            fused_qk: None,
            fused_kv: None,
            num_heads,
            num_kv_heads,
            head_dim: HEAD_DIM,
            scale: (HEAD_DIM as f64).powf(-0.5),
            qk_norm: Some((&q_norm, &k_norm)),
            rope: Some(&rope),
            prebuilt_rope_offset: None,
            kv_io_dtype: None,
            decode_route_hint: PagedDecodeRouteHint::ForceD128,
            cache_hit_prefill: route,
            family: "qwen3_moe",
        };

        // 1. Flat SDPA reference (two chunks matching the paged split).
        let mut flat_cache = KVCache::new();
        let flat_core = build_core(CacheHitPrefillRoute::GraphSdpa);
        let _ = flat_core
            .forward_flat(&x1, None, Some(&mut flat_cache))
            .unwrap();
        let flat_out2 = flat_core
            .forward_flat(&x2, None, Some(&mut flat_cache))
            .unwrap();

        // 2. Paged GraphSdpa reference.
        let mut adapter_sdpa = make_test_paged_adapter(num_kv_heads as u32, HEAD_DIM as u32);
        let tokens1: Vec<u32> = (0..CHUNK1 as u32).collect();
        let tokens2: Vec<u32> = (CHUNK1 as u32..(CHUNK1 + CHUNK2) as u32).collect();
        adapter_sdpa
            .prepare_turn(0, &tokens1, (CHUNK1 + CHUNK2) as u32, false, &[], 0, false)
            .unwrap();
        adapter_sdpa.record_tokens(&tokens1).unwrap();
        let _ = flat_core
            .forward_paged(&x1, &mut adapter_sdpa, 0, 0, 0, true, None)
            .unwrap();
        adapter_sdpa.record_tokens(&tokens2).unwrap();
        let sdpa_out2 = flat_core
            .forward_paged(
                &x2,
                &mut adapter_sdpa,
                0,
                CHUNK1 as u32,
                CHUNK1 as u32,
                true,
                None,
            )
            .unwrap();

        // 3. Paged MPP route (cache-hit / chunk 2).
        let mpp_core = build_core(CacheHitPrefillRoute::PagedPrefillMppThenGraphSdpa);
        let mut adapter_mpp = make_test_paged_adapter(num_kv_heads as u32, HEAD_DIM as u32);
        adapter_mpp
            .prepare_turn(0, &tokens1, (CHUNK1 + CHUNK2) as u32, false, &[], 0, false)
            .unwrap();
        adapter_mpp.record_tokens(&tokens1).unwrap();
        let _ = mpp_core
            .forward_paged(&x1, &mut adapter_mpp, 0, 0, 0, true, None)
            .unwrap();
        adapter_mpp.record_tokens(&tokens2).unwrap();
        let before_launches = adapter_mpp.tile_query_launches();
        let mpp_out2 = mpp_core
            .forward_paged(
                &x2,
                &mut adapter_mpp,
                0,
                CHUNK1 as u32,
                CHUNK1 as u32,
                true,
                None,
            )
            .unwrap();
        let after_launches = adapter_mpp.tile_query_launches();

        if device_prefill_mpp_builds() {
            if expect_mpp {
                assert_eq!(
                    after_launches[0] - before_launches[0],
                    1,
                    "{label}: eligible geometry must dispatch Splash MPP paged_prefill_attention"
                );
            } else {
                assert_eq!(
                    after_launches, before_launches,
                    "{label}: ineligible geometry must bypass MPP and fall back to GraphSdpa"
                );
            }
        }

        let mpp_f32 = mpp_out2
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let sdpa_f32 = sdpa_out2
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let flat_f32 = flat_out2
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        assert_eq!(mpp_f32.len(), sdpa_f32.len());
        assert_eq!(mpp_f32.len(), flat_f32.len());
        let mut max_vs_sdpa = 0.0f32;
        let mut max_vs_flat = 0.0f32;
        for ((&m, &s), &f) in mpp_f32.iter().zip(sdpa_f32.iter()).zip(flat_f32.iter()) {
            assert!(m.is_finite(), "{label}: non-finite MPP output");
            max_vs_sdpa = max_vs_sdpa.max((m - s).abs());
            max_vs_flat = max_vs_flat.max((m - f).abs());
        }
        assert!(
            max_vs_sdpa <= 2e-2,
            "{label}: MPP vs GraphSdpa max_abs={max_vs_sdpa}"
        );
        assert!(
            max_vs_flat <= 2e-2,
            "{label}: MPP vs flat SDPA max_abs={max_vs_flat}"
        );
    }
}
