pub(crate) use mlx_core::models::qwen3_5::attention::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::array::attention::{
    scaled_dot_product_attention, scaled_dot_product_attention_causal,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quantized_linear::{
    LinearProj, MixerResidual, PreparedInt8Prefill, QuantizedLinear,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::config::Qwen3_5Config;
#[allow(unused_imports)]
pub(crate) use mlx_core::nn::rope_scaling::{RopeScaling, rotary_inverse_frequencies};
#[allow(unused_imports)]
pub(crate) use mlx_core::nn::{Activations, Linear, RMSNorm, RoPE};
#[allow(unused_imports)]
pub(crate) use mlx_core::transformer::KVCache;
#[allow(unused_imports)]
pub(crate) use mlx_core::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, SeqId};
#[allow(unused_imports)]
pub(crate) use mlx_core::vision::rope_vision::{
    MultimodalRoPE, apply_interleaved_rotary, apply_multimodal_rotary_pos_emb_interleaved,
    select_interleaved_cos_sin,
};
#[allow(unused_imports)]
pub(crate) use std::time::Instant;

mod target_schedule_tests;
#[cfg(target_os = "macos")]
pub(super) mod wave_tests;

mod tests {
    use super::*;

    fn synthetic_segmented_plan(
        q_len: i32,
        gqa: i32,
        two_pass: bool,
        partitions: i32,
        stage1_width: usize,
        stage1_max_threads: usize,
        stage1_static_memory: usize,
        device_max_memory: usize,
        stage2_width: usize,
        stage2_max_threads: usize,
        stage2_static_memory: usize,
    ) -> (bool, u32, u32) {
        let mut stage1_threads = 0;
        let mut stage2_threads = 0;
        let supported = unsafe {
            mlx_sys::mlx_segmented_sdpa_test_plan(
                q_len,
                gqa,
                two_pass,
                partitions,
                stage1_width,
                stage1_max_threads,
                stage1_static_memory,
                device_max_memory,
                stage2_width,
                stage2_max_threads,
                stage2_static_memory,
                &mut stage1_threads,
                &mut stage2_threads,
            )
        } == 1;
        (supported, stage1_threads, stage2_threads)
    }

    #[test]
    fn segmented_sdpa_capability_planner_accepts_only_supported_profiles() {
        let valid =
            synthetic_segmented_plan(5, 6, true, 128, 32, 1024, 4096, 32768, 32, 1024, 4096);
        assert_eq!(valid, (true, 960, 1024));

        // SIMD width 32 belongs to the reduction algorithm. Device capacities
        // are runtime inputs and must independently reject an unsafe launch.
        assert!(
            !synthetic_segmented_plan(5, 6, true, 128, 16, 1024, 4096, 32768, 32, 1024, 4096).0
        );
        assert!(!synthetic_segmented_plan(5, 6, true, 128, 32, 512, 4096, 32768, 32, 1024, 4096).0);
        assert!(
            !synthetic_segmented_plan(5, 6, true, 128, 32, 1024, 65536, 32768, 32, 1024, 4096).0
        );
        assert!(!synthetic_segmented_plan(5, 6, true, 128, 32, 1024, 4096, 32768, 32, 512, 4096).0);

        let one_pass = synthetic_segmented_plan(8, 6, false, 32, 32, 1024, 4096, 32768, 0, 0, 0);
        assert_eq!(one_pass, (true, 1024, 0));
    }

    #[cfg(target_os = "macos")]
    fn deterministic_bf16(len: usize, salt: u32) -> Vec<u16> {
        (0..len)
            .map(|i| {
                let x = (i as u32).wrapping_mul(0x9e37_79b9).wrapping_add(salt);
                let sign = ((x >> 23) as u16 & 1) << 15;
                sign | 0x3f00 | ((x >> 16) as u16 & 0x7f)
            })
            .collect()
    }

    #[cfg(target_os = "macos")]
    fn concat_sdpa_for_test(
        q: &MxArray,
        pk: &MxArray,
        pv: &MxArray,
        nk: &MxArray,
        nv: &MxArray,
        causal: bool,
    ) -> Result<MxArray> {
        let k = MxArray::concatenate(pk, nk, 2)?;
        let v = MxArray::concatenate(pv, nv, 2)?;
        if causal {
            scaled_dot_product_attention_causal(q, &k, &v, 0.0625)
        } else {
            scaled_dot_product_attention(q, &k, &v, 0.0625, None)
        }
    }

    #[cfg(target_os = "macos")]
    fn segmented_or_concat_split_for_test(
        q: &MxArray,
        pk: &MxArray,
        pv: &MxArray,
        nk: &MxArray,
        nv: &MxArray,
        segmented: bool,
    ) -> Result<MxArray> {
        let q_len = q.shape_at(2)?;
        let gqa = q.shape_at(1)? / pk.shape_at(1)?;
        let probed_max =
            (unsafe { mlx_sys::mlx_segmented_sdpa_max_query_length(gqa as i32) }) as i64;
        let max_q = if probed_max > 0 { probed_max } else { 32 / gqa };
        let call =
            |query: &MxArray, new_k: &MxArray, new_v: &MxArray, causal: bool| -> Result<MxArray> {
                if segmented && pk.shape_at(2)? > 0 {
                    let handle = unsafe {
                        mlx_sys::mlx_segmented_sdpa_test_forward(
                            query.as_raw_ptr(),
                            pk.as_raw_ptr(),
                            pv.as_raw_ptr(),
                            new_k.as_raw_ptr(),
                            new_v.as_raw_ptr(),
                            0.0625,
                            causal,
                        )
                    };
                    MxArray::from_handle(handle, "strict segmented SDPA test")
                } else {
                    concat_sdpa_for_test(query, pk, pv, new_k, new_v, causal)
                }
            };
        if q_len <= max_q {
            return call(q, nk, nv, q_len > 1);
        }
        let tail = max_q.min(q_len - 1);
        let head_len = q_len - tail;
        let q_parts = q.split_sections(&[head_len], 2)?;
        let head_k = nk.slice_axis(2, 0, head_len)?;
        let head_v = nv.slice_axis(2, 0, head_len)?;
        let head = call(&q_parts[0], &head_k, &head_v, head_len > 1)?;
        let tail = call(&q_parts[1], nk, nv, true)?;
        MxArray::concatenate(&head, &tail, 2)
    }

    /// This is intentionally an explicit GPU test: it covers every required
    /// verify width and prefix boundary, including the capability-derived
    /// split at q=8 (3/5 on the measured pipeline). Comparing f32 views is
    /// bit-exact for BF16 because every BF16 value has a unique f32
    /// representation.
    #[test]
    #[ignore = "requires coordinated Metal GPU validation"]
    #[cfg(target_os = "macos")]
    fn segmented_sdpa_matches_concat_bf16_exactly() -> Result<()> {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return Ok(());
        }
        // The dedicated test entry rejects unsupported pipelines instead of
        // falling back to concat SDPA, so eligible parity cases must exercise
        // SegmentedSdpa without changing process-global environment state.
        let max_query_length = unsafe { mlx_sys::mlx_segmented_sdpa_max_query_length(6) };
        eprintln!("segmented SDPA GQA=6 max_query_length={max_query_length}");
        if max_query_length < 1 {
            eprintln!(
                "SKIP segmented SDPA parity: selected Metal pipelines do not support any query width"
            );
            return Ok(());
        }
        // Production uses at most two chunks. A smaller legal pipeline can
        // support some widths without supporting the full eight-row split.
        let max_split_width = i64::from(max_query_length) * 2;
        if max_split_width < 8 {
            eprintln!(
                "SKIP segmented SDPA parity query widths {}..=8: production \
                 two-chunk route supports at most {max_split_width} rows",
                max_split_width + 1
            );
        }
        const D: i64 = 256;
        // Include segment and partition boundaries on either side of the
        // split traversal, including transitions crossed by an eight-row tail.
        for prefix in [
            0_i64, 1, 31, 32, 87, 1015, 1016, 1023, 1024, 4095, 4096, 6143, 6144, 6145, 32759,
            32760, 32767, 32768, 32769,
        ] {
            let prefix_elements = (prefix * D) as usize;
            let pk = MxArray::from_bfloat16(
                &deterministic_bf16(prefix_elements, 0x1234_5678),
                &[1, 1, prefix, D],
            )?;
            let pv = MxArray::from_bfloat16(
                &deterministic_bf16(prefix_elements, 0x8765_4321),
                &[1, 1, prefix, D],
            )?;
            for q_len in 1_i64..=8 {
                if q_len > max_split_width {
                    continue;
                }
                let q_elements = (6 * q_len * D) as usize;
                let kv_elements = (q_len * D) as usize;
                let q = MxArray::from_bfloat16(
                    &deterministic_bf16(q_elements, 0x1357_9bdf),
                    &[1, 6, q_len, D],
                )?;
                let nk = MxArray::from_bfloat16(
                    &deterministic_bf16(kv_elements, 0x2468_ace0),
                    &[1, 1, q_len, D],
                )?;
                let nv = MxArray::from_bfloat16(
                    &deterministic_bf16(kv_elements, 0xfdb9_7531),
                    &[1, 1, q_len, D],
                )?;
                let got = segmented_or_concat_split_for_test(&q, &pk, &pv, &nk, &nv, true)?
                    .to_float32()?;
                let expected = segmented_or_concat_split_for_test(&q, &pk, &pv, &nk, &nv, false)?
                    .to_float32()?;
                assert_eq!(
                    got.as_ref(),
                    expected.as_ref(),
                    "BF16 mismatch at prefix={prefix}, query_length={q_len}"
                );
            }
        }

        // Production layout coverage: projection outputs start as [B,T,H,D]
        // and are transposed into [B,H,T,D] views. Exercise non-unit batch,
        // multiple KV heads, the q=8 split, and both vector-SDPA routes.
        if max_split_width < 8 {
            eprintln!(
                "SKIP segmented SDPA eight-row strided cases: unsupported \
                 production split; supported contiguous widths were checked"
            );
            return Ok(());
        }
        for prefix in [87_i64, 4096] {
            let pk = MxArray::from_bfloat16(
                &deterministic_bf16((2 * 2 * prefix * D) as usize, 0x1020_3040),
                &[2, 2, prefix, D],
            )?;
            let pv = MxArray::from_bfloat16(
                &deterministic_bf16((2 * 2 * prefix * D) as usize, 0x5060_7080),
                &[2, 2, prefix, D],
            )?;
            let q_source = MxArray::from_bfloat16(
                &deterministic_bf16((2 * 8 * 12 * D) as usize, 0x90a0_b0c0),
                &[2, 8, 12, D],
            )?;
            let nk_source = MxArray::from_bfloat16(
                &deterministic_bf16((2 * 8 * 2 * D) as usize, 0xd0e0_f001),
                &[2, 8, 2, D],
            )?;
            let nv_source = MxArray::from_bfloat16(
                &deterministic_bf16((2 * 8 * 2 * D) as usize, 0x1234_abcd),
                &[2, 8, 2, D],
            )?;
            let q = q_source.transpose(Some(&[0, 2, 1, 3]))?;
            let nk = nk_source.transpose(Some(&[0, 2, 1, 3]))?;
            let nv = nv_source.transpose(Some(&[0, 2, 1, 3]))?;
            let got =
                segmented_or_concat_split_for_test(&q, &pk, &pv, &nk, &nv, true)?.to_float32()?;
            let expected =
                segmented_or_concat_split_for_test(&q, &pk, &pv, &nk, &nv, false)?.to_float32()?;
            assert_eq!(
                got.as_ref(),
                expected.as_ref(),
                "production-layout BF16 mismatch at prefix={prefix}, query_length=8"
            );
        }
        Ok(())
    }

    const VERIFY_UNIFIED: i32 = 2;

    /// Tile planner over synthetic limits: (supported, tile keys, threads,
    /// threadgroup bytes, partitions for `total` keys).
    fn tile_plan(
        rows: i32,
        gqa: i32,
        total: i32,
        blocks_override: i32,
        stage1: (usize, usize, usize),
        device_memory: usize,
        stage2: (usize, usize, usize),
    ) -> (bool, u32, u32, u32, u32) {
        let mut out = [0u32; 4];
        let supported = unsafe {
            mlx_sys::mlx_segmented_sdpa_test_verify_tile_plan(
                rows,
                gqa,
                total,
                blocks_override,
                stage1.0,
                stage1.1,
                stage1.2,
                device_memory,
                stage2.0,
                stage2.1,
                stage2.2,
                out.as_mut_ptr(),
            )
        } == 1;
        (supported, out[0], out[1], out[2], out[3])
    }

    /// The simdgroup-matrix verify kernel: 2 simdgroups per 8 queries of
    /// M = gqa x rows, a K/V tile of `tile_n x (256 + 8)` BF16 within three
    /// quarters of the device's threadgroup memory limit plus the score
    /// exchange (simdgroups x 32 x tile_n / 4 floats), and contiguous
    /// partitions of about 8 tiles (32..=1024, multiples of 32).
    #[test]
    fn segmented_verify_tile_planner_follows_device_limits() {
        let caps = (32, 1024, 0);
        let kib = 1024;
        // 24 q heads / 4 kv heads, 8 rows: M = 48 -> 12 simdgroups.
        assert_eq!(
            tile_plan(8, 6, 32776, 0, caps, 32 * kib, caps),
            (true, 32, 384, 32 * 264 * 2 + 12 * 32 * 8 * 4, 160)
        );
        assert_eq!(tile_plan(8, 6, 95, 0, caps, 32 * kib, caps).4, 32);
        assert_eq!(tile_plan(8, 6, 6227, 0, caps, 32 * kib, caps).4, 32);
        assert_eq!(tile_plan(8, 6, 16392, 0, caps, 32 * kib, caps).4, 96);
        assert_eq!(tile_plan(8, 6, 1 << 20, 0, caps, 32 * kib, caps).4, 1024);
        // MLX_SDPA_BLOCKS rounds up to 32, as the vector policy.
        assert_eq!(tile_plan(8, 6, 32776, 100, caps, 32 * kib, caps).4, 128);
        assert_eq!(tile_plan(8, 6, 32776, 4096, caps, 32 * kib, caps).4, 1024);
        // The tile follows the memory limit: 16 KiB -> 16 keys; 32 keys is
        // the ceiling (64 measured slower); 8 KiB fits nothing.
        assert_eq!(tile_plan(8, 6, 32776, 0, caps, 16 * kib, caps).1, 16);
        assert_eq!(tile_plan(8, 6, 32776, 0, caps, 64 * kib, caps).1, 32);
        assert!(!tile_plan(8, 6, 32776, 0, caps, 8 * kib, caps).0);
        // M must be a multiple of 8 and the block at least 2 rows.
        assert!(tile_plan(4, 6, 1000, 0, caps, 32 * kib, caps).0);
        assert!(!tile_plan(5, 6, 1000, 0, caps, 32 * kib, caps).0);
        assert!(!tile_plan(1, 8, 1000, 0, caps, 32 * kib, caps).0);
        assert!(tile_plan(2, 8, 1000, 0, caps, 32 * kib, caps).0);
        // 32 x 8 = 256 queries need 64 simdgroups: over 1024 threads. Wider
        // exchanges shrink the tile: 16 simdgroups (gqa 8) and 32 (gqa 16)
        // take 16 keys.
        assert!(!tile_plan(8, 32, 1000, 0, caps, 32 * kib, caps).0);
        assert_eq!(
            tile_plan(8, 16, 1000, 0, caps, 32 * kib, caps),
            (true, 16, 1024, 16 * 264 * 2 + 32 * 32 * 4 * 4, 32)
        );
        assert_eq!(tile_plan(8, 8, 1000, 0, caps, 32 * kib, caps).1, 16);
        assert_eq!(tile_plan(8, 8, 1000, 0, caps, 32 * kib, caps).2, 512);
        // The pipeline's own limits rule: width, threads, static memory.
        assert!(!tile_plan(8, 6, 1000, 0, (16, 1024, 0), 32 * kib, caps).0);
        assert!(!tile_plan(8, 6, 1000, 0, (32, 256, 0), 32 * kib, caps).0);
        assert_eq!(
            tile_plan(8, 6, 1000, 0, (32, 1024, 12 * kib), 32 * kib, caps).1,
            16
        );
        assert!(!tile_plan(8, 6, 1000, 0, (32, 1024, 26 * kib), 32 * kib, caps).0);
        assert!(!tile_plan(8, 6, 1000, 0, caps, 32 * kib, (32, 512, 0)).0);
    }

    /// Tensor-op planner over synthetic limits: (supported, M, tile keys,
    /// threads, threadgroup bytes, partitions for `total` keys).
    fn nax_plan(
        rows: i32,
        gqa: i32,
        total: i32,
        blocks_override: i32,
        stage1: (usize, usize, usize),
        device_memory: usize,
        stage2: (usize, usize, usize),
    ) -> (bool, u32, u32, u32, u32, u32) {
        let mut out = [0u32; 5];
        let supported = unsafe {
            mlx_sys::mlx_segmented_sdpa_test_verify_nax_plan(
                rows,
                gqa,
                total,
                blocks_override,
                stage1.0,
                stage1.1,
                stage1.2,
                device_memory,
                stage2.0,
                stage2.1,
                stage2.2,
                out.as_mut_ptr(),
            )
        } == 1;
        (supported, out[0], out[1], out[2], out[3], out[4])
    }

    /// The tensor-op verify kernel: 256 threads whatever M, M = gqa x rows a
    /// compiled multiple of 8 up to 64, the scratch (fp32 scores + BF16
    /// probabilities [M][tile_n], fp32 scale [M], two flags) within three
    /// quarters of the device's threadgroup memory limit choosing 64 or 32
    /// keys, and the tile kernel's partition policy at that tile size.
    #[test]
    fn segmented_verify_nax_planner_follows_device_limits() {
        // The tensor-op pipeline reports 256 threads; MLX's reduction 1024.
        let caps = (32, 256, 0);
        let red = (32, 1024, 0);
        let kib = 1024;
        let scratch = |m: u32, n: u32| m * n * 6 + m * 4 + 8;
        // 24 q heads / 4 kv heads, 8 rows: M = 48 -> 64 keys, 512 keys per
        // partition.
        assert_eq!(
            nax_plan(8, 6, 32776, 0, caps, 32 * kib, red),
            (true, 48, 64, 256, scratch(48, 64), 96)
        );
        assert_eq!(nax_plan(8, 6, 95, 0, caps, 32 * kib, red).5, 32);
        assert_eq!(nax_plan(8, 6, 16392, 0, caps, 32 * kib, red).5, 64);
        assert_eq!(nax_plan(8, 6, 1 << 20, 0, caps, 32 * kib, red).5, 1024);
        assert_eq!(nax_plan(8, 6, 32776, 100, caps, 32 * kib, red).5, 128);
        // M = 64 (gqa 8) exceeds the 64-key budget at 32 KiB: 32 keys and
        // 256 keys per partition; M = 56 still fits 64 keys.
        assert_eq!(
            nax_plan(8, 8, 32776, 0, caps, 32 * kib, red),
            (true, 64, 32, 256, scratch(64, 32), 160)
        );
        assert_eq!(nax_plan(7, 8, 1000, 0, caps, 32 * kib, red).2, 64);
        assert_eq!(nax_plan(8, 8, 1000, 0, caps, 64 * kib, red).2, 64);
        // 16 KiB: 64 keys up to M = 24, 32 keys to M = 56, nothing at 64;
        // 8 KiB: 32 keys up to M = 24.
        assert_eq!(nax_plan(4, 6, 1000, 0, caps, 16 * kib, red).2, 64);
        assert_eq!(nax_plan(8, 6, 1000, 0, caps, 16 * kib, red).2, 32);
        assert_eq!(nax_plan(7, 8, 1000, 0, caps, 16 * kib, red).2, 32);
        assert!(!nax_plan(8, 8, 1000, 0, caps, 16 * kib, red).0);
        assert!(!nax_plan(8, 6, 1000, 0, caps, 8 * kib, red).0);
        assert_eq!(nax_plan(4, 6, 1000, 0, caps, 8 * kib, red).2, 32);
        // Every compiled M: multiples of 8 from 8 (gqa 4 x 2) to 64.
        for rows in 2..=8 {
            for gqa in 1..=32 {
                let m = rows * gqa;
                let plan = nax_plan(rows, gqa, 1000, 0, caps, 32 * kib, red);
                assert_eq!(plan.0, m % 8 == 0 && m <= 64, "rows={rows} gqa={gqa}");
                if plan.0 {
                    assert_eq!(plan.1, m as u32);
                }
            }
        }
        assert!(!nax_plan(1, 8, 1000, 0, caps, 32 * kib, red).0, "rows < 2");
        // The pipeline's own limits rule: width, 256 threads, static memory.
        assert!(!nax_plan(8, 6, 1000, 0, (16, 256, 0), 32 * kib, red).0);
        assert!(!nax_plan(8, 6, 1000, 0, (32, 128, 0), 32 * kib, red).0);
        assert!(nax_plan(8, 6, 1000, 0, (32, 1024, 0), 32 * kib, red).0);
        assert_eq!(
            nax_plan(8, 6, 1000, 0, (32, 256, 8 * kib), 32 * kib, red).2,
            32
        );
        assert!(!nax_plan(8, 6, 1000, 0, (32, 256, 26 * kib), 32 * kib, red).0);
        assert!(!nax_plan(8, 6, 1000, 0, caps, 32 * kib, (32, 512, 0)).0);
    }

    /// `[B, H, prefix, D]` inputs for a verify block of `rows` over `prefix`
    /// keys from `[B, H, capacity, D]` caches with NaN past the prefix.
    #[cfg(target_os = "macos")]
    struct TileCase {
        q: MxArray,
        pk: MxArray,
        pv: MxArray,
        nk: MxArray,
        nv: MxArray,
    }

    #[cfg(target_os = "macos")]
    fn tile_case(
        base_k: &MxArray,
        base_v: &MxArray,
        q_heads: i64,
        rows: i64,
        prefix: i64,
        salt: u32,
        exponent_shift: u16,
    ) -> Result<TileCase> {
        const D: i64 = 256;
        let kv_heads = base_k.shape_at(1)?;
        let mut q_bits = deterministic_bf16((q_heads * rows * D) as usize, salt);
        // Adding to the exponent scales exactly: sharper softmax, larger
        // score magnitudes and more running-max changes between tiles.
        q_bits.iter_mut().for_each(|b| *b += exponent_shift << 7);
        Ok(TileCase {
            q: MxArray::from_bfloat16(&q_bits, &[1, q_heads, rows, D])?,
            pk: nan_tailed_prefix(base_k, prefix)?,
            pv: nan_tailed_prefix(base_v, prefix)?,
            nk: MxArray::from_bfloat16(
                &deterministic_bf16((kv_heads * rows * D) as usize, salt ^ 0x5a5a),
                &[1, kv_heads, rows, D],
            )?,
            nv: MxArray::from_bfloat16(
                &deterministic_bf16((kv_heads * rows * D) as usize, salt ^ 0xa5a5),
                &[1, kv_heads, rows, D],
            )?,
        })
    }

    #[cfg(target_os = "macos")]
    fn strict_tile_for_test(c: &TileCase) -> Result<MxArray> {
        let handle = unsafe {
            mlx_sys::mlx_segmented_sdpa_test_forward_tile(
                c.q.as_raw_ptr(),
                c.pk.as_raw_ptr(),
                c.pv.as_raw_ptr(),
                c.nk.as_raw_ptr(),
                c.nv.as_raw_ptr(),
                0.0625,
            )
        };
        MxArray::from_handle(handle, "strict tile segmented SDPA test")
    }

    #[cfg(target_os = "macos")]
    fn strict_nax_for_test(c: &TileCase) -> Result<MxArray> {
        let handle = unsafe {
            mlx_sys::mlx_segmented_sdpa_test_forward_nax(
                c.q.as_raw_ptr(),
                c.pk.as_raw_ptr(),
                c.pv.as_raw_ptr(),
                c.nk.as_raw_ptr(),
                c.nv.as_raw_ptr(),
                0.0625,
            )
        };
        MxArray::from_handle(handle, "strict tensor-op segmented SDPA test")
    }

    /// Whether this device plans the tensor-op kernel for a verify block of
    /// `rows` over `total` keys at `q_heads` / `kv_heads`; `plan` receives
    /// M, tile keys, threads, threadgroup bytes, partitions, pipeline max
    /// threads.
    #[cfg(target_os = "macos")]
    fn nax_supported(
        q_heads: i64,
        kv_heads: i64,
        rows: i64,
        total: i64,
        plan: &mut [u32; 6],
    ) -> bool {
        let supported = unsafe {
            mlx_sys::mlx_segmented_sdpa_test_nax_plan(
                q_heads as i32,
                kv_heads as i32,
                rows as i32,
                total as i32,
                plan.as_mut_ptr(),
            )
        };
        supported == 1
    }

    /// BF16 spacing at `x` (subnormals share the smallest normal spacing).
    fn bf16_ulp(x: f32) -> f32 {
        let exponent = x.abs().max(f32::from_bits(0x0080_0000)).log2().floor();
        2f32.powf(exponent - 7.0)
    }

    /// Max and mean |diff| in BF16 ulps of the output's magnitude (its
    /// largest |expected|). The tile route rounds P to BF16, so its error
    /// is absolute at that scale rather than relative per element.
    fn tile_error(got: &[f32], expected: &[f32]) -> (f32, f64) {
        assert_eq!(got.len(), expected.len());
        let magnitude = expected.iter().fold(0f32, |m, e| m.max(e.abs()));
        let ulp = bf16_ulp(magnitude);
        let mut max_diff = 0f32;
        let mut sum = 0f64;
        for (&g, &e) in got.iter().zip(expected) {
            assert!(g.is_finite(), "non-finite tile output {g}");
            let diff = (g - e).abs();
            max_diff = max_diff.max(diff);
            sum += f64::from(diff);
        }
        (max_diff / ulp, sum / got.len() as f64 / f64::from(ulp))
    }

    /// The block routes sum in another order (fp32 MMAs, BF16 P), so they
    /// are not bit-identical to the vector route; each must stay within 2
    /// BF16 ulps of it over every prefix boundary and block width, with
    /// random and large-magnitude (peaked softmax) scores, on NaN-tailed
    /// caches and the production [B, T, H, D] layout. The tensor-op (NAX)
    /// route is checked on the same blocks wherever this device plans it
    /// (gen-17+, M = gqa x rows <= 64) and must refuse a Q whose heads are
    /// not contiguous with its rows. Runs by default on Metal.
    #[test]
    #[cfg(target_os = "macos")]
    fn segmented_verify_tile_matches_vector_route_within_tolerance() -> Result<()> {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            assert!(
                !mlx_core::test_support::metal_required(),
                "MLX_TEST_REQUIRE_METAL=1 but no Metal device"
            );
            eprintln!("SKIP tile verify tolerance: no Metal device");
            return Ok(());
        }
        const D: i64 = 256;
        const HKV: i64 = 4;
        const CAPACITY: i64 = 32_768;
        let mut plan = [0u32; 5];
        let supported = unsafe {
            mlx_sys::mlx_segmented_sdpa_test_tile_plan(24, HKV as i32, 8, 32_776, plan.as_mut_ptr())
        };
        if supported != 1 {
            // Unlike the no-Metal arm above this is a device capability, not
            // an absent backend: a GPU without GPUFamilyApple7 cannot launch
            // the tile kernel, so MLX_TEST_REQUIRE_METAL=1 stays satisfied.
            eprintln!(
                "SKIP tile verify tolerance: this device cannot launch the tile kernel ({supported})"
            );
            return Ok(());
        }
        eprintln!(
            "tile plan 24/4 rows 8: tile_n={} threads={} tg_bytes={} partitions@32776={} \
             pipeline_max_threads={}",
            plan[0], plan[1], plan[2], plan[3], plan[4]
        );
        let base_k = MxArray::from_bfloat16(
            &deterministic_bf16((HKV * CAPACITY * D) as usize, 0x1234_5678),
            &[1, HKV, CAPACITY, D],
        )?;
        let base_v = MxArray::from_bfloat16(
            &deterministic_bf16((HKV * CAPACITY * D) as usize, 0x8765_4321),
            &[1, HKV, CAPACITY, D],
        )?;
        base_k.eval();
        base_v.eval();
        // The segmented primitive rejects an empty prefix (the Rust caller
        // concatenates there), so prefix 0 has no tile route to compare.
        let all_prefixes = [
            1_i64, 7, 31, 32, 33, 87, 1023, 1024, 4095, 4096, 6219, 32768,
        ];
        let boundary_prefixes = [1_i64, 32, 87, 4096, 32768];
        // gqa 6 tiles rows 4 and 8 (M % 8), gqa 8 every width 2..=8.
        let layouts: [(i64, Vec<i64>); 2] = [(24, vec![4, 8]), (32, (2..=8).collect())];
        let mut nax_plan = [0u32; 6];
        let nax_any = nax_supported(24, HKV, 8, 32_776, &mut nax_plan);
        if nax_any {
            eprintln!(
                "nax plan 24/4 rows 8: m={} tile_n={} threads={} tg_bytes={} partitions@32776={} \
                 pipeline_max_threads={}",
                nax_plan[0], nax_plan[1], nax_plan[2], nax_plan[3], nax_plan[4], nax_plan[5]
            );
        } else {
            eprintln!("nax route unsupported on this device; checking the tile route only");
        }
        let mut worst = (0f32, 0f64);
        let mut worst_nax = (0f32, 0f64);
        let mut checked = 0usize;
        let mut checked_nax = 0usize;
        for (q_heads, rows_list) in &layouts {
            for &rows in rows_list {
                let primary = rows == 8;
                let prefixes: &[i64] = if primary {
                    &all_prefixes
                } else {
                    &boundary_prefixes
                };
                for (pi, &prefix) in prefixes.iter().enumerate() {
                    let nax_here =
                        nax_any && nax_supported(*q_heads, HKV, rows, prefix + rows, &mut nax_plan);
                    // Random (0), sharp (x8, shift 3) and adversarial (x64,
                    // shift 6: scores in the tens, a few keys own softmax).
                    let shifts: &[u16] = if primary && matches!(prefix, 33 | 4096 | 32768) {
                        &[0, 3, 6]
                    } else if !primary && prefix == 4096 {
                        &[0, 6]
                    } else {
                        match (pi + rows as usize) % 3 {
                            0 => &[0],
                            1 => &[3],
                            _ => &[6],
                        }
                    };
                    for &shift in shifts {
                        let set = (shift / 3) as usize;
                        let salt =
                            0x1357_9bdf ^ (prefix as u32 * 31) ^ (rows as u32) ^ (set as u32);
                        let c = tile_case(&base_k, &base_v, *q_heads, rows, prefix, salt, shift)?;
                        let got_arr = strict_tile_for_test(&c)?;
                        let expected_arr = segmented_or_concat_split_for_test(
                            &c.q, &c.pk, &c.pv, &c.nk, &c.nv, true,
                        )?;
                        let nax_arr = if nax_here {
                            Some(strict_nax_for_test(&c)?)
                        } else {
                            None
                        };
                        if let Some(ref na) = nax_arr {
                            MxArray::eval_arrays(&[&got_arr, &expected_arr, na])?;
                        } else {
                            MxArray::eval_arrays(&[&got_arr, &expected_arr])?;
                        }
                        let got = got_arr.to_float32()?;
                        let expected = expected_arr.to_float32()?;
                        let (max_ulps, mean_ulps) = tile_error(got.as_ref(), expected.as_ref());
                        assert!(
                            max_ulps <= 2.0 && mean_ulps <= 0.25,
                            "q_heads={q_heads} rows={rows} prefix={prefix} set={set}: \
                             max {max_ulps} / mean {mean_ulps:.4} BF16 ulps of the output magnitude"
                        );
                        worst.0 = worst.0.max(max_ulps);
                        worst.1 = worst.1.max(mean_ulps);
                        checked += 1;
                        if let Some(na) = nax_arr {
                            let nax = na.to_float32()?;
                            let (max_ulps, mean_ulps) = tile_error(nax.as_ref(), expected.as_ref());
                            assert!(
                                max_ulps <= 2.0 && mean_ulps <= 0.25,
                                "nax q_heads={q_heads} rows={rows} prefix={prefix} set={set}: \
                                 max {max_ulps} / mean {mean_ulps:.4} BF16 ulps of the output \
                                 magnitude"
                            );
                            worst_nax.0 = worst_nax.0.max(max_ulps);
                            worst_nax.1 = worst_nax.1.max(mean_ulps);
                            checked_nax += 1;
                        }
                    }
                }
            }
        }
        // Production layout: [B, T, H, D] projections transposed into
        // [B, H, T, D] views, batch 2, the prefix from a [B, P, H, D] cache.
        for prefix in [87_i64, 4096, 32766] {
            let q = MxArray::from_bfloat16(
                &deterministic_bf16((2 * 8 * 32 * D) as usize, 0x90a0_b0c0),
                &[2, 8, 32, D],
            )?
            .transpose(Some(&[0, 2, 1, 3]))?;
            let nk = MxArray::from_bfloat16(
                &deterministic_bf16((2 * 8 * 4 * D) as usize, 0xd0e0_f001),
                &[2, 8, 4, D],
            )?
            .transpose(Some(&[0, 2, 1, 3]))?;
            let nv = MxArray::from_bfloat16(
                &deterministic_bf16((2 * 8 * 4 * D) as usize, 0x1234_abcd),
                &[2, 8, 4, D],
            )?
            .transpose(Some(&[0, 2, 1, 3]))?;
            let pk = MxArray::from_bfloat16(
                &deterministic_bf16((2 * prefix * 4 * D) as usize, 0x1020_3040),
                &[2, prefix, 4, D],
            )?
            .transpose(Some(&[0, 2, 1, 3]))?;
            let pv = MxArray::from_bfloat16(
                &deterministic_bf16((2 * prefix * 4 * D) as usize, 0x5060_7080),
                &[2, prefix, 4, D],
            )?
            .transpose(Some(&[0, 2, 1, 3]))?;
            let c = TileCase { q, pk, pv, nk, nv };
            let got = strict_tile_for_test(&c)?.to_float32()?;
            let expected =
                segmented_or_concat_split_for_test(&c.q, &c.pk, &c.pv, &c.nk, &c.nv, true)?
                    .to_float32()?;
            let (max_ulps, mean_ulps) = tile_error(got.as_ref(), expected.as_ref());
            assert!(
                max_ulps <= 2.0 && mean_ulps <= 0.25,
                "production layout prefix={prefix}: max {max_ulps} / mean {mean_ulps:.4} BF16 ulps"
            );
            worst.0 = worst.0.max(max_ulps);
            worst.1 = worst.1.max(mean_ulps);
            checked += 1;
            if nax_any {
                // A [B, T, H, D] view interleaves the heads of a row: the
                // tensor-op route refuses it (the production entry takes the
                // tile kernel there) ...
                assert!(
                    strict_nax_for_test(&c).is_err(),
                    "prefix={prefix}: the nax route accepted a Q with interleaved heads"
                );
                // ... and takes the contiguous [B, H, T, D] Q that RoPE
                // produces in the verify path, with the same K/V views.
                let q = MxArray::from_bfloat16(
                    &deterministic_bf16((2 * 32 * 8 * D) as usize, 0x90a0_b0c0),
                    &[2, 32, 8, D],
                )?;
                let c = TileCase {
                    q,
                    pk: c.pk,
                    pv: c.pv,
                    nk: c.nk,
                    nv: c.nv,
                };
                let nax = strict_nax_for_test(&c)?.to_float32()?;
                let expected =
                    segmented_or_concat_split_for_test(&c.q, &c.pk, &c.pv, &c.nk, &c.nv, true)?
                        .to_float32()?;
                let (max_ulps, mean_ulps) = tile_error(nax.as_ref(), expected.as_ref());
                assert!(
                    max_ulps <= 2.0 && mean_ulps <= 0.25,
                    "nax production K/V layout prefix={prefix}: max {max_ulps} / mean \
                     {mean_ulps:.4} BF16 ulps"
                );
                worst_nax.0 = worst_nax.0.max(max_ulps);
                worst_nax.1 = worst_nax.1.max(mean_ulps);
                checked_nax += 1;
            }
        }
        eprintln!(
            "tile verify: {checked} blocks within tolerance; worst max {} / mean {:.4} BF16 ulps \
             of the output magnitude",
            worst.0, worst.1
        );
        if nax_any {
            assert!(checked_nax > 0, "nax supported but no block took it");
            eprintln!(
                "nax verify: {checked_nax} blocks within tolerance; worst max {} / mean {:.4} \
                 BF16 ulps of the output magnitude",
                worst_nax.0, worst_nax.1
            );
        }
        Ok(())
    }

    /// The strict vector entry never dispatches a block kernel; the tile and
    /// tensor-op entries each dispatch their own kernel exactly once per call
    /// (plus MLX's reduction) and never the other's.
    #[test]
    #[cfg(target_os = "macos")]
    fn segmented_verify_tile_route_is_counted() -> Result<()> {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return Ok(());
        }
        const D: i64 = 256;
        let mut plan = [0u32; 5];
        if unsafe { mlx_sys::mlx_segmented_sdpa_test_tile_plan(24, 4, 8, 1008, plan.as_mut_ptr()) }
            != 1
        {
            eprintln!("SKIP tile route counters: this device cannot launch the tile kernel");
            return Ok(());
        }
        let base_k = MxArray::from_bfloat16(
            &deterministic_bf16((4 * 1100 * D) as usize, 1),
            &[1, 4, 1100, D],
        )?;
        let base_v = MxArray::from_bfloat16(
            &deterministic_bf16((4 * 1100 * D) as usize, 2),
            &[1, 4, 1100, D],
        )?;
        let c = tile_case(&base_k, &base_v, 24, 8, 1000, 3, 0)?;
        let count = |family: &std::ffi::CStr| unsafe {
            mlx_sys::mlx_test_kquant_family_count(family.as_ptr())
        };
        // Enabling the counters clears them.
        unsafe { mlx_sys::mlx_test_kquant_counting(true) };
        let tile = strict_tile_for_test(&c).and_then(|o| o.to_float32());
        let tile_counts = [
            count(c"segmented_sdpa_route_tile"),
            count(c"segmented_sdpa_verify_tile_2pass_1"),
            count(c"segmented_sdpa_2pass_2"),
        ];
        let tile_nax_counts = [
            count(c"segmented_sdpa_route_nax"),
            count(c"segmented_sdpa_verify_nax_2pass_1"),
        ];
        unsafe { mlx_sys::mlx_test_kquant_counting(false) };
        tile?;
        assert_eq!(tile_counts, [1, 1, 1], "tile route counters");
        assert_eq!(tile_nax_counts, [0, 0], "tile entry touched the nax route");
        let mut nax_plan = [0u32; 6];
        if nax_supported(24, 4, 8, 1008, &mut nax_plan) {
            unsafe { mlx_sys::mlx_test_kquant_counting(true) };
            let nax = strict_nax_for_test(&c).and_then(|o| o.to_float32());
            let nax_counts = [
                count(c"segmented_sdpa_route_nax"),
                count(c"segmented_sdpa_verify_nax_2pass_1"),
                count(c"segmented_sdpa_2pass_2"),
                count(c"segmented_sdpa_route_tile"),
                count(c"segmented_sdpa_verify_tile_2pass_1"),
            ];
            unsafe { mlx_sys::mlx_test_kquant_counting(false) };
            nax?;
            assert_eq!(nax_counts, [1, 1, 1, 0, 0], "nax route counters");
        } else {
            eprintln!("nax route unsupported on this device; tile counters only");
        }
        // Its own counting window: the vector entry never reaches a block
        // kernel.
        let (_, route) = strict_segmented_routed(&c.q, &c.pk, &c.pv, &c.nk, &c.nv)?;
        let after_vector = [
            count(c"segmented_sdpa_route_tile"),
            count(c"segmented_sdpa_verify_tile_2pass_1"),
            count(c"segmented_sdpa_route_nax"),
            count(c"segmented_sdpa_verify_nax_2pass_1"),
        ];
        assert_eq!(
            after_vector,
            [0, 0, 0, 0],
            "vector entry (route {route}) touched a block route"
        );
        Ok(())
    }

    /// The crossover selector over synthetic timings (pure, no GPU): the
    /// smallest count from which the block route stays at least as fast
    /// through the largest count; one past the largest when it never is; a
    /// win followed by a loss is not a crossover; non-positive or NaN
    /// timings lose; the result is clamped to [256, 8192].
    #[test]
    fn segmented_block_min_keys_selection_follows_timings() {
        fn select(keys: &[i32], vector: &[f64], block: &[f64]) -> i32 {
            assert_eq!(keys.len(), vector.len());
            assert_eq!(keys.len(), block.len());
            unsafe {
                mlx_sys::mlx_segmented_sdpa_test_select_block_min_keys(
                    keys.as_ptr(),
                    vector.as_ptr(),
                    block.as_ptr(),
                    keys.len(),
                )
            }
        }
        let keys = [256, 512, 1024, 2048, 4096];
        let vector = [10.0, 12.0, 20.0, 40.0, 80.0];
        // Equal at 1024, block ahead above: 2048 (a tie keeps the exact
        // vector route; the block route must win by kSegmentedBlockMinGain).
        assert_eq!(
            select(&keys, &vector, &[13.0, 14.0, 20.0, 30.0, 60.0]),
            2048
        );
        // Ahead at 1024 by less than the required gain: still 2048.
        assert_eq!(
            select(&keys, &vector, &[13.0, 14.0, 19.5, 30.0, 60.0]),
            2048
        );
        // Block ahead by the gain everywhere: the floor.
        assert_eq!(select(&keys, &vector, &[9.0, 11.0, 19.0, 30.0, 60.0]), 256);
        // Never ahead: one past the largest count.
        assert_eq!(
            select(&keys, &vector, &[11.0, 13.0, 21.0, 41.0, 81.0]),
            4097
        );
        // Ahead at 512, behind at 1024: 2048 (a win followed by a loss).
        assert_eq!(
            select(&keys, &vector, &[11.0, 11.0, 21.0, 30.0, 60.0]),
            2048
        );
        // A NaN or zero block sample is a loss at that point.
        assert_eq!(
            select(&keys, &vector, &[9.0, 11.0, f64::NAN, 30.0, 60.0]),
            2048
        );
        assert_eq!(select(&keys, &vector, &[9.0, 11.0, 19.0, 30.0, 0.0]), 4097);
        // So is a zero vector sample.
        assert_eq!(
            select(
                &keys,
                &[10.0, 12.0, 20.0, 0.0, 80.0],
                &[9.0, 11.0, 19.0, 30.0, 60.0]
            ),
            4096
        );
        // Clamp below the floor and above the ceiling.
        assert_eq!(select(&[64, 128], &[1.0, 2.0], &[0.5, 1.0]), 256);
        assert_eq!(select(&[8192, 16384], &[1.0, 2.0], &[2.0, 3.0]), 8192);
        assert_eq!(select(&[16384], &[1.0], &[0.5]), 8192);
        assert_eq!(select(&[], &[], &[]), 8192);
        assert_eq!(
            unsafe {
                mlx_sys::mlx_segmented_sdpa_test_select_block_min_keys(
                    std::ptr::null(),
                    vector.as_ptr(),
                    vector.as_ptr(),
                    keys.len(),
                )
            },
            -1
        );
    }

    /// `strict_segmented_for_test` evaluated, and the verify route its
    /// `eval_gpu` dispatched, from the bridge kernel counters.
    #[cfg(target_os = "macos")]
    fn strict_segmented_routed(
        q: &MxArray,
        pk: &MxArray,
        pv: &MxArray,
        nk: &MxArray,
        nv: &MxArray,
    ) -> Result<(napi::bindgen_prelude::Float32Array, i32)> {
        let count = |family: &std::ffi::CStr| unsafe {
            mlx_sys::mlx_test_kquant_family_count(family.as_ptr())
        };
        unsafe { mlx_sys::mlx_test_kquant_counting(true) };
        let out = strict_segmented_for_test(q, pk, pv, nk, nv).and_then(|o| o.to_float32());
        let routes = [
            c"segmented_sdpa_route_single",
            c"segmented_sdpa_route_one_pass",
            c"segmented_sdpa_route_unified",
            c"segmented_sdpa_route_split",
        ]
        .map(count);
        let verify_kernels = count(c"segmented_sdpa_verify_2pass_1");
        unsafe { mlx_sys::mlx_test_kquant_counting(false) };
        let out = out?;
        assert_eq!(
            routes.iter().sum::<u64>(),
            1,
            "one verify dispatch, routes {routes:?}"
        );
        let route = routes.iter().position(|&n| n == 1).unwrap_or(0) as i32;
        assert_eq!(
            verify_kernels,
            u64::from(route == VERIFY_UNIFIED),
            "one-call verify kernel dispatches on route {route}"
        );
        Ok((out, route))
    }

    #[cfg(target_os = "macos")]
    fn strict_segmented_for_test(
        q: &MxArray,
        pk: &MxArray,
        pv: &MxArray,
        nk: &MxArray,
        nv: &MxArray,
    ) -> Result<MxArray> {
        let handle = unsafe {
            mlx_sys::mlx_segmented_sdpa_test_forward(
                q.as_raw_ptr(),
                pk.as_raw_ptr(),
                pv.as_raw_ptr(),
                nk.as_raw_ptr(),
                nv.as_raw_ptr(),
                0.0625,
                true,
            )
        };
        MxArray::from_handle(handle, "strict one-call segmented SDPA test")
    }

    /// `[B, H, prefix, D]` view of a `[B, H, prefix + 64, D]` cache whose rows
    /// past the prefix are NaN, as the compiled verify slices its KV cache.
    #[cfg(target_os = "macos")]
    fn nan_tailed_prefix(base: &MxArray, prefix: i64) -> Result<MxArray> {
        let batch = base.shape_at(0)?;
        let heads = base.shape_at(1)?;
        let d = base.shape_at(3)?;
        let nan = MxArray::from_bfloat16(
            &vec![0x7fc0_u16; (batch * heads * 64 * d) as usize],
            &[batch, heads, 64, d],
        )?;
        let cache = MxArray::concatenate(&base.slice_axis(2, 0, prefix)?, &nan, 2)?;
        cache.eval();
        cache.slice_axis(2, 0, prefix)
    }

    #[test]
    fn prism_hadamard_paged_operands_cast_only_rotated_fp32() -> Result<()> {
        use mlx_core::quant::prism_hadamard::HadamardTransform;
        let cfg = Qwen3_5Config {
            hidden_size: 1024,
            ..tiny_cfg()
        };
        let mut attention = Qwen3_5Attention::new(&cfg)?;
        let x = MxArray::from_float32(&[0.1, -0.2, 0.3, 0.4, -0.5, 0.6], &[1, 2, 3])?;
        assert_eq!(
            attention
                .paged_attention_operand(&x, Some(DType::BFloat16))?
                .dtype()?,
            DType::Float32
        );
        let projection = QuantizedLinear::new(
            MxArray::zeros(&[64, 64], Some(DType::Uint32))?,
            MxArray::from_float16(&vec![0x3800; 64 * 8], &[64, 8])?,
            Some(MxArray::from_float16(&vec![0xb800; 64 * 8], &[64, 8])?),
            None,
            128,
            2,
            "affine".to_string(),
        )
        .with_hadamard(Some(HadamardTransform {
            signs: MxArray::from_float32(&vec![1.0; 1024], &[1024])?,
            block_size: 1024,
            gdn_permutation: None,
        }))?;
        attention.set_quantized_q_proj(projection);
        for dtype in [DType::Float16, DType::BFloat16] {
            let actual = attention.paged_attention_operand(&x, Some(dtype))?;
            assert_eq!(actual.dtype()?, dtype);
            assert_eq!(actual.shape()?.as_ref(), x.shape()?.as_ref());
            assert_eq!(
                actual.astype(DType::Float32)?.to_float32()?.as_ref(),
                x.astype(dtype)?
                    .astype(DType::Float32)?
                    .to_float32()?
                    .as_ref()
            );
        }
        let half = x.astype(DType::Float16)?;
        assert_eq!(
            attention
                .paged_attention_operand(&half, Some(DType::BFloat16))?
                .dtype()?,
            DType::Float16
        );
        assert!(attention.paged_attention_operand(&x, None).is_err());
        assert!(
            attention
                .paged_attention_operand(&x, Some(DType::Float32))
                .is_err()
        );
        Ok(())
    }

    /// Gate: a sym8 checkpoint's f32 Q/K beside a bf16 V, and a uniform f32
    /// or f16 residual stream, reach the pool as one element type, the
    /// pool's. Mutation N7 (mixed operands pass through uncast) → red;
    /// mutation F1 (uniform operands pass through uncast) → red.
    #[test]
    fn mixed_paged_operands_take_the_pool_dtype() -> Result<()> {
        let attention = Qwen3_5Attention::new(&tiny_cfg())?;
        let f32 = MxArray::from_float32(&[0.1, -0.2, 0.3, 0.4], &[1, 1, 4])?;
        let bf16 = f32.astype(DType::BFloat16)?;
        let f16 = f32.astype(DType::Float16)?;
        let (q, k, v) =
            attention.paged_attention_operands(&f32, &f32, &bf16, Some(DType::BFloat16))?;
        for operand in [&q, &k, &v] {
            assert_eq!(operand.dtype()?, DType::BFloat16);
        }
        for uniform in [&f32, &f16] {
            let (q, k, v) = attention.paged_attention_operands(
                uniform,
                uniform,
                uniform,
                Some(DType::BFloat16),
            )?;
            for operand in [&q, &k, &v] {
                assert_eq!(operand.dtype()?, DType::BFloat16, "{:?}", uniform.dtype()?);
            }
        }
        let (q, k, v) = attention.paged_attention_operands(&f32, &f32, &f32, None)?;
        for operand in [&q, &k, &v] {
            assert_eq!(operand.dtype()?, DType::Float32);
        }
        Ok(())
    }

    #[test]
    fn prism_hadamard_paged_operands_cast_for_dense_attention() -> Result<()> {
        let mut attention = Qwen3_5Attention::new(&tiny_cfg())?;
        let x = MxArray::from_float32(&[0.1, -0.2, 0.3, 0.4], &[1, 1, 4])?;
        assert_eq!(
            attention.prism_hadamard_sites(),
            (false, false, false, false)
        );
        attention.set_prism_model(true);
        for dtype in [DType::Float16, DType::BFloat16] {
            let actual = attention.paged_attention_operand(&x, Some(dtype))?;
            assert_eq!(actual.dtype()?, dtype);
            assert_eq!(actual.shape()?.as_ref(), x.shape()?.as_ref());
            assert_eq!(
                actual.astype(DType::Float32)?.to_float32()?.as_ref(),
                x.astype(dtype)?
                    .astype(DType::Float32)?
                    .to_float32()?
                    .as_ref()
            );
            let half = x.astype(dtype)?;
            assert_eq!(
                attention
                    .paged_attention_operand(&half, Some(dtype))?
                    .as_raw_ptr(),
                half.as_raw_ptr()
            );
        }
        assert!(attention.paged_attention_operand(&x, None).is_err());
        assert!(
            attention
                .paged_attention_operand(&x, Some(DType::Float32))
                .is_err()
        );
        attention.set_prism_model(false);
        assert_eq!(
            attention
                .paged_attention_operand(&x, Some(DType::BFloat16))?
                .as_raw_ptr(),
            x.as_raw_ptr()
        );
        Ok(())
    }

    pub(super) fn tiny_cfg() -> Qwen3_5Config {
        Qwen3_5Config {
            rope_scaling: None,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            vocab_size: 32,
            hidden_size: 32,
            num_layers: 1,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 64,
            rms_norm_eps: 1e-6,
            head_dim: 8,
            tie_word_embeddings: true,
            attention_bias: false,
            max_position_embeddings: 128,
            pad_token_id: 0,
            eos_token_id: 0,
            bos_token_id: 0,
            linear_num_value_heads: 4,
            linear_num_key_heads: 2,
            linear_key_head_dim: 8,
            linear_value_head_dim: 8,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 4,
            partial_rotary_factor: 0.5,
            rope_theta: 100_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
        }
    }

    #[test]
    fn temporal_rope_matches_axis0() {
        let mut cfg = tiny_cfg();
        cfg.head_dim = 16;
        cfg.partial_rotary_factor = 0.5; // rope_dims = 8 -> half_dim = 4
        let mut attn = Qwen3_5Attention::new(&cfg).unwrap();
        attn.init_mrope(
            vec![2, 1, 1],
            cfg.rope_theta,
            cfg.max_position_embeddings,
            cfg.rope_dims(),
            &RopeScaling::default(),
        )
        .unwrap();

        let batch = 2i64;
        let seq_len = 6i64;
        let hidden = cfg.hidden_size as i64;
        let x_data: Vec<f32> = (0..(batch * seq_len * hidden) as usize)
            .map(|i| ((i as f32) * 0.053).sin() * 0.4)
            .collect();
        let x = MxArray::from_float32(&x_data, &[batch, seq_len, hidden]).unwrap();

        // Spatial 3D position_ids [3, B, T]: axes 1 & 2 diverge from axis 0 on image tokens.
        let axis0: Vec<i32> = vec![
            0, 1, 2, 2, 2, 5, // row 0
            0, 1, 1, 1, 1, 4, // row 1
        ];
        let axis1: Vec<i32> = vec![
            0, 1, 2, 3, 4, 5, // row 0
            0, 1, 2, 3, 4, 4, // row 1
        ];
        let axis2: Vec<i32> = vec![
            0, 1, 2, 4, 7, 5, // row 0
            0, 1, 5, 6, 7, 4, // row 1
        ];
        let mut spatial_flat = Vec::with_capacity(3 * (batch * seq_len) as usize);
        spatial_flat.extend_from_slice(&axis0);
        spatial_flat.extend_from_slice(&axis1);
        spatial_flat.extend_from_slice(&axis2);
        let pos_spatial = MxArray::from_int32(&spatial_flat, &[3, batch, seq_len]).unwrap();

        let mut axis0_flat = Vec::with_capacity(3 * (batch * seq_len) as usize);
        axis0_flat.extend_from_slice(&axis0);
        axis0_flat.extend_from_slice(&axis0);
        axis0_flat.extend_from_slice(&axis0);
        let pos_axis0 = MxArray::from_int32(&axis0_flat, &[3, batch, seq_len]).unwrap();

        // In default MRoPE mode, differing axes 1 & 2 produce a distinct output.
        let mrope_spatial = attn
            .forward(&x, None, None, Some(&pos_spatial))
            .unwrap()
            .to_float32()
            .unwrap();
        let mrope_axis0 = attn
            .forward(&x, None, None, Some(&pos_axis0))
            .unwrap()
            .to_float32()
            .unwrap();
        let mrope_diff = mrope_spatial
            .as_ref()
            .iter()
            .zip(mrope_axis0.as_ref())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            mrope_diff > 1e-4,
            "expected MRoPE to depend on spatial axes 1 & 2, got max_diff={mrope_diff}"
        );

        // In Temporal mode, spatial axes 1 & 2 are ignored: output and cached rotated K
        // match [pos0, pos0, pos0] identically.
        attn.set_rope_mode(RopeMode::Temporal);
        let mut kv_spatial = KVCache::new();
        let mut kv_axis0 = KVCache::new();
        let temp_spatial = attn
            .forward(&x, None, Some(&mut kv_spatial), Some(&pos_spatial))
            .unwrap()
            .to_float32()
            .unwrap();
        let temp_axis0 = attn
            .forward(&x, None, Some(&mut kv_axis0), Some(&pos_axis0))
            .unwrap()
            .to_float32()
            .unwrap();

        let out_diff = temp_spatial
            .as_ref()
            .iter()
            .zip(temp_axis0.as_ref())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            out_diff < 1e-6,
            "Temporal RoPE output mismatch vs [pos0, pos0, pos0]: max_diff={out_diff}"
        );

        let k_spatial = kv_spatial
            .keys_ref()
            .unwrap()
            .slice_axis(2, 0, seq_len)
            .unwrap()
            .to_float32()
            .unwrap();
        let k_axis0 = kv_axis0
            .keys_ref()
            .unwrap()
            .slice_axis(2, 0, seq_len)
            .unwrap()
            .to_float32()
            .unwrap();
        let k_diff = k_spatial
            .as_ref()
            .iter()
            .zip(k_axis0.as_ref())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            k_diff < 1e-6,
            "Temporal RoPE cached K mismatch vs [pos0, pos0, pos0]: max_diff={k_diff}"
        );

        // Text-only positions (all 3 axes equal) match MRoPE identically.
        let text_diff = temp_axis0
            .as_ref()
            .iter()
            .zip(mrope_axis0.as_ref())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            text_diff < 1e-6,
            "Text-only positions should match between Temporal and MRoPE: max_diff={text_diff}"
        );
    }
    /// 4-token forward (chunk) and another with 4 single-token forwards
    /// (stepwise), then runs the same probe token through both caches and
    /// compares the outputs.
    ///
    /// `fast::rope` varies the rotation position along axis -2 of its
    /// input. The scalar-offset arm used to rope on `[B, T, H, D]`, which
    /// rotates along the HEAD axis: in the 4-token chunk every token got
    /// the same angle (`offset + head_index`), while the stepwise path got
    /// per-token angles — so the two caches held O(1)-different keys and
    /// the probe outputs diverged (observed max_abs_diff 0.053 with this
    /// setup, vs 1.4e-4 with the fix). With the rotation on `[B, H, T, D]`
    /// the caches agree and the probe outputs match to f32-kernel noise.
    ///
    /// Everything is f32 on purpose: f32 matmuls take the non-NAX Metal
    /// path on gen-17 GPUs, so this test isolates rope-layout semantics
    /// from the half-precision NAX GEMM issues that poison bf16
    /// chunk-vs-stepwise comparisons on M5 hosts (see cleanup-G report).
    #[test]
    fn scalar_rope_rotates_along_token_axis() -> Result<()> {
        let cfg = tiny_cfg();
        let mut attn = Qwen3_5Attention::new(&cfg)?;

        let h = cfg.num_heads as i64;
        let d = cfg.head_dim as i64;
        let hidden = cfg.hidden_size as i64;
        let kv = cfg.num_kv_heads as i64;

        // Deterministic weights, scaled small so multi-layer products stay
        // O(1) in f32.
        let q_w: Vec<f32> = (0..(2 * h * d * hidden))
            .map(|i| ((i as f32) * 0.7391).sin() * 0.2)
            .collect();
        let k_w: Vec<f32> = (0..(kv * d * hidden))
            .map(|i| ((i as f32) * 0.5711 + 1.0).sin() * 0.2)
            .collect();
        let v_w: Vec<f32> = (0..(kv * d * hidden))
            .map(|i| ((i as f32) * 0.9173 + 2.0).sin() * 0.2)
            .collect();
        let o_w: Vec<f32> = (0..(hidden * h * d))
            .map(|i| ((i as f32) * 0.6133 + 3.0).sin() * 0.2)
            .collect();
        attn.set_q_proj_weight(&MxArray::from_float32(&q_w, &[2 * h * d, hidden])?)?;
        attn.set_k_proj_weight(&MxArray::from_float32(&k_w, &[kv * d, hidden])?)?;
        attn.set_v_proj_weight(&MxArray::from_float32(&v_w, &[kv * d, hidden])?)?;
        attn.set_o_proj_weight(&MxArray::from_float32(&o_w, &[hidden, h * d])?)?;

        let x_vals: Vec<f32> = (0..(4 * hidden))
            .map(|i| ((i as f32) * 0.8317).sin())
            .collect();
        let probe_vals: Vec<f32> = (0..hidden)
            .map(|i| ((i as f32) * 0.3719 + 5.0).sin())
            .collect();
        let probe = MxArray::from_float32(&probe_vals, &[1, 1, hidden])?;

        // Chunk prefill: one 4-token forward.
        let mut cache_chunk = KVCache::new();
        let x_full = MxArray::from_float32(&x_vals, &[1, 4, hidden])?;
        let _ = attn.forward(&x_full, None, Some(&mut cache_chunk), None)?;
        assert_eq!(cache_chunk.get_offset(), 4);

        // Stepwise prefill: four 1-token forwards.
        let mut cache_step = KVCache::new();
        for t in 0..4usize {
            let x_t = MxArray::from_float32(
                &x_vals[t * hidden as usize..(t + 1) * hidden as usize],
                &[1, 1, hidden],
            )?;
            let _ = attn.forward(&x_t, None, Some(&mut cache_step), None)?;
        }
        assert_eq!(cache_step.get_offset(), 4);

        // Same probe token through both caches.
        let out_chunk = attn.forward(&probe, None, Some(&mut cache_chunk), None)?;
        let out_step = attn.forward(&probe, None, Some(&mut cache_step), None)?;

        let a = out_chunk.to_float32()?;
        let b = out_step.to_float32()?;
        assert_eq!(a.len(), b.len());
        let mut max_diff = 0.0f32;
        for (x, y) in a.iter().zip(b.iter()) {
            max_diff = max_diff.max((x - y).abs());
        }
        // Observed ~1.4e-4 with the fix (chunk vs stepwise runs different
        // f32 GEMM/GEMV kernels and softmax reduction orders); the broken
        // head-axis rotation produced ~0.9. 1e-3 sits three orders of
        // magnitude below the failure signal.
        assert!(
            max_diff < 1e-3,
            "chunk-prefilled and stepwise-prefilled caches disagree \
             (max_abs_diff={max_diff}); scalar RoPE is not rotating along \
             the token axis"
        );
        Ok(())
    }

    /// Builds two `Qwen3_5Attention`s from byte-identical q/k/v/o weights:
    /// one with `finalize_q_gate_block()` called (block-order fast path in
    /// `project_q_gate`) and one without (the pre-fix per-head
    /// reshape+slice fallback). Asserts `forward()` produces numerically
    /// identical output on both — proving the q_proj row reorder is a pure
    /// layout change with no effect on the computed queries/gate values.
    #[test]
    fn q_gate_block_split_matches_unfused_fallback() -> Result<()> {
        let cfg = tiny_cfg();
        let mut fast = Qwen3_5Attention::new(&cfg)?;
        let mut slow = Qwen3_5Attention::new(&cfg)?;

        let h = cfg.num_heads as i64;
        let d = cfg.head_dim as i64;
        let hidden = cfg.hidden_size as i64;
        let kv = cfg.num_kv_heads as i64;

        // Deterministic, distinct-per-element weights (iota-derived) so any
        // column-reorder bug shows up as a numeric mismatch rather than
        // hiding behind a symmetric weight matrix.
        let q_w: Vec<f32> = (0..(2 * h * d * hidden))
            .map(|i| (i as f32) * 0.001)
            .collect();
        let k_w: Vec<f32> = (0..(kv * d * hidden))
            .map(|i| (i as f32) * 0.001 + 1.0)
            .collect();
        let v_w: Vec<f32> = (0..(kv * d * hidden))
            .map(|i| (i as f32) * 0.001 + 2.0)
            .collect();
        let o_w: Vec<f32> = (0..(hidden * h * d))
            .map(|i| (i as f32) * 0.001 + 3.0)
            .collect();

        let q_weight = MxArray::from_float32(&q_w, &[2 * h * d, hidden])?;
        let k_weight = MxArray::from_float32(&k_w, &[kv * d, hidden])?;
        let v_weight = MxArray::from_float32(&v_w, &[kv * d, hidden])?;
        let o_weight = MxArray::from_float32(&o_w, &[hidden, h * d])?;

        for attn in [&mut fast, &mut slow] {
            attn.set_q_proj_weight(&q_weight)?;
            attn.set_k_proj_weight(&k_weight)?;
            attn.set_v_proj_weight(&v_weight)?;
            attn.set_o_proj_weight(&o_weight)?;
        }
        fast.finalize_q_gate_block()?;
        // `slow` intentionally left un-finalized: `q_gate_block_t` stays
        // `None`, exercising the pre-fix per-head reshape+slice path.
        assert!(slow.q_gate_block_t.is_none());
        assert!(fast.q_gate_block_t.is_some());

        let x_data: Vec<f32> = (0..(2 * hidden))
            .map(|i| ((i as f32) * 0.01).sin())
            .collect();
        let x = MxArray::from_float32(&x_data, &[1, 2, hidden])?;

        let out_fast = fast.forward(&x, None, None, None)?;
        let out_slow = slow.forward(&x, None, None, None)?;

        let got = out_fast.to_float32()?;
        let want = out_slow.to_float32()?;
        assert_eq!(got.len(), want.len());
        // Empirically bit-identical (both paths compute the same per-column
        // dot products, just via differently-ordered matmul calls); keep a
        // tight-but-nonzero epsilon so the test isn't brittle to a future
        // MLX GEMM version choosing different tiling.
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (g - w).abs() < 1e-6,
                "mismatch at element {i}: fast={g} slow={w}"
            );
        }
        Ok(())
    }

    /// Same parity check as `q_gate_block_split_matches_unfused_fallback`,
    /// but WITH a q_proj bias loaded. This exercises the two bias-only
    /// branches the no-bias test above never reaches: the
    /// `q_lin.get_bias() => Some(b)` bias reorder in `finalize_q_gate_block`
    /// and the `Some(bias) => x.addmm(bias, ...)` fast path in
    /// `project_q_gate`. `Linear::set_bias` accepts a bias regardless of
    /// `attention_bias`, so the same tiny config is reused.
    #[test]
    fn q_gate_block_split_matches_unfused_fallback_with_bias() -> Result<()> {
        let cfg = tiny_cfg();
        let mut fast = Qwen3_5Attention::new(&cfg)?;
        let mut slow = Qwen3_5Attention::new(&cfg)?;

        let h = cfg.num_heads as i64;
        let d = cfg.head_dim as i64;
        let hidden = cfg.hidden_size as i64;
        let kv = cfg.num_kv_heads as i64;

        // Byte-identical iota-derived weights, same as the no-bias test.
        let q_w: Vec<f32> = (0..(2 * h * d * hidden))
            .map(|i| (i as f32) * 0.001)
            .collect();
        let k_w: Vec<f32> = (0..(kv * d * hidden))
            .map(|i| (i as f32) * 0.001 + 1.0)
            .collect();
        let v_w: Vec<f32> = (0..(kv * d * hidden))
            .map(|i| (i as f32) * 0.001 + 2.0)
            .collect();
        let o_w: Vec<f32> = (0..(hidden * h * d))
            .map(|i| (i as f32) * 0.001 + 3.0)
            .collect();
        // Distinct iota-derived q_proj bias, per-head-interleaved `[2*H*D]`
        // to match the checkpoint column order `finalize_q_gate_block`
        // reorders. Nonzero + distinct-per-element so a bias-reorder bug
        // surfaces as a numeric mismatch.
        let q_b: Vec<f32> = (0..(2 * h * d)).map(|i| (i as f32) * 0.01 + 4.0).collect();

        let q_weight = MxArray::from_float32(&q_w, &[2 * h * d, hidden])?;
        let k_weight = MxArray::from_float32(&k_w, &[kv * d, hidden])?;
        let v_weight = MxArray::from_float32(&v_w, &[kv * d, hidden])?;
        let o_weight = MxArray::from_float32(&o_w, &[hidden, h * d])?;
        let q_bias = MxArray::from_float32(&q_b, &[2 * h * d])?;

        for attn in [&mut fast, &mut slow] {
            attn.set_q_proj_weight(&q_weight)?;
            attn.set_k_proj_weight(&k_weight)?;
            attn.set_v_proj_weight(&v_weight)?;
            attn.set_o_proj_weight(&o_weight)?;
            // Load the q_proj bias BEFORE finalize: every q_proj setter
            // invalidates the block cache to `None`, so `finalize` must run
            // last to snapshot both the weight and the bias (matches the
            // production load order).
            attn.set_q_proj_bias(Some(&q_bias))?;
        }
        fast.finalize_q_gate_block()?;
        // `slow` intentionally left un-finalized: exercises the per-head
        // reshape+slice fallback (with `Linear::forward`'s own bias add).
        assert!(slow.q_gate_block_t.is_none());
        assert!(fast.q_gate_block_t.is_some());
        // Proves the bias-reorder branch actually ran (vs. silently taking
        // the `None` arm): `q_gate_block_bias` is populated only when
        // `q_proj` has a bias to reorder.
        assert!(
            fast.q_gate_block_bias.is_some(),
            "finalize_q_gate_block should have reordered the q_proj bias"
        );

        let x_data: Vec<f32> = (0..(2 * hidden))
            .map(|i| ((i as f32) * 0.01).sin())
            .collect();
        let x = MxArray::from_float32(&x_data, &[1, 2, hidden])?;

        let out_fast = fast.forward(&x, None, None, None)?;
        let out_slow = slow.forward(&x, None, None, None)?;

        let got = out_fast.to_float32()?;
        let want = out_slow.to_float32()?;
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (g - w).abs() < 1e-6,
                "mismatch at element {i}: fast={g} slow={w}"
            );
        }
        Ok(())
    }

    fn quantize_affine(weight: &MxArray) -> Result<(MxArray, MxArray, MxArray)> {
        let mut out_q: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_s: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_b: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let ok = unsafe {
            mlx_sys::mlx_quantize(
                weight.as_raw_ptr(),
                32,
                4,
                c"affine".as_ptr(),
                &mut out_q,
                &mut out_s,
                &mut out_b,
            )
        };
        if !ok {
            return Err(Error::from_reason("mlx_quantize affine failed"));
        }
        Ok((
            MxArray::from_handle(out_q, "q_gate_test_weight")?,
            MxArray::from_handle(out_s, "q_gate_test_scales")?,
            MxArray::from_handle(out_b, "q_gate_test_biases")?,
        ))
    }

    #[test]
    fn affine_quantized_q_gate_block_matches_native_h4_with_bias() -> Result<()> {
        let cfg = tiny_cfg();
        assert!(
            cfg.num_heads > 1,
            "fixture must cover the multi-head permutation"
        );
        let h = cfg.num_heads as i64;
        let d = cfg.head_dim as i64;
        let hidden = cfg.hidden_size as i64;
        let rows = 2 * h * d;

        let dense_values = (0..rows * hidden)
            .map(|i| ((i as f32) * 0.017 + 0.3).sin() * 0.5)
            .collect::<Vec<_>>();
        let dense =
            MxArray::from_float32(&dense_values, &[rows, hidden])?.astype(DType::BFloat16)?;
        let (weight, scales, quant_biases) = quantize_affine(&dense)?;
        let additive_values = (0..rows)
            .map(|i| ((i as f32) * 0.031 - 0.2).cos() * 0.1)
            .collect::<Vec<_>>();
        let additive_bias =
            MxArray::from_float32(&additive_values, &[rows])?.astype(DType::BFloat16)?;

        let make_q_proj = || {
            QuantizedLinear::new(
                weight.clone(),
                scales.clone(),
                Some(quant_biases.clone()),
                Some(additive_bias.clone()),
                32,
                4,
                mlx_core::models::quantized_linear::DEFAULT_QUANT_MODE.to_string(),
            )
        };
        let mut block = Qwen3_5Attention::new(&cfg)?;
        let mut native = Qwen3_5Attention::new(&cfg)?;
        block.set_quantized_q_proj(make_q_proj());
        native.set_quantized_q_proj(make_q_proj());
        let block_original_weight = block.get_q_proj_weight().as_raw_ptr();
        let native_original_weight = native.get_q_proj_weight().as_raw_ptr();

        block.finalize_q_gate_block()?;
        // The independent reference keeps its original unfinalized layout.
        assert!(block.q_proj.has_q_gate_block_layout());
        assert!(!native.q_proj.has_q_gate_block_layout());
        assert!(
            block.q_gate_block_t.is_none(),
            "quantized block order must replace operands, not retain a dense cache"
        );
        assert_ne!(
            block.get_q_proj_weight().as_raw_ptr(),
            block_original_weight
        );
        assert_eq!(
            native.get_q_proj_weight().as_raw_ptr(),
            native_original_weight
        );

        let x_values = (0..2 * hidden)
            .map(|i| ((i as f32) * 0.023 + 0.7).sin())
            .collect::<Vec<_>>();
        let x = MxArray::from_float32(&x_values, &[1, 2, hidden])?.astype(DType::BFloat16)?;
        let (block_q, block_gate) = block.project_q_gate(&x, 1, 2)?;
        let (native_q, native_gate) = native.project_q_gate(&x, 1, 2)?;
        MxArray::eval_arrays(&[&block_q, &block_gate, &native_q, &native_gate])?;
        assert_eq!(
            block_q.to_uint16_native()?,
            native_q.to_uint16_native()?,
            "block-order affine queries must be bit-identical to native per-head splitting"
        );
        assert_eq!(
            block_gate.to_uint16_native()?,
            native_gate.to_uint16_native()?,
            "block-order affine gates must be bit-identical to native per-head splitting"
        );
        Ok(())
    }

    #[test]
    fn mixed_projection_dense_attention_hook_preserves_q_gate_and_kv_views() -> Result<()> {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return Ok(());
        }
        let mut cfg = tiny_cfg();
        cfg.hidden_size = 1024;
        cfg.head_dim = 64;
        cfg.num_heads = 4;
        cfg.num_kv_heads = 2;
        let make = |n: i64, seed: u32| -> Result<QuantizedLinear> {
            let k = 1024;
            let mut state = seed;
            let mut next = || {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                state
            };
            let w = (0..n * k / 8).map(|_| next()).collect::<Vec<_>>();
            let scales = (0..n * k / 16)
                .map(|_| (next() % 48 + 1) as u8)
                .collect::<Vec<_>>();
            let biases = vec![0x1800u16; (n * k / 128) as usize];
            let mut q = QuantizedLinear::new(
                MxArray::from_uint32(&w, &[n, k / 8])?,
                MxArray::from_uint8(&scales, &[n, k / 16])?,
                Some(MxArray::from_float16(&biases, &[n, k / 128])?),
                None,
                32,
                4,
                "q4k".to_string(),
            );
            assert!(q.tile_kquant_layout()?);
            Ok(q)
        };
        for merged_kv in [false, true] {
            let mut attention = Qwen3_5Attention::new(&cfg)?;
            attention.set_quantized_q_proj(make(512, 17)?);
            attention.set_quantized_k_proj(make(128, 23)?);
            attention.set_quantized_v_proj(make(128, 29)?);
            attention.finalize_q_gate_block()?;
            if merged_kv {
                attention.finalize_kv_proj()?;
            }
            let x = MxArray::from_float32(
                &(0..8192)
                    .map(|i| ((i as f32) * 0.017).sin())
                    .collect::<Vec<_>>(),
                &[1, 8, 1024],
            )?
            .astype(DType::BFloat16)?;
            let (q, g, k, v) = attention.project_mixer(&x, 1, 8)?;
            let (rq, rg) = attention.project_q_gate(&x, 1, 8)?;
            let (rk, rv) = attention.project_kv(&x)?;
            MxArray::eval_arrays(&[&q, &g, &k, &v, &rq, &rg, &rk, &rv])?;
            for (actual, expected) in [(&q, &rq), (&g, &rg), (&k, &rk), (&v, &rv)] {
                assert_eq!(actual.shape()?.as_ref(), expected.shape()?.as_ref());
                assert_eq!(actual.to_uint16_native()?, expected.to_uint16_native()?);
            }
        }
        Ok(())
    }

    #[test]
    fn q4k_quantized_q_gate_block_matches_native_h4_with_bias() -> Result<()> {
        use mlx_core::utils::gguf_kquant::{KQuantFormat, KQuantScales, repack_kquant};

        let mut cfg = tiny_cfg();
        cfg.hidden_size = 256;
        cfg.head_dim = 32;
        cfg.num_heads = 4;
        cfg.num_kv_heads = 2;
        cfg.intermediate_size = 512;
        let h = cfg.num_heads as i64;
        let d = cfg.head_dim as i64;
        let hidden = cfg.hidden_size as i64;
        let rows = 2 * h * d;
        let format = KQuantFormat::Q4K;

        // One deterministic ggml Q4_K block per output row. Repack through the
        // same importer as a UD GGUF; keep d/dmin small and finite so the M=2
        // qmv_wide comparison is numerically well-conditioned.
        let mut state = 0x5147_4b21u64;
        let mut blocks = (0..rows as usize * format.block_bytes())
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 33) as u8
            })
            .collect::<Vec<_>>();
        for row in 0..rows as usize {
            let base = row * format.block_bytes();
            blocks[base] = 0x00;
            blocks[base + 1] = 0x24; // d = f16 0.015625
            blocks[base + 2] = 0x00;
            blocks[base + 3] = 0x20; // dmin = f16 0.0078125
        }
        let packed = repack_kquant(format, &blocks, rows as usize, hidden as usize)?;
        let weight = MxArray::from_uint32(
            &packed.weight,
            &[rows, format.weight_cols(hidden as usize) as i64],
        )?;
        let scales = match &packed.scales {
            KQuantScales::Unsigned(values) => {
                MxArray::from_uint8(values, &[rows, format.scales_cols(hidden as usize) as i64])?
            }
            KQuantScales::Signed(_) => panic!("Q4_K scales must be unsigned"),
        };
        let quant_biases = MxArray::from_float16(
            &packed.biases,
            &[rows, format.biases_cols(hidden as usize) as i64],
        )?;
        let additive_values = (0..rows)
            .map(|i| ((i as f32) * 0.031 - 0.2).cos() * 0.1)
            .collect::<Vec<_>>();
        let additive_bias =
            MxArray::from_float32(&additive_values, &[rows])?.astype(DType::BFloat16)?;

        let make_q_proj = || {
            QuantizedLinear::new(
                weight.clone(),
                scales.clone(),
                Some(quant_biases.clone()),
                Some(additive_bias.clone()),
                32,
                4,
                "q4k".to_string(),
            )
        };
        let mut block = Qwen3_5Attention::new(&cfg)?;
        let mut native = Qwen3_5Attention::new(&cfg)?;
        block.set_quantized_q_proj(make_q_proj());
        native.set_quantized_q_proj(make_q_proj());
        block.finalize_q_gate_block()?;
        // The independent reference keeps its original unfinalized layout.
        assert!(block.q_proj.has_q_gate_block_layout());
        assert!(!native.q_proj.has_q_gate_block_layout());
        assert!(block.q_gate_block_t.is_none());

        let x_values = (0..2 * hidden)
            .map(|i| ((i as f32) * 0.023 + 0.7).sin())
            .collect::<Vec<_>>();
        let x = MxArray::from_float32(&x_values, &[1, 2, hidden])?.astype(DType::BFloat16)?;
        let (block_q, block_gate) = block.project_q_gate(&x, 1, 2)?;
        let (native_q, native_gate) = native.project_q_gate(&x, 1, 2)?;
        MxArray::eval_arrays(&[&block_q, &block_gate, &native_q, &native_gate])?;
        assert_eq!(
            block_q.to_uint16_native()?,
            native_q.to_uint16_native()?,
            "block-order Q4_K queries must be bit-identical to native per-head splitting"
        );
        assert_eq!(
            block_gate.to_uint16_native()?,
            native_gate.to_uint16_native()?,
            "block-order Q4_K gates must be bit-identical to native per-head splitting"
        );
        Ok(())
    }

    /// The 27B target attention geometry for the YaRN gates.
    fn yarn_cfg(max_context: Option<u32>) -> Qwen3_5Config {
        let mut cfg = tiny_cfg();
        cfg.head_dim = 256;
        cfg.num_heads = 16;
        cfg.num_kv_heads = 2;
        cfg.partial_rotary_factor = 0.25;
        cfg.rope_theta = 10_000_000.0;
        cfg.max_position_embeddings = 262_144;
        cfg.rope_scaling = Some(
            RopeScaling::served_for("Qwen3.5", 262_144, RopeScaling::default(), max_context)
                .unwrap(),
        );
        cfg
    }

    fn bits_of(array: &MxArray) -> Vec<u32> {
        array
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect()
    }

    /// Gate: at or below the native window the attention keeps today's RoPE
    /// kernel. Mutation: `<` at the native window in
    /// `served_for` → red (262,144 turns YaRN on).
    #[test]
    fn below_native_attention_is_bit_equal() -> Result<()> {
        let x = MxArray::random_normal(&[1, 16, 3, 256], 0.0, 1.0, Some(DType::BFloat16))?;
        for max_context in [None, Some(102_400), Some(262_144)] {
            let cfg = yarn_cfg(max_context);
            assert_eq!(cfg.scaling(), RopeScaling::default(), "{max_context:?}");
            let mut attn = Qwen3_5Attention::new(&cfg)?;
            attn.q_norm
                .set_weight(&MxArray::ones(&[256], Some(DType::BFloat16))?)?;
            attn.k_norm
                .set_weight(&MxArray::ones(&[256], Some(DType::BFloat16))?)?;
            assert!(!attn.rope.is_scaled(), "{max_context:?}");
            let direct = MxArray::from_handle(
                unsafe { mlx_sys::mlx_fast_rope(x.as_raw_ptr(), 64, false, 1e7, 1.0, 7) },
                "rope",
            )?;
            assert_eq!(bits_of(&attn.rope.forward(&x, Some(7))?), bits_of(&direct));
        }
        Ok(())
    }

    /// Image rows take the target's YaRN table and factor on every M-RoPE
    /// axis (Splash `ROPE_BUILD_TABLES`); without YaRN `init_mrope` is
    /// `MultimodalRoPE::new` bit for bit. Mutation: `init_mrope` ignores
    /// the scaling → red.
    #[test]
    fn mrope_takes_the_yarn_table() -> Result<()> {
        let section = vec![11, 11, 10];
        let positions: Vec<i32> = (0..3).flat_map(|_| [0, 3, 4093]).collect();
        let position_ids = MxArray::from_int32(&positions, &[3, 1, 3])?;
        let x = MxArray::zeros(&[1, 1, 3, 64], Some(DType::Float32))?;

        let scaling = yarn_cfg(Some(409_600)).scaling();
        let mut attn = Qwen3_5Attention::new(&yarn_cfg(Some(409_600)))?;
        attn.init_mrope(section.clone(), 1e7, 262_144, 64, &scaling)?;
        let (cos, sin) = attn.mrope.as_ref().unwrap().forward(&x, &position_ids)?;
        let inverse = rotary_inverse_frequencies(1e7, 32, &scaling)?;
        let factor = scaling.attention_factor();
        let reference =
            MultimodalRoPE::with_inverse_frequencies(64, section.clone(), &inverse, factor)?;
        let (want_cos, want_sin) = reference.forward(&x, &position_ids)?;
        assert_eq!(bits_of(&cos), bits_of(&want_cos));
        assert_eq!(bits_of(&sin), bits_of(&want_sin));
        // The f32 matmul of the angles is not exact on every GPU: the
        // small positions only, at its precision.
        let (cos, sin) = (cos.to_float32()?, sin.to_float32()?);
        assert_eq!(cos.len(), 3 * 3 * 64);
        for axis in 0..3 {
            for (t, position) in [0f32, 3.0].into_iter().enumerate() {
                for dim in 0..64 {
                    let angle = f64::from(inverse[dim % 32] * position);
                    let index = (axis * 3 + t) * 64 + dim;
                    let factor = f64::from(factor);
                    for (got, want) in [
                        (cos[index], angle.cos() * factor),
                        (sin[index], angle.sin() * factor),
                    ] {
                        assert!(
                            (f64::from(got) - want).abs() <= 3e-3,
                            "axis {axis} t {t} dim {dim}: {got} vs {want}"
                        );
                    }
                }
            }
        }

        let mut plain = Qwen3_5Attention::new(&yarn_cfg(None))?;
        plain.init_mrope(section.clone(), 1e7, 262_144, 64, &RopeScaling::default())?;
        let reference = MultimodalRoPE::new(64, 262_144, Some(1e7), section)?;
        let (a_cos, a_sin) = plain.mrope.as_ref().unwrap().forward(&x, &position_ids)?;
        let (b_cos, b_sin) = reference.forward(&x, &position_ids)?;
        assert_eq!(bits_of(&a_cos), bits_of(&b_cos));
        assert_eq!(bits_of(&a_sin), bits_of(&b_sin));
        Ok(())
    }

    /// `n` values uniform in ±1 from `seed`; with `outlier`, dimension
    /// `(row · 37) % dim` of each `dim`-wide row times 60.
    #[cfg(target_os = "macos")]
    fn paged_attend_values(n: usize, dim: usize, seed: u32, outlier: bool) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(11);
        (0..n)
            .map(|i| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let value = ((state >> 8) % 2001) as f32 / 1000.0 - 1.0;
                let row = i / dim;
                if outlier && i % dim == (row * 37) % dim {
                    value * 60.0
                } else {
                    value
                }
            })
            .collect()
    }

    #[cfg(target_os = "macos")]
    fn bf16_array(values: &[f32], shape: &[i64]) -> MxArray {
        MxArray::from_float32(values, shape)
            .and_then(|a| a.astype(DType::BFloat16))
            .expect("bf16 array")
    }

    #[cfg(target_os = "macos")]
    fn f32_values(array: &MxArray) -> Vec<f32> {
        array
            .astype(DType::Float32)
            .and_then(|a| a.to_float32())
            .expect("f32 values")
            .to_vec()
    }

    /// Layer 0's first `n` stored rows of `pool` over the block `ids` as f64
    /// `[Hkv][n][D]` (an int8 row times its scale, exactly).
    #[cfg(target_os = "macos")]
    fn stored_rows(
        pool: &mlx_paged_attn::LayerKVPool,
        ids: &[u32],
        n: usize,
        hkv: usize,
        d: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        let read = |raw: std::result::Result<*mut mlx_sys::mlx_array, String>| {
            f32_values(&MxArray::from_handle(raw.expect("pool plane"), "pool plane").unwrap())
        };
        let int8 = pool.cache_dtype() == mlx_paged_attn::metal::MetalDtype::Int8;
        let (x, bs) = (if int8 { 16 } else { 8 }, pool.config().block_size as usize);
        let k = read(pool.key_cache_array_raw(0));
        let v = read(pool.value_cache_array_raw(0));
        let (ks, vs) = if int8 {
            (
                read(pool.key_scale_array_raw(0)),
                read(pool.value_scale_array_raw(0)),
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let mut keys = vec![0f64; hkv * n * d];
        let mut values = vec![0f64; hkv * n * d];
        for h in 0..hkv {
            for t in 0..n {
                let block = ids[t / bs] as usize;
                let slot = t % bs;
                let scale = |plane: &[f32]| {
                    if int8 {
                        f64::from(plane[(block * hkv + h) * bs + slot])
                    } else {
                        1.0
                    }
                };
                for dim in 0..d {
                    let ki = (((block * hkv + h) * (d / x) + dim / x) * bs + slot) * x + dim % x;
                    let vi = ((block * hkv + h) * d + dim) * bs + slot;
                    keys[(h * n + t) * d + dim] = f64::from(k[ki]) * scale(&ks);
                    values[(h * n + t) * d + dim] = f64::from(v[vi]) * scale(&vs);
                }
            }
        }
        (keys, values)
    }

    /// The worst error of `got` `[rows, Hq, D]` over Splash's `checkOutput`
    /// bound (`mass[d] / 256 + ulp_bf16(ref)`) against an f64 softmax of
    /// `q` at `committed` over the stored rows `keys` / `values`
    /// `[Hkv][visible][D]`.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    fn worst_of_bound(
        got: &[f32],
        q: &[f32],
        keys: &[f64],
        values: &[f64],
        committed: usize,
        rows: usize,
        (hq, hkv, d): (usize, usize, usize),
        scale: f32,
    ) -> f64 {
        let visible = committed + rows;
        let mut worst = 0f64;
        for row in 0..rows {
            let end = committed + row + 1;
            for head in 0..hq {
                let kv = head / (hq / hkv);
                let query = &q[(row * hq + head) * d..][..d];
                let scores: Vec<f64> = (0..end)
                    .map(|t| {
                        let key = &keys[(kv * visible + t) * d..][..d];
                        query
                            .iter()
                            .zip(key)
                            .map(|(a, b)| f64::from(*a) * b)
                            .sum::<f64>()
                            * f64::from(scale)
                    })
                    .collect();
                let max = scores.iter().cloned().fold(f64::MIN, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                let sum: f64 = weights.iter().sum();
                for dim in 0..d {
                    let (mut out, mut mass) = (0f64, 0f64);
                    for (t, w) in weights.iter().enumerate() {
                        let value = values[(kv * visible + t) * d + dim];
                        out += w / sum * value;
                        mass += w / sum * value.abs();
                    }
                    let ulp = f64::from(bf16_ulp(out as f32));
                    let error = (f64::from(got[(row * hq + head) * d + dim]) - out).abs();
                    worst = worst.max(error / (mass / 256.0 + ulp));
                }
            }
        }
        worst
    }

    /// Store `rows` rows at `committed` into `adapter`'s pool and attend
    /// them in `pass`; returns the bf16 queries and the output as f32.
    #[cfg(target_os = "macos")]
    fn store_attend_chunk(
        adapter: &mut PagedKVCacheAdapter,
        (committed, rows): (usize, usize),
        pass: PagedPass,
        (hq, hkv, d): (usize, usize, usize),
        seed: u32,
    ) -> (Vec<f32>, Vec<f32>) {
        adapter
            .record_tokens(&(committed as u32..(committed + rows) as u32).collect::<Vec<_>>())
            .unwrap();
        let q = paged_attend_values(rows * hq * d, d, seed + 1, false);
        let k = paged_attend_values(rows * hkv * d, d, seed + 2, true);
        let v = paged_attend_values(rows * hkv * d, d, seed + 3, true);
        let queries = bf16_array(&q, &[1, rows as i64, hq as i64, d as i64]);
        let keys = bf16_array(&k, &[1, rows as i64, hkv as i64, d as i64]);
        let values = bf16_array(&v, &[1, rows as i64, hkv as i64, d as i64]);
        let got = paged_store_attend(
            adapter,
            0,
            committed as u32,
            pass,
            &queries,
            &keys,
            &values,
            1.0 / (d as f32).sqrt(),
            DType::BFloat16,
        )
        .unwrap();
        (f32_values(&queries), f32_values(&got))
    }

    /// A paged prefill chunk stores its rows, then attends over the pool
    /// pages: every row, the chunk's own included, reads back as stored
    /// (int8 · scale on an int8 pool; Splash `addPrefillStore` then
    /// `addPrefill`). 24 / 4 heads, D256, 16-token blocks: a cold 40-row
    /// chunk at 0 and a 24-row chunk at 40, against an f64 softmax over
    /// `read_kv_range` within Splash's `checkOutput` bound (`mass[d] / 256 +
    /// ulp_bf16(ref)`). K / V rows carry one ×60 dimension each, so their
    /// int8 rows differ clearly from bf16. Mutation O1: a prefill chunk at
    /// position 0 attends its in-flight bf16 rows (MLX causal SDPA) → red
    /// (int8, P = 0).
    #[cfg(target_os = "macos")]
    #[test]
    fn paged_attention_reads_its_own_rows_back() {
        if mlx_core::test_support::paged_prefill_unsupported(
            "paged_attention_reads_its_own_rows_back",
        ) {
            return;
        }
        use mlx_core::transformer::paged_int8_tests::adapter_for;
        use mlx_paged_attn::metal::MetalDtype;
        const HQ: usize = 24;
        const HKV: usize = 4;
        const D: usize = 256;
        let config = mlx_paged_attn::PagedAttentionConfig {
            block_size: 16,
            gpu_memory_mb: 256,
            head_size: D as u32,
            num_kv_heads: HKV as u32,
            num_layers: 1,
            max_seq_len: Some(1024),
            max_batch_size: Some(4),
        };
        let scale = 1.0 / (D as f32).sqrt();
        for dtype in [MetalDtype::Int8, MetalDtype::BFloat16] {
            let Some((mut adapter, _pool)) = adapter_for(config.clone(), 8, 8, dtype) else {
                return;
            };
            adapter.reset_for_new_request(1).unwrap();
            adapter.allocate_suffix_blocks(64).unwrap();
            for (seed, (committed, rows)) in [(0usize, 40usize), (40, 24)].into_iter().enumerate() {
                let (q, got) = store_attend_chunk(
                    &mut adapter,
                    (committed, rows),
                    PagedPass::Prefill,
                    (HQ, HKV, D),
                    seed as u32 * 10,
                );
                let ids = adapter.block_table().expect("table").block_ids();
                let (k_pool, v_pool) = stored_rows(&_pool, &ids, committed + rows, HKV, D);
                let worst = worst_of_bound(
                    &got,
                    &q,
                    &k_pool,
                    &v_pool,
                    committed,
                    rows,
                    (HQ, HKV, D),
                    scale,
                );
                assert!(
                    worst <= 1.0,
                    "{dtype:?} P {committed} T {rows}: worst error {worst:.3} of the bound"
                );
            }
        }
    }

    /// A GPU that cannot build the tensor-op prefill pipelines attends
    /// through the varlen kernel: the same stored rows, within the same
    /// `checkOutput` bound as the tile kernel, on int8 and bf16 pages, for
    /// groups 4 / 8 / 16 at D128 / D256, a cold chunk, a cache-hit chunk, a
    /// chunk past 512 tokens of context (the varlen kernel's partitioned
    /// reduce) and a verify block. The tile half runs where its pipelines
    /// build. Mutation PF2: the fallback attends at `committed - 1` → red.
    #[cfg(target_os = "macos")]
    #[test]
    fn portable_prefill_matches_the_tile_kernel() {
        use mlx_core::transformer::paged_int8_tests::adapter_for;
        use mlx_paged_attn::metal::MetalDtype;
        let tile_builds =
            mlx_core::transformer::paged_kv_cache_adapter::test_hooks::device_prefill_mpp_builds();
        // (committed, rows, pass, checked); the unchecked chunk only fills
        // the history the next chunks read.
        let chunks = [
            (0usize, 40usize, PagedPass::Prefill, true),
            (40, 24, PagedPass::Prefill, true),
            (64, 536, PagedPass::Prefill, false),
            (600, 9, PagedPass::Prefill, true),
            (609, 5, PagedPass::Verify, true),
        ];
        let mut largest_gap = 0f32;
        for (hq, hkv, d) in [(8usize, 2usize, 128usize), (16, 2, 256), (32, 2, 256)] {
            let config = mlx_paged_attn::PagedAttentionConfig {
                block_size: 16,
                gpu_memory_mb: 256,
                head_size: d as u32,
                num_kv_heads: hkv as u32,
                num_layers: 1,
                max_seq_len: Some(1024),
                max_batch_size: Some(4),
            };
            let scale = 1.0 / (d as f32).sqrt();
            for dtype in [MetalDtype::Int8, MetalDtype::BFloat16] {
                let mut lanes = Vec::new();
                for portable in [true, false] {
                    if !portable && !tile_builds {
                        continue;
                    }
                    let Some((mut adapter, pool)) = adapter_for(config.clone(), 48, 48, dtype)
                    else {
                        return;
                    };
                    if portable {
                        adapter.force_portable_prefill();
                    }
                    adapter.reset_for_new_request(1).unwrap();
                    adapter.allocate_suffix_blocks(614).unwrap();
                    lanes.push((portable, adapter, pool));
                }
                for (seed, &(committed, rows, pass, checked)) in chunks.iter().enumerate() {
                    let mut outputs = Vec::new();
                    for (portable, adapter, pool) in lanes.iter_mut() {
                        let (q, got) = store_attend_chunk(
                            adapter,
                            (committed, rows),
                            pass,
                            (hq, hkv, d),
                            seed as u32 * 10,
                        );
                        if !checked {
                            continue;
                        }
                        let ids = adapter.block_table().expect("table").block_ids();
                        let (keys, values) = stored_rows(pool, &ids, committed + rows, hkv, d);
                        let worst = worst_of_bound(
                            &got,
                            &q,
                            &keys,
                            &values,
                            committed,
                            rows,
                            (hq, hkv, d),
                            scale,
                        );
                        assert!(
                            worst <= 1.0,
                            "{dtype:?} {hq}/{hkv} D{d} P {committed} T {rows} {pass:?} \
                             (portable {portable}): worst error {worst:.3} of the bound"
                        );
                        outputs.push(got);
                    }
                    if let [portable, tile] = outputs.as_slice() {
                        let gap = portable
                            .iter()
                            .zip(tile)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0f32, f32::max);
                        largest_gap = largest_gap.max(gap);
                    }
                }
            }
        }
        eprintln!(
            "portable vs tile prefill: largest |difference| {largest_gap} \
             (tile pipelines build: {tile_builds})"
        );
    }

    /// On a bf16 pool the portable prefill runs its rows in chunks of at
    /// most 2,048 row-partitions, the bound the varlen kernel tiles an int8
    /// pool to: 1,400 rows at 100 over 3 partitions run as 682 + 682 + 36,
    /// every row bit-equal to one unchunked launch. Mutations PT1 (a later
    /// piece attends at `committed + start - 1`) and PT2 (one launch) → red.
    #[cfg(target_os = "macos")]
    #[test]
    fn portable_prefill_chunks_a_bf16_pool_to_the_tile_bound() {
        use mlx_core::transformer::paged_int8_tests::adapter_for;
        use mlx_paged_attn::metal::MetalDtype;
        const HQ: usize = 16;
        const HKV: usize = 2;
        const D: usize = 256;
        let config = mlx_paged_attn::PagedAttentionConfig {
            block_size: 16,
            gpu_memory_mb: 256,
            head_size: D as u32,
            num_kv_heads: HKV as u32,
            num_layers: 1,
            max_seq_len: Some(2048),
            max_batch_size: Some(4),
        };
        let scale = 1.0 / (D as f32).sqrt();
        let Some((mut adapter, _pool)) = adapter_for(config, 112, 112, MetalDtype::BFloat16) else {
            return;
        };
        adapter.force_portable_prefill();
        adapter.reset_for_new_request(1).unwrap();
        adapter.allocate_suffix_blocks(1500).unwrap();
        for (seed, (committed, rows)) in [(0usize, 100usize), (100, 1400)].into_iter().enumerate() {
            adapter.portable_prefill_launches.clear();
            let (q, got) = store_attend_chunk(
                &mut adapter,
                (committed, rows),
                PagedPass::Prefill,
                (HQ, HKV, D),
                seed as u32 * 10,
            );
            for &(launch_rows, context) in &adapter.portable_prefill_launches {
                assert!(
                    u64::from(launch_rows) * u64::from(context).div_ceil(512) <= 2048,
                    "P {committed} T {rows}: a launch of {launch_rows} rows over {context} \
                     tokens holds more than 2,048 row-partitions"
                );
            }
            if rows == 1400 {
                assert_eq!(
                    adapter.portable_prefill_launches,
                    [(682, 782), (682, 1464), (36, 1500)],
                    "the 1,400-row chunk's launches"
                );
            }
            let queries = bf16_array(&q, &[rows as i64, HQ as i64, D as i64]);
            let whole = adapter
                .gather_kv_for_prefill_chunk_varlen(0, &queries, committed as u32, scale)
                .unwrap();
            let whole = f32_values(&whole);
            let differing = got
                .iter()
                .zip(&whole)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                differing, 0,
                "P {committed} T {rows}: chunked values differ from one launch"
            );
        }
    }

    /// Every piece a bf16 portable prefill launches passes the varlen
    /// preflight and holds at most the tile kernel's priced workspace with a
    /// second copy of the chunk's output (the concatenate): 2,048-row chunks
    /// at histories up to 1,048,576 tokens (2,048 partitions), at 24 / 4 and
    /// 16 / 2 heads, D256. One launch of the chunk fails the preflight from
    /// 87,041 (24 heads) and 130,561 (16 heads) tokens. Mutation PT2 (one
    /// launch) → red.
    #[cfg(target_os = "macos")]
    #[test]
    fn portable_prefill_pieces_fit_the_priced_workspace() {
        use mlx_core::transformer::paged_kv_cache_adapter::test_hooks::{
            paged_attention_v2_aux_fits, paged_attention_v2_partition_upper_bound,
        };
        use mlx_core::transformer::paged_kv_cache_adapter::{
            PagedAttentionV2Layout, portable_prefill_pieces,
        };
        use mlx_paged_attn::prefill_plan::{Pass, attention_bytes, workspace_bound_floats};
        const D: u32 = 256;
        const ROWS: u32 = 2048;
        const MOST: u32 = 1_048_576;
        let fits = |rows, hq, hkv, context| {
            paged_attention_v2_aux_fits(PagedAttentionV2Layout::Varlen, rows, hq, hkv, context, D)
        };
        for (hq, hkv, first_refused) in [(24u32, 4u32, 87_041u32), (16, 2, 130_561)] {
            assert!(fits(ROWS, hq, hkv, first_refused - 1));
            assert!(!fits(ROWS, hq, hkv, first_refused));
            let workspace = workspace_bound_floats(Pass::Prefill, hq, D) * 4;
            let priced = attention_bytes(ROWS, hq, hkv, D, Pass::Prefill);
            let duplicate_output = u64::from(ROWS) * u64::from(hq) * u64::from(D) * 2;
            let mut largest = 0u64;
            let edges = [ROWS, first_refused, 262_144, MOST];
            for total in (ROWS..=MOST).step_by(1021).chain(edges) {
                let committed = total - ROWS;
                let pieces = portable_prefill_pieces(committed, ROWS);
                assert_eq!(pieces.first().map(|p| p.0), Some(0));
                assert_eq!(pieces.last().map(|p| p.1), Some(ROWS));
                assert!(pieces.windows(2).all(|w| w[0].1 == w[1].0));
                for &(start, end) in &pieces {
                    let (rows, context) = (end - start, committed + end);
                    assert!(
                        fits(rows, hq, hkv, context),
                        "{hq}/{hkv} at {total}: piece {start}..{end} fails the preflight"
                    );
                    let partitions = paged_attention_v2_partition_upper_bound(
                        PagedAttentionV2Layout::Varlen,
                        rows,
                        hq,
                        hkv,
                        context,
                        D,
                    );
                    // bf16 partials, f32 exp sums and max logits.
                    let aux = u64::from(rows) * u64::from(hq) * partitions * (2 * u64::from(D) + 8);
                    largest = largest.max(aux);
                    assert!(
                        aux + duplicate_output <= workspace,
                        "{hq}/{hkv} at {total}: piece {start}..{end} holds {aux} B of partials"
                    );
                }
            }
            eprintln!(
                "{hq}/{hkv} D{D}: largest piece partials {largest} B, with the output copy {} B, \
                 workspace bound {workspace} B, attention_bytes {priced} B",
                largest + duplicate_output
            );
            assert!(largest + duplicate_output <= priced);
        }
    }

    /// A bf16 verify block of 8 rows at 131,072 tokens runs as 7 + 1 rows on
    /// the portable path. The 1-row piece is a view 14,336 bytes into a
    /// 16 KiB query buffer, which `contiguous` aliases rather than copies,
    /// so the varlen primitive gets q at a nonzero offset. Every row must
    /// match one launch of the block bit for bit. A primitive that refuses a
    /// q offset → the second piece is refused → red.
    #[cfg(target_os = "macos")]
    #[test]
    fn portable_verify_pieces_at_long_context_attend() {
        use mlx_core::transformer::paged_int8_tests::adapter_for;
        use mlx_paged_attn::metal::MetalDtype;
        const HQ: usize = 8;
        const HKV: usize = 2;
        const D: usize = 128;
        const COMMITTED: usize = 131_072;
        const ROWS: usize = 8;
        let config = mlx_paged_attn::PagedAttentionConfig {
            block_size: 16,
            gpu_memory_mb: 256,
            head_size: D as u32,
            num_kv_heads: HKV as u32,
            num_layers: 1,
            max_seq_len: Some((COMMITTED + ROWS) as u32),
            max_batch_size: Some(1),
        };
        let blocks = ((COMMITTED + ROWS) / 16 + 1) as u32;
        let Some((mut adapter, _pool)) = adapter_for(config, blocks, blocks, MetalDtype::BFloat16)
        else {
            return;
        };
        adapter.force_portable_prefill();
        adapter.reset_for_new_request(1).unwrap();
        adapter
            .allocate_suffix_blocks((COMMITTED + ROWS) as u32)
            .unwrap();
        adapter
            .record_tokens(&(0..COMMITTED as u32).map(|t| t % 1000).collect::<Vec<_>>())
            .unwrap();
        let (q, got) = store_attend_chunk(
            &mut adapter,
            (COMMITTED, ROWS),
            PagedPass::Verify,
            (HQ, HKV, D),
            70,
        );
        assert_eq!(
            adapter.portable_prefill_launches,
            [(7, 131_079), (1, 131_080)],
            "the verify block's launches"
        );
        let queries = bf16_array(&q, &[ROWS as i64, HQ as i64, D as i64]);
        let whole = adapter
            .gather_kv_for_prefill_chunk_varlen(
                0,
                &queries,
                COMMITTED as u32,
                1.0 / (D as f32).sqrt(),
            )
            .unwrap();
        let whole = f32_values(&whole);
        let differing = got
            .iter()
            .zip(&whole)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(differing, 0, "the pieces differ from one launch");
    }

    /// The bf16 portable pieces of one chunk never hold their partials at
    /// the same time: 1,024 rows at 15,360 tokens run as 16 pieces of 64 rows
    /// over 32 partitions, each with 17,039,360 bytes of partials. MLX's peak
    /// over the call stays under two pieces' partials plus three copies of
    /// the output (pieces, concatenate, slack), where all 16 at once would
    /// hold 272 MB. Mutation F2 (no evaluation between pieces) → red.
    #[cfg(target_os = "macos")]
    #[test]
    fn portable_prefill_pieces_do_not_hold_their_partials_together() {
        use mlx_core::transformer::paged_int8_tests::adapter_for;
        use mlx_paged_attn::metal::{MetalDtype, synchronize_mlx};
        const HQ: usize = 16;
        const HKV: usize = 2;
        const D: usize = 256;
        const COMMITTED: usize = 15_360;
        const ROWS: usize = 1024;
        let config = mlx_paged_attn::PagedAttentionConfig {
            block_size: 16,
            gpu_memory_mb: 256,
            head_size: D as u32,
            num_kv_heads: HKV as u32,
            num_layers: 1,
            max_seq_len: Some((COMMITTED + ROWS) as u32),
            max_batch_size: Some(1),
        };
        let blocks = ((COMMITTED + ROWS) / 16 + 1) as u32;
        let Some((mut adapter, _pool)) = adapter_for(config, blocks, blocks, MetalDtype::BFloat16)
        else {
            return;
        };
        adapter.force_portable_prefill();
        adapter.reset_for_new_request(1).unwrap();
        adapter
            .allocate_suffix_blocks((COMMITTED + ROWS) as u32)
            .unwrap();
        adapter
            .record_tokens(
                &(0..(COMMITTED + ROWS) as u32)
                    .map(|t| t % 1000)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let q = paged_attend_values(ROWS * HQ * D, D, 90, false);
        let queries = bf16_array(&q, &[ROWS as i64, HQ as i64, D as i64]);
        MxArray::eval_arrays(&[&queries]).unwrap();
        synchronize_mlx();
        let before = mlx_core::array::get_active_memory();
        mlx_core::array::reset_peak_memory();
        let out = adapter
            .paged_prefill_attention(
                0,
                &queries,
                COMMITTED as u32,
                mlx_paged_attn::prefill_plan::Pass::Prefill,
                1.0 / (D as f32).sqrt(),
            )
            .unwrap();
        MxArray::eval_arrays(&[&out]).unwrap();
        synchronize_mlx();
        let grew = mlx_core::array::get_peak_memory() - before;
        assert_eq!(adapter.portable_prefill_launches.len(), 16);
        let partials = (64 * HQ * 32 * (2 * D + 8)) as f64;
        let output = (ROWS * HQ * D * 2) as f64;
        eprintln!(
            "portable prefill pieces: peak grew {grew} B; one piece's partials {partials} B, \
             the output {output} B"
        );
        assert!(
            grew <= 2.0 * partials + 3.0 * output,
            "peak grew {grew} B: the pieces' partials overlap"
        );
    }

    /// The device answer is made once per process, and a GPU that builds
    /// the tensor-op pipelines (every Apple GPU family) launches them for
    /// every prefill chunk. Mutations PF1 (the fallback always taken) and
    /// PF3 (the probe asked at every chunk) → red.
    #[cfg(target_os = "macos")]
    #[test]
    fn prefill_routes_once_and_to_mpp_where_it_builds() {
        if mlx_core::test_support::paged_prefill_unsupported(
            "prefill_routes_once_and_to_mpp_where_it_builds",
        ) {
            return;
        }
        use mlx_core::transformer::paged_int8_tests::adapter_for;
        let probe = |kind| unsafe { mlx_sys::mlx_paged_prefill_test_probe_count(kind) };
        let config = mlx_paged_attn::PagedAttentionConfig {
            block_size: 16,
            gpu_memory_mb: 256,
            head_size: 256,
            num_kv_heads: 2,
            num_layers: 1,
            max_seq_len: Some(1024),
            max_batch_size: Some(4),
        };
        let Some((mut adapter, _pool)) =
            adapter_for(config, 8, 8, mlx_paged_attn::metal::MetalDtype::Int8)
        else {
            return;
        };
        adapter.reset_for_new_request(1).unwrap();
        adapter.allocate_suffix_blocks(48).unwrap();
        let launches = probe(0);
        for (seed, chunk) in [(0usize, 40usize), (40, 8)].into_iter().enumerate() {
            store_attend_chunk(
                &mut adapter,
                chunk,
                PagedPass::Prefill,
                (16, 2, 256),
                seed as u32,
            );
        }
        assert_eq!(probe(0) - launches, 2, "one tile launch per chunk");
        assert!(
            mlx_core::transformer::paged_kv_cache_adapter::test_hooks::device_prefill_mpp_builds()
        );
        assert_eq!(probe(2), 1, "the device is asked once per process");
    }

    #[test]
    fn causal_valid_mask_matches_explicit_padded_mask_d256() -> Result<()> {
        let cfg = Qwen3_5Config {
            hidden_size: 256,
            num_heads: 4,
            num_kv_heads: 1,
            head_dim: 256,
            partial_rotary_factor: 0.25,
            ..tiny_cfg()
        };
        let mut attn = Qwen3_5Attention::new(&cfg)?;
        let det_bf16 = |shape: &[i64], salt: f32, scale: f32| -> Result<MxArray> {
            let n: usize = shape.iter().map(|&d| d as usize).product();
            let vals: Vec<f32> = (0..n)
                .map(|i| ((i as f32) * 0.2713 + salt).sin() * scale)
                .collect();
            MxArray::from_float32(&vals, shape)?.astype(DType::BFloat16)
        };
        let h = cfg.hidden_size as i64;
        let nq = cfg.num_heads as i64;
        let nkv = cfg.num_kv_heads as i64;
        let d = cfg.head_dim as i64;
        attn.set_q_proj_weight(&det_bf16(&[2 * nq * d, h], 1.0, 0.08)?)?;
        attn.set_k_proj_weight(&det_bf16(&[nkv * d, h], 2.0, 0.08)?)?;
        attn.set_v_proj_weight(&det_bf16(&[nkv * d, h], 3.0, 0.08)?)?;
        attn.set_o_proj_weight(&det_bf16(&[h, nq * d], 4.0, 0.08)?)?;
        let norm_w = MxArray::ones(&[d], Some(DType::BFloat16))?;
        attn.set_q_norm_weight(&norm_w, DType::BFloat16)?;
        attn.set_k_norm_weight(&norm_w, DType::BFloat16)?;

        let prefix = det_bf16(&[2, 7, h], 5.0, 0.25)?;
        let mut kv_compact = KVCache::new();
        let mut kv_explicit = KVCache::new();
        let _ = attn.forward(&prefix, None, Some(&mut kv_compact), None)?;
        let _ = attn.forward(&prefix, None, Some(&mut kv_explicit), None)?;

        // Exercise both Q=12 (inside 9..=16, must NOT hit non-causal sdpa_masked_few)
        // and Q=20 (> 16), with right-padding on row 0 and non-zero KV cache offset.
        for (step, &q_len) in [12i64, 20i64].iter().enumerate() {
            let offset = kv_compact.get_offset() as i64;
            let total_kv = offset + q_len;
            let mut valid = vec![1i32; (2 * total_kv) as usize];
            valid[(offset + q_len - 4) as usize..total_kv as usize].fill(0);
            let valid_4d = MxArray::from_int32(&valid, &[2, 1, 1, total_kv])?
                .greater(&MxArray::scalar_int(0)?)?;
            let key_index = MxArray::arange(0.0, total_kv as f64, Some(1.0), Some(DType::Int32))?
                .reshape(&[1, 1, 1, total_kv])?;
            let row_index = MxArray::arange(
                offset as f64,
                total_kv as f64,
                Some(1.0),
                Some(DType::Int32),
            )?
            .reshape(&[1, 1, q_len, 1])?;
            let causal = key_index.less_equal(&row_index)?;
            let diag = key_index.equal(&row_index)?;
            let explicit_mask = causal.logical_and(&valid_4d.logical_or(&diag)?)?;

            let x = det_bf16(&[2, q_len, h], 10.0 + step as f32, 0.25)?;
            let out_compact = attn
                .forward_with_mask(
                    &x,
                    Some(AttentionMask::CausalValid(&valid_4d)),
                    Some(&mut kv_compact),
                    None,
                )?
                .astype(DType::Float32)?;
            let out_explicit = attn
                .forward(&x, Some(&explicit_mask), Some(&mut kv_explicit), None)?
                .astype(DType::Float32)?;
            MxArray::eval_arrays(&[&out_compact, &out_explicit])?;

            let got = out_compact.to_float32()?;
            let want = out_explicit.to_float32()?;
            assert_eq!(got.len(), want.len());
            let mut max_diff = 0.0f32;
            for (&a, &b) in got.iter().zip(want.iter()) {
                assert!(
                    a.is_finite() && b.is_finite(),
                    "non-finite output at Q={q_len}"
                );
                max_diff = max_diff.max((a - b).abs());
            }
            assert!(
                max_diff < 2e-2,
                "causal valid [B,1,1,K] vs explicit [B,1,Q,K] mismatch at Q={q_len}: max_diff={max_diff}"
            );
        }

        // Invalid CausalValid geometry (seq_len < 9) must fail loudly instead of silently
        // routing to a non-causal SDPA kernel.
        let short_x = det_bf16(&[2, 4, h], 99.0, 0.25)?;
        let short_valid =
            MxArray::from_int32(&[1; 8], &[2, 1, 1, 4])?.greater(&MxArray::scalar_int(0)?)?;
        assert!(
            attn.forward_with_mask(
                &short_x,
                Some(AttentionMask::CausalValid(&short_valid)),
                None,
                None,
            )
            .is_err(),
            "CausalValid mask with seq_len < 9 must return an error"
        );
        Ok(())
    }

    #[test]
    fn forward_additive_1d_mask_at_q12_is_not_hijacked_or_inverted() -> Result<()> {
        let cfg = Qwen3_5Config {
            hidden_size: 256,
            num_heads: 4,
            num_kv_heads: 1,
            head_dim: 256,
            partial_rotary_factor: 0.25,
            ..tiny_cfg()
        };
        let mut attn = Qwen3_5Attention::new(&cfg)?;
        let det_bf16 = |shape: &[i64], salt: f32, scale: f32| -> Result<MxArray> {
            let n: usize = shape.iter().map(|&d| d as usize).product();
            let vals: Vec<f32> = (0..n)
                .map(|i| ((i as f32) * 0.2713 + salt).sin() * scale)
                .collect();
            MxArray::from_float32(&vals, shape)?.astype(DType::BFloat16)
        };
        let h = cfg.hidden_size as i64;
        let nq = cfg.num_heads as i64;
        let nkv = cfg.num_kv_heads as i64;
        let d = cfg.head_dim as i64;
        attn.set_q_proj_weight(&det_bf16(&[2 * nq * d, h], 11.0, 0.08)?)?;
        attn.set_k_proj_weight(&det_bf16(&[nkv * d, h], 12.0, 0.08)?)?;
        attn.set_v_proj_weight(&det_bf16(&[nkv * d, h], 13.0, 0.08)?)?;
        attn.set_o_proj_weight(&det_bf16(&[h, nq * d], 14.0, 0.08)?)?;
        let norm_w = MxArray::ones(&[d], Some(DType::BFloat16))?;
        attn.set_q_norm_weight(&norm_w, DType::BFloat16)?;
        attn.set_k_norm_weight(&norm_w, DType::BFloat16)?;

        let q_len = 12i64;
        let x = det_bf16(&[2, q_len, h], 15.0, 0.25)?;

        // Float additive [B, 1, 1, K] mask (0.0 = attend, -1e9 = mask out):
        // - batch 0 attends only to keys 0..4
        // - batch 1 attends only to future keys 4..12
        // If public `forward` hijacked `shape(2) == 1` into `causal & (valid | diag)`,
        // `logical_or` would invert 0.0 -> false and -1e9 -> true AND force causal masking.
        let mut mask_vals = vec![0.0f32; (2 * q_len) as usize];
        mask_vals[4..q_len as usize].fill(-1e9);
        mask_vals[q_len as usize..(q_len + 4) as usize].fill(-1e9);
        let additive_1d =
            MxArray::from_float32(&mask_vals, &[2, 1, 1, q_len])?.astype(DType::BFloat16)?;
        let additive_full = MxArray::tile(&additive_1d, &[1, 1, q_len as i32, 1])?;

        let out_1d = attn
            .forward(&x, Some(&additive_1d), None, None)?
            .astype(DType::Float32)?;
        let out_full = attn
            .forward(&x, Some(&additive_full), None, None)?
            .astype(DType::Float32)?;
        let out_causal = attn.forward(&x, None, None, None)?.astype(DType::Float32)?;
        MxArray::eval_arrays(&[&out_1d, &out_full, &out_causal])?;

        let got = out_1d.to_float32()?;
        let want = out_full.to_float32()?;
        let causal = out_causal.to_float32()?;
        assert_eq!(got.len(), want.len());
        let mut max_diff = 0.0f32;
        let mut max_causal_diff = 0.0f32;
        for ((&a, &b), &c) in got.iter().zip(want.iter()).zip(causal.iter()) {
            assert!(a.is_finite() && b.is_finite(), "non-finite output at Q=12");
            max_diff = max_diff.max((a - b).abs());
            max_causal_diff = max_causal_diff.max((a - c).abs());
        }
        assert!(
            max_diff < 1e-3,
            "public forward hijacked/inverted float additive [B,1,1,K] mask at Q=12: max_diff={max_diff}"
        );
        assert!(
            max_causal_diff > 1e-3,
            "float additive [B,1,1,K] mask had no effect vs causal attention: max_causal_diff={max_causal_diff}"
        );
        Ok(())
    }

    #[cfg(target_os = "macos")]
    fn build_d256_test_attention(
        hidden: i32,
        num_heads: i32,
        num_kv_heads: i32,
        finalize_block: bool,
    ) -> Result<Qwen3_5Attention> {
        let cfg = Qwen3_5Config {
            hidden_size: hidden,
            num_heads,
            num_kv_heads,
            head_dim: 256,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000_000.0,
            ..tiny_cfg()
        };
        let mut attn = Qwen3_5Attention::new(&cfg)?;
        let det_bf16 = |shape: &[i64], salt: f32, scale: f32| -> Result<MxArray> {
            let n: usize = shape.iter().map(|&d| d as usize).product();
            let vals: Vec<f32> = (0..n)
                .map(|i| ((i as f32) * 0.1937 + salt).sin() * scale)
                .collect();
            MxArray::from_float32(&vals, shape)?.astype(DType::BFloat16)
        };
        let h = i64::from(hidden);
        let nq = i64::from(num_heads);
        let nkv = i64::from(num_kv_heads);
        let d = 256i64;
        attn.set_q_proj_weight(&det_bf16(&[2 * nq * d, h], 1.1, 0.06)?)?;
        attn.set_k_proj_weight(&det_bf16(&[nkv * d, h], 2.2, 0.06)?)?;
        attn.set_v_proj_weight(&det_bf16(&[nkv * d, h], 3.3, 0.06)?)?;
        attn.set_o_proj_weight(&det_bf16(&[h, nq * d], 4.4, 0.06)?)?;
        let qw = det_bf16(&[d], 5.5, 0.25)?
            .add_scalar(1.0)?
            .astype(DType::BFloat16)?;
        let kw = det_bf16(&[d], 6.6, 0.25)?
            .add_scalar(1.0)?
            .astype(DType::BFloat16)?;
        attn.set_q_norm_weight(&qw, DType::BFloat16)?;
        attn.set_k_norm_weight(&kw, DType::BFloat16)?;
        if finalize_block {
            attn.finalize_q_gate_block()?;
        }
        Ok(attn)
    }

    /// Reference unfused paged forward: manual QK-norm + RoPE + `paged_store_attend`
    /// (without arming `PrefillScopeGuard`) + `Activations::sigmoid_mul_compiled` + `o_proj`.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    fn unfused_forward_paged_ref(
        attn: &Qwen3_5Attention,
        x: &MxArray,
        adapter: &mut PagedKVCacheAdapter,
        attn_layer_idx: u32,
        first_logical_position: u32,
        pass: PagedPass,
        rope_position_offset: i32,
    ) -> Result<MxArray> {
        let batch = x.shape_at(0)?;
        let seq_len = x.shape_at(1)?;
        let (queries, gate, keys, values) = attn.project_mixer(x, batch, seq_len)?;
        let keys = keys.reshape(&[
            batch,
            seq_len,
            attn.num_kv_heads as i64,
            attn.head_dim as i64,
        ])?;
        let values = values.reshape(&[
            batch,
            seq_len,
            attn.num_kv_heads as i64,
            attn.head_dim as i64,
        ])?;
        let queries = attn.q_norm.forward(&queries)?;
        let keys = attn.k_norm.forward(&keys)?;
        let q_t = queries.transpose(Some(&[0, 2, 1, 3]))?;
        let k_t = keys.transpose(Some(&[0, 2, 1, 3]))?;
        let queries = attn
            .rope
            .forward(&q_t, Some(rope_position_offset))?
            .transpose(Some(&[0, 2, 1, 3]))?;
        let keys = attn
            .rope
            .forward(&k_t, Some(rope_position_offset))?
            .transpose(Some(&[0, 2, 1, 3]))?;
        let (queries, keys, values) =
            attn.paged_attention_operands(&queries, &keys, &values, adapter.paged_operand_dtype())?;
        let output = paged_store_attend(
            adapter,
            attn_layer_idx,
            first_logical_position,
            pass,
            &queries,
            &keys,
            &values,
            attn.scale,
            x.dtype()?,
        )?;
        let gated = Activations::sigmoid_mul_compiled(&gate, &output)?;
        attn.o_proj.forward(&gated)
    }

    #[cfg(target_os = "macos")]
    fn make_d256_adapter(
        num_kv_heads: u32,
        block_size: u32,
        dtype: mlx_paged_attn::metal::MetalDtype,
        ktm: bool,
        max_tokens: u32,
    ) -> Option<PagedKVCacheAdapter> {
        use mlx_core::transformer::paged_int8_tests::adapter_with_layout;
        let config = mlx_paged_attn::PagedAttentionConfig {
            block_size,
            gpu_memory_mb: 256,
            head_size: 256,
            num_kv_heads,
            num_layers: 1,
            max_seq_len: Some(max_tokens + 64),
            max_batch_size: Some(4),
        };
        let blocks = max_tokens.div_ceil(block_size) + 8;
        let layout = mlx_paged_attn::PageLayout {
            keys_token_major: ktm,
            ..mlx_paged_attn::PageLayout::default()
        };
        let (mut adapter, _pool) = adapter_with_layout(config, blocks, blocks, dtype, layout)?;
        adapter.set_activations(mlx_core::transformer::Activations::Auto);
        Some(adapter)
    }

    #[cfg(target_os = "macos")]
    fn assert_outputs_close(got: &MxArray, want: &MxArray, tol: f32, label: &str) -> Result<()> {
        let g = got.astype(DType::Float32)?;
        let w = want.astype(DType::Float32)?;
        MxArray::eval_arrays(&[&g, &w])?;
        let gv = g.to_float32()?;
        let wv = w.to_float32()?;
        assert_eq!(gv.len(), wv.len(), "{label}: length mismatch");
        let mut max_diff = 0.0f32;
        let mut max_abs = 0.0f32;
        for (&a, &b) in gv.iter().zip(wv.iter()) {
            assert!(a.is_finite() && b.is_finite(), "{label}: non-finite output");
            max_diff = max_diff.max((a - b).abs());
            max_abs = max_abs.max(b.abs());
        }
        assert!(
            max_abs > 1e-4,
            "{label}: reference output is near zero ({max_abs})"
        );
        assert!(
            max_diff <= tol,
            "{label}: max_diff {max_diff} > tol {tol} (max_abs={max_abs})"
        );
        Ok(())
    }

    /// `splits == 1` direct BF16 store + fused `sigmoid(gate)` parity on BOTH
    /// BF16-vLLM and INT8-KTM pools, including `rows = 256` (`splits == 1`) and
    /// `rows = 320` straddling `int8_query_from = 256` (piece 0: `splits == 1`
    /// direct store, piece 1: `splits == 4` reduce + INT8 queries on Apple10+).
    #[cfg(target_os = "macos")]
    #[test]
    fn paged_prefill_splits_one_direct_store_and_fused_gate_parity() -> Result<()> {
        if mlx_core::test_support::paged_prefill_unsupported(
            "paged_prefill_splits_one_direct_store_and_fused_gate_parity",
        ) {
            return Ok(());
        }
        use mlx_paged_attn::metal::MetalDtype;
        let attn = build_d256_test_attention(256, 24, 4, true)?;
        for (label, dtype, bs, ktm) in [
            ("bf16_vllm", MetalDtype::BFloat16, 16u32, false),
            ("int8_ktm", MetalDtype::Int8, 32u32, true),
        ] {
            for &rows in &[256i64, 320i64] {
                let Some(mut adapter_fused) = make_d256_adapter(4, bs, dtype, ktm, 512) else {
                    return Ok(());
                };
                let Some(mut adapter_ref) = make_d256_adapter(4, bs, dtype, ktm, 512) else {
                    return Ok(());
                };
                for ad in [&mut adapter_fused, &mut adapter_ref] {
                    ad.reset_for_new_request(1).map_err(Error::from_reason)?;
                    ad.allocate_suffix_blocks(rows as u32)
                        .map_err(Error::from_reason)?;
                    ad.record_tokens(&(0..rows as u32).collect::<Vec<_>>())
                        .map_err(Error::from_reason)?;
                }
                let x_vals: Vec<f32> = (0..(rows as usize * 256))
                    .map(|i| ((i as f32) * 0.137 + 0.5).sin() * 0.4)
                    .collect();
                let x = MxArray::from_float32(&x_vals, &[1, rows, 256])?.astype(DType::BFloat16)?;
                let mut mrope_cache = None;
                let got = attn.forward_paged(
                    &x,
                    &mut adapter_fused,
                    0,
                    0,
                    PagedPass::Prefill,
                    None,
                    0,
                    &mut mrope_cache,
                )?;
                let want = unfused_forward_paged_ref(
                    &attn,
                    &x,
                    &mut adapter_ref,
                    0,
                    0,
                    PagedPass::Prefill,
                    0,
                )?;
                assert_outputs_close(&got, &want, 2e-2, &format!("{label}_rows{rows}"))?;
            }
        }
        Ok(())
    }

    /// `splits > 1` reduce fused `sigmoid(gate)` parity for both `Pass::Prefill`
    /// (`rows = 64`, `splits = 4`) and `Pass::Verify` (`rows = 8`, `splits >= 32`),
    /// plus multi-lane `forward_paged_wave` parity on BF16-vLLM and INT8-KTM.
    #[cfg(target_os = "macos")]
    #[test]
    fn paged_prefill_splits_gt_one_reduce_fused_gate_parity() -> Result<()> {
        if mlx_core::test_support::paged_prefill_unsupported(
            "paged_prefill_splits_gt_one_reduce_fused_gate_parity",
        ) {
            return Ok(());
        }
        use mlx_paged_attn::metal::MetalDtype;
        let attn = build_d256_test_attention(256, 24, 4, true)?;
        for (label, dtype, bs, ktm) in [
            ("bf16_vllm", MetalDtype::BFloat16, 16u32, false),
            ("int8_ktm", MetalDtype::Int8, 32u32, true),
        ] {
            let Some(mut adapter_fused) = make_d256_adapter(4, bs, dtype, ktm, 512) else {
                return Ok(());
            };
            let Some(mut adapter_ref) = make_d256_adapter(4, bs, dtype, ktm, 512) else {
                return Ok(());
            };
            for ad in [&mut adapter_fused, &mut adapter_ref] {
                ad.reset_for_new_request(1).map_err(Error::from_reason)?;
                ad.allocate_suffix_blocks(128).map_err(Error::from_reason)?;
            }
            // Chunk 1: Prefill rows = 64 (splits = 4 > 1)
            for ad in [&mut adapter_fused, &mut adapter_ref] {
                ad.record_tokens(&(0..64u32).collect::<Vec<_>>())
                    .map_err(Error::from_reason)?;
            }
            let x1_vals: Vec<f32> = (0..(64 * 256))
                .map(|i| ((i as f32) * 0.211 + 1.0).cos() * 0.4)
                .collect();
            let x1 = MxArray::from_float32(&x1_vals, &[1, 64, 256])?.astype(DType::BFloat16)?;
            let mut mrope_cache = None;
            let got_prefill = attn.forward_paged(
                &x1,
                &mut adapter_fused,
                0,
                0,
                PagedPass::Prefill,
                None,
                0,
                &mut mrope_cache,
            )?;
            let want_prefill = unfused_forward_paged_ref(
                &attn,
                &x1,
                &mut adapter_ref,
                0,
                0,
                PagedPass::Prefill,
                0,
            )?;
            assert_outputs_close(
                &got_prefill,
                &want_prefill,
                2e-2,
                &format!("{label}_prefill64"),
            )?;

            // Chunk 2: Verify rows = 8 at committed = 64 (splits = 32 > 1)
            for ad in [&mut adapter_fused, &mut adapter_ref] {
                ad.record_tokens(&(64..72u32).collect::<Vec<_>>())
                    .map_err(Error::from_reason)?;
            }
            let x2_vals: Vec<f32> = (0..(8 * 256))
                .map(|i| ((i as f32) * 0.317 + 2.0).sin() * 0.4)
                .collect();
            let x2 = MxArray::from_float32(&x2_vals, &[1, 8, 256])?.astype(DType::BFloat16)?;
            let got_verify = attn.forward_paged(
                &x2,
                &mut adapter_fused,
                0,
                64,
                PagedPass::Verify,
                None,
                64,
                &mut mrope_cache,
            )?;
            let want_verify = unfused_forward_paged_ref(
                &attn,
                &x2,
                &mut adapter_ref,
                0,
                64,
                PagedPass::Verify,
                64,
            )?;
            assert_outputs_close(&got_verify, &want_verify, 2e-2, &format!("{label}_verify8"))?;

            // Multi-lane verify wave parity against single-lane forward_paged
            let Some(mut wave_ad) = make_d256_adapter(4, bs, dtype, ktm, 512) else {
                return Ok(());
            };
            let Some(mut single_ad) = make_d256_adapter(4, bs, dtype, ktm, 512) else {
                return Ok(());
            };
            for seq_id in [10u32, 11u32] {
                for ad in [&mut wave_ad, &mut single_ad] {
                    ad.begin_request(seq_id).map_err(Error::from_reason)?;
                    ad.allocate_suffix_blocks(72).map_err(Error::from_reason)?;
                    ad.record_tokens(&(0..64u32).collect::<Vec<_>>())
                        .map_err(Error::from_reason)?;
                    let _ =
                        attn.forward_paged(&x1, ad, 0, 0, PagedPass::Prefill, None, 0, &mut None)?;
                    ad.record_tokens(&(64..72u32).collect::<Vec<_>>())
                        .map_err(Error::from_reason)?;
                }
            }
            let x2_lane1 = x2.mul_scalar(0.75)?.astype(DType::BFloat16)?;
            let x_wave = MxArray::concatenate(&x2, &x2_lane1, 0)?;
            let lanes = [
                PagedWaveLane {
                    seq: 10,
                    first_logical_position: 64,
                    rope_position_offset: 64,
                },
                PagedWaveLane {
                    seq: 11,
                    first_logical_position: 64,
                    rope_position_offset: 64,
                },
            ];
            let got_wave = attn.forward_paged_wave(&x_wave, &mut wave_ad, 0, &lanes)?;
            single_ad.activate_request(10).map_err(Error::from_reason)?;
            let ref0 = attn.forward_paged(
                &x2,
                &mut single_ad,
                0,
                64,
                PagedPass::Verify,
                None,
                64,
                &mut None,
            )?;
            single_ad.activate_request(11).map_err(Error::from_reason)?;
            let ref1 = attn.forward_paged(
                &x2_lane1,
                &mut single_ad,
                0,
                64,
                PagedPass::Verify,
                None,
                64,
                &mut None,
            )?;
            let want_wave = MxArray::concatenate(&ref0, &ref1, 0)?;
            assert_outputs_close(&got_wave, &want_wave, 1e-4, &format!("{label}_wave"))?;
        }
        Ok(())
    }

    /// Fused `qwen35_qkv_prep` parity vs unfused path:
    /// 1. Decoupled compressed M-RoPE offset (negative cross-turn delta, `rope_position_offset < first_logical_position`),
    /// 2. Literally negative `rope_position_offset` (`-5`),
    /// 3. `force_portable_prefill()` fallback (lazy `q_4d` view over `q_staged`, non-fused gate),
    /// 4. Non-aligned straddles across `int8_query_from = 256` (`252 + 8` and `228 + 32`).
    #[cfg(target_os = "macos")]
    #[test]
    fn qwen35_qkv_prep_fused_parity_offsets_and_portable_fallback() -> Result<()> {
        if mlx_core::test_support::paged_prefill_unsupported(
            "qwen35_qkv_prep_fused_parity_offsets_and_portable_fallback",
        ) {
            return Ok(());
        }
        use mlx_paged_attn::metal::MetalDtype;
        let attn = build_d256_test_attention(256, 24, 4, false)?;
        let make_x = |rows: i64, salt: f32| -> Result<MxArray> {
            let vals: Vec<f32> = (0..(rows as usize * 256))
                .map(|i| ((i as f32) * 0.173 + salt).sin() * 0.35)
                .collect();
            MxArray::from_float32(&vals, &[1, rows, 256])?.astype(DType::BFloat16)
        };

        // 1 & 2 & 3: decoupled positive offset, negative offset, and force_portable_prefill()
        for (label, dtype, bs, ktm) in [
            ("int8_ktm", MetalDtype::Int8, 32u32, true),
            ("bf16_vllm", MetalDtype::BFloat16, 16u32, false),
            ("int8_vllm", MetalDtype::Int8, 16u32, false),
        ] {
            for (case_name, prefix_len, chunk_len, rope_offset, portable) in [
                ("compressed_delta", 64u32, 24u32, 20i32, false),
                ("negative_rope_offset", 16u32, 12u32, -5i32, false),
                ("portable_fallback", 32u32, 20u32, 32i32, true),
            ] {
                if portable && ktm {
                    // KTM (rank-4 K pool) is tile-only; `varlen` portable prefill requires rank-5 vLLM K pool.
                    continue;
                }
                let Some(mut ad_fused) = make_d256_adapter(4, bs, dtype, ktm, 512) else {
                    return Ok(());
                };
                let Some(mut ad_ref) = make_d256_adapter(4, bs, dtype, ktm, 512) else {
                    return Ok(());
                };
                if portable {
                    ad_fused.force_portable_prefill();
                    ad_ref.force_portable_prefill();
                }
                for ad in [&mut ad_fused, &mut ad_ref] {
                    ad.reset_for_new_request(1).map_err(Error::from_reason)?;
                    ad.allocate_suffix_blocks(prefix_len + chunk_len)
                        .map_err(Error::from_reason)?;
                    ad.record_tokens(&(0..prefix_len).collect::<Vec<_>>())
                        .map_err(Error::from_reason)?;
                }
                let x_pre = make_x(i64::from(prefix_len), 0.3)?;
                let _ = attn.forward_paged(
                    &x_pre,
                    &mut ad_fused,
                    0,
                    0,
                    PagedPass::Prefill,
                    None,
                    0,
                    &mut None,
                )?;
                let _ = unfused_forward_paged_ref(
                    &attn,
                    &x_pre,
                    &mut ad_ref,
                    0,
                    0,
                    PagedPass::Prefill,
                    0,
                )?;
                for ad in [&mut ad_fused, &mut ad_ref] {
                    ad.record_tokens(&(prefix_len..prefix_len + chunk_len).collect::<Vec<_>>())
                        .map_err(Error::from_reason)?;
                }
                let x_cur = make_x(i64::from(chunk_len), 1.9)?;
                let got = attn.forward_paged(
                    &x_cur,
                    &mut ad_fused,
                    0,
                    prefix_len,
                    PagedPass::Prefill,
                    None,
                    rope_offset,
                    &mut None,
                )?;
                let want = unfused_forward_paged_ref(
                    &attn,
                    &x_cur,
                    &mut ad_ref,
                    0,
                    prefix_len,
                    PagedPass::Prefill,
                    rope_offset,
                )?;
                assert_outputs_close(&got, &want, 2e-2, &format!("{label}_{case_name}"))?;
            }
        }

        // 4: Non-aligned straddles across int8_query_from = 256 on INT8-KTM
        for (committed, rows) in [(252u32, 8u32), (228u32, 32u32)] {
            let Some(mut ad_fused) = make_d256_adapter(4, 32, MetalDtype::Int8, true, 512) else {
                return Ok(());
            };
            let Some(mut ad_ref) = make_d256_adapter(4, 32, MetalDtype::Int8, true, 512) else {
                return Ok(());
            };
            for ad in [&mut ad_fused, &mut ad_ref] {
                ad.reset_for_new_request(1).map_err(Error::from_reason)?;
                ad.allocate_suffix_blocks(committed + rows)
                    .map_err(Error::from_reason)?;
                ad.record_tokens(&(0..committed).collect::<Vec<_>>())
                    .map_err(Error::from_reason)?;
            }
            let x_pre = make_x(i64::from(committed), 2.7)?;
            let _ = attn.forward_paged(
                &x_pre,
                &mut ad_fused,
                0,
                0,
                PagedPass::Prefill,
                None,
                0,
                &mut None,
            )?;
            let _ =
                unfused_forward_paged_ref(&attn, &x_pre, &mut ad_ref, 0, 0, PagedPass::Prefill, 0)?;
            for ad in [&mut ad_fused, &mut ad_ref] {
                ad.record_tokens(&(committed..committed + rows).collect::<Vec<_>>())
                    .map_err(Error::from_reason)?;
            }
            let x_straddle = make_x(i64::from(rows), 4.1)?;
            let got = attn.forward_paged(
                &x_straddle,
                &mut ad_fused,
                0,
                committed,
                PagedPass::Prefill,
                None,
                committed as i32,
                &mut None,
            )?;
            let want = unfused_forward_paged_ref(
                &attn,
                &x_straddle,
                &mut ad_ref,
                0,
                committed,
                PagedPass::Prefill,
                committed as i32,
            )?;
            assert_outputs_close(
                &got,
                &want,
                2e-2,
                &format!("int8_ktm_straddle_{committed}_{rows}"),
            )?;
        }

        // 5: Gate-free staged-query-only unaligned straddle (`252 + 12` = piece 0
        // of 4 rows falling back to ordinary staging + piece 1 of 8 rows reusing
        // `q_staged` at `row_offset = 4`, NOT `0`).
        {
            let committed = 252u32;
            let rows = 12u32;
            let Some(mut ad_staged) = make_d256_adapter(4, 32, MetalDtype::Int8, true, 512) else {
                return Ok(());
            };
            let Some(mut ad_ref) = make_d256_adapter(4, 32, MetalDtype::Int8, true, 512) else {
                return Ok(());
            };
            for ad in [&mut ad_staged, &mut ad_ref] {
                ad.reset_for_new_request(1).map_err(Error::from_reason)?;
                ad.allocate_suffix_blocks(committed + rows)
                    .map_err(Error::from_reason)?;
                ad.record_tokens(&(0..committed).collect::<Vec<_>>())
                    .map_err(Error::from_reason)?;
            }
            let x_pre = make_x(i64::from(committed), 5.3)?;
            let _ = attn.forward_paged(
                &x_pre,
                &mut ad_staged,
                0,
                0,
                PagedPass::Prefill,
                None,
                0,
                &mut None,
            )?;
            let _ = attn.forward_paged(
                &x_pre,
                &mut ad_ref,
                0,
                0,
                PagedPass::Prefill,
                None,
                0,
                &mut None,
            )?;
            for ad in [&mut ad_staged, &mut ad_ref] {
                ad.record_tokens(&(committed..committed + rows).collect::<Vec<_>>())
                    .map_err(Error::from_reason)?;
            }
            // Build distinct queries/keys/values per row so reading rows 0..7
            // instead of 4..11 fails unmistakably.
            let x_cur = make_x(i64::from(rows), 7.1)?;
            let (q_raw, _gate, k_raw, v_raw) = attn.project_mixer(&x_cur, 1, i64::from(rows))?;
            let k_4d = k_raw.reshape(&[1, i64::from(rows), 4, 256])?;
            let v_4d = v_raw.reshape(&[1, i64::from(rows), 4, 256])?;
            let q_norm = attn.q_norm.forward(&q_raw)?;
            let k_norm = attn.k_norm.forward(&k_4d)?;
            let q_rot = attn
                .rope
                .forward(
                    &q_norm.transpose(Some(&[0, 2, 1, 3]))?,
                    Some(committed as i32),
                )?
                .transpose(Some(&[0, 2, 1, 3]))?;
            let k_rot = attn
                .rope
                .forward(
                    &k_norm.transpose(Some(&[0, 2, 1, 3]))?,
                    Some(committed as i32),
                )?
                .transpose(Some(&[0, 2, 1, 3]))?;
            paged_store(
                &mut ad_staged,
                0,
                committed,
                PagedPass::Prefill,
                &k_rot,
                &v_4d,
            )?;
            paged_store(&mut ad_ref, 0, committed, PagedPass::Prefill, &k_rot, &v_4d)?;

            // Stage `q_rot` into `[Hkv=4, stride=32, G=6, D=256]` BF16 with zero padding.
            let q_grouped = q_rot
                .reshape(&[i64::from(rows), 4, 6, 256])?
                .transpose(Some(&[1, 0, 2, 3]))?;
            let pad_zeros =
                MxArray::zeros(&[4, 32 - i64::from(rows), 6, 256], Some(DType::BFloat16))?;
            let q_staged = MxArray::concatenate(&q_grouped, &pad_zeros, 1)?;
            let guard = PrefillScopeGuard::arm(
                None,
                Some(&q_staged),
                committed as i32,
                rows as i32,
                24,
                4,
                256,
            );
            let got = paged_attend(
                &mut ad_staged,
                0,
                committed,
                PagedPass::Prefill,
                &q_rot,
                attn.scale,
                DType::BFloat16,
            )?;
            assert_eq!(
                guard.disarm(),
                0,
                "gate-free scope must fuse zero gate rows"
            );
            let want = paged_attend(
                &mut ad_ref,
                0,
                committed,
                PagedPass::Prefill,
                &q_rot,
                attn.scale,
                DType::BFloat16,
            )?;
            assert_outputs_close(
                &got,
                &want,
                1e-4,
                "gate_free_staged_unaligned_straddle_252_12",
            )?;
        }
        Ok(())
    }

    /// Direct kernel + end-to-end parity for Metal `qwen35_qkv_prep_int8_vllm_d256`
    /// (`kv_mode = 3`, 5D INT8 vLLM K-pool `[nb, 4, 16, 16, 16]`, 4D INT8 V-pool
    /// `[nb, 4, 256, 16]`, 3D f32 scales `[nb, 4, 16]`) on Qwen3.5 9B geometry
    /// (`16Q / 4KV, D = 256, BS = 16`):
    ///
    /// 1. Direct FFI parity for `T = 1` (compact decode `kv_mode = 3 | 0x100`,
    ///    `chunk_stride = 1`) and `T = 37` (prefill `kv_mode = 3`, `chunk_stride = 64`),
    ///    comparing `q_out` (<= 1 BF16 ULP + exact zero padding), `k_cache` (<= 1 code),
    ///    `k_scale` (<= 1 BF16 ULP), and bit-exact 0-ULP `v_cache` / `v_scale` against
    ///    unfused `q_norm + k_norm + RoPE + reshape_and_cache_int8_kv_bfloat16_t_hd256`.
    /// 2. End-to-end `forward_paged` prefill (`T = 37`) + multi-step `M = 1` decode
    ///    (`PagedPass::Decode`, crossing block boundaries, with both standard and
    ///    compressed VLM `rope_position_offset`, and both block-ordered and interleaved
    ///    `q_proj`) vs `unfused_forward_paged_ref`.
    #[cfg(target_os = "macos")]
    #[test]
    fn qwen35_qkv_prep_int8_vllm_d256_parity_prefill_and_decode() -> Result<()> {
        if mlx_core::test_support::paged_prefill_unsupported(
            "qwen35_qkv_prep_int8_vllm_d256_parity_prefill_and_decode",
        ) {
            return Ok(());
        }
        use mlx_paged_attn::metal::MetalDtype;

        unsafe extern "C" {
            fn mlx_qwen35_paged_qkv_prep_forward(
                q_raw: *mut mlx_sys::mlx_array,
                k_raw: *mut mlx_sys::mlx_array,
                v_raw: *mut mlx_sys::mlx_array,
                wq: *mut mlx_sys::mlx_array,
                wk: *mut mlx_sys::mlx_array,
                slot_mapping: *mut mlx_sys::mlx_array,
                k_pool: *mut mlx_sys::mlx_array,
                v_pool: *mut mlx_sys::mlx_array,
                k_scale: *mut mlx_sys::mlx_array,
                v_scale: *mut mlx_sys::mlx_array,
                num_q_heads: i32,
                num_kv_heads: i32,
                head_size: i32,
                block_size: i32,
                rope_dims: i32,
                rope_offset: i32,
                eps: f32,
                rope_base: f32,
                rope_scale: f32,
                kv_mode: u32,
                out_q_staged: *mut *mut mlx_sys::mlx_array,
                out_k_pool: *mut *mut mlx_sys::mlx_array,
                out_v_pool: *mut *mut mlx_sys::mlx_array,
                out_k_scale: *mut *mut mlx_sys::mlx_array,
                out_v_scale: *mut *mut mlx_sys::mlx_array,
            ) -> bool;
        }

        let bf16_ulp_diff = |a: u16, b: u16| -> u32 {
            assert_ne!(a & 0x7f80, 0x7f80, "non-finite bf16 a=0x{a:04x}");
            assert_ne!(b & 0x7f80, 0x7f80, "non-finite bf16 b=0x{b:04x}");
            let ord = |bits: u16| -> i32 {
                let mag = i32::from(bits & 0x7fff);
                if (bits & 0x8000) != 0 { -mag } else { mag }
            };
            (ord(a) - ord(b)).unsigned_abs()
        };

        let make_x = |rows: i64, salt: f32| -> Result<MxArray> {
            let vals: Vec<f32> = (0..(rows as usize * 256))
                .map(|i| ((i as f32) * 0.173 + salt).sin() * 0.35)
                .collect();
            MxArray::from_float32(&vals, &[1, rows, 256])?.astype(DType::BFloat16)
        };

        // Part 1: Direct FFI parity on T = 1 (decode compact-Q) and T = 37 (prefill).
        let attn_9b = build_d256_test_attention(256, 16, 4, false)?;
        for (label, num_tokens, first_pos, rope_offset, compact_q) in [
            ("decode_t1_compact", 1u32, 19u32, 13i32, true),
            ("prefill_t37", 37u32, 19u32, 13i32, false),
        ] {
            let Some(mut ad_fused) = make_d256_adapter(4, 16, MetalDtype::Int8, false, 128) else {
                return Ok(());
            };
            let Some(mut ad_ref) = make_d256_adapter(4, 16, MetalDtype::Int8, false, 128) else {
                return Ok(());
            };
            let total_tokens = first_pos + num_tokens;
            for ad in [&mut ad_fused, &mut ad_ref] {
                ad.reset_for_new_request(1).map_err(Error::from_reason)?;
                ad.allocate_suffix_blocks(total_tokens)
                    .map_err(Error::from_reason)?;
                ad.record_tokens(&(0..total_tokens).collect::<Vec<_>>())
                    .map_err(Error::from_reason)?;
            }

            let slots_fused = ad_fused
                .build_slot_mapping(first_pos, num_tokens)
                .map_err(Error::from_reason)?;
            let slots_ref = ad_ref
                .build_slot_mapping(first_pos, num_tokens)
                .map_err(Error::from_reason)?;
            assert_eq!(slots_fused, slots_ref, "{label}: slot mappings diverged");
            let slot_arr = MxArray::from_int64(&slots_fused, &[i64::from(num_tokens)])?;

            let x = make_x(i64::from(num_tokens), if compact_q { 0.7 } else { 2.3 })?;
            let (q_raw, _gate, k_raw_flat, v_raw_flat) =
                attn_9b.project_mixer(&x, 1, i64::from(num_tokens))?;
            let k_raw = k_raw_flat.reshape(&[1, i64::from(num_tokens), 4, 256])?;
            let v_raw = v_raw_flat.reshape(&[1, i64::from(num_tokens), 4, 256])?;

            let (kp_in, vp_in, ks_in, vs_in, kv_mode) = ad_fused
                .native_fused_write_pool_arrays(0)
                .map_err(Error::from_reason)?;
            assert_eq!(
                kv_mode, 3,
                "{label}: INT8 vLLM pool must report kv_mode == 3"
            );

            let ffi_kv_mode = if compact_q { kv_mode | 0x100 } else { kv_mode };
            let mut out_q_staged: *mut mlx_sys::mlx_array = std::ptr::null_mut();
            let mut out_k_pool: *mut mlx_sys::mlx_array = std::ptr::null_mut();
            let mut out_v_pool: *mut mlx_sys::mlx_array = std::ptr::null_mut();
            let mut out_k_scale: *mut mlx_sys::mlx_array = std::ptr::null_mut();
            let mut out_v_scale: *mut mlx_sys::mlx_array = std::ptr::null_mut();
            let ok = unsafe {
                mlx_qwen35_paged_qkv_prep_forward(
                    q_raw.as_raw_ptr(),
                    k_raw.as_raw_ptr(),
                    v_raw.as_raw_ptr(),
                    attn_9b.q_norm.weight().as_raw_ptr(),
                    attn_9b.k_norm.weight().as_raw_ptr(),
                    slot_arr.as_raw_ptr(),
                    kp_in.as_raw_ptr(),
                    vp_in.as_raw_ptr(),
                    ks_in.as_raw_ptr(),
                    vs_in.as_raw_ptr(),
                    16,
                    4,
                    256,
                    16,
                    attn_9b.rope.dims(),
                    rope_offset,
                    attn_9b.q_norm.eps_f32(),
                    attn_9b.rope.base(),
                    attn_9b.rope.scale(),
                    ffi_kv_mode,
                    &mut out_q_staged,
                    &mut out_k_pool,
                    &mut out_v_pool,
                    &mut out_k_scale,
                    &mut out_v_scale,
                )
            };
            assert!(
                ok && !out_q_staged.is_null()
                    && !out_k_pool.is_null()
                    && !out_v_pool.is_null()
                    && !out_k_scale.is_null()
                    && !out_v_scale.is_null(),
                "{label}: mlx_qwen35_paged_qkv_prep_forward failed for kv_mode={ffi_kv_mode:#x}"
            );
            let q_staged = MxArray::from_handle(out_q_staged, "test.q_staged")?;
            let kp_fused = MxArray::from_handle(out_k_pool, "test.k_pool")?;
            let vp_fused = MxArray::from_handle(out_v_pool, "test.v_pool")?;
            let ks_fused = MxArray::from_handle(out_k_scale, "test.k_scale")?;
            let vs_fused = MxArray::from_handle(out_v_scale, "test.v_scale")?;

            let expected_stride = if compact_q {
                1i64
            } else {
                i64::from(num_tokens.div_ceil(32) * 32)
            };
            assert_eq!(
                q_staged.shape()?.as_ref(),
                &[4, expected_stride, 4, 256],
                "{label}: unexpected q_staged shape"
            );

            // Unfused reference: q_norm + k_norm + RoPE + reshape_and_cache_int8_kv_bfloat16_t_hd256.
            let q_norm = attn_9b.q_norm.forward(&q_raw)?;
            let k_norm = attn_9b.k_norm.forward(&k_raw)?;
            let q_ref = attn_9b
                .rope
                .forward(&q_norm.transpose(Some(&[0, 2, 1, 3]))?, Some(rope_offset))?
                .transpose(Some(&[0, 2, 1, 3]))?;
            let k_ref = attn_9b
                .rope
                .forward(&k_norm.transpose(Some(&[0, 2, 1, 3]))?, Some(rope_offset))?
                .transpose(Some(&[0, 2, 1, 3]))?;
            let k_ref_3d = k_ref.reshape(&[i64::from(num_tokens), 4, 256])?;
            let v_ref_3d = v_raw.reshape(&[i64::from(num_tokens), 4, 256])?;
            ad_ref
                .update_keys_values_native_with_slot_mapping(
                    0, &k_ref_3d, &v_ref_3d, &slot_arr, num_tokens,
                )
                .map_err(Error::from_reason)?;
            let (kp_ref, vp_ref, ks_ref, vs_ref, _) = ad_ref
                .native_fused_write_pool_arrays(0)
                .map_err(Error::from_reason)?;

            // Compare q_out (zero-copy reshape on compact decode; slice+transpose on prefill).
            let q_fused_4d = if compact_q {
                q_staged.reshape(&[1, 1, 16, 256])?
            } else {
                q_staged
                    .slice(&[0, 0, 0, 0], &[4, i64::from(num_tokens), 4, 256])?
                    .transpose(Some(&[1, 0, 2, 3]))?
                    .reshape(&[1, i64::from(num_tokens), 16, 256])?
            };
            MxArray::eval_arrays(&[
                &q_staged,
                &q_fused_4d,
                &q_ref,
                &kp_fused,
                &vp_fused,
                &ks_fused,
                &vs_fused,
                &kp_ref,
                &vp_ref,
                &ks_ref,
                &vs_ref,
            ])?;

            let q_got_u16 = q_fused_4d.to_uint16_native()?;
            let q_want_u16 = q_ref.to_uint16_native()?;
            assert_eq!(q_got_u16.len(), q_want_u16.len());
            let mut max_q_ulp = 0u32;
            for (&a, &b) in q_got_u16.iter().zip(q_want_u16.iter()) {
                max_q_ulp = max_q_ulp.max(bf16_ulp_diff(a, b));
            }
            assert!(
                max_q_ulp <= 1,
                "{label}: q_out max BF16 ULP diff {max_q_ulp} > 1"
            );

            if !compact_q && expected_stride > i64::from(num_tokens) {
                let pad_slice = q_staged.slice(
                    &[0, i64::from(num_tokens), 0, 0],
                    &[4, expected_stride, 4, 256],
                )?;
                let pad_u16 = pad_slice.to_uint16_native()?;
                assert!(
                    pad_u16.iter().all(|&bits| bits == 0),
                    "{label}: q_staged padding rows must be exact zero"
                );
            }

            // Compare written slots in k_cache [nb, 4, 16, 16, 16], v_cache [nb, 4, 256, 16],
            // k_scale [nb, 4, 16], v_scale [nb, 4, 16].
            let kc_got = kp_fused.to_int8()?;
            let kc_want = kp_ref.to_int8()?;
            let vc_got = vp_fused.to_int8()?;
            let vc_want = vp_ref.to_int8()?;
            let ks_got = ks_fused.to_float32_vec()?;
            let ks_want = ks_ref.to_float32_vec()?;
            let vs_got = vs_fused.to_float32_vec()?;
            let vs_want = vs_ref.to_float32_vec()?;

            assert_eq!(kc_got.len(), kc_want.len());
            assert_eq!(vc_got.len(), vc_want.len());
            assert_eq!(ks_got.len(), ks_want.len());
            assert_eq!(vs_got.len(), vs_want.len());

            let bs = 16usize;
            let nkv = 4usize;
            let mut max_k_code_diff = 0i32;
            for &slot in &slots_fused {
                let blk = (slot as usize) / bs;
                let off = (slot as usize) % bs;
                for h in 0..nkv {
                    let bh = blk * nkv + h;
                    let s_idx = bh * bs + off;
                    assert_eq!(
                        vs_got[s_idx].to_bits(),
                        vs_want[s_idx].to_bits(),
                        "{label}: v_scale mismatch at slot={slot} h={h}"
                    );
                    let ks_diff = (ks_got[s_idx] - ks_want[s_idx]).abs();
                    let ks_tol = ks_want[s_idx].abs() * 1e-2 + 1e-6;
                    assert!(
                        ks_diff <= ks_tol,
                        "{label}: k_scale diff {ks_diff} > {ks_tol} at slot={slot} h={h} \
                         (got={}, want={})",
                        ks_got[s_idx],
                        ks_want[s_idx]
                    );
                    for d in 0..256usize {
                        let v_idx = (bh * 256 + d) * bs + off;
                        assert_eq!(
                            vc_got[v_idx], vc_want[v_idx],
                            "{label}: v_cache mismatch at slot={slot} h={h} d={d}"
                        );
                        let k_idx = ((bh * 16 + d / 16) * bs + off) * 16 + (d % 16);
                        let kd = (i32::from(kc_got[k_idx]) - i32::from(kc_want[k_idx])).abs();
                        max_k_code_diff = max_k_code_diff.max(kd);
                    }
                }
            }
            assert!(
                max_k_code_diff <= 1,
                "{label}: k_cache max int8 code diff {max_k_code_diff} > 1"
            );
        }

        // Part 2: End-to-end `forward_paged` prefill (T = 37) + multi-step `M = 1` decode
        // across block boundaries (positions 37..52) on 16Q/4KV, D=256, BS=16 INT8 vLLM,
        // exercising both QGateBlock and interleaved q_proj plus VLM-style rope_offset delta.
        for (q_layout, finalize_block) in [("qgate_block", true), ("interleaved", false)] {
            let attn = build_d256_test_attention(256, 16, 4, finalize_block)?;
            let Some(mut ad_fused) = make_d256_adapter(4, 16, MetalDtype::Int8, false, 128) else {
                return Ok(());
            };
            let Some(mut ad_ref) = make_d256_adapter(4, 16, MetalDtype::Int8, false, 128) else {
                return Ok(());
            };
            let prefill_len = 37u32;
            let decode_steps = 15u32; // crosses block boundary at 48 (3 * 16)
            for ad in [&mut ad_fused, &mut ad_ref] {
                ad.reset_for_new_request(1).map_err(Error::from_reason)?;
                ad.allocate_suffix_blocks(prefill_len + decode_steps)
                    .map_err(Error::from_reason)?;
                ad.record_tokens(&(0..prefill_len).collect::<Vec<_>>())
                    .map_err(Error::from_reason)?;
            }

            let x_pre = make_x(i64::from(prefill_len), 0.9)?;
            let got_pre = attn.forward_paged(
                &x_pre,
                &mut ad_fused,
                0,
                0,
                PagedPass::Prefill,
                None,
                0,
                &mut None,
            )?;
            let want_pre =
                unfused_forward_paged_ref(&attn, &x_pre, &mut ad_ref, 0, 0, PagedPass::Prefill, 0)?;
            assert_outputs_close(&got_pre, &want_pre, 2e-2, &format!("{q_layout}_prefill37"))?;

            for step in 0..decode_steps {
                let pos = prefill_len + step;
                let rope_offset = if step % 2 == 0 {
                    pos as i32
                } else {
                    (pos as i32) - 12 // compressed VLM M-RoPE delta
                };
                for ad in [&mut ad_fused, &mut ad_ref] {
                    ad.record_tokens(&[pos]).map_err(Error::from_reason)?;
                }
                let x_dec = make_x(1, 3.1 + step as f32 * 0.4)?;
                let got_dec = attn.forward_paged(
                    &x_dec,
                    &mut ad_fused,
                    0,
                    pos,
                    PagedPass::Decode,
                    None,
                    rope_offset,
                    &mut None,
                )?;
                let want_dec = unfused_forward_paged_ref(
                    &attn,
                    &x_dec,
                    &mut ad_ref,
                    0,
                    pos,
                    PagedPass::Decode,
                    rope_offset,
                )?;
                assert_outputs_close(
                    &got_dec,
                    &want_dec,
                    2e-2,
                    &format!("{q_layout}_decode_pos{pos}"),
                )?;
            }
        }
        Ok(())
    }
}
