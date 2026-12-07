pub(crate) use mlx_core::models::qwen3_5::dflash2::compiled::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quantized_linear::LinearProj;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::cache::DFlash2ContextCache;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::layers::{DraftLayerOutput, DraftResidual};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::selector::SelectorPath;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::spanned_head::{
    DraftAf4G64CacheEntry, ResolvedDraftHead, SpannedDraftHeads, SpannedVocabLayout,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::{DFlash2Model, EmbeddedLmHead};
#[allow(unused_imports)]
pub(crate) use mlx_core::nn::Embedding;
#[allow(unused_imports)]
pub(crate) use mlx_sys as sys;
#[allow(unused_imports)]
pub(crate) use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
#[allow(unused_imports)]
pub(crate) use std::sync::{Arc, Mutex};

mod tests {
    use super::*;

    #[test]
    fn cuda_bucketed_ctx_len_covers_pow2_buckets_and_preserves_small_windows() {
        // Small synthetic windows (< 256) stay unbucketed for exact eager parity tests.
        assert_eq!(bucketed_ctx_len_for_cuda(0, 3, 8, 3, 16), None);
        assert_eq!(bucketed_ctx_len_for_cuda(0, 16, 64, 8, 72), None);

        // Production 2048-slot ring (capacity = 2056, rows = 8): 4 fixed buckets.
        assert_eq!(bucketed_ctx_len_for_cuda(0, 1, 2048, 8, 2056), Some(256));
        assert_eq!(bucketed_ctx_len_for_cuda(0, 256, 2048, 8, 2056), Some(256));
        assert_eq!(bucketed_ctx_len_for_cuda(0, 257, 2048, 8, 2056), Some(512));
        assert_eq!(bucketed_ctx_len_for_cuda(0, 512, 2048, 8, 2056), Some(512));
        assert_eq!(bucketed_ctx_len_for_cuda(0, 513, 2048, 8, 2056), Some(1024));
        assert_eq!(
            bucketed_ctx_len_for_cuda(0, 1024, 2048, 8, 2056),
            Some(1024)
        );
        assert_eq!(
            bucketed_ctx_len_for_cuda(0, 1025, 2048, 8, 2056),
            Some(2048)
        );
        assert_eq!(
            bucketed_ctx_len_for_cuda(1, 2048, 2048, 8, 2056),
            Some(2048)
        );

        // Wrapped (end > slots), empty, or insufficient capacity returns None.
        assert_eq!(bucketed_ctx_len_for_cuda(2, 2049, 2048, 8, 2056), None);
        assert_eq!(bucketed_ctx_len_for_cuda(0, 0, 2048, 8, 2056), None);
        assert_eq!(bucketed_ctx_len_for_cuda(0, 200, 2048, 8, 260), None);
    }

    #[test]
    fn bucketed_linear_mask_matches_exact_visibility_and_masks_gap() {
        // Unwrapped window near sliding boundary: start=1, end=2048, bucket=2048, rows=8.
        let mask = build_bucketed_linear_mask(2048, 8, 1, 2048, 2048, 2048, false).unwrap();
        assert_eq!(mask.shape().unwrap().as_ref(), [1, 1, 8, 2056]);
        let vals = mask.astype(DType::Int32).unwrap().to_int32().unwrap();
        for r in 0..8usize {
            let query = 2048 + r as i64;
            let row = &vals[r * 2056..(r + 1) * 2056];
            for (k, &val) in row.iter().enumerate().take(2048usize) {
                let expected = i32::from(k >= 1 && (query - k as i64) < 2048);
                assert_eq!(val, expected, "r={r} k={k}");
            }
            for j in 0..8usize {
                assert_eq!(row[2048 + j], 1, "r={r} tail j={j}");
            }
        }

        // Causal mode on the same boundary: tail columns are strictly lower-triangular.
        let causal_mask = build_bucketed_linear_mask(2048, 8, 1, 2048, 2048, 2048, true).unwrap();
        assert_eq!(causal_mask.shape().unwrap().as_ref(), [1, 1, 8, 2056]);
        let cvals = causal_mask
            .astype(DType::Int32)
            .unwrap()
            .to_int32()
            .unwrap();
        for r in 0..8usize {
            let query = 2048 + r as i64;
            let row = &cvals[r * 2056..(r + 1) * 2056];
            for (k, &val) in row.iter().enumerate().take(2048usize) {
                let expected = i32::from(k >= 1 && (query - k as i64) < 2048);
                assert_eq!(val, expected, "causal r={r} k={k}");
            }
            for j in 0..8usize {
                let expected = i32::from(j <= r);
                assert_eq!(row[2048 + j], expected, "causal r={r} tail j={j}");
            }
        }

        // Smaller bucket with gap slots [100..256) masked out, both non-causal and causal.
        for is_causal in [false, true] {
            let mask2 = build_bucketed_linear_mask(100, 8, 0, 100, 256, 2048, is_causal).unwrap();
            assert_eq!(mask2.shape().unwrap().as_ref(), [1, 1, 8, 264]);
            let vals2 = mask2.astype(DType::Int32).unwrap().to_int32().unwrap();
            for r in 0..8usize {
                let row = &vals2[r * 264..(r + 1) * 264];
                assert!(row[..100].iter().all(|&v| v == 1));
                assert!(row[100..256].iter().all(|&v| v == 0));
                for j in 0..8usize {
                    let expected = i32::from(!is_causal || j <= r);
                    assert_eq!(
                        row[256 + j],
                        expected,
                        "causal={is_causal} r={r} tail j={j}"
                    );
                }
            }
        }

        // Negative gap in causal mode (`query_base < end`): future context rows are also masked.
        let neg_gap = build_bucketed_linear_mask(98, 8, 0, 100, 256, 2048, true).unwrap();
        let nvals = neg_gap.astype(DType::Int32).unwrap().to_int32().unwrap();
        for r in 0..8usize {
            let query = 98 + r as i64;
            let row = &nvals[r * 264..(r + 1) * 264];
            for (k, &val) in row[..256].iter().enumerate() {
                let expected = i32::from(k < 100 && (k as i64) <= query);
                assert_eq!(val, expected, "neg_gap r={r} k={k}");
            }
            for j in 0..8usize {
                let expected = i32::from(100 + j as i64 <= query);
                assert_eq!(row[256 + j], expected, "neg_gap r={r} tail j={j}");
            }
        }
    }

    #[test]
    fn compiled_fn_ids_separate_metal_nax_admission_tier_and_match_erase_masks() {
        let model_id = 0x1_2345u64;
        // Solo body IDs separate `<= 2112` vs `> 2112` key rows and remain under
        // `COMPILED_DRAFT_TAG` erase mask `0xffff_ffff_ffff_0000`.
        let solo_nax = compiled_body_fn_id(model_id, true, false, 8);
        let solo_sdpa = compiled_body_fn_id(model_id, true, true, 8);
        assert_ne!(solo_nax, solo_sdpa);
        let solo_erase_val = COMPILED_DRAFT_TAG | ((model_id & 0xffff_ffff) << 16);
        assert_eq!(solo_nax & 0xffff_ffff_ffff_0000, solo_erase_val);
        assert_eq!(solo_sdpa & 0xffff_ffff_ffff_0000, solo_erase_val);
        // Must never collide with embedded graphs (bit 12 is always 0 for body).
        assert_eq!(solo_sdpa & (1u64 << 12), 0);

        // Batched body IDs encode `(n_lanes, mask_bitmask, nax_bitmask, rows)`
        // disjointly without overlapping the erase mask `COMPILED_DRAFT_BATCHED_ERASE_MASK`.
        let batch_erase_val = COMPILED_DRAFT_BATCHED_TAG | ((model_id & 0x001f_ffff) << 27);
        let mut seen = std::collections::HashSet::new();
        for n in [2usize, 4, 8] {
            for mask_bits in [0x00u8, 0x03, 0x0f, 0xff] {
                for nax_bits in [0x00u8, 0x01, 0x0e, 0xff] {
                    for rows in [2i64, 8, 256] {
                        let id = compiled_batched_fn_id(model_id, n, mask_bits, nax_bits, rows);
                        assert_eq!(id & COMPILED_DRAFT_BATCHED_ERASE_MASK, batch_erase_val);
                        assert!(
                            seen.insert(id),
                            "batched fn_id collision for n={n} mask={mask_bits:#x} nax={nax_bits:#x} rows={rows}"
                        );
                    }
                }
            }
        }
    }
}
