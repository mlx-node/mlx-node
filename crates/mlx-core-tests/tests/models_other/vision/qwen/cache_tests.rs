use std::collections::HashSet;

use mlx_core::array::{DType, MxArray};
use mlx_core::engine::cache::ImageCacheDigest;
use mlx_core::vision::qwen::cache::{
    METAL_ALLOC_PAGE_BYTES, VISION_CACHE_MAX_BYTES, VISION_GIB, VisionCacheInner, VisionCacheMiss,
    VisionFeatureCacheKey, VisionImageRequest, VisionMemoryCapSource, VisionMemorySnapshot,
    lookup_vision_feature_cache, partition_vision_cache_misses, plan_vision_image_requests,
    projected_vision_feature_bytes, resolve_vision_memory_budget, vision_array_bytes,
};

fn digest(word: u64) -> ImageCacheDigest {
    ImageCacheDigest::from_test_word(word)
}

fn key(image_hash: u64, grid_thw: [i32; 3]) -> VisionFeatureCacheKey {
    VisionFeatureCacheKey {
        image_hash: digest(image_hash),
        grid_thw,
    }
}

fn request(key: VisionFeatureCacheKey, patch_start: i64, patch_count: i64) -> VisionImageRequest {
    VisionImageRequest {
        key,
        patch_start,
        patch_count,
        feature_count: patch_count,
    }
}

fn feature(value: f32) -> MxArray {
    let array = MxArray::from_float32(&[value], &[1]).unwrap();
    array.eval();
    array
}

fn snapshot(
    total: u64,
    mlx_limit: u64,
    metal_limit: u64,
    active: u64,
    metal_current: u64,
    allocator_cache: u64,
) -> VisionMemorySnapshot {
    VisionMemorySnapshot {
        total_system_memory_bytes: total,
        mlx_memory_limit_bytes: mlx_limit,
        metal_working_set_bytes: metal_limit,
        allocator_active_bytes: active,
        allocator_active_probe_ok: active > 0,
        metal_current_allocated_bytes: metal_current,
        metal_current_probe_ok: metal_current > 0,
        allocator_cache_bytes: allocator_cache,
        ledger: None,
    }
}

fn miss(key: VisionFeatureCacheKey, patch_count: i64) -> VisionCacheMiss {
    VisionCacheMiss {
        request: request(key, 0, patch_count),
        request_indices: vec![0],
    }
}

#[test]
fn plans_per_image_ranges_and_rejects_invalid_geometry() {
    let planned = plan_vision_image_requests(&[1, 4, 4, 2, 2, 4], &[digest(10), digest(20)], 32, 2)
        .expect("valid image geometry");
    assert_eq!(planned[0].patch_start, 0);
    assert_eq!(planned[0].patch_count, 16);
    assert_eq!(planned[0].feature_count, 4);
    assert_eq!(planned[1].patch_start, 16);
    assert_eq!(planned[1].patch_count, 16);
    assert_eq!(planned[1].feature_count, 4);

    assert!(plan_vision_image_requests(&[1, 4, 4], &[digest(1), digest(2)], 16, 2).is_err());
    assert!(plan_vision_image_requests(&[1, 3, 4], &[digest(1)], 12, 2).is_err());
    assert!(plan_vision_image_requests(&[1, 4, 4], &[digest(1)], 15, 2).is_err());
    assert!(plan_vision_image_requests(&[0, 4, 4], &[digest(1)], 0, 2).is_err());
}

#[test]
fn partitions_at_boundary_over_boundary_and_single_oversize_image() {
    let a = key(1, [1, 1, 1]);
    let b = key(2, [1, 1, 1]);
    let exact = vec![miss(a, 16_000), miss(b, 16_768)];
    assert_eq!(partition_vision_cache_misses(&exact, 32_768), vec![0..2]);

    let over = vec![miss(a, 16_000), miss(b, 16_769)];
    assert_eq!(
        partition_vision_cache_misses(&over, 32_768),
        vec![0..1, 1..2]
    );

    let oversize = vec![miss(a, 40_000)];
    assert_eq!(partition_vision_cache_misses(&oversize, 32_768), vec![0..1]);
}

#[test]
fn cache_reuses_appended_images_preserves_order_and_deduplicates_misses() {
    let a = key(10, [1, 2, 2]);
    let b = key(20, [1, 2, 2]);
    let c = key(30, [1, 2, 2]);
    let mut cache = VisionCacheInner::new();
    let no_protection = HashSet::new();
    cache.insert(a, feature(1.0), 4, &no_protection, usize::MAX);
    cache.insert(b, feature(2.0), 4, &no_protection, usize::MAX);

    let appended = [request(a, 0, 4), request(b, 4, 4), request(c, 8, 4)];
    let (_, misses, hits) = lookup_vision_feature_cache(&mut cache, &appended);
    assert_eq!(hits, 2);
    assert_eq!(misses.len(), 1);
    assert_eq!(misses[0].request.key, c);

    let reordered = [request(b, 0, 4), request(a, 4, 4)];
    let (ordered, misses, hits) = lookup_vision_feature_cache(&mut cache, &reordered);
    assert_eq!(hits, 2);
    assert!(misses.is_empty());
    assert_eq!(
        ordered[0].as_ref().unwrap().to_float32().unwrap().to_vec(),
        [2.0]
    );
    assert_eq!(
        ordered[1].as_ref().unwrap().to_float32().unwrap().to_vec(),
        [1.0]
    );

    let mut duplicate_cache = VisionCacheInner::new();
    duplicate_cache.insert(b, feature(2.0), 4, &no_protection, usize::MAX);
    let duplicated = [request(a, 0, 4), request(a, 4, 4), request(b, 8, 4)];
    let (_, misses, hits) = lookup_vision_feature_cache(&mut duplicate_cache, &duplicated);
    assert_eq!(hits, 1);
    assert_eq!(misses.len(), 1, "duplicate A should be encoded once");
    assert_eq!(misses[0].request_indices, vec![0, 1]);
}

#[test]
fn cache_key_includes_grid_for_identical_content_hash() {
    let requests = [
        request(key(42, [1, 2, 2]), 0, 4),
        request(key(42, [1, 4, 4]), 4, 16),
    ];
    let mut cache = VisionCacheInner::new();
    let (_, misses, hits) = lookup_vision_feature_cache(&mut cache, &requests);
    assert_eq!(hits, 0);
    assert_eq!(misses.len(), 2);
    assert_ne!(misses[0].request.key, misses[1].request.key);
}

#[test]
fn mixed_hits_and_duplicate_miss_fill_exact_request_order() {
    let a = key(10, [1, 1, 1]);
    let b = key(20, [1, 1, 1]);
    let c = key(30, [1, 1, 1]);
    let mut cache = VisionCacheInner::new();
    let no_protection = HashSet::new();
    cache.insert(b, feature(2.0), 4, &no_protection, usize::MAX);
    cache.insert(c, feature(3.0), 4, &no_protection, usize::MAX);

    let requests = [
        request(b, 0, 1),
        request(a, 1, 1),
        request(a, 2, 1),
        request(c, 3, 1),
    ];
    let (mut ordered, misses, hits) = lookup_vision_feature_cache(&mut cache, &requests);
    assert_eq!(hits, 2);
    assert_eq!(misses.len(), 1);
    assert_eq!(misses[0].request_indices, vec![1, 2]);
    let encoded_a = feature(1.0);
    for &request_index in &misses[0].request_indices {
        ordered[request_index] = Some(encoded_a.clone());
    }
    let ordered: Vec<MxArray> = ordered.into_iter().map(Option::unwrap).collect();
    let refs: Vec<&MxArray> = ordered.iter().collect();
    let concatenated = MxArray::concatenate_many(refs, Some(0)).unwrap();
    assert_eq!(
        concatenated.to_float32().unwrap().to_vec(),
        [2.0, 1.0, 1.0, 3.0]
    );
}

#[test]
fn duplicate_images_count_once_for_cache_floor_but_once_per_request_for_concat() {
    let a = key(10, [1, 1, 1]);
    let b = key(20, [1, 1, 1]);
    let requests = [request(a, 0, 1), request(a, 1, 1), request(b, 2, 1)];
    // Each image is 1 * 8 * 2 = 16 raw bytes -> rounds up to 1 Metal page (16 KiB) individually,
    // while the single concatenated output buffer (48 raw bytes) also fits in 1 Metal page.
    let (request_bytes, protected_bytes) = projected_vision_feature_bytes(&requests, 8, 2);
    assert_eq!(
        request_bytes, METAL_ALLOC_PAGE_BYTES as u64,
        "concat (A, A, B) is one buffer rounded up once to 16 KiB"
    );
    assert_eq!(
        protected_bytes,
        2 * METAL_ALLOC_PAGE_BYTES as u64,
        "cache stores unique A and B as two separate 16 KiB buffers"
    );

    // Larger images where concat spans more pages than unique cache entries:
    // Each image = 10000 raw bytes (1 page); 3 copies in concat = 30000 bytes (2 pages);
    // 2 unique cached entries = 2 separate 1-page buffers (2 pages).
    let (req_mid, prot_mid) = projected_vision_feature_bytes(&requests, 5000, 2);
    assert_eq!(req_mid, 2 * METAL_ALLOC_PAGE_BYTES as u64);
    assert_eq!(prot_mid, 2 * METAL_ALLOC_PAGE_BYTES as u64);

    // Each image = 20000 raw bytes (2 pages = 32 KiB); 3 copies in concat = 60000 bytes (4 pages = 64 KiB);
    // 2 unique cached entries = 2 * 2 pages = 4 pages (64 KiB);
    // With 4 copies of A and 1 of B: concat = 100000 bytes (7 pages), unique = 2 * 2 = 4 pages.
    let requests_5 = [
        request(a, 0, 1),
        request(a, 1, 1),
        request(a, 2, 1),
        request(a, 3, 1),
        request(b, 4, 1),
    ];
    let (req_large, prot_large) = projected_vision_feature_bytes(&requests_5, 10_000, 2);
    assert_eq!(
        req_large,
        7 * METAL_ALLOC_PAGE_BYTES as u64,
        "single concat buffer of 100000 bytes rounds up to 7 Metal pages"
    );
    assert_eq!(
        prot_large,
        4 * METAL_ALLOC_PAGE_BYTES as u64,
        "2 unique images of 20000 bytes each occupy 2 * 2 = 4 Metal pages"
    );
}

#[test]
fn vision_array_bytes_rounds_up_to_16kib_metal_pages() {
    let page = METAL_ALLOC_PAGE_BYTES;
    let empty = MxArray::zeros(&[0, 8], Some(DType::BFloat16)).unwrap();
    assert_eq!(vision_array_bytes(&empty).unwrap(), 0);

    let four_bytes = MxArray::zeros(&[1], Some(DType::Float32)).unwrap();
    assert_eq!(vision_array_bytes(&four_bytes).unwrap(), page);

    let exact_page = MxArray::zeros(&[4096], Some(DType::Float32)).unwrap();
    assert_eq!(vision_array_bytes(&exact_page).unwrap(), page);

    let page_plus_one = MxArray::zeros(&[page as i64 + 1], Some(DType::Uint8)).unwrap();
    assert_eq!(vision_array_bytes(&page_plus_one).unwrap(), 2 * page);

    // [5, 2048] BF16 = 20480 raw bytes -> rounds up to 32768 (2 pages).
    let non_aligned_bf16 = MxArray::zeros(&[5, 2048], Some(DType::BFloat16)).unwrap();
    assert_eq!(vision_array_bytes(&non_aligned_bf16).unwrap(), 2 * page);
}

#[test]
fn replacing_cache_key_updates_retained_byte_accounting() {
    let a = key(1, [1, 1, 1]);
    let no_protection = HashSet::new();
    let mut cache = VisionCacheInner::new();
    cache.insert(a, feature(1.0), 4, &no_protection, usize::MAX);
    cache.insert(a, feature(2.0), 12, &no_protection, usize::MAX);
    assert_eq!(cache.entries.len(), 1);
    assert_eq!(cache.retained_bytes, 12);
    assert_eq!(cache.get(&a).unwrap().to_float32().unwrap().to_vec(), [2.0]);
}

#[test]
fn later_all_hit_subset_prunes_inactive_oversized_floor() {
    let a = key(1, [1, 1, 1]);
    let b = key(2, [1, 1, 1]);
    let c = key(3, [1, 1, 1]);
    let all_protected: HashSet<_> = [a, b, c].into_iter().collect();
    let mut cache = VisionCacheInner::new();
    cache.insert(a, feature(1.0), 4, &all_protected, 4);
    cache.insert(b, feature(2.0), 4, &all_protected, 4);
    cache.insert(c, feature(3.0), 4, &all_protected, 4);
    assert_eq!(cache.entries.len(), 3, "active request is the floor");
    assert_eq!(cache.retained_bytes, 12);

    let current = [request(a, 0, 1)];
    let (_, misses, hits) = lookup_vision_feature_cache(&mut cache, &current);
    assert_eq!(hits, 1);
    assert!(misses.is_empty());
    let current_protected: HashSet<_> = [a].into_iter().collect();
    let eviction = cache.evict_to_limits(&current_protected, 1, 4);
    assert_eq!(eviction.entries, 2);
    assert_eq!(eviction.bytes, 8);
    assert_eq!(cache.entries.len(), 1);
    assert_eq!(cache.retained_bytes, 4);
    assert!(cache.entries.contains_key(&a));
}

#[test]
fn memory_budget_scales_across_16_32_and_128_gib_caps() {
    let b16 = resolve_vision_memory_budget(
        snapshot(16 * VISION_GIB, 0, 0, 8 * VISION_GIB, 8 * VISION_GIB, 0),
        0,
        0,
        1152,
        4304,
        4,
        3_072,
        0,
    );
    let b32 = resolve_vision_memory_budget(
        snapshot(32 * VISION_GIB, 0, 0, 10 * VISION_GIB, 10 * VISION_GIB, 0),
        0,
        0,
        1152,
        4304,
        4,
        3_072,
        0,
    );
    let b128 = resolve_vision_memory_budget(
        snapshot(128 * VISION_GIB, 0, 0, 40 * VISION_GIB, 40 * VISION_GIB, 0),
        0,
        0,
        1152,
        4304,
        4,
        3_072,
        0,
    );
    assert!(b16.effective_cap_bytes < b32.effective_cap_bytes);
    assert!(b32.effective_cap_bytes < b128.effective_cap_bytes);
    assert!(b16.miss_batch_patch_budget < b32.miss_batch_patch_budget);
    assert!(b32.miss_batch_patch_budget <= b128.miss_batch_patch_budget);
    assert_eq!(b128.miss_batch_patch_budget, 32_768);
    assert!(b16.cache_budget_bytes <= b32.cache_budget_bytes);
    assert!(b32.cache_budget_bytes <= b128.cache_budget_bytes);
    assert_eq!(b128.cache_budget_bytes, VISION_CACHE_MAX_BYTES);
}

#[test]
fn memory_budget_uses_lower_haircut_cap_and_external_metal_usage() {
    let budget = resolve_vision_memory_budget(
        snapshot(
            128 * VISION_GIB,
            64 * VISION_GIB,
            96 * VISION_GIB,
            10 * VISION_GIB,
            18 * VISION_GIB,
            VISION_GIB,
        ),
        0,
        0,
        1152,
        4304,
        2,
        1_536,
        0,
    );
    assert_eq!(budget.effective_cap_bytes, 64 * VISION_GIB);
    assert_eq!(budget.cap_source, VisionMemoryCapSource::MlxMemoryLimit);
    assert_eq!(budget.metal_nonreclaimable_bytes, 17 * VISION_GIB);
    assert_eq!(budget.used_memory_bytes, 17 * VISION_GIB);
}

#[test]
fn memory_budget_fails_closed_for_missing_usage_and_near_cap() {
    let missing =
        resolve_vision_memory_budget(snapshot(0, 0, 0, 0, 0, 0), 0, 0, 1152, 4304, 4, 3_072, 0);
    assert_eq!(
        missing.cap_source,
        VisionMemoryCapSource::ConservativeFallback
    );
    assert!(!missing.usage_probe_available);
    assert_eq!(missing.headroom_bytes, 0);
    assert_eq!(missing.cache_budget_bytes, 0);
    assert_eq!(missing.miss_batch_patch_budget, 0);

    let near_cap = resolve_vision_memory_budget(
        snapshot(0, 16 * VISION_GIB, 0, 15 * VISION_GIB, 15 * VISION_GIB, 0),
        0,
        0,
        1152,
        4304,
        4,
        3_072,
        0,
    );
    assert!(near_cap.usage_probe_available);
    assert_eq!(near_cap.headroom_bytes, 0);
    assert_eq!(near_cap.miss_batch_patch_budget, 0);
}

#[test]
fn memory_budget_rejects_outputs_larger_than_post_reserve_headroom() {
    let budget = resolve_vision_memory_budget(
        snapshot(0, 16 * VISION_GIB, 0, 12 * VISION_GIB, 12 * VISION_GIB, 0),
        0,
        0,
        1152,
        4304,
        4,
        3_072,
        3 * VISION_GIB,
    );
    assert_eq!(budget.output_headroom_bytes, 2 * VISION_GIB);
    assert!(!budget.projected_output_fits);
    assert_eq!(budget.headroom_bytes, 0);
    assert_eq!(budget.miss_batch_patch_budget, 0);
}

#[test]
fn memory_budget_saturates_extreme_geometry_without_overflow() {
    let budget = resolve_vision_memory_budget(
        snapshot(u64::MAX, u64::MAX, u64::MAX, 1, 1, 0),
        0,
        0,
        u64::MAX,
        u64::MAX,
        u64::MAX,
        u64::MAX,
        u64::MAX,
    );
    assert_eq!(budget.peak_bytes_per_patch, u64::MAX);
    assert_eq!(budget.miss_batch_patch_budget, 0);
    assert!(budget.cache_budget_bytes <= VISION_CACHE_MAX_BYTES);
}

/// Generations 1 (a clone kept), 2 and 3: only the unshared entries are
/// units, and a held one is never released.
/// Mutation: drop the `strong_count` test in `VisionCacheInner::unheld` →
/// red (generation 1 is a unit and goes).
#[test]
fn unheld_units_are_the_unshared_entries() {
    let mut cache = VisionCacheInner::new();
    let held = feature(1.0);
    cache.insert_for_test(1, held.clone(), 10);
    cache.insert_for_test(2, feature(2.0), 20);
    cache.insert_for_test(3, feature(3.0), 40);
    assert_eq!(cache.retained_bytes, 70);
    let units = cache.unheld_units();
    assert_eq!(units.iter().map(|&(_, bytes)| bytes).sum::<u64>(), 60);
    let oldest = units.iter().map(|&(generation, _)| generation).min();
    assert_eq!(cache.release_unheld(oldest.expect("a unit")), Some(20));
    assert_eq!(cache.retained_bytes, 50);
    assert!(cache.entries.contains_key(&key(1, [1, 1, 1])));
    assert!(!cache.entries.contains_key(&key(2, [1, 1, 1])));
    let held_generation = cache.entries[&key(1, [1, 1, 1])].lru_generation;
    assert_eq!(
        cache.release_unheld(held_generation),
        None,
        "generation 1 is held"
    );
    drop(held);
    assert_eq!(cache.unheld_units().len(), 2);
}

/// One 2×2-patch image through the tiny encoder: while the caller holds the
/// returned features the entry is held; dropped, it is unheld.
/// Mutation: return an empty `held` from `vlm_prepare_vision_features` →
/// red (an unheld unit at once).
#[cfg(target_os = "macos")]
#[test]
fn prepared_image_features_stay_held_until_dropped() {
    use std::sync::{Arc, Mutex};

    use mlx_core::nn::Embedding;
    use mlx_core::stream::Stream;
    use mlx_core::vision::processing::ProcessedImages;
    use mlx_core::vision::qwen::cache::{
        VisionCache, release_unheld_vision, unheld_vision_units, vlm_prepare_vision_features,
    };
    use mlx_core::vision::qwen::prompt::IMAGE_TOKEN_ID;

    if !mlx_core::models::qwen3_5::dflash2_decode::tests::metal_is_default_device() {
        return;
    }
    let encoder = super::encoder::tests::tiny_encoder(1);
    let (_, _, out_hidden) = encoder.memory_widths();
    assert_eq!(out_hidden, 8);
    let embedding = Embedding::new(IMAGE_TOKEN_ID as u32 + 1, 8).unwrap();
    let pixels: Vec<f32> = (0..4 * 3 * 2 * 2).map(|i| i as f32 / 48.0).collect();
    let pixel_values = MxArray::from_float32(&pixels, &[4, 3, 2, 2]).unwrap();
    let grid = MxArray::from_int32(&[1, 2, 2], &[1, 3]).unwrap();
    let processed = ProcessedImages::new(pixel_values, grid);
    let image = IMAGE_TOKEN_ID as u32;
    let tokens = [1, image, image, image, image, 2];
    let input_ids = MxArray::from_uint32(&tokens, &[1, tokens.len() as i64]).unwrap();
    let cache: VisionCache = Arc::new(Mutex::new(VisionCacheInner::new()));
    let (merge, held) = vlm_prepare_vision_features(
        &input_ids,
        &[digest(7)],
        &processed,
        &encoder,
        1,
        &embedding,
        Stream::generation(),
        &cache,
    )
    .unwrap();
    assert_eq!(held.len(), 1);
    assert_eq!(
        held[0].shape().unwrap().as_ref(),
        &[4, 8],
        "4 patches, no merge"
    );
    merge.inputs_embeds.eval();
    let retained = cache.lock().unwrap().retained_bytes;
    assert!(retained > 0);
    assert!(unheld_vision_units(&cache).is_empty());
    drop(held);
    let units = unheld_vision_units(&cache);
    assert_eq!(
        units.iter().map(|&(_, bytes)| bytes).sum::<u64>(),
        retained as u64
    );
    assert!(release_unheld_vision(&cache, units[0].0));
    assert_eq!(cache.lock().unwrap().retained_bytes, 0);
}

/// `vlm_prepare_suffix_vision_features` must check `vision_cache` BEFORE
/// decoding raw image bytes via `process_many`, preserve exact request order
/// across mixed hits/misses/duplicates, handle straddling prefixes, and match
/// `merge_input_ids_with_image_features` bit-for-bit.
#[cfg(target_os = "macos")]
#[test]
fn suffix_vision_checks_cache_before_decode_and_preserves_order_and_straddle() {
    use std::io::Cursor;
    use std::sync::{Arc, Mutex};

    use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
    use mlx_core::nn::Embedding;
    use mlx_core::stream::Stream;
    use mlx_core::vision::processing::ImageProcessorConfig;
    use mlx_core::vision::qwen::cache::{VisionCache, vlm_prepare_suffix_vision_features};
    use mlx_core::vision::qwen::processing::QwenImageProcessor;
    use mlx_core::vision::qwen::prompt::{IMAGE_TOKEN_ID, plan_rope_index_from_grids};

    if !mlx_core::models::qwen3_5::dflash2_decode::tests::metal_is_default_device() {
        return;
    }

    let make_png = |w: u32, h: u32, seed: u8| -> Vec<u8> {
        let mut rgb = RgbImage::new(w, h);
        for (x, y, p) in rgb.enumerate_pixels_mut() {
            *p = Rgb([
                seed.wrapping_add((x * 37) as u8),
                seed.wrapping_mul(3).wrapping_add((y * 53) as u8),
                seed.wrapping_add(((x + y) * 19) as u8),
            ]);
        }
        let mut buf = Cursor::new(Vec::new());
        DynamicImage::ImageRgb8(rgb)
            .write_to(&mut buf, ImageFormat::Png)
            .expect("encode PNG");
        buf.into_inner()
    };

    let processor = QwenImageProcessor::new(Some(ImageProcessorConfig {
        min_pixels: 4,
        max_pixels: 64,
        patch_size: 2,
        temporal_patch_size: 2,
        merge_size: 1,
        image_mean: vec![0.5; 3],
        image_std: vec![0.5; 3],
        do_rescale: true,
        do_normalize: true,
    }));
    let encoder = super::encoder::tests::tiny_encoder(1);
    let embedding = Embedding::new(64, 8).unwrap();
    let img_tok = IMAGE_TOKEN_ID as u32;

    let png_a = make_png(4, 4, 11); // grid [1, 2, 2] -> 4 tokens
    let png_b = make_png(4, 2, 29); // grid [1, 1, 2] -> 2 tokens
    let png_c = make_png(2, 4, 47); // grid [1, 2, 1] -> 2 tokens

    let (grids_ab, counts_ab) = processor
        .plan_grids_and_token_counts(&[png_a.as_slice(), png_b.as_slice()], 1)
        .unwrap();
    assert_eq!(grids_ab, vec![[1, 2, 2], [1, 1, 2]]);
    assert_eq!(counts_ab, vec![4, 2]);

    let mut tokens_ab = vec![10u32];
    tokens_ab.extend(std::iter::repeat_n(img_tok, 4));
    tokens_ab.push(20);
    tokens_ab.extend(std::iter::repeat_n(img_tok, 2));
    tokens_ab.push(30);
    let rope_ab = plan_rope_index_from_grids(&tokens_ab, &grids_ab, 1, IMAGE_TOKEN_ID).unwrap();

    // Reference via `vlm_prepare_vision_features` (with token-0-safe embedding table).
    let ref_processed = processor
        .process_many(&[png_a.as_slice(), png_b.as_slice()])
        .unwrap();
    let ref_cache: VisionCache = Arc::new(Mutex::new(VisionCacheInner::new()));
    let ref_safe_tokens: Vec<u32> = tokens_ab
        .iter()
        .map(|&t| if t == img_tok { 0 } else { t })
        .collect();
    let ref_embed_in =
        MxArray::from_uint32(&ref_safe_tokens, &[1, tokens_ab.len() as i64]).unwrap();
    let ref_ids = MxArray::from_uint32(&tokens_ab, &[1, tokens_ab.len() as i64]).unwrap();
    let ref_text = embedding.forward(&ref_embed_in).unwrap();
    let (ref_feats, _) = mlx_core::vision::qwen::cache::encode_images_cached(
        &[digest(101), digest(102)],
        &ref_processed,
        &encoder,
        1,
        ref_text.dtype().unwrap(),
        Stream::generation(),
        &ref_cache,
    )
    .unwrap();
    let ref_merged = mlx_core::vision::qwen::prompt::merge_input_ids_with_image_features(
        IMAGE_TOKEN_ID,
        &ref_feats,
        &ref_text,
        &ref_ids,
    )
    .unwrap();
    ref_merged.eval();
    let ref_vals = ref_merged.to_float32().unwrap().to_vec();

    // Turn 1 (cold): encodes A and B and matches reference bit-for-bit.
    let cache: VisionCache = Arc::new(Mutex::new(VisionCacheInner::new()));
    let (cold_merge, cold_held) = vlm_prepare_suffix_vision_features(
        &tokens_ab,
        0,
        &[png_a.as_slice(), png_b.as_slice()],
        &[digest(101), digest(102)],
        &rope_ab,
        &processor,
        &encoder,
        1,
        &embedding,
        Stream::generation(),
        &cache,
    )
    .unwrap();
    cold_merge.inputs_embeds.eval();
    assert_eq!(cold_held.len(), 2);
    assert_eq!(cache.lock().unwrap().entries.len(), 2);
    assert_eq!(
        cold_merge.inputs_embeds.to_float32().unwrap().as_ref(),
        ref_vals.as_slice(),
        "cold suffix vision splice must match merge_input_ids_with_image_features bit-for-bit"
    );
    drop(cold_held);

    // Turn 2 (all-hit): corrupt raw bytes MUST NOT be decoded because cache lookup runs first.
    let corrupt: &[u8] = b"not-a-valid-png-must-never-be-decoded";
    let (warm_merge, warm_held) = vlm_prepare_suffix_vision_features(
        &tokens_ab,
        0,
        &[corrupt, corrupt],
        &[digest(101), digest(102)],
        &rope_ab,
        &processor,
        &encoder,
        1,
        &embedding,
        Stream::generation(),
        &cache,
    )
    .unwrap();
    warm_merge.inputs_embeds.eval();
    assert_eq!(warm_held.len(), 2);
    assert_eq!(
        warm_merge.inputs_embeds.to_float32().unwrap().as_ref(),
        ref_vals.as_slice(),
        "all-hit suffix vision must skip process_many and return identical embeddings"
    );
    drop(warm_held);

    // Turn 3 (straddling prefix inside image A: skip token 0 + first 2 tokens of A).
    let prefix_len = 3usize;
    let (straddle_merge, straddle_held) = vlm_prepare_suffix_vision_features(
        &tokens_ab[prefix_len..],
        prefix_len,
        &[corrupt, corrupt],
        &[digest(101), digest(102)],
        &rope_ab,
        &processor,
        &encoder,
        1,
        &embedding,
        Stream::generation(),
        &cache,
    )
    .unwrap();
    straddle_merge.inputs_embeds.eval();
    let expected_straddle = ref_merged
        .slice_axis(1, prefix_len as i64, tokens_ab.len() as i64)
        .unwrap();
    expected_straddle.eval();
    assert_eq!(
        straddle_merge.inputs_embeds.to_float32().unwrap().as_ref(),
        expected_straddle.to_float32().unwrap().as_ref(),
        "straddling suffix vision splice must match sliced full embeddings bit-for-bit"
    );
    drop(straddle_held);

    // Turn 4 (mixed hit + unique miss + duplicate miss):
    // [A (cached hit, corrupt bytes), C (new valid PNG miss), C (duplicate miss, corrupt bytes)].
    let grids_acc = vec![[1, 2, 2], [1, 2, 1], [1, 2, 1]];
    let mut tokens_acc = vec![5u32];
    tokens_acc.extend(std::iter::repeat_n(img_tok, 4));
    tokens_acc.push(6);
    tokens_acc.extend(std::iter::repeat_n(img_tok, 2));
    tokens_acc.push(7);
    tokens_acc.extend(std::iter::repeat_n(img_tok, 2));
    let rope_acc = plan_rope_index_from_grids(&tokens_acc, &grids_acc, 1, IMAGE_TOKEN_ID).unwrap();
    let (mixed_merge, mixed_held) = vlm_prepare_suffix_vision_features(
        &tokens_acc,
        0,
        &[corrupt, png_c.as_slice(), corrupt],
        &[digest(101), digest(103), digest(103)],
        &rope_acc,
        &processor,
        &encoder,
        1,
        &embedding,
        Stream::generation(),
        &cache,
    )
    .unwrap();
    mixed_merge.inputs_embeds.eval();
    assert_eq!(mixed_held.len(), 3);
    assert_eq!(cache.lock().unwrap().entries.len(), 3);
    assert_eq!(
        mixed_merge.inputs_embeds.shape().unwrap().as_ref(),
        &[1, tokens_acc.len() as i64, 8]
    );
    // Verify the two C spans received identical features in exact request order.
    let feat_c1 = mixed_merge.inputs_embeds.slice_axis(1, 6, 8).unwrap();
    let feat_c2 = mixed_merge.inputs_embeds.slice_axis(1, 9, 11).unwrap();
    MxArray::eval_arrays(&[&feat_c1, &feat_c2]).unwrap();
    assert_eq!(
        feat_c1.to_float32().unwrap().as_ref(),
        feat_c2.to_float32().unwrap().as_ref()
    );
}
