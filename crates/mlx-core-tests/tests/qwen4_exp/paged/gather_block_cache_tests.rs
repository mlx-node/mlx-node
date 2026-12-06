use mlx_core::models::qwen4_exp::paged::GatherBlockTableCache;
use mlx_paged_attn::{BlockAllocator, SequenceBlockTable};

#[test]
fn batch_cache_hits_partially_refreshes_dirty_lane_and_clears() {
    let block_size = 32usize;
    let mut alloc = BlockAllocator::new(16, 16, block_size as u32);
    let mut t0 = SequenceBlockTable::new(1, block_size as u32);
    let mut t1 = SequenceBlockTable::new(2, block_size as u32);
    let b0 = alloc.allocate().unwrap();
    let b1 = alloc.allocate().unwrap();
    let b2 = alloc.allocate().unwrap();
    let (id0, id1, id2) = (b0.block_id as i32, b1.block_id as i32, b2.block_id as i32);
    t0.add_block(b0);
    t1.add_block(b1);
    t1.add_block(b2);

    let mut cache = GatherBlockTableCache::default();

    // 1. Cold wave build: 2 host builds + 1 batch pack (`[2, 2]`, lane 0 padded with -1).
    let bt1 = cache
        .get_or_build_batch(&[(&t0, 10), (&t1, 40)], block_size)
        .unwrap();
    assert_eq!(cache.builds(), 2);
    assert_eq!(cache.batch_builds(), 1);
    assert_eq!(bt1.shape().unwrap().as_ref(), &[2, 2]);
    assert_eq!(bt1.to_int32().unwrap().as_ref(), &[id0, -1, id1, id2]);

    // 2. Full hit within the same pages (different min_tokens, same revisions): 0 rebuilds.
    let bt2 = cache
        .get_or_build_batch(&[(&t0, 20), (&t1, 50)], block_size)
        .unwrap();
    assert_eq!(cache.builds(), 2);
    assert_eq!(cache.batch_builds(), 1);
    assert_eq!(bt2.to_int32().unwrap().as_ref(), &[id0, -1, id1, id2]);

    // 3. Validation error when min_tokens exceeds allocated blocks.
    assert!(
        cache
            .get_or_build_batch(&[(&t0, 33), (&t1, 50)], block_size)
            .is_err()
    );
    assert_eq!(cache.builds(), 2);
    assert_eq!(cache.batch_builds(), 1);

    // 4. Partial dirty-lane refresh: only lane 0 allocates a new block.
    //    Lane 1 stays cached -> only 1 host build + 1 batch pack!
    let b3 = alloc.allocate().unwrap();
    let id3 = b3.block_id as i32;
    t0.add_block(b3);
    let bt3 = cache
        .get_or_build_batch(&[(&t0, 40), (&t1, 50)], block_size)
        .unwrap();
    assert_eq!(cache.builds(), 3);
    assert_eq!(cache.batch_builds(), 2);
    assert_eq!(bt3.shape().unwrap().as_ref(), &[2, 2]);
    assert_eq!(bt3.to_int32().unwrap().as_ref(), &[id0, id3, id1, id2]);

    // 5. Clear invalidates both per-lane entries and the 1-slot wave cache.
    cache.clear();
    assert_eq!(cache.len(), 0);
    let bt4 = cache
        .get_or_build_batch(&[(&t0, 40), (&t1, 50)], block_size)
        .unwrap();
    assert_eq!(cache.builds(), 5);
    assert_eq!(cache.batch_builds(), 3);
    assert_eq!(bt4.to_int32().unwrap().as_ref(), &[id0, id3, id1, id2]);
}
