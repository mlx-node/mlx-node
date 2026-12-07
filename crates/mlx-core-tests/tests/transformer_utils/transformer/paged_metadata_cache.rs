use std::sync::Arc;

use mlx_core::array::DType;
use mlx_core::transformer::paged_metadata_cache::{MetadataClear, PagedMetadataCache};
use mlx_paged_attn::{PhysicalBlock, SequenceBlockTable};

/// A request of 5 blocks of 16 tokens (ids 7, 3, 9, 1, 12), 70 tokens
/// recorded.
fn table() -> SequenceBlockTable {
    let mut table = SequenceBlockTable::new(1, 16);
    for id in [7, 3, 9, 1, 12] {
        table.add_block(Arc::new(PhysicalBlock::new(id)));
    }
    table.set_num_tokens(70);
    table
}

/// The varlen block table is built on the host as `[1, n]`, already on
/// the host (no op over it to evaluate), and covers every block the
/// chunk's rows reach; an ID outside the pool is refused.
/// Mutations, each → red: the table leaves out the chunk's rows; an ID
/// outside the pool passes.
#[test]
fn the_host_table_holds_the_rows_and_refuses_an_id_outside_the_pool() {
    let table = table();
    let mut cache = PagedMetadataCache::default();
    // 62 committed + 8 verify rows: blocks 0..=4 (row 69 is in block 4).
    let (block_table, seq_lens, cu_seqlens_q, count, total) = cache
        .varlen_prefill_attention_inputs(Some(&table), 62, 8, 16, 13)
        .expect("inputs");
    assert_eq!((count, total), (5, 70));
    for array in [&block_table, &seq_lens, &cu_seqlens_q] {
        // SAFETY: a live array handle.
        assert!(
            unsafe { mlx_sys::mlx_array_is_available(array.as_raw_ptr()) },
            "a metadata array is not on the host"
        );
    }
    assert_eq!(block_table.shape().expect("shape").to_vec(), vec![1, 5]);
    assert_eq!(
        block_table.to_int32().expect("ids").to_vec(),
        vec![7, 3, 9, 1, 12]
    );
    assert_eq!(seq_lens.to_int32().expect("lens").to_vec(), vec![70]);
    assert_eq!(cu_seqlens_q.to_int32().expect("cu").to_vec(), vec![0, 8]);

    let mut cache = PagedMetadataCache::default();
    let error = cache
        .varlen_prefill_attention_inputs(Some(&table), 62, 8, 16, 12)
        .err()
        .expect("id 12 is outside a 12-block pool");
    assert!(
        error.contains("block_table[4]=12 out of range for pool block count 12"),
        "{error}"
    );
}

#[test]
fn write_slot_mapping_is_already_available_without_eval() {
    let mut cache = PagedMetadataCache::default();
    let (arr, first, last) = cache
        .store_write_slot_mapping(16, 10, 4, 7, vec![100, 101, 102, 103])
        .expect("store write slot mapping");
    assert_eq!((first, last), (100, 103));
    assert!(
        unsafe { mlx_sys::mlx_array_is_available(arr.as_raw_ptr()) },
        "from_int64 write slot mapping must already be available without eval"
    );
    assert_eq!(
        arr.astype(DType::Int32)
            .unwrap()
            .to_int32()
            .expect("slots")
            .to_vec(),
        vec![100, 101, 102, 103]
    );
    let (hit, h_first, h_last) = cache
        .write_slot_mapping(16, 10, 4, 7)
        .expect("write_slot_mapping cache hit");
    assert_eq!((h_first, h_last), (100, 103));
    assert_eq!(
        hit.astype(DType::Int32)
            .unwrap()
            .to_int32()
            .expect("hit slots")
            .to_vec(),
        vec![100, 101, 102, 103]
    );
}

#[test]
fn index_write_slot_cache_hits_and_invalidates_on_revision_and_clear() {
    let mut cache = PagedMetadataCache::default();
    assert!(cache.index_write_slots(1, 8, 2, 8).is_none());

    let stored = cache
        .store_index_write_slots(1, 8, 2, 8, vec![24, 25])
        .expect("store index write slots");
    assert!(
        unsafe { mlx_sys::mlx_array_is_available(stored.as_raw_ptr()) },
        "from_int32 index write slots must already be available"
    );
    assert_eq!(stored.to_int32().expect("stored").to_vec(), vec![24, 25]);

    // Exact key hits across layers.
    let hit = cache
        .index_write_slots(1, 8, 2, 8)
        .expect("cache hit on matching key");
    assert_eq!(hit.to_int32().expect("hit").to_vec(), vec![24, 25]);

    // Any key dimension change misses (physical_revision, start_group,
    // num_groups, index_rows_per_block).
    assert!(cache.index_write_slots(2, 8, 2, 8).is_none());
    assert!(cache.index_write_slots(1, 9, 2, 8).is_none());
    assert!(cache.index_write_slots(1, 8, 3, 8).is_none());
    assert!(cache.index_write_slots(1, 8, 2, 4).is_none());

    // AttentionInputs invalidation clears index_write_slot_cache.
    cache.invalidate(MetadataClear::AttentionInputs);
    assert!(cache.index_write_slots(1, 8, 2, 8).is_none());

    // ActiveRequest invalidation also clears index_write_slot_cache.
    cache
        .store_index_write_slots(3, 16, 1, 8, vec![40])
        .expect("repopulate");
    assert!(cache.index_write_slots(3, 16, 1, 8).is_some());
    cache.invalidate(MetadataClear::ActiveRequest);
    assert!(cache.index_write_slots(3, 16, 1, 8).is_none());
}

#[cfg(target_os = "macos")]
#[test]
fn adapter_store_index_rows_reuses_slots_across_layers_and_invalidates_on_growth() {
    use mlx_core::array::MxArray;
    use mlx_core::models::hy_v4_flash::paged::{PageGeometry, create};

    let pg = PageGeometry {
        layers: 3,
        half: 288,
        index_rows: 8,
        index_dim: 128,
    };
    let mut adapter = match create(&pg, 256, 16, 16, u64::MAX) {
        Ok(a) => a,
        Err(e) if mlx_core::test_support::metal_device_absent(&e.to_string()) => {
            eprintln!("skipping adapter_store_index_rows test: {e}");
            return;
        }
        Err(e) => panic!("Hy4 paged pool: {e}"),
    };

    // Interleave seq 2 between seq 1's pages so physical pages are non-contiguous.
    adapter.record_tokens_for(1, &[1; 32]).unwrap();
    adapter.record_tokens_for(2, &[2; 32]).unwrap();
    adapter.record_tokens_for(1, &[1; 32]).unwrap();
    adapter.activate_request(1).unwrap();
    let rev0 = adapter.block_table().unwrap().physical_revision();

    let rows_a = MxArray::ones(&[2, 128], Some(DType::Float16)).unwrap();
    for layer in 0..3u32 {
        let _ = adapter.store_index_rows(layer, &rows_a, 8).unwrap();
        let cached = adapter
            .meta_index_write_slots_for_test(rev0, 8, 2, 8)
            .expect("index_write_slot_cache populated and reused across all 3 layers");
        let page1 = adapter.block_table().unwrap().block_ids()[1] as i32;
        assert_eq!(
            cached.to_int32().unwrap().to_vec(),
            vec![page1 * 8, page1 * 8 + 1]
        );
    }

    // Allocating a third page bumps physical_revision and updates the cache.
    adapter.record_tokens_for(1, &[1; 32]).unwrap();
    let rev1 = adapter.block_table().unwrap().physical_revision();
    assert_ne!(rev1, rev0);
    assert!(
        adapter
            .meta_index_write_slots_for_test(rev1, 8, 2, 8)
            .is_none()
    );

    let _ = adapter.store_index_rows(0, &rows_a, 16).unwrap();
    let page2 = adapter.block_table().unwrap().block_ids()[2] as i32;
    let cached1 = adapter
        .meta_index_write_slots_for_test(rev1, 16, 2, 8)
        .expect("updated cache after physical_revision bump");
    assert_eq!(
        cached1.to_int32().unwrap().to_vec(),
        vec![page2 * 8, page2 * 8 + 1]
    );
}

#[test]
fn varlen_block_table_cache_hits_across_unchanged_physical_revision_and_misses_on_growth() {
    // 5 blocks of 16 tokens = 80-token capacity; start with 66 recorded tokens.
    let mut tbl = table();
    tbl.set_num_tokens(66);
    let mut cache = PagedMetadataCache::default();

    // Wave 1: 58 committed + 8 verify = 66 tokens (5 blocks).
    let (bt1, seq1, cu1, count1, total1) = cache
        .varlen_prefill_attention_inputs(Some(&tbl), 58, 8, 16, 16)
        .expect("wave 1");
    assert_eq!((count1, total1), (5, 66));
    assert_eq!(bt1.to_int32().unwrap().to_vec(), vec![7, 3, 9, 1, 12]);
    assert_eq!(seq1.to_int32().unwrap().to_vec(), vec![66]);
    assert_eq!(cu1.to_int32().unwrap().to_vec(), vec![0, 8]);
    let bt1_ptr = bt1.as_raw_ptr();
    let cu1_ptr = cu1.as_raw_ptr();

    // Advance cursor within the SAME physical block (no new page allocated)
    // and simulate `record_tokens` invalidating `MetadataClear::PrefillInputs`.
    tbl.set_num_tokens(74);
    cache.invalidate(MetadataClear::PrefillInputs);

    // Wave 2: 66 committed + 8 verify = 74 tokens (still 5 blocks, same physical_revision!).
    let (bt2, seq2, cu2, count2, total2) = cache
        .varlen_prefill_attention_inputs(Some(&tbl), 66, 8, 16, 16)
        .expect("wave 2");
    assert_eq!((count2, total2), (5, 74));
    assert_eq!(
        bt2.as_raw_ptr(),
        bt1_ptr,
        "unchanged physical_revision must reuse exact cached block_table MxArray"
    );
    assert_eq!(
        cu2.as_raw_ptr(),
        cu1_ptr,
        "same query_len must reuse cached cu_seqlens_q MxArray"
    );
    assert_eq!(seq2.to_int32().unwrap().to_vec(), vec![74]);

    // Block-table-only helper hits the exact same cached MxArray with 0 uploads.
    let (bt_only, count_only, total_only) = cache
        .varlen_prefill_block_table(Some(&tbl), 68, 6, 16, 16)
        .expect("block_table only");
    assert_eq!((count_only, total_only), (5, 74));
    assert_eq!(bt_only.as_raw_ptr(), bt1_ptr);

    // Allocate a 6th physical block (bumps physical_revision) -> must miss and rebuild.
    tbl.add_block(Arc::new(PhysicalBlock::new(15)));
    tbl.set_num_tokens(82);
    cache.invalidate(MetadataClear::PrefillInputs);
    let (bt3, seq3, _, count3, total3) = cache
        .varlen_prefill_attention_inputs(Some(&tbl), 74, 8, 16, 16)
        .expect("wave 3 after growth");
    assert_eq!((count3, total3), (6, 82));
    assert_ne!(bt3.as_raw_ptr(), bt1_ptr);
    assert_eq!(bt3.to_int32().unwrap().to_vec(), vec![7, 3, 9, 1, 12, 15]);
    assert_eq!(seq3.to_int32().unwrap().to_vec(), vec![82]);

    // AttentionInputs and ActiveRequest clears must drop varlen_block_table_cache.
    let bt3_ptr = bt3.as_raw_ptr();
    cache.invalidate(MetadataClear::AttentionInputs);
    assert!(cache.request.varlen_block_table_cache.is_none());
    let (bt4, _, _) = cache
        .varlen_prefill_block_table(Some(&tbl), 74, 8, 16, 16)
        .expect("rebuilt after AttentionInputs clear");
    assert_ne!(bt4.as_raw_ptr(), bt3_ptr);
    cache.invalidate(MetadataClear::ActiveRequest);
    assert!(cache.request.varlen_block_table_cache.is_none());
    assert!(cache.request.varlen_cu_seqlens_q_cache.is_none());
}
