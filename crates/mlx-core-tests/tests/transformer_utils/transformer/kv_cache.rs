use mlx_core::array::kv_int8::Int8KvRows;
use mlx_core::array::{DType, MxArray};
use mlx_core::transformer::kv_cache::{KVCache, KvBlock, KvFormat};
use napi::bindgen_prelude::{Error, Result};

/// Gate: the geometry default is int8 wherever the int8 kernels read the
/// model: D256 with whole GQA groups at BF16 compute, the 122B's 32 / 2
/// included; a non-divisible split, zero KV heads, D128 and f16 / f32
/// compute stay BF16.
/// Mutation D1: `default_for_geometry` keeps a `gqa <= 8` clause → red
/// at "122B".
#[test]
fn kv_format_default_is_int8_wherever_the_pool_reads_it() {
    let gpu = (unsafe { mlx_sys::mlx_metal_is_available() }
        || unsafe { mlx_sys::mlx_cuda_is_available() })
        && unsafe { mlx_sys::mlx_default_device() } == 1;
    let int8 = if gpu { KvFormat::Int8 } else { KvFormat::Bf16 };
    let bf16 = DType::BFloat16;
    assert_eq!(
        KvFormat::default_for_geometry(256, 24, 4, bf16),
        int8,
        "27B"
    );
    assert_eq!(
        KvFormat::default_for_geometry(256, 16, 2, bf16),
        int8,
        "35B"
    );
    assert_eq!(
        KvFormat::default_for_geometry(256, 32, 2, bf16),
        int8,
        "122B"
    );
    assert_eq!(
        KvFormat::default_for_geometry(256, 24, 5, bf16),
        KvFormat::Bf16
    );
    assert_eq!(
        KvFormat::default_for_geometry(256, 24, 0, bf16),
        KvFormat::Bf16
    );
    assert_eq!(
        KvFormat::default_for_geometry(128, 24, 4, bf16),
        KvFormat::Bf16
    );
    for compute in [DType::Float16, DType::Float32] {
        assert_eq!(
            KvFormat::default_for_geometry(256, 16, 2, compute),
            KvFormat::Bf16,
            "35B at {compute:?} compute"
        );
        assert_eq!(
            KvFormat::default_for_geometry(256, 24, 4, compute),
            KvFormat::Bf16,
            "27B at {compute:?} compute"
        );
    }
}

fn assert_shape(arr: &MxArray, expected: &[i64]) {
    let shape = arr.shape().unwrap();
    assert_eq!(shape.len(), expected.len(), "Shape dimension mismatch");
    for (i, &exp) in expected.iter().enumerate() {
        assert_eq!(shape[i], exp, "Shape mismatch at dimension {}", i);
    }
}

#[test]
fn test_cache_creation() {
    let cache = KVCache::new();
    assert_eq!(cache.get_offset(), 0);
}

fn rand_bf16(shape: &[i64]) -> MxArray {
    MxArray::random_normal(shape, 0.0, 1.0, Some(DType::Float32))
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap()
}

fn bits_equal(a: &MxArray, b: &MxArray) -> bool {
    let af = a.astype(DType::Float32).unwrap().to_float32().unwrap();
    let bf = b.astype(DType::Float32).unwrap().to_float32().unwrap();
    a.shape().unwrap().as_ref() == b.shape().unwrap().as_ref()
        && af
            .as_ref()
            .iter()
            .zip(bf.as_ref().iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The fused store must leave the cache buffers byte-identical to the
/// slice_update path, with the transposed `values` view a verify emits,
/// across a prefill, two verify blocks and a trim in between.
#[test]
#[cfg(target_os = "macos")]
fn store_block_matches_slice_update_path() {
    if !unsafe { mlx_sys::mlx_metal_is_available() } {
        return;
    }
    let (b, h, d) = (1i64, 4i64, 256i64);
    let mut reference = KVCache::new();
    let mut fused = KVCache::new();
    // Verify-shaped blocks: `values` is a [B, T, H, D] -> [B, H, T, D]
    // transpose view, keys contiguous.
    let make = |t: i64| {
        let keys = rand_bf16(&[b, h, t, d]);
        let values = rand_bf16(&[b, t, h, d])
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap();
        (keys, values)
    };
    let steps: [(i64, Option<i32>); 4] = [(300, None), (8, Some(303)), (8, Some(306)), (8, None)];
    for (t, trim_to) in steps {
        let (keys, values) = make(t);
        reference.update_and_fetch(&keys, &values).unwrap();
        fused
            .store_block(&KvBlock::Bf16 {
                keys: keys.clone(),
                values: values.clone(),
            })
            .unwrap();
        if let Some(to) = trim_to {
            reference.trim(to);
            fused.trim(to);
        }
        assert_eq!(reference.get_offset(), fused.get_offset());
    }
    for (i, (r, f)) in [
        (reference.keys_ref(), fused.keys_ref()),
        (reference.values_ref(), fused.values_ref()),
    ]
    .into_iter()
    .enumerate()
    {
        assert!(bits_equal(r.unwrap(), f.unwrap()), "buffer {i} differs");
    }
}

/// One store dispatch per block, writing in place (the cache handle keeps
/// its buffer).
#[test]
#[cfg(target_os = "macos")]
fn store_block_is_one_in_place_dispatch() {
    if !unsafe { mlx_sys::mlx_metal_is_available() } {
        return;
    }
    let mut cache = KVCache::new();
    cache
        .store_block(&KvBlock::Bf16 {
            keys: rand_bf16(&[1, 2, 20, 256]),
            values: rand_bf16(&[1, 2, 20, 256]),
        })
        .unwrap();
    let before = cache.keys_ref().unwrap().clone();
    before.eval();
    let (keys, values) = (rand_bf16(&[1, 2, 8, 256]), rand_bf16(&[1, 2, 8, 256]));
    MxArray::eval_arrays(&[&keys, &values]).unwrap();
    unsafe { mlx_sys::mlx_test_kquant_counting(true) };
    cache
        .store_block(&KvBlock::Bf16 {
            keys: keys.clone(),
            values,
        })
        .unwrap();
    let after = cache.keys_ref().unwrap().clone();
    after.eval();
    let stores = unsafe { mlx_sys::mlx_test_kquant_family_count(c"kv_store_rows".as_ptr()) };
    unsafe { mlx_sys::mlx_test_kquant_counting(false) };
    assert_eq!(stores, 1, "one KvStoreRows evaluation for the block");
    // In place: the pre-store handle sees the new rows too.
    assert!(
        bits_equal(&before, &after),
        "store must write into the same buffer"
    );
    assert!(bits_equal(&after.slice_axis(2, 20, 28).unwrap(), &keys));
}

#[test]
fn test_growth_step_validation() {
    assert!(KVCache::with_growth_step(0).is_err());
    assert!(KVCache::with_growth_step(i32::MAX as usize + 1).is_err());
    assert!(KVCache::with_growth_step(i32::MAX as usize).is_ok());
}

#[test]
fn test_growth_overflow_is_rejected_before_allocation_or_mutation() {
    let row = MxArray::from_float32(&[1.], &[1, 1, 1, 1]).unwrap();
    let mut cache = KVCache::new();
    cache.update_and_fetch(&row, &row).unwrap();
    cache.set_step_for_test(i32::MAX);
    cache.set_offset(256);
    // One retained buffer plus one huge step exceeds the index range.
    assert!(cache.update_and_fetch(&row, &row).is_err());
    assert_eq!(cache.get_offset(), 256);
    assert_eq!(cache.capacity().unwrap(), 256);
    cache.set_offset(i32::MAX);
    assert!(cache.update_and_fetch(&row, &row).is_err());
    assert_eq!(cache.get_offset(), i32::MAX);
    assert_eq!(cache.capacity().unwrap(), 256);
}

#[test]
fn test_small_growth_steps_preserve_values_reset_reservation_and_forks() {
    for step in [1, 3, 16, 256] {
        let mut cache = KVCache::with_growth_step(step).unwrap();
        let mut expected = Vec::new();
        for count in [2, 1, 5, 17] {
            let input: Vec<f32> = (expected.len()..expected.len() + count)
                .map(|i| i as f32)
                .collect();
            let values = MxArray::from_float32(&input, &[1, 1, count as i64, 1]).unwrap();
            let (keys, vals) = cache.update_and_fetch(&values, &values).unwrap();
            expected.extend(input);
            assert_eq!(keys.to_float32().unwrap().as_ref(), expected.as_slice());
            assert_eq!(vals.to_float32().unwrap().as_ref(), expected.as_slice());
            assert!(cache.capacity().unwrap() < (expected.len() + step) as i64);
        }
        cache.reserve(cache.capacity().unwrap() + 40).unwrap();
        let capacity = cache.capacity().unwrap();
        assert_eq!(capacity % step as i64, 0);
        let mut fork = cache.fork().unwrap();
        assert_eq!(fork.growth_step(), step);
        fork.reset_keep_capacity();
        let replacement = MxArray::from_float32(&[91., 92.], &[1, 1, 2, 1]).unwrap();
        let (keys, _) = fork.update_and_fetch(&replacement, &replacement).unwrap();
        assert_eq!(keys.to_float32().unwrap().as_ref(), &[91., 92.]);
        assert_eq!(fork.capacity().unwrap(), capacity);
        assert_eq!(cache.get_offset(), expected.len() as i32);
        assert_eq!(
            cache
                .keys_ref()
                .unwrap()
                .slice_axis(2, 0, expected.len() as i64)
                .unwrap()
                .to_float32()
                .unwrap()
                .as_ref(),
            expected.as_slice()
        );
        cache.reset();
        cache.reserve(5).unwrap();
        cache.update_and_fetch(&replacement, &replacement).unwrap();
        assert_eq!(
            cache.capacity().unwrap(),
            5usize.div_ceil(step) as i64 * step as i64
        );
    }
}

#[test]
fn test_reuse_capacity_and_bounded_suffix_do_not_expose_old_rows() {
    let mut cache = KVCache::new();
    let old = MxArray::from_float32(&[1., 2., 3., 4.], &[1, 1, 4, 1]).unwrap();
    cache.update_and_fetch(&old, &old).unwrap();
    let capacity = cache.capacity().unwrap();
    cache.reset_keep_capacity();
    assert_eq!(cache.capacity().unwrap(), capacity);
    let next = MxArray::from_float32(&[7., 8., 9.], &[1, 1, 3, 1]).unwrap();
    let (keys, _) = cache.update_and_fetch(&next, &next).unwrap();
    assert_eq!(keys.to_float32().unwrap().as_ref(), &[7., 8., 9.]);
    cache.retain_recent(2).unwrap();
    let last = MxArray::from_float32(&[10.], &[1, 1, 1, 1]).unwrap();
    let (keys, _) = cache.update_and_fetch(&last, &last).unwrap();
    assert_eq!(keys.to_float32().unwrap().as_ref(), &[8., 9., 10.]);
}

#[test]
fn test_retain_recent_keeps_capacity_and_isolates_fork() {
    let step = 8usize;
    let mut cache = KVCache::with_growth_step(step).unwrap();
    let initial = MxArray::from_float32(
        &(0..10).map(|i| i as f32).collect::<Vec<_>>(),
        &[1, 1, 10, 1],
    )
    .unwrap();
    let (k0, _) = cache.update_and_fetch(&initial, &initial).unwrap();
    k0.eval();

    // Fork BEFORE retain_recent to guarantee forked snapshot is never mutated.
    let mut forked = cache.fork().unwrap();
    let forked_before = forked
        .keys_ref()
        .unwrap()
        .slice_axis(2, 0, i64::from(forked.get_offset()))
        .unwrap()
        .to_float32_vec()
        .unwrap();

    // Retain 4 recent rows -> capacity must stay >= 4 + step (12).
    cache.retain_recent(4).unwrap();
    assert_eq!(cache.get_offset(), 4);
    let cap_after_retain = cache.capacity().unwrap();
    assert!(
        cap_after_retain >= (4 + step) as i64,
        "capacity shrunk to {cap_after_retain}, expected >= {}",
        4 + step
    );

    // Next append of `step` rows must fit without growing capacity.
    let more = MxArray::from_float32(
        &(100..100 + step).map(|i| i as f32).collect::<Vec<_>>(),
        &[1, 1, step as i64, 1],
    )
    .unwrap();
    let (k_after, _) = cache.update_and_fetch(&more, &more).unwrap();
    assert_eq!(cache.capacity().unwrap(), cap_after_retain);
    let mut expected: Vec<f32> = (6..10).map(|i| i as f32).collect();
    expected.extend((100..100 + step).map(|i| i as f32));
    assert_eq!(k_after.to_float32_vec().unwrap(), expected);

    // Forked snapshot must be completely untouched.
    let forked_after = forked
        .keys_ref()
        .unwrap()
        .slice_axis(2, 0, i64::from(forked.get_offset()))
        .unwrap()
        .to_float32_vec()
        .unwrap();
    assert_eq!(forked_after, forked_before);
    let extra = MxArray::from_float32(&[999.0], &[1, 1, 1, 1]).unwrap();
    let (fk, _) = forked.update_and_fetch(&extra, &extra).unwrap();
    assert_eq!(fk.to_float32_vec().unwrap().last().copied(), Some(999.0));

    // retain_recent(0) keeps capacity >= step.
    cache.retain_recent(0).unwrap();
    assert_eq!(cache.get_offset(), 0);
    assert!(cache.capacity().unwrap() >= step as i64);
}

#[test]
fn test_cache_default() {
    let cache = KVCache::default();
    assert_eq!(cache.get_offset(), 0);
}

#[test]
fn test_fork_isolates_in_place_writes_and_keeps_capacity() {
    let mut prefix = KVCache::new();
    let input = MxArray::from_float32(&[1., 2., 3.], &[1, 1, 3, 1]).unwrap();
    let (keys, _) = prefix.update_and_fetch(&input, &input).unwrap();
    keys.eval();
    let mut fork = prefix.fork().unwrap();
    assert_eq!(fork.capacity().unwrap(), prefix.capacity().unwrap());
    fork.trim(1);
    let replacement = MxArray::from_float32(&[9., 8.], &[1, 1, 2, 1]).unwrap();
    let (keys, _) = fork.update_and_fetch(&replacement, &replacement).unwrap();
    assert_eq!(keys.to_float32().unwrap().as_ref(), &[1., 9., 8.]);
    let suffix = MxArray::from_float32(&[4.], &[1, 1, 1, 1]).unwrap();
    let (keys, _) = prefix.update_and_fetch(&suffix, &suffix).unwrap();
    assert_eq!(keys.to_float32().unwrap().as_ref(), &[1., 2., 3., 4.]);
    assert_eq!(fork.get_offset(), 3);
}

#[test]
fn test_single_update() {
    let mut cache = KVCache::new();
    let keys = MxArray::zeros(&[1, 2, 4, 8], None).unwrap();
    let values = MxArray::zeros(&[1, 2, 4, 8], None).unwrap();

    let (result_k, result_v) = cache.update_and_fetch(&keys, &values).unwrap();

    assert_eq!(cache.get_offset(), 4);
    assert_shape(&result_k, &[1, 2, 4, 8]);
    assert_shape(&result_v, &[1, 2, 4, 8]);
}

#[test]
fn test_multiple_updates() {
    let mut cache = KVCache::new();

    // First update: 4 tokens
    let keys1 = MxArray::zeros(&[1, 2, 4, 8], None).unwrap();
    let values1 = MxArray::zeros(&[1, 2, 4, 8], None).unwrap();
    cache.update_and_fetch(&keys1, &values1).unwrap();
    assert_eq!(cache.get_offset(), 4);

    // Second update: 3 more tokens
    let keys2 = MxArray::zeros(&[1, 2, 3, 8], None).unwrap();
    let values2 = MxArray::zeros(&[1, 2, 3, 8], None).unwrap();
    let (result_k, result_v) = cache.update_and_fetch(&keys2, &values2).unwrap();

    assert_eq!(cache.get_offset(), 7);
    assert_shape(&result_k, &[1, 2, 7, 8]);
    assert_shape(&result_v, &[1, 2, 7, 8]);
}

#[test]
fn test_single_token_updates() {
    let mut cache = KVCache::new();

    // Initial prefill
    let keys1 = MxArray::zeros(&[1, 4, 5, 16], None).unwrap();
    let values1 = MxArray::zeros(&[1, 4, 5, 16], None).unwrap();
    cache.update_and_fetch(&keys1, &values1).unwrap();
    assert_eq!(cache.get_offset(), 5);

    // Single token updates (generation)
    for i in 0..3 {
        let key_token = MxArray::zeros(&[1, 4, 1, 16], None).unwrap();
        let value_token = MxArray::zeros(&[1, 4, 1, 16], None).unwrap();
        let (result_k, _) = cache.update_and_fetch(&key_token, &value_token).unwrap();

        assert_eq!(cache.get_offset(), 5 + i + 1);
        assert_shape(&result_k, &[1, 4, 5 + i as i64 + 1, 16]);
    }
}

#[test]
fn test_reset() {
    let mut cache = KVCache::new();

    let keys = MxArray::zeros(&[2, 8, 6, 32], None).unwrap();
    let values = MxArray::zeros(&[2, 8, 6, 32], None).unwrap();
    cache.update_and_fetch(&keys, &values).unwrap();
    assert_eq!(cache.get_offset(), 6);

    cache.reset();
    assert_eq!(cache.get_offset(), 0);

    // After reset, can add new data
    let keys2 = MxArray::zeros(&[2, 8, 5, 32], None).unwrap();
    let values2 = MxArray::zeros(&[2, 8, 5, 32], None).unwrap();
    let (result_k, _) = cache.update_and_fetch(&keys2, &values2).unwrap();

    assert_eq!(cache.get_offset(), 5);
    assert_shape(&result_k, &[2, 8, 5, 32]);
}

#[test]
fn test_trim() {
    let mut cache = KVCache::new();

    let keys = MxArray::zeros(&[1, 2, 10, 8], None).unwrap();
    let values = MxArray::zeros(&[1, 2, 10, 8], None).unwrap();
    cache.update_and_fetch(&keys, &values).unwrap();
    assert_eq!(cache.get_offset(), 10);

    // Trim to 5
    cache.trim(5);
    assert_eq!(cache.get_offset(), 5);

    // Add more tokens after trim
    let keys2 = MxArray::zeros(&[1, 2, 3, 8], None).unwrap();
    let values2 = MxArray::zeros(&[1, 2, 3, 8], None).unwrap();
    let (result_k, _) = cache.update_and_fetch(&keys2, &values2).unwrap();

    assert_eq!(cache.get_offset(), 8);
    assert_shape(&result_k, &[1, 2, 8, 8]);
}

#[test]
fn test_trim_negative() {
    let mut cache = KVCache::new();

    let keys = MxArray::zeros(&[1, 2, 10, 8], None).unwrap();
    let values = MxArray::zeros(&[1, 2, 10, 8], None).unwrap();
    cache.update_and_fetch(&keys, &values).unwrap();

    // Trim with negative value should reset to 0
    cache.trim(-5);
    assert_eq!(cache.get_offset(), 0);
}

#[test]
fn test_trim_larger_than_offset() {
    let mut cache = KVCache::new();

    let keys = MxArray::zeros(&[1, 2, 10, 8], None).unwrap();
    let values = MxArray::zeros(&[1, 2, 10, 8], None).unwrap();
    cache.update_and_fetch(&keys, &values).unwrap();

    // Trim to larger than offset should do nothing
    cache.trim(100);
    assert_eq!(cache.get_offset(), 10);
}

#[test]
fn test_data_integrity() {
    let mut cache = KVCache::new();

    let keys1 = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4, 1]).unwrap();
    let values1 = MxArray::from_float32(&[10.0, 20.0, 30.0, 40.0], &[1, 1, 4, 1]).unwrap();

    let (result_k, result_v) = cache.update_and_fetch(&keys1, &values1).unwrap();
    result_k.eval();
    result_v.eval();
    let keys1_data = result_k.to_float32().unwrap().to_vec();
    let values1_data = result_v.to_float32().unwrap().to_vec();

    assert_eq!(keys1_data, vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(values1_data, vec![10.0, 20.0, 30.0, 40.0]);

    let keys2 = MxArray::from_float32(&[5.0, 6.0], &[1, 1, 2, 1]).unwrap();
    let values2 = MxArray::from_float32(&[50.0, 60.0], &[1, 1, 2, 1]).unwrap();

    let (result_k2, result_v2) = cache.update_and_fetch(&keys2, &values2).unwrap();
    result_k2.eval();
    result_v2.eval();
    let keys2_data = result_k2.to_float32().unwrap().to_vec();
    let values2_data = result_v2.to_float32().unwrap().to_vec();

    assert_eq!(keys2_data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(values2_data, vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
}

#[test]
fn test_batch_size_greater_than_one() {
    let mut cache = KVCache::new();

    let keys = MxArray::zeros(&[4, 2, 8, 16], None).unwrap();
    let values = MxArray::zeros(&[4, 2, 8, 16], None).unwrap();
    let (result_k, result_v) = cache.update_and_fetch(&keys, &values).unwrap();

    assert_eq!(cache.get_offset(), 8);
    assert_shape(&result_k, &[4, 2, 8, 16]);
    assert_shape(&result_v, &[4, 2, 8, 16]);
}

fn rows(n: i64, seed: f64) -> (MxArray, MxArray) {
    let k = MxArray::random_normal(&[1, 2, n, 8], seed, 1.0, None).unwrap();
    let v = MxArray::random_normal(&[1, 2, n, 8], -seed, 1.0, None).unwrap();
    (k, v)
}

fn bits(arr: &MxArray) -> (Vec<i64>, Vec<u32>) {
    arr.eval();
    (
        arr.shape().unwrap().to_vec(),
        arr.to_float32()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect(),
    )
}

#[test]
fn reserve_before_first_append_allocates_reserved_rows_once() {
    let mut cache = KVCache::new();
    cache.reserve(600).unwrap();
    assert_eq!(
        cache.capacity().unwrap(),
        0,
        "reserve on an empty cache is lazy"
    );
    let (k, v) = rows(4, 0.5);
    cache.update_and_fetch(&k, &v).unwrap();
    assert_eq!(cache.capacity().unwrap(), 768);
    assert_eq!(cache.get_offset(), 4);
    while cache.get_offset() < 600 {
        let (k, v) = rows(8, 0.25);
        cache.update_and_fetch(&k, &v).unwrap();
        assert_eq!(cache.capacity().unwrap(), 768);
    }
}

#[test]
fn reserve_after_append_copies_prefix_once_and_is_bit_identical() {
    let mut plain = KVCache::new();
    let mut reserved = KVCache::new();
    let (k, v) = rows(300, 1.0);
    plain.update_and_fetch(&k, &v).unwrap();
    reserved.update_and_fetch(&k, &v).unwrap();
    reserved.reserve(2000).unwrap();
    assert_eq!(reserved.capacity().unwrap(), 2048);
    assert_eq!(reserved.get_offset(), 300);

    let mut plain_capacities = vec![plain.capacity().unwrap()];
    for (cycle, keep) in [8, 1, 5, 8, 3, 8, 2, 7]
        .iter()
        .cycle()
        .take(200)
        .enumerate()
    {
        let (k, v) = rows(8, cycle as f64 * 0.01);
        let base = plain.get_offset();
        let (pk, pv) = plain.update_and_fetch(&k, &v).unwrap();
        let (rk, rv) = reserved.update_and_fetch(&k, &v).unwrap();
        assert_eq!(bits(&pk), bits(&rk), "keys cycle={cycle}");
        assert_eq!(bits(&pv), bits(&rv), "values cycle={cycle}");
        plain.trim(base + keep);
        reserved.trim(base + keep);
        assert_eq!(reserved.capacity().unwrap(), 2048, "cycle={cycle}");
        plain_capacities.push(plain.capacity().unwrap());
    }
    assert!(
        reserved.get_offset() > 300 + 4 * 256,
        "the trace must cross four 256-row boundaries"
    );
    plain_capacities.dedup();
    assert!(
        plain_capacities.len() >= 5,
        "the unreserved twin must grow at every boundary: {plain_capacities:?}"
    );
}

#[test]
fn reserve_is_noop_when_capacity_suffices() {
    let mut cache = KVCache::new();
    let (k, v) = rows(300, 1.0);
    cache.update_and_fetch(&k, &v).unwrap();
    let before = cache.keys_ref().unwrap().clone();
    cache.reserve(512).unwrap();
    cache.reserve(400).unwrap();
    assert_eq!(cache.capacity().unwrap(), 512);
    assert_eq!(bits(cache.keys_ref().unwrap()), bits(&before));
}

#[test]
fn reserve_nonpositive_is_noop() {
    let mut cache = KVCache::new();
    cache.reserve(0).unwrap();
    cache.reserve(-5).unwrap();
    let (k, v) = rows(4, 1.0);
    cache.update_and_fetch(&k, &v).unwrap();
    assert_eq!(cache.capacity().unwrap(), 256);
    assert!(
        cache.reserve(i32::MAX as i64).is_err(),
        "rounding past i32 must fail"
    );
}

#[test]
fn reset_clears_pending_rows() {
    let mut cache = KVCache::new();
    cache.reserve(4096).unwrap();
    cache.reset();
    let (k, v) = rows(300, 1.0);
    cache.update_and_fetch(&k, &v).unwrap();
    assert_eq!(cache.capacity().unwrap(), 512);
}

/// BF16 `[1, H, n, 256]` rows for the int8 tests (the int8 format is
/// defined at D = 256).
fn rows256(heads: i64, n: i64, seed: f64) -> (MxArray, MxArray) {
    let k = MxArray::random_normal(&[1, heads, n, 256], seed, 1.0, Some(DType::BFloat16)).unwrap();
    let v = MxArray::random_normal(&[1, heads, n, 256], -seed, 1.0, Some(DType::BFloat16)).unwrap();
    (k, v)
}

fn metal() -> bool {
    unsafe { mlx_sys::mlx_metal_is_available() }
}

/// Quantize -> dequantize keeps every element within half a quantization
/// step of its row (`max|x| / 127 / 2`, plus the BF16 rounding of the
/// dequantized value), and every row's scale is `max|x| / 127`.
#[test]
fn int8_round_trip_error_is_bounded_by_the_row_step() {
    if !metal() {
        return;
    }
    let (k, v) = rows256(4, 40, 3.0);
    let quantized = Int8KvRows::quantize(&k, &v).unwrap();
    assert_eq!(quantized.keys.dtype().unwrap(), DType::Int8);
    assert_eq!(quantized.key_scales.dtype().unwrap(), DType::Float32);
    assert_eq!(
        quantized.key_scales.shape().unwrap().to_vec(),
        vec![1, 4, 40]
    );
    let (dk, dv) = quantized.dequantize().unwrap();
    for (orig, deq, scales) in [
        (&k, &dk, &quantized.key_scales),
        (&v, &dv, &quantized.value_scales),
    ] {
        let x = orig.to_float32().unwrap();
        let y = deq.to_float32().unwrap();
        let s = scales.to_float32().unwrap();
        let mut worst_ratio = 0f32;
        for row in 0..(4 * 40) {
            let xs = &x[row * 256..(row + 1) * 256];
            let ys = &y[row * 256..(row + 1) * 256];
            let max = xs.iter().fold(0f32, |m, a| m.max(a.abs()));
            let scale = s[row];
            assert!(
                (scale - max / 127.0).abs() <= max / 127.0 * 1e-6 + 1e-12,
                "row {row}: scale {scale} != max/127 {}",
                max / 127.0
            );
            // Half a step plus the BF16 rounding of the dequantized value
            // (|y| <= max, so <= max * 2^-8).
            let bound = scale / 2.0 + max / 256.0;
            for (a, b) in xs.iter().zip(ys) {
                let diff = (a - b).abs();
                assert!(
                    diff <= bound + 1e-6,
                    "row {row}: |{a} - {b}| = {diff} > {bound}"
                );
                worst_ratio = worst_ratio.max(diff / bound.max(1e-12));
            }
        }
        assert!(worst_ratio > 0.0, "the data must exercise the rounding");
    }
}

/// The Metal quantizer and the MLX-op reference produce identical int8
/// rows and scales.
#[test]
fn int8_quantizer_matches_its_mlx_op_reference() {
    if !metal() {
        return;
    }
    let (k, _) = rows256(4, 37, 11.0);
    // A row of zeros quantizes to zeros with scale 0.
    let zeros = MxArray::zeros(&[1, 4, 1, 256], Some(DType::BFloat16)).unwrap();
    let k = MxArray::concatenate(&k, &zeros, 2).unwrap();
    let (q, s) = mlx_core::array::kv_int8::quantize_kv_rows(&k).unwrap();
    let (rq, rs) = mlx_core::array::kv_int8::quantize_kv_rows_reference(&k).unwrap();
    assert_eq!(q.to_int8().unwrap(), rq.to_int8().unwrap());
    assert_eq!(bits(&s), bits(&rs));
    let s = s.to_float32().unwrap();
    for head in 0..4 {
        assert_eq!(s[head * 38 + 37], 0.0, "zero row scale");
    }
    let q = q.to_int8().unwrap();
    assert!(q.iter().all(|&x| (-127..=127).contains(&x)));
    assert!(
        q.iter().any(|&x| x == 127 || x == -127),
        "every row hits its max"
    );
}

#[test]
fn kv_format_parses_its_two_names() {
    assert_eq!(KvFormat::parse(None), Ok(KvFormat::Bf16));
    assert_eq!(KvFormat::parse(Some("")), Ok(KvFormat::Bf16));
    assert_eq!(KvFormat::parse(Some("bf16")), Ok(KvFormat::Bf16));
    assert_eq!(KvFormat::parse(Some(" INT8 ")), Ok(KvFormat::Int8));
    assert!(KvFormat::parse(Some("fp8")).is_err());
    assert_eq!(KvFormat::Bf16.row_bytes(256, 2), 512);
    assert_eq!(KvFormat::Int8.row_bytes(256, 2), 260);
}

#[test]
fn unreserved_growth_is_unchanged() {
    let mut cache = KVCache::new();
    let (k, v) = rows(300, 1.0);
    cache.update_and_fetch(&k, &v).unwrap();
    assert_eq!(cache.capacity().unwrap(), 512);
    cache.trim(257);
    let (k, v) = rows(300, 2.0);
    cache.update_and_fetch(&k, &v).unwrap();
    assert_eq!(cache.capacity().unwrap(), 257 + 2 * 256);
    cache.trim(512);
    let (k, v) = rows(300, 3.0);
    cache.update_and_fetch(&k, &v).unwrap();
    assert_eq!(
        cache.capacity().unwrap(),
        769 + 2 * 256,
        "a step-aligned frontier keeps the whole old buffer"
    );
}

#[test]
fn compact_tree_rows_fast_path_and_non_contiguous_branch() {
    let (b, h, d) = (1i64, 4i64, 256i64);
    let prefix_len = 6i64;
    let tree_len = 12i64;
    let prefix_k = rand_bf16(&[b, h, prefix_len, d]);
    let prefix_v = rand_bf16(&[b, h, prefix_len, d]);
    let tree_k = rand_bf16(&[b, h, tree_len, d]);
    let tree_v = rand_bf16(&[b, h, tree_len, d]);

    // 1. Contiguous prefix fast path.
    let mut fast = KVCache::new();
    fast.update_and_fetch(&prefix_k, &prefix_v).unwrap();
    let base = fast.get_offset();
    fast.update_and_fetch(&tree_k, &tree_v).unwrap();
    fast.compact_tree_rows(base, &[0, 1, 2], true).unwrap();
    assert_eq!(fast.get_offset(), base + 3);
    let want_k_fast =
        MxArray::concatenate(&prefix_k, &tree_k.slice_axis(2, 0, 3).unwrap(), 2).unwrap();
    let want_v_fast =
        MxArray::concatenate(&prefix_v, &tree_v.slice_axis(2, 0, 3).unwrap(), 2).unwrap();
    assert!(bits_equal(
        &fast
            .keys_ref()
            .unwrap()
            .slice_axis(2, 0, base as i64 + 3)
            .unwrap(),
        &want_k_fast
    ));
    assert!(bits_equal(
        &fast
            .values_ref()
            .unwrap()
            .slice_axis(2, 0, base as i64 + 3)
            .unwrap(),
        &want_v_fast
    ));

    // 2. Non-contiguous accepted tree branch [0, 4, 7, 11].
    let mut branch = KVCache::new();
    branch.update_and_fetch(&prefix_k, &prefix_v).unwrap();
    let base = branch.get_offset();
    branch.update_and_fetch(&tree_k, &tree_v).unwrap();
    let accepted = [0usize, 4, 7, 11];
    branch.compact_tree_rows(base, &accepted, false).unwrap();
    assert_eq!(branch.get_offset(), base + accepted.len() as i32);

    let idx = MxArray::from_int32(&[0, 4, 7, 11], &[4]).unwrap();
    let want_k = MxArray::concatenate(&prefix_k, &tree_k.take(&idx, 2).unwrap(), 2).unwrap();
    let want_v = MxArray::concatenate(&prefix_v, &tree_v.take(&idx, 2).unwrap(), 2).unwrap();
    let got_k = branch
        .keys_ref()
        .unwrap()
        .slice_axis(2, 0, branch.get_offset() as i64)
        .unwrap();
    let got_v = branch
        .values_ref()
        .unwrap()
        .slice_axis(2, 0, branch.get_offset() as i64)
        .unwrap();
    assert!(bits_equal(&got_k, &want_k), "compacted K rows mismatch");
    assert!(bits_equal(&got_v, &want_v), "compacted V rows mismatch");

    // 3. Validation guards.
    assert!(branch.compact_tree_rows(-1, &[0], true).is_err());
    assert!(branch.compact_tree_rows(base, &[0, 2], true).is_err());
    assert!(branch.compact_tree_rows(base, &[0, 16], false).is_err());
    assert!(branch.compact_tree_rows(base, &[0, 10], false).is_err());
}

#[test]
fn qk_norm_rope_update_and_fetch_tree_matches_per_depth_rope() {
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    use mlx_core::nn::{RMSNorm, RoPE};
    let (b, t, hq, hkv, d) = (1i64, 8i64, 24i64, 4i64, 256i64);
    let prefix_len = 5i64;
    let depths_host = [0i32, 1, 2, 1, 2, 3, 2, 3];
    let depths = MxArray::from_int32(&depths_host, &[t]).unwrap();

    let prefix_k = rand_bf16(&[b, hkv, prefix_len, d]);
    let prefix_v = rand_bf16(&[b, hkv, prefix_len, d]);
    let q_in = rand_bf16(&[b, t, hq, d]);
    let k_in = rand_bf16(&[b, t, hkv, d]);
    let v_in = rand_bf16(&[b, t, hkv, d]);
    let qw = rand_bf16(&[d]);
    let kw = rand_bf16(&[d]);
    let eps = 1e-6f32;
    let rope_dims = 64i32;
    let rope_base = 10_000_000.0f32;

    let mut fused = KVCache::new();
    fused.update_and_fetch(&prefix_k, &prefix_v).unwrap();
    let (q_got, k_got, v_got) = fused
        .qk_norm_rope_update_and_fetch_tree(
            &q_in, &k_in, &v_in, &qw, &kw, &depths, eps, rope_dims, rope_base, 1.0, false,
        )
        .unwrap()
        .expect("CUDA tree QK-norm/RoPE/KV-store must accept Qwen3.8 geometry");
    assert_eq!(fused.get_offset(), (prefix_len + t) as i32);

    let mut q_norm = RMSNorm::new(d as u32, Some(f64::from(eps))).unwrap();
    q_norm.set_weight(&qw).unwrap();
    let mut k_norm = RMSNorm::new(d as u32, Some(f64::from(eps))).unwrap();
    k_norm.set_weight(&kw).unwrap();
    let rope = RoPE::new(
        rope_dims,
        Some(false),
        Some(f64::from(rope_base)),
        Some(1.0),
    );
    let pos_offsets: Vec<i32> = depths_host
        .iter()
        .map(|&dp| dp + prefix_len as i32)
        .collect();
    let pos_arr = MxArray::from_int32(&pos_offsets, &[t]).unwrap();
    let q_ref = rope
        .forward_with_offsets(
            &q_norm
                .forward(&q_in)
                .unwrap()
                .reshape(&[t, hq, 1, d])
                .unwrap(),
            &pos_arr,
        )
        .unwrap()
        .reshape(&[1, t, hq, d])
        .unwrap()
        .transpose(Some(&[0, 2, 1, 3]))
        .unwrap();
    let k_ref_new = rope
        .forward_with_offsets(
            &k_norm
                .forward(&k_in)
                .unwrap()
                .reshape(&[t, hkv, 1, d])
                .unwrap(),
            &pos_arr,
        )
        .unwrap()
        .reshape(&[1, t, hkv, d])
        .unwrap()
        .transpose(Some(&[0, 2, 1, 3]))
        .unwrap();
    let v_ref_new = v_in.transpose(Some(&[0, 2, 1, 3])).unwrap();
    let mut reference = KVCache::new();
    reference.update_and_fetch(&prefix_k, &prefix_v).unwrap();
    let (k_ref, v_ref) = reference.update_and_fetch(&k_ref_new, &v_ref_new).unwrap();

    let max_diff = |a: &MxArray, b: &MxArray| -> f32 {
        let af = a.astype(DType::Float32).unwrap().to_float32().unwrap();
        let bf = b.astype(DType::Float32).unwrap().to_float32().unwrap();
        af.iter()
            .zip(bf.iter())
            .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()))
    };
    assert!(max_diff(&q_got, &q_ref) <= 2e-2, "tree Q mismatch");
    assert!(max_diff(&k_got, &k_ref) <= 2e-2, "tree K mismatch");
    assert!(bits_equal(&v_got, &v_ref), "tree V mismatch");
}

#[test]
fn select_batch_rows_preserves_capacity_offset_and_unaliased_storage() -> Result<()> {
    // Empty cache accepts valid 1D indices as a no-op and rejects invalid shapes.
    let mut empty = KVCache::new();
    let valid_idx = MxArray::from_int32(&[0], &[1])?;
    empty.select_batch_rows(&valid_idx)?;
    assert!(empty.keys_ref().is_none());
    assert_eq!(empty.get_offset(), 0);

    let empty_idx = MxArray::from_int32(&[], &[0])?;
    assert!(empty.select_batch_rows(&empty_idx).is_err());
    let rank2_idx = MxArray::from_int32(&[0, 1], &[1, 2])?;
    assert!(empty.select_batch_rows(&rank2_idx).is_err());

    // Populate B=3, Hkv=2, T=5, D=4 cache (allocated capacity = 256).
    let total = 3 * 2 * 5 * 4;
    let k_vals: Vec<f32> = (0..total).map(|i| (i as f32) * 0.25 + 1.0).collect();
    let v_vals: Vec<f32> = (0..total).map(|i| -((i as f32) * 0.5 + 2.0)).collect();
    let k_in = MxArray::from_float32(&k_vals, &[3, 2, 5, 4])?;
    let v_in = MxArray::from_float32(&v_vals, &[3, 2, 5, 4])?;

    let mut cache = KVCache::new();
    cache.update_and_fetch(&k_in, &v_in)?;
    let cap_before = cache.capacity()?;
    assert_eq!(cap_before, 256);
    assert_eq!(cache.get_offset(), 5);

    // Retain original handles to confirm subsequent in-place updates do not alias them.
    let orig_k = cache
        .keys_ref()
        .ok_or_else(|| Error::from_reason("missing keys before select"))?
        .clone();
    let orig_v = cache
        .values_ref()
        .ok_or_else(|| Error::from_reason("missing values before select"))?
        .clone();

    // Compact to rows [2, 0] -> batch 2, preserving full capacity and offset.
    let idx = MxArray::from_int32(&[2, 0], &[2])?;
    cache.select_batch_rows(&idx)?;
    assert_eq!(cache.get_offset(), 5);
    assert_eq!(cache.capacity()?, cap_before);

    let got_k = cache
        .keys_ref()
        .ok_or_else(|| Error::from_reason("missing keys after select"))?;
    let got_v = cache
        .values_ref()
        .ok_or_else(|| Error::from_reason("missing values after select"))?;
    assert_eq!(got_k.shape()?.as_ref(), [2, 2, cap_before, 4]);
    assert_eq!(got_v.shape()?.as_ref(), [2, 2, cap_before, 4]);

    let expected_k = k_in.take(&idx, 0)?.to_float32()?;
    let expected_v = v_in.take(&idx, 0)?.to_float32()?;
    assert_eq!(
        got_k.slice_axis(2, 0, 5)?.to_float32()?.as_ref(),
        expected_k.as_ref()
    );
    assert_eq!(
        got_v.slice_axis(2, 0, 5)?.to_float32()?.as_ref(),
        expected_v.as_ref()
    );

    // Subsequent in-place append must succeed without growing and without mutating `orig_k/v`.
    let step_k = MxArray::from_float32(&[99.0f32; 2 * 2 * 4], &[2, 2, 1, 4])?;
    let step_v = MxArray::from_float32(&[-99.0f32; 2 * 2 * 4], &[2, 2, 1, 4])?;
    cache.update_and_fetch(&step_k, &step_v)?;
    assert_eq!(cache.get_offset(), 6);
    assert_eq!(cache.capacity()?, cap_before);
    assert_eq!(
        orig_k.slice_axis(2, 5, 6)?.to_float32()?.as_ref(),
        [0.0f32; 3 * 2 * 4]
    );
    assert_eq!(
        orig_v.slice_axis(2, 5, 6)?.to_float32()?.as_ref(),
        [0.0f32; 3 * 2 * 4]
    );
    Ok(())
}

#[test]
fn retain_recent_compact_and_fork_with_extra_capacity() -> Result<()> {
    let (b, h, d) = (1i64, 4i64, 8i64);
    let total_rows = 12i64;
    let k_vals: Vec<f32> = (0..(b * h * total_rows * d))
        .map(|i| (i as f32) * 0.125 + 1.0)
        .collect();
    let v_vals: Vec<f32> = (0..(b * h * total_rows * d))
        .map(|i| -((i as f32) * 0.25 + 0.5))
        .collect();
    let k_in = MxArray::from_float32(&k_vals, &[b, h, total_rows, d])?;
    let v_in = MxArray::from_float32(&v_vals, &[b, h, total_rows, d])?;

    // Default step = 256: retain_recent(5) keeps 5 live rows inside a 5 + 256 = 261 buffer.
    let mut cache = KVCache::new();
    cache.update_and_fetch(&k_in, &v_in)?;
    cache.retain_recent(5)?;
    assert_eq!(cache.get_offset(), 5);
    assert_eq!(cache.capacity()?, 5 + 256);

    let expected_k = k_in.slice_axis(2, total_rows - 5, total_rows)?;
    let expected_v = v_in.slice_axis(2, total_rows - 5, total_rows)?;

    // Compact shrinks capacity and nbytes to the 5 live rows in owned storage.
    cache.compact()?;
    let ck = cache.keys_ref().expect("keys after compact");
    let cv = cache.values_ref().expect("values after compact");
    MxArray::eval_arrays(&[ck, cv])?;
    let expected_bytes = (b * h * 5 * d) as usize * std::mem::size_of::<f32>();
    assert_eq!(cache.get_offset(), 5);
    assert_eq!(cache.capacity()?, 5);
    assert_eq!(ck.nbytes(), expected_bytes);
    assert_eq!(cv.nbytes(), expected_bytes);
    assert!(bits_equal(ck, &expected_k));
    assert!(bits_equal(cv, &expected_v));

    // Idempotent when already compact.
    cache.compact()?;
    assert_eq!(cache.capacity()?, 5);

    // Fork with extra capacity allocates [B, H, offset + extra, D] in one pass
    // so subsequent appends fit in place without growing or mutating the snapshot.
    let mut forked = cache.fork_with_extra_capacity(16)?;
    assert_eq!(forked.get_offset(), 5);
    assert_eq!(forked.capacity()?, 21);
    assert!(bits_equal(
        &forked.keys_ref().unwrap().slice_axis(2, 0, 5)?,
        &expected_k
    ));
    assert!(bits_equal(
        &forked.values_ref().unwrap().slice_axis(2, 0, 5)?,
        &expected_v
    ));

    let step_k = MxArray::from_float32(&vec![77.0f32; (b * h * 2 * d) as usize], &[b, h, 2, d])?;
    let step_v = MxArray::from_float32(&vec![-77.0f32; (b * h * 2 * d) as usize], &[b, h, 2, d])?;
    forked.update_and_fetch(&step_k, &step_v)?;
    assert_eq!(forked.get_offset(), 7);
    assert_eq!(
        forked.capacity()?,
        21,
        "append within extra capacity must not reallocate"
    );
    // Snapshot remains untouched and still compact.
    assert_eq!(cache.get_offset(), 5);
    assert_eq!(cache.capacity()?, 5);
    assert!(bits_equal(cache.keys_ref().unwrap(), &expected_k));
    assert!(bits_equal(cache.values_ref().unwrap(), &expected_v));

    // Compacting a reset (offset == 0) cache releases its buffers.
    forked.reset_keep_capacity();
    assert_eq!(forked.get_offset(), 0);
    assert!(forked.keys_ref().is_some());
    forked.compact()?;
    assert!(forked.keys_ref().is_none());
    assert!(forked.values_ref().is_none());
    assert_eq!(forked.capacity()?, 0);
    Ok(())
}
