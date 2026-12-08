use mlx_core::array::MxArray;
use mlx_core::transformer::rotating_kv_cache::RotatingKVCache;

fn random_kv(batch: i64, heads: i64, seq: i64, dim: i64) -> (MxArray, MxArray) {
    let keys = MxArray::random_normal(&[batch, heads, seq, dim], 0.0, 1.0, None).unwrap();
    let values = MxArray::random_normal(&[batch, heads, seq, dim], 0.0, 1.0, None).unwrap();
    (keys, values)
}

/// K/V for tokens `start ..= start + len - 1`, one value per token, so a
/// readback names the tokens it contains. Values are `10x` the keys, which
/// catches a K/V swap.
fn ramp_kv(start: i64, len: i64) -> (MxArray, MxArray) {
    let keys: Vec<f32> = (start..start + len).map(|token| token as f32).collect();
    let values: Vec<f32> = keys.iter().map(|key| key * 10.0).collect();
    (
        MxArray::from_float32(&keys, &[1, 1, len, 1]).unwrap(),
        MxArray::from_float32(&values, &[1, 1, len, 1]).unwrap(),
    )
}

fn read_f32(arr: &MxArray) -> Vec<f32> {
    arr.eval();
    arr.to_float32().unwrap().to_vec()
}

fn assert_shape(arr: &MxArray, expected: &[i64]) {
    let shape = arr.shape().unwrap();
    assert_eq!(shape.len(), expected.len(), "Shape dimension mismatch");
    for (i, &exp) in expected.iter().enumerate() {
        assert_eq!(shape[i], exp, "Shape mismatch at dimension {}", i);
    }
}

fn assert_float_data(arr: &MxArray, expected: &[f32]) {
    arr.eval();
    let data = arr.to_float32().unwrap().to_vec();
    assert_eq!(data, expected);
}

#[test]
fn test_cache_creation() {
    let cache = RotatingKVCache::new(8, None);
    assert_eq!(cache.get_offset(), 0);
    assert_eq!(cache.get_max_size(), 8);
    assert_eq!(cache.get_keep(), 0);
    assert_eq!(cache.get_idx(), 0);
}

#[test]
fn test_cache_creation_with_keep() {
    let cache = RotatingKVCache::new(8, Some(2));
    assert_eq!(cache.get_max_size(), 8);
    assert_eq!(cache.get_keep(), 2);
}

#[test]
fn test_update_below_max_size() {
    let mut cache = RotatingKVCache::new(10, None);
    let (keys, values) = random_kv(1, 2, 6, 8);

    let result = cache.update_and_fetch(&keys, &values).unwrap();

    assert_eq!(result.len(), 2);
    assert_eq!(cache.get_offset(), 6);
    assert_shape(&result[0], &[1, 2, 6, 8]);
    assert_shape(&result[1], &[1, 2, 6, 8]);
}

#[test]
fn test_multiple_updates_below_max() {
    let mut cache = RotatingKVCache::new(10, None);

    let (keys1, values1) = random_kv(1, 2, 4, 8);
    cache.update_and_fetch(&keys1, &values1).unwrap();

    let (keys2, values2) = random_kv(1, 2, 3, 8);
    let result = cache.update_and_fetch(&keys2, &values2).unwrap();

    assert_eq!(cache.get_offset(), 7);
    assert_shape(&result[0], &[1, 2, 7, 8]);
}

#[test]
fn test_rotation_exceeds_max_size() {
    let mut cache = RotatingKVCache::new(4, Some(0));
    let (keys, values) = random_kv(1, 2, 10, 8);

    let result = cache.update_and_fetch(&keys, &values).unwrap();

    assert_eq!(cache.get_offset(), 10);
    let seq_len = result[0].shape().unwrap()[2];
    assert!(seq_len >= 4);
    assert!(seq_len <= 13);
}

#[test]
fn test_keep_tokens_during_rotation() {
    let mut cache = RotatingKVCache::new(8, Some(2));
    let (keys, values) = random_kv(1, 2, 12, 8);

    let result = cache.update_and_fetch(&keys, &values).unwrap();

    assert_eq!(cache.get_offset(), 12);
    let seq_len = result[0].shape().unwrap()[2];
    assert!(seq_len >= 8);
}

#[test]
fn test_single_token_updates() {
    let mut cache = RotatingKVCache::new(10, Some(0));

    let (keys1, values1) = random_kv(1, 4, 5, 16);
    cache.update_and_fetch(&keys1, &values1).unwrap();
    assert_eq!(cache.get_offset(), 5);

    for i in 0..3 {
        let (key_token, value_token) = random_kv(1, 4, 1, 16);
        let result = cache.update_and_fetch(&key_token, &value_token).unwrap();

        assert_eq!(cache.get_offset(), 5 + i + 1);
        assert_shape(&result[0], &[1, 4, 5 + i as i64 + 1, 16]);
    }
}

#[test]
fn test_single_token_rotation() {
    let mut cache = RotatingKVCache::new(6, Some(0));

    let (keys1, values1) = random_kv(1, 2, 6, 8);
    cache.update_and_fetch(&keys1, &values1).unwrap();

    for i in 0..4 {
        let (key_token, value_token) = random_kv(1, 2, 1, 8);
        let result = cache.update_and_fetch(&key_token, &value_token).unwrap();

        assert_eq!(cache.get_offset(), 6 + i + 1);
        assert_shape(&result[0], &[1, 2, 6, 8]);
    }
}

#[test]
fn test_reset() {
    let mut cache = RotatingKVCache::new(8, Some(2));

    let (keys, values) = random_kv(2, 8, 6, 32);
    cache.update_and_fetch(&keys, &values).unwrap();
    assert_eq!(cache.get_offset(), 6);

    cache.reset();
    assert_eq!(cache.get_offset(), 0);
    assert_eq!(cache.get_idx(), 0);

    let (keys2, values2) = random_kv(2, 8, 5, 32);
    let result = cache.update_and_fetch(&keys2, &values2).unwrap();

    assert_eq!(cache.get_offset(), 5);
    assert_shape(&result[0], &[2, 8, 5, 32]);
}

#[test]
fn test_max_size_one() {
    let mut cache = RotatingKVCache::new(1, Some(0));

    for i in 0..3 {
        let (keys, values) = random_kv(1, 2, 1, 8);
        let result = cache.update_and_fetch(&keys, &values).unwrap();

        assert_eq!(cache.get_offset(), i + 1);
        assert_shape(&result[0], &[1, 2, 1, 8]);
    }
}

#[test]
fn test_batch_size_greater_than_one() {
    let mut cache = RotatingKVCache::new(10, Some(2));

    let (keys, values) = random_kv(4, 2, 8, 16);
    let result = cache.update_and_fetch(&keys, &values).unwrap();

    assert_eq!(cache.get_offset(), 8);
    assert_shape(&result[0], &[4, 2, 8, 16]);
}

#[test]
fn test_data_integrity() {
    let mut cache = RotatingKVCache::new(10, Some(0));

    let keys1 = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4, 1]).unwrap();
    let values1 = MxArray::from_float32(&[10.0, 20.0, 30.0, 40.0], &[1, 1, 4, 1]).unwrap();

    let result1 = cache.update_and_fetch(&keys1, &values1).unwrap();
    result1[0].eval();
    result1[1].eval();
    let keys1_data = result1[0].to_float32().unwrap().to_vec();
    let values1_data = result1[1].to_float32().unwrap().to_vec();

    assert_eq!(keys1_data, vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(values1_data, vec![10.0, 20.0, 30.0, 40.0]);

    let keys2 = MxArray::from_float32(&[5.0, 6.0], &[1, 1, 2, 1]).unwrap();
    let values2 = MxArray::from_float32(&[50.0, 60.0], &[1, 1, 2, 1]).unwrap();

    let result2 = cache.update_and_fetch(&keys2, &values2).unwrap();
    result2[0].eval();
    result2[1].eval();
    let keys2_data = result2[0].to_float32().unwrap().to_vec();
    let values2_data = result2[1].to_float32().unwrap().to_vec();

    assert_eq!(keys2_data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(values2_data, vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
}

#[test]
fn test_long_generation_with_rotation() {
    let mut cache = RotatingKVCache::new(8, Some(2));

    let (keys1, values1) = random_kv(1, 2, 5, 8);
    cache.update_and_fetch(&keys1, &values1).unwrap();

    for i in 0..20 {
        let (key_token, value_token) = random_kv(1, 2, 1, 8);
        let result = cache.update_and_fetch(&key_token, &value_token).unwrap();

        assert_eq!(cache.get_offset(), 5 + i + 1);
        if 5 + i + 1 >= 8 {
            assert_shape(&result[0], &[1, 2, 8, 8]);
        }
    }

    assert_eq!(cache.get_offset(), 25);
}

#[test]
fn test_multi_chunk_stays_within_window() {
    let mut cache = RotatingKVCache::new(8, None);
    let k1 = MxArray::ones(&[1, 1, 6, 4], None).unwrap();
    let v1 = k1.clone();
    cache.update_and_fetch(&k1, &v1).unwrap();

    let k2 = MxArray::ones(&[1, 1, 6, 4], None).unwrap();
    let v2 = k2.clone();
    let r2 = cache.update_and_fetch(&k2, &v2).unwrap();
    assert_eq!(
        r2[0].shape_at(2).unwrap(),
        12,
        "prefill attention sees previous window plus current chunk"
    );

    // Single token after should yield window-bounded cache
    let k3 = MxArray::ones(&[1, 1, 1, 4], None).unwrap();
    let v3 = k3.clone();
    let r = cache.update_and_fetch(&k3, &v3).unwrap();
    assert!(
        r[0].shape_at(2).unwrap() <= 8,
        "cache must not exceed window"
    );
    let (stored_k, _) = cache.fetch_current_kv().unwrap();
    assert!(
        stored_k.shape_at(2).unwrap() <= 8,
        "stored rotating cache must remain window bounded"
    );
}

#[test]
fn test_multi_token_append_larger_than_window_stores_only_tail() {
    let mut cache = RotatingKVCache::new(4, None);

    let prefix_keys = MxArray::from_float32(&[1.0], &[1, 1, 1, 1]).unwrap();
    let prefix_values = MxArray::from_float32(&[10.0], &[1, 1, 1, 1]).unwrap();
    cache
        .update_and_fetch(&prefix_keys, &prefix_values)
        .unwrap();

    let chunk1_keys =
        MxArray::from_float32(&[2.0, 3.0, 4.0, 5.0, 6.0, 7.0], &[1, 1, 6, 1]).unwrap();
    let chunk1_values =
        MxArray::from_float32(&[20.0, 30.0, 40.0, 50.0, 60.0, 70.0], &[1, 1, 6, 1]).unwrap();
    let chunk1_attention = cache
        .update_and_fetch(&chunk1_keys, &chunk1_values)
        .unwrap();
    assert_shape(&chunk1_attention[0], &[1, 1, 7, 1]);

    let (stored_after_chunk1, _) = cache.fetch_current_kv().unwrap();
    assert_shape(&stored_after_chunk1, &[1, 1, 4, 1]);
    assert_float_data(&stored_after_chunk1, &[4.0, 5.0, 6.0, 7.0]);

    let chunk2_keys =
        MxArray::from_float32(&[8.0, 9.0, 10.0, 11.0, 12.0, 13.0], &[1, 1, 6, 1]).unwrap();
    let chunk2_values =
        MxArray::from_float32(&[80.0, 90.0, 100.0, 110.0, 120.0, 130.0], &[1, 1, 6, 1]).unwrap();
    let chunk2_attention = cache
        .update_and_fetch(&chunk2_keys, &chunk2_values)
        .unwrap();

    assert_shape(&chunk2_attention[0], &[1, 1, 10, 1]);
    assert_float_data(
        &chunk2_attention[0],
        &[4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0],
    );

    let (stored_after_chunk2, _) = cache.fetch_current_kv().unwrap();
    assert_shape(&stored_after_chunk2, &[1, 1, 4, 1]);
    assert_float_data(&stored_after_chunk2, &[10.0, 11.0, 12.0, 13.0]);
    assert_eq!(cache.get_offset(), 13);
    assert_eq!(cache.get_cached_token_count().unwrap(), 4);
}

/// A snapshot must stay intact when the source cache (or a cache
/// restored from it) later takes the single-token IN-PLACE update path,
/// which overwrites the live array's descriptor instead of rebinding it.
#[test]
fn test_snapshot_is_immune_to_in_place_updates() {
    // Single over-window concat leaves storage in temporal order with
    // idx == max_size, so the next single-token update writes in place.
    let mut source = RotatingKVCache::new(4, None);
    let keys = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[1, 1, 6, 1]).unwrap();
    let values =
        MxArray::from_float32(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0], &[1, 1, 6, 1]).unwrap();
    source.update_and_fetch(&keys, &values).unwrap();

    let snapshot = source.snapshot().unwrap().unwrap();
    assert_float_data(&snapshot.keys, &[3.0, 4.0, 5.0, 6.0]);

    // In-place single-token update on the SOURCE must not leak into the
    // snapshot.
    let k7 = MxArray::from_float32(&[7.0], &[1, 1, 1, 1]).unwrap();
    let v7 = MxArray::from_float32(&[70.0], &[1, 1, 1, 1]).unwrap();
    source.update_and_fetch(&k7, &v7).unwrap();
    assert_float_data(&snapshot.keys, &[3.0, 4.0, 5.0, 6.0]);
    assert_float_data(&snapshot.values, &[30.0, 40.0, 50.0, 60.0]);

    // In-place single-token update on a RESTORED cache must not leak
    // into the snapshot either; a second restore still sees the
    // original tail.
    let mut restored = RotatingKVCache::new(4, None);
    restored.restore_snapshot(&snapshot).unwrap();
    restored.update_and_fetch(&k7, &v7).unwrap();
    assert_float_data(&snapshot.keys, &[3.0, 4.0, 5.0, 6.0]);

    let mut restored_again = RotatingKVCache::new(4, None);
    restored_again.restore_snapshot(&snapshot).unwrap();
    let (again_keys, again_values) = restored_again.fetch_current_kv().unwrap();
    assert_float_data(&again_keys, &[3.0, 4.0, 5.0, 6.0]);
    assert_float_data(&again_values, &[30.0, 40.0, 50.0, 60.0]);
}

#[test]
fn test_snapshot_restore_after_wrap_preserves_temporal_tail() {
    let mut source = RotatingKVCache::new(4, None);
    let keys1 = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4, 1]).unwrap();
    let values1 = MxArray::from_float32(&[10.0, 20.0, 30.0, 40.0], &[1, 1, 4, 1]).unwrap();
    source.update_and_fetch(&keys1, &values1).unwrap();

    let keys2 = MxArray::from_float32(&[5.0], &[1, 1, 1, 1]).unwrap();
    let values2 = MxArray::from_float32(&[50.0], &[1, 1, 1, 1]).unwrap();
    source.update_and_fetch(&keys2, &values2).unwrap();

    let keys3 = MxArray::from_float32(&[6.0], &[1, 1, 1, 1]).unwrap();
    let values3 = MxArray::from_float32(&[60.0], &[1, 1, 1, 1]).unwrap();
    source.update_and_fetch(&keys3, &values3).unwrap();

    let snapshot = source.snapshot().unwrap().unwrap();
    assert_eq!(snapshot.offset, 6);
    assert_eq!(snapshot.max_size, 4);
    assert_eq!(snapshot.cached_tokens, 4);
    assert_float_data(&snapshot.keys, &[3.0, 4.0, 5.0, 6.0]);
    assert_float_data(&snapshot.values, &[30.0, 40.0, 50.0, 60.0]);

    let mut restored = RotatingKVCache::new(4, None);
    restored.restore_snapshot(&snapshot).unwrap();

    let state = restored.state().unwrap();
    assert!(state.initialized);
    assert_eq!(state.offset, 6);
    assert_eq!(state.cached_tokens, 4);
    assert_eq!(state.window_size, 4);

    let (restored_keys, restored_values) = restored.fetch_current_kv().unwrap();
    assert_float_data(&restored_keys, &[3.0, 4.0, 5.0, 6.0]);
    assert_float_data(&restored_values, &[30.0, 40.0, 50.0, 60.0]);

    let append_keys = MxArray::from_float32(&[7.0, 8.0], &[1, 1, 2, 1]).unwrap();
    let append_values = MxArray::from_float32(&[70.0, 80.0], &[1, 1, 2, 1]).unwrap();

    let source_attention = source
        .update_and_fetch(&append_keys, &append_values)
        .unwrap();
    let restored_attention = restored
        .update_and_fetch(&append_keys, &append_values)
        .unwrap();

    assert_float_data(&source_attention[0], &[3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    assert_float_data(&source_attention[1], &[30.0, 40.0, 50.0, 60.0, 70.0, 80.0]);
    assert_float_data(&restored_attention[0], &[3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    assert_float_data(
        &restored_attention[1],
        &[30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
    );

    let (source_tail, _) = source.fetch_current_kv().unwrap();
    let (restored_tail, _) = restored.fetch_current_kv().unwrap();
    assert_float_data(&source_tail, &[5.0, 6.0, 7.0, 8.0]);
    assert_float_data(&restored_tail, &[5.0, 6.0, 7.0, 8.0]);
}

/// A boundary SHORTER than the window restores a PRE-WRAP cache:
/// `idx == cached_tokens < max_size`. That is the state a natural prefill
/// of the same length leaves behind, not a truncated one — the two must be
/// indistinguishable, including the write index the next append uses.
///
/// This is the shape the gemma4 cold sidecar installs for a sub-window
/// chat prompt, which is the common case.
#[test]
fn test_sub_window_snapshot_restores_pre_wrap_state() {
    const WINDOW: i32 = 1024;
    const BOUNDARY: i64 = 512;

    let mut natural = RotatingKVCache::new(WINDOW, None);
    let (prompt_keys, prompt_values) = ramp_kv(1, BOUNDARY);
    natural
        .update_and_fetch(&prompt_keys, &prompt_values)
        .unwrap();

    let snapshot = natural.snapshot().unwrap().unwrap();
    assert_eq!(snapshot.offset, BOUNDARY as i32);
    assert_eq!(snapshot.max_size, WINDOW);
    assert_eq!(snapshot.keep, 0);
    assert_eq!(
        snapshot.cached_tokens, BOUNDARY as i32,
        "a sub-window boundary carries min(offset, window) == offset rows"
    );
    assert!(
        snapshot.cached_tokens < WINDOW,
        "this test is only meaningful for a PRE-WRAP snapshot"
    );

    let mut restored = RotatingKVCache::new(WINDOW, None);
    restored.restore_snapshot(&snapshot).unwrap();

    assert_eq!(
        restored.state().unwrap(),
        natural.state().unwrap(),
        "restored logical state must match the natural prefill"
    );
    assert_eq!(restored.get_idx(), BOUNDARY as i32);
    assert_eq!(
        restored.get_idx(),
        restored.get_cached_token_count().unwrap(),
        "pre-wrap: the write index sits at the end of the cached run"
    );

    let (natural_tail, natural_tail_values) = natural.fetch_current_kv().unwrap();
    let (restored_tail, restored_tail_values) = restored.fetch_current_kv().unwrap();
    let expected_prompt: Vec<f32> = (1..=BOUNDARY).map(|token| token as f32).collect();
    assert_eq!(read_f32(&natural_tail), expected_prompt);
    assert_eq!(read_f32(&restored_tail), expected_prompt);
    assert_eq!(
        read_f32(&restored_tail_values),
        read_f32(&natural_tail_values)
    );

    // One decode step on each. The restored cache must grow its backing
    // store and write at the same slot the natural one does.
    let (next_keys, next_values) = ramp_kv(BOUNDARY + 1, 1);
    let natural_view = natural.update_and_fetch(&next_keys, &next_values).unwrap();
    let restored_view = restored.update_and_fetch(&next_keys, &next_values).unwrap();

    let expected_view: Vec<f32> = (1..=BOUNDARY + 1).map(|token| token as f32).collect();
    assert_eq!(read_f32(&natural_view[0]), expected_view);
    assert_eq!(read_f32(&restored_view[0]), expected_view);
    assert_eq!(
        read_f32(&restored_view[1]),
        read_f32(&natural_view[1]),
        "value view must match too"
    );

    assert_eq!(natural.state().unwrap(), restored.state().unwrap());
    assert_eq!(restored.get_offset(), BOUNDARY as i32 + 1);
    assert_eq!(restored.get_idx(), BOUNDARY as i32 + 1);
}

/// THE pre-wrap restore hazard.
///
/// `idx == cached_tokens < max_size` is a shape the cold-install path never
/// produced before sub-window boundaries became representable. A wrong
/// `idx` decodes correctly for hundreds of tokens and only then rotates at
/// the wrong offset, so a short end-to-end run cannot catch it. Drive a
/// restored-at-512 cache PAST the 1024 window and require, at every step:
///
///  * identical logical state to a cache that never stopped;
///  * an identical raw attention view (which after the wrap is the ROTATED
///    buffer, so the wrap slot itself is compared);
///  * a temporal window equal to an independent oracle — the last
///    `min(offset, window)` tokens — so both caches being wrong the same
///    way still fails.
///
/// The restored cache is driven through the SAME two stages the sidecar
/// install leads to, in order:
///
///  1. a MULTI-token append covering the rest of the prompt. This is the
///     only stage that reads the restored `idx` — `temporal_order` orders
///     the stored rows by it. The single-token path cannot stand in: its
///     `needs_grow` branch overwrites `idx` with `offset` before the first
///     write, which would mask a wrong restored index.
///  2. single-token decode across the window edge.
///
/// The reference cache reaches the same point by a genuinely different
/// history — one unbroken prompt prefill — so agreement is a real claim,
/// not a replay of the same calls.
#[test]
fn test_sub_window_restore_wraps_like_an_uninterrupted_cache() {
    const WINDOW: i64 = 1024;
    const BOUNDARY: i64 = 512;
    const PROMPT: i64 = 600;
    const TOTAL: i64 = 1100;

    // Reference: the whole prompt in one prefill, no restore anywhere.
    let mut natural = RotatingKVCache::new(WINDOW as i32, None);
    let (prompt_keys, prompt_values) = ramp_kv(1, PROMPT);
    let natural_prefill = natural
        .update_and_fetch(&prompt_keys, &prompt_values)
        .unwrap();

    // Under test: a sidecar-shaped restore at a sub-window boundary, then
    // the remaining prompt tokens as a continuation chunk.
    let mut source = RotatingKVCache::new(WINDOW as i32, None);
    let (cached_keys, cached_values) = ramp_kv(1, BOUNDARY);
    source
        .update_and_fetch(&cached_keys, &cached_values)
        .unwrap();
    let snapshot = source.snapshot().unwrap().unwrap();
    assert!(snapshot.cached_tokens < WINDOW as i32);

    let mut restored = RotatingKVCache::new(WINDOW as i32, None);
    restored.restore_snapshot(&snapshot).unwrap();

    let (rest_keys, rest_values) = ramp_kv(BOUNDARY + 1, PROMPT - BOUNDARY);
    let restored_prefill = restored.update_and_fetch(&rest_keys, &rest_values).unwrap();

    let expected_prompt: Vec<f32> = (1..=PROMPT).map(|token| token as f32).collect();
    assert_eq!(
        read_f32(&natural_prefill[0]),
        expected_prompt,
        "reference prefill view"
    );
    assert_eq!(
        read_f32(&restored_prefill[0]),
        expected_prompt,
        "continuation over a restored sub-window prefix must expose the WHOLE prompt"
    );
    assert_eq!(
        read_f32(&restored_prefill[1]),
        read_f32(&natural_prefill[1]),
        "continuation value view must match the reference"
    );
    assert_eq!(
        natural.state().unwrap(),
        restored.state().unwrap(),
        "restore + continuation must land on the reference state"
    );

    for token in (PROMPT + 1)..=TOTAL {
        let (keys, values) = ramp_kv(token, 1);
        let natural_view = natural.update_and_fetch(&keys, &values).unwrap();
        let restored_view = restored.update_and_fetch(&keys, &values).unwrap();

        assert_eq!(
            natural.state().unwrap(),
            restored.state().unwrap(),
            "logical state diverged at token {token}"
        );
        assert_eq!(
            read_f32(&restored_view[0]),
            read_f32(&natural_view[0]),
            "raw key view diverged at token {token}"
        );
        assert_eq!(
            read_f32(&restored_view[1]),
            read_f32(&natural_view[1]),
            "raw value view diverged at token {token}"
        );

        // Independent oracle, not a cross-check: at offset `token` the
        // window holds exactly the last min(token, WINDOW) tokens.
        let cached = token.min(WINDOW);
        let expected_keys: Vec<f32> = ((token - cached + 1)..=token)
            .map(|token| token as f32)
            .collect();
        let expected_values: Vec<f32> = expected_keys.iter().map(|key| key * 10.0).collect();
        let (restored_tail, restored_tail_values) = restored.fetch_current_kv().unwrap();
        assert_eq!(
            read_f32(&restored_tail),
            expected_keys,
            "temporal key window wrong at token {token}"
        );
        assert_eq!(
            read_f32(&restored_tail_values),
            expected_values,
            "temporal value window wrong at token {token}"
        );

        // The wrap itself: the WINDOW-th token still fills the last slot,
        // and only the next one rotates back to slot 0 (keep == 0).
        if token == WINDOW {
            assert_eq!(
                restored.get_idx(),
                WINDOW as i32,
                "cache must not rotate before it is full"
            );
        }
        if token == WINDOW + 1 {
            assert_eq!(
                restored.get_idx(),
                1,
                "first post-window token must land in slot 0"
            );
        }
    }

    assert_eq!(restored.get_offset(), TOTAL as i32);
    assert_eq!(natural.get_offset(), TOTAL as i32);
    assert_eq!(
        restored.get_idx(),
        (TOTAL - WINDOW) as i32,
        "write index must be exactly the post-wrap distance"
    );
    assert_eq!(restored.get_idx(), natural.get_idx());
    assert_eq!(restored.get_cached_token_count().unwrap(), WINDOW as i32);
}
