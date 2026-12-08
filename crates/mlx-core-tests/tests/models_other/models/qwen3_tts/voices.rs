use mlx_core::models::qwen3_tts::voices::*;

mod tests {
    use super::*;

    fn key(n: u8) -> VoiceKey {
        [n; 32]
    }
    fn store(ids: usize, entries: usize, bytes: u64) -> VoiceStore<u32> {
        VoiceStore::new(Limits {
            ids,
            entries,
            bytes,
        })
    }

    #[test]
    fn qwen3_tts_voice_store_miss_then_hit_shares_one_condition() {
        let mut s = store(8, 256, 100);
        assert!(s.reuse(key(1)).is_none());
        let first = s.insert(key(1), 11, 10);
        let second = s.reuse(key(1)).unwrap();
        assert_ne!(first, second);
        assert_eq!(s.get(&first), Some(&11));
        assert_eq!(s.get(&second), Some(&11));
        assert!(s.reuse(key(2)).is_none());
        assert_eq!(s.usage(), (1, 1, 10, 2));
    }

    #[test]
    fn qwen3_tts_voice_store_release_drops_id_and_keeps_cached_condition() {
        let mut s = store(8, 256, 100);
        let first = s.insert(key(1), 11, 10);
        s.release(&first);
        s.release(&first);
        assert_eq!(s.get(&first), None);
        assert_eq!(s.ids().count(), 0);
        assert_eq!(s.usage(), (1, 1, 10, 0));
        let again = s.reuse(key(1)).unwrap();
        assert_eq!(s.get(&again), Some(&11));
        assert_eq!(s.usage(), (1, 1, 10, 1));
    }

    #[test]
    fn qwen3_tts_voice_store_evicts_least_recently_used_by_entries() {
        let mut s = store(8, 2, 100);
        let a = s.insert(key(1), 1, 10);
        let b = s.insert(key(2), 2, 10);
        s.release(&a);
        s.release(&b);
        let a = s.reuse(key(1)).unwrap();
        s.release(&a);
        let c = s.insert(key(3), 3, 10);
        s.release(&c);
        assert!(s.reuse(key(2)).is_none());
        assert_eq!(s.usage(), (2, 2, 20, 0));
        assert!(s.reuse(key(1)).is_some());
        assert!(s.reuse(key(3)).is_some());
    }

    #[test]
    fn qwen3_tts_voice_store_evicts_least_recently_used_by_bytes() {
        let mut s = store(8, 256, 10);
        for n in 1..=3 {
            let id = s.insert(key(n), n as u32, 4);
            s.release(&id);
        }
        assert_eq!(s.usage(), (2, 2, 8, 0));
        assert!(s.reuse(key(1)).is_none());
        assert!(s.reuse(key(2)).is_some());
        assert!(s.reuse(key(3)).is_some());
    }

    #[test]
    fn qwen3_tts_voice_store_live_id_outlives_cache_eviction_and_is_reused() {
        let mut s = store(8, 1, 100);
        let a = s.insert(key(1), 1, 10);
        let b = s.insert(key(2), 2, 10);
        assert_eq!(s.get(&a), Some(&1));
        assert_eq!(s.usage(), (2, 1, 10, 2));
        s.release(&b);
        let again = s.reuse(key(1)).unwrap();
        assert_eq!(s.get(&again), Some(&1));
        assert!(s.reuse(key(2)).is_none());
        assert_eq!(s.usage(), (1, 1, 10, 2));
        s.release(&a);
        s.release(&again);
        assert_eq!(s.usage(), (1, 1, 10, 0));
    }

    #[test]
    fn qwen3_tts_voice_store_bounds_ids_fifo_without_dropping_cache() {
        let mut s = store(2, 256, 100);
        let a = s.insert(key(1), 1, 10);
        let b = s.insert(key(2), 2, 10);
        let c = s.insert(key(3), 3, 10);
        assert_eq!(s.get(&a), None);
        assert_eq!(s.get(&b), Some(&2));
        assert_eq!(s.get(&c), Some(&3));
        assert_eq!(s.usage(), (3, 3, 30, 2));
        assert!(s.reuse(key(1)).is_some());
        assert_eq!(s.get(&b), None);
    }

    #[test]
    fn qwen3_tts_voice_store_never_caches_an_oversized_condition() {
        let mut s = store(8, 256, 10);
        let small = s.insert(key(1), 1, 4);
        s.release(&small);
        let big = s.insert(key(2), 2, 11);
        assert_eq!(s.get(&big), Some(&2));
        assert_eq!(s.usage(), (2, 1, 4, 1));
        s.release(&big);
        assert!(s.reuse(key(2)).is_none());
        assert!(s.reuse(key(1)).is_some());
    }
}
