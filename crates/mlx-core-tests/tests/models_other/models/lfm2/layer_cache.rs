use mlx_core::models::lfm2::layer_cache::Lfm2LayerCache;

mod tests {
    use super::*;

    #[test]
    fn test_as_kv_cache_mut_attention() {
        let mut cache = Lfm2LayerCache::new_attention();
        assert!(cache.as_kv_cache_mut().is_some());
        assert!(cache.as_conv_cache_mut().is_none());
    }

    #[test]
    fn test_as_conv_cache_mut_conv() {
        let mut cache = Lfm2LayerCache::new_conv();
        assert!(cache.as_conv_cache_mut().is_some());
        assert!(cache.as_kv_cache_mut().is_none());
    }

    #[test]
    fn test_collect_arrays_empty() {
        let cache = Lfm2LayerCache::new_attention();
        let mut out = Vec::new();
        cache.collect_arrays(&mut out);
        assert!(out.is_empty());
    }
}
