mod tests {
    use mlx_core::engine::latency::*;

    /// Splash `FineLatencyHistogram`: a latency reads as its millisecond
    /// rounded up, never above the maximum; past the buckets it reads as
    /// the maximum.
    /// Mutation H1: the bucket is the millisecond rounded down → red (p50
    /// 450.0).
    #[test]
    fn fine_latency_quantiles_match_splash() {
        let histogram = FineLatencyHistogram::new();
        for nanos in [300_000_000, 450_000_001, 520_400_000] {
            histogram.add(nanos);
        }
        let stats = histogram.snapshot();
        assert_eq!(stats.samples, 3);
        assert_eq!(stats.p50_ms, 451.0);
        assert_eq!(stats.max_ms, 520.4);
        assert!((stats.total_ms - 1270.400001).abs() < 1e-9);
        histogram.add(5_000_000_000);
        histogram.add(5_000_000_000);
        let stats = histogram.snapshot();
        assert_eq!(stats.samples, 5);
        assert_eq!(stats.max_ms, 5000.0);
        assert_eq!(stats.p99_ms, 5000.0);
    }
}
