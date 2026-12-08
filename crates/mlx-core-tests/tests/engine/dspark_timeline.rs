mod tests {
    use mlx_core::engine::dspark_timeline::{
        ROW_BUFFER, claim_lane, end_lane, lane_cycle_start, test_hooks,
    };

    /// A lane that no DFlash2 reservation claimed keeps no row buffer: other
    /// families' lanes may end without their lane end. A claimed lane
    /// reserves its rows; an ended lane leaves no timeline.
    #[test]
    fn an_unclaimed_lane_holds_no_row_buffer() {
        let seq = 9_001;
        let path = std::env::temp_dir().join(format!("lane_buffer_{}.tsv", std::process::id()));
        test_hooks::enable(path.clone());
        lane_cycle_start(seq, 10);
        let unclaimed = test_hooks::lane_row_capacity(seq);
        claim_lane(seq);
        let claimed = test_hooks::lane_row_capacity(seq);
        end_lane(seq);
        let ended = test_hooks::lane_row_capacity(seq);
        test_hooks::disable();
        let _ = std::fs::remove_file(&path);
        assert_eq!(unclaimed, Some(0), "an unclaimed lane holds no row buffer");
        assert!(
            claimed.is_some_and(|rows| rows >= ROW_BUFFER),
            "a claimed lane reserves its rows: {claimed:?}"
        );
        assert_eq!(ended, None, "an ended lane leaves no timeline");
    }
}
