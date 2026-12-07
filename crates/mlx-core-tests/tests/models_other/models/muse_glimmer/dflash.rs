mod tests {
    use mlx_core::engine::dspark_turn::parallel_query_ids;

    #[test]
    fn block_sixteen_has_one_anchor_and_sixteen_sampled_mask_rows() {
        let ids = parallel_query_ids(7, 201_818, 16);
        assert_eq!(ids.len(), 17);
        assert_eq!(ids[0], 7);
        assert!(ids[1..].iter().all(|&id| id == 201_818));
    }
}
