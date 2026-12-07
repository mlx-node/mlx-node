#[cfg(target_os = "macos")]
mod tests {
    use mlx_core::engine::pipeline_counter::*;

    /// W0: a pipeline made through `MetalState::get_pipeline` and one an MLX
    /// op makes are both counted and named, as serving; inside a loading
    /// scope they count as loading and leave no name.
    #[test]
    fn the_counter_sees_both_creation_sites() {
        if !mlx_core::test_support::in_own_process(
            "pipeline_counter::tests::the_counter_sees_both_creation_sites",
        ) {
            return;
        }
        let state = match mlx_paged_attn::metal::MetalState::get() {
            Ok(state) => state,
            Err(error) => {
                eprintln!("skipping the_counter_sees_both_creation_sites: {error}");
                return;
            }
        };
        assert!(install(), "the counter installs in tests");
        let before = read().expect("installed");
        let _ = metal::pipeline_counter::drain_serving();

        let kernel = "residency_kick";
        state.get_pipeline(kernel).expect("paged pipeline");
        let after_paged = read().expect("installed");
        assert_eq!(
            after_paged.created_serving - before.created_serving,
            1,
            "one paged pipeline"
        );
        let names = metal::pipeline_counter::drain_serving();
        assert_eq!(
            names.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(),
            vec![kernel]
        );

        let a = mlx_core::array::MxArray::from_float32(&[1.0, 2.0, 3.0], &[3]).expect("a");
        let b = mlx_core::array::MxArray::from_float32(&[4.0, 5.0, 6.0], &[3]).expect("b");
        let sum = a.add(&b).expect("add");
        sum.eval();
        let after_mlx = read().expect("installed");
        let mlx_created = after_mlx.created_serving - after_paged.created_serving;
        assert!(mlx_created >= 1, "the MLX op made a pipeline");
        let names = metal::pipeline_counter::drain_serving();
        assert_eq!(names.len() as u32, mlx_created, "one name each: {names:?}");
        assert!(
            names.iter().all(|c| !c.name.is_empty() && c.ms >= 0.0),
            "{names:?}"
        );
        assert!(after_mlx.serving_ms > before.serving_ms);

        {
            let _loading = loading_scope().expect("installed");
            let function = state
                .library
                .get_function("residency_kick", None)
                .expect("residency_kick function");
            state
                .device
                .new_compute_pipeline_state_with_function(&function)
                .expect("loading pipeline");
        }
        let after_loading = read().expect("installed");
        assert_eq!(
            after_loading.created_loading - after_mlx.created_loading,
            1,
            "a creation in a loading scope counts as loading"
        );
        assert_eq!(after_loading.created_serving, after_mlx.created_serving);
        assert!(metal::pipeline_counter::drain_serving().is_empty());
    }
}
