mod tests {
    use mlx_core::engine::load_progress::*;

    /// Two loads keep their own counts; a guard's drop removes only its
    /// own entry.
    #[test]
    fn loads_report_by_path_until_they_end() {
        let first = begin("/models/progress-a");
        let second = begin("/models/progress-b");
        assert_eq!(
            load_progress("/models/progress-a".into()).unwrap().phase,
            "weights"
        );
        first.cell().begin_kernels(5);
        first.cell().step_done();
        second.cell().begin_kernels(9);
        let a = load_progress("/models/progress-a".into()).unwrap();
        let b = load_progress("/models/progress-b".into()).unwrap();
        assert_eq!((a.phase.as_str(), a.steps, a.steps_done), ("kernels", 5, 1));
        assert_eq!((b.phase.as_str(), b.steps, b.steps_done), ("kernels", 9, 0));
        let again = begin("/models/progress-a");
        drop(first);
        assert_eq!(
            load_progress("/models/progress-a".into()).unwrap().phase,
            "weights"
        );
        drop(again);
        drop(second);
        assert_eq!(load_progress("/models/progress-a".into()), None);
        assert_eq!(load_progress("/models/progress-b".into()), None);
    }
}
