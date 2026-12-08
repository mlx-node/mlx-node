mod tests {
    use std::path::{Path, PathBuf};

    use mlx_core::engine::tf_research::{
        TfMode, count_accept, keeps_existing, prompt_key, read_reference, reference_window,
    };

    #[test]
    fn prompt_key_is_length_prefixed_and_order_sensitive() {
        let a = prompt_key(&[1, 2, 3]);
        assert!(a.starts_with("3-"));
        assert_eq!(a, prompt_key(&[1, 2, 3]));
        assert_ne!(a, prompt_key(&[3, 2, 1]));
        assert_ne!(a, prompt_key(&[1, 2, 3, 4]));
    }

    #[test]
    fn reference_window_checks_anchor_and_bounds() {
        let reference = [10, 11, 12, 13, 14];
        assert_eq!(
            reference_window(&reference, 1, 11, 2).unwrap(),
            vec![11, 12, 13]
        );
        assert_eq!(reference_window(&reference, 4, 14, 0).unwrap(), vec![14]);
        assert!(reference_window(&reference, 1, 99, 2).is_err());
        assert!(reference_window(&reference, 5, 14, 0).is_err());
        assert!(reference_window(&reference, 3, 13, 2).is_err());
    }

    #[test]
    fn count_accept_separates_reference_and_live_prefixes() {
        // Drafts match the reference for 3 rows (row 3 is wrong); the
        // target leaves the reference at row 2, so the live prefix is 2 and
        // the boundary row flips.
        let drafts = [5, 6, 7, 80];
        let next = [5, 6, 7, 8, 9];
        let target = [5, 6, 70, 8, 9];
        assert_eq!(count_accept(&drafts, &target, &next), (3, 2, Some(2)));
        // Target tracks the reference: live == ref prefix, boundary agrees.
        assert_eq!(count_accept(&drafts, &next, &next), (3, 3, None));
        // Full agreement: every draft accepted, no flip.
        assert_eq!(count_accept(&[5, 6, 7, 8], &next, &next), (4, 4, None));
        // Draft wrong at row 0 but target still tracks the reference:
        // nothing accepted, no flip.
        let target = [5, 6, 7, 8, 9];
        assert_eq!(count_accept(&[50, 6, 7, 8], &target, &next), (0, 0, None));
        // Draft right for the reference but the target already left it at
        // row 0: a_ref counts, a_live does not, flip at 0.
        let target = [55, 6, 7, 8, 9];
        assert_eq!(count_accept(&drafts, &target, &next), (3, 0, Some(0)));
        // Zero-draft cycle: only the boundary row is judged.
        assert_eq!(count_accept(&[], &[9], &[9]), (0, 0, None));
        assert_eq!(count_accept(&[], &[8], &[9]), (0, 0, Some(0)));
    }

    #[test]
    fn cap_max_new_stops_at_the_reference() {
        let force = TfMode::Force {
            dir: PathBuf::new(),
            key: String::new(),
            reference: vec![1, 2, 3],
            cycles: Vec::new(),
        };
        assert_eq!(force.cap_max_new(10), 3);
        assert_eq!(force.cap_max_new(2), 2);
        assert_eq!(TfMode::Off.cap_max_new(10), 10);
        assert!(TfMode::Off.verify_ids(&[1], 1, 2).unwrap().is_none());
        assert_eq!(force.verify_ids(&[1], 1, 2).unwrap(), Some(vec![1, 2, 3]));
    }

    #[test]
    fn record_keeps_the_longer_reference() {
        assert!(keeps_existing(Some(5), 5));
        assert!(keeps_existing(Some(6), 5));
        assert!(!keeps_existing(Some(4), 5));
        assert!(!keeps_existing(None, 5));

        let dir = std::env::temp_dir().join(format!("mlx-tf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let record = |dir: &Path| TfMode::Record {
            dir: dir.to_path_buf(),
            key: "k".into(),
        };
        let path = dir.join("ref-k.json");
        record(&dir).finish(&[1, 2, 3], 3).unwrap();
        assert_eq!(read_reference(&path).unwrap(), vec![1, 2, 3]);
        record(&dir).finish(&[9, 9], 2).unwrap();
        assert_eq!(read_reference(&path).unwrap(), vec![1, 2, 3]);
        record(&dir).finish(&[4, 5, 6, 7], 4).unwrap();
        assert_eq!(read_reference(&path).unwrap(), vec![4, 5, 6, 7]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
