mod tests {
    use mlx_core::array::MxArray;
    use mlx_core::engine::backend::{DeviceSparseRows, DsparkProposal};

    fn host_proposal(draft_ids: Vec<i32>) -> DsparkProposal {
        DsparkProposal {
            draft_ids,
            device_draft_ids: None,
            device_draft_sparse: None,
            draft_dists: Vec::new(),
            draft_sparse_dists: Vec::new(),
            keep_probabilities: None,
        }
    }

    #[test]
    fn device_proposal_reports_len_without_materializing() {
        let mut proposal = host_proposal(Vec::new());
        proposal.device_draft_ids =
            Some(MxArray::from_int32(&[10, 11, 12], &[3]).expect("device ids"));
        assert_eq!(proposal.draft_len().unwrap(), 3);
        assert!(proposal.draft_ids.is_empty());
    }

    #[test]
    fn materialize_backfills_host_ids_once() {
        let mut proposal = host_proposal(Vec::new());
        proposal.device_draft_ids =
            Some(MxArray::from_int32(&[10, 11, 12], &[3]).expect("device ids"));
        proposal.materialize_draft_ids().unwrap();
        assert_eq!(proposal.draft_ids, vec![10, 11, 12]);
        assert!(proposal.device_draft_ids.is_none());
        // Second call is a no-op on the host-resident proposal.
        proposal.materialize_draft_ids().unwrap();
        assert_eq!(proposal.draft_len().unwrap(), 3);
    }

    #[test]
    fn truncate_slices_device_and_host_variants() {
        let mut device = host_proposal(Vec::new());
        device.device_draft_ids =
            Some(MxArray::from_int32(&[10, 11, 12], &[3]).expect("device ids"));
        device.truncate(2);
        assert_eq!(device.draft_len().unwrap(), 2);
        device.materialize_draft_ids().unwrap();
        assert_eq!(device.draft_ids, vec![10, 11]);

        let mut host = host_proposal(vec![1, 2, 3]);
        host.truncate(2);
        assert_eq!(host.draft_ids, vec![1, 2]);
    }

    #[test]
    fn draft_len_rejects_non_vector_device_path() {
        let mut proposal = host_proposal(Vec::new());
        proposal.device_draft_ids =
            Some(MxArray::from_int32(&[1, 2, 3, 4], &[2, 2]).expect("device ids"));
        assert!(proposal.draft_len().is_err());
    }

    #[test]
    fn materialize_draft_ids_only_preserves_device_draft_sparse_and_rejects_negative() {
        let sparse_ids = MxArray::from_int32(&[10, 11, 12, 13], &[2, 2]).expect("sparse ids");
        let sparse_probs =
            MxArray::from_float32(&[0.7, 0.3, 0.6, 0.4], &[2, 2]).expect("sparse probs");
        let sparse_ids_ptr = sparse_ids.as_raw_ptr();
        let sparse_probs_ptr = sparse_probs.as_raw_ptr();

        let mut proposal = host_proposal(Vec::new());
        proposal.device_draft_ids = Some(MxArray::from_int32(&[10, 12], &[2]).expect("device ids"));
        proposal.device_draft_sparse = Some(DeviceSparseRows {
            ids: sparse_ids,
            probs: sparse_probs,
            vocab_size: 32,
        });

        proposal.materialize_draft_ids_only().unwrap();
        assert_eq!(proposal.draft_ids, vec![10, 12]);
        assert!(proposal.device_draft_ids.is_none());
        assert!(
            proposal.draft_sparse_dists.is_empty(),
            "materialize_draft_ids_only must not bounce device_draft_sparse to host"
        );
        let kept_sparse = proposal
            .device_draft_sparse
            .as_ref()
            .expect("device_draft_sparse must remain intact on device");
        assert_eq!(kept_sparse.ids.as_raw_ptr(), sparse_ids_ptr);
        assert_eq!(kept_sparse.probs.as_raw_ptr(), sparse_probs_ptr);

        // Idempotent no-op when called again.
        proposal.materialize_draft_ids_only().unwrap();
        assert_eq!(proposal.draft_ids, vec![10, 12]);
        assert!(proposal.device_draft_sparse.is_some());

        // Rejects negative device draft IDs.
        let mut bad = host_proposal(Vec::new());
        bad.device_draft_ids = Some(MxArray::from_int32(&[10, -1], &[2]).expect("bad device ids"));
        assert!(bad.materialize_draft_ids_only().is_err());
    }
}
