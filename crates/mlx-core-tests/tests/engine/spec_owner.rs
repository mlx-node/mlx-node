mod tests {
    use mlx_core::engine::spec_owner::SpecOwner;

    #[test]
    fn claim_refuses_a_cache_with_no_active_request() {
        let err = SpecOwner::claim(None, "ctx").expect_err("no active request must refuse");
        assert!(err.contains("no active request"), "{err}");
        assert_eq!(
            SpecOwner::claim(Some(7), "ctx").expect("claimed").seq_id(),
            7
        );
    }

    #[test]
    fn accepts_only_the_claimed_sequence() {
        let owner = SpecOwner::claim(Some(7), "ctx").expect("claimed");
        owner
            .accepts(7, "ctx")
            .expect("the owner's own id is accepted");
        let err = owner
            .accepts(8, "ctx")
            .expect_err("another sequence must be refused");
        assert!(err.contains("not this turn's owner"), "{err}");
    }

    /// The cache-side half of I6: a cache that has moved on to another
    /// request — or released the one it had — is refused, never written
    /// through. Both resolve paths apply exactly this predicate.
    #[test]
    fn matches_refuses_a_cache_that_moved_on() {
        let owner = SpecOwner::claim(Some(7), "ctx").expect("claimed");
        owner
            .matches(Some(7), "ctx")
            .expect("the owner's own cache is accepted");
        for moved in [None, Some(8)] {
            let err = owner
                .matches(moved, "ctx")
                .expect_err("a cache that moved on must be refused");
            assert!(
                err.contains("no longer the paged cache's active request"),
                "{err}"
            );
        }
    }

    #[test]
    fn resolve_refuses_an_empty_slot() {
        let owner = SpecOwner::claim(Some(7), "ctx").expect("claimed");
        let mut slot = None;
        let err = owner
            .resolve(&mut slot, "ctx")
            .err()
            .expect("a vacated slot must refuse");
        assert!(err.contains("paged cache is gone"), "{err}");
        let err = owner
            .resolve_ref(&slot, "ctx")
            .err()
            .expect("a vacated slot must refuse the read path too");
        assert!(err.contains("paged cache is gone"), "{err}");
    }
}
