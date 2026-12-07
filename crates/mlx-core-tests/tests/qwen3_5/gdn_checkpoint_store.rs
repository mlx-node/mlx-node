pub(crate) use mlx_core::models::qwen3_5::gdn_checkpoint_store::*;

#[allow(unused_imports)]
pub(crate) use std::collections::VecDeque;

mod tests {
    use super::*;

    #[test]
    fn replay_commit_is_transactional() {
        let mut active = Some(vec![1, 2]);
        let failed: Result<(), &'static str> =
            replay_gdn_cache_and_commit(&mut active, vec![10], |staged| {
                staged.push(11);
                Err("replay failed")
            });
        assert_eq!(failed, Err("replay failed"));
        assert_eq!(active, Some(vec![1, 2]));

        replay_gdn_cache_and_commit(&mut active, vec![20], |staged| {
            staged.push(21);
            Ok::<_, &'static str>(())
        })
        .unwrap();
        assert_eq!(active, Some(vec![20, 21]));
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Lineage {
        name: &'static str,
        owner: &'static str,
        prefix_len: u32,
        block_size: u32,
        final_block_hash: u64,
        tokens: Vec<u32>,
        hashes: Vec<u64>,
    }

    impl GdnCheckpointLineage for Lineage {
        fn owner_id(&self) -> &str {
            self.owner
        }

        fn prefix_len(&self) -> u32 {
            self.prefix_len
        }

        fn block_size(&self) -> u32 {
            self.block_size
        }

        fn final_block_hash(&self) -> u64 {
            self.final_block_hash
        }

        fn tokens(&self) -> &[u32] {
            &self.tokens
        }

        fn block_hashes(&self) -> &[u64] {
            &self.hashes
        }
    }

    fn lineage(name: &'static str, owner: &'static str, hashes: &[u64]) -> Lineage {
        Lineage {
            name,
            owner,
            prefix_len: hashes.len() as u32,
            block_size: 16,
            final_block_hash: hashes.last().copied().unwrap_or_default(),
            tokens: (0..hashes.len() as u32).collect(),
            hashes: hashes.to_vec(),
        }
    }

    /// Both caps `prune_gdn_checkpoints` can be handed: a named root's store
    /// holds siblings past one owner's cap.
    #[test]
    fn retention_caps_bound_the_store_by_the_root() {
        let per_owner = GDN_PREFIX_CHECKPOINTS_PER_OWNER;
        assert_eq!(
            gdn_retention_caps(false),
            GdnRetentionCaps {
                limit: per_owner,
                per_owner
            }
        );
        assert_eq!(
            gdn_retention_caps(true),
            GdnRetentionCaps {
                limit: GDN_PREFIX_CHECKPOINT_LIMIT,
                per_owner
            }
        );
    }

    /// One checkpoint at `prefix_len` on `tokens`, hashed the way the paged
    /// allocator hashes it, so `find_longest_valid_gdn_checkpoint_index` can be
    /// driven against the same token stream.
    fn owner_checkpoint(name: &'static str, tokens: &[u32], prefix_len: u32) -> Lineage {
        const BLOCK: u32 = 16;
        let extra_keys = vec![Vec::new(); tokens.len().div_ceil(BLOCK as usize)];
        let hashes = compute_paged_prefix_block_hashes(tokens, prefix_len, BLOCK, &extra_keys, 0)
            .expect("a block-aligned prefix must hash");
        Lineage {
            name,
            owner: "",
            prefix_len,
            block_size: BLOCK,
            final_block_hash: hashes.last().copied().unwrap_or_default(),
            tokens: tokens[..prefix_len as usize].to_vec(),
            hashes,
        }
    }

    /// Several conversations multiplexed over one model all publish under the
    /// same implicit owner id `""`, one rung per turn, so the cap decides
    /// whether the FIRST conversation's own entry is still there when its next
    /// turn asks: the third conversation evicts it (see
    /// `GDN_PREFIX_CHECKPOINTS_PER_OWNER`).
    #[test]
    fn an_owner_keeps_two_sibling_lineages() {
        const BLOCK: u32 = 16;
        const NAMES: [&str; 3] = ["conv-a", "conv-b", "conv-c"];
        let conversations: Vec<Vec<u32>> = (0..3u32)
            .map(|conv| (0..2 * BLOCK).map(|index| conv * 1000 + index).collect())
            .collect();
        let caps = gdn_retention_caps(false);
        let mut store: VecDeque<Lineage> = VecDeque::new();
        for (index, tokens) in conversations.iter().enumerate() {
            store.push_back(owner_checkpoint(NAMES[index], tokens, BLOCK));
            prune_gdn_checkpoints(&mut store, caps, "");
        }
        let extra_keys = vec![Vec::new(); 2];
        let hit = find_longest_valid_gdn_checkpoint_index(
            &store,
            "",
            &conversations[0],
            BLOCK,
            BLOCK,
            &extra_keys,
            0,
            |_| true,
        );
        assert_eq!((store.len(), hit), (GDN_PREFIX_CHECKPOINTS_PER_OWNER, None));
    }

    /// One monotone conversation publishes three rungs under one owner; the
    /// store keeps the deepest two, dropping the first ancestor in publish
    /// order, so a warm turn whose paged hit lands at 32 restores from 32.
    #[test]
    fn a_lineage_keeps_its_deepest_rungs() {
        const BLOCK: u32 = 16;
        let tokens: Vec<u32> = (0..4 * BLOCK).collect();
        let extra_keys = vec![Vec::new(); 4];
        let mut store: VecDeque<Lineage> = VecDeque::new();
        for rung in [BLOCK, 2 * BLOCK, 3 * BLOCK] {
            store.push_back(owner_checkpoint("conv", &tokens, rung));
            prune_gdn_checkpoints(&mut store, gdn_retention_caps(false), "");
        }
        let retained: Vec<u32> = store.iter().map(|entry| entry.prefix_len).collect();
        let hit = find_longest_valid_gdn_checkpoint_index(
            &store,
            "",
            &tokens,
            2 * BLOCK,
            BLOCK,
            &extra_keys,
            0,
            |_| true,
        )
        .map(|index| store[index].prefix_len);
        assert_eq!(
            (retained, hit),
            (vec![2 * BLOCK, 3 * BLOCK], Some(2 * BLOCK))
        );
    }

    #[test]
    fn root_and_four_active_child_owners_fit_without_eviction() {
        let mut checkpoints = VecDeque::from([lineage("parent", "root", &[1, 2])]);
        for branch in 0..4u64 {
            let owner = match branch {
                0 => "child-0",
                1 => "child-1",
                2 => "child-2",
                _ => "child-3",
            };
            checkpoints.push_back(lineage("child", owner, &[10 + branch]));
        }

        prune_gdn_checkpoints(&mut checkpoints, gdn_retention_caps(true), "root");

        assert_eq!(checkpoints.len(), 5);
        assert!(
            checkpoints
                .iter()
                .any(|checkpoint| checkpoint.name == "parent")
        );
    }

    #[test]
    fn sixth_owner_evicts_oldest_child_but_preserves_root() {
        let mut checkpoints = VecDeque::from([lineage("parent", "root", &[1, 2])]);
        for branch in 0..5u64 {
            let owner = match branch {
                0 => "child-0",
                1 => "child-1",
                2 => "child-2",
                3 => "child-3",
                _ => "child-4",
            };
            checkpoints.push_back(lineage("child", owner, &[100 + branch]));
        }

        prune_gdn_checkpoints(&mut checkpoints, gdn_retention_caps(true), "root");

        assert_eq!(checkpoints.len(), 5);
        assert!(
            checkpoints
                .iter()
                .any(|checkpoint| checkpoint.name == "parent")
        );
        assert!(
            !checkpoints
                .iter()
                .any(|checkpoint| checkpoint.owner == "child-0")
        );
    }

    #[test]
    fn rotating_root_evicts_old_root_and_preserves_new_root_with_four_children() {
        let mut checkpoints = VecDeque::from([lineage("old-root", "root-0", &[1])]);
        checkpoints.push_back(lineage("new-root", "root-1", &[2]));
        for (name, owner, hash) in [
            ("child-0", "child-0", 10),
            ("child-1", "child-1", 11),
            ("child-2", "child-2", 12),
            ("child-3", "child-3", 13),
        ] {
            checkpoints.push_back(lineage(name, owner, &[hash]));
            prune_gdn_checkpoints(&mut checkpoints, gdn_retention_caps(true), "root-1");
        }

        assert_eq!(checkpoints.len(), GDN_PREFIX_CHECKPOINT_LIMIT);
        assert!(
            !checkpoints
                .iter()
                .any(|checkpoint| checkpoint.owner == "root-0")
        );
        assert!(
            checkpoints
                .iter()
                .any(|checkpoint| checkpoint.owner == "root-1")
        );
    }

    #[test]
    fn equal_tokens_with_different_hash_chains_are_not_same_lineage() {
        let tokens = vec![1, 2];
        let mut checkpoints = VecDeque::from([
            Lineage {
                name: "salt-a",
                owner: "root",
                prefix_len: 2,
                block_size: 16,
                final_block_hash: 12,
                tokens: tokens.clone(),
                hashes: vec![11, 12],
            },
            Lineage {
                name: "salt-b",
                owner: "root",
                prefix_len: 2,
                block_size: 16,
                final_block_hash: 22,
                tokens,
                hashes: vec![21, 22],
            },
        ]);

        prune_gdn_checkpoints(
            &mut checkpoints,
            GdnRetentionCaps {
                limit: 1,
                per_owner: 2,
            },
            "root",
        );

        assert_eq!(checkpoints.len(), 1);
        assert_eq!(checkpoints.front().unwrap().name, "salt-b");
    }

    #[test]
    fn owner_cap_prefers_replacing_an_exact_ancestor() {
        let mut checkpoints = VecDeque::from([
            lineage("ancestor", "child", &[1]),
            lineage("other-branch", "child", &[9]),
            lineage("head", "child", &[1, 2]),
        ]);

        prune_gdn_checkpoints(&mut checkpoints, gdn_retention_caps(true), "root");

        assert_eq!(checkpoints.len(), 2);
        assert!(
            !checkpoints
                .iter()
                .any(|checkpoint| checkpoint.name == "ancestor")
        );
        assert!(
            checkpoints
                .iter()
                .any(|checkpoint| checkpoint.name == "other-branch")
        );
        assert!(
            checkpoints
                .iter()
                .any(|checkpoint| checkpoint.name == "head")
        );
    }

    #[test]
    fn lineage_ancestry_rejects_different_block_sizes_and_owners() {
        let ancestor = lineage("ancestor", "root", &[1]);
        let mut other_block_size = lineage("descendant", "root", &[1, 2]);
        other_block_size.block_size = 32;
        assert!(!is_strict_ancestor(&ancestor, &other_block_size));

        let other_owner = lineage("descendant", "child", &[1, 2]);
        assert!(is_strict_ancestor(&ancestor, &other_owner));
        assert!(!is_same_owner_ancestor(&ancestor, &other_owner));
    }

    #[test]
    fn block_hash_chain_commits_salt_and_extra_keys() {
        let tokens: Vec<u32> = (1..=8).collect();
        let keys = vec![vec![11], vec![22]];
        let unsalted = compute_paged_prefix_block_hashes(&tokens, 8, 4, &keys, 0).unwrap();
        let salted = compute_paged_prefix_block_hashes(&tokens, 8, 4, &keys, 99).unwrap();
        let different_keys =
            compute_paged_prefix_block_hashes(&tokens, 8, 4, &[vec![12], vec![22]], 0).unwrap();

        assert_ne!(unsalted, salted);
        assert_ne!(unsalted, different_keys);
    }

    fn paged_lineage(
        name: &'static str,
        owner: &'static str,
        tokens: &[u32],
        prefix_len: u32,
        block_size: u32,
        keys: &[Vec<u64>],
        salt: u64,
    ) -> Lineage {
        let hashes =
            compute_paged_prefix_block_hashes(tokens, prefix_len, block_size, keys, salt).unwrap();
        Lineage {
            name,
            owner,
            prefix_len,
            block_size,
            final_block_hash: *hashes.last().unwrap(),
            tokens: tokens[..prefix_len as usize].to_vec(),
            hashes,
        }
    }

    #[test]
    fn lookup_prefers_exact_then_longest_same_owner_ancestor() {
        let tokens: Vec<u32> = (1..=12).collect();
        let keys = vec![vec![11], vec![22], vec![33]];
        let mut checkpoints = VecDeque::from([
            paged_lineage("four", "root", &tokens, 4, 4, &keys, 7),
            paged_lineage("eight", "root", &tokens, 8, 4, &keys, 7),
            paged_lineage("other-owner", "child", &tokens, 12, 4, &keys, 7),
            paged_lineage("twelve", "root", &tokens, 12, 4, &keys, 7),
        ]);

        let exact = find_longest_valid_gdn_checkpoint_index(
            &checkpoints,
            "root",
            &tokens,
            12,
            4,
            &keys,
            7,
            |_| true,
        )
        .unwrap();
        assert_eq!(checkpoints[exact].name, "twelve");

        checkpoints.remove(exact);
        let ancestor = find_longest_valid_gdn_checkpoint_index(
            &checkpoints,
            "root",
            &tokens,
            12,
            4,
            &keys,
            7,
            |_| true,
        )
        .unwrap();
        assert_eq!(checkpoints[ancestor].name, "eight");

        checkpoints.remove(ancestor);
        checkpoints.push_back(paged_lineage(
            "descendant",
            "root",
            &tokens,
            12,
            4,
            &keys,
            7,
        ));
        let backed_up = find_longest_valid_gdn_checkpoint_index(
            &checkpoints,
            "root",
            &tokens,
            8,
            4,
            &keys,
            7,
            |_| true,
        )
        .unwrap();
        assert_eq!(checkpoints[backed_up].name, "four");
    }

    #[test]
    fn lookup_rejects_token_salt_extra_key_and_cache_readiness_mismatches() {
        let tokens: Vec<u32> = (1..=8).collect();
        let keys = vec![vec![11], vec![22]];
        let checkpoint = paged_lineage("candidate", "root", &tokens, 8, 4, &keys, 7);
        let checkpoints = VecDeque::from([checkpoint]);

        let mut divergent_tokens = tokens.clone();
        divergent_tokens[6] = 99;
        assert!(
            find_longest_valid_gdn_checkpoint_index(
                &checkpoints,
                "root",
                &divergent_tokens,
                8,
                4,
                &keys,
                7,
                |_| true,
            )
            .is_none()
        );
        assert!(
            find_longest_valid_gdn_checkpoint_index(
                &checkpoints,
                "root",
                &tokens,
                8,
                4,
                &keys,
                8,
                |_| true,
            )
            .is_none()
        );
        assert!(
            find_longest_valid_gdn_checkpoint_index(
                &checkpoints,
                "root",
                &tokens,
                8,
                4,
                &[vec![11], vec![23]],
                7,
                |_| true,
            )
            .is_none()
        );
        assert!(
            find_longest_valid_gdn_checkpoint_index(
                &checkpoints,
                "root",
                &tokens,
                8,
                4,
                &keys,
                7,
                |_| false,
            )
            .is_none()
        );
    }
}
