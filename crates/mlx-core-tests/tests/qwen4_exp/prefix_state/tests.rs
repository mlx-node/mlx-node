use mlx_core::array::MxArray;
use mlx_core::models::qwen4_exp::decoder::GroupLimit;
use mlx_core::models::qwen4_exp::prefix_state::*;
use std::collections::HashSet;

/// A text turn with no lineage, chain, keys or uses, at its first point.
fn turn(prompt_len: usize, ends: Vec<usize>, points: Vec<Point>) -> Turn {
    Turn {
        salt: 0,
        prompt_len,
        publish: true,
        is_media: false,
        resume: 0,
        last_end: 0,
        ends,
        lineage: Vec::new(),
        chain: Vec::new(),
        keys: Vec::new(),
        points,
        dynamic_points: HashSet::new(),
        cursor: 0,
        reached_replay: false,
        canonical: true,
        uses: Vec::new(),
        checkpoint: None,
        replay: None,
        single_pass_ckpt: false,
    }
}

fn rows(points: &[Point]) -> Vec<(usize, bool)> {
    points
        .iter()
        .map(|point| (point.row, point.checkpoint))
        .collect()
}

const OPEN: [u32; 2] = [9, 8];

fn grid(window: usize) -> impl Fn(usize) -> usize {
    move |_| window
}

/// Pass ends follow the prompt: the plain grid without an opening; with
/// openings at rows 40, 70 and 200 on a 64-row window the grid restarts
/// at each block row before them; two openings in one block are one
/// end; an opening in the first block is none; a window the scratch
/// halves past a row halves the passes there.
/// Mutation: the grid is not restarted at a boundary → red.
#[test]
fn pass_ends_follow_the_prompt() {
    let mut tokens = vec![1u32; 300];
    assert_eq!(boundaries(&tokens, &OPEN), Vec::<usize>::new());
    assert_eq!(
        pass_ends(300, &[], grid(64)),
        [64, 128, 192, 256, 300],
        "no opening: the plain grid"
    );
    for at in [40, 70, 200] {
        tokens[at..at + 2].copy_from_slice(&OPEN);
    }
    let cuts = boundaries(&tokens, &OPEN);
    assert_eq!(cuts, [32, 64, 192]);
    assert_eq!(
        pass_ends(300, &cuts, grid(64)),
        [32, 64, 128, 192, 256, 300]
    );
    assert_eq!(
        pass_ends(300, &[160], grid(64)),
        [64, 128, 160, 224, 288, 300],
        "the grid restarts at a boundary"
    );
    tokens[50..52].copy_from_slice(&OPEN);
    assert_eq!(
        boundaries(&tokens, &OPEN),
        [32, 64, 192],
        "openings at 40 and 50 share one block"
    );
    tokens[5..7].copy_from_slice(&OPEN);
    assert_eq!(
        boundaries(&tokens, &OPEN),
        [32, 64, 192],
        "an opening in the first block cuts nothing"
    );
    tokens[71] = 1;
    assert_eq!(
        boundaries(&tokens, &OPEN),
        [32, 192],
        "the role token is part of the opening"
    );
    let halved = |row: usize| if row >= 128 { 16 } else { 64 };
    assert_eq!(
        pass_ends(200, &[192], halved),
        [64, 128, 144, 160, 176, 192, 200]
    );
    assert!(pass_ends(0, &[], grid(64)).is_empty());
}

/// The replay point is the block row before the last opening; without an
/// opening it is the last block-aligned end before the last token.
#[test]
fn the_replay_point_is_the_block_before_the_generation_prompt() {
    let ends = pass_ends(1030, &[], grid(1024));
    assert_eq!(replay_row(&[], &ends, 1030), 1024);
    assert_eq!(replay_row(&[], &ends, 1024), 0);
    let mut tokens = vec![1u32; 1030];
    tokens[1026..1028].copy_from_slice(&OPEN);
    let cuts = boundaries(&tokens, &OPEN);
    assert_eq!(cuts, [1024]);
    let ends = pass_ends(1030, &cuts, grid(1024));
    assert_eq!(replay_row(&cuts, &ends, 1030), 1024);
    tokens[1026] = 1;
    tokens[700..702].copy_from_slice(&OPEN);
    let cuts = boundaries(&tokens, &OPEN);
    let ends = pass_ends(1030, &cuts, grid(1024));
    assert_eq!(ends, [672, 1030]);
    assert_eq!(replay_row(&cuts, &ends, 1030), 672);
    let halved = pass_ends(100, &[], grid(16));
    assert_eq!(replay_row(&[], &halved, 100), 96);
    assert_eq!(replay_row(&[], &pass_ends(100, &[], grid(48)), 100), 96);
}

/// Points keep to the pass ends: checkpoints every interval with a
/// one-window margin before the replay point, then the replay point; a
/// resumed turn plans only past its resume row; a window that is not
/// whole blocks or a replay point at the resume row plans nothing; a
/// checkpoint moves to the first block-aligned end at or after its row.
#[test]
fn the_state_plan_keeps_to_the_pass_ends() {
    let plain = |len: usize, window: usize| pass_ends(len, &[], grid(window));
    assert_eq!(
        rows(&plan_points(0, 61_440, &plain(62_000, 1024), 1024, 4096)),
        [
            (4096, true),
            (8192, true),
            (12_288, true),
            (16_384, true),
            (20_480, true),
            (24_576, true),
            (28_672, true),
            (32_768, true),
            (36_864, true),
            (40_960, true),
            (45_056, true),
            (49_152, true),
            (53_248, true),
            (57_344, true),
            (61_440, false)
        ]
    );
    let ends = plain(6000, 1024);
    assert_eq!(
        rows(&plan_points(0, 4096, &ends, 1024, 4096)),
        [(4096, false)]
    );
    assert_eq!(
        rows(&plan_points(0, 5120, &ends, 1024, 4096)),
        [(4096, true), (5120, false)]
    );
    assert_eq!(
        rows(&plan_points(
            57_344,
            61_440,
            &plain(62_000, 1024),
            1024,
            4096
        )),
        [(61_440, false)]
    );
    let ends = plain(100, 32);
    assert_eq!(
        rows(&plan_points(0, 96, &ends, 32, 32)),
        [(32, true), (64, true), (96, false)]
    );
    assert!(plan_points(0, 96, &plain(100, 48), 48, 48).is_empty());
    assert!(plan_points(96, 96, &ends, 32, 32).is_empty());
    assert!(plan_points(0, 0, &ends, 1024, 4096).is_empty());
    let moved = pass_ends(9000, &[2976, 4192], grid(1024));
    assert_eq!(
        rows(&plan_points(0, 7264, &moved, 1024, 4096)),
        [(4192, true), (7264, false)],
        "the checkpoint at 4,096 moves to the next end"
    );
}

/// A block's key binds its pass: blocks of one pass share a key, the
/// final pass has none, and a prompt cut elsewhere keys a block
/// differently even over the same tokens.
/// Mutation: the key leaves out the ends inside its passes → red.
#[test]
fn pass_keys_bind_the_pass() {
    let tokens: Vec<u32> = (0..250).map(|i| i % 50).collect();
    let ends = pass_ends(250, &[], grid(64));
    let keys = pass_keys(&tokens, &ends, 64);
    assert_eq!(
        keys.len(),
        6,
        "the block of the pass ending at 250 has no key"
    );
    assert_eq!(keys[0], keys[1]);
    assert_ne!(keys[1], keys[2]);
    let cut = pass_ends(250, &[32], grid(64));
    assert_eq!(cut, [32, 96, 160, 224, 250]);
    let other = pass_keys(&tokens, &cut, 64);
    assert_ne!(other[0], keys[0]);
    let short = pass_ends(250, &[], grid(16));
    let short_keys = pass_keys(&tokens, &short, 16);
    assert_eq!(short_keys.len(), 7);
    assert_ne!(short_keys[0], short_keys[1]);
    assert_ne!(
        pass_keys(&tokens, &[32, 64, 250], 32)[0],
        pass_keys(&tokens, &[16, 32, 64, 250], 32)[0],
        "a block over two passes is not the block of one"
    );
}

/// A pass that runs past points skips them; a cut off the ends ends the
/// turn's publications; a group stops at the deepest checkpoint and the
/// replay point inside it; runs hold whole windows only.
#[test]
fn a_turn_reaches_its_points_in_order() {
    let ends = pass_ends(100, &[], grid(32));
    let mut turn = turn(100, ends.clone(), plan_points(0, 96, &ends, 32, 32));
    assert_eq!(turn.group_cuts(0, 100, GroupLimit::Whole), [64, 96]);
    assert_eq!(turn.group_cuts(32, 96, GroupLimit::Whole), [64]);
    assert_eq!(
        turn.runs(0, 100, 32, GroupLimit::Whole),
        [vec![(0, 32), (32, 64)], vec![(64, 96)], vec![(96, 100)]]
    );
    assert_eq!(turn.next_end(40), Some(64));
    assert_eq!(turn.next_end(100), None);
    assert!(turn.cold_pass(32, 64) && !turn.cold_pass(32, 48));
    assert_eq!(
        turn.reach(64, true),
        Some(Point {
            row: 64,
            checkpoint: true,
            head: false,
        })
    );
    assert!(turn.canonical);
    assert_eq!(turn.reach(80, false), None);
    assert!(!turn.canonical);
    assert_eq!(
        turn.reach(96, true),
        Some(Point {
            row: 96,
            checkpoint: false,
            head: false,
        })
    );
    assert!(!turn.canonical);
}

/// Groups of at most four 1,024-row windows end at every point: with an
/// assistant opening at row 2,976 the passes shift off the 4,096 grid,
/// so the checkpoint planned at 4,096 sits at the pass end 5,024, inside
/// a four-window span that starts at 2,976. No capped run holds a point,
/// none holds more than four windows, and a run over part of the prompt
/// is a run over the whole. One whole group still cuts only at the
/// deepest checkpoint and the replay point.
/// MUTATION: capped runs cut only at the deepest checkpoint -> the run
/// from 2,976 holds the point at 5,024 -> red.
#[test]
fn capped_groups_end_at_every_point() {
    let (len, boundaries) = (15_100, [2_976, 14_976]);
    let ends = pass_ends(len, &boundaries, grid(1_024));
    let replay = replay_row(&boundaries, &ends, len);
    let turn = turn(
        len,
        ends.clone(),
        plan_points(0, replay, &ends, 1_024, CHECKPOINT_INTERVAL),
    );
    let rows: Vec<usize> = turn.points.iter().map(|point| point.row).collect();
    assert_eq!(rows, [5_024, 9_120, 13_216, 14_976]);
    let capped = turn.runs(0, len, 1_024, GroupLimit::Windows(4));
    assert_eq!(
        capped
            .iter()
            .map(|run| (run[0].0, run[run.len() - 1].1, run.len()))
            .collect::<Vec<_>>(),
        [
            (0, 2_976, 3),
            (2_976, 5_024, 2),
            (5_024, 9_120, 4),
            (9_120, 13_216, 4),
            (13_216, 14_976, 2),
            (14_976, 15_100, 1),
        ]
    );
    for run in &capped {
        let (start, end) = (run[0].0, run[run.len() - 1].1);
        assert!(
            rows.iter().all(|&row| row <= start || row >= end),
            "a capped run holds a point: {run:?}"
        );
    }
    let part = turn.runs(2_976, 13_216, 1_024, GroupLimit::Windows(4));
    assert_eq!(part, capped[1..4]);
    let whole = turn.runs(0, len, 1_024, GroupLimit::Whole);
    assert_eq!(
        whole
            .iter()
            .map(|run| (run[0].0, run[run.len() - 1].1))
            .collect::<Vec<_>>(),
        [
            (0, 2_976),
            (2_976, 13_216),
            (13_216, 14_976),
            (14_976, 15_100)
        ]
    );
}

/// Image block keys bind pass boundaries, prefill window `grid`, and image
/// digests: block 0 is strictly disjoint from text `pass_keys` even when
/// block 0 has only text tokens, different pass cuts or images anywhere in
/// a pass produce distinct keys, final-pass blocks emit no key, and Turn 1
/// and Turn 2 sharing prefix passes emit identical keys up to replay.
#[test]
fn image_block_keys_bind_pass_cuts_grid_and_image_digests() {
    let mut t1 = vec![1u32; 110];
    t1[100..102].copy_from_slice(&OPEN);
    // Image sits in rows 36..66 (blocks 1 and 2; block 0 is pure text).
    let img_a: Vec<(u32, u64)> = (36..66u32)
        .flat_map(|pos| [(pos, 0xAAAA_0001u64), (pos, 0xAAAA_0002u64)])
        .collect();
    let img_b: Vec<(u32, u64)> = (36..66u32)
        .flat_map(|pos| [(pos, 0xBBBB_0001u64), (pos, 0xBBBB_0002u64)])
        .collect();

    // Prompt-prefix-invariant cuts: assistant opening (96) + image end (96).
    let mut cuts1 = boundaries(&t1, &OPEN);
    cuts1.push(66usize.next_multiple_of(BLOCK_ROWS));
    cuts1.sort_unstable();
    cuts1.dedup();
    assert_eq!(cuts1, [96]);
    let ends1 = pass_ends(t1.len(), &cuts1, grid(1024));
    assert_eq!(ends1, [96, 110]);
    assert_eq!(replay_row(&cuts1, &ends1, t1.len()), 96);

    let fp_a = 0x1111_2222_3333_4444u64;
    let fp_b = 0x5555_6666_7777_8888u64;
    let img_keys1 = image_block_keys(&t1, &ends1, 1024, fp_a, &img_a);
    let text_keys1 = pass_keys(&t1, &ends1, 1024);
    assert_eq!(
        img_keys1.len(),
        3,
        "blocks 0..3 covered; final pass omitted"
    );
    assert_eq!(text_keys1.len(), 3);
    assert_eq!(text_keys1[0].len(), 1);
    assert!(
        img_keys1[0].len() >= 3
            && img_keys1[0][0] == IMAGE_TURN_EXTRA_KEY_DOMAIN_V1
            && img_keys1[0][1] == fp_a,
        "image block 0 must carry domain tag + vision_fingerprint + pass_key and stay disjoint from text"
    );
    assert!(is_media_extra_keys(&img_keys1));
    assert!(!is_media_extra_keys(&text_keys1));
    assert_ne!(img_keys1[0], text_keys1[0]);

    // Different vision projector fingerprint changes block 0 (and therefore
    // every chained block hash in the prefix).
    let img_keys_fp_b = image_block_keys(&t1, &ends1, 1024, fp_b, &img_a);
    assert_ne!(img_keys1[0], img_keys_fp_b[0]);

    // Different image inside pass [0, 96) changes every block in that pass,
    // including pure-text block 0, preventing first-writer-wins KV reuse.
    let img_keys_b = image_block_keys(&t1, &ends1, 1024, fp_a, &img_b);
    assert_ne!(img_keys1[0], img_keys_b[0]);
    assert_ne!(img_keys1[1], img_keys_b[1]);
    assert_ne!(img_keys1[2], img_keys_b[2]);

    // Different pass cuts over identical tokens and image change keys.
    let ends_cut = pass_ends(t1.len(), &[64, 96], grid(1024));
    let img_keys_cut = image_block_keys(&t1, &ends_cut, 1024, fp_a, &img_a);
    assert_ne!(img_keys1[0], img_keys_cut[0]);
    assert_ne!(img_keys1[2], img_keys_cut[2]);

    // Different prefill grid over identical pass ends changes keys.
    let img_keys_grid = image_block_keys(&t1, &ends1, 512, fp_a, &img_a);
    assert_ne!(img_keys1[0], img_keys_grid[0]);

    // Turn 2 extends Turn 1: shared prefix passes [0, 96) produce identical
    // block keys for blocks 0..3 so Turn 2 hits Turn 1's replay state.
    let mut t2 = t1.clone();
    t2.resize(150, 2);
    t2[138..140].copy_from_slice(&OPEN);
    let mut cuts2 = boundaries(&t2, &OPEN);
    cuts2.push(66usize.next_multiple_of(BLOCK_ROWS));
    cuts2.sort_unstable();
    cuts2.dedup();
    assert_eq!(cuts2, [96, 128]);
    let ends2 = pass_ends(t2.len(), &cuts2, grid(1024));
    assert_eq!(ends2, [96, 128, 150]);
    assert_eq!(replay_row(&cuts2, &ends2, t2.len()), 128);
    let img_keys2 = image_block_keys(&t2, &ends2, 1024, fp_a, &img_a);
    assert_eq!(img_keys2.len(), 4);
    assert_eq!(img_keys2[..3], img_keys1[..3]);

    // Non-chat prompt (no assistant openings): image-end cut still yields
    // replay row 96 covered by `image_block_keys`.
    let raw_cuts = vec![66usize.next_multiple_of(BLOCK_ROWS)];
    let raw_ends = pass_ends(t1.len(), &raw_cuts, grid(1024));
    assert_eq!(replay_row(&raw_cuts, &raw_ends, t1.len()), 96);
    assert_eq!(
        image_block_keys(&t1, &raw_ends, 1024, fp_a, &img_a).len(),
        3
    );
}

#[test]
fn structural_anchors_portato_plan_and_turn_key_invariance() {
    const USER: [u32; 2] = [9, 7];
    let states = States::with_user_open(OPEN.to_vec(), USER.to_vec());

    let fill = |len: usize, seed: u32| -> Vec<u32> {
        (0..len)
            .map(|i| 100 + ((i as u32) * 11 + seed) % 500)
            .collect()
    };

    // 4-user Portato Turn 1: BP1 = 12_640, BP2 = 20_768, replay = 20_800 (only 32 tokens past BP2!).
    let mut t1 = Vec::new();
    t1.extend(fill(12_650, 1));
    t1.extend(USER); // pos 12_650 -> BP1 = 12_640
    t1.extend(fill(2_998, 2));
    t1.extend(USER);
    t1.extend(fill(2_998, 3));
    t1.extend(USER);
    t1.extend(fill(2_118, 4));
    t1.extend(USER); // pos 20_770 -> BP2 = 20_768
    t1.extend(fill(33, 5));
    let asst1 = t1.len(); // pos 20_805 -> replay = 20_800
    t1.extend(OPEN);
    t1.extend(fill(3, 6));

    let anchors1 = states.structural_anchors(&t1);
    assert_eq!(anchors1, vec![12_640, 20_768]);
    let cuts1 = boundaries(&t1, &OPEN);
    assert_eq!(cuts1, vec![20_800]);
    let pass_cuts1 = merge_cuts(&cuts1, &anchors1);
    assert_eq!(pass_cuts1, vec![12_640, 20_768, 20_800]);
    let ends1 = pass_ends(t1.len(), &pass_cuts1, grid(1024));
    let replay1 = replay_row(&cuts1, &ends1, t1.len());
    assert_eq!(replay1, 20_800);
    let keys1 = pass_keys(&t1, &ends1, 1024);
    assert_eq!(keys1.len(), replay1 / BLOCK_ROWS);

    let points1 =
        plan_points_with_anchors(0, replay1, &ends1, 1024, CHECKPOINT_INTERVAL, &anchors1);
    // BP1 (12_640) and BP2 (20_768) MUST both appear with checkpoint=false, head=true
    // (BP2 must NOT be dropped even though 20_768 + 1024 > 20_800!).
    assert!(points1.contains(&Point {
        row: 12_640,
        checkpoint: false,
        head: true,
    }));
    assert!(points1.contains(&Point {
        row: 20_768,
        checkpoint: false,
        head: true,
    }));
    assert_eq!(
        points1.last(),
        Some(&Point {
            row: 20_800,
            checkpoint: false,
            head: false,
        })
    );

    // Turn::reach does NOT mark reached_replay until the final replay point.
    let mut turn = turn(t1.len(), ends1.clone(), points1.clone());
    assert_eq!(
        turn.reach(12_640, true),
        Some(Point {
            row: 12_640,
            checkpoint: false,
            head: true,
        })
    );
    assert!(
        !turn.reached_replay,
        "reaching interior BP1 must not mark reached_replay"
    );
    assert_eq!(
        turn.reach(20_768, true),
        Some(Point {
            row: 20_768,
            checkpoint: false,
            head: true,
        })
    );
    assert!(
        !turn.reached_replay,
        "reaching interior BP2 must not mark reached_replay"
    );
    assert_eq!(
        turn.reach(20_800, true),
        Some(Point {
            row: 20_800,
            checkpoint: false,
            head: false,
        })
    );
    assert!(turn.reached_replay);

    // Turn 2: extends Turn 1 with reply, user turn, and second assistant opening.
    let mut t2 = t1.clone();
    t2.extend(fill(120, 7));
    t2.extend(USER);
    t2.extend(fill(80, 8));
    t2.extend(OPEN);
    t2.extend(fill(3, 9));

    let anchors2 = states.structural_anchors(&t2);
    assert_eq!(anchors2, anchors1, "Turn 2 anchors must match Turn 1");
    let cuts2 = boundaries(&t2, &OPEN);
    let pass_cuts2 = merge_cuts(&cuts2, &anchors2);
    let ends2 = pass_ends(t2.len(), &pass_cuts2, grid(1024));
    let keys2 = pass_keys(&t2, &ends2, 1024);
    let end_idx1 = ends1.iter().position(|&e| e == replay1).unwrap();
    assert_eq!(
        ends2[..=end_idx1],
        ends1[..=end_idx1],
        "Turn 2 pass_ends up to Turn 1 replay must be bit-exact"
    );
    assert_eq!(
        keys2[..replay1 / BLOCK_ROWS],
        keys1[..],
        "Turn 2 pass_keys up to Turn 1 replay must be bit-exact"
    );

    // Short-query case: pos(u3) and first_asst share block 20_768 (BP2 == replay1).
    let mut short_q = t1[..20_770].to_vec();
    short_q.extend(USER);
    short_q.extend(fill(10, 10));
    short_q.extend(OPEN); // pos 20_782 -> block 20_768 == BP2!
    short_q.extend(fill(3, 11));
    let sq_anchors = states.structural_anchors(&short_q);
    assert_eq!(sq_anchors, vec![12_640, 20_768]);
    let sq_cuts = boundaries(&short_q, &OPEN);
    let sq_ends = pass_ends(
        short_q.len(),
        &merge_cuts(&sq_cuts, &sq_anchors),
        grid(1024),
    );
    let sq_replay = replay_row(&sq_cuts, &sq_ends, short_q.len());
    assert_eq!(sq_replay, 20_768);
    let sq_points = plan_points_with_anchors(
        0,
        sq_replay,
        &sq_ends,
        1024,
        CHECKPOINT_INTERVAL,
        &sq_anchors,
    );
    assert_eq!(
        sq_points.last(),
        Some(&Point {
            row: 20_768,
            checkpoint: false,
            head: true,
        }),
        "when BP2 coincides with replay, replay itself carries head=true without duplication"
    );
    assert_eq!(sq_points.iter().filter(|p| p.row == 20_768).count(), 1);
    let sq_keys = pass_keys(&short_q, &sq_ends, 1024);
    assert_eq!(
        sq_keys[..20_768 / BLOCK_ROWS],
        keys1[..20_768 / BLOCK_ROWS],
        "short query BP2==replay shares bit-exact pass_keys with longer query"
    );

    // Prompt without asst_open: emits ONLY BP1, and replay_row uses the final
    // block-aligned pass end before len-1 (NOT BP1!).
    let no_asst = &t1[..asst1];
    let na_anchors = states.structural_anchors(no_asst);
    assert_eq!(na_anchors, vec![12_640]);
    let na_cuts = boundaries(no_asst, &OPEN);
    assert!(na_cuts.is_empty());
    let na_ends = pass_ends(
        no_asst.len(),
        &merge_cuts(&na_cuts, &na_anchors),
        grid(1024),
    );
    let na_replay = replay_row(&na_cuts, &na_ends, no_asst.len());
    assert!(
        na_replay > 12_640,
        "without asst_open, replay_row ({na_replay}) must not collapse onto BP1"
    );
}

#[test]
fn recurrent_cell_bytes_and_dynamic_coalesce_points() {
    let codes = MxArray::from_int8(&vec![0i8; 48 * 128 * 128], &[1, 48, 128, 128]).unwrap();
    let scales = MxArray::from_bfloat16(&vec![0u16; 48 * 128 * 4], &[1, 48, 128, 4]).unwrap();
    let int8_layer = LayerCell {
        conv: None,
        recurrent: Some(RecurrentCell::Int8 { codes, scales }),
        ple_conv: None,
        index_blocks: 0,
    };
    assert_eq!(int8_layer.bytes(), 786_432 + 49_152);
    let f32_layer = LayerCell {
        conv: None,
        recurrent: Some(RecurrentCell::F32(
            MxArray::from_float32(&vec![0.0f32; 8 * 8], &[1, 1, 8, 8]).unwrap(),
        )),
        ple_conv: None,
        index_blocks: 0,
    };
    assert_eq!(f32_layer.bytes(), 256);

    let ends = pass_ends(5_000, &[], grid(1_024));
    let replay = 4_096;
    let blocks = replay / BLOCK_ROWS;
    let mut turn = Turn {
        lineage: vec![1u32; replay],
        chain: vec![42u64; blocks],
        keys: vec![vec![7u64]; blocks],
        ..turn(
            5_000,
            ends.clone(),
            plan_points(0, replay, &ends, 1_024, CHECKPOINT_INTERVAL),
        )
    };
    assert!(turn.can_lead_coalesce());
    assert_eq!(
        turn.extra_prefill_breaks(0),
        vec![1_024, 2_048, 3_072, 4_096]
    );
    // Non-canonical row (not in turn.ends) is refused without mutating turn.ends.
    assert!(!turn.register_dynamic_point(1_536));
    assert_eq!(turn.ends, ends);
    // Canonical row 2048 registers cleanly as dynamic head point.
    assert!(turn.register_dynamic_point(2_048));
    assert!(turn.dynamic_points.contains(&2_048));
    assert_eq!(turn.points[0].row, 2_048);
    assert!(turn.points[0].head && !turn.points[0].checkpoint);
    // Static replay point 4096 returns true without entering dynamic_points.
    assert!(turn.register_dynamic_point(4_096));
    assert!(!turn.dynamic_points.contains(&4_096));
    assert!(!turn.unregister_dynamic_point(4_096));
    assert!(turn.points.iter().any(|p| p.row == 4_096));
    // Unregistering dynamic 2048 removes it cleanly.
    assert!(turn.unregister_dynamic_point(2_048));
    assert!(!turn.points.iter().any(|p| p.row == 2_048));
    // Advance past 1024 -> registering 1024 now fails.
    assert_eq!(turn.reach(1_024, true), None);
    assert!(!turn.register_dynamic_point(1_024));
    // Re-register 3072, reach it, and verify unregister leaves reached point intact.
    assert!(turn.register_dynamic_point(3_072));
    assert_eq!(
        turn.reach(3_072, true),
        Some(Point {
            row: 3_072,
            checkpoint: false,
            head: true,
        })
    );
    assert!(!turn.unregister_dynamic_point(3_072));
    assert_eq!(turn.cursor, 1);
}

#[test]
fn pass_invariant_media_keys_shares_pre_image_text_and_isolates_media_blocks() {
    let fp_a = 0x1111_2222_3333_4444u64;
    let fp_b = 0x5555_6666_7777_8888u64;

    // 200 tokens -> 6 full blocks (rows 0..192), trailing partial 8 tokens ignored.
    // Image at rows 70..102 spans blocks 2 (64..96) and 3 (96..128); blocks 0..2 are pure text.
    let tokens = vec![1u32; 200];
    let img_a: Vec<(u32, u64)> = (70..102u32)
        .flat_map(|pos| [(pos, 0xAAAA_0001u64), (pos, 0xAAAA_0002u64)])
        .collect();
    let img_b: Vec<(u32, u64)> = (70..102u32)
        .flat_map(|pos| [(pos, 0xBBBB_0001u64), (pos, 0xBBBB_0002u64)])
        .collect();

    let keys_a = pass_invariant_media_keys(&tokens, fp_a, &[(70, 102)], &img_a);
    assert_eq!(keys_a.len(), 6, "exact floor(len / BLOCK_ROWS) full blocks");
    assert_eq!(
        keys_a[0],
        Vec::<u64>::new(),
        "pre-image block 0 must match bf16_text_keys"
    );
    assert_eq!(
        keys_a[1],
        Vec::<u64>::new(),
        "pre-image block 1 must match bf16_text_keys"
    );
    assert!(
        !is_media_extra_keys(&keys_a[..2]),
        "pre-image prefix slice must report is_media_extra_keys == false"
    );
    assert!(
        keys_a[2].len() > 2
            && keys_a[2][0] == IMAGE_TURN_EXTRA_KEY_DOMAIN_V1
            && keys_a[2][1] == fp_a,
        "first_image_block must prepend [IMAGE_TURN_EXTRA_KEY_DOMAIN_V1, vision_fingerprint] before image digests"
    );
    assert!(is_media_extra_keys(&keys_a[..3]));
    assert!(is_media_extra_keys(&keys_a));
    assert!(
        !keys_a[3].is_empty() && keys_a[3][0] != IMAGE_TURN_EXTRA_KEY_DOMAIN_V1,
        "subsequent image block carries digests without duplicating domain tag"
    );
    assert_eq!(
        keys_a[4],
        Vec::<u64>::new(),
        "post-image pure-text block 4 must be empty"
    );
    assert_eq!(
        keys_a[5],
        Vec::<u64>::new(),
        "post-image pure-text block 5 must be empty"
    );

    // Different projector fingerprint changes first_image_block while keeping pre-image blocks shared.
    let keys_fp_b = pass_invariant_media_keys(&tokens, fp_b, &[(70, 102)], &img_a);
    assert_eq!(keys_a[..2], keys_fp_b[..2]);
    assert_ne!(keys_a[2], keys_fp_b[2]);
    assert_eq!(keys_a[3], keys_fp_b[3]);

    // Different image digests change blocks 2 and 3 while keeping pre-image blocks shared.
    let keys_b = pass_invariant_media_keys(&tokens, fp_a, &[(70, 102)], &img_b);
    assert_eq!(keys_a[..2], keys_b[..2]);
    assert_ne!(keys_a[2], keys_b[2]);
    assert_ne!(keys_a[3], keys_b[3]);
    assert_eq!(keys_a[4..], keys_b[4..]);

    // Follow-up extension preserves all earlier block keys identically (pass-invariant).
    let mut extended = tokens.clone();
    extended.resize(260, 2);
    let keys_ext = pass_invariant_media_keys(&extended, fp_a, &[(70, 102)], &img_a);
    assert_eq!(keys_ext.len(), 8);
    assert_eq!(keys_ext[..6], keys_a[..6]);
    assert_eq!(keys_ext[6], Vec::<u64>::new());
    assert_eq!(keys_ext[7], Vec::<u64>::new());

    // Multi-image prompt: domain tag lands ONLY on first image block; inter-image text is empty.
    let mut multi_pos: Vec<(u32, u64)> = (40..56u32).map(|p| (p, 0x1001u64)).collect();
    multi_pos.extend((135..151u32).map(|p| (p, 0x2002u64)));
    let multi_keys = pass_invariant_media_keys(&tokens, fp_a, &[(40, 56), (135, 151)], &multi_pos);
    assert_eq!(multi_keys.len(), 6);
    assert!(multi_keys[0].is_empty());
    assert!(!is_media_extra_keys(&multi_keys[..1]));
    assert_eq!(multi_keys[1][0], IMAGE_TURN_EXTRA_KEY_DOMAIN_V1);
    assert_eq!(multi_keys[1][1], fp_a);
    assert!(is_media_extra_keys(&multi_keys[..2]));
    assert!(multi_keys[2].is_empty());
    assert!(multi_keys[3].is_empty());
    assert!(!multi_keys[4].is_empty() && multi_keys[4][0] != IMAGE_TURN_EXTRA_KEY_DOMAIN_V1);
    assert!(multi_keys[5].is_empty());

    // Trailing partial-block image (>= blocks * BLOCK_ROWS): all full blocks are pure text.
    let short_tokens = vec![1u32; 100]; // 3 full blocks (0..96)
    let tail_pos: Vec<(u32, u64)> = (96..100u32).map(|p| (p, 0xCAFEu64)).collect();
    let tail_keys = pass_invariant_media_keys(&short_tokens, fp_a, &[(96, 100)], &tail_pos);
    assert_eq!(tail_keys, vec![Vec::<u64>::new(); 3]);
    assert!(!is_media_extra_keys(&tail_keys));

    // Image at token 0 tags block 0.
    let zero_pos: Vec<(u32, u64)> = (0..16u32).map(|p| (p, 0xBEEFu64)).collect();
    let zero_keys = pass_invariant_media_keys(&short_tokens, fp_a, &[(0, 16)], &zero_pos);
    assert_eq!(zero_keys.len(), 3);
    assert_eq!(zero_keys[0][0], IMAGE_TURN_EXTRA_KEY_DOMAIN_V1);
    assert_eq!(zero_keys[0][1], fp_a);
    assert!(is_media_extra_keys(&zero_keys));

    // Sub-block prompt emits empty key list.
    assert!(pass_invariant_media_keys(&[1u32; 16], fp_a, &[(0, 8)], &[(0, 1)]).is_empty());

    // `is_media_extra_keys` rejects empty, pure-text, and 1-word pass_keys even if word 0 collides.
    assert!(!is_media_extra_keys(&[]));
    assert!(!is_media_extra_keys(&[vec![], vec![]]));
    assert!(!is_media_extra_keys(&[vec![
        IMAGE_TURN_EXTRA_KEY_DOMAIN_V1
    ]]));
    assert!(is_media_extra_keys(&[
        vec![],
        vec![IMAGE_TURN_EXTRA_KEY_DOMAIN_V1, fp_a]
    ]));
}
