//! `get_rope_index` builds M-RoPE position IDs for VLM prefill. These tests
//! pin per-run indexing: every token must get a position, or the downstream
//! reshape fails on a length mismatch.
use std::sync::{Mutex, OnceLock};

use mlx_core::array::MxArray;
use mlx_core::vision::qwen::prompt::{IMAGE_TOKEN_ID, compute_rope_index_cpu, get_rope_index};

const IMG: i32 = IMAGE_TOKEN_ID;
const TEXT_A: i32 = 100;
const TEXT_B: i32 = 200;

/// Serialize the GPU cases in this module.
fn mlx_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

/// Encode a flat `Vec<i32>` token stream as a `[1, seq_len]`
/// `MxArray` and a `[num_images, 3]` grid array (or `None`) to
/// feed `get_rope_index`.
fn mk_inputs(tokens: &[i32], grids: &[(i64, i64, i64)]) -> (MxArray, Option<MxArray>) {
    let seq_len = tokens.len() as i64;
    let input_ids = MxArray::from_int32(tokens, &[1, seq_len]).unwrap();
    let grid = if grids.is_empty() {
        None
    } else {
        let flat: Vec<i32> = grids
            .iter()
            .flat_map(|(t, h, w)| [*t as i32, *h as i32, *w as i32])
            .collect();
        Some(MxArray::from_int32(&flat, &[grids.len() as i64, 3]).unwrap())
    };
    (input_ids, grid)
}

fn extract_positions(pos: &MxArray) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    // pos shape [3, 1, seq_len] — flatten to Vec<i32> and split.
    pos.eval();
    let flat = pos.to_int32().unwrap();
    let n = flat.len() / 3;
    (
        flat[0..n].to_vec(),
        flat[n..2 * n].to_vec(),
        flat[2 * n..3 * n].to_vec(),
    )
}

#[test]
fn pure_text_prompt_gets_sequential_positions() {
    let _g = mlx_lock().lock().unwrap();
    let tokens = vec![TEXT_A, TEXT_B, TEXT_A, TEXT_B];
    let (ids, grid) = mk_inputs(&tokens, &[]);
    let (pos, rope_deltas) = get_rope_index(&ids, grid.as_ref(), 2, IMG).unwrap();
    let (t, h, w) = extract_positions(&pos);
    assert_eq!(t, vec![0, 1, 2, 3]);
    assert_eq!(h, vec![0, 1, 2, 3]);
    assert_eq!(w, vec![0, 1, 2, 3]);
    assert_eq!(rope_deltas, 0);
}

#[test]
fn single_image_run_preserves_baseline_shape() {
    let _g = mlx_lock().lock().unwrap();
    // 2 text + (grid 2x2x2=8 tokens after spatial_merge=2, so t=2,h=4,w=4, split=2
    //   → llm grid 2×2×2 = 8 image tokens) + 2 text
    let tokens: Vec<i32> = [TEXT_A, TEXT_B]
        .iter()
        .chain(std::iter::repeat_n(&IMG, 8))
        .chain([TEXT_A, TEXT_B].iter())
        .copied()
        .collect();
    let (ids, grid) = mk_inputs(&tokens, &[(2, 4, 4)]);
    let (pos, rope_deltas) = get_rope_index(&ids, grid.as_ref(), 2, IMG).unwrap();
    let (t, h, w) = extract_positions(&pos);
    // Leading text
    assert_eq!(&t[..2], &[0, 1]);
    assert_eq!(&h[..2], &[0, 1]);
    // Image span starts at 2; with llm_grid_t=2 h=2 w=2 → max_axis=1
    // so current_pos advances to 2 + 1 + 1 = 4 after the image.
    // Trailing text: 4, 5
    assert_eq!(&t[10..], &[4, 5]);
    assert_eq!(&h[10..], &[4, 5]);
    assert_eq!(&w[10..], &[4, 5]);

    // The image run compresses 8 placeholder tokens into 4 distinct
    // temporal positions, so the running M-RoPE counter lags the physical
    // sequence length: `rope_deltas = max_position + 1 - seq_len` MUST be
    // negative. This is the per-session delta the paged decode/warm-
    // continuation path adds to the physical KV slot to recover the
    // compressed rotation position.
    let max_position = *t.iter().max().unwrap() as i64; // temporal axis (axis 0)
    let seq_len = tokens.len() as i64;
    assert_eq!(rope_deltas, max_position + 1 - seq_len);
    assert!(
        rope_deltas < 0,
        "image prefill must compress positions (rope_deltas={rope_deltas})"
    );
    // 2 text + 8 image (compressed to positions 2..=3) + 2 text → max
    // temporal position 5 over 12 tokens → delta = 5 + 1 - 12 = -6.
    assert_eq!(rope_deltas, -6);
}

#[test]
fn image_final_prompt_delta_uses_global_max_axis() {
    // An image-FINAL prompt (no trailing text) exposes which axis feeds the
    // decode delta: the spatial (h, w) axes outrun the temporal one, so the
    // global max M-RoPE position lives on a spatial axis. The delta must use
    // that global max (mlx-vlm `llm_positions.max()`), NOT the temporal axis
    // alone — otherwise the first generated token rotates at a position
    // INSIDE the image's spatial range instead of at global_max + 1.
    let _g = mlx_lock().lock().unwrap();
    // 1 text + (grid 1x4x4, spatial_merge=2 → llm grid t=1,h=2,w=2 = 4 image
    // tokens) and NOTHING after the image.
    let tokens: Vec<i32> = std::iter::once(TEXT_A)
        .chain(std::iter::repeat_n(IMG, 4))
        .collect();
    let (ids, grid) = mk_inputs(&tokens, &[(1, 4, 4)]);
    let (pos, rope_deltas) = get_rope_index(&ids, grid.as_ref(), 2, IMG).unwrap();
    let (t, h, w) = extract_positions(&pos);

    let t_max = *t.iter().max().unwrap() as i64;
    let global_max = *t.iter().chain(&h).chain(&w).max().unwrap() as i64;
    let seq_len = tokens.len() as i64;

    // The spatial axes must outrun the temporal one here, else the test cannot
    // distinguish a global-max delta from an axis-0-only one.
    assert!(
        global_max > t_max,
        "test grid is not asymmetric: global_max={global_max} t_max={t_max}"
    );
    // The delta references the GLOBAL max, not the temporal-axis max.
    assert_eq!(rope_deltas, global_max + 1 - seq_len);
    assert_ne!(
        rope_deltas,
        t_max + 1 - seq_len,
        "delta must not use the temporal axis alone (axis-0 regression)"
    );
}

#[test]
fn two_image_runs_separated_by_text_emits_every_position() {
    // Two image runs separated by interior text must emit a position for
    // EVERY token; a dropped interior-text position makes the downstream
    // reshape in get_rope_index fail with a length mismatch.
    let _g = mlx_lock().lock().unwrap();
    let mut tokens: Vec<i32> = Vec::new();
    tokens.push(TEXT_A); // position 0
    tokens.extend(std::iter::repeat_n(IMG, 8)); // 1 image → llm 2×2×2=8
    tokens.push(TEXT_A); // interior text between images
    tokens.push(TEXT_B);
    tokens.extend(std::iter::repeat_n(IMG, 8)); // 2nd image → same grid
    tokens.push(TEXT_A); // trailing text

    let (ids, grid) = mk_inputs(&tokens, &[(2, 4, 4), (2, 4, 4)]);
    let (pos, _) = get_rope_index(&ids, grid.as_ref(), 2, IMG).unwrap();
    let (t, _h, _w) = extract_positions(&pos);

    // seq_len == tokens.len() — every token must have a position;
    // dropping the interior text entries fails the reshape at the end
    // of get_rope_index.
    assert_eq!(
        t.len(),
        tokens.len(),
        "position count must equal token count"
    );

    // Leading text at pos 0
    assert_eq!(t[0], 0);
    // Image 1 at base=1, max_axis=1 → current_pos after = 3
    // Interior text: 3, 4
    assert_eq!(t[9], 3);
    assert_eq!(t[10], 4);
    // Image 2 at base=5, max_axis=1 → current_pos after = 7
    // Trailing text: 7
    assert_eq!(*t.last().unwrap(), 7);
}

#[test]
fn leading_image_run_no_text_prefix() {
    let _g = mlx_lock().lock().unwrap();
    let tokens: Vec<i32> = std::iter::repeat_n(IMG, 8)
        .chain([TEXT_A, TEXT_B].iter().copied())
        .collect();
    let (ids, grid) = mk_inputs(&tokens, &[(2, 4, 4)]);
    let (pos, _) = get_rope_index(&ids, grid.as_ref(), 2, IMG).unwrap();
    let (t, _, _) = extract_positions(&pos);
    assert_eq!(t.len(), tokens.len());
    // Image at base=0, max_axis=1 → current_pos=2 after, trailing text 2, 3
    assert_eq!(&t[8..], &[2, 3]);
}

#[test]
fn trailing_image_run_no_text_suffix() {
    let _g = mlx_lock().lock().unwrap();
    let tokens: Vec<i32> = [TEXT_A, TEXT_B]
        .iter()
        .copied()
        .chain(std::iter::repeat_n(IMG, 8))
        .collect();
    let (ids, grid) = mk_inputs(&tokens, &[(2, 4, 4)]);
    let (pos, _) = get_rope_index(&ids, grid.as_ref(), 2, IMG).unwrap();
    let (t, _, _) = extract_positions(&pos);
    assert_eq!(t.len(), tokens.len());
    assert_eq!(&t[..2], &[0, 1]);
}

#[test]
fn run_count_must_match_image_count() {
    // 2 image runs in the prompt but only 1 grid supplied — ambiguous
    // pairing; reject.
    let _g = mlx_lock().lock().unwrap();
    let mut tokens = vec![TEXT_A];
    tokens.extend(std::iter::repeat_n(IMG, 4));
    tokens.push(TEXT_A);
    tokens.extend(std::iter::repeat_n(IMG, 4));
    let (ids, grid) = mk_inputs(&tokens, &[(2, 4, 4)]);
    let err = match get_rope_index(&ids, grid.as_ref(), 2, IMG) {
        Ok(_) => panic!("expected get_rope_index to error"),
        Err(e) => e,
    };
    assert!(
        err.reason.contains("Image run layout mismatch"),
        "got: {}",
        err.reason
    );
}

#[test]
fn per_run_length_must_match_its_grid_count() {
    // 2 runs, 2 grids — but run 0 has too few tokens for grid 0.
    let _g = mlx_lock().lock().unwrap();
    let mut tokens = vec![TEXT_A];
    tokens.extend(std::iter::repeat_n(IMG, 4)); // should be 8 for (2,4,4)
    tokens.push(TEXT_A);
    tokens.extend(std::iter::repeat_n(IMG, 12)); // compensates the total, but per-run wrong
    let (ids, grid) = mk_inputs(&tokens, &[(2, 4, 4), (2, 4, 4)]);
    let err = match get_rope_index(&ids, grid.as_ref(), 2, IMG) {
        Ok(_) => panic!("expected get_rope_index to error"),
        Err(e) => e,
    };
    assert!(err.reason.contains("Image run 0"), "got: {}", err.reason);
}

#[test]
fn multi_image_already_expanded_single_contiguous_run_is_accepted() {
    // A checkpoint template may emit one fully expanded contiguous
    // run whose length is `sum(per_image_counts)`. The path
    // synthesises per-image sub-run offsets from the shared span and
    // emits correct M-RoPE positions for each image.
    let _g = mlx_lock().lock().unwrap();
    // Two 1×2×2 grids → 4 image tokens each, 8 total.
    let mut tokens = vec![TEXT_A];
    tokens.extend(std::iter::repeat_n(IMG, 8));
    tokens.push(TEXT_B);
    let (ids, grid) = mk_inputs(&tokens, &[(1, 4, 4), (1, 4, 4)]);
    let (pos, _) = get_rope_index(&ids, grid.as_ref(), 2, IMG)
        .expect("already-expanded single-run layout for two images must be accepted");
    let (t, _, _) = extract_positions(&pos);
    assert_eq!(t.len(), tokens.len(), "every token must have a position");
    // Leading text at 0.
    assert_eq!(t[0], 0);
    // First image base = 1, llm grid 1×2×2, max_axis=1 → current_pos
    // after = 3. Next image base = 3, max_axis=1 → current_pos
    // after = 5. Trailing TEXT_B at 5.
    assert_eq!(*t.last().unwrap(), 5);
}

#[test]
fn multi_image_already_expanded_distinct_grids_preserve_per_image_offsets() {
    // Same already-expanded shape but with different grid sizes per
    // image. The synthesised sub-run offsets must distribute the
    // shared span correctly.
    let _g = mlx_lock().lock().unwrap();
    // image 0: 1×2×2 → 4 tokens. image 1: 1×4×4 → 16 tokens. Total 20.
    let mut tokens = vec![TEXT_A];
    tokens.extend(std::iter::repeat_n(IMG, 20));
    tokens.push(TEXT_B);
    let (ids, grid) = mk_inputs(&tokens, &[(1, 4, 4), (1, 8, 8)]);
    let (pos, _) = get_rope_index(&ids, grid.as_ref(), 2, IMG)
        .expect("already-expanded layout with distinct per-image grids must succeed");
    let (t, _, _) = extract_positions(&pos);
    assert_eq!(t.len(), tokens.len());
    assert_eq!(t[0], 0);
    // image 0 base=1, max_axis = max(0,1,1) = 1 → current_pos = 3
    // image 1 base=3, max_axis = max(0,3,3) = 3 → current_pos = 7
    // Trailing TEXT_B at 7.
    assert_eq!(*t.last().unwrap(), 7);
}

fn assert_cpu_matches_get_rope_index(tokens: &[u32], grids: &[[i32; 3]], merge: i32, img_id: i32) {
    let tokens_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
    let grids_i64: Vec<(i64, i64, i64)> = grids
        .iter()
        .map(|&[t, h, w]| (i64::from(t), i64::from(h), i64::from(w)))
        .collect();
    let (ids, grid_arr) = mk_inputs(&tokens_i32, &grids_i64);
    let (ref_pos, ref_delta) = get_rope_index(&ids, grid_arr.as_ref(), merge, img_id).unwrap();
    let (rt, rh, rw) = extract_positions(&ref_pos);
    let expected: Vec<[i64; 3]> = (0..tokens.len())
        .map(|i| [i64::from(rt[i]), i64::from(rh[i]), i64::from(rw[i])])
        .collect();

    let (cpu_pos, cpu_delta) = compute_rope_index_cpu(tokens, grids, merge, img_id).unwrap();
    assert_eq!(cpu_pos, expected, "CPU M-RoPE positions diverged");
    assert_eq!(cpu_delta, ref_delta, "CPU M-RoPE delta diverged");
}

#[test]
fn compute_rope_index_cpu_matches_get_rope_index_across_0_1_and_4_images() {
    let _g = mlx_lock().lock().unwrap();
    let img = IMG as u32;
    let a = TEXT_A as u32;
    let b = TEXT_B as u32;

    // Empty token slice
    let (empty_pos, empty_delta) = compute_rope_index_cpu(&[], &[], 2, IMG).unwrap();
    assert!(empty_pos.is_empty());
    assert_eq!(empty_delta, 0);

    // 0 images (pure text, empty grids)
    assert_cpu_matches_get_rope_index(&[a, b, a, b, a], &[], 2, IMG);

    // 0 image tokens in prompt even when grids slice is non-empty
    assert_cpu_matches_get_rope_index(&[a, b, a], &[[1, 4, 4]], 2, IMG);

    // 1 image: middle, leading, and image-final (asymmetric spatial > temporal)
    let mut single_mid = vec![a, b];
    single_mid.extend(std::iter::repeat_n(img, 8));
    single_mid.extend([a, b]);
    assert_cpu_matches_get_rope_index(&single_mid, &[[2, 4, 4]], 2, IMG);

    let mut single_lead = vec![img; 6];
    single_lead.extend([a, b, a]);
    assert_cpu_matches_get_rope_index(&single_lead, &[[1, 4, 6]], 2, IMG);

    let mut single_final = vec![a];
    single_final.extend(std::iter::repeat_n(img, 4));
    assert_cpu_matches_get_rope_index(&single_final, &[[1, 4, 4]], 2, IMG);

    // 4 images with mixed grids separated by non-contiguous text gaps
    let grids_4 = [[1, 4, 4], [2, 4, 6], [1, 6, 4], [1, 8, 6]];
    // Merged counts (merge=2): 4, 12, 6, 12
    let mut multi_sep = vec![a, b];
    multi_sep.extend(std::iter::repeat_n(img, 4));
    multi_sep.extend([a]);
    multi_sep.extend(std::iter::repeat_n(img, 12));
    multi_sep.extend([b, a, b]);
    multi_sep.extend(std::iter::repeat_n(img, 6));
    multi_sep.extend([a, b]);
    multi_sep.extend(std::iter::repeat_n(img, 12));
    multi_sep.extend([a]);
    assert_cpu_matches_get_rope_index(&multi_sep, &grids_4, 2, IMG);

    // 4 images with mixed grids as one contiguous already-expanded run (no trailing text)
    let mut multi_contig = vec![a, b, a];
    multi_contig.extend(std::iter::repeat_n(img, 4 + 12 + 6 + 12));
    assert_cpu_matches_get_rope_index(&multi_contig, &grids_4, 2, IMG);
}

#[test]
fn compute_rope_index_cpu_rejects_invalid_and_overflow_inputs() {
    let img = IMG as u32;
    let a = TEXT_A as u32;

    // Non-positive spatial_merge_size
    assert!(compute_rope_index_cpu(&[a], &[], 0, IMG).is_err());
    assert!(compute_rope_index_cpu(&[a], &[], -2, IMG).is_err());

    // Negative image_token_id
    assert!(compute_rope_index_cpu(&[a], &[], 2, -1).is_err());

    // Image tokens present but empty grids
    assert!(compute_rope_index_cpu(&[a, img, a], &[], 2, IMG).is_err());

    // Negative grid dimensions
    assert!(compute_rope_index_cpu(&[a, img], &[[-1, 4, 4]], 2, IMG).is_err());
    assert!(compute_rope_index_cpu(&[a, img], &[[1, -4, 4]], 2, IMG).is_err());
    assert!(compute_rope_index_cpu(&[a, img], &[[1, 4, -4]], 2, IMG).is_err());

    // Overflowing grid token count
    assert!(compute_rope_index_cpu(&[a, img], &[[i32::MAX, i32::MAX, i32::MAX]], 1, IMG).is_err());

    // Run count mismatch (2 runs, 1 grid)
    let err = compute_rope_index_cpu(&[a, img, img, a, img, img], &[[1, 4, 4]], 2, IMG)
        .expect_err("expected run count mismatch error");
    assert!(
        err.reason.contains("Image run layout mismatch"),
        "got: {}",
        err.reason
    );

    // Per-run length mismatch (2 runs, 2 grids, same total but wrong split)
    let mut bad_split = vec![a];
    bad_split.extend(std::iter::repeat_n(img, 2));
    bad_split.push(a);
    bad_split.extend(std::iter::repeat_n(img, 6));
    let err = compute_rope_index_cpu(&bad_split, &[[1, 4, 4], [1, 4, 4]], 2, IMG)
        .expect_err("expected per-run length mismatch");
    assert!(err.reason.contains("Image run 0"), "got: {}", err.reason);
}

#[test]
fn merge_input_ids_with_image_features_handles_single_and_multi_batch_without_sync() {
    use mlx_core::vision::qwen::prompt::merge_input_ids_with_image_features;

    let _g = mlx_lock().lock().unwrap();

    // Multi-batch `[B=3, T=5]` with mixed counts:
    // row 0: 2 image tokens at indices 1, 2
    // row 1: 0 image tokens (all text)
    // row 2: 3 image tokens at indices 0, 3, 4
    let ids_flat: Vec<i32> = vec![
        TEXT_A, IMG, IMG, TEXT_B, TEXT_A, // row 0 (2 img)
        TEXT_A, TEXT_B, TEXT_A, TEXT_B, TEXT_A, // row 1 (0 img)
        IMG, TEXT_A, TEXT_B, IMG, IMG, // row 2 (3 img)
    ];
    let hidden = 4i64;
    let embeds_flat: Vec<f32> = (0..(3 * 5 * hidden as usize))
        .map(|i| 100.0 + i as f32)
        .collect();
    let feats_flat: Vec<f32> = (0..(5 * hidden as usize))
        .map(|i| -1.0 - i as f32)
        .collect();

    let input_ids = MxArray::from_int32(&ids_flat, &[3, 5]).unwrap();
    let inputs_embeds = MxArray::from_float32(&embeds_flat, &[3, 5, hidden]).unwrap();
    let image_features = MxArray::from_float32(&feats_flat, &[5, hidden]).unwrap();

    let merged =
        merge_input_ids_with_image_features(IMG, &image_features, &inputs_embeds, &input_ids)
            .unwrap();
    merged.eval();
    assert_eq!(merged.shape().unwrap().as_ref(), &[3, 5, hidden]);

    let got = merged.to_float32().unwrap().to_vec();
    let mut expected = embeds_flat.clone();
    let mut feat_idx = 0usize;
    for (tok_idx, &tok) in ids_flat.iter().enumerate() {
        if tok == IMG {
            let dst = tok_idx * hidden as usize;
            let src = feat_idx * hidden as usize;
            expected[dst..dst + hidden as usize]
                .copy_from_slice(&feats_flat[src..src + hidden as usize]);
            feat_idx += 1;
        }
    }
    assert_eq!(feat_idx, 5);
    assert_eq!(got, expected);

    // Empty image_features passthrough (0 image tokens).
    let text_only_ids = MxArray::from_int32(&[TEXT_A, TEXT_B, TEXT_A, TEXT_B], &[1, 4]).unwrap();
    let text_embeds = MxArray::from_float32(&[1.0; 16], &[1, 4, hidden]).unwrap();
    let empty_feats = MxArray::zeros(&[0, hidden], None).unwrap();
    let passthrough =
        merge_input_ids_with_image_features(IMG, &empty_feats, &text_embeds, &text_only_ids)
            .unwrap();
    passthrough.eval();
    assert_eq!(
        passthrough.to_float32().unwrap().as_ref(),
        text_embeds.to_float32().unwrap().as_ref()
    );
}
