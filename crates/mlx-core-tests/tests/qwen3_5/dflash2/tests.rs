include!("full_width_context_tests.rs");
include!("execution_policy_tests.rs");
use super::{
    CandidateSelector, DFlash2Config, DFlash2ContextCache, SelectorPath, normalized_selector_probs,
    parallel_query_ids,
};
use mlx_core::array::{DType, MxArray};
use mlx_core::models::quantized_linear::LinearProj;
use mlx_core::nn::{Embedding, Linear};

/// The smallest geometry whose every draft projection is tileable
/// (`N % 64 == 0`, `K % 256 == 0`): o_proj's K is `heads * head_dim`.
fn checkpoint_inventory_config() -> DFlash2Config {
    DFlash2Config {
        block_size: 7,
        mask_token_id: 0,
        target_layers: vec![0, 1],
        target_num_layers: Some(2),
        hidden_size: 256,
        intermediate_size: 256,
        num_hidden_layers: 1,
        num_attention_heads: 4,
        num_key_value_heads: 1,
        head_dim: 64,
        vocab_size: 32,
        rms_norm_eps: 1e-5,
        max_position_embeddings: 128,
        sliding_window: 8,
        is_causal: false,
        conv_group_size: 16,
        conv_kernel_size: 2,
        selector_rank: 8,
        selector_top_k: 4,
        rope_theta: 10_000.0,
        final_logit_softcapping: None,
        selector_softcap_mode: None,
        valid_vocab_size: None,
        capture_final_norm: None,
        embedding_normalization: None,
    }
}

fn checkpoint_inventory() -> std::collections::HashMap<String, MxArray> {
    super::expected_tensor_shapes(&checkpoint_inventory_config())
        .into_iter()
        .map(|(name, shape)| {
            let array = MxArray::zeros(&shape, Some(DType::BFloat16)).unwrap();
            (name, array)
        })
        .collect()
}

/// The ring holds `sliding_window` slots and a block's rows past them.
/// Mutation: drop the block rows from the ring rows → red.
#[test]
fn draft_kv_ring_bytes_match_the_window_buffer_cap() {
    let config = DFlash2Config {
        num_hidden_layers: 5,
        num_key_value_heads: 8,
        head_dim: 128,
        sliding_window: 2048,
        block_size: 7,
        ..checkpoint_inventory_config()
    };
    assert_eq!(config.kv_ring_bytes(), (2048 + 8) * 5 * 2 * 8 * 128 * 2);
    assert_eq!(config.kv_ring_bytes(), 42_106_880);
}

#[test]
fn dense_draft_inventory_rejects_malformed_tensors_before_evaluation() {
    let config = checkpoint_inventory_config();
    let mut params = checkpoint_inventory();
    super::validate_tensor_inventory(&params, &config).unwrap();
    for (name, shape) in super::expected_tensor_shapes(&config) {
        let saved = params.remove(&name).unwrap();
        assert!(
            super::validate_tensor_inventory(&params, &config)
                .unwrap_err()
                .to_string()
                .contains(&name)
        );
        params.insert(
            name.clone(),
            MxArray::zeros(&[1], Some(DType::BFloat16)).unwrap(),
        );
        assert!(
            super::validate_tensor_inventory(&params, &config)
                .unwrap_err()
                .to_string()
                .contains("shape")
        );
        params.insert(
            name.clone(),
            MxArray::zeros(&shape, Some(DType::Uint32)).unwrap(),
        );
        assert!(
            super::validate_tensor_inventory(&params, &config)
                .unwrap_err()
                .to_string()
                .contains("dtype")
        );
        params.insert(name, saved);
    }
    params.insert(
        "fc.scales".into(),
        MxArray::zeros(&[256, 2], Some(DType::BFloat16)).unwrap(),
    );
    assert!(
        super::validate_tensor_inventory(&params, &config)
            .unwrap_err()
            .to_string()
            .contains("fc.scales")
    );
}

#[test]
fn selector_linear_keeps_checkpoint_precision() {
    let mut params = checkpoint_inventory();
    let projection = super::dense_linear(&mut params, "fc", 512, 256).unwrap();
    assert!(matches!(projection, LinearProj::Standard(_)));
    assert_eq!(projection.get_weight().dtype().unwrap(), DType::BFloat16);
}

/// The mode a draft projection carries on this host: the affine arrays
/// tiled into the K-quant contract where the `_t64` kernels run, MLX's
/// own affine route elsewhere.
fn draft_mode() -> &'static str {
    if mlx_core::models::quant_dispatch::kquant_tiled_enabled() {
        "a4g64@t64"
    } else {
        "affine"
    }
}

/// Asserts an affine Q4/group64 projection of a bf16 `[rows, cols]`
/// weight: 8 codes per u32 and one bf16 scale/offset pair per 64 inputs
/// (the Tiled64 permutation keeps the 2-D shapes).
fn assert_q4_group64(projection: &LinearProj, rows: i64, cols: i64, name: &str) {
    let LinearProj::Quantized(packed) = projection else {
        panic!("{name}: draft projection must load quantized");
    };
    assert_eq!(packed.mode(), draft_mode(), "{name}");
    assert_eq!(packed.bits(), 4, "{name}");
    assert_eq!(
        packed.get_weight().dtype().unwrap(),
        DType::Uint32,
        "{name}"
    );
    assert_eq!(
        packed.get_weight().shape().unwrap().as_ref(),
        &[rows, cols / 8],
        "{name}: packed codes"
    );
    assert_eq!(
        packed.get_scales().dtype().unwrap(),
        DType::BFloat16,
        "{name}"
    );
    assert_eq!(
        packed.get_scales().shape().unwrap().as_ref(),
        &[rows, cols / 64],
        "{name}: scales"
    );
    let biases = packed.get_biases().expect("affine Q4 has offsets");
    assert_eq!(biases.dtype().unwrap(), DType::BFloat16, "{name}");
    assert_eq!(
        biases.shape().unwrap().as_ref(),
        &[rows, cols / 64],
        "{name}: offsets"
    );
}

/// `draft_linear` keeps the affine Q4/group64 numerics through the
/// tiled contract: integer endpoints spanning exactly 15 steps decode
/// exactly, in rows of either sign (stored offsets), on every route a
/// decode block reaches (M = 1, 8 and a prefill height).
#[test]
fn draft_linear_is_q4_group64_with_exact_endpoints_and_residency() {
    let (rows, cols) = (64i64, 256i64);
    let values = (0..rows * cols)
        .map(|i| {
            let (row, col) = (i / cols, i % cols);
            if col % 2 == 0 {
                0.0
            } else if row % 2 == 0 {
                15.0
            } else {
                -15.0
            }
        })
        .collect::<Vec<_>>();
    let weight = MxArray::from_float32(&values, &[rows, cols])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let mut params = std::collections::HashMap::from([("fc.weight".into(), weight.clone())]);
    let mut savings = 0;
    let projection = super::draft_linear(
        &mut params,
        "fc",
        cols as usize,
        rows as usize,
        &mut savings,
    )
    .unwrap();
    assert_q4_group64(&projection, rows, cols, "fc");
    let LinearProj::Quantized(packed) = &projection else {
        unreachable!();
    };
    let resident = packed.get_weight().nbytes()
        + packed.get_scales().nbytes()
        + packed.get_biases().map_or(0, |biases| biases.nbytes());
    // Each row owns 128 packed bytes and four bf16 scale/offset pairs.
    assert_eq!(resident as i64, rows * (cols / 2 + cols / 64 * 4));
    assert_eq!(savings, weight.nbytes() as u64 - resident as u64);
    assert!(params.is_empty());

    // Every row sums its 128 non-zero entries: +-1920, exact in bf16.
    let want = (0..rows)
        .map(|row| if row % 2 == 0 { 1920.0 } else { -1920.0 })
        .collect::<Vec<f32>>();
    for m in [1i64, 8, 87] {
        let input = MxArray::ones(&[1, m, cols], Some(DType::BFloat16)).unwrap();
        let output = projection.forward(&input).unwrap().to_float32().unwrap();
        assert_eq!(output.len() as i64, m * rows, "M={m}");
        for (row, got) in output.chunks_exact(rows as usize).enumerate() {
            assert_eq!(got, want.as_slice(), "M={m} input row {row}");
        }
    }

    // An untileable geometry fails loud rather than loading slower.
    let odd = MxArray::zeros(&[2, 128], Some(DType::BFloat16)).unwrap();
    let Err(err) = super::quantize_draft_weight(&odd, "odd") else {
        panic!("an untileable draft weight must be refused");
    };
    assert!(err.to_string().contains("N % 64 == 0"), "{err}");
}

#[test]
fn load_quantizes_every_draft_projection_and_keeps_the_selector_dense() {
    let config = checkpoint_inventory_config();
    let dir = std::env::temp_dir().join(format!(
        "mlx-dflash2-load-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": config.hidden_size,
            "intermediate_size": config.intermediate_size,
            "num_hidden_layers": config.num_hidden_layers,
            "num_target_layers": config.target_num_layers,
            "num_attention_heads": config.num_attention_heads,
            "num_key_value_heads": config.num_key_value_heads,
            "head_dim": config.head_dim,
            "vocab_size": config.vocab_size,
            "rms_norm_eps": config.rms_norm_eps,
            "max_position_embeddings": config.max_position_embeddings,
            "sliding_window": config.sliding_window,
            "layer_types": ["sliding_attention"],
            "rope_theta": config.rope_theta,
            "dflash_config": {
                "block_size": config.block_size + 1,
                "conv_group_size": config.conv_group_size,
                "conv_kernel_size": config.conv_kernel_size,
                "mask_token_id": config.mask_token_id,
                "selector_rank": config.selector_rank,
                "selector_top_k": config.selector_top_k,
                "target_layer_ids": config.target_layers,
            },
        })
        .to_string(),
    )
    .unwrap();
    let shapes = super::expected_tensor_shapes(&config);
    let mut tensors = shapes
        .iter()
        .map(|(name, shape)| {
            let array = MxArray::random_normal(shape, 0.0, 0.02, Some(DType::BFloat16)).unwrap();
            (name.clone(), array)
        })
        .collect::<std::collections::HashMap<_, _>>();
    mlx_core::utils::safetensors::save_safetensors(
        dir.join("model.safetensors"),
        &mut tensors,
        None,
    )
    .unwrap();
    let loaded = super::load_dflash2(&dir);
    std::fs::remove_dir_all(&dir).unwrap();
    let (model, bytes) = loaded.unwrap();

    let projection = |name: &str| -> bool {
        name == "fc.weight"
            || name.ends_with("_proj.weight")
            || name.ends_with(".kernel_projection.weight")
    };
    let packed_bytes = |elements: u64| elements / 2 + elements / 64 * 4;
    let mut expected_bytes = shapes
        .iter()
        .map(|(name, shape)| {
            let elements = shape.iter().product::<i64>() as u64;
            if projection(name) {
                // u32 codes at 4 bits plus bf16 scale and offset per 64.
                packed_bytes(elements)
            } else {
                elements * 2
            }
        })
        .sum::<u64>();
    // The merges follow the tiled contract: on a Metal host every
    // projection tiles, and on CUDA affine Q4/g64 draft projections also
    // merge rows, so q|k|v, gate|up and the cross-layer k|v (a second
    // resident copy of k/v) all exist.
    let merges_rows = mlx_core::models::quant_dispatch::kquant_tiled_enabled()
        || mlx_core::accelerator::cuda_ops_available();
    assert_eq!(model.context_kv.is_some(), merges_rows);
    assert_eq!(model.layers[0].attention.qkv_proj.is_some(), merges_rows);
    assert_eq!(model.layers[0].mlp.gate_up.is_some(), merges_rows);
    if model.context_kv.is_some() {
        let kv = (config.num_key_value_heads * config.head_dim * config.hidden_size) as u64;
        expected_bytes += 2 * packed_bytes(kv) * config.num_hidden_layers as u64;
    }
    assert_eq!(bytes, expected_bytes);
    assert_eq!(model.weight_bytes, expected_bytes);

    let hidden = config.hidden_size as i64;
    let intermediate = config.intermediate_size as i64;
    let attention = (config.num_attention_heads * config.head_dim) as i64;
    let kv = (config.num_key_value_heads * config.head_dim) as i64;
    let conv = (2 * config.conv_kernel_size * (config.hidden_size / config.conv_group_size)) as i64;
    let taps = config.target_layers.len() as i64;
    assert_q4_group64(&model.fc, hidden, hidden * taps, "fc");
    assert_eq!(model.layers.len(), 1);
    let layer = &model.layers[0];
    for (name, projection, rows, cols) in [
        ("q_proj", &layer.attention.q_proj, attention, hidden),
        ("k_proj", &layer.attention.k_proj, kv, hidden),
        ("v_proj", &layer.attention.v_proj, kv, hidden),
        ("o_proj", &layer.attention.o_proj, hidden, attention),
        ("gate_proj", &layer.mlp.gate_proj, intermediate, hidden),
        ("up_proj", &layer.mlp.up_proj, intermediate, hidden),
        ("down_proj", &layer.mlp.down_proj, hidden, intermediate),
        (
            "attention_conv",
            &layer.attention_conv.kernel_projection,
            conv,
            hidden,
        ),
        ("mlp_conv", &layer.mlp_conv.kernel_projection, conv, hidden),
    ] {
        assert_q4_group64(projection, rows, cols, name);
    }
    let selector = &model.selector.hidden_projection;
    assert!(matches!(selector, LinearProj::Standard(_)));
    assert_eq!(selector.get_weight().dtype().unwrap(), DType::BFloat16);
}

fn test_selector(vocab: usize, top_k: usize, rank: usize, hidden: usize) -> CandidateSelector {
    let normal = |rows: usize, cols: usize| {
        MxArray::random_normal(&[rows as i64, cols as i64], 0.0, 0.5, Some(DType::Float32)).unwrap()
    };
    CandidateSelector {
        predecessor_codebook: Embedding::from_weight(&normal(vocab, rank)).unwrap(),
        successor_codebook: Embedding::from_weight(&normal(vocab, rank)).unwrap(),
        hidden_projection: LinearProj::Standard(
            Linear::from_weights(&normal(rank, hidden), None).unwrap(),
        ),
        top_k,
        rank,
        vocab_size: vocab,
        valid_vocab_size: None,
        post_softcap: None,
    }
}

#[test]
#[ignore = "run with MLX_DFLASH2_SELECTOR_EDGES_FP32=1 to validate the opt-in production hook"]
fn selector_fp32_edges_hook_widens_native_bf16_unary() {
    assert_eq!(
        std::env::var("MLX_DFLASH2_SELECTOR_EDGES_FP32").as_deref(),
        Ok("1")
    );
    if !unsafe { mlx_sys::mlx_metal_is_available() } {
        return;
    }
    let mut selector = test_selector(32, 16, 256, 64);
    let predecessor = selector
        .predecessor_codebook
        .get_weight()
        .astype(DType::BFloat16)
        .unwrap();
    let successor = selector
        .successor_codebook
        .get_weight()
        .astype(DType::BFloat16)
        .unwrap();
    selector.predecessor_codebook = Embedding::from_weight(&predecessor).unwrap();
    selector.successor_codebook = Embedding::from_weight(&successor).unwrap();
    let candidates = MxArray::from_int32(
        &(0..112).map(|i| (i * 7 + 3) % 32).collect::<Vec<_>>(),
        &[1, 7, 16],
    )
    .unwrap();
    let unary = MxArray::random_normal(&[1, 7, 16], 0.0, 0.5, Some(DType::BFloat16)).unwrap();
    let hidden = MxArray::random_normal(&[7, 1, 256], 0.0, 0.5, Some(DType::BFloat16)).unwrap();
    let anchor = MxArray::from_int32(&[9], &[1]).unwrap();
    let widened = unary.astype(DType::Float32).unwrap();
    let expected = MxArray::from_handle(
        unsafe {
            mlx_sys::mlx_dflash2_selector_edges(
                candidates.as_raw_ptr(),
                widened.as_raw_ptr(),
                hidden.as_raw_ptr(),
                predecessor.as_raw_ptr(),
                successor.as_raw_ptr(),
                anchor.as_raw_ptr(),
                0.0,
            )
        },
        "test selector FP32 edges",
    )
    .unwrap();
    let actual = selector
        .edge_scores(&candidates, &unary, &hidden, &anchor, 7)
        .unwrap();
    let actual = actual.to_float32().unwrap();
    assert_eq!(actual.as_ref(), expected.to_float32().unwrap().as_ref());
    assert!(
        actual.iter().any(|v| v.to_bits() & 0xffff != 0),
        "native BF16 fallback would erase low score bits"
    );
}

fn direct_fused_greedy(candidates: &MxArray, scores: &MxArray) -> Option<Vec<i32>> {
    let metal = unsafe { mlx_sys::mlx_metal_is_available() };
    let cuda = mlx_core::accelerator::cuda_ops_available();
    if !metal && !cuda {
        return None;
    }
    let mut path = std::ptr::null_mut();
    let ok = if metal {
        unsafe {
            mlx_sys::mlx_dflash2_greedy_path(
                candidates.as_raw_ptr(),
                scores.as_raw_ptr(),
                &mut path,
            )
        }
    } else {
        unsafe {
            mlx_sys::mlx_dflash2_greedy_path_cuda(
                candidates.as_raw_ptr(),
                scores.as_raw_ptr(),
                &mut path,
            )
        }
    };
    assert!(ok);
    assert!(!path.is_null());
    let path = MxArray::from_handle(path, "test dflash2 greedy path").unwrap();
    Some(path.to_int32().unwrap().as_ref().to_vec())
}

fn lazy_greedy(
    selector: &CandidateSelector,
    candidates: &MxArray,
    scores: &MxArray,
    length: usize,
) -> Vec<i32> {
    selector
        .lazy_greedy_path(candidates, scores, length)
        .unwrap()
        .to_int32()
        .unwrap()
        .as_ref()
        .to_vec()
}

#[test]
fn fused_greedy_path_matches_lazy_random_and_branching_walks() {
    if !unsafe { mlx_sys::mlx_metal_is_available() } && !mlx_core::accelerator::cuda_ops_available()
    {
        eprintln!("skipping: fused DFlash2 greedy path needs a supported GPU");
        return;
    }
    for top_k in [4usize, 16] {
        let selector = test_selector(32, top_k, 4, 4);
        for length in 1usize..=8 {
            let candidate_values = (0..length * top_k)
                .map(|i| 10_000 + i as i32)
                .collect::<Vec<_>>();
            let candidates =
                MxArray::from_int32(&candidate_values, &[1, length as i64, top_k as i64]).unwrap();

            // Finite random scores cover arbitrary predecessor-dependent
            // routes. Exact output indices, not score tolerances, are the
            // contract under test.
            let random_scores = MxArray::random_normal(
                &[length as i64, top_k as i64, top_k as i64],
                0.0,
                1.0,
                Some(DType::Float32),
            )
            .unwrap();
            assert_eq!(
                direct_fused_greedy(&candidates, &random_scores).unwrap(),
                lazy_greedy(&selector, &candidates, &random_scores, length),
                "random L={length} K={top_k}",
            );

            // Each predecessor row deliberately has a different winner;
            // a kernel that forgets to feed the prior selection into the
            // next position fails this expected path.
            let mut branching = vec![-100.0f32; length * top_k * top_k];
            for position in 0..length {
                for predecessor in 0..top_k {
                    let winner = (predecessor * 3 + position * 5 + 1) % top_k;
                    let row = (position * top_k + predecessor) * top_k;
                    branching[row + winner] = 100.0 + position as f32;
                }
            }
            let scores =
                MxArray::from_float32(&branching, &[length as i64, top_k as i64, top_k as i64])
                    .unwrap();
            let mut predecessor = 0usize;
            let mut expected = Vec::with_capacity(length);
            for position in 0..length {
                predecessor = (predecessor * 3 + position * 5 + 1) % top_k;
                expected.push(candidate_values[position * top_k + predecessor]);
            }
            assert_eq!(
                direct_fused_greedy(&candidates, &scores).unwrap(),
                expected,
                "branching L={length} K={top_k}",
            );
        }
    }
}

#[test]
fn fused_greedy_path_matches_lazy_ties_infinities_signed_zero_and_nan() {
    if !unsafe { mlx_sys::mlx_metal_is_available() } && !mlx_core::accelerator::cuda_ops_available()
    {
        eprintln!("skipping: fused DFlash2 greedy path needs a supported GPU");
        return;
    }
    for top_k in [4usize, 16] {
        let length = 12usize;
        let selector = test_selector(32, top_k, 4, 4);
        let candidate_values = (0..length * top_k)
            .map(|i| 20_000 + i as i32)
            .collect::<Vec<_>>();
        let candidates =
            MxArray::from_int32(&candidate_values, &[1, length as i64, top_k as i64]).unwrap();
        let mut values = vec![f32::NEG_INFINITY; length * top_k * top_k];
        for position in 0..length {
            for predecessor in 0..top_k {
                let row = (position * top_k + predecessor) * top_k;
                match position % 7 {
                    0 => {
                        values[row + 1] = 7.0;
                        values[row + top_k - 2] = 7.0; // last equal max wins
                    }
                    1 => {
                        // IEEE `>` treats both zero signs as equal, so a
                        // trailing -0.0 must beat an earlier +0.0 under
                        // the reversed last-maximum walk. `total_cmp`
                        // would choose the +0.0 and is deliberately not
                        // the device argmax contract exercised here.
                        values[row..row + top_k].fill(-0.0);
                        values[row + 1] = 0.0;
                    }
                    2 => {
                        // A NaN beats every number, and the reverse walk
                        // meets the last NaN slot first.
                        values[row..row + top_k].fill(f32::NAN);
                        values[row] = 3.0;
                        values[row + top_k / 2] = 3.0;
                    }
                    3 => values[row..row + top_k].fill(f32::NAN),
                    4 => {
                        values[row + 1] = f32::INFINITY;
                        values[row + top_k - 2] = f32::INFINITY;
                    }
                    5 => {
                        // The walk meets 9.0 before the one NaN; the NaN
                        // still wins.
                        values[row + 1] = f32::NAN;
                        values[row + top_k - 1] = 9.0;
                    }
                    _ => {
                        // Leave the row entirely -inf: no value exceeds
                        // the initial -inf, so the reverse walk retains
                        // the final slot.
                    }
                }
            }
        }
        let scores =
            MxArray::from_float32(&values, &[length as i64, top_k as i64, top_k as i64]).unwrap();
        let expected_slots = [
            top_k - 2,
            top_k - 1,
            top_k - 1,
            top_k - 1,
            top_k - 2,
            1,
            top_k - 1,
        ]
        .into_iter()
        .cycle()
        .take(length)
        .collect::<Vec<_>>();
        let expected = expected_slots
            .iter()
            .enumerate()
            .map(|(position, &slot)| candidate_values[position * top_k + slot])
            .collect::<Vec<_>>();
        let fused = direct_fused_greedy(&candidates, &scores).unwrap();
        assert_eq!(fused, expected, "special values K={top_k}");
        assert_eq!(
            fused,
            lazy_greedy(&selector, &candidates, &scores, length),
            "device argmax semantics K={top_k}",
        );
    }
}

#[test]
fn fused_greedy_path_accepts_noncontiguous_views() {
    if !unsafe { mlx_sys::mlx_metal_is_available() } && !mlx_core::accelerator::cuda_ops_available()
    {
        eprintln!("skipping: fused DFlash2 greedy path needs a supported GPU");
        return;
    }
    let (length, top_k) = (7usize, 16usize);
    let selector = test_selector(32, top_k, 4, 4);
    let candidates = MxArray::from_int32(
        &(0..length * top_k).map(|i| i as i32).collect::<Vec<_>>(),
        &[1, top_k as i64, length as i64],
    )
    .unwrap()
    .transpose(Some(&[0, 2, 1]))
    .unwrap();
    let scores = MxArray::random_normal(
        &[top_k as i64, length as i64, top_k as i64],
        0.0,
        1.0,
        Some(DType::Float32),
    )
    .unwrap()
    .transpose(Some(&[1, 0, 2]))
    .unwrap();
    assert_eq!(
        direct_fused_greedy(&candidates, &scores).unwrap(),
        lazy_greedy(&selector, &candidates, &scores, length),
    );
}

#[test]
fn fused_greedy_confidence_matches_selected_softmax_probability() {
    if !unsafe { mlx_sys::mlx_metal_is_available() } && !mlx_core::accelerator::cuda_ops_available()
    {
        return;
    }
    let (length, top_k) = (7usize, 16usize);
    let selector = test_selector(32, top_k, 4, 4);
    let candidates = MxArray::from_int32(
        &(0..length * top_k).map(|i| i as i32).collect::<Vec<_>>(),
        &[1, length as i64, top_k as i64],
    )
    .unwrap();
    let scores = MxArray::random_normal(
        &[length as i64, top_k as i64, top_k as i64],
        0.0,
        2.0,
        Some(DType::Float32),
    )
    .unwrap();
    let score_values = scores.to_float32().unwrap().to_vec();
    let (path, confidence) = selector
        .fused_greedy_path_confidence(&candidates, &scores)
        .unwrap();
    MxArray::eval_arrays(&[&path, &confidence]).unwrap();
    assert_eq!(
        path.to_int32().unwrap().as_ref(),
        lazy_greedy(&selector, &candidates, &scores, length)
    );
    let actual = confidence.to_float32().unwrap();
    let mut predecessor = 0usize;
    for position in 0..length {
        let row = (position * top_k + predecessor) * top_k;
        let mut selected = top_k - 1;
        let mut best = f32::NEG_INFINITY;
        for candidate in (0..top_k).rev() {
            let value = score_values[row + candidate];
            if (!best.is_nan() && value.is_nan()) || value > best {
                best = value;
                selected = candidate;
            }
        }
        let normalizer = (0..top_k)
            .map(|candidate| (score_values[row + candidate] - best).exp())
            .sum::<f32>();
        let expected = 1.0 / normalizer;
        assert!(
            (actual[position] - expected).abs() <= 2e-6 * expected.max(1.0),
            "confidence position {position}: {} vs {expected}",
            actual[position]
        );
        predecessor = selected;
    }
}

#[test]
fn fused_greedy_path_ffi_rejects_malformed_inputs() {
    let good_candidates = MxArray::from_int32(&[0; 8], &[1, 2, 4]).unwrap();
    let good_scores = MxArray::from_float32(&[0.0; 32], &[2, 4, 4]).unwrap();
    let bad_candidate_dtype = MxArray::from_float32(&[0.0; 8], &[1, 2, 4]).unwrap();
    let bad_score_dtype = good_scores.astype(DType::BFloat16).unwrap();
    let wrong_length = MxArray::from_float32(&[0.0; 16], &[1, 4, 4]).unwrap();
    let nonsquare = MxArray::from_float32(&[0.0; 40], &[2, 4, 5]).unwrap();
    for (candidates, scores) in [
        (&bad_candidate_dtype, &good_scores),
        (&good_candidates, &bad_score_dtype),
        (&good_candidates, &wrong_length),
        (&good_candidates, &nonsquare),
    ] {
        let mut path = std::ptr::null_mut();
        assert!(!unsafe {
            mlx_sys::mlx_dflash2_greedy_path(
                candidates.as_raw_ptr(),
                scores.as_raw_ptr(),
                &mut path,
            )
        });
        assert!(path.is_null());
    }
    assert!(!unsafe {
        mlx_sys::mlx_dflash2_greedy_path(
            good_candidates.as_raw_ptr(),
            good_scores.as_raw_ptr(),
            std::ptr::null_mut(),
        )
    });
}

/// Diagnostic only: isolates the terminal device-resident predecessor walk
/// at the production DFlash2 shape. Each timed iteration constructs a fresh
/// graph, evaluates it, and reads the path; shared inputs are materialized
/// before warmup. Alternating batches limit order/thermal bias. This prints
/// observations and deliberately asserts no timing threshold.
#[test]
#[ignore = "diagnostic GPU timing; run manually on an idle machine"]
fn benchmark_fused_greedy_path_vs_lazy_graph() {
    if !unsafe { mlx_sys::mlx_metal_is_available() } && !mlx_core::accelerator::cuda_ops_available()
    {
        eprintln!("skipping: DFlash2 greedy-path benchmark needs a supported GPU");
        return;
    }
    const LENGTH: usize = 7;
    const TOP_K: usize = 16;
    const BATCH_ITERS: usize = 50;
    const SAMPLES: usize = 12;
    let selector = test_selector(32, TOP_K, 4, 4);
    let candidates = MxArray::from_int32(
        &(0..LENGTH * TOP_K).map(|i| i as i32).collect::<Vec<_>>(),
        &[1, LENGTH as i64, TOP_K as i64],
    )
    .unwrap();
    let scores = MxArray::random_normal(
        &[LENGTH as i64, TOP_K as i64, TOP_K as i64],
        0.0,
        1.0,
        Some(DType::Float32),
    )
    .unwrap();
    MxArray::eval_arrays(&[&candidates, &scores]).unwrap();

    let expected = lazy_greedy(&selector, &candidates, &scores, LENGTH);
    assert_eq!(direct_fused_greedy(&candidates, &scores).unwrap(), expected);
    for _ in 0..3 {
        assert_eq!(
            lazy_greedy(&selector, &candidates, &scores, LENGTH),
            expected
        );
        assert_eq!(direct_fused_greedy(&candidates, &scores).unwrap(), expected);
    }

    let measure = |fused: bool| {
        let start = std::time::Instant::now();
        for _ in 0..BATCH_ITERS {
            let path = if fused {
                direct_fused_greedy(&candidates, &scores).unwrap()
            } else {
                lazy_greedy(&selector, &candidates, &scores, LENGTH)
            };
            std::hint::black_box(path);
        }
        start.elapsed().as_secs_f64() * 1e6 / BATCH_ITERS as f64
    };
    let (mut lazy_us, mut fused_us) = (Vec::with_capacity(SAMPLES), Vec::with_capacity(SAMPLES));
    for sample in 0..SAMPLES {
        let (lazy, fused) = if sample % 2 == 0 {
            (measure(false), measure(true))
        } else {
            let fused = measure(true);
            (measure(false), fused)
        };
        lazy_us.push(lazy);
        fused_us.push(fused);
        eprintln!("[greedy-path] sample={sample} lazy={lazy:.2}us fused={fused:.2}us");
    }
    eprintln!("[greedy-path] lazy_us={lazy_us:?} fused_us={fused_us:?}");
}

#[test]
fn selector_device_walk_matches_host_greedy_walk() {
    let (vocab, top_k, rank, hidden, len) = (32usize, 4usize, 8usize, 8usize, 6i64);
    let selector = test_selector(vocab, top_k, rank, hidden);
    let hidden =
        MxArray::random_normal(&[1, len, hidden as i64], 0.0, 1.0, Some(DType::Float32)).unwrap();
    let logits =
        MxArray::random_normal(&[1, len, vocab as i64], 0.0, 1.0, Some(DType::Float32)).unwrap();

    let (host_path, _) = selector
        .select(&hidden, &logits, 3, 0.0, false, None, &mut rand::rng())
        .expect("host select");
    let SelectorPath::Host(host_ids) = host_path else {
        panic!("host walk must return host ids");
    };
    let (device_path, sparse) = selector
        .select(&hidden, &logits, 3, 0.0, true, None, &mut rand::rng())
        .expect("device select");
    assert!(sparse.is_empty(), "greedy device walk emits no sparse rows");
    let SelectorPath::Device(ids) = device_path else {
        panic!("greedy device walk must return device ids");
    };
    let device_ids: Vec<i32> = ids.to_int32().unwrap().as_ref().to_vec();
    assert_eq!(device_ids, host_ids);
}

/// Zeroing the hidden projection zeroes the edge term, so every top-k
/// score row degenerates to the unary logits and duplicate maxima become
/// EXACT f32 ties. The host walk's `max_by` keeps the last maximum; the
/// device walk must agree (reversed argmax), or the greedy proposal path
/// would silently diverge on ties.
#[test]
fn selector_device_walk_matches_host_last_max_on_ties() {
    let (vocab, top_k, rank, hidden, len) = (16usize, 4usize, 4usize, 4usize, 4i64);
    let mut selector = test_selector(vocab, top_k, rank, hidden);
    selector.hidden_projection = LinearProj::Standard(
        Linear::from_weights(
            &MxArray::zeros(&[rank as i64, hidden as i64], Some(DType::Float32)).unwrap(),
            None,
        )
        .unwrap(),
    );
    let hidden = MxArray::zeros(&[1, len, hidden as i64], Some(DType::Float32)).unwrap();
    // Two equal maxima inside the top-4 of every row: ties at different
    // candidate slots always discriminate first- vs last-max policies.
    let row: Vec<f32> = (0..vocab)
        .map(|i| {
            if i == 5 || i == 9 {
                2.0
            } else {
                i as f32 * 0.1
            }
        })
        .collect();
    let flat = row.repeat(len as usize);
    let logits = MxArray::from_float32(&flat, &[1, len, vocab as i64]).unwrap();

    let (host_path, _) = selector
        .select(&hidden, &logits, 0, 0.0, false, None, &mut rand::rng())
        .unwrap();
    let SelectorPath::Host(host_ids) = host_path else {
        panic!("host walk must return host ids");
    };
    let (device_path, _) = selector
        .select(&hidden, &logits, 0, 0.0, true, None, &mut rand::rng())
        .unwrap();
    let SelectorPath::Device(ids) = device_path else {
        panic!("greedy device walk must return device ids");
    };
    let device_ids: Vec<i32> = ids.to_int32().unwrap().as_ref().to_vec();
    assert_eq!(device_ids, host_ids);
    assert!(
        device_ids.iter().all(|&id| id == 5 || id == 9),
        "tie rows must select one of the tied maxima, got {device_ids:?}"
    );
}

#[test]
fn fused_topk16_rejects_empty_and_undersized_shapes() -> napi::Result<()> {
    // Rejected before shader construction or evaluation, including zero
    // vocabulary (which must not reach the row-count division).
    for shape in [[1, 2, 0], [1, 0, 16], [1, 2, 15]] {
        let logits = MxArray::zeros(&shape, Some(DType::Float32))?;
        let mut ids = logits.as_raw_ptr();
        let mut values = logits.as_raw_ptr();
        assert!(!unsafe {
            mlx_sys::mlx_dflash2_topk16(logits.as_raw_ptr(), &mut ids, &mut values)
        });
        assert!(ids.is_null() && values.is_null());
    }
    Ok(())
}

/// The sharded top-16 kernel must return exactly the argpartition
/// candidate SET per row — same ids, matching logits values, ascending
/// value order. Called through the FFI directly so the test can never
/// pass vacuously on the fallback path.
#[test]
fn fused_topk16_matches_argpartition_candidate_set() {
    if !unsafe { mlx_sys::mlx_metal_is_available() } {
        eprintln!("SKIP fused topk16 parity: Metal backend unavailable");
        return;
    }
    // 248320 is the vocabulary in both the target GGUF text config and
    // its DFlash2 companion. Two rows bound each fixture below 2 MiB of
    // host logits while covering the production BF16 specialization.
    const ROWS: usize = 2;
    for (dtype, vocab) in [
        (DType::Float32, 8192_i64),
        (DType::BFloat16, 248320),
        (DType::Float16, 248320),
    ] {
        let logits = if dtype == DType::Float32 {
            MxArray::random_normal(&[1, ROWS as i64, vocab], 0.0, 1.0, Some(dtype)).unwrap()
        } else {
            let mut data = (0..ROWS * vocab as usize)
                .map(|i| -1.0 - (i % 97) as f32)
                .collect::<Vec<_>>();
            // Distinct exactly representable winners avoid BF16/F16
            // cutoff ties and exercise every scan shard.
            for row in 0..ROWS {
                for rank in 0..16usize {
                    let token = rank * (vocab as usize / 16) + row * 13 + 5;
                    data[row * vocab as usize + token] = (rank + 1) as f32;
                }
            }
            MxArray::from_float32(&data, &[1, ROWS as i64, vocab])
                .unwrap()
                .astype(dtype)
                .unwrap()
        };
        let mut ids = std::ptr::null_mut();
        let mut values = std::ptr::null_mut();
        let status =
            unsafe { mlx_sys::mlx_dflash2_topk16_test(logits.as_raw_ptr(), &mut ids, &mut values) };
        if status == 0 {
            assert!(ids.is_null() && values.is_null());
            eprintln!(
                "SKIP fused topk16 parity dtype={dtype:?} vocab={vocab}: valid fixture \
                     is unsupported by pipeline SIMD/threadgroup/shared-memory capabilities"
            );
            continue;
        }
        assert_eq!(
            status, 1,
            "fused topk16 construction/preflight failed for dtype={dtype:?} vocab={vocab}; \
                 see native error"
        );
        let ids = MxArray::from_handle(ids, "topk16 ids").unwrap();
        let values = MxArray::from_handle(values, "topk16 values").unwrap();
        let ids: Vec<i32> = ids.to_int32().unwrap().as_ref().to_vec();
        let values: Vec<f32> = values.to_float32().unwrap().as_ref().to_vec();
        let logits_f: Vec<f32> = logits
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .as_ref()
            .to_vec();

        let reference = logits
            .argpartition(-16, Some(-1))
            .unwrap()
            .slice_axis(2, vocab - 16, vocab)
            .unwrap();
        let ref_ids: Vec<i32> = reference.to_int32().unwrap().as_ref().to_vec();

        for row in 0..ROWS {
            let mine = &ids[row * 16..(row + 1) * 16];
            let mine_v = &values[row * 16..(row + 1) * 16];
            let theirs = &ref_ids[row * 16..(row + 1) * 16];
            let mut a = mine.to_vec();
            let mut b = theirs.to_vec();
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(
                a, b,
                "dtype={dtype:?} vocab={vocab} row={row}: candidate sets differ"
            );
            assert!(
                mine_v.windows(2).all(|w| w[0] <= w[1]),
                "dtype={dtype:?} vocab={vocab} row={row}: values not ascending: {mine_v:?}"
            );
            for (i, (&id, &v)) in mine.iter().zip(mine_v.iter()).enumerate() {
                assert!(
                    id >= 0 && (id as i64) < vocab,
                    "dtype={dtype:?} vocab={vocab} row={row} slot={i}: bad id {id}"
                );
                let expected = logits_f[row * vocab as usize + id as usize];
                assert_eq!(v, expected, "row {row} slot {i}: value mismatch");
            }
        }
        eprintln!(
            "PASS fused topk16 parity: native scan+merge ran for {ROWS} rows, \
                 dtype={dtype:?}, vocab={vocab}"
        );
    }
}

#[test]
fn cuda_topk16_matches_argpartition_candidate_set() {
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    const ROWS: usize = 3;
    const VOCAB: i64 = 257;
    let mut data = (0..ROWS * VOCAB as usize)
        .map(|i| -1.0 - (i % 97) as f32)
        .collect::<Vec<_>>();
    for row in 0..ROWS {
        for rank in 0..16usize {
            let token = rank * 16 + row + 1;
            data[row * VOCAB as usize + token] = (rank + 1) as f32;
        }
    }
    let logits = MxArray::from_float32(&data, &[1, ROWS as i64, VOCAB])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let mut ids = std::ptr::null_mut();
    let mut values = std::ptr::null_mut();
    let status =
        unsafe { mlx_sys::mlx_dflash2_topk16_cuda(logits.as_raw_ptr(), &mut ids, &mut values) };
    assert_eq!(status, 1);
    let ids = MxArray::from_handle(ids, "CUDA topk16 ids").unwrap();
    let values = MxArray::from_handle(values, "CUDA topk16 values").unwrap();
    let ids: Vec<i32> = ids.to_int32().unwrap().as_ref().to_vec();
    let values: Vec<f32> = values.to_float32().unwrap().as_ref().to_vec();
    let reference = logits
        .argpartition(-16, Some(-1))
        .unwrap()
        .slice_axis(2, VOCAB - 16, VOCAB)
        .unwrap();
    let ref_ids: Vec<i32> = reference.to_int32().unwrap().as_ref().to_vec();
    let logits_f: Vec<f32> = logits
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .as_ref()
        .to_vec();
    for row in 0..ROWS {
        let mine = &ids[row * 16..(row + 1) * 16];
        let mine_v = &values[row * 16..(row + 1) * 16];
        let theirs = &ref_ids[row * 16..(row + 1) * 16];
        let mut a = mine.to_vec();
        let mut b = theirs.to_vec();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b, "row {row}: candidate sets differ");
        assert!(mine_v.windows(2).all(|w| w[0] <= w[1]));
        for (&id, &value) in mine.iter().zip(mine_v.iter()) {
            assert!(id >= 0 && i64::from(id) < VOCAB);
            assert_eq!(value, logits_f[row * VOCAB as usize + id as usize]);
        }
    }
}

/// `record_only` advances logical length and provenance identically to
/// `append` — just without the (dead) K/V write. The `logical_len ==
/// token_history.len()` invariant is what `append` validates on the next
/// retained segment.
#[test]
fn record_only_advances_context_without_kv() {
    let config = DFlash2Config {
        block_size: 7,
        mask_token_id: 0,
        target_layers: vec![0],
        target_num_layers: Some(1),
        hidden_size: 8,
        intermediate_size: 16,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 4,
        vocab_size: 32,
        rms_norm_eps: 1e-5,
        max_position_embeddings: 128,
        sliding_window: 8,
        is_causal: false,
        conv_group_size: 1,
        conv_kernel_size: 2,
        selector_rank: 4,
        selector_top_k: 4,
        rope_theta: 10_000.0,
        final_logit_softcapping: None,
        selector_softcap_mode: None,
        valid_vocab_size: None,
        capture_final_norm: None,
        embedding_normalization: None,
    };
    let mut context = DFlash2ContextCache::new(&config);
    context.record_only(&[10, 11, 12]).unwrap();
    context.record_only(&[13, 14]).unwrap();
    assert_eq!(context.logical_len(), 5);
    assert_eq!(context.token_history(), &[10, 11, 12, 13, 14]);
}

#[test]
fn block_has_one_anchor_and_mask_rows() {
    assert_eq!(
        parallel_query_ids(7, 248_070, 3),
        vec![7, 248_070, 248_070, 248_070]
    );
}

#[test]
fn selector_softmax_is_normalized_and_temperature_scaled() {
    let probs = normalized_selector_probs(&[0.0, 1.0, 2.0], 0.5).expect("selector probs");
    assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!(probs[2] > probs[1] && probs[1] > probs[0]);
}

#[test]
fn fused_convolve_matches_elementwise_chain() {
    use super::GroupedDynamicCausalConv;
    if !unsafe { mlx_sys::mlx_metal_is_available() } {
        eprintln!("skipping: fused conv requires a Metal back-end");
        return;
    }
    let (hidden_size, group_size, kernel_size) = (64usize, 16i64, 2usize);
    let groups = hidden_size / group_size as usize;
    let conv = GroupedDynamicCausalConv {
        base_kernel: MxArray::random_normal(
            &[2, kernel_size as i64, hidden_size as i64],
            0.0,
            0.5,
            Some(DType::BFloat16),
        )
        .expect("base"),
        kernel_projection: LinearProj::Standard(
            Linear::from_weights(
                &MxArray::zeros(
                    &[2 * kernel_size as i64 * groups as i64, hidden_size as i64],
                    Some(DType::BFloat16),
                )
                .expect("proj weight"),
                None,
            )
            .expect("proj"),
        ),
        kernel_size,
        group_size: group_size as usize,
    };
    for length in [1i64, 5, 33] {
        let hidden = MxArray::random_normal(
            &[1, length, hidden_size as i64],
            0.0,
            1.0,
            Some(DType::BFloat16),
        )
        .expect("hidden");
        let dynamic = MxArray::random_normal(
            &[1, length, 2, kernel_size as i64, groups as i64],
            0.0,
            0.5,
            Some(DType::BFloat16),
        )
        .expect("dynamic");
        for side in [0usize, 1] {
            let fused = conv
                .fused_convolve(&hidden, &dynamic, side)
                .expect("fused conv must accept well-formed bf16 inputs");
            let reference = conv
                .convolve_elementwise(&hidden, &dynamic, side)
                .expect("reference conv");
            let max_abs = fused
                .sub(&reference)
                .and_then(|d| d.abs())
                .and_then(|d| d.astype(DType::Float32))
                .and_then(|d| d.reshape(&[-1]))
                .and_then(|d| d.max(Some(&[0]), Some(false)))
                .expect("diff");
            max_abs.eval();
            assert_eq!(
                max_abs.item_at_float32(0).expect("item"),
                0.0,
                "fused conv diverged at L={length} side={side}"
            );
        }
    }
}

#[test]
#[ignore = "requires the external 3.6 GB DFlash2 checkpoint"]
fn loads_real_qwen38_dflash2_checkpoint_strictly() {
    let path =
        std::env::var("MLX_TEST_QWEN38_DFLASH2_PATH").expect("set MLX_TEST_QWEN38_DFLASH2_PATH");
    let (model, bytes) = super::load_dflash2(std::path::Path::new(&path))
        .expect("real DFlash2 checkpoint must load");
    assert_eq!(model.config.block_size, 7);
    assert_eq!(model.config.target_layers, vec![5, 19, 33, 47, 61]);
    // Q4/group64 projections: ~1.27 GB resident versus 3.85 GB bf16
    // and ~2.17 GB at Q8/group64, plus the cross-layer k|v copy.
    assert!(
        bytes > 1_000_000_000 && bytes < 1_500_000_000,
        "resident draft bytes {bytes}"
    );
    // Every projection of the published geometry tiles (hidden 5120,
    // 32/8 heads of 128, intermediate 17408, fc K = 25600, conv N =
    // 1280) and the merges follow.
    let tiled = mlx_core::models::quant_dispatch::kquant_tiled_enabled();
    assert_q4_group64(&model.fc, 5120, 25600, "fc");
    for layer in &model.layers {
        assert_eq!(layer.attention.qkv_proj.is_some(), tiled, "q|k|v merge");
        assert_eq!(layer.mlp.gate_up.is_some(), tiled, "gate|up merge");
        assert_q4_group64(&layer.attention.o_proj, 5120, 4096, "o_proj");
        assert_q4_group64(&layer.mlp.down_proj, 5120, 17408, "down_proj");
        assert_q4_group64(
            &layer.attention_conv.kernel_projection,
            1280,
            5120,
            "attention_conv",
        );
    }
    assert_eq!(model.context_kv.is_some(), tiled, "cross-layer k|v merge");
}

fn three_layer_tiny_draft() -> super::DFlash2Model {
    let target = mlx_core::models::qwen3_5::config::Qwen3_5Config {
        rope_scaling: None,
        qwen35_gguf_gdn_layout: None,
        kv_format: None,
        vocab_size: 32,
        hidden_size: 64,
        num_layers: 4,
        num_heads: 4,
        num_kv_heads: 2,
        intermediate_size: 128,
        rms_norm_eps: 1e-6,
        head_dim: 16,
        tie_word_embeddings: true,
        attention_bias: false,
        max_position_embeddings: 256,
        pad_token_id: 0,
        eos_token_id: 1,
        bos_token_id: 2,
        linear_num_value_heads: 2,
        linear_num_key_heads: 2,
        linear_key_head_dim: 16,
        linear_value_head_dim: 16,
        linear_conv_kernel_dim: 4,
        full_attention_interval: 2,
        partial_rotary_factor: 0.25,
        rope_theta: 10_000.0,
        paged_cache_memory_mb: None,
        paged_block_size: None,
        n_mtp_layers: 0,
    };
    unsafe { mlx_sys::mlx_seed(0xDF1A_5A11) };
    let mut model = super::tiny_dflash2_model_for_stepper_test(&target).unwrap();
    for _ in 0..2 {
        let extra = super::tiny_dflash2_model_for_stepper_test(&target).unwrap();
        model.layers.extend(extra.layers);
    }
    model.config.num_hidden_layers = model.layers.len();
    // Non-unit norm weights so a skipped or misplaced norm changes bits.
    for layer in &mut model.layers {
        for norm in [&mut layer.input_norm, &mut layer.post_attention_norm] {
            norm.set_weight(
                &MxArray::random_normal(&[64], 1.0, 0.2, Some(DType::BFloat16)).unwrap(),
            )
            .unwrap();
        }
    }
    model
        .norm
        .set_weight(&MxArray::random_normal(&[64], 1.0, 0.2, Some(DType::BFloat16)).unwrap())
        .unwrap();
    model
}

/// The draft forward as it was before residual sums moved into the next
/// norm and before the sliding mask was shared: plain adds, separate
/// norms and a mask built per layer.
fn reference_forward_hidden(
    model: &super::DFlash2Model,
    embedding: &Embedding,
    block_ids: &MxArray,
    query_base: i32,
    context: &super::DFlash2ContextCache,
) -> MxArray {
    let mut hidden = embedding.forward(block_ids).unwrap();
    for (index, layer) in model.layers.iter().enumerate() {
        let cached = context.layers[index].view();
        let live_len = cached
            .as_ref()
            .map(|(keys, _)| keys.shape_at(2).unwrap())
            .unwrap_or(0) as i32;
        let context_base = context.logical_len.saturating_sub(live_len);
        let residual = hidden.clone();
        let (prepared, dynamic) = layer
            .attention_conv
            .prepare(&layer.input_norm.forward(&hidden).unwrap())
            .unwrap();
        let mut fresh = None;
        // The pre-window path: the block's K/V concatenated after a copy
        // of the context, the three projections and the four-op
        // norm/rope chain.
        let attention = &layer.attention;
        let (batch, seq) = (prepared.shape_at(0).unwrap(), prepared.shape_at(1).unwrap());
        let queries = attention
            .q_proj
            .forward(&prepared)
            .unwrap()
            .reshape(&[batch, seq, attention.num_heads, attention.head_dim])
            .unwrap();
        let queries = attention
            .rope
            .forward(
                &attention
                    .q_norm
                    .forward(&queries)
                    .unwrap()
                    .transpose(Some(&[0, 2, 1, 3]))
                    .unwrap(),
                Some(query_base),
            )
            .unwrap();
        let (block_keys, block_values) = attention.project_context(&prepared, query_base).unwrap();
        let (keys, values, key_base) = match &cached {
            Some((context_keys, context_values)) => (
                MxArray::concatenate(context_keys, &block_keys, 2).unwrap(),
                MxArray::concatenate(context_values, &block_values, 2).unwrap(),
                context_base,
            ),
            None => (block_keys, block_values, query_base),
        };
        let attention = attention
            .attend(
                &queries,
                &keys,
                &values,
                key_base,
                query_base,
                model.config.sliding_window as i64,
                &mut fresh,
            )
            .unwrap();
        hidden = residual
            .add(&layer.attention_conv.finish(&attention, &dynamic).unwrap())
            .unwrap();
        let (prepared, dynamic) = layer
            .mlp_conv
            .prepare(&layer.post_attention_norm.forward(&hidden).unwrap())
            .unwrap();
        hidden = hidden
            .add(
                &layer
                    .mlp_conv
                    .finish(&layer.mlp.forward(&prepared, 8).unwrap(), &dynamic)
                    .unwrap(),
            )
            .unwrap();
    }
    model.norm.forward(&hidden).unwrap()
}

#[test]
#[ignore = "run with MLX_DFLASH2_ATTENTION_NAX=1 to validate the production attention hook"]
fn draft_tensor_attention_serves_fused_query_layout_and_shared_hook() {
    assert_eq!(
        std::env::var("MLX_DFLASH2_ATTENTION_NAX").as_deref(),
        Ok("1")
    );
    if !unsafe { mlx_sys::mlx_metal_is_nax_available() } {
        return;
    }
    use super::DFlash2Attention;
    use mlx_core::nn::{Linear, RMSNorm, RoPE};
    let unused = || {
        LinearProj::Standard(
            Linear::from_weights(
                &MxArray::zeros(&[1, 1], Some(DType::BFloat16)).unwrap(),
                None,
            )
            .unwrap(),
        )
    };
    let norm = || {
        RMSNorm::from_weight(
            &MxArray::ones(&[128], Some(DType::BFloat16)).unwrap(),
            Some(1e-6),
        )
        .unwrap()
    };
    let attention = DFlash2Attention {
        tensor_attention_enabled: true,
        q_proj: unused(),
        k_proj: unused(),
        v_proj: unused(),
        o_proj: LinearProj::Standard(
            Linear::from_weights(
                &MxArray::random_normal(&[4, 4096], 0.0, 0.02, Some(DType::BFloat16)).unwrap(),
                None,
            )
            .unwrap(),
        ),
        qkv_proj: None,
        q_norm: norm(),
        k_norm: norm(),
        rope: RoPE::new(128, Some(false), Some(10_000_000.0), None),
        num_heads: 32,
        num_kv_heads: 8,
        head_dim: 128,
    };
    let packed = |heads| {
        MxArray::random_normal(&[1, 8, heads, 128], 0.0, 0.5, Some(DType::BFloat16)).unwrap()
    };
    let (queries, keys) = attention
        .fused_qk_norm_rope(&packed(32), &packed(8), 32768)
        .unwrap();
    let values = MxArray::random_normal(&[1, 8, 8, 128], 0.0, 0.5, Some(DType::BFloat16)).unwrap();
    let mut raw = std::ptr::null_mut();
    assert_eq!(
        unsafe {
            mlx_sys::mlx_dflash2_attention(
                queries.as_raw_ptr(),
                keys.as_raw_ptr(),
                values.as_raw_ptr(),
                std::ptr::null_mut(),
                1.0f32 / 128.0f32.sqrt(),
                &mut raw,
            )
        },
        1,
        "fused QK norm/RoPE outputs must satisfy the production tensor-op layout"
    );
    let raw = MxArray::from_handle(raw, "test draft tensor attention").unwrap();
    let expected = attention
        .o_proj
        .forward(
            &raw.transpose(Some(&[0, 2, 1, 3]))
                .unwrap()
                .reshape(&[1, 8, 4096])
                .unwrap(),
        )
        .unwrap();
    let actual = attention
        .attend_masked(&queries, &keys, &values, None)
        .unwrap();
    assert_eq!(bits(&actual), bits(&expected));
}

/// A draft at the published Qwen3.8 attention geometry (hidden 5120,
/// Host-deterministic BF16 bell-curve tensor generator (mean `mean`, std `std`),
/// completely immune to MLX global PRNG races across parallel `cargo test` threads.
fn det_bell_bf16(shape: &[i64], mean: f32, std: f32, seed: &std::cell::Cell<u64>) -> MxArray {
    let total = shape.iter().product::<i64>() as usize;
    let mut state = seed.get();
    let mut next_u = || -> f32 {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 40) as f32) * (1.0 / 16_777_216.0)
    };
    let scale = std * 3.0f32.sqrt();
    if shape.len() == 2 && total > 32_000_000 && shape[1] % 5 == 0 {
        let cols = shape[1] / 5;
        let chunk_len = (shape[0] * cols) as usize;
        let mut parts = Vec::with_capacity(5);
        let mut buf = Vec::with_capacity(chunk_len);
        for _ in 0..5 {
            buf.clear();
            for _ in 0..chunk_len {
                let g = (next_u() + next_u() + next_u() + next_u() - 2.0) * scale + mean;
                buf.push(g);
            }
            parts.push(
                MxArray::from_float32(&buf, &[shape[0], cols])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap(),
            );
        }
        seed.set(state);
        return MxArray::concatenate_many(parts.iter().collect(), Some(1)).unwrap();
    }
    let mut buf = Vec::with_capacity(total);
    for _ in 0..total {
        let g = (next_u() + next_u() + next_u() + next_u() - 2.0) * scale + mean;
        buf.push(g);
    }
    seed.set(state);
    MxArray::from_float32(&buf, shape)
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap()
}

fn bf16_ulp_diff(a: u16, b: u16) -> u32 {
    let to_ord = |bits: u16| -> i32 {
        if bits & 0x8000 != 0 {
            -(i32::from(bits & 0x7FFF))
        } else {
            i32::from(bits)
        }
    };
    to_ord(a).abs_diff(to_ord(b))
}

/// 32/8 heads of 128, affine Q4/g64 as `draft_linear` loads it) with
/// deterministic host-generated weights.
fn quantized_draft_model(layers: usize, intermediate: usize) -> super::DFlash2Model {
    use super::{DFlash2Attention, DFlash2Layer, DFlash2Mlp, GroupedDynamicCausalConv};
    use mlx_core::nn::{RMSNorm, RoPE};
    let (hidden, heads, kv_heads, head_dim) = (5120usize, 32i64, 8i64, 128i64);
    let eps = 1e-6;
    let seed =
        std::cell::Cell::new(0x51_0001_0001u64 ^ ((layers as u64) << 16) ^ intermediate as u64);
    let quantized = |input: usize, output: usize| -> LinearProj {
        let weight = det_bell_bf16(&[output as i64, input as i64], 0.0, 0.02, &seed);
        LinearProj::Quantized(super::quantize_draft_weight(&weight, "test").unwrap())
    };
    let norm = |size: i64| {
        RMSNorm::from_weight(&det_bell_bf16(&[size], 1.0, 0.2, &seed), Some(eps)).unwrap()
    };
    let conv = || GroupedDynamicCausalConv {
        base_kernel: det_bell_bf16(&[2, 2, hidden as i64], 0.0, 0.02, &seed),
        kernel_projection: quantized(hidden, 4 * (hidden / 16)),
        kernel_size: 2,
        group_size: 16,
    };
    let config = super::DFlash2Config {
        block_size: 7,
        mask_token_id: 0,
        target_layers: vec![1, 3],
        target_num_layers: Some(4),
        hidden_size: hidden,
        intermediate_size: intermediate,
        num_hidden_layers: layers,
        num_attention_heads: heads as usize,
        num_key_value_heads: kv_heads as usize,
        head_dim: head_dim as usize,
        vocab_size: 64,
        rms_norm_eps: eps,
        max_position_embeddings: 262_144,
        sliding_window: 2048,
        is_causal: false,
        conv_group_size: 16,
        conv_kernel_size: 2,
        selector_rank: 8,
        selector_top_k: 4,
        rope_theta: 10_000_000.0,
        final_logit_softcapping: None,
        selector_softcap_mode: None,
        valid_vocab_size: None,
        capture_final_norm: None,
        embedding_normalization: None,
    };
    let execution_policy = super::DraftExecutionPolicy::capture();
    super::DFlash2Model {
        execution_policy,
        fc: quantized(hidden * 2, hidden),
        hidden_norm: norm(hidden as i64),
        norm: norm(hidden as i64),
        selector: test_selector(64, 4, 8, hidden),
        mask_embedding: None,
        layers: (0..layers)
            .map(|_| DFlash2Layer {
                attention: DFlash2Attention {
                    tensor_attention_enabled: execution_policy.tensor_attention(),
                    q_proj: quantized(hidden, (heads * head_dim) as usize),
                    k_proj: quantized(hidden, (kv_heads * head_dim) as usize),
                    v_proj: quantized(hidden, (kv_heads * head_dim) as usize),
                    o_proj: quantized((heads * head_dim) as usize, hidden),
                    qkv_proj: None,
                    q_norm: norm(head_dim),
                    k_norm: norm(head_dim),
                    rope: RoPE::new(head_dim as i32, Some(false), Some(config.rope_theta), None),
                    num_heads: heads,
                    num_kv_heads: kv_heads,
                    head_dim,
                },
                mlp: DFlash2Mlp {
                    gate_proj: quantized(hidden, intermediate),
                    up_proj: quantized(hidden, intermediate),
                    down_proj: quantized(intermediate, hidden),
                    gate_up: None,
                },
                input_norm: norm(hidden as i64),
                post_attention_norm: norm(hidden as i64),
                attention_conv: conv(),
                mlp_conv: conv(),
            })
            .collect(),
        config,
        weight_bytes: 0,
        context_kv: None,
        fusion_fingerprint_32: std::sync::OnceLock::new(),
        compiled: super::CompiledDraft::default(),
    }
}

fn bits(array: &MxArray) -> Vec<u16> {
    array.eval();
    array.to_uint16_native().unwrap()
}

/// The merge gate admits K-quant projections (a tiled one only at whole
/// tile widths) and declines MLX's affine route and dense projections.
#[test]
fn merge_rows_gate_follows_the_packed_contract() {
    use super::kquant_rows_merge;
    use mlx_core::models::quantized_linear::QuantizedLinear;
    let packed = |mode: &str| {
        QuantizedLinear::new(
            MxArray::zeros(&[64, 32], Some(DType::Uint32)).unwrap(),
            MxArray::zeros(&[64, 4], Some(DType::BFloat16)).unwrap(),
            Some(MxArray::zeros(&[64, 4], Some(DType::BFloat16)).unwrap()),
            None,
            64,
            4,
            mode.to_string(),
        )
    };
    assert!(kquant_rows_merge(&packed("a4g64@t64"), &[64, 1024]));
    assert!(!kquant_rows_merge(&packed("a4g64@t64"), &[64, 96]));
    assert!(kquant_rows_merge(&packed("q4k@t64"), &[128]));
    assert!(!kquant_rows_merge(&packed("q4k"), &[64]));
    assert_eq!(
        kquant_rows_merge(&packed("affine"), &[64]),
        mlx_core::accelerator::cuda_ops_available()
    );
    assert!(!kquant_rows_merge(&packed("mxfp4"), &[64]));
}

/// The flat window holds exactly the newest `window` appended rows in
/// order through growth, reallocation and over-window appends, and
/// `with_block` presents the window followed by the block, bit for bit
/// like a concatenation — while the block rows it parks past the window
/// never leak into later views.
/// Rows appended in chunks of 1, 3 and 8 over three wraps of an
/// 8-slot ring, each row at slot p % 8: the live rows read in row order
/// equal the newest 7 rows of the whole stream, bit for bit; a gap
/// restarts the window.
/// Mutation RG1 (an append writes row p at slot (p + 1) % 8) → red.
#[test]
fn ring_after_n_cycles_holds_the_sliding_rows() {
    let (heads, dim, slots) = (2i64, 16i64, 8i64);
    let rows = |t: i64| {
        (
            MxArray::random_normal(&[1, heads, t, dim], 0.0, 1.0, Some(DType::BFloat16)).unwrap(),
            MxArray::random_normal(&[1, t, heads, dim], 0.0, 1.0, Some(DType::BFloat16))
                .unwrap()
                .transpose(Some(&[0, 2, 1, 3]))
                .unwrap(),
        )
    };
    let mut ring = super::DraftKvWindow::new(slots, 3);
    let mut all: Option<(MxArray, MxArray)> = None;
    let mut base = 0i64;
    for (append, t) in [1i64, 3, 8, 1, 3, 1, 8, 3, 3, 1, 1, 8, 3]
        .into_iter()
        .enumerate()
    {
        let (keys, values) = rows(t);
        ring.append(base, &keys, &values).unwrap();
        base += t;
        all = Some(match all {
            Some((k, v)) => (
                MxArray::concatenate(&k, &keys, 2).unwrap(),
                MxArray::concatenate(&v, &values, 2).unwrap(),
            ),
            None => (keys, values),
        });
        let (all_keys, all_values) = all.as_ref().unwrap();
        let n = all_keys.shape_at(2).unwrap();
        let from = (n - (slots - 1)).max(0);
        assert_eq!((ring.start, ring.end), (from, n), "append {append}");
        let (got_keys, got_values) = ring.view().unwrap();
        assert_eq!(
            bits(&got_keys),
            bits(&all_keys.slice_axis(2, from, n).unwrap()),
            "append {append}: keys"
        );
        assert_eq!(
            bits(&got_values),
            bits(&all_values.slice_axis(2, from, n).unwrap()),
            "append {append}: values"
        );
    }
    assert!(base > 3 * slots, "three wraps");
    let (keys, values) = rows(2);
    ring.append(base + 5, &keys, &values).unwrap();
    assert_eq!((ring.start, ring.end), (base + 5, base + 7));
    assert_eq!(bits(&ring.view().unwrap().0), bits(&keys));
}

/// The draft over a wrapped ring (attention in slot order with the
/// per-row mask) against the sliding path (the live rows copied in
/// order): 40 one-row commits on an 8-slot ring, then blocks of one row
/// and of the block size, every block row's hidden state within
/// `assert_bits_match`'s bf16 summation tolerance.
/// Mutation DM1 (the ring mask hides for every row only what row 0
/// hides) → red.
#[test]
fn ring_attention_matches_the_sliding_window() {
    let mut model = three_layer_tiny_draft();
    model.config.sliding_window = 8;
    model.config.block_size = 7;
    let mut embedding = Embedding::new(32, 64).unwrap();
    embedding
        .load_weight(&MxArray::random_normal(&[32, 64], 0.0, 0.5, Some(DType::BFloat16)).unwrap())
        .unwrap();
    let mut context = super::DFlash2ContextCache::new(&model.config);
    for row in 0..40u32 {
        let fused = MxArray::random_normal(&[1, 1, 64], 0.0, 1.0, Some(DType::BFloat16)).unwrap();
        context
            .append(&model, &fused, row as i32, &[3 + row % 20])
            .unwrap();
    }
    assert!(context.layers[0].wrapped());
    let block_size = model.config.block_size as i32;
    for rows in [1, block_size] {
        let ids: Vec<i32> = (0..rows).map(|i| 7 + i % 5).collect();
        let block = MxArray::from_int32(&ids, &[1, rows as i64]).unwrap();
        let base = context.logical_len;
        let want = reference_forward_hidden(&model, &embedding, &block, base, &context);
        let got = model
            .forward_hidden(&embedding, &block, base, &mut context)
            .unwrap();
        got.eval();
        want.eval();
        assert_bits_match(
            &got.to_uint16_native().unwrap(),
            &want.to_uint16_native().unwrap(),
            false,
            &format!("block of {rows}"),
        );
    }
}

/// bf16 bit patterns `got` against `want`: identical when `exact`, else
/// (the M = 8 heights, where the merged width changes the tensor-op
/// split-K and so the fp32 summation order) every element within 2^-6
/// of the tensor's largest magnitude and at most 5% of them differing
/// at all — last-bit flips, not a wrong row or slice.
fn assert_bits_match(got: &[u16], want: &[u16], exact: bool, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    if exact {
        assert!(got == want, "{label}: bits differ");
        return;
    }
    let f = |b: u16| half::bf16::from_bits(b).to_f32();
    let scale = want.iter().map(|&w| f(w).abs()).fold(0f32, f32::max);
    let worst = got
        .iter()
        .zip(want)
        .map(|(&g, &w)| (f(g) - f(w)).abs())
        .fold(0f32, f32::max);
    let differing = got.iter().zip(want).filter(|(g, w)| g != w).count();
    assert!(
        worst <= scale / 64.0 && differing * 20 <= got.len(),
        "{label}: max |diff| {worst} of scale {scale}, {differing}/{} elements differ",
        got.len()
    );
}

/// The merged `q|k|v`, `gate|up` and cross-layer `k|v` matmuls, the
/// fused q/k norm + RoPE kernel and the one RoPE over all layers' keys
/// must reproduce the separate projections and the four-op chain at the
/// real head geometry. Bit for bit at 1..=7 rows (the tiled `qmv_t64` /
/// `qmv_wide_t64` kernels reduce each row the same way at any width) and
/// at a prefill-high 87 rows (the merge is bypassed: the GEMM split-K
/// follows N). At 8 rows the `qmm_m8_nax_t64` split-K count follows N
/// too (`qmm_m8_nax_splits`: k/v at N = 1024 split 8 ways, the merged
/// q|k|v at 6144 4 ways), so the merged widths round the fp32 partial
/// sums differently in a few last bits: `assert_bits_match` bounds it at
/// the merged matmuls' outputs. The MLP is bounded at `gate|up` (the
/// swiglu input to `down_proj`), not at its output: `down_proj` spreads
/// each flipped intermediate over all 5120 outputs, so the share of
/// differing outputs follows the draw (0.01%..8% over 1000 seeds) while
/// the swiglu share stays at or under 0.1%.
/// Mutation: swap the `gate|up` halves in `DFlash2Mlp::gated` -> red
/// ("mlp gate|up: bits differ" at T=1).
#[test]
fn merged_draft_projections_match_separate_bits() {
    if !unsafe { mlx_sys::mlx_metal_is_available() } {
        eprintln!("skipping: Metal only");
        return;
    }
    unsafe { mlx_sys::mlx_seed(0xDF1A_3E26) };
    let mut model = quantized_draft_model(3, 4096);
    let heights = [1i64, 2, 3, 4, 5, 6, 7, 8, 87];
    let inputs = heights
        .iter()
        .map(|&t| MxArray::random_normal(&[1, t, 5120], 0.0, 1.0, Some(DType::BFloat16)).unwrap())
        .collect::<Vec<_>>();
    let base = 1234;
    // References from the unmerged model: the four-op norm/rope chain,
    // separate matmuls, per-layer context projections.
    let mut want = Vec::new();
    for x in &inputs {
        let seq = x.shape_at(1).unwrap();
        let mut per_layer = Vec::new();
        for layer in &model.layers {
            let attention = &layer.attention;
            let queries = attention
                .q_proj
                .forward(x)
                .unwrap()
                .reshape(&[1, seq, attention.num_heads, attention.head_dim])
                .unwrap();
            let queries = attention
                .rope
                .forward(
                    &attention
                        .q_norm
                        .forward(&queries)
                        .unwrap()
                        .transpose(Some(&[0, 2, 1, 3]))
                        .unwrap(),
                    Some(base),
                )
                .unwrap();
            let (keys, values) = attention.project_context(x, base).unwrap();
            per_layer.push((
                bits(&queries),
                bits(&keys),
                bits(&values),
                bits(&layer.mlp.gated(x, 0).unwrap()),
                bits(&layer.mlp.forward(x, 0).unwrap()),
            ));
        }
        let context = model
            .project_context(x, base)
            .unwrap()
            .iter()
            .map(|(k, v)| (bits(k), bits(v)))
            .collect::<Vec<_>>();
        want.push((per_layer, context));
    }
    model.merge_projections().unwrap();
    assert!(model.context_kv.is_some(), "cross-layer k|v merge");
    let probe = |heads: i64| {
        MxArray::random_normal(&[1, 8, heads, 128], 0.0, 1.0, Some(DType::BFloat16)).unwrap()
    };
    assert!(
        model.layers[0]
            .attention
            .fused_qk_norm_rope(&probe(32), &probe(8), base)
            .is_some(),
        "the fused norm/rope kernel must serve the draft geometry"
    );
    // Bitwise equality between the merged and separate projections holds
    // only where the width change keeps the reduction order:
    // - Above `model.merged_rows()` (T = 87), the merge is bypassed on
    //   every GPU so separate and merged take the same projections.
    // - With NAX (`is_nax_available()`, gen-17+ excluding `g17p` and not
    //   dropping gen-18+): below both `model.merged_rows()` (the M = 8 NAX
    //   tier, whose split-K follows N) and the split-K GEMM limit
    //   (`mlx_test_kquant_qmv_vector_limit`), `qmv_wide_t64` reduces each
    //   row identically at any width unless Apple10+ `a4g64_matrix_nax` is
    //   active at M = 2..=7 (where merged `N = 6144` runs `a4g64_matrix_nax`
    //   while separate `k_proj`/`v_proj` at `N = 1024` has `32 < cores` or
    //   splits K, just like M = 8). At T = 1 (`qmv_t64` or `a4g64_col_m1`
    //   with `splits = 1`), `tiled_qmv_rows` uses `N / 16 >= 16 * cores`, so
    //   widths {1024, 4096, 6144, 8192} all share `rows = 8` only when
    //   `cores >= 33`.
    // - Non-NAX GPUs pair different kernels / split counts across the
    //   merged widths and differ in ulps (bounded by `assert_bits_match`).
    let nax_exact = unsafe { mlx_sys::mlx_metal_is_nax_available() };
    let qmv_t64_exact = unsafe { mlx_sys::mlx_gpu_core_count() } >= 33;
    let a4g64_matrix_m2_7 = unsafe { mlx_sys::mlx_kquant_q4k_matrix_nax_supported() };
    let qmv_limit = i64::from(unsafe { mlx_sys::mlx_test_kquant_qmv_vector_limit(5120, 8192) });
    for (x, (per_layer, context)) in inputs.iter().zip(&want) {
        let seq = x.shape_at(1).unwrap();
        let exact = seq > model.merged_rows()
            || (nax_exact
                && seq < model.merged_rows()
                && seq < qmv_limit
                && (seq != 1 || qmv_t64_exact)
                && !(a4g64_matrix_m2_7 && (2..=7).contains(&seq)));
        for (index, layer) in model.layers.iter().enumerate() {
            assert!(layer.attention.qkv_proj.is_some(), "q|k|v merge");
            assert!(layer.mlp.gate_up.is_some(), "gate|up merge");
            let (queries, keys, values) = layer
                .attention
                .project_block(x, base, model.merged_rows())
                .unwrap();
            let (want_q, want_k, want_v, want_gated, want_mlp) = &per_layer[index];
            let label = |what: &str| format!("T={seq} layer {index}: {what}");
            assert_bits_match(&bits(&queries), want_q, exact, &label("queries"));
            assert_bits_match(&bits(&keys), want_k, exact, &label("block keys"));
            assert_bits_match(&bits(&values), want_v, exact, &label("block values"));
            let gated = layer.mlp.gated(x, model.merged_rows()).unwrap();
            assert_bits_match(&bits(&gated), want_gated, exact, &label("mlp gate|up"));
            let mlp = bits(&layer.mlp.forward(x, model.merged_rows()).unwrap());
            let want_mlp = if exact {
                want_mlp.clone()
            } else {
                bits(&layer.mlp.down_proj.forward(&gated).unwrap())
            };
            assert!(mlp == want_mlp, "{}: bits differ", label("mlp"));
        }
        let got = model.project_context(x, base).unwrap();
        assert_eq!(got.len(), context.len());
        for (index, ((k, v), (want_k, want_v))) in got.iter().zip(context).enumerate() {
            let label = |what: &str| format!("T={seq} layer {index}: {what}");
            assert_bits_match(&bits(k), want_k, exact, &label("context keys"));
            assert_bits_match(&bits(v), want_v, exact, &label("context values"));
        }
    }
}

/// A compact quantized merged draft (`hidden=512`, 2 layers, 4/2 heads of 64,
/// affine Q4/g64 Tiled64) used for GPU-agnostic slot/padding invariance probes
/// (including unsplit `qmm_t_t64` at M = 544 where `17 * 16 = 272 >= 257`)
/// without allocating the 27B 5120x25600 probe matrices.
fn compact_quantized_merged_draft() -> super::DFlash2Model {
    use super::{DFlash2Attention, DFlash2Layer, DFlash2Mlp, GroupedDynamicCausalConv};
    use mlx_core::nn::{RMSNorm, RoPE};
    let (hidden, intermediate, layers, heads, kv_heads, head_dim) =
        (512usize, 512usize, 2usize, 4i64, 2i64, 64i64);
    let eps = 1e-6;
    let seed = std::cell::Cell::new(0x51_0002_0001u64);
    let quantized = |input: usize, output: usize| -> LinearProj {
        let weight = det_bell_bf16(&[output as i64, input as i64], 0.0, 0.02, &seed);
        LinearProj::Quantized(super::quantize_draft_weight(&weight, "compact probe").unwrap())
    };
    let norm = |size: i64| {
        RMSNorm::from_weight(&det_bell_bf16(&[size], 1.0, 0.2, &seed), Some(eps)).unwrap()
    };
    let conv = || GroupedDynamicCausalConv {
        base_kernel: det_bell_bf16(&[2, 2, hidden as i64], 0.0, 0.02, &seed),
        kernel_projection: quantized(hidden, 4 * (hidden / 16)),
        kernel_size: 2,
        group_size: 16,
    };
    let config = super::DFlash2Config {
        block_size: 7,
        mask_token_id: 0,
        target_layers: vec![0, 1],
        target_num_layers: Some(4),
        hidden_size: hidden,
        intermediate_size: intermediate,
        num_hidden_layers: layers,
        num_attention_heads: heads as usize,
        num_key_value_heads: kv_heads as usize,
        head_dim: head_dim as usize,
        vocab_size: 64,
        rms_norm_eps: eps,
        max_position_embeddings: 262_144,
        sliding_window: 2048,
        is_causal: false,
        conv_group_size: 16,
        conv_kernel_size: 2,
        selector_rank: 8,
        selector_top_k: 4,
        rope_theta: 10_000_000.0,
        final_logit_softcapping: None,
        selector_softcap_mode: None,
        valid_vocab_size: None,
        capture_final_norm: None,
        embedding_normalization: None,
    };
    let execution_policy = super::DraftExecutionPolicy::capture();
    let mut model = super::DFlash2Model {
        execution_policy,
        fc: quantized(hidden * 2, hidden),
        hidden_norm: norm(hidden as i64),
        norm: norm(hidden as i64),
        selector: test_selector(64, 4, 8, hidden),
        mask_embedding: None,
        layers: (0..layers)
            .map(|_| DFlash2Layer {
                attention: DFlash2Attention {
                    tensor_attention_enabled: execution_policy.tensor_attention(),
                    q_proj: quantized(hidden, (heads * head_dim) as usize),
                    k_proj: quantized(hidden, (kv_heads * head_dim) as usize),
                    v_proj: quantized(hidden, (kv_heads * head_dim) as usize),
                    o_proj: quantized((heads * head_dim) as usize, hidden),
                    qkv_proj: None,
                    q_norm: norm(head_dim),
                    k_norm: norm(head_dim),
                    rope: RoPE::new(head_dim as i32, Some(false), Some(config.rope_theta), None),
                    num_heads: heads,
                    num_kv_heads: kv_heads,
                    head_dim,
                },
                mlp: DFlash2Mlp {
                    gate_proj: quantized(hidden, intermediate),
                    up_proj: quantized(hidden, intermediate),
                    down_proj: quantized(intermediate, hidden),
                    gate_up: None,
                },
                input_norm: norm(hidden as i64),
                post_attention_norm: norm(hidden as i64),
                attention_conv: conv(),
                mlp_conv: conv(),
            })
            .collect(),
        config,
        weight_bytes: 0,
        context_kv: None,
        fusion_fingerprint_32: std::sync::OnceLock::new(),
        compiled: super::CompiledDraft::default(),
    };
    model.merge_projections().unwrap();
    model
}

/// A draft at the published Qwen3.8 DFlash2 geometry, merged as
/// `load_dflash2` merges it: five layers (merged context `k|v` of
/// N = 10240) fed by five 5120-wide target taps (fc `[5120, 25600]`).
fn qwen38_geometry_draft() -> super::DFlash2Model {
    let mut model = quantized_draft_model(5, 256);
    model.config.target_layers = vec![5, 19, 33, 47, 61];
    model.config.target_num_layers = Some(64);
    let seed = std::cell::Cell::new(0x51_0001_FC00u64);
    let fc = det_bell_bf16(&[5120, 5 * 5120], 0.0, 0.02, &seed);
    model.fc = LinearProj::Quantized(super::quantize_draft_weight(&fc, "probe fc").unwrap());
    model.merge_projections().unwrap();
    model
}

/// Row-major bits of per-layer `[1, HK, T, D]` context K/V: row `t` is
/// the contiguous slice `[t * width, (t + 1) * width)` holding every
/// layer's K then V heads.
fn context_rows(pairs: &[(MxArray, MxArray)]) -> (Vec<u16>, usize) {
    let mut parts = Vec::new();
    for (keys, values) in pairs {
        for array in [keys, values] {
            let rows = array.shape_at(2).unwrap();
            let width = array.shape_at(1).unwrap() * array.shape_at(3).unwrap();
            parts.push(
                array
                    .transpose(Some(&[0, 2, 1, 3]))
                    .unwrap()
                    .reshape(&[rows, width])
                    .unwrap(),
            );
        }
    }
    let joined = MxArray::concatenate_many(parts.iter().collect(), Some(1)).unwrap();
    let width = joined.shape_at(1).unwrap() as usize;
    (bits(&joined), width)
}

/// Partition `widths` into classes whose shared rows are bit-identical
/// (`rows[i]` holds whole rows of `width` elements; `suffix` compares
/// the newest shared rows, else the oldest).
fn bit_classes(widths: &[i64], rows: &[Vec<u16>], suffix: bool) -> Vec<Vec<i64>> {
    let agree = |a: &[u16], b: &[u16]| {
        let m = a.len().min(b.len());
        if suffix {
            a[a.len() - m..] == b[b.len() - m..]
        } else {
            a[..m] == b[..m]
        }
    };
    let mut classes: Vec<(usize, Vec<i64>)> = Vec::new();
    for (index, &width) in widths.iter().enumerate() {
        match classes
            .iter_mut()
            .find(|(first, _)| agree(&rows[*first], &rows[index]))
        {
            Some((_, members)) => members.push(width),
            None => classes.push((index, vec![width])),
        }
    }
    classes.into_iter().map(|(_, members)| members).collect()
}

/// Whether a row's draft K/V bits depend on (i) the append width M,
/// (ii) the projection route (per-layer above `merged_rows()`, merged
/// `context_kv` at or below it, full-width eight-row prefix), (iii) the
/// row's slot in its block, (iv) the values of the other (padding) rows.
///
/// Slot and padding never matter on any GPU: every kernel reduces a row
/// alone. Width does: the kernel tier follows M (`qmv_t64` at 1,
/// `qmv_wide_t64`, the tensor-op tier, then `qmm_t_splitk`, whose split
/// count is `512 / (32 * ceil(M / 32))` clamped to whole K groups, and
/// `t64_p128` from M = 65), so the fc runs unsplit from M = 33 (switching
/// to `t64_p128` at M = 65) and each layer's `k|v` (N = 1024) from M = 257.
/// A cold-prefill tail append narrower than that is not
/// bit-reproducible at another width, and a rebuilt window must project
/// each segment at its recorded (route, width), padding allowed. Which
/// widths differ depends on the GPU's kernel tiers and core count, so
/// that part is asserted on the calibrated host only (gen 17 NAX, 40
/// cores) and only printed elsewhere.
#[test]
fn draft_context_kv_bits_follow_append_width_not_slot_or_padding() {
    if !unsafe { mlx_sys::mlx_metal_is_available() } {
        eprintln!("skipping: Metal only");
        return;
    }
    let base = 40_000i32;

    // Probes (iii) & (iv): slot and padding invariance hold on every Metal GPU.
    // Run them on a compact merged quantized draft so every GPU checks the full
    // slot/padding contract without paying the 27B 5120x25600 allocation cost.
    {
        let compact_seed = std::cell::Cell::new(0x51_0002_A000u64);
        let compact = compact_quantized_merged_draft();
        assert!(
            compact.context_kv.is_some(),
            "compact cross-layer k|v merge"
        );
        let compact_n = 1100i64;
        let compact_taps = (0..2)
            .map(|_| det_bell_bf16(&[1, compact_n, 512], 0.0, 0.5, &compact_seed))
            .collect::<Vec<_>>();
        let compact_tap_rows = |from: i64, to: i64| {
            compact_taps
                .iter()
                .map(|tap| tap.slice_axis(1, from, to).unwrap())
                .collect::<Vec<_>>()
        };
        let compact_fused = compact.fuse_context(&compact_taps).unwrap();
        let (_, compact_row) = context_rows(
            &compact
                .project_context(&compact_fused.slice_axis(1, 0, 1).unwrap(), base)
                .unwrap(),
        );

        // Assert that M = 544 on the compact 512-wide `fc` actually dispatches
        // the unsplit Tiled64 GEMM (`qmm_t_t64` on non-NAX, `qmm_t_nax_t64` on
        // NAX: `ceil(544/32) * (512/32) = 17 * 16 = 272 >= 257`) with no split-K.
        {
            let unsplit_name = if unsafe { mlx_sys::mlx_metal_is_nax_available() } {
                "qmm_t_nax_t64"
            } else {
                "qmm_t_t64"
            };
            let unsplit_fam = std::ffi::CString::new(unsplit_name).unwrap();
            let splitk_fam = std::ffi::CString::new("qmm_t_splitk_t64").unwrap();
            unsafe { mlx_sys::mlx_test_kquant_counting(true) };
            let fused544 = compact.fuse_context(&compact_tap_rows(0, 544)).unwrap();
            fused544.eval();
            let unsplit_count =
                unsafe { mlx_sys::mlx_test_kquant_family_count(unsplit_fam.as_ptr()) };
            let splitk_count =
                unsafe { mlx_sys::mlx_test_kquant_family_count(splitk_fam.as_ptr()) };
            unsafe { mlx_sys::mlx_test_kquant_counting(false) };
            assert_eq!(
                (unsplit_count, splitk_count),
                (1, 0),
                "compact M=544 fc must take unsplit {unsplit_name} without split-K (got {unsplit_count}, splitk {splitk_count})"
            );
        }

        // (iii) Slot: one row at slot p of an M-row block, its absolute
        // position held fixed (base - p), other rows unchanged. Includes
        // M = 544 so non-NAX Metal exercises unsplit `qmm_t_t64` invariance.
        let slot_widths = [8i64, 16, 32, 64, 256, 544];
        let mut slot_table = Vec::new();
        for &width in &slot_widths {
            let others_start = 544i64;
            let others_fused = compact_fused
                .slice_axis(1, others_start, others_start + width)
                .unwrap();
            let others_taps = compact_tap_rows(others_start, others_start + width);
            let x_fused = compact_fused.slice_axis(1, 5, 6).unwrap();
            let x_taps = compact_tap_rows(5, 6);
            let place = |others: &MxArray, x: &MxArray, slot: i64| {
                let mut parts = Vec::new();
                if slot > 0 {
                    parts.push(others.slice_axis(1, 0, slot).unwrap());
                }
                parts.push(x.clone());
                if slot + 1 < width {
                    parts.push(others.slice_axis(1, slot + 1, width).unwrap());
                }
                MxArray::concatenate_many(parts.iter().collect(), Some(1)).unwrap()
            };
            let mut projected = Vec::new();
            let mut fused_end_to_end = Vec::new();
            for slot in [0, 1, width / 2, width - 1] {
                let at = base - slot as i32;
                let pick = |rows: Vec<u16>| {
                    rows[slot as usize * compact_row..(slot as usize + 1) * compact_row].to_vec()
                };
                projected.push(pick(
                    context_rows(
                        &compact
                            .project_context(&place(&others_fused, &x_fused, slot), at)
                            .unwrap(),
                    )
                    .0,
                ));
                let block_taps = others_taps
                    .iter()
                    .zip(&x_taps)
                    .map(|(others, x)| place(others, x, slot))
                    .collect::<Vec<_>>();
                fused_end_to_end.push(pick(
                    context_rows(
                        &compact
                            .project_context(&compact.fuse_context(&block_taps).unwrap(), at)
                            .unwrap(),
                    )
                    .0,
                ));
            }
            slot_table.push((
                width,
                projected.windows(2).all(|pair| pair[0] == pair[1]),
                fused_end_to_end.windows(2).all(|pair| pair[0] == pair[1]),
            ));
        }
        eprintln!(
            "probe (iii) M: projection slot-invariant, end-to-end slot-invariant: {slot_table:?}"
        );

        // (iv) Padding: retained rows [0, k) of an M-row block, the rest
        // the real rows, zeros, or large random rows.
        let mut padding_table = Vec::new();
        for &width in &slot_widths {
            for keep in [1, width / 2, width - 1] {
                let variants = [0u8, 1, 2];
                let pad = |source: &MxArray, variant: u8| -> MxArray {
                    let rows = width - keep;
                    let shape = [1, rows, source.shape_at(2).unwrap()];
                    let padding = match variant {
                        0 => source.slice_axis(1, keep, width).unwrap(),
                        1 => MxArray::zeros(&shape, Some(DType::BFloat16)).unwrap(),
                        _ => det_bell_bf16(&shape, 0.0, 8.0, &compact_seed),
                    };
                    MxArray::concatenate(&source.slice_axis(1, 0, keep).unwrap(), &padding, 1)
                        .unwrap()
                };
                let retained = keep as usize * compact_row;
                let mut projected = Vec::new();
                let mut fused_end_to_end = Vec::new();
                for variant in variants {
                    projected.push(
                        context_rows(
                            &compact
                                .project_context(
                                    &pad(&compact_fused.slice_axis(1, 0, width).unwrap(), variant),
                                    base,
                                )
                                .unwrap(),
                        )
                        .0[..retained]
                            .to_vec(),
                    );
                    let padded_taps = compact_tap_rows(0, width)
                        .iter()
                        .map(|tap| pad(tap, variant))
                        .collect::<Vec<_>>();
                    fused_end_to_end.push(
                        context_rows(
                            &compact
                                .project_context(&compact.fuse_context(&padded_taps).unwrap(), base)
                                .unwrap(),
                        )
                        .0[..retained]
                            .to_vec(),
                    );
                }
                padding_table.push((
                    width,
                    keep,
                    projected.windows(2).all(|pair| pair[0] == pair[1]),
                    fused_end_to_end.windows(2).all(|pair| pair[0] == pair[1]),
                ));
            }
        }
        eprintln!(
            "probe (iv) M, keep: projection padding-invariant, end-to-end padding-invariant: {padding_table:?}"
        );

        assert!(
            slot_table
                .iter()
                .all(|&(_, projected, fused)| projected && fused),
            "a row's draft K/V must not depend on its slot: {slot_table:?}"
        );
        assert!(
            padding_table
                .iter()
                .all(|&(_, _, projected, fused)| projected && fused),
            "a row's draft K/V must not depend on the other rows: {padding_table:?}"
        );
    }

    // Production-dimension NAX tensor-op tier check (8-, 16-, and 32-row
    // affine tiers): on any NAX GPU, verify slot and padding invariance at the
    // published Qwen3.8 projection dimensions (`fc [5120, 25600]`, merged
    // `context_kv [10240, 5120]`) and assert that each width dispatches its
    // tensor-op tier kernel. Probes (i) & (ii) also run on the calibrated
    // gen-17 40-core NAX GPU reusing the same draft model.
    let has_nax = unsafe { mlx_sys::mlx_metal_is_nax_available() };
    let calibrated = unsafe {
        has_nax && mlx_sys::mlx_gpu_architecture_gen() == 17 && mlx_sys::mlx_gpu_core_count() == 40
    };
    if !has_nax {
        return;
    }

    let prod_seed = std::cell::Cell::new(0x51_0001_B000u64);
    let model = qwen38_geometry_draft();
    assert!(model.context_kv.is_some(), "cross-layer k|v merge");
    assert_eq!(model.merged_rows(), 8);
    let n = if calibrated { 2048i64 } else { 320i64 };
    let taps = (0..5)
        .map(|_| det_bell_bf16(&[1, n, 5120], 0.0, 0.5, &prod_seed))
        .collect::<Vec<_>>();
    let tap_rows = |from: i64, to: i64| {
        taps.iter()
            .map(|tap| tap.slice_axis(1, from, to).unwrap())
            .collect::<Vec<_>>()
    };
    let fused_all = model.fuse_context(&taps).unwrap();
    let (_, prod_row) = context_rows(
        &model
            .project_context(&fused_all.slice_axis(1, 0, 1).unwrap(), base)
            .unwrap(),
    );
    let custom_metallib = std::env::var_os("MLX_PAGED_ATTN_METALLIB").is_some();
    for (width, tier_name, min_dispatches) in [
        (8i64, "qmm_m8_nax_t64", 2u64),
        (16i64, "qmm_m16_nax_t64", 1u64),
        (32i64, "qmm_m32_nax_t64", 1u64),
        (64i64, "qmm_t_nax_t64", 1u64),
        (256i64, "qmm_t_nax_t64", 1u64),
    ] {
        let tier_family = std::ffi::CString::new(tier_name).unwrap();
        let p128_family = std::ffi::CString::new("qmm_t_nax_t64_p128").unwrap();
        let splitk_family = std::ffi::CString::new("qmm_t_splitk_t64").unwrap();
        // Verify that the production-width `fc` (and merged `context_kv` at
        // M = 8) actually dispatch the corresponding NAX tensor-op tier.
        unsafe { mlx_sys::mlx_test_kquant_counting(true) };
        let prod_fused = model.fuse_context(&tap_rows(0, width)).unwrap();
        prod_fused.eval();
        let fc_tier_count = unsafe { mlx_sys::mlx_test_kquant_family_count(tier_family.as_ptr()) };
        let fc_p128_count = unsafe { mlx_sys::mlx_test_kquant_family_count(p128_family.as_ptr()) };
        let fc_splitk_count =
            unsafe { mlx_sys::mlx_test_kquant_family_count(splitk_family.as_ptr()) };
        let _ = context_rows(&model.project_context(&prod_fused, base).unwrap());
        let tier_count = unsafe { mlx_sys::mlx_test_kquant_family_count(tier_family.as_ptr()) };
        unsafe { mlx_sys::mlx_test_kquant_counting(false) };
        assert!(
            tier_count >= min_dispatches,
            "Qwen3.8 M={width} must dispatch {tier_name} >= {min_dispatches}x (got {tier_count})"
        );
        if width == 64 {
            assert!(
                fc_tier_count >= 1 && fc_p128_count == 0 && fc_splitk_count == 0,
                "Qwen3.8 M=64 fc must dispatch standard unsplit NAX (qmm_t_nax_t64={fc_tier_count}, p128={fc_p128_count}, splitk={fc_splitk_count})"
            );
        } else if width == 256 {
            assert!(
                fc_tier_count >= 1 && fc_splitk_count == 0,
                "Qwen3.8 M=256 fc must stay unsplit NAX (qmm_t_nax_t64={fc_tier_count}, splitk={fc_splitk_count})"
            );
            if !custom_metallib {
                assert!(
                    fc_p128_count >= 1,
                    "Qwen3.8 M=256 fc must dispatch qmm_t_nax_t64_p128 on built-in metallib (got {fc_p128_count})"
                );
            }
        }

        let others_fused = fused_all.slice_axis(1, 32, 32 + width).unwrap();
        let others_taps = tap_rows(32, 32 + width);
        let x_fused = fused_all.slice_axis(1, 0, 1).unwrap();
        let x_taps = tap_rows(0, 1);
        let place = |others: &MxArray, x: &MxArray, slot: i64| {
            let mut parts = Vec::new();
            if slot > 0 {
                parts.push(others.slice_axis(1, 0, slot).unwrap());
            }
            parts.push(x.clone());
            if slot + 1 < width {
                parts.push(others.slice_axis(1, slot + 1, width).unwrap());
            }
            MxArray::concatenate_many(parts.iter().collect(), Some(1)).unwrap()
        };
        let mut slot_proj = Vec::new();
        let mut slot_e2e = Vec::new();
        for slot in [0i64, 1, width / 2, width - 1] {
            let at = base - slot as i32;
            let pick = |rows: Vec<u16>| {
                rows[slot as usize * prod_row..(slot as usize + 1) * prod_row].to_vec()
            };
            slot_proj.push(pick(
                context_rows(
                    &model
                        .project_context(&place(&others_fused, &x_fused, slot), at)
                        .unwrap(),
                )
                .0,
            ));
            let block_taps = others_taps
                .iter()
                .zip(&x_taps)
                .map(|(others, x)| place(others, x, slot))
                .collect::<Vec<_>>();
            slot_e2e.push(pick(
                context_rows(
                    &model
                        .project_context(&model.fuse_context(&block_taps).unwrap(), at)
                        .unwrap(),
                )
                .0,
            ));
        }
        assert!(
            slot_proj.windows(2).all(|pair| pair[0] == pair[1])
                && slot_e2e.windows(2).all(|pair| pair[0] == pair[1]),
            "Qwen3.8 M={width} ({tier_name}) must be slot-invariant"
        );

        for keep in [1i64, width / 2, width - 1] {
            let retained = keep as usize * prod_row;
            let pad = |source: &MxArray, variant: u8| -> MxArray {
                let rows = width - keep;
                let shape = [1, rows, source.shape_at(2).unwrap()];
                let padding = match variant {
                    0 => source.slice_axis(1, keep, width).unwrap(),
                    1 => MxArray::zeros(&shape, Some(DType::BFloat16)).unwrap(),
                    _ => det_bell_bf16(&shape, 0.0, 8.0, &prod_seed),
                };
                MxArray::concatenate(&source.slice_axis(1, 0, keep).unwrap(), &padding, 1).unwrap()
            };
            let mut pad_proj = Vec::new();
            let mut pad_e2e = Vec::new();
            for variant in [0u8, 1, 2] {
                pad_proj.push(
                    context_rows(
                        &model
                            .project_context(
                                &pad(&fused_all.slice_axis(1, 0, width).unwrap(), variant),
                                base,
                            )
                            .unwrap(),
                    )
                    .0[..retained]
                        .to_vec(),
                );
                let padded_taps = tap_rows(0, width)
                    .iter()
                    .map(|tap| pad(tap, variant))
                    .collect::<Vec<_>>();
                pad_e2e.push(
                    context_rows(
                        &model
                            .project_context(&model.fuse_context(&padded_taps).unwrap(), base)
                            .unwrap(),
                    )
                    .0[..retained]
                        .to_vec(),
                );
            }
            assert!(
                pad_proj.windows(2).all(|pair| pair[0] == pair[1])
                    && pad_e2e.windows(2).all(|pair| pair[0] == pair[1]),
                "Qwen3.8 M={width} ({tier_name}) must be padding-invariant (keep={keep})"
            );
        }
    }
    if !calibrated {
        return;
    }
    let widths = [
        1i64, 2, 3, 7, 8, 9, 15, 16, 17, 32, 33, 64, 65, 128, 129, 224, 225, 255, 256, 257, 288,
        548, 1024, 1500, 2047, 2048,
    ];

    // (i) Width alone: fc over taps rows [0, M); projection of fixed
    // fused rows [0, M); end to end as a cold prefill tail append makes
    // it (rows [n - M, n) appended at their absolute positions).
    let mut fc = Vec::new();
    let mut projection = Vec::new();
    let mut tail = Vec::new();
    for &width in &widths {
        fc.push(bits(&model.fuse_context(&tap_rows(0, width)).unwrap()));
        projection.push(
            context_rows(
                &model
                    .project_context(&fused_all.slice_axis(1, 0, width).unwrap(), base)
                    .unwrap(),
            )
            .0,
        );
        let start = n - width;
        let mut context = DFlash2ContextCache::new(&model.config);
        context
            .record_only(&vec![0; (base as i64 + start) as usize])
            .unwrap();
        context
            .append(
                &model,
                &model.fuse_context(&tap_rows(start, n)).unwrap(),
                base + start as i32,
                &vec![1; width as usize],
            )
            .unwrap();
        let views = context
            .layers
            .iter()
            .map(|window| window.view().unwrap())
            .collect::<Vec<_>>();
        tail.push(context_rows(&views).0);
    }
    let fc_classes = bit_classes(&widths, &fc, false);
    let projection_classes = bit_classes(&widths, &projection, false);
    let tail_classes = bit_classes(&widths, &tail, true);
    eprintln!("probe (i) fc width classes: {fc_classes:?}");
    eprintln!("probe (i) projection width classes: {projection_classes:?}");
    eprintln!("probe (i) end-to-end tail width classes: {tail_classes:?}");

    // (ii) Routes at <= 8 rows: merged exact width (dense commit and a
    // short prefill tail), full-width eight-row prefix (MoE commit),
    // per-layer exact width (no merge), per-layer at 9 and 2048 rows.
    let width_index = |width: i64| widths.iter().position(|&w| w == width).unwrap();
    let (_, row) = context_rows(
        &model
            .project_context(&fused_all.slice_axis(1, 0, 1).unwrap(), base)
            .unwrap(),
    );
    let mut route_table = Vec::new();
    let mut keep1_merged_vs_per_layer_max_ulp = 0u32;
    for keep in 1..=8i64 {
        let fused = fused_all.slice_axis(1, 0, keep).unwrap();
        let merged = context_rows(&model.project_context(&fused, base).unwrap()).0;
        let full_width = context_rows(
            &model
                .project_context_rows(&fused_all.slice_axis(1, 0, 8).unwrap(), base, Some(keep))
                .unwrap(),
        )
        .0;
        let per_layer = context_rows(
            &model
                .layers
                .iter()
                .map(|layer| layer.attention.project_context(&fused, base).unwrap())
                .collect::<Vec<_>>(),
        )
        .0;
        if keep == 1 {
            keep1_merged_vs_per_layer_max_ulp = merged
                .iter()
                .zip(&per_layer)
                .map(|(&a, &b)| bf16_ulp_diff(a, b))
                .max()
                .unwrap_or(0);
        }
        let rows = keep as usize * row;
        let per_layer_9 = &projection[width_index(9)][..rows];
        let per_layer_2048 = &projection[width_index(2048)][..rows];
        route_table.push((
            keep,
            merged == full_width,
            merged == per_layer,
            per_layer == per_layer_9,
            per_layer == per_layer_2048,
        ));
    }
    eprintln!(
        "probe (ii) keep: merged==full_width, merged==per_layer, per_layer==per_layer@9, per_layer==per_layer@2048: {route_table:?}"
    );

    let class_of = |classes: &[Vec<i64>], width: i64| {
        classes
            .iter()
            .position(|class| class.contains(&width))
            .unwrap()
    };
    let width_changes_bits = tail_classes.len() > 1;
    let per_layer_classes = widths
        .iter()
        .filter(|&&width| width > model.merged_rows())
        .map(|&width| class_of(&projection_classes, width))
        .collect::<std::collections::BTreeSet<_>>();
    let segment_key = if per_layer_classes.len() > 1 {
        "(route, width)"
    } else {
        "route class"
    };
    eprintln!(
        "probe decision: (1) a changed append width changes draft K/V bits: {}; (2) the segment map needs {segment_key}",
        if width_changes_bits { "yes" } else { "no" }
    );
    assert!(
        width_changes_bits && per_layer_classes.len() > 1,
        "the tiled kernels' reduction follows M: a width-independent draft projection \
             would let a rebuilt window ignore append widths"
    );
    assert_eq!(
        fc_classes,
        [
            vec![1],
            vec![2],
            vec![3, 7, 8, 9, 15, 16, 17, 32],
            vec![33, 64],
            vec![
                65, 128, 129, 224, 225, 255, 256, 257, 288, 548, 1024, 1500, 2047, 2048
            ],
        ]
    );
    assert_eq!(
        projection_classes,
        [
            vec![1],
            vec![2],
            vec![3, 7, 8],
            vec![9],
            vec![15, 16, 17, 32],
            vec![33, 64],
            vec![
                65, 128, 129, 224, 225, 255, 256, 257, 288, 548, 1024, 1500, 2047, 2048
            ],
        ]
    );
    assert_eq!(
        tail_classes,
        [
            vec![1],
            vec![2],
            vec![3, 7, 8],
            vec![9],
            vec![15, 16, 17, 32],
            vec![33, 64],
            vec![
                65, 128, 129, 224, 225, 255, 256, 257, 288, 548, 1024, 1500, 2047, 2048
            ],
        ]
    );
    // keep: merged == full-width prefix, merged == per-layer,
    // per-layer == per-layer at 9 rows, per-layer == per-layer at 2048.
    // Note: at keep = 1, merged (`rows=16`) and per-layer (`rows=8`) run
    // different `qmv_t64` K-chunk counts (or `a4g64_col_m1` on Apple10+), so an
    // element near a BF16 rounding midpoint may differ by 1 BF16 ULP; verify
    // `<= 1` BF16 ULP directly alongside the deterministic route invariants.
    let r0 = route_table[0];
    assert_eq!(
        (r0.0, r0.1, r0.3, r0.4),
        (1, false, false, false),
        "keep=1 route invariants failed: {r0:?}"
    );
    assert!(
        keep1_merged_vs_per_layer_max_ulp <= 1,
        "keep=1 merged vs per-layer exceeded 1 BF16 ULP: {keep1_merged_vs_per_layer_max_ulp}"
    );
    // At keep = 2, merged `context_kv` (N=10240) uses `a4g64_col_m2` while
    // full-width (M=8) uses `a4g64_m8` and per-layer (N=1024, 32 < 40 cores)
    // stays on `qmv_wide_t64`. At keep = 3..=8, merged `context_kv` uses
    // `a4g64_m8` (`splits=1`), matching the 8-row full-width prefix bit-exact.
    let mut want_routes: Vec<(i64, bool, bool, bool, bool)> = vec![(2, false, false, true, false)];
    want_routes.extend((3..=8).map(|keep| (keep, true, false, true, false)));
    assert_eq!(&route_table[1..], want_routes.as_slice());
}

/// Splash bounds the draft by its sliding window only: a proposal past
/// the draft's trained context (256 here) runs. Mutation: the
/// query-end check back in `propose` → red.
#[test]
fn draft_proposes_past_its_trained_context() {
    let mut model = three_layer_tiny_draft();
    model.config.sliding_window = 8;
    assert_eq!(model.config.max_position_embeddings, 256);
    let embedding = Embedding::from_weight(
        &MxArray::random_normal(&[32, 64], 0.0, 0.5, Some(DType::BFloat16)).unwrap(),
    )
    .unwrap();
    let mut context = super::DFlash2ContextCache::new(&model.config);
    context.logical_len = 300;
    for layer in &mut context.layers {
        layer.keys =
            Some(MxArray::random_normal(&[1, 2, 16, 16], 0.0, 0.5, Some(DType::BFloat16)).unwrap());
        layer.values =
            Some(MxArray::random_normal(&[1, 2, 16, 16], 0.0, 0.5, Some(DType::BFloat16)).unwrap());
        layer.start = 293;
        layer.end = 300;
    }
    model
        .propose(
            &embedding,
            None,
            &mut context,
            7,
            2,
            0.0,
            true,
            None,
            &mut rand::rng(),
        )
        .expect("a proposal past the draft's trained context");
}

#[test]
fn compiled_draft_replays_positions_windows_and_masks() {
    if !unsafe { mlx_sys::mlx_metal_is_available() } && !mlx_core::accelerator::cuda_ops_available()
    {
        return;
    }
    let mut model = three_layer_tiny_draft();
    model.config.sliding_window = 8;
    model.selector.top_k = 16;
    let mut embedding = Embedding::from_weight(
        &MxArray::random_normal(&[32, 64], 0.0, 0.5, Some(DType::BFloat16)).unwrap(),
    )
    .unwrap();
    let mut previous_path = None;
    for (case, (live, capacity, position, anchor)) in [
        (3, 16, 3, 7),
        (5, 24, 100, 19),
        (7, 16, 7, 2),
        (7, 32, 211, 23),
        (3, 16, 37, 4),
    ]
    .into_iter()
    .enumerate()
    {
        if case == 4 {
            embedding
                .load_weight(
                    &MxArray::random_normal(&[32, 64], 0.0, 0.7, Some(DType::BFloat16)).unwrap(),
                )
                .unwrap();
            model.invalidate_compiled();
            assert!(!model.compiled.prepared.load(super::Ordering::Relaxed));
        }
        let mut eager = super::DFlash2ContextCache::new(&model.config);
        let mut compiled = super::DFlash2ContextCache::new(&model.config);
        eager.logical_len = position;
        compiled.logical_len = position;
        for (left, right) in eager.layers.iter_mut().zip(&mut compiled.layers) {
            for is_key in [true, false] {
                let data =
                    MxArray::random_normal(&[1, 2, capacity, 16], 0.0, 0.5, Some(DType::BFloat16))
                        .unwrap();
                let copy = data.deep_copy().unwrap();
                MxArray::eval_arrays(&[&data, &copy]).unwrap();
                if is_key {
                    left.keys = Some(data);
                    right.keys = Some(copy);
                } else {
                    left.values = Some(data);
                    right.values = Some(copy);
                }
            }
            left.start = i64::from(position) - live;
            left.end = i64::from(position);
            right.start = i64::from(position) - live;
            right.end = i64::from(position);
        }
        let mut confidence = None;
        let (expected, _) = model
            .propose(
                &embedding,
                None,
                &mut eager,
                anchor,
                2,
                0.0,
                true,
                Some(&mut confidence),
                &mut rand::rng(),
            )
            .unwrap();
        let super::SelectorPath::Device(expected) = expected else {
            panic!("host selector");
        };
        // Force the eager run first: captured weights are materialized,
        // exactly as the first proposal does for the production opt-in.
        MxArray::eval_arrays(&[&expected]).unwrap();
        let ids = MxArray::from_int32(&[anchor as i32, 0, 0], &[1, 3]).unwrap();
        let (path, probability) = model
            .propose_compiled(&embedding, None, None, &mut compiled, &ids, true)
            .unwrap()
            .unwrap();
        MxArray::eval_arrays(&[&path]).unwrap();
        assert_eq!(
            path.to_int32().unwrap().as_ref(),
            expected.to_int32().unwrap().as_ref(),
            "case {case}"
        );
        assert_eq!(
            probability.unwrap().to_float32().unwrap().as_ref(),
            confidence.unwrap().to_float32().unwrap().as_ref(),
            "confidence case {case}"
        );
        for (left, right) in eager.layers.iter().zip(&compiled.layers) {
            assert_eq!(
                bits(right.keys.as_ref().unwrap()),
                bits(left.keys.as_ref().unwrap()),
                "K case {case}"
            );
            assert_eq!(
                bits(right.values.as_ref().unwrap()),
                bits(left.values.as_ref().unwrap()),
                "V case {case}"
            );
            assert_eq!(
                (right.start, right.end),
                (i64::from(position) - live, i64::from(position))
            );
        }
        previous_path = Some(path);
    }
    drop(previous_path);
    model
        .compiled
        .disabled
        .store(true, super::Ordering::Relaxed);
    model.invalidate_compiled();
    assert!(model.compiled.disabled.load(super::Ordering::Relaxed));
    assert_eq!(
        model.compiled.traces.load(super::Ordering::Relaxed),
        3,
        "two mask modes plus one invalidated target weight variant"
    );
}

#[test]
fn draft_window_tail_rejects_unrelated_view_before_any_write() {
    if !unsafe { mlx_sys::mlx_metal_is_available() } && !mlx_core::accelerator::cuda_ops_available()
    {
        return;
    }
    let make = |rows| MxArray::zeros(&[1, 2, rows, 16], Some(DType::BFloat16)).unwrap();
    let keys = make(16);
    let values = make(16);
    let unrelated = make(6);
    let values_view = values.slice_axis(2, 2, 8).unwrap();
    let block = MxArray::ones(&[1, 2, 3, 16], Some(DType::BFloat16)).unwrap();
    let outputs = super::store_window_tail(
        &[keys.clone(), values.clone(), unrelated, values_view],
        &block,
        &block,
    )
    .unwrap();
    let error = MxArray::eval_arrays(&outputs.iter().collect::<Vec<_>>()).unwrap_err();
    assert!(
        error.to_string().contains("invalid window alias"),
        "{error}"
    );
    assert!(bits(&keys).iter().all(|&x| x == 0));
    assert!(bits(&values).iter().all(|&x| x == 0));
}

#[test]
fn draft_window_tail_rejects_cross_aliased_blocks_before_any_write() {
    if !unsafe { mlx_sys::mlx_metal_is_available() } && !mlx_core::accelerator::cuda_ops_available()
    {
        return;
    }
    let make = |rows| MxArray::zeros(&[1, 2, rows, 16], Some(DType::BFloat16)).unwrap();
    for key_block_aliases_values in [true, false] {
        let keys = make(16);
        let values = make(16);
        let keys_view = keys.slice_axis(2, 0, 8).unwrap();
        let values_view = values.slice_axis(2, 0, 8).unwrap();
        let block = MxArray::ones(&[1, 2, 3, 16], Some(DType::BFloat16)).unwrap();
        let (key_block, value_block) = if key_block_aliases_values {
            (values.slice_axis(2, 5, 8).unwrap(), block)
        } else {
            (block, keys.slice_axis(2, 5, 8).unwrap())
        };
        let outputs = super::store_window_tail(
            &[keys.clone(), values.clone(), keys_view, values_view],
            &key_block,
            &value_block,
        )
        .unwrap();
        let error = MxArray::eval_arrays(&outputs.iter().collect::<Vec<_>>()).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("K/V geometry or ownership differs"),
            "key_block_aliases_values={key_block_aliases_values}: {error}"
        );
        assert!(bits(&keys).iter().all(|&x| x == 0));
        assert!(bits(&values).iter().all(|&x| x == 0));
    }
}

#[test]
fn draft_window_tail_preserves_same_buffer_prefix_views() {
    if !unsafe { mlx_sys::mlx_metal_is_available() } && !mlx_core::accelerator::cuda_ops_available()
    {
        return;
    }
    let make = |rows| MxArray::zeros(&[1, 2, rows, 16], Some(DType::BFloat16)).unwrap();
    let keys = make(16);
    let values = make(16);
    let keys_view = keys.slice_axis(2, 0, 8).unwrap();
    let values_view = values.slice_axis(2, 0, 8).unwrap();
    let blocks = MxArray::ones(&[1, 2, 6, 16], Some(DType::BFloat16)).unwrap();
    let key_block = blocks.slice_axis(2, 0, 3).unwrap();
    let value_block = blocks.slice_axis(2, 3, 6).unwrap();
    let outputs = super::store_window_tail(
        &[keys.clone(), values.clone(), keys_view, values_view],
        &key_block,
        &value_block,
    )
    .unwrap();
    MxArray::eval_arrays(&outputs.iter().collect::<Vec<_>>()).unwrap();
    let mut expected = vec![0_u16; 2 * 16 * 16];
    for head in 0..2 {
        for row in 5..8 {
            let at = (head * 16 + row) * 16;
            expected[at..at + 16].fill(0x3f80);
        }
    }
    assert_eq!(bits(&keys), expected);
    assert_eq!(bits(&values), expected);
}

/// `forward_hidden` fuses each residual sum into the next norm and shares
/// one sliding mask across layers; with and without a mask (context
/// shorter and longer than the window) it must equal the reference bits.
#[test]
fn forward_hidden_fused_residuals_and_shared_mask_are_bit_identical() {
    let model = three_layer_tiny_draft();
    let mut embedding = Embedding::new(32, 64).unwrap();
    embedding
        .load_weight(&MxArray::random_normal(&[32, 64], 0.0, 0.5, Some(DType::BFloat16)).unwrap())
        .unwrap();
    let mut cases = 0;
    for context_rows in [3usize, 12, 30] {
        let mut context = super::DFlash2ContextCache::new(&model.config);
        let fused = MxArray::random_normal(
            &[1, context_rows as i64, 64],
            0.0,
            1.0,
            Some(DType::BFloat16),
        )
        .unwrap();
        let tokens: Vec<u32> = (0..context_rows as u32).map(|t| 3 + t % 20).collect();
        context.append(&model, &fused, 0, &tokens).unwrap();
        let base = context.logical_len;
        let block = MxArray::from_int32(&[7, 0, 0], &[1, 3]).unwrap();
        let got = model
            .forward_hidden(&embedding, &block, base, &mut context)
            .unwrap();
        let want = reference_forward_hidden(&model, &embedding, &block, base, &context);
        got.eval();
        want.eval();
        assert_eq!(
            got.to_uint16_native().unwrap(),
            want.to_uint16_native().unwrap(),
            "context_rows={context_rows}"
        );
        cases += 1;
    }
    assert_eq!(cases, 3);
}

#[test]
fn propose_tree_lattice_matches_selector_and_handles_16_row_context_append() {
    let mut model = three_layer_tiny_draft();
    model.config.sliding_window = 64;
    model.config.block_size = 7;
    model.selector.top_k = 16;
    let mut embedding = Embedding::new(32, 64).unwrap();
    embedding
        .load_weight(&MxArray::random_normal(&[32, 64], 0.0, 0.5, Some(DType::BFloat16)).unwrap())
        .unwrap();

    let mut ctx_lattice = super::DFlash2ContextCache::new(&model.config);
    let mut ctx_propose = super::DFlash2ContextCache::new(&model.config);

    // Verify `DFlash2ContextCache::append` handles `keep = 16` cleanly.
    let fused_16 = MxArray::random_normal(&[1, 16, 64], 0.0, 1.0, Some(DType::BFloat16)).unwrap();
    let tokens_16: Vec<u32> = (0..16).map(|t| 1 + (t % 20)).collect();
    ctx_lattice
        .append(&model, &fused_16, 0, &tokens_16)
        .unwrap();
    ctx_propose
        .append(&model, &fused_16, 0, &tokens_16)
        .unwrap();
    assert_eq!(ctx_lattice.logical_len(), 16);

    // max_len == 0 returns an empty lattice.
    let empty = model
        .propose_tree_lattice(&embedding, None, &mut ctx_lattice, 5, 0)
        .unwrap();
    assert_eq!(empty.slots, 0);

    // Full-width lattice proposal matches `propose(...)` greedy Markov path.
    let lattice = model
        .propose_tree_lattice(&embedding, None, &mut ctx_lattice, 5, 7)
        .unwrap();
    assert_eq!(lattice.slots, 7);
    assert_eq!(lattice.top_k, 16);
    let (path, _) = model
        .propose(
            &embedding,
            None,
            &mut ctx_propose,
            5,
            7,
            0.0,
            false,
            None,
            &mut rand::rng(),
        )
        .unwrap();
    let super::SelectorPath::Host(expected_path) = path else {
        panic!("expected Host selector path");
    };
    let lattice_top_path: Vec<i32> = (0..7)
        .map(|pos| lattice.token(pos, lattice.top_candidate[pos]) as i32)
        .collect();
    assert_eq!(
        lattice_top_path, expected_path,
        "DraftLattice greedy Markov chain must match CandidateSelector::select_with_anchor"
    );
}

#[test]
fn propose_tree_lattice_embedded_compiled_matches_eager() {
    use mlx_core::models::quantized_linear::QuantizedLinear;
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    struct EmbeddedQLinearView<'a> {
        embedding: &'a Embedding,
        lm_head: &'a QuantizedLinear,
    }
    impl super::DFlash2TargetView for EmbeddedQLinearView<'_> {
        fn embed(&mut self, block: &MxArray, _ids: &[i32]) -> napi::Result<MxArray> {
            self.embedding.forward(block)
        }
        fn logits(&mut self, hidden: &MxArray) -> napi::Result<MxArray> {
            self.lm_head.forward(hidden)
        }
        fn traced(&self) -> Option<(&Embedding, Option<&LinearProj>)> {
            None
        }
        fn target_lm_head_qlinear(&self) -> Option<&QuantizedLinear> {
            Some(self.lm_head)
        }
    }

    let target = mlx_core::models::qwen3_5::config::Qwen3_5Config {
        rope_scaling: None,
        qwen35_gguf_gdn_layout: None,
        kv_format: None,
        vocab_size: 64,
        hidden_size: 256,
        num_layers: 4,
        num_heads: 4,
        num_kv_heads: 2,
        intermediate_size: 512,
        rms_norm_eps: 1e-6,
        head_dim: 128,
        tie_word_embeddings: false,
        attention_bias: false,
        max_position_embeddings: 512,
        pad_token_id: 0,
        eos_token_id: 2,
        bos_token_id: 1,
        linear_num_value_heads: 2,
        linear_num_key_heads: 2,
        linear_key_head_dim: 8,
        linear_value_head_dim: 8,
        linear_conv_kernel_dim: 4,
        full_attention_interval: 4,
        partial_rotary_factor: 0.25,
        rope_theta: 10_000.0,
        paged_cache_memory_mb: None,
        paged_block_size: None,
        n_mtp_layers: 0,
    };
    let mut model = super::tiny_dflash2_model_with_block(&target, 7).unwrap();
    model.config.sliding_window = 64;
    model.selector.top_k = 16;
    model.configure_dense_execution();

    let mut embedding = Embedding::new(64, 256).unwrap();
    embedding
        .load_weight(&MxArray::random_normal(&[64, 256], 0.0, 0.5, Some(DType::BFloat16)).unwrap())
        .unwrap();
    let dense_head = MxArray::random_normal(&[64, 256], 0.0, 0.2, Some(DType::BFloat16)).unwrap();
    let mut qw = std::ptr::null_mut();
    let mut qs = std::ptr::null_mut();
    let mut qb = std::ptr::null_mut();
    let mode = std::ffi::CString::new("affine").unwrap();
    assert!(unsafe {
        mlx_sys::mlx_quantize(
            dense_head.as_raw_ptr(),
            32,
            8,
            mode.as_ptr(),
            &mut qw,
            &mut qs,
            &mut qb,
        )
    });
    let lm_head = QuantizedLinear::new(
        MxArray::from_handle(qw, "qw").unwrap(),
        MxArray::from_handle(qs, "qs").unwrap(),
        Some(MxArray::from_handle(qb, "qb").unwrap()),
        None,
        32,
        8,
        "affine".to_string(),
    );
    lm_head.eval_packed_arrays("test_embedded_lm_head").unwrap();

    let fused = MxArray::random_normal(&[1, 16, 256], 0.0, 1.0, Some(DType::BFloat16)).unwrap();
    let tokens: Vec<u32> = (0..16).map(|t| 1 + (t % 20)).collect();
    let mut ctx_compiled = super::DFlash2ContextCache::new(&model.config);
    let mut ctx_eager = super::DFlash2ContextCache::new(&model.config);
    ctx_compiled.append(&model, &fused, 0, &tokens).unwrap();
    ctx_eager.append(&model, &fused, 0, &tokens).unwrap();
    ctx_compiled.eval().unwrap();
    ctx_eager.eval().unwrap();

    let mut view = EmbeddedQLinearView {
        embedding: &embedding,
        lm_head: &lm_head,
    };
    // Cycle 0: warms up `compiled.prepared = true`.
    let (c0, s0) = model
        .propose_tree_lattice_arrays_embedded(&mut view, &mut ctx_compiled, 5, 7)
        .unwrap();
    MxArray::eval_arrays(&[&c0, &s0]).unwrap();
    assert!(model.compiled.prepared.load(super::Ordering::Relaxed));

    // Cycle 1 & 2: compiled replay must match eager bit-for-bit and trace once!
    for anchor in [7u32, 11u32] {
        let (cc, cs) = model
            .propose_tree_lattice_arrays_embedded(&mut view, &mut ctx_compiled, anchor, 7)
            .unwrap();
        MxArray::eval_arrays(&[&cc, &cs]).unwrap();

        model
            .compiled
            .disabled
            .store(true, super::Ordering::Relaxed);
        let (ec, es) = model
            .propose_tree_lattice_arrays_embedded(&mut view, &mut ctx_eager, anchor, 7)
            .unwrap();
        MxArray::eval_arrays(&[&ec, &es]).unwrap();
        model
            .compiled
            .disabled
            .store(false, super::Ordering::Relaxed);

        assert_eq!(
            cc.to_int32().unwrap().as_ref(),
            ec.to_int32().unwrap().as_ref(),
            "compiled embedded lattice candidates mismatch for anchor={anchor}"
        );
        assert_eq!(
            cs.to_float32().unwrap().as_ref(),
            es.to_float32().unwrap().as_ref(),
            "compiled embedded lattice scores mismatch for anchor={anchor}"
        );
    }
    assert_eq!(
        model.compiled.traces.load(super::Ordering::Relaxed),
        1,
        "fixed-width compiled embedded lattice must trace once and replay without retracing"
    );
}

mod adaptive_budget_tests {
    use mlx_sys as sys;
    use napi::bindgen_prelude::*;

    use mlx_core::array::MxArray;

    #[test]
    fn confidence_preserves_greedy_path_and_drives_lazy_budget() -> Result<()> {
        if !unsafe { sys::mlx_metal_is_available() } {
            return Ok(());
        }
        let candidates = MxArray::from_int32(&(0..7 * 16).collect::<Vec<_>>(), &[1, 7, 16])?;
        let scores = (0..7 * 16 * 16)
            .map(|i| ((i * 17 % 83) as f32 - 41.0) * 0.07)
            .collect::<Vec<_>>();
        let table = MxArray::from_float32(&scores, &[7, 16, 16])?;
        let mut old = std::ptr::null_mut();
        let mut path = std::ptr::null_mut();
        let mut confidence = std::ptr::null_mut();
        assert!(unsafe {
            sys::mlx_dflash2_greedy_path(candidates.as_raw_ptr(), table.as_raw_ptr(), &mut old)
        });
        assert!(unsafe {
            sys::mlx_dflash2_greedy_path_confidence(
                candidates.as_raw_ptr(),
                table.as_raw_ptr(),
                &mut path,
                &mut confidence,
            )
        });
        let old = MxArray::from_handle(old, "old")?;
        let path = MxArray::from_handle(path, "path")?;
        let confidence = MxArray::from_handle(confidence, "confidence")?;
        let params = mlx_core::models::qwen3_5::verify_budget::VerifyBudget::default()
            .parameters(false, true);
        let mut values = vec![params.acceptance.slope];
        values.extend(params.acceptance.intercepts);
        values.extend(params.costs);
        values.push(0.0);
        let parameters = MxArray::from_float32(&values, &[18])?;
        let budget = MxArray::from_handle(
            unsafe {
                sys::mlx_dflash2_verify_budget(confidence.as_raw_ptr(), parameters.as_raw_ptr())
            },
            "budget",
        )?;
        // One root evaluation traverses selector -> confidence -> budget.
        MxArray::eval_arrays(&[&old, &path, &budget])?;
        assert_eq!(old.to_int32()?.as_ref(), path.to_int32()?.as_ref());
        let confidence_values = confidence.to_float32()?;
        let selected = path.to_int32()?;
        let mut predecessor = 0;
        for position in 0..7 {
            let row =
                &scores[(position * 16 + predecessor) * 16..(position * 16 + predecessor + 1) * 16];
            let chosen = selected[position] as usize % 16;
            let expected = 1.0 / row.iter().map(|v| (*v - row[chosen]).exp()).sum::<f32>();
            assert!((confidence_values[position] - expected).abs() < 2e-6);
            predecessor = chosen;
        }
        let mut expected = 1.0f32;
        let mut survival = 1.0f32;
        let mut best = expected / params.costs[1];
        let mut rows = 1;
        for position in 0..7 {
            let q = confidence_values[position].clamp(1e-6, 1.0 - 1e-6);
            let z = params.acceptance.slope * (q / (1.0 - q)).ln()
                + params.acceptance.intercepts[position];
            survival *= 1.0 / (1.0 + (-z).exp());
            expected += survival;
            let value = expected / params.costs[position + 2];
            if value > best {
                best = value;
                rows = position + 2;
            }
        }
        assert_eq!(budget.item_at_int32(0)?, rows as i32);
        values[17] = 1.0;
        let parameters = MxArray::from_float32(&values, &[18])?;
        let all = MxArray::from_handle(
            unsafe {
                sys::mlx_dflash2_verify_budget(confidence.as_raw_ptr(), parameters.as_raw_ptr())
            },
            "all",
        )?;
        assert_eq!(all.item_at_int32(0)?, 8);
        Ok(())
    }
}

#[test]
fn inkling2_dflash2_config_parses_and_validates_target_contract() {
    let parse_json = |value: &serde_json::Value| {
        let dir =
            std::env::temp_dir().join(format!("mlx-dflash2-inkling2-cfg-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), value.to_string()).unwrap();
        let result = super::read_dflash2_config(&dir);
        let _ = std::fs::remove_dir_all(&dir);
        result
    };

    let mut inkling2_json = serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "attention_bias": false,
        "attention_dropout": 0.0,
        "bos_token_id": null,
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "final_logit_softcapping": 30.0,
            "mask_token_id": 200056,
            "selector_rank": 256,
            "selector_softcap_mode": "after_correction",
            "selector_top_k": 16,
            "target_layer_ids": [5, 23, 41, 48]
        },
        "dtype": "bfloat16",
        "eos_token_id": null,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 2304,
        "initializer_range": 0.02,
        "intermediate_size": 6912,
        "is_causal": false,
        "layer_types": [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention"
        ],
        "max_position_embeddings": 1048576,
        "max_window_layers": 5,
        "model_type": "qwen3",
        "num_attention_heads": 32,
        "num_hidden_layers": 5,
        "num_key_value_heads": 8,
        "num_target_layers": 48,
        "pad_token_id": null,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "rope_theta": 10000.0,
            "rope_type": "default"
        },
        "sliding_window": 2048,
        "tie_word_embeddings": false,
        "use_cache": false,
        "use_sliding_window": true,
        "vocab_size": 201024
    });

    let config = parse_json(&inkling2_json).expect("Inkling-2-Mini DFlash2 config must parse");
    assert_eq!(config.target_layers, vec![5, 23, 41, 48]);
    assert_eq!(config.target_num_layers, Some(48));
    assert_eq!(config.capture_final_norm, None);
    assert_eq!(config.final_logit_softcapping, Some(30.0));
    assert_eq!(
        config.selector_softcap_mode.as_deref(),
        Some("after_correction")
    );
    assert_eq!(config.post_edge_softcap(), Some(30.0));
    assert_eq!(config.valid_vocab_size, None);
    assert_eq!(config.effective_valid_vocab_size(), 201024);
    assert_eq!(config.hidden_size, 2304);
    assert_eq!(config.intermediate_size, 6912);
    assert_eq!(config.num_hidden_layers, 5);
    assert_eq!(config.num_attention_heads, 32);
    assert_eq!(config.num_key_value_heads, 8);
    assert_eq!(config.head_dim, 128);
    assert_eq!(config.sliding_window, 2048);
    assert_eq!(config.vocab_size, 201024);
    assert_eq!(config.mask_token_id, 200056);

    let contract = super::DFlash2TargetContract {
        hidden_size: 2304,
        vocab_size: 201024,
        num_layers: 48,
        valid_vocab_size: Some(200058),
        final_logit_softcapping: Some(30.0),
        allow_final_norm_tap: true,
    };
    config.validate_target(contract).unwrap();

    // Targets that do not support a final-norm tap (e.g. Qwen3.5/Qwen4) must
    // reject `layer == num_layers` (`48 == 48`).
    assert!(
        config
            .validate_target(super::DFlash2TargetContract {
                allow_final_norm_tap: false,
                ..contract
            })
            .is_err()
    );
    assert!(
        config
            .validate_target(super::DFlash2TargetShape::new(2304, 201024, 48))
            .is_err()
    );

    // Softcap mismatch, missing softcap, or wrong layer count are rejected.
    assert!(
        config
            .validate_target(super::DFlash2TargetContract {
                final_logit_softcapping: Some(50.0),
                ..contract
            })
            .is_err()
    );
    assert!(
        config
            .validate_target(super::DFlash2TargetContract {
                final_logit_softcapping: None,
                ..contract
            })
            .is_err()
    );
    assert!(
        config
            .validate_target(super::DFlash2TargetContract {
                num_layers: 47,
                ..contract
            })
            .is_err()
    );
    assert!(
        config
            .validate_target(super::DFlash2TargetContract {
                valid_vocab_size: Some(201025),
                ..contract
            })
            .is_err()
    );

    // Omitting `final_logit_softcapping` in draft config passes target validation
    // so `configure_target_contract` can inherit target softcapping.
    let mut omitted_softcap_json = inkling2_json.clone();
    omitted_softcap_json["dflash_config"]
        .as_object_mut()
        .unwrap()
        .remove("final_logit_softcapping");
    omitted_softcap_json["dflash_config"]
        .as_object_mut()
        .unwrap()
        .remove("selector_softcap_mode");
    let omitted_softcap = parse_json(&omitted_softcap_json).expect("omitted softcap must parse");
    assert_eq!(omitted_softcap.final_logit_softcapping, None);
    assert_eq!(omitted_softcap.selector_softcap_mode, None);
    omitted_softcap.validate_target(contract).unwrap();
    omitted_softcap
        .validate_target(super::DFlash2TargetContract {
            final_logit_softcapping: None,
            ..contract
        })
        .unwrap();

    // Explicit `final_logit_softcapping: 0.0` (disabled) parses as `Some(0.0)`,
    // fails against a target with positive softcapping, and passes against `None`.
    let mut disabled_softcap_json = omitted_softcap_json.clone();
    disabled_softcap_json["dflash_config"]["final_logit_softcapping"] = serde_json::json!(0.0);
    let disabled_softcap = parse_json(&disabled_softcap_json).expect("0.0 softcap must parse");
    assert_eq!(disabled_softcap.final_logit_softcapping, Some(0.0));
    assert_eq!(disabled_softcap.post_edge_softcap(), None);
    assert!(disabled_softcap.validate_target(contract).is_err());
    disabled_softcap
        .validate_target(super::DFlash2TargetContract {
            final_logit_softcapping: None,
            ..contract
        })
        .unwrap();

    // Explicit mismatched positive softcap (`15.0` vs target `30.0`) still fails.
    let mut wrong_softcap_json = inkling2_json.clone();
    wrong_softcap_json["dflash_config"]["final_logit_softcapping"] = serde_json::json!(15.0);
    let wrong_softcap = parse_json(&wrong_softcap_json).expect("15.0 softcap must parse");
    assert!(wrong_softcap.validate_target(contract).is_err());

    // Explicit preview fields (`valid_vocab_size`, `capture_final_norm`) parse
    // and enforce strict agreement with the target contract.
    inkling2_json["dflash_config"]["valid_vocab_size"] = serde_json::json!(200058);
    inkling2_json["dflash_config"]["capture_final_norm"] = serde_json::json!(true);
    let preview = parse_json(&inkling2_json).expect("preview config must parse");
    assert_eq!(preview.valid_vocab_size, Some(200058));
    assert_eq!(preview.effective_valid_vocab_size(), 200058);
    assert_eq!(preview.capture_final_norm, Some(true));
    preview.validate_target(contract).unwrap();
    assert!(
        preview
            .validate_target(super::DFlash2TargetContract {
                valid_vocab_size: Some(201024),
                ..contract
            })
            .is_err()
    );

    // Reject layer_id > num_target_layers (`49 > 48`).
    let mut bad_tap = inkling2_json.clone();
    bad_tap["dflash_config"]["target_layer_ids"] = serde_json::json!([5, 23, 41, 49]);
    assert!(parse_json(&bad_tap).is_err());

    // Reject conflicting capture_final_norm=false when layer 48 == num_target_layers.
    let mut bad_capture = inkling2_json.clone();
    bad_capture["dflash_config"]["capture_final_norm"] = serde_json::json!(false);
    assert!(parse_json(&bad_capture).is_err());

    // Reject unsupported selector_softcap_mode.
    let mut bad_mode = inkling2_json.clone();
    bad_mode["dflash_config"]["selector_softcap_mode"] = serde_json::json!("before_correction");
    assert!(parse_json(&bad_mode).is_err());

    // Reject missing selector_softcap_mode when final_logit_softcapping > 0.
    let mut missing_mode = inkling2_json.clone();
    missing_mode["dflash_config"]
        .as_object_mut()
        .unwrap()
        .remove("selector_softcap_mode");
    assert!(parse_json(&missing_mode).is_err());
}

#[test]
fn valid_vocab_size_excludes_padded_token_ids_from_topk16() {
    let vocab = 96usize;
    let valid_vocab = 64usize;
    let length = 7usize;

    for (top_k, rank, hidden, bf16) in [
        (16usize, 256usize, 64usize, true),
        (4usize, 8usize, 16usize, false),
    ] {
        let mut selector = test_selector(vocab, top_k, rank, hidden);
        selector.valid_vocab_size = Some(valid_vocab);
        if bf16 {
            selector.predecessor_codebook = Embedding::from_weight(
                &selector
                    .predecessor_codebook
                    .get_weight()
                    .astype(DType::BFloat16)
                    .unwrap(),
            )
            .unwrap();
            selector.successor_codebook = Embedding::from_weight(
                &selector
                    .successor_codebook
                    .get_weight()
                    .astype(DType::BFloat16)
                    .unwrap(),
            )
            .unwrap();
            selector.hidden_projection = LinearProj::Standard(
                Linear::from_weights(
                    &selector
                        .hidden_projection
                        .get_weight()
                        .astype(DType::BFloat16)
                        .unwrap(),
                    None,
                )
                .unwrap(),
            );
        }

        // Fill valid tokens [0..valid_vocab) with distinct modest scores and
        // padded tokens [valid_vocab..vocab) with huge +1000.0 logits.
        let mut logits_data = vec![-10.0f32; length * vocab];
        for pos in 0..length {
            for tok in 0..valid_vocab {
                logits_data[pos * vocab + tok] = ((tok * 13 + pos * 7) % valid_vocab) as f32 * 0.1;
            }
            for pad_tok in valid_vocab..vocab {
                logits_data[pos * vocab + pad_tok] = 1000.0 + pad_tok as f32;
            }
        }
        let mut logits =
            MxArray::from_float32(&logits_data, &[1, length as i64, vocab as i64]).unwrap();
        let mut hidden_arr = MxArray::random_normal(
            &[1, length as i64, hidden as i64],
            0.0,
            0.2,
            Some(DType::Float32),
        )
        .unwrap();
        if bf16 {
            logits = logits.astype(DType::BFloat16).unwrap();
            hidden_arr = hidden_arr.astype(DType::BFloat16).unwrap();
        }
        let anchor_ids = MxArray::from_int32(&[3], &[1]).unwrap();
        let (candidates, scores) = selector
            .select_lattice_arrays(&hidden_arr, &logits, &anchor_ids, None)
            .unwrap();
        MxArray::eval_arrays(&[&candidates, &scores]).unwrap();
        let cand_ids = candidates.to_int32().unwrap();
        assert_eq!(cand_ids.len(), length * top_k);
        for &id in cand_ids.as_ref() {
            assert!(
                id >= 0 && (id as usize) < valid_vocab,
                "padded token id {id} leaked past valid_vocab_size={valid_vocab} (top_k={top_k})"
            );
        }

        // Sampled host path also uses `valid_vocab` for SparseDistribution so
        // acceptance checks against unpadded target distributions succeed.
        let (path, sparse_rows) = selector
            .select(&hidden_arr, &logits, 3, 0.8, false, None, &mut rand::rng())
            .unwrap();
        let SelectorPath::Host(tokens) = path else {
            panic!("expected host path");
        };
        assert_eq!(tokens.len(), length);
        assert_eq!(sparse_rows.len(), length);
        let target_dist = mlx_core::sampling::SparseDistribution::from_parts(
            (0..valid_vocab as i32).collect(),
            vec![1.0 / valid_vocab as f64; valid_vocab],
            valid_vocab,
        )
        .unwrap();
        for (&tok, row) in tokens.iter().zip(&sparse_rows) {
            assert!(tok >= 0 && (tok as usize) < valid_vocab);
            let (support, _) = row.candidates();
            assert!(
                support
                    .iter()
                    .all(|&id| id >= 0 && (id as usize) < valid_vocab)
            );
            // Verifies `row.vocab_size == valid_vocab`.
            mlx_core::sampling::accept_with_residual_sparse(
                target_dist.as_row(),
                row.as_row(),
                tok,
                &mut rand::rng(),
            )
            .expect("sparse draft vocab must match unpadded valid_vocab_size");
        }
    }
}

#[test]
fn post_edge_softcap_matches_tanh_formula_and_preserves_zero_softcap_bits() {
    let softcap = 30.0f32;
    let length = 7usize;

    // Exercise both the MLX fallback path (top_k=4, rank=8, Float32) and the
    // production BF16 K=16, Rank=256 path (fused `mlx_dflash2_selector_edges`
    // on CUDA/Metal, MLX fallback on CPU).
    for (top_k, rank, bf16) in [(4usize, 8usize, false), (16usize, 256usize, true)] {
        let vocab = 64usize;
        let mut selector = test_selector(vocab, top_k, rank, 32);
        if bf16 {
            selector.predecessor_codebook = Embedding::from_weight(
                &selector
                    .predecessor_codebook
                    .get_weight()
                    .astype(DType::BFloat16)
                    .unwrap(),
            )
            .unwrap();
            selector.successor_codebook = Embedding::from_weight(
                &selector
                    .successor_codebook
                    .get_weight()
                    .astype(DType::BFloat16)
                    .unwrap(),
            )
            .unwrap();
        }
        let cand_vals: Vec<i32> = (0..length * top_k)
            .map(|i| ((i * 7 + 3) % vocab) as i32)
            .collect();
        let candidates =
            MxArray::from_int32(&cand_vals, &[1, length as i64, top_k as i64]).unwrap();
        // Large magnitudes span [-60, +60] so softcap(30) visibly compresses scores,
        // plus one explicit -inf entry to verify -inf preservation (matching Splash).
        let mut unary_vals: Vec<f32> = (0..length * top_k)
            .map(|i| ((i as f32 * 5.3) % 120.0) - 60.0)
            .collect();
        unary_vals[top_k + 2] = f32::NEG_INFINITY;
        let mut unary =
            MxArray::from_float32(&unary_vals, &[1, length as i64, top_k as i64]).unwrap();
        let mut projected = MxArray::random_normal(
            &[length as i64, 1, rank as i64],
            0.0,
            0.5,
            Some(DType::Float32),
        )
        .unwrap();
        if bf16 {
            unary = unary.astype(DType::BFloat16).unwrap();
            projected = projected.astype(DType::BFloat16).unwrap();
        }
        let anchor = MxArray::from_int32(&[5], &[1]).unwrap();

        selector.post_softcap = None;
        let raw_none = selector
            .edge_scores(&candidates, &unary, &projected, &anchor, length)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();

        selector.post_softcap = Some(0.0);
        let raw_zero = selector
            .edge_scores(&candidates, &unary, &projected, &anchor, length)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();

        assert_eq!(
            raw_none.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            raw_zero.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "softcap=0.0 must be bit-identical to None (top_k={top_k}, bf16={bf16})"
        );

        selector.post_softcap = Some(softcap);
        let capped = selector
            .edge_scores(&candidates, &unary, &projected, &anchor, length)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();

        // When `bf16 == true`, softcapped edge scoring keeps `sum = u_val + edge`
        // in FP32 before `softcap * tanh(clamp(sum / softcap, -20.0, 20.0))`
        // (matching Splash `sampling.metal:1670-1675`). The fused CUDA/Metal
        // kernel (`top_k=16, rank=256`) also keeps `pred * hidden` and the dot
        // product in FP32, whereas the CPU BF16 fallback rounds `pred * hidden`
        // and the matmul output to BF16 before promoting to FP32 for `+ unary`.
        let use_gpu_edges = bf16
            && top_k == 16
            && rank == 256
            && (mlx_core::accelerator::cuda_ops_available()
                || unsafe {
                    mlx_sys::mlx_metal_is_available() && mlx_sys::mlx_default_device() == 1
                });
        let expected_raw: Vec<f32> = if bf16 {
            let pred_w = selector
                .predecessor_codebook
                .get_weight()
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec();
            let succ_w = selector
                .successor_codebook
                .get_weight()
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec();
            let proj_f = projected
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec();
            let unary_f = unary
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec();
            let anchor_id = 5usize;
            let mut sums = vec![0.0f32; length * top_k * top_k];
            for pos in 0..length {
                let h_row = &proj_f[pos * rank..(pos + 1) * rank];
                let num_prev = if pos > 0 { top_k } else { 1 };
                for prev in 0..num_prev {
                    let pid = if pos > 0 {
                        cand_vals[(pos - 1) * top_k + prev] as usize
                    } else {
                        anchor_id
                    };
                    let p_row = &pred_w[pid * rank..(pid + 1) * rank];
                    let ctx: Vec<f32> = (0..rank)
                        .map(|d| {
                            let prod = p_row[d] * h_row[d];
                            if use_gpu_edges {
                                prod
                            } else {
                                half::bf16::from_f32(prod).to_f32()
                            }
                        })
                        .collect();
                    for j in 0..top_k {
                        let cid = cand_vals[pos * top_k + j] as usize;
                        let s_row = &succ_w[cid * rank..(cid + 1) * rank];
                        let mut dot = 0.0f32;
                        for d in 0..rank {
                            dot = ctx[d].mul_add(s_row[d], dot);
                        }
                        let edge = if use_gpu_edges {
                            dot
                        } else {
                            half::bf16::from_f32(dot).to_f32()
                        };
                        let sum = unary_f[pos * top_k + j] + edge;
                        if pos > 0 {
                            sums[(pos * top_k + prev) * top_k + j] = sum;
                        } else {
                            for p in 0..top_k {
                                sums[p * top_k + j] = sum;
                            }
                        }
                    }
                }
            }
            sums
        } else {
            raw_none.clone()
        };

        assert_eq!(capped.len(), expected_raw.len());
        let mut saw_neg_inf = false;
        let mut saw_compressed = false;
        for (idx, (&raw, &got)) in expected_raw.iter().zip(&capped).enumerate() {
            if raw == f32::NEG_INFINITY {
                assert_eq!(
                    got,
                    f32::NEG_INFINITY,
                    "idx {idx}: -inf must stay -inf under softcap (top_k={top_k}, bf16={bf16})"
                );
                saw_neg_inf = true;
            } else {
                let expected = softcap * (raw / softcap).clamp(-20.0, 20.0).tanh();
                if raw.abs() > 35.0 {
                    saw_compressed = true;
                }
                assert!(
                    (got - expected).abs() <= 2e-5,
                    "idx {idx}: raw={raw} got={got} expected={expected} (top_k={top_k}, bf16={bf16})"
                );
            }
        }
        assert!(saw_neg_inf, "fixture must exercise -inf preservation");
        assert!(
            saw_compressed,
            "fixture must exercise non-linear softcap compression"
        );
    }
}

#[test]
fn optional_mask_embedding_loads_and_splices_block_rows() {
    let config = checkpoint_inventory_config();
    let hidden = config.hidden_size as i64;
    let write_base_checkpoint = |dir: &std::path::Path, include_inline_mask: bool| {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "architectures": ["DFlash2DraftModel"],
                "hidden_size": config.hidden_size,
                "intermediate_size": config.intermediate_size,
                "num_hidden_layers": config.num_hidden_layers,
                "num_target_layers": config.target_num_layers,
                "num_attention_heads": config.num_attention_heads,
                "num_key_value_heads": config.num_key_value_heads,
                "head_dim": config.head_dim,
                "vocab_size": config.vocab_size,
                "rms_norm_eps": config.rms_norm_eps,
                "max_position_embeddings": config.max_position_embeddings,
                "sliding_window": config.sliding_window,
                "layer_types": ["sliding_attention"],
                "rope_theta": config.rope_theta,
                "dflash_config": {
                    "block_size": config.block_size + 1,
                    "conv_group_size": config.conv_group_size,
                    "conv_kernel_size": config.conv_kernel_size,
                    "mask_token_id": config.mask_token_id,
                    "selector_rank": config.selector_rank,
                    "selector_top_k": config.selector_top_k,
                    "target_layer_ids": config.target_layers,
                },
            })
            .to_string(),
        )
        .unwrap();
        let mut tensors = super::expected_tensor_shapes(&config)
            .into_iter()
            .map(|(name, shape)| {
                let array =
                    MxArray::random_normal(&shape, 0.0, 0.02, Some(DType::BFloat16)).unwrap();
                (name, array)
            })
            .collect::<std::collections::HashMap<_, _>>();
        if include_inline_mask {
            let mask_vals: Vec<f32> = (0..hidden).map(|i| (i as f32 + 1.0) * 0.25).collect();
            let mask = MxArray::from_float32(&mask_vals, &[hidden])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            tensors.insert("mask_embedding".into(), mask);
        }
        mlx_core::utils::safetensors::save_safetensors(
            dir.join("model.safetensors"),
            &mut tensors,
            None,
        )
        .unwrap();
    };

    // Case 1: inline `mask_embedding` in `model.safetensors`.
    let inline_dir =
        std::env::temp_dir().join(format!("mlx-dflash2-mask-inline-{}", uuid::Uuid::new_v4()));
    write_base_checkpoint(&inline_dir, true);
    let (model, _bytes) = super::load_dflash2(&inline_dir).unwrap();
    let _ = std::fs::remove_dir_all(&inline_dir);
    let mask = model
        .mask_embedding()
        .expect("inline mask_embedding must load");
    assert_eq!(mask.shape().unwrap().as_ref(), &[hidden]);
    if mlx_core::accelerator::cuda_ops_available() {
        assert_eq!(
            mask.cuda_host_bytes(),
            0,
            "mask_embedding must be promoted to CUDA device memory"
        );
    }

    // Splicing preserves row 0 (anchor) and overwrites rows 1..8 with `mask_embedding`.
    let block_emb = MxArray::zeros(&[1, 8, hidden], Some(DType::BFloat16)).unwrap();
    let anchor_row = MxArray::ones(&[1, 1, hidden], Some(DType::BFloat16)).unwrap();
    let input_emb =
        MxArray::concatenate(&anchor_row, &block_emb.slice_axis(1, 1, 8).unwrap(), 1).unwrap();
    let spliced = model.splice_mask_embedding(&input_emb).unwrap();
    assert_eq!(
        bits(&spliced.slice_axis(1, 0, 1).unwrap()),
        bits(&anchor_row)
    );
    let want_mask = bits(mask);
    for row in 1..8i64 {
        assert_eq!(
            bits(&spliced.slice_axis(1, row, row + 1).unwrap()),
            want_mask,
            "row {row} must equal mask_embedding"
        );
    }

    // Case 2: sidecar `mask_embedding.safetensors`.
    let sidecar_dir =
        std::env::temp_dir().join(format!("mlx-dflash2-mask-sidecar-{}", uuid::Uuid::new_v4()));
    write_base_checkpoint(&sidecar_dir, false);
    let mut sidecar_map = std::collections::HashMap::from([(
        "mask_embedding".to_string(),
        MxArray::ones(&[hidden], Some(DType::BFloat16)).unwrap(),
    )]);
    mlx_core::utils::safetensors::save_safetensors(
        sidecar_dir.join("mask_embedding.safetensors"),
        &mut sidecar_map,
        None,
    )
    .unwrap();
    let (sidecar_model, _) = super::load_dflash2(&sidecar_dir).unwrap();
    assert!(sidecar_model.mask_embedding().is_some());
    let _ = std::fs::remove_dir_all(&sidecar_dir);

    // Case 3: duplicate `mask_embedding` in both files is rejected.
    let dup_dir =
        std::env::temp_dir().join(format!("mlx-dflash2-mask-dup-{}", uuid::Uuid::new_v4()));
    write_base_checkpoint(&dup_dir, true);
    let mut dup_map = std::collections::HashMap::from([(
        "mask_embedding".to_string(),
        MxArray::ones(&[hidden], Some(DType::BFloat16)).unwrap(),
    )]);
    mlx_core::utils::safetensors::save_safetensors(
        dup_dir.join("mask_embedding.safetensors"),
        &mut dup_map,
        None,
    )
    .unwrap();
    assert!(super::load_dflash2(&dup_dir).is_err());
    let _ = std::fs::remove_dir_all(&dup_dir);

    // Case 4: wrong shape for `mask_embedding` is rejected before GPU eval.
    let mut bad_params = checkpoint_inventory();
    bad_params.insert(
        "mask_embedding".into(),
        MxArray::zeros(&[hidden / 2], Some(DType::BFloat16)).unwrap(),
    );
    assert!(
        super::validate_tensor_inventory(&bad_params, &config)
            .unwrap_err()
            .to_string()
            .contains("mask_embedding")
    );
}

#[test]
fn propose_tree_lattice_embedded_compiled_supports_standard_bf16_lm_head() {
    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    struct EmbeddedStandardLinearView<'a> {
        embedding: &'a Embedding,
        lm_head: &'a LinearProj,
    }
    impl super::DFlash2TargetView for EmbeddedStandardLinearView<'_> {
        fn embed(&mut self, block: &MxArray, _ids: &[i32]) -> napi::Result<MxArray> {
            self.embedding.forward(block)
        }
        fn logits(&mut self, hidden: &MxArray) -> napi::Result<MxArray> {
            self.lm_head.forward_logits(hidden)
        }
        fn traced(&self) -> Option<(&Embedding, Option<&LinearProj>)> {
            None
        }
        fn target_lm_head_proj(&self) -> Option<&LinearProj> {
            Some(self.lm_head)
        }
    }

    let target = mlx_core::models::qwen3_5::config::Qwen3_5Config {
        rope_scaling: None,
        qwen35_gguf_gdn_layout: None,
        kv_format: None,
        vocab_size: 64,
        hidden_size: 256,
        num_layers: 4,
        num_heads: 4,
        num_kv_heads: 2,
        intermediate_size: 512,
        rms_norm_eps: 1e-6,
        head_dim: 128,
        tie_word_embeddings: false,
        attention_bias: false,
        max_position_embeddings: 512,
        pad_token_id: 0,
        eos_token_id: 2,
        bos_token_id: 1,
        linear_num_value_heads: 2,
        linear_num_key_heads: 2,
        linear_key_head_dim: 8,
        linear_value_head_dim: 8,
        linear_conv_kernel_dim: 4,
        full_attention_interval: 4,
        partial_rotary_factor: 0.25,
        rope_theta: 10_000.0,
        paged_cache_memory_mb: None,
        paged_block_size: None,
        n_mtp_layers: 0,
    };
    let mut model = super::tiny_dflash2_model_with_block(&target, 7).unwrap();
    model.config.sliding_window = 64;
    model.config.selector_top_k = 16;
    model.config.final_logit_softcapping = Some(30.0);
    model.config.selector_softcap_mode = Some("after_correction".to_string());
    model.selector.top_k = 16;
    model.selector.post_softcap = Some(30.0);
    model
        .configure_target_contract(super::DFlash2TargetContract {
            hidden_size: 256,
            vocab_size: 64,
            num_layers: 4,
            valid_vocab_size: Some(48),
            final_logit_softcapping: Some(30.0),
            allow_final_norm_tap: false,
        })
        .unwrap();
    model.configure_dense_execution();

    let mut embedding = Embedding::new(64, 256).unwrap();
    embedding
        .load_weight(&MxArray::random_normal(&[64, 256], 0.0, 0.5, Some(DType::BFloat16)).unwrap())
        .unwrap();
    let dense_head = MxArray::random_normal(&[64, 256], 0.0, 0.5, Some(DType::BFloat16)).unwrap();
    dense_head.eval();
    let lm_head = LinearProj::Standard(Linear::from_weights(&dense_head, None).unwrap());

    let fused = MxArray::random_normal(&[1, 16, 256], 0.0, 1.0, Some(DType::BFloat16)).unwrap();
    let tokens: Vec<u32> = (0..16).map(|t| 1 + (t % 20)).collect();
    let mut ctx_compiled = super::DFlash2ContextCache::new(&model.config);
    let mut ctx_eager = super::DFlash2ContextCache::new(&model.config);
    ctx_compiled.append(&model, &fused, 0, &tokens).unwrap();
    ctx_eager.append(&model, &fused, 0, &tokens).unwrap();
    ctx_compiled.eval().unwrap();
    ctx_eager.eval().unwrap();

    let mut view = EmbeddedStandardLinearView {
        embedding: &embedding,
        lm_head: &lm_head,
    };
    let (c0, s0) = model
        .propose_tree_lattice_arrays_embedded(&mut view, &mut ctx_compiled, 5, 7)
        .unwrap();
    MxArray::eval_arrays(&[&c0, &s0]).unwrap();
    assert!(model.compiled.prepared.load(super::Ordering::Relaxed));

    for anchor in [7u32, 11u32] {
        let (cc, cs) = model
            .propose_tree_lattice_arrays_embedded(&mut view, &mut ctx_compiled, anchor, 7)
            .unwrap();
        MxArray::eval_arrays(&[&cc, &cs]).unwrap();

        model
            .compiled
            .disabled
            .store(true, super::Ordering::Relaxed);
        let (ec, es) = model
            .propose_tree_lattice_arrays_embedded(&mut view, &mut ctx_eager, anchor, 7)
            .unwrap();
        MxArray::eval_arrays(&[&ec, &es]).unwrap();
        model
            .compiled
            .disabled
            .store(false, super::Ordering::Relaxed);

        let cc_ids = cc.to_int32().unwrap();
        let cs_vals = cs.to_float32().unwrap();
        assert_eq!(cc_ids.as_ref(), ec.to_int32().unwrap().as_ref());
        assert_eq!(cs_vals.as_ref(), es.to_float32().unwrap().as_ref());
        assert!(
            cc_ids.as_ref().iter().all(|&id| (0..48).contains(&id)),
            "compiled Standard BF16 lm_head must honor valid_vocab_size=48"
        );
        assert!(
            cs_vals.as_ref().iter().all(|&s| s.abs() <= 30.0001),
            "compiled Standard BF16 lm_head must honor post-edge softcap=30.0"
        );
    }
    assert_eq!(
        model.compiled.traces.load(super::Ordering::Relaxed),
        1,
        "Standard BF16 compiled embedded lattice must trace once and replay"
    );
}

#[test]
fn inkling2_spanned_layout_wide_tokens_and_candidate_remap() {
    use super::spanned_head::{
        INKLING2_DEFAULT_LOW_END, INKLING2_TAIL_TILE_END, INKLING2_TAIL_TILE_START,
        INKLING2_VALID_VOCAB_SIZE, INKLING2_VOCAB_SIZE, is_wide_vocab_token_for,
        parse_inkling2_spanned_low_end, remap_spanned_candidate_ids, spanned_vocab_layout_for,
    };

    // Env override parser enforces 64-aligned values strictly inside [64, 199_936).
    assert_eq!(
        parse_inkling2_spanned_low_end(None),
        INKLING2_DEFAULT_LOW_END
    );
    assert_eq!(parse_inkling2_spanned_low_end(Some("98304")), 98_304);
    assert_eq!(parse_inkling2_spanned_low_end(Some("131072")), 131_072);
    assert_eq!(
        parse_inkling2_spanned_low_end(Some("100000")),
        INKLING2_DEFAULT_LOW_END
    );
    assert_eq!(
        parse_inkling2_spanned_low_end(Some("0")),
        INKLING2_DEFAULT_LOW_END
    );
    assert_eq!(
        parse_inkling2_spanned_low_end(Some("199936")),
        INKLING2_DEFAULT_LOW_END
    );
    assert_eq!(
        parse_inkling2_spanned_low_end(Some("bad")),
        INKLING2_DEFAULT_LOW_END
    );

    // Default Inkling-2-Mini 131K layout (`[0, 131_072) U [199_936, 200_058)`).
    let layout = spanned_vocab_layout_for(
        INKLING2_VOCAB_SIZE as usize,
        Some(INKLING2_VALID_VOCAB_SIZE as usize),
        Some(INKLING2_DEFAULT_LOW_END),
    )
    .expect("Inkling-2-Mini layout must resolve");
    assert_eq!(layout.vocab_size, INKLING2_VOCAB_SIZE);
    assert_eq!(layout.valid_vocab_size, INKLING2_VALID_VOCAB_SIZE);
    assert_eq!(layout.low_end, 131_072);
    assert_eq!(layout.high_start, 199_936);
    assert_eq!(layout.tail_tile_start, INKLING2_TAIL_TILE_START);
    assert_eq!(layout.tail_tile_end, INKLING2_TAIL_TILE_END);
    assert_eq!(layout.tail_skip_front, 0);
    assert_eq!(layout.tail_keep_end, 122);
    assert_eq!(layout.id_shift, 68_864);
    assert_eq!(layout.packed_vocab_size(), 131_194);

    // Narrow tokens: `< 131_072` and `>= 199_936` (including all 60 special tokens).
    for narrow in [0u32, 1, 98_304, 131_071, 199_936, 199_998, 200_056, 200_057] {
        assert!(
            !layout.is_wide_token(narrow),
            "token {narrow} must be narrow for Inkling-2-Mini"
        );
    }
    // Wide tokens: `[131_072, 199_936)`.
    for wide in [131_072u32, 150_000, 199_935] {
        assert!(
            layout.is_wide_token(wide),
            "token {wide} must be wide for Inkling-2-Mini"
        );
    }

    // Verify `is_wide_vocab_token_for` and `DFlash2ContextCache` tracking when
    // default low_end is active (no `MLX_DFLASH2_SPANNED_LOW_END` override).
    if std::env::var("MLX_DFLASH2_SPANNED_LOW_END").is_err() {
        assert!(!is_wide_vocab_token_for(
            INKLING2_VOCAB_SIZE as usize,
            98_304
        ));
        assert!(!is_wide_vocab_token_for(
            INKLING2_VOCAB_SIZE as usize,
            131_071
        ));
        assert!(is_wide_vocab_token_for(
            INKLING2_VOCAB_SIZE as usize,
            131_072
        ));
        assert!(is_wide_vocab_token_for(
            INKLING2_VOCAB_SIZE as usize,
            199_935
        ));
        assert!(!is_wide_vocab_token_for(
            INKLING2_VOCAB_SIZE as usize,
            199_936
        ));
        assert!(!is_wide_vocab_token_for(
            INKLING2_VOCAB_SIZE as usize,
            200_056
        ));

        let inkling_cfg = DFlash2Config {
            vocab_size: INKLING2_VOCAB_SIZE as usize,
            valid_vocab_size: Some(INKLING2_VALID_VOCAB_SIZE as usize),
            ..checkpoint_inventory_config()
        };
        let mut ctx = DFlash2ContextCache::new(&inkling_cfg);
        assert!(!ctx.wide_vocab());
        ctx.observe_tokens(&[0, 100, 98_304, 131_071, 199_936, 199_998, 200_056, 200_057]);
        assert!(
            !ctx.wide_vocab(),
            "o200k BPE (<131072) and special tokens (>=199936) must stay narrow"
        );
        ctx.observe_token(131_072);
        assert!(
            ctx.wide_vocab(),
            "token 131_072 must permanently widen the turn"
        );
        ctx.observe_token(42);
        assert!(ctx.wide_vocab());
        ctx.reset();
        assert!(!ctx.wide_vocab());
        ctx.observe_token(200_056);
        assert!(!ctx.wide_vocab());
        ctx.observe_token(199_935);
        assert!(ctx.wide_vocab());
    }

    // Candidate ID remapping: `< 131_072` unchanged, `131_072 + k -> 199_936 + k`.
    let raw = MxArray::from_int32(
        &[
            0, 1, 98_304, 131_071, 131_072, 131_073, 131_134, 131_192, 131_193,
        ],
        &[1, 1, 9],
    )
    .unwrap();
    let remapped = remap_spanned_candidate_ids(&raw, layout)
        .unwrap()
        .to_int32()
        .unwrap();
    assert_eq!(
        remapped.as_ref(),
        &[
            0, 1, 98_304, 131_071, 199_936, 199_937, 199_998, 200_056, 200_057
        ]
    );

    // Override low_end=98_304 (`[0, 98_304) U [199_936, 200_058)`, shift +101_632).
    let layout_98k = spanned_vocab_layout_for(
        INKLING2_VOCAB_SIZE as usize,
        Some(INKLING2_VALID_VOCAB_SIZE as usize),
        Some(98_304),
    )
    .unwrap();
    assert_eq!(layout_98k.low_end, 98_304);
    assert_eq!(layout_98k.id_shift, 101_632);
    assert_eq!(layout_98k.packed_vocab_size(), 98_426);
    assert!(!layout_98k.is_wide_token(98_303));
    assert!(layout_98k.is_wide_token(98_304));
    let raw_98k = MxArray::from_int32(&[98_303, 98_304, 98_425], &[1, 1, 3]).unwrap();
    let remapped_98k = remap_spanned_candidate_ids(&raw_98k, layout_98k)
        .unwrap()
        .to_int32()
        .unwrap();
    assert_eq!(remapped_98k.as_ref(), &[98_303, 199_936, 200_057]);
}

#[test]
fn qwen38_spanned_layout_remains_unchanged() {
    use super::spanned_head::{
        QWEN38_SPANNED_HIGH_START, QWEN38_SPANNED_LOW_END, QWEN38_SPANNED_TAIL_TILE_START,
        QWEN38_SPANNED_VOCAB_SIZE, is_wide_vocab_token, is_wide_vocab_token_for,
        remap_spanned_candidate_ids, spanned_vocab_layout_for,
    };

    // Even if an Inkling-2-Mini low_end override is passed, Qwen3.8 stays fixed at 98_304.
    let layout = spanned_vocab_layout_for(QWEN38_SPANNED_VOCAB_SIZE as usize, None, Some(131_072))
        .expect("Qwen3.8 spanned layout must resolve");
    assert_eq!(layout.vocab_size, QWEN38_SPANNED_VOCAB_SIZE);
    assert_eq!(layout.valid_vocab_size, QWEN38_SPANNED_VOCAB_SIZE);
    assert_eq!(layout.low_end, QWEN38_SPANNED_LOW_END);
    assert_eq!(layout.high_start, QWEN38_SPANNED_HIGH_START);
    assert_eq!(layout.tail_tile_start, QWEN38_SPANNED_TAIL_TILE_START);
    assert_eq!(layout.tail_tile_end, QWEN38_SPANNED_VOCAB_SIZE);
    assert_eq!(layout.tail_skip_front, 32);
    assert_eq!(layout.tail_keep_end, 320);
    assert_eq!(layout.id_shift, 149_728);
    assert_eq!(layout.packed_vocab_size(), 98_592);

    // Narrower `valid_vocab_size < 248_320` stays declined for Qwen3.8.
    assert!(
        spanned_vocab_layout_for(QWEN38_SPANNED_VOCAB_SIZE as usize, Some(240_000), None).is_none()
    );

    for tok in [0u32, 98_303, 98_304, 131_072, 248_031, 248_032, 248_319] {
        assert_eq!(
            is_wide_vocab_token_for(QWEN38_SPANNED_VOCAB_SIZE as usize, tok),
            is_wide_vocab_token(tok),
            "Qwen3.8 wide check mismatch for token {tok}"
        );
    }
    assert!(!is_wide_vocab_token_for(
        QWEN38_SPANNED_VOCAB_SIZE as usize,
        98_303
    ));
    assert!(is_wide_vocab_token_for(
        QWEN38_SPANNED_VOCAB_SIZE as usize,
        98_304
    ));
    assert!(is_wide_vocab_token_for(
        QWEN38_SPANNED_VOCAB_SIZE as usize,
        248_031
    ));
    assert!(!is_wide_vocab_token_for(
        QWEN38_SPANNED_VOCAB_SIZE as usize,
        248_032
    ));

    let raw = MxArray::from_int32(&[0, 98_303, 98_304, 98_591], &[1, 1, 4]).unwrap();
    let remapped = remap_spanned_candidate_ids(&raw, layout)
        .unwrap()
        .to_int32()
        .unwrap();
    assert_eq!(remapped.as_ref(), &[0, 98_303, 248_032, 248_319]);
}

#[test]
fn draft_af4g64_head_matches_bf16_and_q8_topk16_and_excludes_padding() {
    use super::EmbeddedLmHead;
    use super::spanned_head::{SpannedVocabLayout, build_draft_af4g64_head};
    use mlx_core::models::quantized_linear::QuantizedLinear;

    // Scaled Inkling-2-Mini geometry:
    // - vocab_size = 512, valid_vocab_size = 442 (+6 zero-pad rows -> 448 = 7 * 64)
    // - hidden_size = 1024 (hits CUDA `mlx_affine_q4_g64_few_cuda` when run on CUDA!)
    // - spanned layout: [0, 256) U [384, 442), tail tile [384, 448) (64 rows, drop last 6)
    const VOCAB: usize = 512;
    const VALID_VOCAB: usize = 442;
    const PADDED_VALID: usize = 448;
    const LOW_END: usize = 256;
    const TAIL_START: usize = 384;
    const HIDDEN: usize = 1024;
    const ROWS: usize = 7;

    let spanned_layout = SpannedVocabLayout {
        vocab_size: VOCAB as i64,
        valid_vocab_size: VALID_VOCAB as i64,
        low_end: LOW_END as i64,
        high_start: TAIL_START as i64,
        tail_tile_start: TAIL_START as i64,
        tail_tile_end: PADDED_VALID as i64,
        tail_skip_front: 0,
        tail_keep_end: (VALID_VOCAB - TAIL_START) as i64,
        id_shift: (TAIL_START - LOW_END) as i32,
    };

    // Deterministic well-conditioned hidden activations (`[1, 7, 1024]`) and weights (`[512, 1024]`).
    // Give padding rows `[442..512)` huge positive weights aligned with `x` so any
    // padding leak would immediately dominate top-16.
    let mut state = 0x51A8_5B01u64;
    let mut next_f32 = || -> f32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 40) as f32) / 16_777_216.0;
        u * 2.0 - 1.0
    };
    let mut x_vals = Vec::with_capacity(ROWS * HIDDEN);
    for _ in 0..ROWS * HIDDEN {
        x_vals.push(next_f32() * 0.5 + 0.25);
    }
    let x = MxArray::from_float32(&x_vals, &[1, ROWS as i64, HIDDEN as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();

    let mut w_vals = vec![0.0f32; VOCAB * HIDDEN];
    for row in 0..VALID_VOCAB {
        // Give each valid row a distinct scale so top-16 ordering is well separated.
        let scale = 0.08 + ((row * 37) % 100) as f32 * 0.004;
        for col in 0..HIDDEN {
            w_vals[row * HIDDEN + col] = next_f32() * scale;
        }
    }
    // Deliberately make rows in the spanned tail `[384..442)` strong candidates too
    // so selector remapping of tail IDs is exercised alongside low-span IDs.
    for (k, row) in (TAIL_START..TAIL_START + 4).enumerate() {
        for col in 0..HIDDEN {
            w_vals[row * HIDDEN + col] = x_vals[k * HIDDEN + col] * 0.45;
        }
    }
    // Poison padding rows `[442..512)` with huge logits aligned with `x`.
    for row in VALID_VOCAB..VOCAB {
        for col in 0..HIDDEN {
            w_vals[row * HIDDEN + col] = 10.0;
        }
    }
    let w_bf16 = MxArray::from_float32(&w_vals, &[VOCAB as i64, HIDDEN as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    w_bf16.eval();

    // Source 1: Standard BF16 `lm_head`.
    let std_head = LinearProj::Standard(Linear::from_weights(&w_bf16, None).unwrap());

    // Source 2: Symmetric Q8_0 (`bits=8, group_size=32, F16 scales, biases=None`),
    // matching Inkling-2-Mini GGUF `lm_head` after `try_compact_symmetric_q8_f16()`.
    let groups_q8 = HIDDEN / 32;
    let mut q8_words = vec![0u32; VOCAB * (HIDDEN / 4)];
    let mut q8_scales = vec![0.0f32; VOCAB * groups_q8];
    for row in 0..VOCAB {
        for g in 0..groups_q8 {
            let base = row * HIDDEN + g * 32;
            let amax = w_vals[base..base + 32]
                .iter()
                .fold(0.0f32, |m, &v| m.max(v.abs()));
            let sc = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            q8_scales[row * groups_q8 + g] = sc;
            for q in 0..8 {
                let mut word = 0u32;
                for b in 0..4 {
                    let v = w_vals[base + q * 4 + b];
                    let qi = (v / sc).round().clamp(-127.0, 127.0) as i8;
                    let byte = (qi as u8) ^ 0x80;
                    word |= u32::from(byte) << (b * 8);
                }
                q8_words[row * (HIDDEN / 4) + g * 8 + q] = word;
            }
        }
    }
    let q8_w = MxArray::from_uint32(&q8_words, &[VOCAB as i64, (HIDDEN / 4) as i64]).unwrap();
    let q8_s = MxArray::from_float32(&q8_scales, &[VOCAB as i64, groups_q8 as i64])
        .unwrap()
        .astype(DType::Float16)
        .unwrap();
    let q8_b = q8_s
        .mul_scalar(-128.0)
        .unwrap()
        .astype(DType::Float16)
        .unwrap();
    let mut q8_ql = QuantizedLinear::new(q8_w, q8_s, Some(q8_b), None, 32, 8, "affine".to_string());
    assert!(q8_ql.try_compact_symmetric_q8_f16().unwrap());
    assert!(q8_ql.is_symmetric_q8());
    let q8_head = LinearProj::Quantized(q8_ql);

    let top16_indices = |row: &[f32]| -> Vec<usize> {
        let mut idx: Vec<usize> = (0..row.len()).collect();
        idx.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then_with(|| a.cmp(&b)));
        idx.truncate(16);
        idx
    };

    for (label, target_head) in [("bf16", &std_head), ("sym_q8", &q8_head)] {
        let cached = build_draft_af4g64_head(
            EmbeddedLmHead::Proj(target_head),
            VALID_VOCAB as i64,
            HIDDEN as i64,
            Some(spanned_layout),
            128, // exercises 4 chunks (128, 128, 128, 58 + 6 zero-pad)
        )
        .unwrap()
        .expect("af4g64 draft head must build");

        let full = cached.full_linear();
        assert_eq!(full.mode(), "affine", "{label}");
        assert_eq!(full.bits(), 4, "{label}");
        assert_eq!(full.group_size(), 64, "{label}");
        assert_eq!(
            full.get_weight().shape().unwrap().as_ref(),
            &[PADDED_VALID as i64, (HIDDEN / 8) as i64],
            "{label}"
        );
        assert_eq!(full.get_scales().dtype().unwrap(), DType::BFloat16);
        assert_eq!(full.get_biases().unwrap().dtype().unwrap(), DType::BFloat16);
        if mlx_core::accelerator::cuda_ops_available() {
            assert_eq!(full.get_weight().cuda_host_bytes(), 0, "{label}");
            assert_eq!(full.get_scales().cuda_host_bytes(), 0, "{label}");
            assert_eq!(full.get_biases().unwrap().cuda_host_bytes(), 0, "{label}");
        }

        // 1. Full valid af4g64 logits exclude `[442..512)` padding and closely match reference top-16.
        let ref_logits_full = target_head
            .forward_logits(&x)
            .unwrap()
            .slice_axis(2, 0, VALID_VOCAB as i64)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let af4_logits_arr = cached.forward_full_logits(&x).unwrap();
        assert_eq!(
            af4_logits_arr.shape().unwrap().as_ref(),
            &[1, ROWS as i64, VALID_VOCAB as i64],
            "{label}: full af4g64 logits must exclude zero-padding columns"
        );
        let af4_logits = af4_logits_arr
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let mut total_overlap = 0usize;
        for r in 0..ROWS {
            let ref_row = &ref_logits_full[r * VALID_VOCAB..(r + 1) * VALID_VOCAB];
            let got_row = &af4_logits[r * VALID_VOCAB..(r + 1) * VALID_VOCAB];
            let mut dot = 0.0f64;
            let mut nr = 0.0f64;
            let mut ng = 0.0f64;
            for (&a, &b) in ref_row.iter().zip(got_row.iter()) {
                dot += f64::from(a) * f64::from(b);
                nr += f64::from(a) * f64::from(a);
                ng += f64::from(b) * f64::from(b);
            }
            let cos = dot / (nr.sqrt() * ng.sqrt()).max(1e-12);
            assert!(
                cos > 0.99,
                "{label} row {r}: af4g64 cosine similarity {cos:.4} too low"
            );
            let ref_top = top16_indices(ref_row);
            let got_top = top16_indices(got_row);
            let overlap = got_top.iter().filter(|id| ref_top.contains(id)).count();
            total_overlap += overlap;
            assert!(
                overlap >= 10,
                "{label} row {r}: af4g64 top-16 overlap {overlap}/16 too low"
            );
        }
        assert!(
            total_overlap >= 12 * ROWS,
            "{label}: mean af4g64 top-16 overlap {:.1}/16 too low",
            total_overlap as f64 / ROWS as f64
        );

        // 2. Spanned zero-copy views match the exact columns `[0..256) U [384..442)` of full af4g64.
        let spanned = cached
            .spanned_heads()
            .expect("spanned zero-copy views must be attached");
        assert_eq!(spanned.layout(), spanned_layout);
        let spanned_logits_arr = spanned.forward_logits(&x).unwrap();
        let expected_packed = spanned_layout.packed_vocab_size() as usize;
        assert_eq!(
            spanned_logits_arr.shape().unwrap().as_ref(),
            &[1, ROWS as i64, expected_packed as i64],
            "{label}: spanned logits width mismatch"
        );
        let spanned_logits = spanned_logits_arr
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        for r in 0..ROWS {
            let full_row = &af4_logits[r * VALID_VOCAB..(r + 1) * VALID_VOCAB];
            let sp_row = &spanned_logits[r * expected_packed..(r + 1) * expected_packed];
            for c in 0..LOW_END {
                let tol = 1e-2 + 1e-2 * full_row[c].abs();
                assert!(
                    (sp_row[c] - full_row[c]).abs() <= tol,
                    "{label} row {r} low col {c}: {} vs {} (tol={tol})",
                    sp_row[c],
                    full_row[c]
                );
            }
            for k in 0..(VALID_VOCAB - TAIL_START) {
                let tol = 1e-2 + 1e-2 * full_row[TAIL_START + k].abs();
                assert!(
                    (sp_row[LOW_END + k] - full_row[TAIL_START + k]).abs() <= tol,
                    "{label} row {r} tail col {k}: {} vs {} (tol={tol})",
                    sp_row[LOW_END + k],
                    full_row[TAIL_START + k]
                );
            }
        }

        // 3. Selector consumes spanned logits without re-slicing to `valid_vocab_size`
        //    and remaps tail candidates `[256..314)` -> `[384..442)`.
        let mut selector = test_selector(VOCAB, 16, 32, HIDDEN);
        selector.valid_vocab_size = Some(VALID_VOCAB);
        selector.predecessor_codebook = Embedding::from_weight(
            &selector
                .predecessor_codebook
                .get_weight()
                .astype(DType::BFloat16)
                .unwrap(),
        )
        .unwrap();
        selector.successor_codebook = Embedding::from_weight(
            &selector
                .successor_codebook
                .get_weight()
                .astype(DType::BFloat16)
                .unwrap(),
        )
        .unwrap();
        selector.hidden_projection = LinearProj::Standard(
            Linear::from_weights(
                &selector
                    .hidden_projection
                    .get_weight()
                    .astype(DType::BFloat16)
                    .unwrap(),
                None,
            )
            .unwrap(),
        );
        let anchor_ids = MxArray::from_int32(&[5], &[1]).unwrap();
        let (cands, scores) = selector
            .select_lattice_arrays(&x, &spanned_logits_arr, &anchor_ids, Some(spanned_layout))
            .unwrap();
        MxArray::eval_arrays(&[&cands, &scores]).unwrap();
        let cand_ids = cands.to_int32().unwrap();
        assert_eq!(cand_ids.len(), ROWS * 16);
        let mut saw_tail_candidate = false;
        for &id in cand_ids.as_ref() {
            assert!(
                (0..LOW_END as i32).contains(&id)
                    || (TAIL_START as i32..VALID_VOCAB as i32).contains(&id),
                "{label}: spanned candidate {id} outside [0,{LOW_END}) U [{TAIL_START},{VALID_VOCAB})"
            );
            if id >= TAIL_START as i32 {
                saw_tail_candidate = true;
            }
        }
        assert!(
            saw_tail_candidate,
            "{label}: fixture must select at least one remapped tail candidate"
        );
    }
}

#[test]
fn configure_target_contract_inherits_omitted_softcap_and_rejects_qwen_final_norm_tap() {
    let target = mlx_core::models::qwen3_5::config::Qwen3_5Config {
        rope_scaling: None,
        qwen35_gguf_gdn_layout: None,
        kv_format: None,
        vocab_size: 64,
        hidden_size: 256,
        num_layers: 4,
        num_heads: 4,
        num_kv_heads: 2,
        intermediate_size: 512,
        rms_norm_eps: 1e-6,
        head_dim: 128,
        tie_word_embeddings: false,
        attention_bias: false,
        max_position_embeddings: 512,
        pad_token_id: 0,
        eos_token_id: 2,
        bos_token_id: 1,
        linear_num_value_heads: 2,
        linear_num_key_heads: 2,
        linear_key_head_dim: 8,
        linear_value_head_dim: 8,
        linear_conv_kernel_dim: 4,
        full_attention_interval: 4,
        partial_rotary_factor: 0.25,
        rope_theta: 10_000.0,
        paged_cache_memory_mb: None,
        paged_block_size: None,
        n_mtp_layers: 0,
    };

    // 1. Omitted draft softcapping (`None`) passes `validate_target` against a target
    //    with `final_logit_softcapping = Some(30.0)`, and `configure_target_contract`
    //    populates `config.final_logit_softcapping`, `selector_softcap_mode`, and
    //    `selector.post_softcap`.
    let mut model = super::tiny_dflash2_model_with_block(&target, 7).unwrap();
    model.config.selector_top_k = 16;
    model.selector.top_k = 16;
    model.config.final_logit_softcapping = None;
    model.config.selector_softcap_mode = None;
    model.selector.post_softcap = None;

    let inkling_like = super::DFlash2TargetContract {
        hidden_size: 256,
        vocab_size: 64,
        num_layers: 4,
        valid_vocab_size: Some(48),
        final_logit_softcapping: Some(30.0),
        allow_final_norm_tap: true,
    };
    model.validate_target(inkling_like).unwrap();
    model.configure_target_contract(inkling_like).unwrap();
    assert_eq!(model.config.final_logit_softcapping, Some(30.0));
    assert_eq!(
        model.config.selector_softcap_mode.as_deref(),
        Some("after_correction")
    );
    assert_eq!(model.selector.post_softcap, Some(30.0));
    assert_eq!(model.config.valid_vocab_size, Some(48));
    assert_eq!(model.selector.valid_vocab_size, Some(48));

    // Once configured with `Some(30.0)`, target `None` (e.g. Qwen) must reject it.
    assert!(model.validate_target(&target).is_err());

    // 2. Explicit `Some(0.0)` (disabled) or `Some(15.0)` in draft must fail against
    //    target `Some(30.0)`, while explicit `Some(0.0)` succeeds against target `None`.
    let mut disabled = super::tiny_dflash2_model_with_block(&target, 7).unwrap();
    disabled.config.selector_top_k = 16;
    disabled.config.final_logit_softcapping = Some(0.0);
    disabled.config.selector_softcap_mode = None;
    assert!(disabled.configure_target_contract(inkling_like).is_err());
    disabled.validate_target(&target).unwrap();

    disabled.config.final_logit_softcapping = Some(15.0);
    disabled.config.selector_softcap_mode = Some("after_correction".into());
    assert!(disabled.configure_target_contract(inkling_like).is_err());

    // 3. Final-norm tap (`layer == num_layers`) is rejected for Qwen targets
    //    (`allow_final_norm_tap = false`) and accepted only when `allow_final_norm_tap = true`.
    let mut final_tap = super::tiny_dflash2_model_with_block(&target, 7).unwrap();
    final_tap.config.selector_top_k = 16;
    final_tap.config.target_layers = vec![0, 4];
    final_tap.config.capture_final_norm = Some(true);
    assert!(final_tap.validate_target(&target).is_err());
    assert!(
        final_tap
            .validate_target(super::DFlash2TargetShape::from(&target))
            .is_err()
    );
    final_tap.validate_target(inkling_like).unwrap();

    // Even with `allow_final_norm_tap = true`, `layer > num_layers` (`5 > 4`) is rejected.
    final_tap.config.target_layers = vec![0, 5];
    assert!(final_tap.validate_target(inkling_like).is_err());
}

#[test]
fn propose_tree_lattice_batched_matches_solo_across_lanes() {
    let mut model = three_layer_tiny_draft();
    model.config.sliding_window = 64;
    model.config.block_size = 7;
    model.config.selector_top_k = 16;
    model.selector.top_k = 16;

    let mut embedding = Embedding::new(32, 64).unwrap();
    embedding
        .load_weight(&MxArray::random_normal(&[32, 64], 0.0, 0.5, Some(DType::BFloat16)).unwrap())
        .unwrap();

    let lens = [4usize, 10usize, 16usize];
    let anchors = [3u32, 9u32, 15u32];
    let mut batch_ctxs = Vec::with_capacity(lens.len());
    let mut solo_ctxs = Vec::with_capacity(lens.len());
    for (lane_i, &len) in lens.iter().enumerate() {
        let fused =
            MxArray::random_normal(&[1, len as i64, 64], 0.0, 1.0, Some(DType::BFloat16)).unwrap();
        let toks: Vec<u32> = (0..len)
            .map(|t| 1 + ((t + lane_i * 5) % 20) as u32)
            .collect();
        let mut c_b = super::DFlash2ContextCache::new(&model.config);
        let mut c_s = super::DFlash2ContextCache::new(&model.config);
        c_b.append(&model, &fused, 0, &toks).unwrap();
        c_s.append(&model, &fused, 0, &toks).unwrap();
        c_b.eval().unwrap();
        c_s.eval().unwrap();
        batch_ctxs.push(c_b);
        solo_ctxs.push(c_s);
    }

    let mut view = super::DenseTargetView {
        embedding: &embedding,
        lm_head: None,
    };

    // Compare `propose_tree_lattice_batched` against per-lane solo `propose_tree_lattice_arrays_embedded`.
    let mut ctx_refs: Vec<&mut super::DFlash2ContextCache> = batch_ctxs.iter_mut().collect();
    let batched_lattices =
        model.propose_tree_lattice_batched(&mut view, &mut ctx_refs, &anchors, 7);
    assert_eq!(batched_lattices.len(), lens.len());

    for (i, (batched_res, (solo_ctx, &anchor))) in batched_lattices
        .into_iter()
        .zip(solo_ctxs.iter_mut().zip(anchors.iter()))
        .enumerate()
    {
        let got = batched_res.unwrap_or_else(|e| panic!("batched lane {i} failed: {e}"));
        let (solo_cands, solo_scores) = model
            .propose_tree_lattice_arrays_embedded(&mut view, solo_ctx, anchor, 7)
            .unwrap();
        let want = model
            .lattice_from_arrays(&solo_cands, &solo_scores, 7)
            .unwrap();
        assert_eq!(got.slots, want.slots, "lane {i} lattice slots mismatch");
        assert_eq!(got.top_k, want.top_k, "lane {i} lattice top_k mismatch");
        assert_eq!(got.ids, want.ids, "lane {i} candidate ids mismatch");
        assert_eq!(
            got.top_candidate, want.top_candidate,
            "lane {i} top_candidate path mismatch"
        );
        let max_prob_diff = got
            .probs
            .iter()
            .zip(want.probs.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_prob_diff <= 1e-2,
            "lane {i} lattice prob max_diff={max_prob_diff} > 1e-2"
        );
    }
}

/// Compacted symmetric Q8_0 (`bits=8, group_size=32, mode="affine",
/// is_symmetric_q8() == true, biases == None`) passes `kquant_rows_merge`,
/// merges `qkv_proj` / `gate_up` / cross-layer `context_kv` in
/// `DFlash2Model::merge_projections`, and produces merged outputs matching
/// separate projections (0-ULP bit-exact on Metal NAX) across T = 1, 7, 8, 16.
#[test]
fn symmetric_q8_kquant_rows_merge_and_merged_draft_parity() {
    use super::{
        DFlash2Attention, DFlash2Config, DFlash2Layer, DFlash2Mlp, DFlash2Model,
        GroupedDynamicCausalConv, kquant_rows_merge,
    };
    use mlx_core::models::quantized_linear::QuantizedLinear;
    use mlx_core::nn::{RMSNorm, RoPE};

    let make_sym_q8 = |out_dim: i64, in_dim: i64, seed: &std::cell::Cell<u64>| -> QuantizedLinear {
        let mut st = seed.get();
        let mut next_u32 = || -> u32 {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            (st >> 32) as u32
        };
        let w_data: Vec<u32> = (0..(out_dim * (in_dim / 4)) as usize)
            .map(|_| next_u32())
            .collect();
        let s_data: Vec<f32> = (0..(out_dim * (in_dim / 32)) as usize)
            .map(|_| 0.002 + ((next_u32() & 0xFF) as f32) * (0.02 / 255.0))
            .collect();
        seed.set(st);
        let weight = MxArray::from_uint32(&w_data, &[out_dim, in_dim / 4]).unwrap();
        let scales = MxArray::from_float32(&s_data, &[out_dim, in_dim / 32])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let biases = scales
            .mul_scalar(-128.0)
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let mut ql = QuantizedLinear::new(
            weight,
            scales,
            Some(biases),
            None,
            32,
            8,
            "affine".to_string(),
        );
        assert!(ql.try_compact_symmetric_q8_f16().unwrap());
        ql.eval_packed_arrays("test_sym_q8").unwrap();
        ql
    };

    let seed = std::cell::Cell::new(0xD8_0001_55AAu64);
    let sym = make_sym_q8(64, 128, &seed);
    assert!(kquant_rows_merge(&sym, &[64, 128]));
    assert!(!kquant_rows_merge(&sym, &[]));
    assert!(!kquant_rows_merge(&sym, &[64, 0]));

    // Non-compacted affine Q8 (biases still present) must NOT pass.
    let uncompacted = QuantizedLinear::new(
        MxArray::zeros(&[64, 32], Some(DType::Uint32)).unwrap(),
        MxArray::ones(&[64, 4], Some(DType::Float16)).unwrap(),
        Some(MxArray::ones(&[64, 4], Some(DType::Float16)).unwrap()),
        None,
        32,
        8,
        "affine".to_string(),
    );
    assert!(!kquant_rows_merge(&uncompacted, &[64]));

    // Build a 2-layer symmetric Q8_0 draft model and verify merged vs unmerged parity.
    let (hidden, intermediate, heads, kv_heads, head_dim) = (256usize, 512usize, 4i64, 2i64, 64i64);
    let eps = 1e-6;
    let q8_proj = |input: usize, output: usize| -> LinearProj {
        LinearProj::Quantized(make_sym_q8(output as i64, input as i64, &seed))
    };
    let norm = |size: i64| {
        RMSNorm::from_weight(&det_bell_bf16(&[size], 1.0, 0.1, &seed), Some(eps)).unwrap()
    };
    let conv = || GroupedDynamicCausalConv {
        base_kernel: det_bell_bf16(&[2, 2, hidden as i64], 0.0, 0.02, &seed),
        kernel_projection: q8_proj(hidden, 4 * (hidden / 16)),
        kernel_size: 2,
        group_size: 16,
    };
    let config = DFlash2Config {
        block_size: 7,
        mask_token_id: 0,
        target_layers: vec![0, 1],
        target_num_layers: Some(2),
        hidden_size: hidden,
        intermediate_size: intermediate,
        num_hidden_layers: 2,
        num_attention_heads: heads as usize,
        num_key_value_heads: kv_heads as usize,
        head_dim: head_dim as usize,
        vocab_size: 32,
        rms_norm_eps: eps,
        max_position_embeddings: 256,
        sliding_window: 64,
        is_causal: false,
        conv_group_size: 16,
        conv_kernel_size: 2,
        selector_rank: 8,
        selector_top_k: 4,
        rope_theta: 10_000.0,
        final_logit_softcapping: None,
        selector_softcap_mode: None,
        valid_vocab_size: None,
        capture_final_norm: None,
        embedding_normalization: None,
    };
    let layers = (0..2)
        .map(|_| DFlash2Layer {
            attention: DFlash2Attention {
                tensor_attention_enabled: false,
                q_proj: q8_proj(hidden, (heads * head_dim) as usize),
                k_proj: q8_proj(hidden, (kv_heads * head_dim) as usize),
                v_proj: q8_proj(hidden, (kv_heads * head_dim) as usize),
                o_proj: q8_proj((heads * head_dim) as usize, hidden),
                qkv_proj: None,
                q_norm: norm(head_dim),
                k_norm: norm(head_dim),
                rope: RoPE::new(head_dim as i32, Some(false), Some(10_000.0), Some(1.0)),
                num_heads: heads,
                num_kv_heads: kv_heads,
                head_dim,
            },
            mlp: DFlash2Mlp {
                gate_proj: q8_proj(hidden, intermediate),
                up_proj: q8_proj(hidden, intermediate),
                down_proj: q8_proj(intermediate, hidden),
                gate_up: None,
            },
            input_norm: norm(hidden as i64),
            post_attention_norm: norm(hidden as i64),
            attention_conv: conv(),
            mlp_conv: conv(),
        })
        .collect();
    let mut model = DFlash2Model {
        execution_policy: super::DraftExecutionPolicy::capture(),
        compiled: Default::default(),
        config,
        weight_bytes: 0,
        fc: q8_proj(hidden * 2, hidden),
        hidden_norm: norm(hidden as i64),
        layers,
        norm: norm(hidden as i64),
        selector: test_selector(32, 4, 8, hidden),
        mask_embedding: None,
        context_kv: None,
        fusion_fingerprint_32: std::sync::OnceLock::new(),
    };

    let heights = [1i64, 7, 8, 16];
    let inputs: Vec<MxArray> = heights
        .iter()
        .map(|&t| det_bell_bf16(&[1, t, hidden as i64], 0.0, 0.5, &seed))
        .collect();
    let base = 42;

    // Capture unmerged reference outputs before `merge_projections`.
    let mut want = Vec::new();
    for x in &inputs {
        let mut per_layer = Vec::new();
        for layer in &model.layers {
            let (q, k, v) = layer.attention.project_block(x, base, 0).unwrap();
            let mlp_out = layer.mlp.forward(x, 0).unwrap();
            per_layer.push((bits(&q), bits(&k), bits(&v), bits(&mlp_out)));
        }
        let ctx = model
            .project_context(x, base)
            .unwrap()
            .into_iter()
            .map(|(k, v)| (bits(&k), bits(&v)))
            .collect::<Vec<_>>();
        want.push((per_layer, ctx));
    }

    model.merge_projections().unwrap();
    assert!(
        model.context_kv.is_some(),
        "symmetric Q8_0 draft must build merged context_kv"
    );
    for (i, layer) in model.layers.iter().enumerate() {
        assert!(
            layer.attention.qkv_proj.is_some(),
            "layer {i}: symmetric Q8_0 draft must build merged qkv_proj"
        );
        assert!(
            layer.mlp.gate_up.is_some(),
            "layer {i}: symmetric Q8_0 draft must build merged gate_up"
        );
    }

    let exact_metal_nax =
        unsafe { mlx_sys::mlx_metal_is_available() && mlx_sys::mlx_metal_is_nax_available() };
    let max_rows = model.merged_rows();
    for ((&t, x), (want_layers, want_ctx)) in heights.iter().zip(&inputs).zip(&want) {
        for (li, (layer, (wq, wk, wv, wmlp))) in
            model.layers.iter().zip(want_layers.iter()).enumerate()
        {
            let (q, k, v) = layer.attention.project_block(x, base, max_rows).unwrap();
            let mlp_out = layer.mlp.forward(x, max_rows).unwrap();
            assert_bits_match(&bits(&q), wq, exact_metal_nax, &format!("L{li} T={t} q"));
            assert_bits_match(&bits(&k), wk, exact_metal_nax, &format!("L{li} T={t} k"));
            assert_bits_match(&bits(&v), wv, exact_metal_nax, &format!("L{li} T={t} v"));
            assert_bits_match(
                &bits(&mlp_out),
                wmlp,
                exact_metal_nax,
                &format!("L{li} T={t} mlp"),
            );
        }
        let got_ctx = model.project_context(x, base).unwrap();
        for (li, ((gk, gv), (wk, wv))) in got_ctx.iter().zip(want_ctx.iter()).enumerate() {
            assert_bits_match(
                &bits(gk),
                wk,
                exact_metal_nax,
                &format!("L{li} T={t} ctx_k"),
            );
            assert_bits_match(
                &bits(gv),
                wv,
                exact_metal_nax,
                &format!("L{li} T={t} ctx_v"),
            );
        }
    }
}

/// On Metal, 1-lane sampled DFlash2 (`temperature > 0`, `has_traced = true`)
/// compiles and replays the draft body via `forward_embedded_compiled`
/// (`compiled.prepared = true`, traced once) and matches eager execution.
#[cfg(target_os = "macos")]
#[test]
fn metal_one_lane_sampled_traced_compiles_draft_body() {
    if !unsafe { mlx_sys::mlx_metal_is_available() } {
        return;
    }
    let mut model = three_layer_tiny_draft();
    model.config.block_size = 7;
    model.config.sliding_window = 32;
    model.execution_policy = model
        .execution_policy
        .with_inkling2_metal_profile(true, false);

    let mut embedding = Embedding::new(32, 64).unwrap();
    embedding
        .load_weight(&MxArray::random_normal(&[32, 64], 0.0, 0.5, Some(DType::BFloat16)).unwrap())
        .unwrap();

    let fused = MxArray::random_normal(&[1, 12, 64], 0.0, 1.0, Some(DType::BFloat16)).unwrap();
    let toks: Vec<u32> = (0..12).map(|t| 1 + (t % 20)).collect();
    let mut ctx_compiled = super::DFlash2ContextCache::new(&model.config);
    let mut ctx_eager = super::DFlash2ContextCache::new(&model.config);
    ctx_compiled.append(&model, &fused, 0, &toks).unwrap();
    ctx_eager.append(&model, &fused, 0, &toks).unwrap();
    ctx_compiled.eval().unwrap();
    ctx_eager.eval().unwrap();

    let mut view = super::DenseTargetView {
        embedding: &embedding,
        lm_head: None,
    };

    // Cycle 0: warms up and marks `compiled.prepared = true`.
    let mut rng_warmup = rand::rng();
    let (p0, _) = model
        .propose_with(
            &mut view,
            &mut ctx_compiled,
            3,
            7,
            1.0,
            true,
            None,
            &mut rng_warmup,
        )
        .unwrap();
    if let SelectorPath::Sampled { ref ids, .. } = p0 {
        MxArray::eval_arrays(&[ids]).unwrap();
    }
    assert!(
        model.compiled.prepared.load(super::Ordering::Relaxed),
        "1-lane sampled Metal propose_with must prepare compiled draft body"
    );

    // Cycle 1 & 2: replay compiled draft body once-traced and match eager KV updates bit-for-bit.
    model.compiled.traces.store(0, super::Ordering::Relaxed);
    for anchor in [5u32, 9u32] {
        let mut rng_c = rand::rng();
        let (pc, _) = model
            .propose_with(
                &mut view,
                &mut ctx_compiled,
                anchor,
                7,
                1.0,
                true,
                None,
                &mut rng_c,
            )
            .unwrap();
        if let SelectorPath::Sampled { ref ids, .. } = pc {
            MxArray::eval_arrays(&[ids]).unwrap();
        }

        model
            .compiled
            .disabled
            .store(true, super::Ordering::Relaxed);
        let mut rng_e = rand::rng();
        let (pe, _) = model
            .propose_with(
                &mut view,
                &mut ctx_eager,
                anchor,
                7,
                1.0,
                true,
                None,
                &mut rng_e,
            )
            .unwrap();
        if let SelectorPath::Sampled { ref ids, .. } = pe {
            MxArray::eval_arrays(&[ids]).unwrap();
        }
        model
            .compiled
            .disabled
            .store(false, super::Ordering::Relaxed);

        for (li, (lc, le)) in ctx_compiled
            .layers
            .iter()
            .zip(ctx_eager.layers.iter())
            .enumerate()
        {
            assert_eq!(
                bits(lc.keys.as_ref().unwrap()),
                bits(le.keys.as_ref().unwrap()),
                "anchor {anchor} layer {li}: compiled vs eager K window mismatch"
            );
            assert_eq!(
                bits(lc.values.as_ref().unwrap()),
                bits(le.values.as_ref().unwrap()),
                "anchor {anchor} layer {li}: compiled vs eager V window mismatch"
            );
        }
    }
    assert_eq!(
        model.compiled.traces.load(super::Ordering::Relaxed),
        1,
        "1-lane sampled Metal draft body must trace once and replay"
    );
}

#[test]
fn gguf_q8_draft_requantizes_to_a4g64_and_keeps_selector_dense_with_keep_q8_fallback() {
    use mlx_core::models::quant_dispatch::{KQuantLayout, PerLayerMode, PerLayerQuant};
    use mlx_core::models::qwen3_5::dflash2::{
        DFlash2TargetShape, load_dflash2_from_gguf_params, loader::with_gguf_keep_q8_override,
    };

    let config = DFlash2Config {
        num_hidden_layers: 2,
        vocab_size: 64,
        selector_rank: 64,
        selector_top_k: 16,
        ..checkpoint_inventory_config()
    };
    let target = DFlash2TargetShape::new(config.hidden_size, config.vocab_size, 2);
    let default_plq = PerLayerQuant {
        bits: 8,
        group_size: 32,
        mode: PerLayerMode::Affine,
        input_amax: None,
        layout: KQuantLayout::RowMajor,
    };

    let make_sym_q8 = |rows: usize, cols: usize, seed: u32| -> (MxArray, MxArray) {
        let mut s = seed;
        let mut next_u32 = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            s
        };
        let packed_cols = cols / 4;
        let scale_cols = cols / 32;
        let mut packed = Vec::with_capacity(rows * packed_cols);
        for _ in 0..(rows * packed_cols) {
            let b0 = ((next_u32() >> 24) as u8).clamp(64, 192);
            let b1 = ((next_u32() >> 24) as u8).clamp(64, 192);
            let b2 = ((next_u32() >> 24) as u8).clamp(64, 192);
            let b3 = ((next_u32() >> 24) as u8).clamp(64, 192);
            packed.push(u32::from_le_bytes([b0, b1, b2, b3]));
        }
        let mut scales = Vec::with_capacity(rows * scale_cols);
        for _ in 0..(rows * scale_cols) {
            let frac = ((next_u32() >> 16) as f32) / 65536.0;
            scales.push(0.001 + frac * 0.005);
        }
        let w = MxArray::from_uint32(&packed, &[rows as i64, packed_cols as i64]).unwrap();
        let sc = MxArray::from_float32(&scales, &[rows as i64, scale_cols as i64])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        (w, sc)
    };

    let make_params = || -> std::collections::HashMap<String, MxArray> {
        let mut params = std::collections::HashMap::new();
        for (idx, (name, shape)) in super::expected_tensor_shapes(&config)
            .into_iter()
            .enumerate()
        {
            let is_linear_weight = name == "fc.weight"
                || name.ends_with("_proj.weight")
                || name.ends_with(".kernel_projection.weight")
                || name == "candidate_selector.hidden_projection.weight";
            if is_linear_weight {
                let prefix = name.strip_suffix(".weight").unwrap();
                let scales_key = format!("{prefix}.scales");
                let (w, sc) = make_sym_q8(
                    shape[0] as usize,
                    shape[1] as usize,
                    0x51A0_0001u32.wrapping_add(idx as u32 * 97),
                );
                params.insert(name, w);
                params.insert(scales_key, sc);
            } else {
                let n = shape.iter().product::<i64>() as usize;
                let vals: Vec<f32> = (0..n)
                    .map(|i| (((i * 13 + idx * 7) % 97) as f32 - 48.0) * 1e-3)
                    .collect();
                let arr = MxArray::from_float32(&vals, &shape)
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                params.insert(name, arr);
            }
        }
        params
    };

    let overrides = std::collections::HashMap::new();
    let (opt_model, opt_bytes) = with_gguf_keep_q8_override(Some(false), || {
        load_dflash2_from_gguf_params(
            config.clone(),
            make_params(),
            &target,
            default_plq,
            &overrides,
            false,
        )
        .unwrap()
    });
    let (q8_model, q8_bytes) = with_gguf_keep_q8_override(Some(true), || {
        load_dflash2_from_gguf_params(
            config.clone(),
            make_params(),
            &target,
            default_plq,
            &overrides,
            false,
        )
        .unwrap()
    });

    assert_eq!(opt_model.weight_bytes, opt_bytes);
    assert_eq!(q8_model.weight_bytes, q8_bytes);

    // Keep-Q8 opt-out keeps every projection in Q8_0 (bits=8, group_size=32, affine).
    let assert_q8_affine = |proj: &LinearProj, label: &str| {
        let LinearProj::Quantized(ql) = proj else {
            panic!("{label}: keep-Q8 opt-out must stay quantized");
        };
        assert_eq!(ql.bits(), 8, "{label}");
        assert_eq!(ql.group_size(), 32, "{label}");
        assert_eq!(ql.mode(), "affine", "{label}");
    };
    assert_q8_affine(&q8_model.fc, "q8 fc");
    assert_q8_affine(
        &q8_model.selector.hidden_projection,
        "q8 selector.hidden_projection",
    );

    if mlx_core::accelerator::host_has_metal() {
        // Default Metal path re-quantizes every tileable GGUF Q8_0 draft linear
        // to `a4g64@t64` and promotes `selector.hidden_projection` to dense BF16.
        let hidden = config.hidden_size as i64;
        let intermediate = config.intermediate_size as i64;
        let attention = (config.num_attention_heads * config.head_dim) as i64;
        let kv = (config.num_key_value_heads * config.head_dim) as i64;
        let conv =
            (2 * config.conv_kernel_size * (config.hidden_size / config.conv_group_size)) as i64;
        let taps = config.target_layers.len() as i64;
        assert_q4_group64(&opt_model.fc, hidden, hidden * taps, "gguf->a4g64 fc");
        for (li, layer) in opt_model.layers.iter().enumerate() {
            assert_q4_group64(&layer.attention.q_proj, attention, hidden, "q_proj");
            assert_q4_group64(&layer.attention.k_proj, kv, hidden, "k_proj");
            assert_q4_group64(&layer.attention.v_proj, kv, hidden, "v_proj");
            assert_q4_group64(&layer.attention.o_proj, hidden, attention, "o_proj");
            assert_q4_group64(&layer.mlp.gate_proj, intermediate, hidden, "gate_proj");
            assert_q4_group64(&layer.mlp.up_proj, intermediate, hidden, "up_proj");
            assert_q4_group64(&layer.mlp.down_proj, hidden, intermediate, "down_proj");
            assert_q4_group64(
                &layer.attention_conv.kernel_projection,
                conv,
                hidden,
                "attention_conv",
            );
            assert_q4_group64(&layer.mlp_conv.kernel_projection, conv, hidden, "mlp_conv");
            assert!(
                layer.attention.qkv_proj.is_some(),
                "layer {li}: q|k|v must merge on a4g64@t64"
            );
            assert!(
                layer.mlp.gate_up.is_some(),
                "layer {li}: gate|up must merge on a4g64@t64"
            );
        }
        assert!(
            opt_model.context_kv.is_some(),
            "cross-layer context_kv must merge on a4g64@t64"
        );
        assert!(
            matches!(
                opt_model.selector.hidden_projection,
                LinearProj::Standard(_)
            ),
            "selector.hidden_projection must promote to dense BF16 on Metal"
        );
        assert_eq!(
            opt_model
                .selector
                .hidden_projection
                .get_weight()
                .dtype()
                .unwrap(),
            DType::BFloat16
        );
        assert!(
            opt_bytes < q8_bytes,
            "re-quantized a4g64@t64 footprint ({opt_bytes} B) must be strictly smaller than Q8_0 ({q8_bytes} B)"
        );

        // Verify end-to-end forward + batched KV store + proposal works seamlessly.
        let t0 = MxArray::random_normal(&[1, 4, hidden], 0.0, 0.2, Some(DType::BFloat16)).unwrap();
        let t1 = MxArray::random_normal(&[1, 4, hidden], 0.0, 0.2, Some(DType::BFloat16)).unwrap();
        let fused_opt = opt_model.fuse_context(&[t0.clone(), t1.clone()]).unwrap();
        let fused_q8 = q8_model.fuse_context(&[t0, t1]).unwrap();
        MxArray::eval_arrays(&[&fused_opt, &fused_q8]).unwrap();
        let fo = fused_opt.to_float32().unwrap();
        let fq = fused_q8.to_float32().unwrap();
        assert!(fo.iter().all(|v| v.is_finite()));
        let max_diff = fo
            .iter()
            .zip(fq.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            max_diff < 0.25,
            "a4g64@t64 vs Q8_0 fuse_context max_diff={max_diff}"
        );

        let emb = Embedding::from_weight(
            &MxArray::random_normal(
                &[config.vocab_size as i64, hidden],
                0.0,
                0.2,
                Some(DType::BFloat16),
            )
            .unwrap(),
        )
        .unwrap();
        let mut cache = DFlash2ContextCache::new(&opt_model.config);
        opt_model
            .append_context_batched_store(&mut cache, &fused_opt, 0, &[1, 2, 3, 4])
            .unwrap();
        let lattice = opt_model
            .propose_tree_lattice(&emb, None, &mut cache, 5, 4)
            .unwrap();
        assert_eq!(lattice.slots, 4);
        assert_eq!(lattice.top_k, 16);
        assert_eq!(lattice.ids.len(), 4 * 16);
    }
}

#[test]
fn selector_topk16_without_double_cast_matches_edge_scores_oracle() {
    let vocab = 64usize;
    let rank = 256usize;
    let hidden_dim = 64usize;
    let length = 4usize;
    let batch = 2usize;

    let det_bf16 = |shape: &[i64], seed: u64, scale: f32| -> MxArray {
        let len = shape.iter().product::<i64>() as usize;
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut vals = Vec::with_capacity(len);
        for _ in 0..len {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / ((1u64 << 31) as f32) - 1.0;
            vals.push(u * scale);
        }
        MxArray::from_float32(&vals, shape)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
    };

    // Distinct BF16 logit values per position so top-16 candidate sets and
    // ascending value ordering are unique (no cutoff ties).
    let mut logit_vals = vec![-20.0f32; batch * length * vocab];
    for b in 0..batch {
        for pos in 0..length {
            for r in 0..16usize {
                let tok = (r * 3 + pos * 5 + b * 7 + 1) % vocab;
                logit_vals[(b * length + pos) * vocab + tok] = -1.0 + (r as f32) * 0.5;
            }
        }
    }
    let logits_batched =
        MxArray::from_float32(&logit_vals, &[batch as i64, length as i64, vocab as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
    let hidden_batched = det_bf16(&[batch as i64, length as i64, hidden_dim as i64], 4201, 0.4);

    let pred_w = det_bf16(&[vocab as i64, rank as i64], 4202, 0.2);
    let succ_w = det_bf16(&[vocab as i64, rank as i64], 4203, 0.2);
    let proj_w = det_bf16(&[rank as i64, hidden_dim as i64], 4204, 0.2);

    for softcap in [None, Some(20.0f32)] {
        let selector = CandidateSelector {
            predecessor_codebook: Embedding::from_weight(&pred_w).unwrap(),
            successor_codebook: Embedding::from_weight(&succ_w).unwrap(),
            hidden_projection: LinearProj::Standard(Linear::from_weights(&proj_w, None).unwrap()),
            top_k: 16,
            rank,
            vocab_size: vocab,
            valid_vocab_size: None,
            post_softcap: softcap,
        };

        // Solo lane 0 vs direct BF16-unary `edge_scores` oracle.
        let h0 = hidden_batched.slice_axis(0, 0, 1).unwrap();
        let l0 = logits_batched.slice_axis(0, 0, 1).unwrap();
        let anchor0 = MxArray::from_int32(&[11], &[1]).unwrap();
        let (cands, scores) = selector
            .select_lattice_arrays(&h0, &l0, &anchor0, None)
            .unwrap();
        let oracle_unary = l0.take_along_axis(&cands, -1).unwrap();
        assert_eq!(oracle_unary.dtype().unwrap(), DType::BFloat16);
        let projected0 = selector
            .hidden_projection
            .forward(&h0)
            .unwrap()
            .reshape(&[length as i64, 1, rank as i64])
            .unwrap();
        let oracle_scores = selector
            .edge_scores(&cands, &oracle_unary, &projected0, &anchor0, length)
            .unwrap();
        MxArray::eval_arrays(&[&scores, &oracle_scores]).unwrap();
        assert_eq!(
            scores.to_float32().unwrap().as_ref(),
            oracle_scores.to_float32().unwrap().as_ref(),
            "solo select_lattice_arrays must be bit-identical to BF16-unary edge_scores oracle (softcap={softcap:?})"
        );

        // Batched 2 lanes must match solo lane-by-lane bit-for-bit.
        let anchors = [11u32, 23u32];
        let batched_pairs = selector
            .select_lattice_arrays_batched(&hidden_batched, &logits_batched, &anchors, None)
            .unwrap();
        assert_eq!(batched_pairs.len(), batch);
        for (i, &anchor) in anchors.iter().enumerate() {
            let hi = hidden_batched
                .slice_axis(0, i as i64, i as i64 + 1)
                .unwrap();
            let li = logits_batched
                .slice_axis(0, i as i64, i as i64 + 1)
                .unwrap();
            let ai = MxArray::from_int32(&[anchor as i32], &[1]).unwrap();
            let (solo_c, solo_s) = selector.select_lattice_arrays(&hi, &li, &ai, None).unwrap();
            let (ref bat_c, ref bat_s) = batched_pairs[i];
            MxArray::eval_arrays(&[&solo_c, &solo_s, bat_c, bat_s]).unwrap();
            assert_eq!(
                bat_c.to_int32().unwrap().as_ref(),
                solo_c.to_int32().unwrap().as_ref(),
                "batched lane {i} candidates mismatch (softcap={softcap:?})"
            );
            assert_eq!(
                bat_s.to_float32().unwrap().as_ref(),
                solo_s.to_float32().unwrap().as_ref(),
                "batched lane {i} scores mismatch (softcap={softcap:?})"
            );
        }
    }
}

#[test]
fn append_context_batched_store_batches_five_layers_into_one_kv_store_dispatch() {
    let dir = std::env::temp_dir().join(format!(
        "mlx-dflash2-batched-kv-store-{}-{}",
        std::process::id(),
        uuid::Uuid::new_v4()
    ));
    let json = serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 256,
        "intermediate_size": 256,
        "num_hidden_layers": 5,
        "num_target_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "vocab_size": 64,
        "rms_norm_eps": 1e-5,
        "max_position_embeddings": 128,
        "sliding_window": 16,
        "layer_types": [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention"
        ],
        "rope_theta": 10_000.0,
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": 0,
            "selector_rank": 64,
            "selector_top_k": 4,
            "target_layer_ids": [0, 1],
        },
    });
    super::write_test_checkpoint(&dir, &json).unwrap();
    let (model, _) = super::load_dflash2(&dir).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(model.layers.len(), 5);

    let mut batched = DFlash2ContextCache::new(&model.config);
    let mut oracle = DFlash2ContextCache::new(&model.config);
    let metal_batched =
        unsafe { mlx_sys::mlx_metal_is_available() && mlx_sys::mlx_kv_store_batched_available() };

    let make_fused = |rows: i64, seed: u64| -> MxArray {
        let len = (rows * 256) as usize;
        let mut s = seed;
        let mut vals = Vec::with_capacity(len);
        for _ in 0..len {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            vals.push((((s >> 33) as f32) / ((1u64 << 31) as f32) - 1.0) * 0.25);
        }
        MxArray::from_float32(&vals, &[1, rows, 256])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
    };

    let assert_caches_match = |label: &str, a: &DFlash2ContextCache, b: &DFlash2ContextCache| {
        assert_eq!(a.logical_len(), b.logical_len(), "{label}: logical_len");
        assert_eq!(a.kv_end, b.kv_end, "{label}: kv_end");
        assert_eq!(a.token_history(), b.token_history(), "{label}: history");
        for (li, (wa, wb)) in a.layers.iter().zip(b.layers.iter()).enumerate() {
            assert_eq!(wa.start, wb.start, "{label} layer {li}: start");
            assert_eq!(wa.end, wb.end, "{label} layer {li}: end");
            let (ka, va) = wa.view().expect("batched view");
            let (kb, vb) = wb.view().expect("oracle view");
            MxArray::eval_arrays(&[&ka, &va, &kb, &vb]).unwrap();
            assert_eq!(bits(&ka), bits(&kb), "{label} layer {li}: K mismatch");
            assert_eq!(bits(&va), bits(&vb), "{label} layer {li}: V mismatch");
        }
    };

    // Step 1: initial append (allocates ring buffers via fallback).
    let f1 = make_fused(5, 101);
    let t1 = [1u32, 2, 3, 4, 5];
    model
        .append_context_batched_store(&mut batched, &f1, 0, &t1)
        .unwrap();
    oracle.append(&model, &f1, 0, &t1).unwrap();
    batched.eval().unwrap();
    oracle.eval().unwrap();
    assert_caches_match("step1-init", &batched, &oracle);

    // Step 2: linear append `5..9` -> 5 layers MUST coalesce into 1 KvStoreRows!
    let f2 = make_fused(4, 202);
    let t2 = [6u32, 7, 8, 9];
    f2.eval();
    if metal_batched {
        unsafe { mlx_sys::mlx_test_kquant_counting(true) };
    }
    model
        .append_context_batched_store(&mut batched, &f2, 5, &t2)
        .unwrap();
    batched.eval().unwrap();
    if metal_batched {
        let stores = unsafe { mlx_sys::mlx_test_kquant_family_count(c"kv_store_rows".as_ptr()) };
        unsafe { mlx_sys::mlx_test_kquant_counting(false) };
        assert_eq!(
            stores, 1,
            "5-layer linear append must dispatch 1 batched KvStoreRows, got {stores}"
        );
    }
    oracle.append(&model, &f2, 5, &t2).unwrap();
    oracle.eval().unwrap();
    assert_caches_match("step2-linear", &batched, &oracle);

    // Step 3: advance to `14` (`9..14`), then straddle `slots = 16` (`14..19`: first=2, second=3).
    let f3 = make_fused(5, 303);
    let t3 = [10u32, 11, 12, 13, 14];
    model
        .append_context_batched_store(&mut batched, &f3, 9, &t3)
        .unwrap();
    oracle.append(&model, &f3, 9, &t3).unwrap();
    batched.eval().unwrap();
    oracle.eval().unwrap();
    assert_caches_match("step3-prewrap", &batched, &oracle);

    let f4 = make_fused(5, 404);
    let t4 = [15u32, 16, 17, 18, 19];
    f4.eval();
    if metal_batched {
        unsafe { mlx_sys::mlx_test_kquant_counting(true) };
    }
    model
        .append_context_batched_store(&mut batched, &f4, 14, &t4)
        .unwrap();
    batched.eval().unwrap();
    if metal_batched {
        let stores = unsafe { mlx_sys::mlx_test_kquant_family_count(c"kv_store_rows".as_ptr()) };
        unsafe { mlx_sys::mlx_test_kquant_counting(false) };
        assert_eq!(
            stores, 2,
            "5-layer wraparound append must dispatch 2 batched KvStoreRows (not 10), got {stores}"
        );
    }
    oracle.append(&model, &f4, 14, &t4).unwrap();
    oracle.eval().unwrap();
    assert_caches_match("step4-wraparound", &batched, &oracle);

    // Step 5: post-wrap linear append `19..23` (slots 3..7) -> 1 KvStoreRows!
    let f5 = make_fused(4, 505);
    let t5 = [20u32, 21, 22, 23];
    f5.eval();
    if metal_batched {
        unsafe { mlx_sys::mlx_test_kquant_counting(true) };
    }
    model
        .append_context_batched_store(&mut batched, &f5, 19, &t5)
        .unwrap();
    batched.eval().unwrap();
    if metal_batched {
        let stores = unsafe { mlx_sys::mlx_test_kquant_family_count(c"kv_store_rows".as_ptr()) };
        unsafe { mlx_sys::mlx_test_kquant_counting(false) };
        assert_eq!(
            stores, 1,
            "5-layer post-wrap append must dispatch 1 batched KvStoreRows, got {stores}"
        );
    }
    oracle.append(&model, &f5, 19, &t5).unwrap();
    oracle.eval().unwrap();
    assert_caches_match("step5-postwrap", &batched, &oracle);
}

#[test]
fn q4k_draft_lm_head_fused_topk_matches_fp32_and_compiled_batched() {
    use mlx_core::models::quant_dispatch::{KQuantLayout, parse_mode_str};
    use mlx_core::models::quantized_linear::try_build_kquant_quantized_linear_tiled;
    use mlx_core::utils::gguf::GgufTensorType;
    use mlx_core::utils::gguf_kquant::{KQuantScales, repack_kquant};
    use mlx_core::utils::gguf_test_fixtures::fixture_payload;
    use std::collections::HashMap;

    struct KQuantCountGuard;
    impl Drop for KQuantCountGuard {
        fn drop(&mut self) {
            unsafe { mlx_sys::mlx_test_kquant_counting(false) };
        }
    }

    const VOCAB: i64 = 1024;
    const VALID_VOCAB: usize = 900;
    const HIDDEN: i64 = 256;
    const TOP_K: usize = 16;

    // Build a deterministic `q4k@t64` draft `lm_head` with explicit tied rows
    // and boosted tail rows `[VALID_VOCAB..VOCAB)` to verify `valid_vocab` clamping.
    let format = GgufTensorType::Q4K
        .k_quant_format()
        .expect("Q4K format available");
    let payload = fixture_payload(GgufTensorType::Q4K, (VOCAB * HIDDEN) as usize, 0xD4F2_0001);
    let mut arrays = repack_kquant(format, &payload, VOCAB as usize, HIDDEN as usize).unwrap();
    let ku = HIDDEN as usize;
    let w_cols = format.weight_cols(ku);
    let s_cols = format.scales_cols(ku);
    let b_cols = format.biases_cols(ku);
    for (i, b) in arrays.biases.iter_mut().enumerate() {
        *b = 0x2400u16 + ((i as u16) & 0x01FFu16);
    }
    // Boost out-of-range tail rows `[VALID_VOCAB..VOCAB)` so any vocab leak dominates top-K.
    for row in VALID_VOCAB..(VOCAB as usize) {
        let base = row * b_cols;
        for j in (0..b_cols).step_by(2) {
            arrays.biases[base + j] = 0x4800u16;
            arrays.biases[base + j + 1] = 0x0000u16;
        }
    }
    // Copy exact row parameters so multiple columns tie bit-for-bit.
    for &(src, dst) in &[(19usize, 92usize), (19, 165), (19, 238)] {
        let src_w = arrays.weight[src * w_cols..(src + 1) * w_cols].to_vec();
        arrays.weight[dst * w_cols..(dst + 1) * w_cols].copy_from_slice(&src_w);
        if let KQuantScales::Unsigned(ref mut sc) = arrays.scales {
            let src_s = sc[src * s_cols..(src + 1) * s_cols].to_vec();
            sc[dst * s_cols..(dst + 1) * s_cols].copy_from_slice(&src_s);
        }
        let src_b = arrays.biases[src * b_cols..(src + 1) * b_cols].to_vec();
        arrays.biases[dst * b_cols..(dst + 1) * b_cols].copy_from_slice(&src_b);
    }
    let weight = MxArray::from_uint32(&arrays.weight, &[VOCAB, w_cols as i64]).unwrap();
    let scales = match &arrays.scales {
        KQuantScales::Unsigned(v) => MxArray::from_uint8(v, &[VOCAB, s_cols as i64]).unwrap(),
        KQuantScales::Signed(_) => unreachable!("Q4K scales are unsigned"),
    };
    let biases = MxArray::from_float16(&arrays.biases, &[VOCAB, b_cols as i64]).unwrap();
    let qparams = HashMap::from([
        ("lm_head.weight".to_string(), weight),
        ("lm_head.scales".to_string(), scales),
        ("lm_head.biases".to_string(), biases),
    ]);
    let mut tiled_list = Vec::new();
    let mode = parse_mode_str(Some("q4k")).expect("q4k mode");
    let ql = try_build_kquant_quantized_linear_tiled(
        &qparams,
        "lm_head",
        mode,
        KQuantLayout::RowMajor,
        "qwen3_5",
        &mut tiled_list,
    )
    .unwrap()
    .expect("q4k@t64 quantized linear built");
    ql.eval_packed_arrays("q4k_draft_lm_head_test").unwrap();
    let lm_head_proj = LinearProj::Quantized(ql);

    let target = mlx_core::models::qwen3_5::config::Qwen3_5Config {
        rope_scaling: None,
        qwen35_gguf_gdn_layout: None,
        kv_format: None,
        vocab_size: VOCAB as i32,
        hidden_size: HIDDEN as i32,
        num_layers: 4,
        num_heads: 2,
        num_kv_heads: 1,
        intermediate_size: 512,
        rms_norm_eps: 1e-6,
        head_dim: 128,
        tie_word_embeddings: false,
        attention_bias: false,
        max_position_embeddings: 512,
        pad_token_id: 0,
        eos_token_id: 2,
        bos_token_id: 1,
        linear_num_value_heads: 2,
        linear_num_key_heads: 2,
        linear_key_head_dim: 8,
        linear_value_head_dim: 8,
        linear_conv_kernel_dim: 4,
        full_attention_interval: 4,
        partial_rotary_factor: 0.25,
        rope_theta: 10_000.0,
        paged_cache_memory_mb: None,
        paged_block_size: None,
        n_mtp_layers: 0,
    };
    let mut model = super::tiny_dflash2_model_with_block(&target, 7).unwrap();
    model.config.sliding_window = 64;
    model.config.valid_vocab_size = Some(VALID_VOCAB);
    model.selector.valid_vocab_size = Some(VALID_VOCAB);
    model.selector.top_k = TOP_K;
    model.execution_policy = model
        .execution_policy
        .with_inkling2_metal_profile(true, false);
    model.set_project_proposals_only(true);

    // Guard rejections must hold on every host (CPU / CUDA / Metal).
    let f32_in = MxArray::zeros(&[1, 7, HIDDEN], Some(DType::Float32)).unwrap();
    assert!(
        model
            .try_fused_q4k_draft_topk(
                Some(super::EmbeddedLmHead::Proj(&lm_head_proj)),
                None,
                &f32_in,
            )
            .unwrap()
            .is_none(),
        "non-BF16 input must decline fused q4k topk"
    );
    let over_m = MxArray::zeros(&[5, 7, HIDDEN], Some(DType::BFloat16)).unwrap();
    assert!(
        model
            .try_fused_q4k_draft_topk(
                Some(super::EmbeddedLmHead::Proj(&lm_head_proj)),
                None,
                &over_m,
            )
            .unwrap()
            .is_none(),
        "M=35 > 32 must decline fused q4k topk"
    );
    let bf16_m7 = MxArray::random_normal(&[1, 7, HIDDEN], 0.0, 0.5, Some(DType::BFloat16)).unwrap();
    assert!(
        model
            .try_fused_q4k_draft_topk(None, None, &bf16_m7)
            .unwrap()
            .is_none(),
        "missing target lm_head must return None"
    );

    if !unsafe {
        mlx_sys::mlx_metal_is_available() && mlx_sys::mlx_kquant_q4k_matrix_nax_supported()
    } {
        return;
    }

    // 1. Direct `try_fused_q4k_draft_topk` parity vs FP32 reference across M=7 and M=28
    //    (verifying ascending order, valid_vocab clamping, and tie-breaking).
    let LinearProj::Quantized(ref ql_ref) = lm_head_proj else {
        unreachable!();
    };
    let w_f32 = ql_ref
        .dequantized_weight()
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .transpose(None)
        .unwrap();
    w_f32.eval();

    for batch in [1i64, 4] {
        let x =
            MxArray::random_normal(&[batch, 7, HIDDEN], 0.0, 0.5, Some(DType::BFloat16)).unwrap();
        x.eval();
        let (got_ids, got_vals) = model
            .try_fused_q4k_draft_topk(Some(super::EmbeddedLmHead::Proj(&lm_head_proj)), None, &x)
            .unwrap()
            .expect("Metal NAX q4k@t64 must take fused topk");
        MxArray::eval_arrays(&[&got_ids, &got_vals]).unwrap();
        assert_eq!(got_ids.shape().unwrap().as_ref(), &[batch, 7, TOP_K as i64]);
        assert_eq!(
            got_vals.shape().unwrap().as_ref(),
            &[batch, 7, TOP_K as i64]
        );
        assert_eq!(got_ids.dtype().unwrap(), DType::Int32);
        assert_eq!(got_vals.dtype().unwrap(), DType::Float32);

        let ids_host = got_ids.to_int32().unwrap();
        let vals_host = got_vals.to_float32().unwrap();

        // Batched `try_fused_q4k_draft_topk([4, 7, H])` must match 4 solo `[1, 7, H]` calls.
        if batch == 4 {
            for lane in 0..4i64 {
                let x_lane = x.slice_axis(0, lane, lane + 1).unwrap();
                let (s_ids, s_vals) = model
                    .try_fused_q4k_draft_topk(
                        Some(super::EmbeddedLmHead::Proj(&lm_head_proj)),
                        None,
                        &x_lane,
                    )
                    .unwrap()
                    .expect("solo lane fused topk");
                MxArray::eval_arrays(&[&s_ids, &s_vals]).unwrap();
                let off = (lane as usize) * 7 * TOP_K;
                assert_eq!(
                    &ids_host[off..off + 7 * TOP_K],
                    s_ids.to_int32().unwrap().as_ref(),
                    "batched lane {lane} fused topk ids must match solo"
                );
                assert_eq!(
                    &vals_host[off..off + 7 * TOP_K],
                    s_vals.to_float32().unwrap().as_ref(),
                    "batched lane {lane} fused topk vals must match solo"
                );
            }
        }

        let flat_x = x.reshape(&[batch * 7, HIDDEN]).unwrap();
        let ref_logits = match ql_ref.try_q4k_head_f32(&flat_x).unwrap() {
            Some(f32_head) => f32_head,
            None => flat_x
                .astype(DType::Float32)
                .unwrap()
                .matmul(&w_f32)
                .unwrap(),
        };
        let ref_host = ref_logits.to_float32().unwrap();

        for row in 0..(batch * 7) as usize {
            let row_logits =
                &ref_host[row * (VOCAB as usize)..row * (VOCAB as usize) + VALID_VOCAB];
            let mut pairs: Vec<(f32, i32)> = row_logits
                .iter()
                .enumerate()
                .map(|(i, &v)| (v, i as i32))
                .collect();
            // Sort descending by `(val DESC, id ASC)`, take top K, then reverse to
            // ascending `(val ASC, id DESC)` so `(max, smallest-id)` lands at K - 1.
            pairs.sort_by(|(va, ia), (vb, ib)| vb.total_cmp(va).then_with(|| ia.cmp(ib)));
            pairs.truncate(TOP_K);
            pairs.reverse();

            let row_ids = &ids_host[row * TOP_K..(row + 1) * TOP_K];
            let row_vals = &vals_host[row * TOP_K..(row + 1) * TOP_K];
            for k in 0..TOP_K {
                assert!(
                    (0..VALID_VOCAB as i32).contains(&row_ids[k]),
                    "batch={batch} row={row} k={k}: vocab leak id={}",
                    row_ids[k]
                );
                if k + 1 < TOP_K {
                    assert!(
                        row_vals[k] <= row_vals[k + 1],
                        "batch={batch} row={row}: topk values must be ascending: {row_vals:?}"
                    );
                }
                assert_eq!(
                    row_ids[k], pairs[k].1,
                    "batch={batch} row={row} k={k}: id mismatch got={row_ids:?} want={pairs:?}"
                );
                assert!(
                    (row_vals[k] - pairs[k].0).abs() <= 1e-4,
                    "batch={batch} row={row} k={k}: val mismatch {} vs {}",
                    row_vals[k],
                    pairs[k].0
                );
            }
        }
    }

    // Exact all-zero tie-breaking: every token in `[0..VALID_VOCAB)` ties at `0.0`,
    // so ascending order with smallest-id at `K - 1` must yield `[15, 14, ..., 1, 0]`.
    let zero_x = MxArray::zeros(&[1, 7, HIDDEN], Some(DType::BFloat16)).unwrap();
    let (tie_ids, tie_vals) = model
        .try_fused_q4k_draft_topk(
            Some(super::EmbeddedLmHead::Proj(&lm_head_proj)),
            None,
            &zero_x,
        )
        .unwrap()
        .expect("zero-input tie check must use fused topk");
    MxArray::eval_arrays(&[&tie_ids, &tie_vals]).unwrap();
    let expected_tie: Vec<i32> = (0..TOP_K as i32).rev().collect();
    let tie_ids_host = tie_ids.to_int32().unwrap();
    let tie_vals_host = tie_vals.to_float32().unwrap();
    assert!(
        tie_vals_host.iter().all(|&v| v == 0.0),
        "zero input must yield exact 0.0 topk logits"
    );
    for row in 0..7 {
        let got = &tie_ids_host[row * TOP_K..(row + 1) * TOP_K];
        assert_eq!(
            got,
            expected_tie.as_slice(),
            "zero tie row {row}: max+smallest-id must sit at K-1"
        );
    }

    // 2. End-to-end Solo Compiled == Solo Eager & Batched Compiled == Batched Eager == Solo.
    struct Q4kTargetView<'a> {
        embedding: &'a Embedding,
        lm_head: &'a LinearProj,
    }
    impl super::DFlash2TargetView for Q4kTargetView<'_> {
        fn embed(&mut self, block: &MxArray, _ids: &[i32]) -> napi::Result<MxArray> {
            self.embedding.forward(block)
        }
        fn logits(&mut self, hidden: &MxArray) -> napi::Result<MxArray> {
            self.lm_head.forward_logits(hidden)
        }
        fn traced(&self) -> Option<(&Embedding, Option<&LinearProj>)> {
            Some((self.embedding, Some(self.lm_head)))
        }
        fn target_lm_head_proj(&self) -> Option<&LinearProj> {
            Some(self.lm_head)
        }
        fn project_proposals_only(&self) -> bool {
            true
        }
    }

    let mut embedding = Embedding::new(VOCAB as u32, HIDDEN as u32).unwrap();
    embedding
        .load_weight(
            &MxArray::random_normal(&[VOCAB, HIDDEN], 0.0, 0.5, Some(DType::BFloat16)).unwrap(),
        )
        .unwrap();

    let make_ctx = |len: i64, seed: u64| -> DFlash2ContextCache {
        unsafe { mlx_sys::mlx_seed(seed) };
        let fused =
            MxArray::random_normal(&[1, len, HIDDEN], 0.0, 0.5, Some(DType::BFloat16)).unwrap();
        let toks: Vec<u32> = (0..len as u32).map(|i| 1 + (i * 17) % 800).collect();
        let mut ctx = DFlash2ContextCache::new(&model.config);
        ctx.append(&model, &fused, 0, &toks).unwrap();
        ctx.eval().unwrap();
        ctx
    };

    let base_ctxs: Vec<DFlash2ContextCache> = [
        make_ctx(10, 0xA101),
        make_ctx(12, 0xA102),
        make_ctx(14, 0xA103),
        make_ctx(16, 0xA104),
    ]
    .into_iter()
    .collect();
    let anchors = [11u32, 23, 37, 53];
    let mut view = Q4kTargetView {
        embedding: &embedding,
        lm_head: &lm_head_proj,
    };

    // Warmup so `compiled.prepared = true`.
    let mut warm_ctx = base_ctxs[0].clone();
    let _ = model
        .propose_tree_lattice(
            &embedding,
            Some(&lm_head_proj),
            &mut warm_ctx,
            anchors[0],
            7,
        )
        .unwrap();
    assert!(model.compiled.prepared.load(super::Ordering::Relaxed));

    // Solo traced compiled vs solo traced eager (exact match + fused topk64 dispatched).
    let mut ctx_solo_c = base_ctxs[0].clone();
    let mut ctx_solo_e = base_ctxs[0].clone();
    let solo_compiled = {
        let _guard = KQuantCountGuard;
        unsafe { mlx_sys::mlx_test_kquant_counting(true) };
        let lat = model
            .propose_tree_lattice(
                &embedding,
                Some(&lm_head_proj),
                &mut ctx_solo_c,
                anchors[0],
                7,
            )
            .unwrap();
        let p2_count = unsafe {
            mlx_sys::mlx_test_kquant_family_count(c"qmm_matrix_nax_t64_topk64_p2".as_ptr())
        };
        assert_eq!(
            p2_count, 1,
            "solo compiled tree lattice must dispatch fused q4k topk64 once, got {p2_count}"
        );
        lat
    };
    model
        .compiled
        .disabled
        .store(true, super::Ordering::Relaxed);
    let solo_eager = model
        .propose_tree_lattice(
            &embedding,
            Some(&lm_head_proj),
            &mut ctx_solo_e,
            anchors[0],
            7,
        )
        .unwrap();
    model
        .compiled
        .disabled
        .store(false, super::Ordering::Relaxed);
    assert_eq!(solo_compiled.ids, solo_eager.ids);
    assert_eq!(solo_compiled.probs, solo_eager.probs);
    assert_eq!(solo_compiled.top_candidate, solo_eager.top_candidate);

    // Solo embedded compiled vs solo embedded eager.
    let mut ctx_emb_c = base_ctxs[1].clone();
    let mut ctx_emb_e = base_ctxs[1].clone();
    let (emb_c_ids, emb_c_scores) = {
        let _guard = KQuantCountGuard;
        unsafe { mlx_sys::mlx_test_kquant_counting(true) };
        let pair = model
            .propose_tree_lattice_arrays_embedded(&mut view, &mut ctx_emb_c, anchors[1], 7)
            .unwrap();
        MxArray::eval_arrays(&[&pair.0, &pair.1]).unwrap();
        let p2_count = unsafe {
            mlx_sys::mlx_test_kquant_family_count(c"qmm_matrix_nax_t64_topk64_p2".as_ptr())
        };
        assert_eq!(
            p2_count, 1,
            "solo embedded compiled must dispatch fused q4k topk64 once, got {p2_count}"
        );
        pair
    };
    model
        .compiled
        .disabled
        .store(true, super::Ordering::Relaxed);
    let (emb_e_ids, emb_e_scores) = model
        .propose_tree_lattice_arrays_embedded(&mut view, &mut ctx_emb_e, anchors[1], 7)
        .unwrap();
    MxArray::eval_arrays(&[&emb_e_ids, &emb_e_scores]).unwrap();
    model
        .compiled
        .disabled
        .store(false, super::Ordering::Relaxed);
    assert_eq!(
        emb_c_ids.to_int32().unwrap().as_ref(),
        emb_e_ids.to_int32().unwrap().as_ref()
    );
    assert_eq!(
        emb_c_scores.to_float32().unwrap().as_ref(),
        emb_e_scores.to_float32().unwrap().as_ref()
    );

    // Batched compiled (N=2 -> M=14 and N=4 -> M=28) == Batched eager & matches solo per-lane!
    for n in [2usize, 4] {
        let mut ctxs_bc: Vec<DFlash2ContextCache> = base_ctxs[..n].to_vec();
        let mut ctxs_be: Vec<DFlash2ContextCache> = base_ctxs[..n].to_vec();
        let mut refs_bc: Vec<&mut DFlash2ContextCache> = ctxs_bc.iter_mut().collect();
        let batched_c: Vec<(MxArray, MxArray)> = {
            let _guard = KQuantCountGuard;
            unsafe { mlx_sys::mlx_test_kquant_counting(true) };
            let res: Vec<(MxArray, MxArray)> = model
                .propose_tree_lattice_arrays_batched(&mut view, &mut refs_bc, &anchors[..n], 7)
                .into_iter()
                .map(napi::Result::unwrap)
                .collect();
            let eval_refs: Vec<&MxArray> = res.iter().flat_map(|(c, s)| [c, s]).collect();
            MxArray::eval_arrays(&eval_refs).unwrap();
            let p2_count = unsafe {
                mlx_sys::mlx_test_kquant_family_count(c"qmm_matrix_nax_t64_topk64_p2".as_ptr())
            };
            assert_eq!(
                p2_count, 1,
                "batched N={n} compiled must dispatch ONE fused q4k topk64, got {p2_count}"
            );
            res
        };

        model
            .compiled
            .disabled
            .store(true, super::Ordering::Relaxed);
        let mut refs_be: Vec<&mut DFlash2ContextCache> = ctxs_be.iter_mut().collect();
        let batched_e: Vec<(MxArray, MxArray)> = model
            .propose_tree_lattice_arrays_batched(&mut view, &mut refs_be, &anchors[..n], 7)
            .into_iter()
            .map(napi::Result::unwrap)
            .collect();
        let eval_refs: Vec<&MxArray> = batched_e.iter().flat_map(|(c, s)| [c, s]).collect();
        MxArray::eval_arrays(&eval_refs).unwrap();
        model
            .compiled
            .disabled
            .store(false, super::Ordering::Relaxed);

        for lane in 0..n {
            let bc_ids = batched_c[lane].0.to_int32().unwrap();
            let be_ids = batched_e[lane].0.to_int32().unwrap();
            let bc_scores = batched_c[lane].1.to_float32().unwrap();
            let be_scores = batched_e[lane].1.to_float32().unwrap();
            assert_eq!(
                bc_ids.as_ref(),
                be_ids.as_ref(),
                "batched N={n} lane={lane}: compiled vs eager ids mismatch"
            );
            assert_eq!(
                bc_scores.as_ref(),
                be_scores.as_ref(),
                "batched N={n} lane={lane}: compiled vs eager scores mismatch"
            );

            // Also cross-check against independent solo on the exact same lane context.
            let mut ctx_solo = base_ctxs[lane].clone();
            let (s_ids, s_scores) = model
                .propose_tree_lattice_arrays_embedded(&mut view, &mut ctx_solo, anchors[lane], 7)
                .unwrap();
            MxArray::eval_arrays(&[&s_ids, &s_scores]).unwrap();
            let s_ids_host = s_ids.to_int32().unwrap();
            let s_scores_host = s_scores.to_float32().unwrap();
            assert!(
                bc_ids
                    .iter()
                    .all(|&id| (0..VALID_VOCAB as i32).contains(&id)),
                "batched N={n} lane={lane}: candidate leaked outside valid_vocab"
            );
            for pos in 0..7 {
                let row_off = pos * TOP_K;
                let bc_row = &bc_ids[row_off..row_off + TOP_K];
                let solo_row = &s_ids_host[row_off..row_off + TOP_K];
                let overlap = bc_row.iter().filter(|id| solo_row.contains(id)).count();
                assert!(
                    overlap >= TOP_K - 2,
                    "batched N={n} lane={lane} pos={pos}: top-K overlap {overlap}/{TOP_K} too low"
                );
                let bc_row_max = bc_scores[pos * TOP_K * TOP_K..(pos + 1) * TOP_K * TOP_K]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max);
                let solo_row_max = s_scores_host[pos * TOP_K * TOP_K..(pos + 1) * TOP_K * TOP_K]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max);
                assert!(
                    (bc_row_max - solo_row_max).abs() < 5e-2,
                    "batched N={n} lane={lane} pos={pos}: max score diverged ({bc_row_max} vs {solo_row_max})"
                );
            }
        }
    }
}
