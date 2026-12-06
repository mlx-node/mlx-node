use mlx_core::array::DType;
use mlx_core::array::MxArray;
use mlx_core::models::qwen4_exp::*;
use mlx_core::tokenizer::Qwen3Tokenizer;

#[test]
fn mtp_auto_enabled_requires_draft_and_keeps_inline_mtp_opt_in() {
    // Draft attached always auto-enables regardless of native MTP state.
    assert!(Qwen4ExpModel::should_auto_enable_mtp(true, false, false));
    assert!(Qwen4ExpModel::should_auto_enable_mtp(true, true, false));
    assert!(Qwen4ExpModel::should_auto_enable_mtp(true, true, true));
    // Native / inline MTP stays opt-in even when direct resident.
    assert!(!Qwen4ExpModel::should_auto_enable_mtp(false, true, true));
    assert!(!Qwen4ExpModel::should_auto_enable_mtp(false, true, false));
    // Without draft or MTP weights, never auto-enables.
    assert!(!Qwen4ExpModel::should_auto_enable_mtp(false, false, true));
    assert!(!Qwen4ExpModel::should_auto_enable_mtp(false, false, false));
}

const INLINE_MTP_EXPERTS: [&str; 3] = [
    "blk.40.ffn_gate_exps.weight",
    "blk.40.ffn_up_exps.weight",
    "blk.40.ffn_down_exps.weight",
];

/// The fixture store with inline MTP block 40: three Q4K expert descriptors,
/// no resident bank.
fn inline_mtp_store() -> weights::Store {
    let path = mlx_core_tests::fixture("qwen4-exp/model.gguf");
    let mut store = weights::Store::open_fixture(&path, None).unwrap();
    store.inline_mtp_block = Some(40);
    for name in INLINE_MTP_EXPERTS {
        store.tensors.insert(
            name.to_owned(),
            weights::Tensor::gguf_descriptor(
                vec![2, 2, 32],
                mlx_core::utils::gguf::GgufTensorType::Q4K,
            ),
        );
    }
    store
}

#[test]
fn store_mtp_banks_ready_tracks_inline_and_aux_residency() {
    let path = mlx_core_tests::fixture("qwen4-exp/model.gguf");
    assert!(
        !weights::Store::open_fixture(&path, None)
            .unwrap()
            .mtp_banks_ready(),
        "store without MTP tensors must report mtp_banks_ready() == false"
    );
    let mut store = inline_mtp_store();
    let dummy_weight = || weights::Weight {
        values: MxArray::zeros(&[4, 4], Some(DType::Float32)).unwrap(),
        dense_bf16: None,
        scales: None,
        biases: None,
        group: 0,
        bits: 0,
        mode: String::new(),
        q8_symmetric_128: false,
        qlinear: None,
    };
    assert!(
        !store.mtp_banks_ready(),
        "inline MTP descriptors without resident banks must report false"
    );
    store.install_test_bank(INLINE_MTP_EXPERTS[0], vec![2, 2, 32], dummy_weight());
    store.install_test_bank(INLINE_MTP_EXPERTS[1], vec![2, 2, 32], dummy_weight());
    assert!(
        !store.mtp_banks_ready(),
        "partially installed MTP banks must report false"
    );
    store.install_test_bank(INLINE_MTP_EXPERTS[2], vec![2, 2, 32], dummy_weight());
    assert!(
        store.mtp_banks_ready(),
        "all 3 inline MTP banks resident must report true"
    );
    // Disabling MTP for an active DFlash2 draft forces `mtp_banks_ready() == false`
    // without clearing `inline_mtp_block`; re-enabling restores it immediately.
    store.set_mtp_disabled(true);
    assert_eq!(store.inline_mtp_block, Some(40));
    assert!(!store.mtp_banks_ready());
    store.set_mtp_disabled(false);
    assert!(store.mtp_banks_ready());
}

#[test]
fn auto_draft_fallback_reenables_inline_blk40_mtp() {
    let checkpoint_has_mtp = true;
    let mut initial_store = Some(inline_mtp_store());
    let mut observed_attempts: Vec<(bool, u64)> = Vec::new();
    let mut dropped = 0usize;
    let ((final_store, effective_has_mtp), draft) = load_target_with_auto_draft_fallback(
        "Qwen4Exp",
        Some(()),
        true,
        |draft_opt, is_auto_attached| {
            let mut s = initial_store.take().unwrap();
            s.set_mtp_disabled(draft_opt.is_some());
            let mtp_est = s.mtp_bank_estimate()?;
            let eff_mtp = checkpoint_has_mtp && draft_opt.is_none();
            observed_attempts.push((eff_mtp, mtp_est));
            if is_auto_attached {
                initial_store = Some(s);
                return Ok(TargetLoadOutcome::DegradedResidency(
                    "simulated residency degradation with auto-draft".into(),
                ));
            }
            Ok(TargetLoadOutcome::Ready((s, eff_mtp)))
        },
        |_| {
            dropped += 1;
        },
    )
    .unwrap();
    assert_eq!(dropped, 1);
    assert!(draft.is_none());
    assert!(effective_has_mtp);
    assert_eq!(observed_attempts.len(), 2);
    // Attempt 1 (auto-draft attached): MTP disabled, estimate == 0.
    assert_eq!(observed_attempts[0], (false, 0));
    // Attempt 2 (fallback target-only): inline blk.40 MTP cleanly re-enabled, estimate > 0.
    assert!(observed_attempts[1].0);
    assert!(observed_attempts[1].1 > 0);
    assert_eq!(final_store.inline_mtp_block, Some(40));
    assert!(final_store.mtp_bank_estimate().unwrap() > 0);
}

#[test]
fn tokenizer_compat_fallback_loads_from_subdir_and_inherits_root_template() {
    let dir = std::env::temp_dir().join(format!("qwen4-tokenizer-compat-{}", uuid::Uuid::new_v4()));
    let compat_dir = dir.join("tokenizer-compat");
    std::fs::create_dir_all(&compat_dir).unwrap();
    let minimal_tok = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            { "id": 1, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
            { "id": 2, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false },
            { "id": 3, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false },
            { "id": 4, "content": "<tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false },
            { "id": 5, "content": "</tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false }
        ],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "BPE",
            "vocab": { "hello": 0 },
            "merges": []
        }
    });
    std::fs::write(
        compat_dir.join("tokenizer.json"),
        serde_json::to_vec(&minimal_tok).unwrap(),
    )
    .unwrap();
    // Root carries chat_template.jinja while tokenizer-compat only has tokenizer.json.
    std::fs::write(
        dir.join("chat_template.jinja"),
        "{% for m in messages %}{{ m.content }}{% endfor %}",
    )
    .unwrap();

    let tok = load_qwen4_tokenizer(&dir, false).unwrap();
    assert!(
        tok.has_chat_template(),
        "tokenizer-compat fallback should inherit root chat_template.jinja when absent in compat dir"
    );
    check_tokenizer_tags(&tok).unwrap();
    // Direct `Qwen3Tokenizer::load_from_file_sync` (the path used by
    // `packages/lm/src/stream.ts`'s `Qwen3Tokenizer.fromPretrained` for
    // prompt counting & context clamping) must also inherit the root template.
    let compat_str = compat_dir
        .join("tokenizer.json")
        .to_string_lossy()
        .into_owned();
    let direct_tok = Qwen3Tokenizer::load_from_file_sync(&compat_str).unwrap();
    assert!(
        direct_tok.has_chat_template(),
        "Qwen3Tokenizer::load_from_file_sync must inherit root chat_template.jinja for tokenizer-compat/"
    );
    let msg: mlx_core::tokenizer::ChatMessage =
        serde_json::from_value(serde_json::json!({ "role": "user", "content": "<think>" }))
            .unwrap();
    let rendered = direct_tok
        .apply_chat_template_sync(&[msg], Some(true), None, None, false)
        .unwrap();
    assert_eq!(rendered, vec![2u32]);
    // GGUF loads do not use the tokenizer-compat fallback.
    assert!(load_qwen4_tokenizer(&dir, true).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tokenizer_compat_patches_special_structural_tags_for_nvfp4() {
    let dir = std::env::temp_dir().join(format!(
        "qwen4-tokenizer-compat-special-tags-{}",
        uuid::Uuid::new_v4()
    ));
    let compat_dir = dir.join("tokenizer-compat");
    std::fs::create_dir_all(&compat_dir).unwrap();
    let minimal_tok = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [
            { "id": 1, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
            { "id": 2, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
            { "id": 3, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
            { "id": 4, "content": "<tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
            { "id": 5, "content": "</tool_call>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
            { "id": 6, "content": "<tool_response>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
            { "id": 7, "content": "</tool_response>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
        ],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "BPE",
            "vocab": { "hello": 0 },
            "merges": []
        }
    });
    std::fs::write(
        compat_dir.join("tokenizer.json"),
        serde_json::to_vec(&minimal_tok).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::json!({ "chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}" }).to_string(),
    )
    .unwrap();

    let tok = load_qwen4_tokenizer(&dir, false).unwrap();
    assert!(tok.has_chat_template());
    check_tokenizer_tags(&tok).unwrap();
    for tag in ["<tool_response>", "</tool_response>"] {
        let ids = tok.encode_sync(tag, Some(false)).unwrap();
        assert_eq!(ids.len(), 1, "{tag} must stay a single token");
        assert_eq!(tok.decode_sync(&ids, true).unwrap(), tag);
    }
    // `<|im_end|>` must remain a special token so skip-special decode strips it.
    let im_end = tok.encode_sync("<|im_end|>", Some(false)).unwrap();
    assert_eq!(im_end.len(), 1);
    assert_eq!(tok.decode_sync(&im_end, true).unwrap(), "");

    let _ = std::fs::remove_dir_all(&dir);
}
