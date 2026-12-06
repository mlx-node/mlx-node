use mlx_core::array::DType;
use mlx_core::array::MxArray;
use mlx_core::models::qwen4_exp::*;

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

#[test]
fn store_mtp_banks_ready_tracks_inline_and_aux_residency() {
    let path = mlx_core_tests::fixture("qwen4-exp/model.gguf");
    let mut store = weights::Store::open_fixture(&path, None).unwrap();
    assert!(
        !store.mtp_banks_ready(),
        "store without MTP tensors must report mtp_banks_ready() == false"
    );
    // Simulate inline MTP block 40 with 3 expert tensors.
    store.inline_mtp_block = Some(40);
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
    let names = [
        "blk.40.ffn_gate_exps.weight",
        "blk.40.ffn_up_exps.weight",
        "blk.40.ffn_down_exps.weight",
    ];
    for name in names {
        store.tensors.insert(
            name.to_owned(),
            weights::Tensor::gguf_descriptor(
                vec![2, 2, 32],
                mlx_core::utils::gguf::GgufTensorType::Q4K,
            ),
        );
    }
    assert!(
        !store.mtp_banks_ready(),
        "inline MTP descriptors without resident banks must report false"
    );
    store.install_test_bank(names[0], vec![2, 2, 32], dummy_weight());
    store.install_test_bank(names[1], vec![2, 2, 32], dummy_weight());
    assert!(
        !store.mtp_banks_ready(),
        "partially installed MTP banks must report false"
    );
    store.install_test_bank(names[2], vec![2, 2, 32], dummy_weight());
    assert!(
        store.mtp_banks_ready(),
        "all 3 inline MTP banks resident must report true"
    );
    // Native / inline MTP remains opt-in even under direct residency.
    assert!(!Qwen4ExpModel::should_auto_enable_mtp(
        false,
        true,
        store.plan.direct && store.mtp_banks_ready()
    ));
    store.plan.direct = true;
    assert!(!Qwen4ExpModel::should_auto_enable_mtp(
        false,
        true,
        store.plan.direct && store.mtp_banks_ready()
    ));
    assert!(Qwen4ExpModel::should_auto_enable_mtp(
        true,
        true,
        store.plan.direct && store.mtp_banks_ready()
    ));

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
    let path = mlx_core_tests::fixture("qwen4-exp/model.gguf");
    let mut store = weights::Store::open_fixture(&path, None).unwrap();
    store.inline_mtp_block = Some(40);
    for name in [
        "blk.40.ffn_gate_exps.weight",
        "blk.40.ffn_up_exps.weight",
        "blk.40.ffn_down_exps.weight",
    ] {
        store.tensors.insert(
            name.to_owned(),
            weights::Tensor::gguf_descriptor(
                vec![2, 2, 32],
                mlx_core::utils::gguf::GgufTensorType::Q4K,
            ),
        );
    }
    let checkpoint_has_mtp = true;
    let mut initial_store = Some(store);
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
