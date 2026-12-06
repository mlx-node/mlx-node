use mlx_core::models::qwen4_exp::live::*;
use std::sync::atomic::Ordering;

#[test]
fn load_gate_reason_names_bank_size_and_budget() {
    let reason = Fallback::LoadGate {
        bank_bytes: 73 << 30,
        budget: 61 << 30,
    };
    assert_eq!(
        reason.to_string(),
        "load gate: direct expert banks need 73.0 GiB, the host leaves 61.0 GiB"
    );
    let live = Live::default();
    assert!(live.fallback().is_none());
    assert_eq!(live.residency(), Residency::Rows);
    live.set_fallback(reason.clone());
    assert_eq!(live.fallback(), Some(reason));
    assert_eq!(live.residency(), Residency::HostGate);
    let plan = Fallback::StorePlan {
        bank_bytes: 73 << 30,
        cap: 59 << 30,
    };
    assert_eq!(
        plan.to_string(),
        "store plan: experts stream through a 59.0 GiB store, all banks need 73.0 GiB"
    );
    live.set_fallback(plan);
    assert_eq!(live.residency().as_str(), "store-plan");
    live.direct.store(true, Ordering::Release);
    assert_eq!(live.residency().as_str(), "direct");
}
