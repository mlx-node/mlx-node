use std::sync::Mutex;

use mlx_core::array::memory::{CUDA_AUTO_CACHE_LIMIT_BYTES, SetCacheLimitError};
use mlx_core::cache_limit::{
    AppliedCacheLimit, ApplyLogLevel, CACHE_LIMIT_ENV, CacheLimitCoordinator,
    DECODE_CACHE_LIMIT_FLOOR, GIB, GPU_HEADROOM_ENV, MIN_FREELIST_BYTES, ModelCacheProfile,
    ONE_GIB, PolicyOverride, apply_cuda_auto_cache_cap, apply_limit_with, cache_policy,
    compute_cache_limit, compute_cache_limit_with_headroom_for_backend, coordinator,
    decode_cache_limit, estimate_metal_overhead, estimate_user_headroom, memory_stats,
    metal_steady_cache_cap, recompute_locked_with,
};

/// Serializes tests that touch process-global env vars so one test
/// never observes another's `MLX_GPU_HEADROOM_GB` setting.
static ENV_LOCK: Mutex<()> = Mutex::new(());

/// Serializes tests that mutate the process-wide pool registry.
static POOL_LOCK: Mutex<()> = Mutex::new(());

/// RAII guard that unsets the env var on drop. Any test that calls
/// `std::env::set_var(GPU_HEADROOM_ENV, ...)` should wrap the call
/// in one of these so a panic cannot leak the variable into the
/// next test.
struct EnvGuard {
    key: &'static str,
    prev: Option<String>,
}

impl EnvGuard {
    fn set(key: &'static str, value: &str) -> Self {
        let prev = std::env::var(key).ok();
        // SAFETY: tests that invoke this serialize on `ENV_LOCK`,
        // so no other test is concurrently reading or writing
        // this var. Production code does not call `set_var` on
        // either of the cache-limit env vars.
        unsafe {
            std::env::set_var(key, value);
        }
        Self { key, prev }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        // SAFETY: see `EnvGuard::set`.
        unsafe {
            match self.prev.take() {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

const GB: u64 = 1u64 << 30;

#[test]
fn model_and_decode_ceilings_restore_baseline_in_either_drop_order() {
    for (model, decode) in [(4, 2), (2, 4)] {
        for model_first in [true, false] {
            let coord = CacheLimitCoordinator::new_for_test();
            let mut state = coord.state_for_test().lock().unwrap();
            let mut actual = 8;
            state.profiles.insert(
                1,
                ModelCacheProfile {
                    weight_bytes: 0,
                    cache_limit: Some(model),
                },
            );
            let ceiling = state.scoped_cache_ceiling(true);
            state
                .limit
                .update(None, ceiling, |n| Some(std::mem::replace(&mut actual, n)));
            state.decode_limits.insert(2, decode as u64);
            let ceiling = state.scoped_cache_ceiling(true);
            state
                .limit
                .update(None, ceiling, |n| Some(std::mem::replace(&mut actual, n)));
            assert_eq!(actual, model.min(decode));
            if model_first {
                state.profiles.remove(&1);
            } else {
                state.decode_limits.remove(&2);
            }
            let ceiling = state.scoped_cache_ceiling(true);
            state
                .limit
                .update(None, ceiling, |n| Some(std::mem::replace(&mut actual, n)));
            assert_eq!(actual, if model_first { decode } else { model });
            state.profiles.clear();
            state.decode_limits.clear();
            state
                .limit
                .update(None, None, |n| Some(std::mem::replace(&mut actual, n)));
            assert_eq!(actual, 8);
        }
    }
}

#[test]
fn global_pin_bypasses_decode_caps_but_keeps_explicit_model_ceilings() {
    let _lock = ENV_LOCK.lock().unwrap();
    let coord = CacheLimitCoordinator::new_for_test();
    let mut state = coord.state_for_test().lock().unwrap();
    state.profiles.insert(
        1,
        ModelCacheProfile {
            weight_bytes: 0,
            cache_limit: Some((GB / 2) as usize),
        },
    );
    state.decode_limits.insert(2, GB / 4);
    for (value, expected_policy, allow_decode) in [
        ("2", Some((2 * GB) as usize), false),
        ("0", None, false),
        ("invalid", None, true),
    ] {
        let _env = EnvGuard::set(CACHE_LIMIT_ENV, value);
        let policy = cache_policy(&state);
        assert_eq!(policy.limit, expected_policy);
        assert_eq!(policy.allow_decode_limit, allow_decode);
        assert_eq!(
            state.scoped_cache_ceiling(policy.allow_decode_limit),
            Some((if allow_decode { GB / 4 } else { GB / 2 }) as usize),
        );
    }
}

#[test]
fn model_ceilings_compose_independently_of_registration_order() {
    let coord = CacheLimitCoordinator::new_for_test();
    let mut state = coord.state_for_test().lock().unwrap();
    state.profiles.insert(
        1,
        ModelCacheProfile {
            weight_bytes: GB,
            cache_limit: Some(2),
        },
    );
    state.profiles.insert(
        2,
        ModelCacheProfile {
            weight_bytes: GB,
            cache_limit: None,
        },
    );
    state.profiles.insert(
        3,
        ModelCacheProfile {
            weight_bytes: GB,
            cache_limit: Some(1),
        },
    );
    assert_eq!(state.cache_ceiling(), Some(1));
    state.profiles.remove(&3);
    assert_eq!(state.cache_ceiling(), Some(2));
    state.profiles.remove(&1);
    assert_eq!(state.cache_ceiling(), None);
}

#[test]
fn model_ceiling_restores_unmanaged_baseline_and_retries_failed_restore() {
    let mut state = AppliedCacheLimit::default();
    let mut actual = 8;
    state.update(None, Some(1), |n| Some(std::mem::replace(&mut actual, n)));
    assert_eq!(actual, 1);
    state.update(None, Some(2), |n| Some(std::mem::replace(&mut actual, n)));
    assert_eq!(actual, 2);
    state.update(None, None, |_| None);
    assert_eq!(state.last_applied, Some(2));
    assert_eq!(state.before_scoped_limits, Some(8));
    state.update(None, None, |n| Some(std::mem::replace(&mut actual, n)));
    assert_eq!(actual, 8);
    assert_eq!(state.before_scoped_limits, None);
}

#[test]
fn model_ceiling_respects_tighter_policy_and_releases_to_surviving_policy() {
    let mut state = AppliedCacheLimit::default();
    let mut actual = 8;
    state.update(Some(2), Some(1), |n| {
        Some(std::mem::replace(&mut actual, n))
    });
    assert_eq!(actual, 1);
    state.update(Some(2), Some(4), |n| {
        Some(std::mem::replace(&mut actual, n))
    });
    assert_eq!(actual, 2);
    state.update(Some(3), None, |n| Some(std::mem::replace(&mut actual, n)));
    assert_eq!(actual, 3);
    assert_eq!(state.before_scoped_limits, None);
    state.update(None, None, |_| panic!("no temporary cap left to restore"));
}

#[test]
fn failed_set_is_not_memoized_and_zero_is_a_real_generic_ceiling() {
    let mut state = AppliedCacheLimit::default();
    state.update(None, Some(0), |_| None);
    assert_eq!(state.last_applied, None);
    assert_eq!(state.before_scoped_limits, None);
    state.update(None, Some(0), |_| Some(8));
    assert_eq!(state.last_applied, Some(0));
    state.update(None, Some(0), |_| {
        panic!("unchanged cap should not be set again")
    });
    state.update(None, None, |n| {
        assert_eq!(n, 8);
        Some(0)
    });
    assert_eq!(state.last_applied, Some(8));
}

#[test]
fn unchanged_target_still_tracks_ceiling_lifetime() {
    let mut state = AppliedCacheLimit::default();
    state.update(Some(2), None, |_| Some(8));
    state.update(Some(2), Some(2), |_| panic!("unchanged target"));
    assert_eq!(state.before_scoped_limits, Some(2));
    state.update(Some(2), None, |_| panic!("unchanged target"));
    assert_eq!(state.before_scoped_limits, None);
    state.update(None, None, |_| panic!("no temporary cap remains"));
}

/// Clear any stale `MLX_GPU_HEADROOM_GB` before asserting on the
/// auto formula. Must be called while holding `ENV_LOCK`.
fn clear_headroom_env() {
    // SAFETY: callers hold `ENV_LOCK` so no concurrent access.
    unsafe {
        std::env::remove_var(GPU_HEADROOM_ENV);
    }
}

/// Tolerance helper for GiB-level assertions: integer rounding in
/// the overhead/headroom derivations can shift the cap by a few
/// bytes, so we allow 0.1 GiB of slack.
fn approx_eq_gb(actual: u64, expected_gb: f64) {
    let actual_gb = actual as f64 / ONE_GIB;
    let diff = (actual_gb - expected_gb).abs();
    assert!(
        diff <= 0.1,
        "expected cap ≈ {expected_gb:.2} GB, got {actual_gb:.4} GB (diff {diff:.4})",
    );
}

// ── compute_cache_limit sanity cases ──────────────────────────

#[test]
fn case1_96gb_wired_36gb_weights() {
    let _lock = ENV_LOCK.lock().unwrap();
    clear_headroom_env();
    // overhead = max(4, 96/20=4.8) = 4.8 GB
    // headroom = max(4, 96/10=9.6) = 9.6 GB
    // budget_cap = 96 - 36 - 4.8 - 9.6 = 45.6 GB
    // On Metal hosts, steady_cap = (96/16).clamp(128 MiB, 8 GiB) = 6.0 GB caps budget_cap downward.
    let cap = compute_cache_limit(36 * GB, 0, 96 * GB);
    if mlx_core::accelerator::host_has_metal() {
        approx_eq_gb(cap, 6.0);
    } else {
        approx_eq_gb(cap, 45.6);
    }
}

#[test]
fn case2_48gb_wired_36gb_weights() {
    let _lock = ENV_LOCK.lock().unwrap();
    clear_headroom_env();
    // overhead = max(4, 48/20=2.4) = 4 GB (floor)
    // headroom = max(4, 48/10=4.8) = 4.8 GB
    // budget_cap = 48 - 36 - 4 - 4.8 = 3.2 GB
    // On Metal hosts, steady_cap = (48/16).clamp(128 MiB, 8 GiB) = 3.0 GB.
    let cap = compute_cache_limit(36 * GB, 0, 48 * GB);
    if mlx_core::accelerator::host_has_metal() {
        approx_eq_gb(cap, 3.0);
    } else {
        approx_eq_gb(cap, 3.2);
    }
}

#[test]
fn case3_48gb_wired_42gb_weights_hits_floor() {
    let _lock = ENV_LOCK.lock().unwrap();
    clear_headroom_env();
    // overhead = 4 GB, headroom = 4.8 GB
    // reserved = 42 + 4 + 4.8 = 50.8 GB > 48 GB wired → floor
    let cap = compute_cache_limit(42 * GB, 0, 48 * GB);
    assert_eq!(cap, MIN_FREELIST_BYTES);
    approx_eq_gb(cap, 1.0);
}

#[test]
fn case4_192gb_wired_36gb_weights() {
    let _lock = ENV_LOCK.lock().unwrap();
    clear_headroom_env();
    // overhead = max(4, 192/20=9.6) = 9.6 GB
    // headroom = max(4, 192/10=19.2) = 19.2 GB
    // budget_cap = 192 - 36 - 9.6 - 19.2 = 127.2 GB
    // On Metal hosts, steady_cap = (192/16).clamp(128 MiB, 8 GiB) = 8.0 GB.
    let cap = compute_cache_limit(36 * GB, 0, 192 * GB);
    if mlx_core::accelerator::host_has_metal() {
        approx_eq_gb(cap, 8.0);
    } else {
        approx_eq_gb(cap, 127.2);
    }
}

#[test]
fn case5_192gb_wired_10gb_weights() {
    let _lock = ENV_LOCK.lock().unwrap();
    clear_headroom_env();
    // overhead = 9.6 GB, headroom = 19.2 GB
    // budget_cap = 192 - 10 - 9.6 - 19.2 = 153.2 GB
    // On Metal hosts, steady_cap = 8.0 GB.
    let cap = compute_cache_limit(10 * GB, 0, 192 * GB);
    if mlx_core::accelerator::host_has_metal() {
        approx_eq_gb(cap, 8.0);
    } else {
        approx_eq_gb(cap, 153.2);
    }
}

#[test]
fn non_metal_backend_keeps_full_budget_cap_without_steady_clamp() {
    // Non-Metal (CPU-only and CUDA) hosts must keep the unclamped budget cap,
    // while Metal hosts apply the 128 MiB..=8 GiB steady-state ceiling.
    let headroom = 96 * GB / 10; // 9.6 GB
    let metal_cap =
        compute_cache_limit_with_headroom_for_backend(36 * GB, 0, 96 * GB, headroom, true);
    let non_metal_cap =
        compute_cache_limit_with_headroom_for_backend(36 * GB, 0, 96 * GB, headroom, false);
    approx_eq_gb(metal_cap, 6.0);
    approx_eq_gb(non_metal_cap, 45.6);
}

#[test]
fn metal_steady_cache_cap_scales_and_clamps_1_to_8_gib() {
    const MIB: u64 = 1u64 << 20;
    const CI_VM_WIRED: u64 = 5_010_305_024; // ~4.67 GiB on 7 GB CI runner

    assert_eq!(metal_steady_cache_cap(0), GB);
    assert_eq!(metal_steady_cache_cap(GB), 128 * MIB);
    assert_eq!(metal_steady_cache_cap(2 * GB), 128 * MIB);
    assert_eq!(metal_steady_cache_cap(CI_VM_WIRED), CI_VM_WIRED / 16);
    assert_eq!(metal_steady_cache_cap(8 * GB), 512 * MIB);
    assert_eq!(metal_steady_cache_cap(16 * GB), GB);
    assert_eq!(metal_steady_cache_cap(24 * GB), (24 * GB) / 16);
    assert_eq!(metal_steady_cache_cap(32 * GB), 2 * GB);
    assert_eq!(metal_steady_cache_cap(48 * GB), 3 * GB);
    assert_eq!(metal_steady_cache_cap(64 * GB), 4 * GB);
    assert_eq!(metal_steady_cache_cap(96 * GB), 6 * GB);
    assert_eq!(metal_steady_cache_cap(128 * GB), 8 * GB);
    assert_eq!(metal_steady_cache_cap(192 * GB), 8 * GB);
}

#[test]
fn small_ram_metal_tight_fit_caps_below_one_gib_while_non_metal_keeps_floor() {
    const CI_VM_WIRED: u64 = 5_010_305_024; // ~4.67 GiB
    let weights = (1.11 * ONE_GIB) as u64;
    let pool_bytes = (1.79 * ONE_GIB) as u64;
    let headroom = 4 * GB;

    let metal_cap = compute_cache_limit_with_headroom_for_backend(
        weights,
        pool_bytes,
        CI_VM_WIRED,
        headroom,
        true,
    );
    let non_metal_cap = compute_cache_limit_with_headroom_for_backend(
        weights,
        pool_bytes,
        CI_VM_WIRED,
        headroom,
        false,
    );

    assert_eq!(metal_cap, CI_VM_WIRED / 16);
    assert_eq!(non_metal_cap, MIN_FREELIST_BYTES);
}

#[test]
fn tight_fit_budget_below_steady_cap_is_never_raised() {
    let _lock = ENV_LOCK.lock().unwrap();
    clear_headroom_env();
    // 48 GB wired → steady_cap = 3 GB, overhead = 4 GB, headroom = 4.8 GB.
    // With 37.5 GB weights, budget_cap = 48 - 37.5 - 4 - 4.8 = 1.7 GB (< 3 GB).
    let cap = compute_cache_limit(37 * GB + GB / 2, 0, 48 * GB);
    approx_eq_gb(cap, 1.7);
}

#[test]
fn apply_cuda_auto_cache_cap_clamps_all_cuda_hosts_to_4_gib_without_raising_tight_caps() {
    assert_eq!(CUDA_AUTO_CACHE_LIMIT_BYTES, 4 * GB);
    // CUDA (Windows WDDM and Linux CUDA) clamps auto budgets > 4 GiB down to 4 GiB.
    assert_eq!(apply_cuda_auto_cache_cap(45 * GB, true), 4 * GB);
    assert_eq!(apply_cuda_auto_cache_cap(4 * GB, true), 4 * GB);
    // Tight-fit budgets below 4 GiB are never raised.
    assert_eq!(apply_cuda_auto_cache_cap(2 * GB, true), 2 * GB);
    assert_eq!(apply_cuda_auto_cache_cap(GB, true), GB);
    // Non-CUDA hosts stay untouched.
    assert_eq!(apply_cuda_auto_cache_cap(45 * GB, false), 45 * GB);
    assert_eq!(apply_cuda_auto_cache_cap(2 * GB, false), 2 * GB);
}

#[test]
fn explicit_cache_limit_env_bypasses_metal_steady_cap() {
    let _lock = ENV_LOCK.lock().unwrap();
    let _env = EnvGuard::set(CACHE_LIMIT_ENV, "16");
    let coord = CacheLimitCoordinator::new_for_test();
    let mut state = coord.state_for_test().lock().unwrap();
    state.profiles.insert(
        1,
        ModelCacheProfile {
            weight_bytes: 10 * GB,
            cache_limit: None,
        },
    );
    let policy = cache_policy(&state);
    assert_eq!(policy.limit, Some((16 * GB) as usize));
    assert!(!policy.allow_decode_limit);
}

#[test]
fn wired_zero_falls_back_to_weights_times_one_and_a_half() {
    let _lock = ENV_LOCK.lock().unwrap();
    clear_headroom_env();
    let cap = compute_cache_limit(10 * GB, 0, 0);
    // 10 * 3 / 2 = 15 GB
    approx_eq_gb(cap, 15.0);
}

#[test]
fn paged_pool_bytes_debit_the_same_wired_budget() {
    let _lock = ENV_LOCK.lock().unwrap();
    clear_headroom_env();
    // Choose weights = 78 GB on 96 GB wired so budget headroom (3.6 GB) sits
    // below the 4.0 GB Metal steady-state ceiling and pool debits are directly
    // observable on both Metal and CUDA.
    let without_pool = compute_cache_limit(78 * GB, 0, 96 * GB);
    let with_pool = compute_cache_limit(78 * GB, 2 * GB, 96 * GB);
    assert_eq!(without_pool.saturating_sub(with_pool), 2 * GB);
    approx_eq_gb(without_pool, 3.6);
    approx_eq_gb(with_pool, 1.6);
}

#[test]
fn registered_pool_bytes_tracks_live_guards() {
    let _lock = POOL_LOCK.lock().unwrap();
    let before = coordinator().registered_pool_bytes();
    let _g1 = coordinator().register_pool(3 * GB);
    let _g2 = coordinator().register_pool(5 * GB);
    assert_eq!(
        coordinator().registered_pool_bytes().saturating_sub(before),
        8 * GB + 2 * mlx_paged_attn::RESTORE_STAGING_BYTES
    );
}

#[test]
fn try_register_pool_if_total_eq_rejects_stale_snapshot() {
    let _lock = POOL_LOCK.lock().unwrap();
    let before = coordinator().registered_pool_bytes();
    let _occupant = coordinator().register_pool(GB);
    assert!(
        coordinator()
            .try_register_pool_if_total_eq(before, GB)
            .is_none(),
        "stale sibling snapshot must not insert a second pool"
    );
    let current = coordinator().registered_pool_bytes();
    let accepted = coordinator().try_register_pool_if_total_eq(current, 2 * GB);
    assert!(accepted.is_some(), "matching snapshot must reserve");
    assert_eq!(
        coordinator()
            .registered_pool_bytes()
            .saturating_sub(current),
        2 * GB + mlx_paged_attn::RESTORE_STAGING_BYTES
    );
}

#[test]
fn update_pool_replaces_a_live_entry_and_drops_unknown_ids() {
    let _lock = POOL_LOCK.lock().unwrap();
    let before = coordinator().registered_pool_bytes();
    let guard = coordinator().register_pool(GB);
    assert_eq!(
        coordinator().registered_pool_bytes().saturating_sub(before),
        GB + mlx_paged_attn::RESTORE_STAGING_BYTES,
        "register_pool must debit the initial pool"
    );
    coordinator().update_pool(guard.id(), 3 * GB);
    assert_eq!(
        coordinator().registered_pool_bytes().saturating_sub(before),
        3 * GB + mlx_paged_attn::RESTORE_STAGING_BYTES,
        "update_pool must replace the entry with the grown total"
    );
    // An id nobody owns (e.g. a guard that raced a model teardown) is
    // silently ignored — the coordinator never resurrects dropped pools.
    coordinator().update_pool(guard.id() + 1, GB);
    assert_eq!(
        coordinator().registered_pool_bytes().saturating_sub(before),
        3 * GB + mlx_paged_attn::RESTORE_STAGING_BYTES,
        "an unknown id must not add a new entry"
    );
    // Idempotent no-op: a repeated equal byte total must not change the
    // registry (and skips the recompute entirely).
    coordinator().update_pool(guard.id(), 3 * GB);
    assert_eq!(
        coordinator().registered_pool_bytes().saturating_sub(before),
        3 * GB + mlx_paged_attn::RESTORE_STAGING_BYTES,
        "an unchanged byte total must be a no-op"
    );
    drop(guard);
    assert_eq!(
        coordinator().registered_pool_bytes(),
        before,
        "dropping the guard must unregister the updated entry"
    );
}

#[test]
fn host_pool_guard_tracks_exact_bytes_without_restore_staging() {
    let local = std::sync::Arc::new(CacheLimitCoordinator::new_for_test());
    assert_eq!(local.registered_pool_bytes(), 0);
    let guard = local.register_host_pool_local(64 << 20);
    assert_eq!(
        local.registered_pool_bytes(),
        64 << 20,
        "register_host_pool_local must charge exact bytes without RESTORE_STAGING_BYTES"
    );
    guard.update(96 << 20);
    assert_eq!(local.registered_pool_bytes(), 96 << 20);
    guard.update(96 << 20);
    assert_eq!(local.registered_pool_bytes(), 96 << 20);
    guard.update(16 << 20);
    assert_eq!(local.registered_pool_bytes(), 16 << 20);
    drop(guard);
    assert_eq!(
        local.registered_pool_bytes(),
        0,
        "dropping HostPoolCacheLimitGuard must unregister its host pool bytes"
    );

    let _lock = POOL_LOCK.lock().unwrap();
    let before = coordinator().registered_pool_bytes();
    let global_guard = coordinator().register_host_pool(32 << 20);
    assert_eq!(
        coordinator().registered_pool_bytes().saturating_sub(before),
        32 << 20,
        "global register_host_pool must also charge exact bytes without RESTORE_STAGING_BYTES"
    );
    global_guard.update(48 << 20);
    assert_eq!(
        coordinator().registered_pool_bytes().saturating_sub(before),
        48 << 20
    );
    drop(global_guard);
    assert_eq!(coordinator().registered_pool_bytes(), before);
}

#[test]
fn registered_pool_bytes_excluding_omits_matching_id() {
    let local = std::sync::Arc::new(CacheLimitCoordinator::new_for_test());
    assert_eq!(local.registered_pool_bytes_excluding(None), 0);
    assert_eq!(local.registered_pool_bytes_excluding(Some(42)), 0);

    let a = local.register_host_pool_local(64 << 20);
    let b = local.register_host_pool_local(128 << 20);
    assert_eq!(local.registered_pool_bytes_excluding(None), 192 << 20);
    assert_eq!(
        local.registered_pool_bytes_excluding(Some(a.id())),
        128 << 20
    );
    assert_eq!(
        local.registered_pool_bytes_excluding(Some(b.id())),
        64 << 20
    );
    assert_eq!(
        local.registered_pool_bytes_excluding(Some(a.id() + b.id() + 999)),
        192 << 20
    );

    drop(a);
    assert_eq!(local.registered_pool_bytes_excluding(None), 128 << 20);
    assert_eq!(local.registered_pool_bytes_excluding(Some(b.id())), 0);
    drop(b);
    assert_eq!(local.registered_pool_bytes_excluding(None), 0);

    let _lock = POOL_LOCK.lock().unwrap();
    let before = coordinator().registered_pool_bytes();
    let own = coordinator().register_pool(256 << 20);
    let sibling = coordinator().register_pool(512 << 20);
    let own_total = (256 << 20) + mlx_paged_attn::RESTORE_STAGING_BYTES;
    let sibling_total = (512 << 20) + mlx_paged_attn::RESTORE_STAGING_BYTES;
    assert_eq!(
        coordinator()
            .registered_pool_bytes_excluding(Some(own.id()))
            .saturating_sub(before),
        sibling_total
    );
    assert_eq!(
        coordinator()
            .registered_pool_bytes_excluding(Some(sibling.id()))
            .saturating_sub(before),
        own_total
    );
    assert_eq!(
        coordinator()
            .registered_pool_bytes_excluding(None)
            .saturating_sub(before),
        own_total + sibling_total
    );
    drop(sibling);
    drop(own);
    assert_eq!(coordinator().registered_pool_bytes(), before);
}

// ── env override: MLX_GPU_HEADROOM_GB ─────────────────────────

#[test]
fn headroom_env_overrides_default() {
    let _lock = ENV_LOCK.lock().unwrap();
    let _env = EnvGuard::set(GPU_HEADROOM_ENV, "11");
    // overhead (96/20=4.8) = 4.8 GB, headroom forced to 11 GB
    // cap = 96 - 78 - 4.8 - 11 = 2.2 GB (< 4 GB Metal steady cap)
    let cap = compute_cache_limit(78 * GB, 0, 96 * GB);
    approx_eq_gb(cap, 2.2);
}

#[test]
fn headroom_env_zero_is_honoured() {
    let _lock = ENV_LOCK.lock().unwrap();
    let _env = EnvGuard::set(GPU_HEADROOM_ENV, "0");
    // overhead = 4.8 GB, headroom forced to 0
    // With 88 GB weights: default 9.6 GB headroom would hit 1 GB floor;
    // headroom=0 yields 96 - 88 - 4.8 = 3.2 GB (< 4 GB Metal steady cap).
    let cap = compute_cache_limit(88 * GB, 0, 96 * GB);
    approx_eq_gb(cap, 3.2);
}

#[test]
fn headroom_env_invalid_falls_back_to_default() {
    let _lock = ENV_LOCK.lock().unwrap();
    let _env = EnvGuard::set(GPU_HEADROOM_ENV, "not-a-number");
    // Invalid → default 10% (9.6 GB) applies → 96 - 78 - 4.8 - 9.6 = 3.6 GB.
    let cap = compute_cache_limit(78 * GB, 0, 96 * GB);
    approx_eq_gb(cap, 3.6);
}

#[test]
fn headroom_env_negative_is_ignored() {
    let _lock = ENV_LOCK.lock().unwrap();
    let _env = EnvGuard::set(GPU_HEADROOM_ENV, "-5");
    // Negative → rejected → default 10% (9.6 GB) applies → 3.6 GB.
    let cap = compute_cache_limit(78 * GB, 0, 96 * GB);
    approx_eq_gb(cap, 3.6);
}

// ── decode-time ceiling policy ────────────────────────────────

#[test]
fn decode_cache_limit_is_twice_the_transient_above_the_floor() {
    // 100 MiB transient → 200 MiB (previous cycle's buffers stay
    // resident while the current cycle allocates).
    assert_eq!(decode_cache_limit(100u64 << 20), 200u64 << 20);
    assert_eq!(decode_cache_limit(300u64 << 20), 600u64 << 20);
}

#[test]
fn decode_cache_limit_floors_small_transients() {
    // 46 MiB (Qwen3.8-27B short-prompt estimate) × 2 = 92 MiB < floor.
    assert_eq!(decode_cache_limit(46u64 << 20), DECODE_CACHE_LIMIT_FLOOR);
    assert_eq!(decode_cache_limit(0), DECODE_CACHE_LIMIT_FLOOR);
    // Exactly at the knee: 64 MiB × 2 == floor; one byte more lifts it.
    assert_eq!(decode_cache_limit(64u64 << 20), DECODE_CACHE_LIMIT_FLOOR);
    assert_eq!(
        decode_cache_limit((64u64 << 20) + 1),
        DECODE_CACHE_LIMIT_FLOOR + 2
    );
}

#[test]
fn decode_cache_limit_never_overflows() {
    assert_eq!(decode_cache_limit(u64::MAX), u64::MAX);
    assert_eq!(decode_cache_limit(u64::MAX / 2 + 1), u64::MAX);
}

#[test]
fn decode_limit_guards_compose_by_min_and_lift_on_drop() {
    let _lock = POOL_LOCK.lock().unwrap();
    let coord = coordinator();
    assert_eq!(coord.active_decode_limit(), None);
    let a = coord.push_decode_limit(256 << 20);
    assert_eq!(coord.active_decode_limit(), Some(256 << 20));
    let b = coord.push_decode_limit(128 << 20);
    assert_eq!(coord.active_decode_limit(), Some(128 << 20));
    drop(b);
    assert_eq!(coord.active_decode_limit(), Some(256 << 20));
    drop(a);
    assert_eq!(coord.active_decode_limit(), None);
}

#[test]
fn decode_limit_of_zero_is_ignored() {
    let _lock = POOL_LOCK.lock().unwrap();
    let coord = coordinator();
    let guard = coord.push_decode_limit(0);
    assert_eq!(coord.active_decode_limit(), None);
    drop(guard);
    assert_eq!(coord.active_decode_limit(), None);
}

// ── overhead / headroom helper sanity ─────────────────────────

#[test]
fn overhead_floor_applies_on_small_systems() {
    let _lock = ENV_LOCK.lock().unwrap();
    clear_headroom_env();
    // 16 / 20 = 0.8 GB → clamped up to 4 GB floor.
    assert_eq!(estimate_metal_overhead(16 * GB), 4 * GB);
}

#[test]
fn overhead_scales_on_big_systems() {
    let _lock = ENV_LOCK.lock().unwrap();
    clear_headroom_env();
    // 192 / 20 = 9.6 GB > 4 GB floor.
    assert_eq!(estimate_metal_overhead(192 * GB), 192 * GB / 20);
}

#[test]
fn headroom_floor_applies_on_small_systems() {
    let _lock = ENV_LOCK.lock().unwrap();
    clear_headroom_env();
    // 16 / 10 = 1.6 GB → clamped up to 4 GB floor.
    assert_eq!(estimate_user_headroom(16 * GB), 4 * GB);
}

#[test]
fn headroom_scales_on_big_systems() {
    let _lock = ENV_LOCK.lock().unwrap();
    clear_headroom_env();
    // 192 / 10 = 19.2 GB > 4 GB floor.
    assert_eq!(estimate_user_headroom(192 * GB), 192 * GB / 10);
}

// ── log level separation ──────────────────────────────────────

#[derive(Clone, Default)]
struct LogRecorder(std::sync::Arc<Mutex<Vec<(tracing::Level, String)>>>);

struct MessageVisitor(String);

impl tracing::field::Visit for MessageVisitor {
    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        if field.name() == "message" {
            self.0 = value.to_string();
        }
    }

    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            self.0 = format!("{value:?}");
        }
    }
}

impl<S: tracing::Subscriber> tracing_subscriber::layer::Layer<S> for LogRecorder {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        if event.metadata().target() != "mlx_core::cache_limit" {
            return;
        }
        let mut visitor = MessageVisitor(String::new());
        event.record(&mut visitor);
        self.0
            .lock()
            .unwrap()
            .push((*event.metadata().level(), visitor.0));
    }
}

fn capture_cache_limit_logs<R>(f: impl FnOnce() -> R) -> (R, Vec<(tracing::Level, String)>) {
    use tracing_subscriber::prelude::*;

    let recorder = LogRecorder::default();
    let out =
        tracing::subscriber::with_default(tracing_subscriber::registry().with(recorder.clone()), f);
    let events = std::mem::take(&mut *recorder.0.lock().unwrap());
    (out, events)
}

fn cap_set_levels(events: &[(tracing::Level, String)]) -> Vec<tracing::Level> {
    events
        .iter()
        .filter(|(_, msg)| msg.contains("cache pool cap set to"))
        .map(|(level, _)| *level)
        .collect()
}

#[test]
fn apply_limit_log_levels_separate_lifecycle_from_high_frequency_updates() {
    let coord = std::sync::Arc::new(CacheLimitCoordinator::new_for_log_test());

    // Seed model1 at 57 GiB on the 64 GiB wired / 4 GiB overhead test budget
    // so headroom starts at 3 GiB (< 4 GiB Metal steady cap) and every
    // subsequent 16 MiB mutation changes the applied cap.
    let (model1, events) = capture_cache_limit_logs(|| coord.register(57 * GIB));
    let model1_id = model1.id();
    std::mem::forget(model1);
    assert_eq!(cap_set_levels(&events), vec![tracing::Level::INFO]);

    let (model2, events) = capture_cache_limit_logs(|| coord.register(16 << 20));
    let model2_id = model2.id();
    std::mem::forget(model2);
    assert_eq!(cap_set_levels(&events), vec![tracing::Level::INFO]);

    let (paged_pool, events) = capture_cache_limit_logs(|| coord.register_pool(16 << 20));
    let paged_pool_id = paged_pool.id();
    std::mem::forget(paged_pool);
    assert_eq!(cap_set_levels(&events), vec![tracing::Level::INFO]);

    let ((), events) = capture_cache_limit_logs(|| coord.update_pool(paged_pool_id, 32 << 20));
    assert_eq!(cap_set_levels(&events), vec![tracing::Level::INFO]);

    let current_total = coord.registered_pool_bytes();
    let (cas_pool, events) =
        capture_cache_limit_logs(|| coord.try_register_pool_if_total_eq(current_total, 16 << 20));
    let cas_pool = cas_pool.expect("matching snapshot must reserve");
    let cas_pool_id = cas_pool.id();
    std::mem::forget(cas_pool);
    assert_eq!(cap_set_levels(&events), vec![tracing::Level::INFO]);

    let (host_pool, events) = capture_cache_limit_logs(|| coord.register_host_pool_local(16 << 20));
    assert_eq!(cap_set_levels(&events), vec![tracing::Level::INFO]);

    // High-frequency per-state / per-turn mutations must emit at DEBUG,
    // never at INFO.
    let ((), events) = capture_cache_limit_logs(|| host_pool.update(32 << 20));
    assert_eq!(cap_set_levels(&events), vec![tracing::Level::DEBUG]);
    assert!(
        events
            .iter()
            .all(|(level, _)| *level != tracing::Level::INFO),
        "update_host_pool must not emit INFO logs: {events:?}"
    );

    let (decode_guard, events) =
        capture_cache_limit_logs(|| coord.push_decode_limit(DECODE_CACHE_LIMIT_FLOOR));
    let decode_id = decode_guard.id();
    std::mem::forget(decode_guard);
    assert_eq!(cap_set_levels(&events), vec![tracing::Level::DEBUG]);
    assert!(
        events
            .iter()
            .all(|(level, _)| *level != tracing::Level::INFO),
        "push_decode_limit must not emit INFO logs: {events:?}"
    );

    let ((), events) = capture_cache_limit_logs(|| coord.pop_decode_limit(decode_id));
    assert_eq!(cap_set_levels(&events), vec![tracing::Level::DEBUG]);
    assert!(
        events
            .iter()
            .all(|(level, _)| *level != tracing::Level::INFO),
        "pop_decode_limit must not emit INFO logs: {events:?}"
    );

    // Structural teardown transitions still emit at INFO.
    let ((), events) = capture_cache_limit_logs(|| drop(host_pool));
    assert_eq!(cap_set_levels(&events), vec![tracing::Level::INFO]);

    let ((), events) = capture_cache_limit_logs(|| coord.unregister_pool(cas_pool_id));
    assert_eq!(cap_set_levels(&events), vec![tracing::Level::INFO]);

    let ((), events) = capture_cache_limit_logs(|| coord.unregister_pool(paged_pool_id));
    assert_eq!(cap_set_levels(&events), vec![tracing::Level::INFO]);

    let ((), events) = capture_cache_limit_logs(|| coord.unregister(model2_id));
    assert_eq!(cap_set_levels(&events), vec![tracing::Level::INFO]);

    coord.unregister(model1_id);

    // Failures always emit WARN regardless of ApplyLogLevel.
    for log_level in [ApplyLogLevel::Debug, ApplyLogLevel::Info] {
        let (applied, events) = capture_cache_limit_logs(|| {
            apply_limit_with(128 << 20, "test error", log_level, |_| {
                Err(SetCacheLimitError)
            })
        });
        assert_eq!(applied, None);
        assert_eq!(
            events.iter().map(|(level, _)| *level).collect::<Vec<_>>(),
            vec![tracing::Level::WARN],
        );
        assert!(
            events[0].1.contains("FAILED"),
            "expected failure message in warn log: {events:?}"
        );
    }
}

#[test]
fn failed_apply_promotes_next_debug_recovery_to_info() {
    const TEST_POLICY: Option<PolicyOverride> = Some(PolicyOverride {
        wired: 64 * GIB,
        headroom: 0,
    });

    let coord = CacheLimitCoordinator::new_for_log_test();
    let mut state = coord.state_for_test().lock().unwrap();
    state.profiles.insert(
        1,
        ModelCacheProfile {
            weight_bytes: 16 << 20,
            cache_limit: None,
        },
    );

    // 1. Failed apply on a Debug path emits WARN and records recovery pending.
    let ((), events) = capture_cache_limit_logs(|| {
        recompute_locked_with(&mut state, ApplyLogLevel::Debug, TEST_POLICY, |_| {
            Err(SetCacheLimitError)
        });
    });
    assert_eq!(
        events.iter().map(|(level, _)| *level).collect::<Vec<_>>(),
        vec![tracing::Level::WARN],
    );
    assert!(state.limit.last_apply_failed);

    // 2. Next successful Debug apply promotes to INFO so recovery is visible.
    let ((), events) = capture_cache_limit_logs(|| {
        recompute_locked_with(&mut state, ApplyLogLevel::Debug, TEST_POLICY, |_| Ok(0.0));
    });
    assert_eq!(cap_set_levels(&events), vec![tracing::Level::INFO]);
    assert!(!state.limit.last_apply_failed);

    // 3. Subsequent routine Debug apply returns to DEBUG.
    state.decode_limits.insert(2, DECODE_CACHE_LIMIT_FLOOR);
    let ((), events) = capture_cache_limit_logs(|| {
        recompute_locked_with(&mut state, ApplyLogLevel::Debug, TEST_POLICY, |_| {
            Ok((59 * GIB) as f64)
        });
    });
    assert_eq!(cap_set_levels(&events), vec![tracing::Level::DEBUG]);
    assert!(
        events
            .iter()
            .all(|(level, _)| *level != tracing::Level::INFO),
        "routine post-recovery Debug apply must not emit INFO: {events:?}"
    );
}

/// Regression test (Round 6 Finding 2): read-only live pool-byte queries
/// (`registered_pool_bytes`, `registered_pool_bytes_excluding`) must NOT
/// overwrite `entry.bytes`, or a subsequent `update_pool` after a resize sees
/// `entry.bytes == new_bytes` and swallows both the MLX cache-limit recompute
/// and the governor notification.
#[test]
fn live_pool_query_before_update_pool_does_not_swallow_recompute_or_governor_notify() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    let coord = CacheLimitCoordinator::new_for_log_test();
    // Seed model weights at 55.5 GiB on the 64 GiB wired / 4 GiB overhead test
    // budget so headroom stays strictly inside `(1 GiB floor, 4 GiB Metal steady cap)`
    // across the 1 GiB <-> 3 GiB pool transitions on both Metal and CUDA/CPU.
    let model = coord.register(55 * GIB + (512 << 20));
    let model_id = model.id();
    std::mem::forget(model);

    let live_bytes = Arc::new(AtomicU64::new(GIB));
    let pool = coord.register_pool(GIB);
    let pool_id = pool.id();
    std::mem::forget(pool);
    {
        let reader_bytes = Arc::clone(&live_bytes);
        coord.set_pool_live_reader(
            pool_id,
            Some(Arc::new(move || Some(reader_bytes.load(Ordering::Acquire)))),
        );
    }

    let staging = mlx_paged_attn::RESTORE_STAGING_BYTES;
    assert_eq!(coord.registered_pool_bytes(), GIB + staging);
    let cap_before = coord.active_cap_bytes().expect("cap must be applied");
    let gov_before = coord.governor_notification_count_for_test();

    // 1. Advance live reader to 3 GiB (simulating pool grow before notifier runs).
    live_bytes.store(3 * GIB, Ordering::Release);

    // 2. Another model queries live pool totals before `update_pool` fires.
    assert_eq!(coord.registered_pool_bytes(), 3 * GIB + staging);
    assert_eq!(
        coord.registered_pool_bytes_excluding(None),
        3 * GIB + staging
    );
    assert_eq!(
        coord.active_cap_bytes(),
        Some(cap_before),
        "read-only pool query must not mutate applied cap"
    );
    assert_eq!(
        coord.governor_notification_count_for_test(),
        gov_before,
        "read-only pool query must not fire governor notification"
    );

    // 3. Grow notifier now calls `update_pool(pool_id, 3 GiB)`: MUST refresh
    //    BOTH the MLX cache limit AND the governor notification!
    let ((), events) = capture_cache_limit_logs(|| coord.update_pool(pool_id, 3 * GIB));
    assert_eq!(cap_set_levels(&events), vec![tracing::Level::INFO]);
    assert_eq!(
        coord.active_cap_bytes(),
        Some(cap_before - (2 * GIB) as usize),
        "MLX cache limit must drop by the 2 GiB pool growth"
    );
    assert_eq!(
        coord.governor_notification_count_for_test(),
        gov_before + 1,
        "governor notification must NOT be swallowed after read-only query"
    );

    // 4. Delayed shrink (e.g. surviving VMM view drop): live query drops
    //    immediately and subsequent `update_pool` still refreshes cap + governor.
    live_bytes.store(GIB, Ordering::Release);
    assert_eq!(coord.registered_pool_bytes(), GIB + staging);
    let ((), events) = capture_cache_limit_logs(|| coord.update_pool(pool_id, GIB));
    assert_eq!(cap_set_levels(&events), vec![tracing::Level::INFO]);
    assert_eq!(coord.active_cap_bytes(), Some(cap_before));
    assert_eq!(coord.governor_notification_count_for_test(), gov_before + 2);

    coord.unregister_pool(pool_id);
    coord.unregister(model_id);
}

/// Regression test (Round 9): a single `recompute_locked_with` must read each
/// live pool reader at most ONCE so `last_recomputed_pools_sum` can never
/// diverge from the pool sum used to compute the cap. If a reader returned
/// `[high, low]` across two reads in the same recompute, `last_recomputed_pools_sum`
/// would record `high` while the applied cap loosened to `low`, causing a later
/// regrow back to `high` via `update_pool` to look unchanged and leave the
/// looser cap stuck.
#[test]
fn recompute_reads_live_pool_once_and_recovers_after_dip_and_regrow() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    const TEST_POLICY: Option<PolicyOverride> = Some(PolicyOverride {
        wired: 64 * GIB,
        headroom: 0,
    });
    const HIGH: u64 = 3 * GIB;
    const LOW: u64 = GIB;

    let coord = CacheLimitCoordinator::new_for_log_test();
    // Seed model weights at 55.5 GiB on the 64 GiB wired / 4 GiB overhead test
    // budget so `cap_at_high` (~1.44..1.5 GiB) and `cap_at_low` (~3.44..3.5 GiB)
    // both sit strictly inside `(1 GiB floor, 4 GiB Metal steady cap)` on both
    // Metal and CUDA/CPU.
    let model = coord.register(55 * GIB + (512 << 20));
    let model_id = model.id();
    std::mem::forget(model);

    let pool = coord.register_pool(HIGH);
    let pool_id = pool.id();
    std::mem::forget(pool);

    let cap_at_high = coord.active_cap_bytes().expect("cap at high must be set");
    let cap_at_low = cap_at_high + (HIGH - LOW) as usize;

    // Scripted reader: call 0 (from `set_pool_live_reader`) -> HIGH,
    // call 1 (recompute #1) -> HIGH, call 2 (recompute #2) -> LOW,
    // any subsequent call -> `live_after_script` (initially HIGH).
    let read_count = Arc::new(AtomicUsize::new(0));
    let live_after_script = Arc::new(AtomicU64::new(HIGH));
    {
        let reads = Arc::clone(&read_count);
        let fallback = Arc::clone(&live_after_script);
        coord.set_pool_live_reader(
            pool_id,
            Some(Arc::new(move || {
                let idx = reads.fetch_add(1, Ordering::AcqRel);
                Some(match idx {
                    0 | 1 => HIGH,
                    2 => LOW,
                    _ => fallback.load(Ordering::Acquire),
                })
            })),
        );
    }
    assert_eq!(
        read_count.load(Ordering::Acquire),
        1,
        "set_pool_live_reader probes the reader once"
    );

    // 1. A single `recompute_locked_with` must read the live reader ONCE
    //    (consuming index 1 = HIGH, NOT also consuming index 2 = LOW).
    {
        let mut state = coord.state_for_test().lock().unwrap();
        recompute_locked_with(&mut state, ApplyLogLevel::Info, TEST_POLICY, |_| Ok(0.0));
        assert_eq!(
            read_count.load(Ordering::Acquire),
            2,
            "single recompute_locked_with must read each live pool reader exactly once"
        );
        assert_eq!(
            state.limit.last_applied,
            Some(cap_at_high),
            "recompute must keep the cap matching the single HIGH snapshot"
        );
    }

    // 2. Next recompute observes the dip to LOW (index 2 = LOW) and records
    //    `last_recomputed_pools_sum` matching the looser cap.
    {
        let mut state = coord.state_for_test().lock().unwrap();
        recompute_locked_with(&mut state, ApplyLogLevel::Info, TEST_POLICY, |_| {
            Ok(cap_at_high as f64)
        });
        assert_eq!(
            read_count.load(Ordering::Acquire),
            3,
            "second recompute_locked_with must also read the live reader exactly once"
        );
        assert_eq!(
            state.limit.last_applied,
            Some(cap_at_low),
            "cap must loosen to LOW after observing the dip"
        );
    }

    // 3. Pool regrows back to HIGH (matching the stored `entry.bytes = HIGH`)
    //    and calls `update_pool(pool_id, HIGH)`. Because `last_recomputed_pools_sum`
    //    faithfully recorded LOW, `update_pool` detects the stale cap and tightens
    //    it back to `cap_at_high`.
    live_after_script.store(HIGH, Ordering::Release);
    let ((), events) = capture_cache_limit_logs(|| coord.update_pool(pool_id, HIGH));
    assert_eq!(cap_set_levels(&events), vec![tracing::Level::INFO]);
    assert_eq!(
        coord.active_cap_bytes(),
        Some(cap_at_high),
        "regrow back to HIGH via update_pool must recompute cap to tighter HIGH value"
    );

    coord.unregister_pool(pool_id);
    coord.unregister(model_id);
}

#[test]
fn memory_stats_exposes_live_kv_pool_bytes() {
    let stats = memory_stats();
    assert!(stats.kv_pool.is_finite() && stats.kv_pool >= 0.0);

    let cfg = mlx_paged_attn::PagedAttentionConfig {
        block_size: 16,
        gpu_memory_mb: 256,
        head_size: 64,
        num_kv_heads: 2,
        num_layers: 2,
        max_seq_len: Some(128),
        max_batch_size: Some(2),
    };
    let pool = match mlx_paged_attn::LayerKVPool::new(
        cfg,
        4,
        8,
        mlx_paged_attn::metal::MetalDtype::Float16,
    ) {
        Ok(p) => p,
        Err(e) if e.contains("No Metal device") || e.contains("CUDA is unavailable") => return,
        Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
    };

    // Other tests in `core_runtime` may hold pools concurrently, so assert the
    // lower bound guaranteed by our live pool.
    let expected_min = pool.resident_bytes() as f64;
    assert!(expected_min > 0.0);
    assert!(
        memory_stats().kv_pool >= expected_min,
        "memory_stats().kv_pool ({}) must include live LayerKVPool resident bytes ({expected_min})",
        memory_stats().kv_pool
    );
    drop(pool);
}
