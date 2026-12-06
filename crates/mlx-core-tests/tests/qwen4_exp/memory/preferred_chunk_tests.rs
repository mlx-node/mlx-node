use crate::support::compact_35b_config;
use mlx_core::models::qwen4_exp::memory::*;

#[test]
fn preferred_prefill_chunk_policy_and_env_bounds() {
    let flash = flash_next_config();
    let compact = compact_35b_config();
    // (config, env, metal, physical GiB, available GiB, want, why)
    let cases = [
        // Flash-Next (48L / 2560H / 512E) stays at default 1024 on Metal.
        (&flash, None, true, Some(128), Some(64), 1024, "flash"),
        // 35B (L<=48, H<=2048, E<=256) upgrades to 4096 on >=64 GiB Metal hosts.
        (&compact, None, true, Some(64), Some(48), 4096, "35b 64G"),
        // Smaller Macs (<64 GiB physical RAM) stay at default 1024 to save
        // ~386 MiB of prefill scratch + DFlash2 draft taps.
        (&compact, None, true, Some(32), Some(20), 1024, "35b 32G"),
        (&compact, None, true, Some(36), None, 1024, "35b 36G ignore"),
        // On >=64 GiB macOS Metal (available_bytes = None, ignoring other apps),
        // compact 35B upgrades to 4096.
        (&compact, None, true, Some(64), None, 4096, "35b 64G ignore"),
        // Tight host memory keeps default 1024.
        (&compact, None, true, Some(64), Some(2), 1024, "35b tight"),
        // Non-Metal keeps default 1024.
        (&compact, None, false, Some(128), Some(64), 1024, "35b cpu"),
        // Explicit env override clamps to 256..=4096 (32-aligned) for any geometry.
        (&flash, Some(4096), true, Some(32), Some(2), 4096, "env"),
        (&flash, Some(8192), true, Some(128), Some(64), 4096, "env"),
        (&compact, Some(64), true, Some(128), Some(64), 256, "env"),
        (&compact, Some(2048), false, None, None, 2048, "env"),
    ];
    for (c, env, metal, physical, available, want, why) in cases {
        let gib = |g: Option<u64>| g.map(|g| g << 30);
        assert_eq!(
            preferred_prefill_chunk_with(c, 1024, env, metal, gib(physical), gib(available)),
            want,
            "{why} {env:?}"
        );
    }
}
