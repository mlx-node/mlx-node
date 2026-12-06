use mlx_core::models::qwen4_exp::memory::*;

fn compact_35b_config() -> mlx_core::models::qwen4_exp::config::Config {
    let mut c = flash_next_config();
    c.hidden_size = 2048;
    c.num_hidden_layers = 40;
    c.num_attention_heads = 16;
    c.num_experts = 256;
    c.num_experts_per_tok = 8;
    c.moe_intermediate_size = 512;
    c.shared_expert_intermediate_size = 512;
    c.linear_num_value_heads = 32;
    c.ple_embed_dim = 2048;
    c
}

#[test]
fn preferred_prefill_chunk_policy_and_env_bounds() {
    let flash = flash_next_config();
    let compact = compact_35b_config();

    // Flash-Next (48L / 2560H / 512E) stays at default 1024 on Metal.
    assert_eq!(
        preferred_prefill_chunk_with(&flash, 1024, None, true, Some(128 << 30), Some(64 << 30)),
        1024
    );
    // 35B (L<=48, H<=2048, E<=256) upgrades to 4096 on >=64 GiB Metal hosts.
    assert_eq!(
        preferred_prefill_chunk_with(&compact, 1024, None, true, Some(64 << 30), Some(48 << 30)),
        4096
    );
    // Smaller Macs (<64 GiB physical RAM) stay at 2048 when memory allows.
    assert_eq!(
        preferred_prefill_chunk_with(&compact, 1024, None, true, Some(32 << 30), Some(20 << 30)),
        2048
    );
    // Tight host memory keeps default 1024.
    assert_eq!(
        preferred_prefill_chunk_with(&compact, 1024, None, true, Some(64 << 30), Some(2 << 30)),
        1024
    );
    // Non-Metal keeps default 1024.
    assert_eq!(
        preferred_prefill_chunk_with(&compact, 1024, None, false, Some(128 << 30), Some(64 << 30)),
        1024
    );
    // Explicit env override clamps to 256..=4096 (32-aligned) for any geometry.
    assert_eq!(
        preferred_prefill_chunk_with(
            &flash,
            1024,
            Some(4096),
            true,
            Some(32 << 30),
            Some(2 << 30)
        ),
        4096
    );
    assert_eq!(
        preferred_prefill_chunk_with(
            &flash,
            1024,
            Some(8192),
            true,
            Some(128 << 30),
            Some(64 << 30)
        ),
        4096
    );
    assert_eq!(
        preferred_prefill_chunk_with(
            &compact,
            1024,
            Some(64),
            true,
            Some(128 << 30),
            Some(64 << 30)
        ),
        256
    );
    assert_eq!(
        preferred_prefill_chunk_with(&compact, 1024, Some(2048), false, None, None),
        2048
    );
}
