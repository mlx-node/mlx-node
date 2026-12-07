pub(crate) use mlx_core::models::qwen3_5::mtp::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::mtp_drafter::DrafterBodyVariant;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quant_dispatch::{
    QslBuildSpec, QslFp8Policy, QslSym8Policy, effective_plq_for,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quantized_linear::{
    LinearProj, MLPVariant, PerLayerMode, PerLayerQuant, QuantizedLinear, QuantizedSwitchLinear,
    is_quantized_checkpoint, release_tiled_kquant_sources, try_build_affine_quantized_linear_tiled,
    try_build_kquant_quantized_linear_tiled, try_build_mxfp4_quantized_linear,
    try_build_mxfp8_quantized_linear, try_build_nvfp4_quantized_linear,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::config::{Qwen3_5Config, Qwen35MoeParams};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::decoder_layer::{AttentionType, DecoderLayer, MLPType};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::layer_cache::Qwen3_5LayerCache;
#[allow(unused_imports)]
pub(crate) use mlx_core::moe::SwitchGLU;
#[allow(unused_imports)]
pub(crate) use mlx_core::nn::{Linear, RMSNorm};
#[allow(unused_imports)]
pub(crate) use std::collections::HashMap;

#[path = "mtp_moe_tests.rs"]
mod mtp_moe_tests;

mod tests {
    //! Unit tests for the Qwen3.5 dense MTP module.
    //!
    //! Tests that allocate MLX arrays require Metal. We skip when the
    //! tiny config fails to construct — same pattern as
    //! `paged_construction_tests::paged_inner_or_skip`.

    use super::*;
    use mlx_core::array::DType;
    use mlx_core::models::qwen3_5::config::Qwen3_5Config;

    fn tiny_mtp_cfg() -> Qwen3_5Config {
        // hidden_size and head_dim chosen to keep the test cheap while
        // staying compatible with Qwen3.5 attention constraints
        // (head_dim divisible by 2 for RoPE). full_attention_interval=4
        // makes layer 3 a full-attention layer; n_mtp_layers=1.
        Qwen3_5Config {
            rope_scaling: None,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            vocab_size: 1024,
            hidden_size: 64,
            num_layers: 4,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 128,
            rms_norm_eps: 1e-6,
            head_dim: 16,
            tie_word_embeddings: true,
            attention_bias: false,
            max_position_embeddings: 1024,
            pad_token_id: 0,
            eos_token_id: 0,
            bos_token_id: 0,
            linear_num_value_heads: 4,
            linear_num_key_heads: 2,
            linear_key_head_dim: 16,
            linear_value_head_dim: 16,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 4,
            partial_rotary_factor: 0.25,
            rope_theta: 100_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 1,
        }
    }

    fn build_mtp_or_skip(test_name: &str) -> Option<(Qwen3_5MTPModule, Qwen3_5Config)> {
        let cfg = tiny_mtp_cfg();
        match Qwen3_5MTPModule::new(&cfg) {
            Ok(m) => Some((m, cfg)),
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {test_name} (MLX/Metal unavailable): {msg}");
                    None
                } else {
                    panic!("unexpected Qwen3_5MTPModule::new failure in {test_name}: {msg}");
                }
            }
        }
    }

    #[test]
    fn ctor_constructs_one_layer_mtp() {
        let Some((mtp, _cfg)) = build_mtp_or_skip("ctor_constructs_one_layer_mtp") else {
            return;
        };
        assert_eq!(mtp.num_layers(), 1);
        // Layer must be full-attention (enforced by Qwen3_5MTPModule::new).
        assert!(
            matches!(mtp.layers[0].attn, AttentionType::Full(_)),
            "MTP DecoderLayer must be full-attention; got Linear"
        );
    }

    #[test]
    fn ctor_rejects_zero_mtp_layers() {
        let mut cfg = tiny_mtp_cfg();
        cfg.n_mtp_layers = 0;
        match Qwen3_5MTPModule::new(&cfg) {
            Ok(_) => panic!("n_mtp_layers=0 must fail"),
            Err(err) => {
                let msg = err.reason.to_string();
                assert!(
                    msg.contains("n_mtp_layers"),
                    "error must mention n_mtp_layers; got: {msg}"
                );
            }
        }
    }

    #[test]
    fn ctor_rejects_all_linear_config() {
        // full_attention_interval<=0 means every layer is GDN; the MTP
        // ctor must refuse to silently produce linear-attention MTP
        // layers.
        let mut cfg = tiny_mtp_cfg();
        cfg.full_attention_interval = 0;
        match Qwen3_5MTPModule::new(&cfg) {
            Ok(_) => panic!("all-linear config must be rejected by the MTP ctor"),
            Err(err) => {
                let msg = err.reason.to_string();
                assert!(
                    msg.contains("GDN") || msg.contains("linear"),
                    "error must mention GDN/linear rejection; got: {msg}"
                );
            }
        }
    }

    #[test]
    fn apply_weights_rejects_explicit_or_stored_plain_fp8_before_dense_fallback() {
        let label = "apply_weights_rejects_explicit_or_stored_plain_fp8_before_dense_fallback";
        let default_plq = PerLayerQuant {
            bits: 4,
            group_size: 64,
            mode: PerLayerMode::Affine,
            input_amax: None,
            layout: Default::default(),
        };

        let Some((mut mtp, _)) = build_mtp_or_skip(label) else {
            return;
        };
        let mut stored_fp8 = HashMap::from([
            (
                "mtp.fc.weight".to_string(),
                MxArray::from_uint8(&[0; 8], &[2, 4]).unwrap(),
            ),
            (
                "mtp.fc.scales".to_string(),
                MxArray::from_float32(&[1.0, 1.0], &[2, 1]).unwrap(),
            ),
        ]);
        let err = mtp
            .apply_weights(
                &mut stored_fp8,
                default_plq,
                None,
                &HashMap::new(),
                DType::BFloat16,
            )
            .expect_err("raw Uint8 MTP storage must not reach Linear::set_weight");
        assert!(err.reason.contains("Uint8 MTP storage"), "{}", err.reason);
        assert!(err.reason.contains("dense fallback"), "{}", err.reason);

        // Uint8 weight + Uint8 scales is structurally MXFP8, but it is only
        // safe when metadata resolves this exact projection to Mxfp8. With the
        // affine default and no override it must fail before the affine builder
        // can reinterpret the bytes.
        let Some((mut mtp, _)) = build_mtp_or_skip(label) else {
            return;
        };
        let mut stale_mxfp8 = HashMap::from([
            (
                "mtp.fc.weight".to_string(),
                MxArray::from_uint8(&[0; 8], &[2, 4]).unwrap(),
            ),
            (
                "mtp.fc.scales".to_string(),
                MxArray::from_uint8(&[127, 127], &[2, 1]).unwrap(),
            ),
        ]);
        let err = mtp
            .apply_weights(
                &mut stale_mxfp8,
                default_plq,
                None,
                &HashMap::new(),
                DType::BFloat16,
            )
            .expect_err("MXFP8 MTP storage with stale affine metadata must reject");
        assert!(err.reason.contains("MXFP8 MTP storage"), "{}", err.reason);
        assert!(err.reason.contains("resolves to Affine"), "{}", err.reason);

        let Some((mut mtp, _)) = build_mtp_or_skip(label) else {
            return;
        };
        let mut dense = HashMap::from([(
            "mtp.fc.weight".to_string(),
            MxArray::from_float32(&[0.0; 8], &[2, 4])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap(),
        )]);
        let explicit = HashMap::from([(
            "mtp.fc".to_string(),
            PerLayerQuant {
                bits: 8,
                group_size: mlx_core::quant::fp8_weight::FP8_E4M3_GROUP_SIZE,
                mode: PerLayerMode::Fp8E4m3,
                input_amax: None,
                layout: Default::default(),
            },
        )]);
        let err = mtp
            .apply_weights(&mut dense, default_plq, None, &explicit, DType::BFloat16)
            .expect_err("explicit fp8_e4m3 MTP metadata must reject even with dense bytes");
        assert!(err.reason.contains("explicit fp8_e4m3"), "{}", err.reason);
    }

    #[test]
    fn fresh_caches_match_num_layers() {
        let cfg = tiny_mtp_cfg();
        let caches = Qwen3_5MTPModule::fresh_caches(&cfg);
        assert_eq!(caches.len(), cfg.n_mtp_layers as usize);
        for c in &caches {
            assert!(
                matches!(c, Qwen3_5LayerCache::FullAttention(_)),
                "MTP fresh_caches must be FullAttention slots"
            );
        }
    }

    /// Contract guard: `get_parameters()` must emit a SUPERSET of every key
    /// the loader requires for a dense MTP head. We compare against the
    /// shared `mtp_drafter::missing_required_mtp_keys` (the single source of
    /// truth used by the drafter-merge gate and the MoE post-sanitize gate),
    /// so the save key set can never silently drift below what load needs. If
    /// `save_model_sync` emitted NO mtp.* keys, speculative decode would be
    /// disabled on reload.
    #[test]
    fn get_parameters_is_superset_of_required_keys() {
        use mlx_core::models::mtp_drafter::{DrafterBodyVariant, missing_required_mtp_keys};

        let Some((mtp, cfg)) = build_mtp_or_skip("get_parameters_is_superset_of_required_keys")
        else {
            return;
        };

        let params = mtp.get_parameters();
        let missing =
            missing_required_mtp_keys(&params, DrafterBodyVariant::Dense, cfg.n_mtp_layers);
        assert!(
            missing.is_empty(),
            "get_parameters() must emit every loader-required dense MTP key; missing: {missing:?}"
        );

        // Sanity: a freshly-constructed (random-init) module is bf16, so the
        // dense-only save path is permitted to serialize it.
        assert!(
            !mtp.has_quantized_weights(),
            "a bf16-constructed MTP module must not report quantized weights"
        );
    }

    #[test]
    fn forward_shape_matches_input() {
        // Random init (no weights loaded); only checks the forward
        // signature and output shape. Skips if MLX/Metal init fails.
        let Some((mut mtp, cfg)) = build_mtp_or_skip("forward_shape_matches_input") else {
            return;
        };

        let hidden = cfg.hidden_size as i64;
        let shape = [1i64, 1, hidden];

        let prev_hidden = match MxArray::random_normal(&shape, 0.0, 1.0, Some(DType::BFloat16)) {
            Ok(a) => a,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping forward_shape_matches_input (Metal unavailable): {msg}");
                    return;
                }
                panic!("unexpected random_normal failure: {msg}");
            }
        };
        let prev_emb = MxArray::random_normal(&shape, 0.0, 1.0, Some(DType::BFloat16))
            .expect("prev_emb random_normal");

        let mut caches = Qwen3_5MTPModule::fresh_caches(&cfg);
        let out = match mtp.forward(&prev_hidden, &prev_emb, Some(&mut caches)) {
            Ok(o) => o,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping forward_shape_matches_input (Metal unavailable): {msg}");
                    return;
                }
                panic!("unexpected forward failure: {msg}");
            }
        };

        let out_shape = out.shape().expect("output shape");
        assert_eq!(out_shape.as_ref(), &[1i64, 1, hidden]);
    }

    /// Run `apply_weights` for an fc-install fixture. Every absent per-layer
    /// tensor is skipped by its `if let Some(w)` guard, so an fc-only param
    /// set never errors. Returns `false` (and prints a skip note) when
    /// MLX/Metal is unavailable so the caller bails cleanly.
    fn apply_fc_or_skip(
        mtp: &mut Qwen3_5MTPModule,
        params: &mut HashMap<String, MxArray>,
        default_plq: PerLayerQuant,
        per_layer_quant: &HashMap<String, PerLayerQuant>,
        label: &str,
    ) -> bool {
        match mtp.apply_weights(params, default_plq, None, per_layer_quant, DType::BFloat16) {
            Ok(()) => true,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!("skipping {label} (MLX/Metal unavailable): {msg}");
                    false
                } else {
                    panic!("unexpected apply_weights failure in {label}: {msg}");
                }
            }
        }
    }

    /// The MTP `fc` projection must install through the mode-aware
    /// `LinearProj` dispatch: a quantized fc honors its per-layer mode as
    /// `LinearProj::Quantized`, and a bf16 fc (no `.scales`) stays
    /// `LinearProj::Standard` — the identical dense matmul.
    ///
    /// Regression guard for the old `self.fc.load_quantized(...)` install,
    /// which hardcoded affine dequant: a non-affine (mxfp8/nvfp4) quantized
    /// fc could only load as affine (crash / wrong dequant). The fabricated
    /// packed tensors are never run through `forward`, so their exact shapes
    /// do not matter — only the install path (mode dispatch) is asserted.
    #[test]
    fn mtp_fc_installs_mode_aware_linearproj() {
        use mlx_core::models::quantized_linear::{
            DEFAULT_QUANT_MODE, LinearProj, MXFP8_BITS, MXFP8_GROUP_SIZE, MXFP8_MODE,
        };
        let label = "mtp_fc_installs_mode_aware_linearproj";

        // fc: Linear(hidden*2 -> hidden); weight is [out=hidden, in=hidden*2].
        let hidden = tiny_mtp_cfg().hidden_size as i64;
        let out = hidden;
        let inp = hidden * 2;

        let u32_arr = |shape: &[i64]| {
            let n: i64 = shape.iter().product();
            MxArray::from_float32(&vec![0.0f32; n as usize], shape)
                .expect("from_float32")
                .astype(DType::Uint32)
                .expect("uint32")
        };
        let u8_arr = |shape: &[i64]| {
            let n: i64 = shape.iter().product();
            MxArray::from_float32(&vec![1.0f32; n as usize], shape)
                .expect("from_float32")
                .astype(DType::Uint8)
                .expect("uint8")
        };
        let bf16_arr = |shape: &[i64], v: f32| {
            let n: i64 = shape.iter().product();
            MxArray::from_float32(&vec![v; n as usize], shape)
                .expect("from_float32")
                .astype(DType::BFloat16)
                .expect("bf16")
        };

        // Closure fallback only; each quantized case names its mtp.fc mode
        // explicitly in `per_layer_quant`.
        let default_plq = PerLayerQuant {
            bits: 4,
            group_size: 64,
            mode: PerLayerMode::Affine,
            input_amax: None,
            layout: Default::default(),
        };

        // (a) affine quantized fc → Quantized (mode "affine").
        {
            let Some((mut mtp, _cfg)) = build_mtp_or_skip(label) else {
                return;
            };
            let mut params: HashMap<String, MxArray> = HashMap::new();
            params.insert("mtp.fc.weight".into(), u32_arr(&[out, inp / 8]));
            params.insert("mtp.fc.scales".into(), bf16_arr(&[out, inp / 32], 1.0));
            params.insert("mtp.fc.biases".into(), bf16_arr(&[out, inp / 32], 0.0));
            let mut plq: HashMap<String, PerLayerQuant> = HashMap::new();
            plq.insert(
                "mtp.fc".into(),
                PerLayerQuant {
                    bits: 4,
                    group_size: 32,
                    mode: PerLayerMode::Affine,
                    input_amax: None,
                    layout: Default::default(),
                },
            );
            if !apply_fc_or_skip(&mut mtp, &mut params, default_plq, &plq, label) {
                return;
            }
            assert!(
                matches!(mtp.fc, LinearProj::Quantized(_)),
                "affine mtp.fc must install as LinearProj::Quantized"
            );
            if let LinearProj::Quantized(ref ql) = mtp.fc {
                assert_eq!(
                    ql.mode(),
                    DEFAULT_QUANT_MODE,
                    "affine fc must keep affine mode"
                );
            }
        }

        // (b) mxfp8 quantized fc → Quantized (mode "mxfp8"). The case the old
        //     affine-only `load_quantized` could not represent.
        {
            let Some((mut mtp, _cfg)) = build_mtp_or_skip(label) else {
                return;
            };
            let mut params: HashMap<String, MxArray> = HashMap::new();
            params.insert("mtp.fc.weight".into(), u8_arr(&[out, inp]));
            params.insert("mtp.fc.scales".into(), u8_arr(&[out, inp / 32]));
            let mut plq: HashMap<String, PerLayerQuant> = HashMap::new();
            plq.insert(
                "mtp.fc".into(),
                PerLayerQuant {
                    bits: MXFP8_BITS,
                    group_size: MXFP8_GROUP_SIZE,
                    mode: PerLayerMode::Mxfp8,
                    input_amax: None,
                    layout: Default::default(),
                },
            );
            if !apply_fc_or_skip(&mut mtp, &mut params, default_plq, &plq, label) {
                return;
            }
            assert!(
                matches!(mtp.fc, LinearProj::Quantized(_)),
                "mxfp8 mtp.fc must install as LinearProj::Quantized"
            );
            if let LinearProj::Quantized(ref ql) = mtp.fc {
                assert_eq!(ql.mode(), MXFP8_MODE, "mxfp8 fc must keep mxfp8 mode");
            }
        }

        // (c) bf16 fc (no `.scales`) → Standard.
        {
            let Some((mut mtp, _cfg)) = build_mtp_or_skip(label) else {
                return;
            };
            let mut params: HashMap<String, MxArray> = HashMap::new();
            params.insert("mtp.fc.weight".into(), bf16_arr(&[out, inp], 0.01));
            if !apply_fc_or_skip(&mut mtp, &mut params, default_plq, &HashMap::new(), label) {
                return;
            }
            assert!(
                matches!(mtp.fc, LinearProj::Standard(_)),
                "bf16 mtp.fc must install as LinearProj::Standard"
            );
        }
    }

    #[test]
    fn new_with_moe_builds_moe_layer_and_emits_required_keys() {
        use mlx_core::models::mtp_drafter::{DrafterBodyVariant, missing_required_mtp_keys};

        let cfg = tiny_mtp_cfg();
        let moe = Qwen35MoeParams {
            num_experts: 4,
            num_experts_per_tok: 2,
            decoder_sparse_step: 1,
            shared_expert_intermediate_size: Some(64),
            moe_intermediate_size: Some(64),
            norm_topk_prob: true,
            mlp_only_layers: None,
        };
        assert_eq!(
            Qwen3_5MTPModule::mtp_mlp_variant(&cfg, None),
            DrafterBodyVariant::Dense
        );
        assert_eq!(
            Qwen3_5MTPModule::mtp_mlp_variant(&cfg, Some(&moe)),
            DrafterBodyVariant::Moe
        );
        let mut dense_override = moe.clone();
        dense_override.mlp_only_layers = Some(vec![3]);
        assert_eq!(
            Qwen3_5MTPModule::mtp_mlp_variant(&cfg, Some(&dense_override)),
            DrafterBodyVariant::Dense
        );

        let mtp = match Qwen3_5MTPModule::new_with_moe(&cfg, Some(&moe)) {
            Ok(m) => m,
            Err(err) => {
                let msg = err.reason.to_string();
                if msg.contains("Metal") || msg.contains("device") {
                    eprintln!(
                        "skipping new_with_moe_builds_moe_layer_and_emits_required_keys \
                         (MLX/Metal unavailable): {msg}"
                    );
                    return;
                }
                panic!("unexpected new_with_moe failure: {msg}");
            }
        };
        assert!(matches!(mtp.layers[0].mlp, MLPType::MoE(_)));
        assert!(!mtp.has_quantized_weights());
        let params = mtp.get_parameters();
        let missing = missing_required_mtp_keys(&params, DrafterBodyVariant::Moe, cfg.n_mtp_layers);
        assert!(
            missing.is_empty(),
            "MoE get_parameters() must emit every required MoE MTP key; missing: {missing:?}"
        );
    }
}
