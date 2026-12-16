use std::collections::HashMap;
use std::fs;

use mlx_core::array::{DType, MxArray};
use mlx_core::models::lfm2::config::Lfm2Config;
use mlx_core::models::lfm2::model::Lfm2Inner;
use mlx_core::models::lfm2::persistence::test_hooks::{
    FAMILY, apply_weights, build_lfm2_gate_ql, build_lfm2_qsl, build_non_moe_ql,
    compute_weight_bytes, load_embedding_affine_or_bf16, parse_config, plq_to_packed_params,
    sanitize_weights, validate_mandatory_weights,
};
use mlx_core::models::quant_dispatch::test_hooks::load_linear_proj_quantized_or_bf16;
use mlx_core::models::quant_dispatch::{PerLayerMode, PerLayerQuant, default_per_layer_quant};
use mlx_core::models::quantized_linear::{
    DEFAULT_QUANT_BITS, DEFAULT_QUANT_GROUP_SIZE, GATE_QUANT_BITS, GATE_QUANT_GROUP_SIZE,
    LinearProj, MXFP8_BITS, MXFP8_GROUP_SIZE, SYM8_BITS, SYM8_GROUP_SIZE, SYM8_MODE,
};
use mlx_core::nn::{Embedding, Linear};

mod tests {
    use super::*;

    /// Build a tiny all-MoE config (num_dense_layers=0) with one conv layer
    /// and one attention layer. `use_block_paged_cache: Some(false)` skips the
    /// GPU paged-KV pool so `Lfm2Inner::new` is a cheap unit-test construction.
    fn tiny_moe_config(use_expert_bias: bool) -> Lfm2Config {
        Lfm2Config {
            vocab_size: 32,
            hidden_size: 4,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            max_position_embeddings: 128,
            norm_eps: 1e-5,
            conv_bias: false,
            conv_l_cache: 3,
            block_dim: 4,
            block_ff_dim: 4,
            block_multiple_of: 256,
            block_ffn_dim_multiplier: 1.0,
            block_auto_adjust_ff_dim: false,
            rope_theta: 1_000_000.0,
            layer_types: vec!["conv".into(), "full_attention".into()],
            tie_embedding: true,
            eos_token_id: 7,
            bos_token_id: 1,
            pad_token_id: 0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            use_block_paged_cache: Some(false),
            persist_paged_cache: None,
            intermediate_size: Some(4),
            moe_intermediate_size: Some(4),
            num_experts: Some(4),
            num_experts_per_tok: Some(2),
            num_dense_layers: Some(0),
            norm_topk_prob: Some(true),
            use_expert_bias: Some(use_expert_bias),
            routed_scaling_factor: None,
        }
    }

    /// bf16 array of the given shape filled with `fill`.
    fn bf16(shape: &[i64], fill: f32) -> MxArray {
        let n: i64 = shape.iter().product();
        let data: Vec<f32> = vec![fill; n.max(0) as usize];
        MxArray::from_float32(&data, shape)
            .expect("from_float32")
            .astype(DType::BFloat16)
            .expect("astype bf16")
    }

    /// f32 array of the given shape filled with `fill` (for expert_bias).
    fn f32a(shape: &[i64], fill: f32) -> MxArray {
        let n: i64 = shape.iter().product();
        let data: Vec<f32> = vec![fill; n.max(0) as usize];
        MxArray::from_float32(&data, shape).expect("from_float32")
    }

    /// Build a full, correctly-shaped bf16 param map for `tiny_moe_config`.
    /// Both layers are MoE (num_dense_layers=0); layer 0 is conv, layer 1 is
    /// attention. `expert_bias` (NONZERO) is included on both MoE layers.
    fn full_bf16_moe_params() -> HashMap<String, MxArray> {
        let h = 4i64;
        let e = 4i64; // num_experts
        let inter = 4i64; // moe_intermediate_size
        let head_dim = 2i64; // hidden/num_heads = 4/2

        let mut p: HashMap<String, MxArray> = HashMap::new();
        p.insert("embed_tokens.weight".into(), bf16(&[32, h], 0.01));
        p.insert("embedding_norm.weight".into(), bf16(&[h], 1.0));

        for l in 0..2 {
            let pre = format!("layers.{l}");
            p.insert(format!("{pre}.operator_norm.weight"), bf16(&[h], 1.0));
            p.insert(format!("{pre}.ffn_norm.weight"), bf16(&[h], 1.0));

            // MoE feed-forward (both layers, num_dense_layers=0).
            p.insert(
                format!("{pre}.feed_forward.gate.weight"),
                bf16(&[e, h], 0.02),
            );
            p.insert(
                format!("{pre}.feed_forward.switch_mlp.gate_proj.weight"),
                bf16(&[e, inter, h], 0.03),
            );
            p.insert(
                format!("{pre}.feed_forward.switch_mlp.up_proj.weight"),
                bf16(&[e, inter, h], 0.04),
            );
            p.insert(
                format!("{pre}.feed_forward.switch_mlp.down_proj.weight"),
                bf16(&[e, h, inter], 0.05),
            );
            // NONZERO expert bias (the crux of the Finding 2 regression).
            p.insert(format!("{pre}.feed_forward.expert_bias"), f32a(&[e], 7.0));
        }

        // Layer 0 = conv.
        p.insert("layers.0.conv.conv.weight".into(), bf16(&[h, 1, 3], 0.1));
        p.insert(
            "layers.0.conv.in_proj.weight".into(),
            bf16(&[3 * h, h], 0.1),
        );
        p.insert("layers.0.conv.out_proj.weight".into(), bf16(&[h, h], 0.1));

        // Layer 1 = full_attention.
        let a = "layers.1.self_attn";
        p.insert(format!("{a}.q_proj.weight"), bf16(&[h, h], 0.1));
        p.insert(format!("{a}.k_proj.weight"), bf16(&[h, h], 0.1));
        p.insert(format!("{a}.v_proj.weight"), bf16(&[h, h], 0.1));
        p.insert(format!("{a}.out_proj.weight"), bf16(&[h, h], 0.1));
        p.insert(format!("{a}.q_layernorm.weight"), bf16(&[head_dim], 1.0));
        p.insert(format!("{a}.k_layernorm.weight"), bf16(&[head_dim], 1.0));

        p
    }

    /// Finding 2: with `use_expert_bias=false`, the loader must IGNORE a stale
    /// `expert_bias` tensor present in the checkpoint. Both MoE layers must end
    /// up with `expert_bias == None` so `forward` does not apply the stale bias.
    #[test]
    fn loader_ignores_stale_expert_bias_when_config_disables_it() {
        let config = tiny_moe_config(/* use_expert_bias */ false);
        let mut inner = Lfm2Inner::new(config).expect("Lfm2Inner::new");
        let params = full_bf16_moe_params();

        apply_weights(
            &mut inner,
            &params,
            DEFAULT_QUANT_BITS,
            DEFAULT_QUANT_GROUP_SIZE,
            None,
            &HashMap::new(),
        )
        .expect("apply_weights");

        for (i, layer) in inner.layers.iter_mut().enumerate() {
            let moe = layer
                .moe_mut()
                .unwrap_or_else(|| panic!("layer {i} should be MoE"));
            assert!(
                !moe.expert_bias_is_some(),
                "layer {i}: use_expert_bias=false but loader applied a stale expert_bias"
            );
        }
    }

    /// Control: with `use_expert_bias=true`, the loader SHOULD apply the
    /// checkpoint `expert_bias` (behavior unchanged for the verified path).
    #[test]
    fn loader_applies_expert_bias_when_config_enables_it() {
        let config = tiny_moe_config(/* use_expert_bias */ true);
        let mut inner = Lfm2Inner::new(config).expect("Lfm2Inner::new");
        let params = full_bf16_moe_params();

        apply_weights(
            &mut inner,
            &params,
            DEFAULT_QUANT_BITS,
            DEFAULT_QUANT_GROUP_SIZE,
            None,
            &HashMap::new(),
        )
        .expect("apply_weights");

        for (i, layer) in inner.layers.iter_mut().enumerate() {
            let moe = layer
                .moe_mut()
                .unwrap_or_else(|| panic!("layer {i} should be MoE"));
            assert!(
                moe.expert_bias_is_some(),
                "layer {i}: use_expert_bias=true but loader did not apply expert_bias"
            );
        }
    }

    // ===== Finding 1: complete-group validation of MoE projections =====
    //
    // `validate_mandatory_weights` only inspects KEY PRESENCE (never shapes),
    // so these tests use cheap 1-element dummy tensors. We cannot construct a
    // real packed quantized checkpoint in a unit test, but the validation
    // predicate is exactly what guards against the silent-garbage load, so we
    // test it directly: a lone `.scales` (quantized half-group) must be
    // REJECTED, and a full `.weight`+`.scales` group must be ACCEPTED.

    fn dummy() -> MxArray {
        MxArray::zeros(&[1], None).expect("zeros")
    }

    /// Minimal key set that passes validation for `tiny_moe_config` EXCEPT the
    /// MoE projection keys, which the caller injects per-test. Layer 0 is conv,
    /// layer 1 is attention; both are MoE.
    fn validation_scaffold() -> HashMap<String, MxArray> {
        let mut p: HashMap<String, MxArray> = HashMap::new();
        p.insert("embed_tokens.weight".into(), dummy());
        p.insert("embedding_norm.weight".into(), dummy());
        for l in 0..2 {
            let pre = format!("layers.{l}");
            p.insert(format!("{pre}.operator_norm.weight"), dummy());
            p.insert(format!("{pre}.ffn_norm.weight"), dummy());
        }
        // operator weights
        p.insert("layers.0.conv.conv.weight".into(), dummy());
        p.insert("layers.0.conv.in_proj.weight".into(), dummy());
        p.insert("layers.0.conv.out_proj.weight".into(), dummy());
        let a = "layers.1.self_attn";
        for k in [
            "q_proj",
            "k_proj",
            "v_proj",
            "out_proj",
            "q_layernorm",
            "k_layernorm",
        ] {
            p.insert(format!("{a}.{k}.weight"), dummy());
        }
        p
    }

    /// Insert MoE projection keys for one layer. If `quantized` is true, every
    /// projection ships `.weight` + `.scales`; otherwise plain `.weight` only.
    fn insert_moe_proj(p: &mut HashMap<String, MxArray>, layer: usize, quantized: bool) {
        let pre = format!("layers.{layer}.feed_forward");
        for base in [
            format!("{pre}.gate"),
            format!("{pre}.switch_mlp.gate_proj"),
            format!("{pre}.switch_mlp.up_proj"),
            format!("{pre}.switch_mlp.down_proj"),
        ] {
            p.insert(format!("{base}.weight"), dummy());
            if quantized {
                p.insert(format!("{base}.scales"), dummy());
            }
        }
    }

    #[test]
    fn validation_accepts_complete_bf16_moe_groups() {
        let config = tiny_moe_config(true);
        let mut p = validation_scaffold();
        insert_moe_proj(&mut p, 0, /* quantized */ false);
        insert_moe_proj(&mut p, 1, /* quantized */ false);
        validate_mandatory_weights(&p, &config, 2).expect("complete bf16 MoE must pass");
    }

    #[test]
    fn validation_accepts_complete_quantized_moe_groups() {
        let config = tiny_moe_config(true);
        let mut p = validation_scaffold();
        insert_moe_proj(&mut p, 0, /* quantized */ true);
        insert_moe_proj(&mut p, 1, /* quantized */ true);
        validate_mandatory_weights(&p, &config, 2)
            .expect("complete weight+scales quantized MoE must pass");
    }

    #[test]
    fn validation_rejects_lone_scales_missing_weight() {
        // Quantized layer (gate_proj has .scales) but down_proj ships .scales
        // WITHOUT its packed .weight — a truncated quantized checkpoint that
        // the builder cannot consume. Must be rejected (fail loud).
        let config = tiny_moe_config(true);
        let mut p = validation_scaffold();
        insert_moe_proj(&mut p, 0, /* quantized */ true);
        insert_moe_proj(&mut p, 1, /* quantized */ true);
        // Corrupt layer 1's down_proj: drop the packed weight, keep scales.
        p.remove("layers.1.feed_forward.switch_mlp.down_proj.weight");
        let err = validate_mandatory_weights(&p, &config, 2)
            .expect_err("lone .scales (missing .weight) must be rejected");
        let msg = format!("{err}");
        assert!(
            msg.contains("down_proj.weight"),
            "error should name the missing packed weight, got: {msg}"
        );
    }

    #[test]
    fn validation_rejects_quantized_layer_missing_scales_on_a_projection() {
        // Layer detected as quantized (gate_proj.scales present) but up_proj is
        // plain-only (.weight without .scales) — the quantized builder cannot
        // consume it, so validation must reject the missing .scales half.
        let config = tiny_moe_config(true);
        let mut p = validation_scaffold();
        insert_moe_proj(&mut p, 0, /* quantized */ true);
        insert_moe_proj(&mut p, 1, /* quantized */ true);
        // Corrupt layer 0's up_proj: drop the scales, keep the packed weight.
        p.remove("layers.0.feed_forward.switch_mlp.up_proj.scales");
        let err = validate_mandatory_weights(&p, &config, 2)
            .expect_err("quantized layer with a scales-less projection must be rejected");
        let msg = format!("{err}");
        assert!(
            msg.contains("up_proj.scales"),
            "error should name the missing scales half, got: {msg}"
        );
    }

    /// Finding A regression: an otherwise-complete quantized MoE layer that is
    /// missing ONLY `switch_mlp.gate_proj.scales` (the former single sentinel)
    /// must still be detected as quantized — via the OTHER projections'
    /// `.scales` (`up_proj`/`down_proj`/`gate`) — and REJECTED for the missing
    /// `gate_proj.scales` half. Before the shared `moe_layer_is_quantized`
    /// helper, dropping just that one key flipped the layer to "dense" and let
    /// its packed uint32 `.weight`s load through the bf16 setters as garbage.
    #[test]
    fn validation_rejects_quantized_layer_missing_only_gate_proj_scales() {
        let config = tiny_moe_config(true);
        let mut p = validation_scaffold();
        insert_moe_proj(&mut p, 0, /* quantized */ true);
        insert_moe_proj(&mut p, 1, /* quantized */ true);
        // Drop ONLY the old sentinel from layer 0; up_proj/down_proj/gate still
        // carry their `.scales`, so the layer is unambiguously quantized.
        p.remove("layers.0.feed_forward.switch_mlp.gate_proj.scales");
        let err = validate_mandatory_weights(&p, &config, 2)
            .expect_err("quantized layer missing only gate_proj.scales must be rejected");
        let msg = format!("{err}");
        assert!(
            msg.contains("gate_proj.scales"),
            "error should name the missing gate_proj.scales half, got: {msg}"
        );
    }

    /// Finding A regression: an otherwise-bf16 (dense) MoE layer carrying a
    /// STRAY lone `.scales` on a single projection (and no packed sibling
    /// scales elsewhere is required) is a partial-quant checkpoint and must be
    /// REJECTED. The layer is detected quantized by `moe_layer_is_quantized`
    /// (any `.scales`), so the remaining plain-only projections then fail the
    /// complete-group check — either way validation must Err, never Ok.
    #[test]
    fn validation_rejects_dense_layer_with_stray_scales() {
        let config = tiny_moe_config(true);
        let mut p = validation_scaffold();
        // Both layers bf16 (plain `.weight` only).
        insert_moe_proj(&mut p, 0, /* quantized */ false);
        insert_moe_proj(&mut p, 1, /* quantized */ false);
        // Inject a single stray `.scales` on layer 1's up_proj — the rest of
        // the layer is plain bf16.
        p.insert(
            "layers.1.feed_forward.switch_mlp.up_proj.scales".into(),
            dummy(),
        );
        let err = validate_mandatory_weights(&p, &config, 2)
            .expect_err("dense MoE layer with a stray .scales must be rejected");
        let msg = format!("{err}");
        assert!(
            msg.contains("scales"),
            "error should mention the stray scales, got: {msg}"
        );
    }

    /// Regression: per-expert quant companions
    /// (`feed_forward.experts.{e}.{proj}.{scales,biases}`) that survive sanitize
    /// (only `.weight` is stackable into `switch_mlp.*`) must be REJECTED.
    /// Otherwise the packed uint32 `.weight`s would stack, the layer would
    /// misclassify as dense (its `switch_mlp.*.scales` is absent), and the bf16
    /// setters would install packed weights as garbage. Validation must fail loud
    /// naming the orphaned companions.
    #[test]
    fn validation_rejects_orphaned_per_expert_quant_companions() {
        let config = tiny_moe_config(true);
        let mut p = validation_scaffold();
        // Both layers otherwise complete bf16 (so nothing else trips first).
        insert_moe_proj(&mut p, 0, /* quantized */ false);
        insert_moe_proj(&mut p, 1, /* quantized */ false);
        // Inject orphaned per-expert quant metadata that sanitize cannot stack.
        p.insert(
            "layers.1.feed_forward.experts.0.gate_proj.scales".into(),
            dummy(),
        );
        p.insert(
            "layers.1.feed_forward.experts.2.down_proj.biases".into(),
            dummy(),
        );
        let err = validate_mandatory_weights(&p, &config, 2)
            .expect_err("orphaned per-expert quant companions must be rejected");
        let msg = format!("{err}");
        assert!(
            msg.contains("feed_forward.experts.") && msg.contains("per-expert"),
            "error should name the orphaned per-expert companions, got: {msg}"
        );
    }

    // ===== Non-MoE per-tensor quant validation =====
    //
    // A fully quantized `mlx_lm.convert --quantize` checkpoint quantizes the
    // embedding plus EVERY non-MoE linear (attention q/k/v/out_proj, conv
    // in/out_proj, dense-MLP gate/up/down_proj, and lm_head when untied). Each
    // such tensor ships a `.scales` companion alongside its packed `.weight`.
    // The validator treats each non-MoE linear/embedding INDEPENDENTLY: if
    // `{base}.scales` is present, both `.weight` AND `.scales` are required;
    // otherwise a plain `.weight` is required. Norms and the depthwise
    // `conv.conv.weight` are never quantized — plain `.weight` only.

    /// Add the `.scales` companion for every non-MoE quantizable base in the
    /// `tiny_moe_config` scaffold (embedding + attention q/k/v/out_proj + conv
    /// in/out_proj). Mirrors what a fully quantized affine checkpoint ships.
    /// The depthwise `conv.conv.weight` and all norms stay plain.
    fn quantize_non_moe_scaffold(p: &mut HashMap<String, MxArray>) {
        for base in [
            "embed_tokens",
            "layers.0.conv.in_proj",
            "layers.0.conv.out_proj",
            "layers.1.self_attn.q_proj",
            "layers.1.self_attn.k_proj",
            "layers.1.self_attn.v_proj",
            "layers.1.self_attn.out_proj",
        ] {
            p.insert(format!("{base}.scales"), dummy());
        }
    }

    #[test]
    fn validation_accepts_quantized_non_moe_tensors() {
        // Fully quantized affine checkpoint: every non-MoE linear + the
        // embedding carries a complete `.weight`+`.scales` group. MoE
        // projections are quantized too. Must pass.
        let config = tiny_moe_config(true);
        let mut p = validation_scaffold();
        quantize_non_moe_scaffold(&mut p);
        insert_moe_proj(&mut p, 0, /* quantized */ true);
        insert_moe_proj(&mut p, 1, /* quantized */ true);
        validate_mandatory_weights(&p, &config, 2)
            .expect("fully quantized affine checkpoint must pass");
    }

    #[test]
    fn validation_rejects_quantized_embedding_missing_weight() {
        // Embedding ships `.scales` WITHOUT its packed `.weight` — a truncated
        // quantized checkpoint the affine embedding loader cannot consume.
        let config = tiny_moe_config(true);
        let mut p = validation_scaffold();
        quantize_non_moe_scaffold(&mut p);
        insert_moe_proj(&mut p, 0, /* quantized */ true);
        insert_moe_proj(&mut p, 1, /* quantized */ true);
        p.remove("embed_tokens.weight");
        let err = validate_mandatory_weights(&p, &config, 2)
            .expect_err("quantized embedding missing .weight must be rejected");
        let msg = format!("{err}");
        assert!(
            msg.contains("embed_tokens.weight"),
            "error should name the missing packed embedding weight, got: {msg}"
        );
    }

    #[test]
    fn validation_rejects_attention_proj_lone_scales() {
        // Attention q_proj ships `.scales` WITHOUT its packed `.weight`.
        let config = tiny_moe_config(true);
        let mut p = validation_scaffold();
        quantize_non_moe_scaffold(&mut p);
        insert_moe_proj(&mut p, 0, /* quantized */ true);
        insert_moe_proj(&mut p, 1, /* quantized */ true);
        p.remove("layers.1.self_attn.q_proj.weight");
        let err = validate_mandatory_weights(&p, &config, 2)
            .expect_err("attention q_proj lone .scales (missing .weight) must be rejected");
        let msg = format!("{err}");
        assert!(
            msg.contains("q_proj.weight"),
            "error should name the missing packed attention weight, got: {msg}"
        );
    }

    #[test]
    fn validation_accepts_mixed_quant_and_plain_non_moe_tensors() {
        // Non-MoE quantization is PER-TENSOR independent: in a single
        // checkpoint some non-MoE linears may be quantized (`.weight`+`.scales`)
        // while siblings are plain bf16 (`.weight` only). The loader resolves
        // each tensor on its own `.scales` presence, so a mixed layer must
        // validate — there is no group-level coupling for non-MoE tensors.
        let config = tiny_moe_config(true);
        let mut p = validation_scaffold();
        insert_moe_proj(&mut p, 0, /* quantized */ true);
        insert_moe_proj(&mut p, 1, /* quantized */ true);
        // Quantize ONLY q_proj + the embedding; leave k/v/out_proj + conv
        // projections plain bf16.
        p.insert("embed_tokens.scales".into(), dummy());
        p.insert("layers.1.self_attn.q_proj.scales".into(), dummy());
        validate_mandatory_weights(&p, &config, 2)
            .expect("per-tensor mixed quant/plain non-MoE tensors must pass");
    }

    // ===== Non-MoE affine quantized loading (loader helper) =====

    /// Affine-quantize a 2D bf16 weight via `mlx_quantize`, returning
    /// `(packed_weight, scales, biases)` keyed under `base.*` in a param map.
    fn quantize_affine(
        weight: &MxArray,
        group_size: i32,
        bits: i32,
    ) -> (MxArray, MxArray, MxArray) {
        let mut out_q: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_s: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_b: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let ok = unsafe {
            mlx_sys::mlx_quantize(
                weight.as_raw_ptr(),
                group_size,
                bits,
                c"affine".as_ptr(),
                &mut out_q,
                &mut out_s,
                &mut out_b,
            )
        };
        assert!(ok, "mlx_quantize affine failed");
        assert!(!out_b.is_null(), "affine quantize must return biases");
        (
            MxArray::from_handle(out_q, "q").expect("q"),
            MxArray::from_handle(out_s, "s").expect("s"),
            MxArray::from_handle(out_b, "b").expect("b"),
        )
    }

    /// Quantize a 2D bf16 weight via `mlx_quantize` in MXFP8 mode, returning
    /// `(packed_weight, scales)` — MXFP8 has NO biases (uint8 E8M0 scales).
    fn quantize_mxfp8(weight: &MxArray) -> (MxArray, MxArray) {
        let mut out_q: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_s: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let mut out_b: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let ok = unsafe {
            mlx_sys::mlx_quantize(
                weight.as_raw_ptr(),
                MXFP8_GROUP_SIZE,
                MXFP8_BITS,
                c"mxfp8".as_ptr(),
                &mut out_q,
                &mut out_s,
                &mut out_b,
            )
        };
        assert!(ok, "mlx_quantize mxfp8 failed");
        // mxfp8 emits no biases; `out_b` is null/ignored.
        (
            MxArray::from_handle(out_q, "q").expect("q"),
            MxArray::from_handle(out_s, "s").expect("s"),
        )
    }

    /// Dequantize a packed `QuantizedLinear`'s weight back to a dense f32 host
    /// vector via `mlx_quantized_matmul` against an identity-like probe is
    /// overkill; instead compare against an explicit `mlx_dequantize` of the
    /// packed group, threading the QL's own mode/group/bits. Returns the
    /// reconstructed f32 host values.
    fn dequant_ql_to_f32(
        weight: &MxArray,
        scales: &MxArray,
        biases: Option<&MxArray>,
        group_size: i32,
        bits: i32,
        mode: &str,
    ) -> Vec<f32> {
        let biases_ptr = biases.map_or(std::ptr::null_mut(), |b| b.as_raw_ptr());
        let mode_c = std::ffi::CString::new(mode).expect("mode cstring");
        let handle = unsafe {
            mlx_sys::mlx_dequantize(
                weight.as_raw_ptr(),
                scales.as_raw_ptr(),
                biases_ptr,
                group_size,
                bits,
                -1,
                mode_c.as_ptr(),
            )
        };
        let recon = MxArray::from_handle(handle, "dequant")
            .expect("dequant")
            .astype(DType::Float32)
            .expect("recon f32");
        recon.to_float32().expect("recon vec").to_vec()
    }

    /// A non-MoE `LinearProj` whose checkpoint ships affine `.weight`+`.scales`+
    /// `.biases` must load as a QUANTIZED backend, and its packed weight must
    /// dequantize close to the original dense weight (no dense `get_weight()`
    /// materialization on the forward path — the QL stays packed-only).
    #[test]
    fn loader_installs_affine_quantized_backend_for_non_moe_linear() {
        // out=4, in=64 (one full affine group of 64 at 4-bit).
        let out = 4u32;
        let inf = 64u32;
        let n = (out * inf) as i64;
        let data: Vec<f32> = (0..n).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
        let dense = MxArray::from_float32(&data, &[out as i64, inf as i64])
            .expect("from_float32")
            .astype(DType::BFloat16)
            .expect("bf16");
        let (qw, qs, qb) = quantize_affine(&dense, 64, 4);

        let mut params: HashMap<String, MxArray> = HashMap::new();
        params.insert("x_proj.weight".into(), qw);
        params.insert("x_proj.scales".into(), qs);
        params.insert("x_proj.biases".into(), qb);

        let mut proj =
            LinearProj::Standard(Linear::new(inf, out, Some(false)).expect("Linear::new"));
        let default_plq = default_per_layer_quant(4, 64, PerLayerMode::Affine);
        load_linear_proj_quantized_or_bf16(
            &mut proj,
            &params,
            "x_proj",
            &HashMap::new(),
            default_plq,
            FAMILY,
        )
        .expect("affine quantized load must succeed");

        let ql = match &proj {
            LinearProj::Quantized(ql) => ql,
            LinearProj::Standard(_) | LinearProj::SplashTiled64Q8(_) => {
                panic!("proj must hold a quantized backend after affine load")
            }
        };

        // Reconstruct from the PACKED group (QL never materializes a dense
        // get_weight on the forward path) and compare element-wise.
        let recon_v = dequant_ql_to_f32(
            ql.get_weight(),
            ql.get_scales(),
            ql.get_biases(),
            64,
            4,
            "affine",
        );
        let orig = dense.astype(DType::Float32).expect("orig f32");
        let orig_v: Vec<f32> = orig.to_float32().expect("orig vec").to_vec();
        assert_eq!(recon_v.len(), orig_v.len(), "shape mismatch after dequant");
        let max_err = recon_v
            .iter()
            .zip(orig_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        // Tolerance derivation: 4-bit affine quantizes each group of 64 values
        // to 16 levels (`2^4`). The per-group step is `range/15`; with the
        // synthetic weights here ranging over ~[-0.3, 0.3] (range ≈ 0.6) the
        // worst-case round-to-nearest error is half a step ≈ 0.6/15/2 ≈ 0.02.
        // 0.2 is a deliberately loose ~10× ceiling that still catches a wrong
        // group_size/bits or a non-dequantized (packed) read.
        assert!(
            max_err < 0.2,
            "dequantized weight too far from original: max_err={max_err}"
        );
    }

    /// A non-MoE `LinearProj` whose RESOLVED mode is MXFP8 must LOAD (no
    /// fail-loud): the non-MoE linears are mode-aware, so the loader
    /// installs an MXFP8 `QuantizedLinear` (mode="mxfp8", group_size=32,
    /// bits=8, NO biases) whose packed weight dequantizes back close to the
    /// original.
    #[test]
    fn loader_installs_mxfp8_quantized_backend_for_non_moe_linear() {
        // out=4, in=64 (two full mxfp8 groups of 32). Use the mxfp8 group_size.
        let out = 4u32;
        let inf = 64u32;
        let n = (out * inf) as i64;
        let data: Vec<f32> = (0..n).map(|i| ((i % 9) as f32 - 4.0) * 0.05).collect();
        let dense = MxArray::from_float32(&data, &[out as i64, inf as i64])
            .expect("from_float32")
            .astype(DType::BFloat16)
            .expect("bf16");
        let (qw, qs) = quantize_mxfp8(&dense);

        let mut params: HashMap<String, MxArray> = HashMap::new();
        params.insert("x_proj.weight".into(), qw);
        params.insert("x_proj.scales".into(), qs);
        // NOTE: NO `.biases` for mxfp8.

        let mut proj =
            LinearProj::Standard(Linear::new(inf, out, Some(false)).expect("Linear::new"));
        // Force MXFP8 as the resolved mode via a per-layer override (the same
        // path a converted mxfp8 checkpoint takes through `effective_plq_for`).
        let mut plq_map: HashMap<String, PerLayerQuant> = HashMap::new();
        plq_map.insert(
            "x_proj".into(),
            default_per_layer_quant(MXFP8_BITS, MXFP8_GROUP_SIZE, PerLayerMode::Mxfp8),
        );
        let default_plq = default_per_layer_quant(4, 64, PerLayerMode::Affine);
        load_linear_proj_quantized_or_bf16(
            &mut proj,
            &params,
            "x_proj",
            &plq_map,
            default_plq,
            FAMILY,
        )
        .expect("mxfp8 quantized load must succeed (no fail-loud)");

        let ql = match &proj {
            LinearProj::Quantized(ql) => ql,
            LinearProj::Standard(_) | LinearProj::SplashTiled64Q8(_) => {
                panic!("proj must hold a quantized backend after mxfp8 load")
            }
        };
        assert!(
            ql.get_biases().is_none(),
            "mxfp8 QuantizedLinear must carry no quant biases"
        );

        let recon_v = dequant_ql_to_f32(
            ql.get_weight(),
            ql.get_scales(),
            None,
            MXFP8_GROUP_SIZE,
            MXFP8_BITS,
            "mxfp8",
        );
        let orig = dense.astype(DType::Float32).expect("orig f32");
        let orig_v: Vec<f32> = orig.to_float32().expect("orig vec").to_vec();
        assert_eq!(recon_v.len(), orig_v.len(), "shape mismatch after dequant");
        let max_err = recon_v
            .iter()
            .zip(orig_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        // MXFP8 (8-bit E4M3-ish micro-scaled) is much finer than 4-bit affine;
        // a loose 0.1 ceiling still catches a wrong mode/group_size/bits or a
        // packed (non-dequantized) read.
        assert!(
            max_err < 0.1,
            "mxfp8 dequantized weight too far from original: max_err={max_err}"
        );
    }

    /// A plain (no `.scales`) non-MoE `LinearProj` must load as a dense bf16
    /// `Standard` arm — unchanged behavior for unquantized checkpoints.
    #[test]
    fn loader_keeps_standard_arm_for_plain_bf16_non_moe_linear() {
        let out = 4u32;
        let inf = 8u32;
        let mut params: HashMap<String, MxArray> = HashMap::new();
        params.insert("x_proj.weight".into(), bf16(&[out as i64, inf as i64], 0.1));

        let mut proj =
            LinearProj::Standard(Linear::new(inf, out, Some(false)).expect("Linear::new"));
        let default_plq = default_per_layer_quant(4, 64, PerLayerMode::Affine);
        load_linear_proj_quantized_or_bf16(
            &mut proj,
            &params,
            "x_proj",
            &HashMap::new(),
            default_plq,
            FAMILY,
        )
        .expect("plain bf16 load must succeed");
        assert!(
            matches!(proj, LinearProj::Standard(_)),
            "plain bf16 (no .scales) must keep the Standard arm"
        );
    }

    // ===== sym8 (per-output-channel symmetric int8) loader dispatch =====
    //
    // lfm2 reuses qwen3_5's concrete `QuantizedLinear`, so the EAGER forward
    // already dispatches mode=="sym8" to the int8 kernels; these tests pin the
    // LOADER seam: the non-MoE builder must install a sym8 backend for a
    // well-formed group, surface the sym8 builder's descriptive Err for a
    // malformed one (NEVER a silent dense/bf16 fallback), and the
    // experts / router-gate / packed-embedding paths — which have no sym8
    // dispatch — must fail loud.

    /// Synthesize a well-formed sym8 group under `{base}.*`: int8 `[n,k]`
    /// weight (values in [-127,127]) + positive f32 `[n]` scales.
    fn synth_sym8_group(p: &mut HashMap<String, MxArray>, base: &str, n: i64, k: i64) {
        let q: Vec<f32> = (0..n * k).map(|i| ((i % 255) - 127) as f32).collect();
        let w = MxArray::from_float32(&q, &[n, k])
            .expect("from_float32")
            .astype(DType::Int8)
            .expect("astype int8");
        let s: Vec<f32> = (0..n).map(|i| 0.001 + (i as f32) * 1e-4).collect();
        p.insert(format!("{base}.weight"), w);
        p.insert(
            format!("{base}.scales"),
            MxArray::from_float32(&s, &[n]).expect("scales"),
        );
    }

    /// The sym8 default PLQ (group_size is null/meaningless for sym8;
    /// `SYM8_GROUP_SIZE` is the struct-field placeholder).
    fn sym8_default_plq() -> PerLayerQuant {
        default_per_layer_quant(SYM8_BITS, SYM8_GROUP_SIZE, PerLayerMode::Sym8)
    }

    #[test]
    fn loader_installs_sym8_backend_for_non_moe_linear() {
        if unsafe { mlx_sys::mlx_gpu_architecture_gen() } < 17 {
            eprintln!("[skip] sym8 loader test: int8 kernels need an M5+ GPU (gen >= 17)");
            return;
        }
        let (n, k) = (8i64, 32i64); // K % 16 == 0 (kernel contract)
        let mut params: HashMap<String, MxArray> = HashMap::new();
        synth_sym8_group(&mut params, "x_proj", n, k);

        let mut proj = LinearProj::Standard(
            Linear::new(k as u32, n as u32, Some(false)).expect("Linear::new"),
        );
        load_linear_proj_quantized_or_bf16(
            &mut proj,
            &params,
            "x_proj",
            &HashMap::new(),
            sym8_default_plq(),
            FAMILY,
        )
        .expect("well-formed sym8 group must load");
        match &proj {
            LinearProj::Quantized(ql) => {
                assert_eq!(ql.mode(), SYM8_MODE, "backend must be mode=sym8")
            }
            LinearProj::Standard(_) | LinearProj::SplashTiled64Q8(_) => {
                panic!("sym8 group must install a quantized backend, not dense")
            }
        }
    }

    #[test]
    fn sym8_non_moe_malformed_fails_loud_never_dense_fallback() {
        // (a) `.scales` present but `.weight` missing → the sym8 builder's
        // descriptive Err must surface through the load helper (NOT the
        // generic missing-group message a `.ok().flatten()` would produce,
        // and NEVER a silent dense load). This builder arm fires before its
        // GPU-gen gate, so the case is host-independent.
        let mut p: HashMap<String, MxArray> = HashMap::new();
        synth_sym8_group(&mut p, "x_proj", 8, 32);
        p.remove("x_proj.weight");
        let mut proj = LinearProj::Standard(Linear::new(32, 8, Some(false)).expect("Linear::new"));
        let err = load_linear_proj_quantized_or_bf16(
            &mut proj,
            &p,
            "x_proj",
            &HashMap::new(),
            sym8_default_plq(),
            FAMILY,
        )
        .expect_err("sym8 scales without weight must fail loud");
        let msg = format!("{err}");
        assert!(
            msg.contains("sym8"),
            "error must come from the sym8 builder, got: {msg}"
        );

        // (b) unexpected `.biases` sidecar (sym8 is symmetric) → Err.
        let mut p: HashMap<String, MxArray> = HashMap::new();
        synth_sym8_group(&mut p, "x_proj", 8, 32);
        p.insert("x_proj.biases".into(), f32a(&[8], 0.0));
        let mut proj = LinearProj::Standard(Linear::new(32, 8, Some(false)).expect("Linear::new"));
        let err = load_linear_proj_quantized_or_bf16(
            &mut proj,
            &p,
            "x_proj",
            &HashMap::new(),
            sym8_default_plq(),
            FAMILY,
        )
        .expect_err("sym8 .biases sidecar must fail loud");
        let msg = format!("{err}");
        assert!(
            msg.contains("sym8"),
            "error must come from the sym8 builder, got: {msg}"
        );

        // (c) a bf16 layer in a sym8-default checkpoint (NO `.scales`
        // sidecar) legitimately loads the dense Standard arm — the builder's
        // Ok(None) semantics never even engage (the load helper keys on
        // `.scales` presence).
        let mut p: HashMap<String, MxArray> = HashMap::new();
        p.insert("x_proj.weight".into(), bf16(&[8, 32], 0.1));
        let mut proj = LinearProj::Standard(Linear::new(32, 8, Some(false)).expect("Linear::new"));
        load_linear_proj_quantized_or_bf16(
            &mut proj,
            &p,
            "x_proj",
            &HashMap::new(),
            sym8_default_plq(),
            FAMILY,
        )
        .expect("scales-less bf16 layer under a sym8 default must load dense");
        assert!(matches!(proj, LinearProj::Standard(_)));
    }

    #[test]
    fn moe_builders_reject_sym8_mode() {
        let params: HashMap<String, MxArray> = HashMap::new();
        // 3-D stacked experts have no sym8 dispatch — Err before any tensor
        // is touched.
        let err = match build_lfm2_qsl(
            &params,
            "layers.0.feed_forward.switch_mlp.gate_proj",
            &HashMap::new(),
            sym8_default_plq(),
        ) {
            Err(e) => e,
            Ok(_) => panic!("expert builder must reject sym8"),
        };
        assert!(format!("{err}").contains("sym8"));

        // Router gate: a per-layer override resolving to sym8 must Err too
        // (convert force-emits affine-8 for the gate, so this is malformed).
        let mut plq_map: HashMap<String, PerLayerQuant> = HashMap::new();
        plq_map.insert("layers.0.feed_forward.gate".into(), sym8_default_plq());
        let err = match build_lfm2_gate_ql(
            &params,
            "layers.0.feed_forward.gate",
            &plq_map,
            default_per_layer_quant(GATE_QUANT_BITS, GATE_QUANT_GROUP_SIZE, PerLayerMode::Affine),
        ) {
            Err(e) => e,
            Ok(_) => panic!("router-gate builder must reject sym8"),
        };
        assert!(format!("{err}").contains("sym8"));
    }

    #[test]
    fn packed_embedding_and_quant_info_reject_sym8() {
        // Direct: the packed-params mapper has no sym8 pack (it feeds
        // `mlx_dequantize` / `mlx_quantized_matmul`).
        let err = plq_to_packed_params(sym8_default_plq(), "embed_tokens", FAMILY)
            .expect_err("plq_to_packed_params must reject sym8");
        assert!(format!("{err}").contains("sym8"));

        // Through the embedding loader: a sym8-resolved packed embedding must
        // fail loud instead of handing mode="sym8" to MLX. Convert force-emits
        // affine-8 for the lfm2 embedding under a sym8 default, so this is
        // defense-in-depth against a malformed checkpoint.
        let mut p: HashMap<String, MxArray> = HashMap::new();
        synth_sym8_group(&mut p, "embed_tokens", 8, 32);
        let mut embedding = Embedding::new(8, 32).expect("Embedding::new");
        let err = load_embedding_affine_or_bf16(
            &mut embedding,
            &p,
            "embed_tokens",
            &HashMap::new(),
            sym8_default_plq(),
            FAMILY,
        )
        .expect_err("sym8 packed embedding must fail loud");
        assert!(format!("{err}").contains("sym8"));
    }

    /// Finding 2 (truncated sym8 group): an int8 `.weight` with NO `.scales`
    /// sidecar classifies as "not quantized", so it reaches the DENSE
    /// fallback — the dtype guard must fail loud there, never `set_weight`
    /// int8 bytes into a dense bf16 projection (shape validates, dtype does
    /// not, logits would be garbage).
    #[test]
    fn truncated_sym8_group_int8_weight_never_loads_dense() {
        let mut p: HashMap<String, MxArray> = HashMap::new();
        synth_sym8_group(&mut p, "x_proj", 8, 32);
        p.remove("x_proj.scales");

        let mut proj = LinearProj::Standard(Linear::new(32, 8, Some(false)).expect("Linear::new"));
        let err = load_linear_proj_quantized_or_bf16(
            &mut proj,
            &p,
            "x_proj",
            &HashMap::new(),
            sym8_default_plq(),
            FAMILY,
        )
        .expect_err("int8 weight without .scales must fail loud, not dense-load");
        let msg = format!("{err}");
        assert!(
            msg.contains("Int8") && msg.contains("x_proj.weight"),
            "error must name the key and the non-float dtype, got: {msg}"
        );
        assert!(
            matches!(proj, LinearProj::Standard(_)),
            "the projection must be left untouched (no dense set, no quantized install)"
        );
    }

    /// Round-2 Finding B (stripped MoE sidecars): an lfm2_moe layer whose quant
    /// sidecars were ALL removed (int8/packed `.weight`s remain, no `.scales`
    /// anywhere) classifies as dense (`moe_layer_is_quantized` false), passes
    /// the stray-`.scales` re-scan (there are none), and used to install the
    /// non-float storage through the dense router/expert setters. Both the
    /// router gate and the 3-D stacked expert projections must now fail loud
    /// at the dtype guard — never load int8 bytes into dense matmul routes.
    #[test]
    fn stripped_moe_sidecars_int8_router_and_experts_fail_loud() {
        let int8 = |shape: &[i64]| {
            let n: i64 = shape.iter().product();
            MxArray::from_float32(&vec![1.0f32; n.max(0) as usize], shape)
                .expect("from_float32")
                .astype(DType::Int8)
                .expect("astype int8")
        };
        let run = |params: &HashMap<String, MxArray>| {
            let config = tiny_moe_config(/* use_expert_bias */ false);
            let mut inner = Lfm2Inner::new(config).expect("Lfm2Inner::new");
            apply_weights(
                &mut inner,
                params,
                DEFAULT_QUANT_BITS,
                DEFAULT_QUANT_GROUP_SIZE,
                None,
                &HashMap::new(),
            )
        };

        // (a) stripped EXPERT group: int8 3-D `switch_mlp.gate_proj` stack
        // (shape [num_experts, inter, hidden]), no `.scales` anywhere → the
        // expert dtype guard must fail loud naming the key.
        let key = "layers.0.feed_forward.switch_mlp.gate_proj.weight";
        let mut params = full_bf16_moe_params();
        params.insert(key.into(), int8(&[4, 4, 4]));
        let err = run(&params).expect_err("int8 expert stack without scales must fail loud");
        let msg = format!("{err}");
        assert!(
            msg.contains("Int8") && msg.contains(key),
            "error must name the key and the non-float dtype, got: {msg}"
        );

        // (b) stripped ROUTER gate: int8 `feed_forward.gate.weight`, no
        // `.scales` anywhere → the router dtype guard must fail loud.
        let key = "layers.0.feed_forward.gate.weight";
        let mut params = full_bf16_moe_params();
        params.insert(key.into(), int8(&[4, 4]));
        let err = run(&params).expect_err("int8 router gate without scales must fail loud");
        let msg = format!("{err}");
        assert!(
            msg.contains("Int8") && msg.contains(key),
            "error must name the key and the non-float dtype, got: {msg}"
        );

        // Control: the untouched all-bf16 fixture keeps loading.
        run(&full_bf16_moe_params()).expect("all-bf16 MoE fixture must keep loading");
    }

    /// Finding 3 (metadata skew): int8 sym8 STORAGE (`.weight` int8 + f32
    /// `.scales`) whose per-layer mode resolves AFFINE must fail loud with
    /// the config-drift message — never flow into the affine builder (or,
    /// downstream, the compiled C++ path's affine quant-info registration).
    #[test]
    fn int8_storage_with_affine_metadata_fails_loud() {
        let affine_plq = default_per_layer_quant(4, 64, PerLayerMode::Affine);

        // Non-MoE seam: through `load_linear_proj_quantized_or_bf16` (the
        // `.scales`-present arm dispatches `build_non_moe_ql`).
        let mut p: HashMap<String, MxArray> = HashMap::new();
        synth_sym8_group(&mut p, "x_proj", 8, 32);
        let mut proj = LinearProj::Standard(Linear::new(32, 8, Some(false)).expect("Linear::new"));
        let err = load_linear_proj_quantized_or_bf16(
            &mut proj,
            &p,
            "x_proj",
            &HashMap::new(),
            affine_plq,
            FAMILY,
        )
        .expect_err("int8 storage resolving affine must fail loud (config drift)");
        let msg = format!("{err}");
        assert!(
            msg.contains("config drift") && msg.contains("Affine"),
            "error must carry the config-drift diagnosis and the resolved mode, got: {msg}"
        );
        assert!(
            matches!(proj, LinearProj::Standard(_)),
            "the projection must be left untouched"
        );

        // Stacked-experts seam: a 3-D int8 expert stack with affine metadata
        // must hit the same guard in `build_lfm2_qsl`, never the affine QSL
        // builder.
        let base = "layers.0.feed_forward.switch_mlp.gate_proj";
        let mut p: HashMap<String, MxArray> = HashMap::new();
        let w = MxArray::from_float32(&vec![1.0f32; 2 * 4 * 16], &[2, 4, 16])
            .expect("from_float32")
            .astype(DType::Int8)
            .expect("astype int8");
        p.insert(format!("{base}.weight"), w);
        p.insert(
            format!("{base}.scales"),
            MxArray::from_float32(&[0.01f32; 2 * 4], &[2, 4]).expect("scales"),
        );
        let err = match build_lfm2_qsl(&p, base, &HashMap::new(), affine_plq) {
            Err(e) => e,
            Ok(_) => panic!("int8 expert stack with affine metadata must fail loud"),
        };
        assert!(
            format!("{err}").contains("config drift"),
            "expert-stack skew must carry the config-drift diagnosis, got: {err}"
        );
    }

    #[test]
    fn validation_accepts_conv_depthwise_weight_without_scales() {
        // The depthwise `conv.conv.weight` is NEVER quantized: even in a fully
        // quantized checkpoint it ships as a plain bf16 `.weight` with NO
        // `.scales`. That must NOT be flagged as a stray-scales / missing-half
        // error — validation must accept it.
        let config = tiny_moe_config(true);
        let mut p = validation_scaffold();
        quantize_non_moe_scaffold(&mut p);
        insert_moe_proj(&mut p, 0, /* quantized */ true);
        insert_moe_proj(&mut p, 1, /* quantized */ true);
        // Sanity: conv.conv.weight present and plain (no scales).
        assert!(p.contains_key("layers.0.conv.conv.weight"));
        assert!(!p.contains_key("layers.0.conv.conv.scales"));
        validate_mandatory_weights(&p, &config, 2)
            .expect("plain depthwise conv weight in a quantized checkpoint must pass");
    }

    // ===== Task A: cache-accounting (packed-only resident) =====
    //
    // Every quantized lfm2 tensor class — non-MoE linears, MoE experts, AND the
    // embedding — is PACKED-only resident: none materializes a dense dequant
    // copy. So `compute_weight_bytes` must equal the packed checkpoint sum
    // exactly, with NO dense delta added.

    /// Packed checkpoint sum (= the resident footprint).
    fn packed_only_bytes(params: &HashMap<String, MxArray>) -> u64 {
        params
            .values()
            .map(|a| a.nbytes() as u64)
            .fold(0u64, |acc, v| acc.saturating_add(v))
    }

    #[test]
    fn weight_bytes_is_packed_only_for_quantized_embedding() {
        // A quantized (PACKED) embedding no longer materializes a dense bf16
        // table — `nn::Embedding::load_quantized_packed` keeps the packed
        // group, and the tied lm_head logits path uses `Embedding::as_linear`
        // (mlx_quantized_matmul). So `compute_weight_bytes` must NOT add a
        // dense-embedding delta: counted == packed.
        let mut config = tiny_moe_config(true);
        config.vocab_size = 4096;
        config.hidden_size = 256;

        // Quantize a [vocab, hidden] bf16 embedding table at 4-bit affine.
        let vocab = config.vocab_size as i64;
        let hidden = config.hidden_size as i64;
        let n = (vocab * hidden) as usize;
        let data: Vec<f32> = (0..n).map(|i| ((i % 11) as f32 - 5.0) * 0.01).collect();
        let dense_embed = MxArray::from_float32(&data, &[vocab, hidden])
            .expect("from_float32")
            .astype(DType::BFloat16)
            .expect("bf16");
        let (qw, qs, qb) = quantize_affine(&dense_embed, 64, 4);

        let mut params: HashMap<String, MxArray> = HashMap::new();
        params.insert("embed_tokens.weight".into(), qw);
        params.insert("embed_tokens.scales".into(), qs);
        params.insert("embed_tokens.biases".into(), qb);

        let packed = packed_only_bytes(&params);
        let counted = compute_weight_bytes(&params, &config);

        // The packed group is ~1/4 of the old dense table (4-bit) plus small
        // scales/biases. The resident footprint is now EXACTLY that packed sum
        // — no dense table is ever materialized.
        assert_eq!(
            counted, packed,
            "quantized PACKED embedding must be packed-only resident (no dense delta): \
             counted={counted}, packed={packed}"
        );
        // Sanity: the packed embedding is far smaller than the old dense table
        // (the ~500MB savings this change unlocks at real vocab/hidden).
        let dense_table = (vocab as u64) * (hidden as u64) * 2;
        assert!(
            counted < dense_table,
            "packed-only count ({counted}) must be well below the old dense table ({dense_table})"
        );
    }

    #[test]
    fn weight_bytes_no_dense_mlp_delta_when_num_dense_layers_positive() {
        // Two dense layers (num_dense_layers=2) whose gate/up/down_proj are
        // affine-quantized. The dense MLP is a `MLPVariant::Quantized`
        // backed by `QuantizedLinear`: its forward runs `mlx_quantized_matmul`
        // on the PACKED weight and NEVER materializes a dense `get_weight()`
        // copy. So the resident footprint of a quantized dense-MLP projection is
        // EXACTLY its packed group — no extra dense delta. With a plain bf16
        // embedding (no .scales), `compute_weight_bytes` must equal the packed
        // sum.
        let mut config = tiny_moe_config(true);
        config.num_hidden_layers = 2;
        config.hidden_size = 64;
        config.intermediate_size = Some(128);
        config.num_dense_layers = Some(2);
        // Plain (unquantized) embedding so this test isolates the dense-MLP
        // accounting.
        config.vocab_size = 32;

        let hidden = config.hidden_size as i64;
        let ff = config.intermediate_size.unwrap() as i64;

        let make_quant = |out: i64, inf: i64| {
            let n = (out * inf) as usize;
            let data: Vec<f32> = (0..n).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
            let dense = MxArray::from_float32(&data, &[out, inf])
                .expect("from_float32")
                .astype(DType::BFloat16)
                .expect("bf16");
            quantize_affine(&dense, 64, 4)
        };

        let mut params: HashMap<String, MxArray> = HashMap::new();
        // Plain bf16 embedding (no .scales).
        params.insert(
            "embed_tokens.weight".into(),
            bf16(&[config.vocab_size as i64, hidden], 0.01),
        );

        for l in 0..2 {
            for (proj, out, inf) in [
                ("gate_proj", ff, hidden),
                ("up_proj", ff, hidden),
                ("down_proj", hidden, ff),
            ] {
                let (qw, qs, qb) = make_quant(out, inf);
                let base = format!("layers.{l}.feed_forward.{proj}");
                params.insert(format!("{base}.weight"), qw);
                params.insert(format!("{base}.scales"), qs);
                params.insert(format!("{base}.biases"), qb);
            }
        }

        let packed = packed_only_bytes(&params);
        let counted = compute_weight_bytes(&params, &config);
        // Quantized dense-MLP is packed-only resident now → NO dense delta. With
        // a plain bf16 embedding the counted total is EXACTLY the packed sum.
        assert_eq!(
            counted, packed,
            "quantized dense-MLP must be packed-only resident (no dense delta): \
             counted={counted}, packed={packed}"
        );
    }

    #[test]
    fn weight_bytes_no_dense_mlp_delta_for_pure_dense_quantized_checkpoint() {
        // A PURE-DENSE (non-MoE) checkpoint with every layer's dense-MLP
        // projections affine-quantized. These are
        // `MLPVariant::Quantized` (packed-only resident, no dense `get_weight()`
        // copy), so `compute_weight_bytes` must NOT add a dense-MLP delta. With
        // a plain bf16 embedding it equals the packed sum exactly.
        let mut config = tiny_moe_config(true);
        // Make it pure-dense: clear all MoE-only fields.
        config.num_experts = None; // is_moe() == false
        config.num_experts_per_tok = None;
        config.num_dense_layers = None;
        config.intermediate_size = None;
        config.moe_intermediate_size = None;
        // Dense ff dim comes from `computed_ff_dim()`. Pin it deterministically:
        // with auto-adjust off, `computed_ff_dim() == block_ff_dim`.
        config.num_hidden_layers = 2;
        config.hidden_size = 64;
        config.block_ff_dim = 128;
        config.block_auto_adjust_ff_dim = false;
        config.vocab_size = 32;
        assert!(!config.is_moe(), "test config must be pure-dense");
        let ff = config.computed_ff_dim() as i64;
        assert_eq!(
            ff, 128,
            "computed_ff_dim must equal the pinned block_ff_dim"
        );

        let hidden = config.hidden_size as i64;

        let make_quant = |out: i64, inf: i64| {
            let n = (out * inf) as usize;
            let data: Vec<f32> = (0..n).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
            let dense = MxArray::from_float32(&data, &[out, inf])
                .expect("from_float32")
                .astype(DType::BFloat16)
                .expect("bf16");
            quantize_affine(&dense, 64, 4)
        };

        let mut params: HashMap<String, MxArray> = HashMap::new();
        // Plain bf16 embedding (no .scales) so this test isolates the dense-MLP
        // accounting across ALL layers.
        params.insert(
            "embed_tokens.weight".into(),
            bf16(&[config.vocab_size as i64, hidden], 0.01),
        );

        // Quantize the dense-MLP projections of EVERY layer.
        for l in 0..(config.num_hidden_layers as usize) {
            for (proj, out, inf) in [
                ("gate_proj", ff, hidden),
                ("up_proj", ff, hidden),
                ("down_proj", hidden, ff),
            ] {
                let (qw, qs, qb) = make_quant(out, inf);
                let base = format!("layers.{l}.feed_forward.{proj}");
                params.insert(format!("{base}.weight"), qw);
                params.insert(format!("{base}.scales"), qs);
                params.insert(format!("{base}.biases"), qb);
            }
        }

        let packed = packed_only_bytes(&params);
        let counted = compute_weight_bytes(&params, &config);
        assert_eq!(
            counted, packed,
            "quantized dense-MLP (pure-dense checkpoint) must be packed-only resident — no dense \
             delta: counted={counted}, packed={packed}"
        );
    }

    #[test]
    fn weight_bytes_equals_packed_sum_for_pure_bf16_checkpoint() {
        // No `.scales` anywhere → no dense dequant residency → the resident
        // footprint IS the packed sum. The helper must not over-count here.
        let config = tiny_moe_config(true);
        let params = full_bf16_moe_params();
        let packed = packed_only_bytes(&params);
        let counted = compute_weight_bytes(&params, &config);
        assert_eq!(
            counted, packed,
            "pure-bf16 checkpoint must count exactly the packed sum (no dense delta)"
        );
    }

    // ===== Task B: w1/w2/w3 quant-alias normalization + validation =====

    #[test]
    fn sanitize_renames_w1_quant_group_to_gate_proj() {
        // A quantized DENSE-style checkpoint ships the FFN projection under
        // `feed_forward.w1.{weight,scales,biases}`. All three must be renamed
        // to `gate_proj.*` (not just `.weight`), keeping the quant group whole.
        // Use a dense config (no MoE) so `sanitize_weights`' expert-stacking
        // pass is a no-op.
        let mut config = tiny_moe_config(true);
        config.num_experts = None; // dense: is_moe() == false
        config.num_dense_layers = None;

        let mut params: HashMap<String, MxArray> = HashMap::new();
        params.insert("model.layers.0.feed_forward.w1.weight".into(), dummy());
        params.insert("model.layers.0.feed_forward.w1.scales".into(), dummy());
        params.insert("model.layers.0.feed_forward.w1.biases".into(), dummy());

        let out = sanitize_weights(&mut params, &config).expect("sanitize");

        for suffix in ["weight", "scales", "biases"] {
            assert!(
                out.contains_key(&format!("layers.0.feed_forward.gate_proj.{suffix}")),
                "w1.{suffix} must be renamed to gate_proj.{suffix}"
            );
            assert!(
                !out.contains_key(&format!("layers.0.feed_forward.w1.{suffix}")),
                "no w1.{suffix} alias may survive sanitize"
            );
        }
        // w2 -> down_proj, w3 -> up_proj likewise (spot-check the mapping).
    }

    #[test]
    fn sanitize_renames_w2_and_w3_quant_groups() {
        let mut config = tiny_moe_config(true);
        config.num_experts = None;
        config.num_dense_layers = None;

        let mut params: HashMap<String, MxArray> = HashMap::new();
        for (alias, proj) in [("w2", "down_proj"), ("w3", "up_proj")] {
            for suffix in ["weight", "scales", "biases"] {
                params.insert(
                    format!("model.layers.1.feed_forward.{alias}.{suffix}"),
                    dummy(),
                );
                let _ = proj;
            }
        }

        let out = sanitize_weights(&mut params, &config).expect("sanitize");
        for (alias, proj) in [("w2", "down_proj"), ("w3", "up_proj")] {
            for suffix in ["weight", "scales", "biases"] {
                assert!(
                    out.contains_key(&format!("layers.1.feed_forward.{proj}.{suffix}")),
                    "{alias}.{suffix} must become {proj}.{suffix}"
                );
                assert!(
                    !out.contains_key(&format!("layers.1.feed_forward.{alias}.{suffix}")),
                    "no {alias}.{suffix} alias may survive sanitize"
                );
            }
        }
    }

    #[test]
    fn sanitize_preserves_f32_scales_only_for_int8_sym8_siblings() {
        // sanitize_weights' blanket f32->bf16 cast must EXEMPT sym8 `.scales`
        // (f32 [N] with an Int8 sibling `.weight` — the sym8 builder fail-louds
        // on bf16 scales) while still casting affine `.scales` (Uint32 packed
        // sibling) and plain f32 tensors. Mirrors the gemma4 test of the same
        // name; caught live by a real sym8 lfm2 checkpoint failing to load.
        let mut config = tiny_moe_config(true);
        config.num_experts = None; // dense: expert-stacking pass is a no-op
        config.num_dense_layers = None;

        let f32_arr =
            |len: usize, shape: &[i64]| MxArray::from_float32(&vec![0.5f32; len], shape).unwrap();
        let mut params: HashMap<String, MxArray> = HashMap::new();
        // sym8-shaped layer: int8 [N,K] weight + f32 [N] scales.
        let w_i8 = f32_arr(4 * 16, &[4, 16]).astype(DType::Int8).unwrap();
        params.insert("model.layers.1.self_attn.q_proj.weight".into(), w_i8);
        params.insert(
            "model.layers.1.self_attn.q_proj.scales".into(),
            f32_arr(4, &[4]),
        );
        // affine-shaped layer: packed uint32 weight + f32 group scales.
        let w_u32 = f32_arr(4 * 2, &[4, 2]).astype(DType::Uint32).unwrap();
        params.insert("model.layers.1.self_attn.k_proj.weight".into(), w_u32);
        params.insert(
            "model.layers.1.self_attn.k_proj.scales".into(),
            f32_arr(4, &[4, 1]),
        );
        // Plain f32 tensor — the cast the exemption must NOT disturb.
        params.insert("model.norm.weight".into(), f32_arr(16, &[16]));

        let out = sanitize_weights(&mut params, &config).expect("sanitize");
        let dt = |k: &str| out.get(k).unwrap().dtype().unwrap();
        assert_eq!(
            dt("layers.1.self_attn.q_proj.scales"),
            DType::Float32,
            "sym8 .scales (Int8 sibling weight) must stay f32"
        );
        assert_eq!(dt("layers.1.self_attn.q_proj.weight"), DType::Int8);
        assert_eq!(
            dt("layers.1.self_attn.k_proj.scales"),
            DType::BFloat16,
            "affine .scales (Uint32 sibling weight) must keep the bf16 cast"
        );
        assert_eq!(dt("norm.weight"), DType::BFloat16);
    }

    #[test]
    fn validation_rejects_orphaned_feed_forward_w1_scales() {
        // A surviving (un-renamed) `feed_forward.w1.scales` — e.g. an orphan
        // companion of a `.weight` that was never renamed — must be rejected
        // by `validate_mandatory_weights` (fail loud on unhandled alias).
        let config = tiny_moe_config(true);
        let mut p = validation_scaffold();
        insert_moe_proj(&mut p, 0, /* quantized */ true);
        insert_moe_proj(&mut p, 1, /* quantized */ true);
        // Inject an orphaned quant companion under the w1 alias.
        p.insert("layers.0.feed_forward.w1.scales".into(), dummy());
        let err = validate_mandatory_weights(&p, &config, 2)
            .expect_err("orphaned feed_forward.w1.scales must be rejected");
        let msg = format!("{err}");
        assert!(
            msg.contains("w1") && msg.contains("alias"),
            "error should name the stray w1 alias, got: {msg}"
        );
    }

    #[test]
    fn lfm_ql_qsl_and_gate_reject_plain_fp8_storage_before_packed_dispatch() {
        let stale = PerLayerQuant {
            bits: 4,
            group_size: 32,
            mode: PerLayerMode::Mxfp4,
            input_amax: None,
            layout: Default::default(),
        };
        let explicit_fp8 = PerLayerQuant {
            bits: 8,
            group_size: mlx_core::quant::fp8_weight::FP8_E4M3_GROUP_SIZE,
            mode: PerLayerMode::Fp8E4m3,
            input_amax: None,
            layout: Default::default(),
        };
        let dense_prefix = "layers.0.self_attn.q_proj";
        let dense_params = HashMap::from([
            (
                format!("{dense_prefix}.weight"),
                MxArray::from_uint8(&[0; 8], &[2, 4]).unwrap(),
            ),
            (
                format!("{dense_prefix}.scales"),
                MxArray::from_float32(&[1.0, 1.0], &[2, 1]).unwrap(),
            ),
        ]);
        let err = build_non_moe_ql(&dense_params, dense_prefix, &HashMap::new(), stale, FAMILY)
            .err()
            .expect("stale plain-FP8 LFM QL metadata must reject");
        assert!(
            err.reason.contains("plain E4M3 FP8 storage"),
            "{}",
            err.reason
        );
        let err = build_non_moe_ql(
            &dense_params,
            dense_prefix,
            &HashMap::new(),
            explicit_fp8,
            FAMILY,
        )
        .err()
        .expect("LFM plain-FP8 QL is unsupported");
        assert!(
            err.reason.contains("supported only by Qwen3.5"),
            "{}",
            err.reason
        );

        let gate_prefix = "layers.0.feed_forward.gate";
        let gate_params = HashMap::from([
            (
                format!("{gate_prefix}.weight"),
                MxArray::from_uint8(&[0; 8], &[2, 4]).unwrap(),
            ),
            (
                format!("{gate_prefix}.scales"),
                MxArray::from_float32(&[1.0, 1.0], &[2, 1]).unwrap(),
            ),
        ]);
        let err = build_lfm2_gate_ql(&gate_params, gate_prefix, &HashMap::new(), stale)
            .err()
            .expect("stale plain-FP8 LFM gate metadata must reject");
        assert!(
            err.reason.contains("plain E4M3 FP8 storage"),
            "{}",
            err.reason
        );

        let expert_prefix = "layers.0.feed_forward.experts.gate_up_proj";
        let expert_params = HashMap::from([
            (
                format!("{expert_prefix}.weight"),
                MxArray::from_uint8(&[0; 24], &[2, 3, 4]).unwrap(),
            ),
            (
                format!("{expert_prefix}.scales"),
                MxArray::from_float32(&[1.0; 6], &[2, 3, 1]).unwrap(),
            ),
        ]);
        let err = build_lfm2_qsl(&expert_params, expert_prefix, &HashMap::new(), stale)
            .err()
            .expect("stale plain-FP8 LFM QSL metadata must reject");
        assert!(
            err.reason.contains("plain E4M3 FP8 storage"),
            "{}",
            err.reason
        );
    }

    /// `parse_config` must NOT resolve the `use_block_paged_cache` default — that
    /// moved to `Lfm2Inner::load_from_dir`, keyed on the authoritative `.scales`
    /// tensor signal (not config metadata, which can diverge for checkpoints
    /// whose quantization block lacks top-level `bits`/`mode`). So parse_config
    /// leaves the field exactly as written: `None` when unset (even with a
    /// quantization block present) and explicit values pass through unchanged.
    #[test]
    fn test_parse_config_does_not_resolve_use_block_paged_default() {
        // Minimal LFM2 config body; `{extra}` is spliced in per case.
        fn config_json(extra: &str) -> String {
            format!(
                r#"{{
                    "vocab_size": 100,
                    "hidden_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "max_position_embeddings": 128,
                    "norm_eps": 1e-5,
                    "conv_bias": false,
                    "conv_L_cache": 3,
                    "block_dim": 64,
                    "block_ff_dim": 64,
                    "layer_types": ["conv", "full_attention"]{extra}
                }}"#
            )
        }

        // Unique temp dir per case; written + parsed + cleaned up. Uses only
        // std::fs + std::env::temp_dir (no tempfile dependency).
        fn parse_with(extra: &str, case: &str) -> Lfm2Config {
            let dir = std::env::temp_dir().join(format!(
                "lfm2-parse-config-test-{}-{}-{case}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0)
            ));
            fs::create_dir_all(&dir).expect("create temp dir");
            fs::write(dir.join("config.json"), config_json(extra)).expect("write config.json");
            let cfg = parse_config(&dir).expect("parse_config must succeed");
            let _ = fs::remove_dir_all(&dir);
            cfg
        }

        // A quantization block present but the flag UNSET -> parse_config leaves
        // it None (resolution is deferred to load_from_dir's `.scales` check, so
        // metadata shape — top-level bits/mode vs per-layer-only — is irrelevant
        // here and can't diverge from the registration gate).
        let cfg_q = parse_with(
            r#", "quantization": {"group_size": 32, "bits": 8, "mode": "mxfp8"}"#,
            "q",
        );
        assert_eq!(
            cfg_q.use_block_paged_cache, None,
            "parse_config must NOT resolve the default for a quantized config \
             (deferred to load_from_dir/.scales)"
        );

        // bf16 (no quantization block), unset -> None.
        let cfg_b = parse_with("", "b");
        assert_eq!(cfg_b.use_block_paged_cache, None, "bf16 + unset stays None");

        // Explicit values pass through parse_config untouched.
        let cfg_t = parse_with(r#", "use_block_paged_cache": true"#, "t");
        assert_eq!(
            cfg_t.use_block_paged_cache,
            Some(true),
            "explicit true must pass through parse_config"
        );
        let cfg_f = parse_with(r#", "use_block_paged_cache": false"#, "f");
        assert_eq!(
            cfg_f.use_block_paged_cache,
            Some(false),
            "explicit false must pass through parse_config"
        );
    }
}
