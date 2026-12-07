#[cfg(target_os = "macos")]
use mlx_core::array::{scaled_dot_product_attention, scaled_dot_product_attention_causal};
#[cfg(target_os = "macos")]
use mlx_core::transformer::kv_cache::KvBlock;
use mlx_core::{
    array::{DType, MxArray},
    models::qwen3_tts::{config::TransformerConfig, transformer::*, weights::Weights},
    nn::{LayerNorm, Linear, RMSNorm, RoPE},
    transformer::KVCache,
};
use napi::Result;

mod tests {
    use super::*;
    #[cfg(target_os = "macos")]
    use std::sync::atomic::Ordering;

    #[test]
    fn qwen3_tts_encoder_mlp_matches_exact_gelu() {
        let mut config: TransformerConfig = serde_json::from_value(
            serde_json::from_str::<serde_json::Value>(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../mlx-core/src/models/qwen3_tts/fixtures/codec.json"
            )))
            .unwrap()["encoder_config"]
                .clone(),
        )
        .unwrap();
        config.hidden_size = 2;
        config.intermediate_size = 2;
        config.num_attention_heads = 1;
        config.num_key_value_heads = 1;
        config.head_dim = 2;
        let zeros = MxArray::from_float32(&[0.; 4], &[2, 2]).unwrap();
        let identity = MxArray::from_float32(&[1., 0., 0., 1.], &[2, 2]).unwrap();
        let linear = |weight: &MxArray| {
            FastLinear::from_linear(Linear::from_weights(weight, None).unwrap()).unwrap()
        };
        let layer = DecoderLayer {
            q: linear(&zeros),
            k: linear(&zeros),
            v: linear(&zeros),
            o: linear(&zeros),
            q_norm: None,
            k_norm: None,
            norm1: Norm::Layer(LayerNorm::new(2, Some(1e-6)).unwrap()),
            norm2: Norm::Layer(LayerNorm::new(2, Some(1e-6)).unwrap()),
            gate: None,
            up: linear(&identity),
            down: linear(&identity),
            qkv: None,
            gate_up: None,
            attn_scale: None,
            mlp_scale: None,
            config,
            attention_window: None,
            rope: RoPE::new(2, Some(false), Some(10000.), None),
        };
        let input = MxArray::from_float32(&[-1., 1.], &[1, 1, 2]).unwrap();
        let output = layer
            .forward(&input, &mut AttentionState::default())
            .unwrap()
            .to_float32()
            .unwrap();
        // x + GELU(LayerNorm(x)); scalar erf reference with eps=1e-6.
        // The tanh approximation differs by ~1.53e-4 at both positions.
        for (actual, expected) in output.iter().zip([-1.158655295589131, 1.8413442044112442]) {
            assert!((f64::from(*actual) - expected).abs() < 2e-6);
        }
    }

    fn tiny_config(head_dim: i64) -> TransformerConfig {
        TransformerConfig {
            hidden_size: head_dim,
            intermediate_size: head_dim,
            num_hidden_layers: 1,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim,
            hidden_act: "silu".to_string(),
            rms_norm_eps: 1e-6,
            rope_theta: 1e6,
            max_position_embeddings: 32768,
            attention_bias: false,
            sliding_window: None,
        }
    }

    /// Layer whose attention path is exercised directly; the projection
    /// linears are placeholders never invoked by the fused helper.
    fn qk_norm_layer(c: &TransformerConfig) -> Result<DecoderLayer> {
        let zeros = MxArray::from_float32(&[0.; 4], &[2, 2])?;
        let linear = |weight: &MxArray| {
            FastLinear::from_linear(Linear::from_weights(weight, None).unwrap()).unwrap()
        };
        Ok(DecoderLayer {
            q: linear(&zeros),
            k: linear(&zeros),
            v: linear(&zeros),
            o: linear(&zeros),
            q_norm: Some(RMSNorm::new(c.head_dim as u32, Some(c.rms_norm_eps))?),
            k_norm: Some(RMSNorm::new(c.head_dim as u32, Some(c.rms_norm_eps))?),
            norm1: Norm::Rms(RMSNorm::new(c.hidden_size as u32, Some(c.rms_norm_eps))?),
            norm2: Norm::Rms(RMSNorm::new(c.hidden_size as u32, Some(c.rms_norm_eps))?),
            gate: None,
            up: linear(&zeros),
            down: linear(&zeros),
            qkv: None,
            gate_up: None,
            attn_scale: None,
            mlp_scale: None,
            config: c.clone(),
            attention_window: None,
            rope: RoPE::new(c.head_dim as i32, Some(false), Some(c.rope_theta), None),
        })
    }

    /// The fused `mlx_qk_norm_rope` dispatch must equal the op chain
    /// `rms_norm -> transpose -> rope(offset)` bit-for-bit; `forward` falls
    /// back to the chain silently on any divergence-prone contract miss, so a
    /// mismatch here would ship unnoticed. Talker/predictor geometry
    /// (16 q / 8 kv heads, D=128, theta=1e6) at prefill and decode lengths.
    #[test]
    fn qk_norm_rope_fused_matches_op_chain() -> Result<()> {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return Ok(());
        }
        let c = tiny_config(128);
        let mut layer = qk_norm_layer(&c)?;
        layer
            .q_norm
            .as_mut()
            .unwrap()
            .set_weight(&MxArray::random_normal(
                &[c.head_dim],
                1.0,
                0.25,
                Some(DType::BFloat16),
            )?)?;
        layer
            .k_norm
            .as_mut()
            .unwrap()
            .set_weight(&MxArray::random_normal(
                &[c.head_dim],
                1.0,
                0.25,
                Some(DType::BFloat16),
            )?)?;
        for t in [1i64, 2, 4, 7] {
            for position in [0i32, 1, 7, 513, 32_480] {
                let q = MxArray::random_normal(
                    &[1, t, c.num_attention_heads, c.head_dim],
                    0.0,
                    1.0,
                    Some(DType::BFloat16),
                )?;
                let k = MxArray::random_normal(
                    &[1, t, c.num_key_value_heads, c.head_dim],
                    0.0,
                    1.0,
                    Some(DType::BFloat16),
                )?;
                let (fq, fk) = layer
                    .fused_qk_norm_rope(&q, &k, position)
                    .expect("fused qk norm+rope must take this contract");
                let rq = layer.rope.forward(
                    &layer
                        .q_norm
                        .as_ref()
                        .unwrap()
                        .forward(&q)?
                        .transpose(Some(&[0, 2, 1, 3]))?,
                    Some(position),
                )?;
                let rk = layer.rope.forward(
                    &layer
                        .k_norm
                        .as_ref()
                        .unwrap()
                        .forward(&k)?
                        .transpose(Some(&[0, 2, 1, 3]))?,
                    Some(position),
                )?;
                for (name, fused, reference) in [("q", &fq, &rq), ("k", &fk, &rk)] {
                    assert_eq!(fused.dtype()?, DType::BFloat16);
                    assert_eq!(fused.shape()?.as_ref(), reference.shape()?.as_ref());
                    let a = fused.astype(DType::Float32)?.to_float32()?;
                    let b = reference.astype(DType::Float32)?.to_float32()?;
                    let mismatches = a
                        .as_ref()
                        .iter()
                        .zip(b.as_ref().iter())
                        .filter(|(x, y)| x.to_bits() != y.to_bits())
                        .count();
                    assert_eq!(
                        mismatches,
                        0,
                        "{name}: t={t} position={position}: {mismatches} of {} elements differ",
                        a.len()
                    );
                }
            }
        }
        Ok(())
    }

    /// The fused branch is selected by `forward`, not just by the helper:
    /// a gate regression (Metal probe, rope flag, eps mismatch) that silently
    /// restores the op chain must fail this test even though outputs stay
    /// bit-identical. Talker geometry (16 q / 8 kv heads, D=128).
    #[test]
    #[cfg(target_os = "macos")]
    fn forward_engages_fused_qk_norm_rope_at_model_geometry() -> Result<()> {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return Ok(());
        }
        let c = tiny_config(128);
        let mut layer = qk_norm_layer(&c)?;
        let rand =
            |shape: &[i64]| MxArray::random_normal(shape, 0.0, 1.0, Some(DType::BFloat16)).unwrap();
        layer.q = FastLinear::from_linear(Linear::from_weights(
            &rand(&[c.num_attention_heads * c.head_dim, c.hidden_size]),
            None,
        )?)?;
        layer.k = FastLinear::from_linear(Linear::from_weights(
            &rand(&[c.num_key_value_heads * c.head_dim, c.hidden_size]),
            None,
        )?)?;
        layer.v = FastLinear::from_linear(Linear::from_weights(
            &rand(&[c.num_key_value_heads * c.head_dim, c.hidden_size]),
            None,
        )?)?;
        layer.o = FastLinear::from_linear(Linear::from_weights(
            &rand(&[c.hidden_size, c.num_attention_heads * c.head_dim]),
            None,
        )?)?;
        layer.up = FastLinear::from_linear(Linear::from_weights(
            &rand(&[c.intermediate_size, c.hidden_size]),
            None,
        )?)?;
        layer.down = FastLinear::from_linear(Linear::from_weights(
            &rand(&[c.hidden_size, c.intermediate_size]),
            None,
        )?)?;
        let before = FUSED_QK_NORM_ROPE_CALLS.load(Ordering::Relaxed);
        let mut state = AttentionState::default();
        layer.forward(&rand(&[1, 7, c.hidden_size]), &mut state)?; // prefill
        layer.forward(&rand(&[1, 1, c.hidden_size]), &mut state)?; // decode row
        assert_eq!(
            FUSED_QK_NORM_ROPE_CALLS.load(Ordering::Relaxed) - before,
            2,
            "forward must take the fused qk norm+rope branch for this contract"
        );
        Ok(())
    }

    /// The causal SDPA fast path must reproduce the explicit `[n, total]`
    /// causal mask `forward` used to build for every prefill, including the
    /// kv-longer-than-q continuation shape (codec/text prefix resident in
    /// cache). Covers both production geometries: talker/predictor at D=128
    /// and the codec encoder at D=64. The masked and causal calls dispatch
    /// different kernel families, so bf16 outputs may differ by rounding;
    /// compare in f32 against a bf16-scaled bound (one ulp near |x|=4 is
    /// 0.03125) instead of an absolute f32 epsilon a single ulp exceeds.
    #[test]
    #[cfg(target_os = "macos")]
    fn causal_sdpa_matches_explicit_mask() -> Result<()> {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return Ok(());
        }
        for (hq, hk, d) in [(16i64, 8i64, 128i64), (8, 8, 64)] {
            let scale = (d as f64).powf(-0.5);
            for (previous, n) in [(0i64, 7), (33, 5)] {
                let total = previous + n;
                let q = MxArray::random_normal(&[1, hq, n, d], 0.0, 1.0, Some(DType::BFloat16))?;
                let k =
                    MxArray::random_normal(&[1, hk, total, d], 0.0, 1.0, Some(DType::BFloat16))?;
                let v =
                    MxArray::random_normal(&[1, hk, total, d], 0.0, 1.0, Some(DType::BFloat16))?;
                let mut data = vec![0f32; (n * total) as usize];
                for row in 0..n {
                    for col in 0..total {
                        if col > previous + row {
                            data[(row * total + col) as usize] = f32::NEG_INFINITY;
                        }
                    }
                }
                let mask = MxArray::from_float32(&data, &[n, total])?.astype(DType::BFloat16)?;
                let masked =
                    scaled_dot_product_attention(&q, &k, &v, scale, Some(&mask))?.to_float32()?;
                let causal =
                    scaled_dot_product_attention_causal(&q, &k, &v, scale)?.to_float32()?;
                let worst = masked
                    .as_ref()
                    .iter()
                    .zip(causal.as_ref().iter())
                    .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
                    .fold(0f32, f32::max);
                assert!(
                    worst <= 0.03125,
                    "hq={hq} d={d} previous={previous} n={n}: causal SDPA diverges from explicit mask by {worst}"
                );
            }
        }
        Ok(())
    }

    fn bits_equal(a: &MxArray, b: &MxArray) -> Result<bool> {
        if a.shape()?.as_ref() != b.shape()?.as_ref() {
            return Ok(false);
        }
        let a = a.astype(DType::Float32)?.to_float32()?;
        let b = b.astype(DType::Float32)?.to_float32()?;
        Ok(a.as_ref()
            .iter()
            .zip(b.as_ref().iter())
            .all(|(x, y)| x.to_bits() == y.to_bits()))
    }

    /// `store_block` replaced `update_and_fetch` at the layer's KV append;
    /// both are documented byte-identical and this replays the TTS decode
    /// shapes through both caches: 1-row talker appends, the predictor's
    /// `reset_keep_capacity` refill cycle, and the codec's `retain_recent`
    /// trim (the [B,T,H,D]-transposed `v` view matches the forward's). The
    /// `kv_store_rows` dispatch count additionally proves the fused store
    /// engaged for these geometries — on a contract miss `store_block` falls
    /// back to the same `update_and_fetch` it is compared against, which
    /// would otherwise pass green while shipping the port as dead code.
    #[test]
    #[cfg(target_os = "macos")]
    fn kv_store_block_decode_matches_slice_update() -> Result<()> {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return Ok(());
        }
        fn block(b: i64, h: i64, d: i64, t: i64) -> Result<(MxArray, MxArray)> {
            let keys = MxArray::random_normal(&[b, h, t, d], 0.0, 1.0, Some(DType::BFloat16))?;
            let values = MxArray::random_normal(&[b, t, h, d], 0.0, 1.0, Some(DType::BFloat16))?
                .transpose(Some(&[0, 2, 1, 3]))?;
            Ok((keys, values))
        }
        fn append(sliced: &mut KVCache, stored: &mut KVCache, t: i64) -> Result<()> {
            let (keys, values) = block(1, 8, 128, t)?;
            sliced.update_and_fetch(&keys, &values)?;
            stored.store_block(&KvBlock::Bf16 { keys, values })?;
            Ok(())
        }
        let mut sliced = KVCache::new();
        let mut stored = KVCache::new();
        unsafe { mlx_sys::mlx_test_kquant_counting(true) };
        append(&mut sliced, &mut stored, 4)?; // prefill
        for _ in 0..3 {
            append(&mut sliced, &mut stored, 1)?; // talker/codec decode rows
        }
        // Predictor: same cache rewritten from offset 0 each frame.
        sliced.reset_keep_capacity();
        stored.reset_keep_capacity();
        for _ in 0..2 {
            append(&mut sliced, &mut stored, 15)?;
            sliced.reset_keep_capacity();
            stored.reset_keep_capacity();
        }
        // Codec: rows beyond the window are dropped between appends.
        for _ in 0..3 {
            append(&mut sliced, &mut stored, 1)?;
            sliced.retain_recent(6)?;
            stored.retain_recent(6)?;
        }
        // Store evaluations are lazy; eval both buffers before counting.
        let keys = stored.keys_ref().unwrap().clone();
        let values = stored.values_ref().unwrap().clone();
        MxArray::eval_arrays(&[&keys, &values])?;
        let stores = unsafe { mlx_sys::mlx_test_kquant_family_count(c"kv_store_rows".as_ptr()) };
        unsafe { mlx_sys::mlx_test_kquant_counting(false) };
        assert_eq!(stores, 9, "every append must dispatch one KvStoreRows");
        assert_eq!(sliced.get_offset(), stored.get_offset());
        assert_eq!(sliced.capacity()?, stored.capacity()?);
        for (name, a, b) in [
            ("keys", sliced.keys_ref(), stored.keys_ref()),
            ("values", sliced.values_ref(), stored.values_ref()),
        ] {
            match (a, b) {
                (Some(a), Some(b)) => assert!(bits_equal(a, b)?, "{name} buffers differ"),
                _ => panic!("{name} buffer presence differs"),
            }
        }
        Ok(())
    }

    /// `generate` reserves the talker KV bound before the loop; reservation
    /// changes only spare capacity, so a reserved cache must produce
    /// bit-identical layer outputs whether primed empty or live.
    #[test]
    fn reserve_does_not_change_talker_decode() -> Result<()> {
        let mut c = tiny_config(4);
        c.hidden_size = 16;
        c.intermediate_size = 16;
        c.num_attention_heads = 2;
        c.num_key_value_heads = 2;
        let rand =
            |shape: &[i64]| MxArray::random_normal(shape, 0.0, 1.0, Some(DType::Float32)).unwrap();
        let fl = |shape: &[i64]| {
            FastLinear::from_linear(Linear::from_weights(&rand(shape), None).unwrap()).unwrap()
        };
        let layer = DecoderLayer {
            q: fl(&[8, 16]),
            k: fl(&[8, 16]),
            v: fl(&[8, 16]),
            o: fl(&[16, 8]),
            q_norm: Some(RMSNorm::new(4, Some(1e-6))?),
            k_norm: Some(RMSNorm::new(4, Some(1e-6))?),
            norm1: Norm::Rms(RMSNorm::new(16, Some(1e-6))?),
            norm2: Norm::Rms(RMSNorm::new(16, Some(1e-6))?),
            gate: Some(fl(&[16, 16])),
            up: fl(&[16, 16]),
            down: fl(&[16, 16]),
            qkv: None,
            gate_up: None,
            attn_scale: None,
            mlp_scale: None,
            config: c,
            attention_window: None,
            rope: RoPE::new(4, Some(false), Some(1e6), None),
        };
        let prompt = rand(&[1, 5, 16]);
        let steps: Vec<MxArray> = (0..8).map(|_| rand(&[1, 1, 16])).collect();
        let bound = 5 + steps.len() as i64;

        let mut plain = AttentionState::default();
        // Small growth step so reserving past the first allocation exercises
        // the live-buffer grow, the path a prefix-cache hit takes.
        let mut reserved_empty = AttentionState {
            kv: KVCache::with_growth_step(4)?,
            position: 0,
        };
        reserved_empty.kv.reserve(bound)?;
        let mut reserved_live = AttentionState {
            kv: KVCache::with_growth_step(4)?,
            position: 0,
        };

        let reference = layer.forward(&prompt, &mut plain)?;
        assert!(bits_equal(
            &layer.forward(&prompt, &mut reserved_empty)?,
            &reference
        )?);
        assert!(bits_equal(
            &layer.forward(&prompt, &mut reserved_live)?,
            &reference
        )?);
        reserved_live.kv.reserve(bound)?;
        assert!(reserved_empty.kv.capacity()? >= bound);
        assert!(reserved_live.kv.capacity()? >= bound);

        for (i, step) in steps.iter().enumerate() {
            let expected = layer.forward(step, &mut plain)?;
            for (name, state) in [("empty", &mut reserved_empty), ("live", &mut reserved_live)] {
                let actual = layer.forward(step, state)?;
                assert!(bits_equal(&actual, &expected)?, "{name} step {i}");
                assert_eq!(
                    state.kv.get_offset(),
                    plain.kv.get_offset(),
                    "{name} step {i}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn talker_fused_plan_matches_decoder_forward_and_head() -> Result<()> {
        use std::collections::HashMap;
        let c = TransformerConfig {
            hidden_size: 128,
            intermediate_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 32,
            hidden_act: "silu".to_string(),
            rms_norm_eps: 1e-6,
            rope_theta: 1e6,
            max_position_embeddings: 256,
            attention_bias: false,
            sliding_window: None,
        };
        let vocab = 64i64;
        let make_bf16 = |shape: &[i64], seed: f32| -> MxArray {
            let n: i64 = shape.iter().product();
            let data: Vec<f32> = (0..n)
                .map(|i| ((i as f32 + seed) * 0.13).sin() * 0.1)
                .collect();
            let a = MxArray::from_float32(&data, shape)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            a.eval();
            a
        };
        let make_norm = |dim: i64, seed: f32| -> MxArray {
            let data: Vec<f32> = (0..dim)
                .map(|i| 0.9 + ((i as f32 + seed) * 0.07).cos() * 0.1)
                .collect();
            let a = MxArray::from_float32(&data, &[dim])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            a.eval();
            a
        };
        let mut tensors = HashMap::new();
        for l in 0..c.num_hidden_layers {
            let p = format!("talker.model.layers.{l}");
            let s = (l as f32 + 1.0) * 10.0;
            tensors.insert(
                format!("{p}.input_layernorm.weight"),
                make_norm(c.hidden_size, s),
            );
            tensors.insert(
                format!("{p}.post_attention_layernorm.weight"),
                make_norm(c.hidden_size, s + 1.0),
            );
            tensors.insert(
                format!("{p}.self_attn.q_proj.weight"),
                make_bf16(
                    &[c.num_attention_heads * c.head_dim, c.hidden_size],
                    s + 2.0,
                ),
            );
            tensors.insert(
                format!("{p}.self_attn.k_proj.weight"),
                make_bf16(
                    &[c.num_key_value_heads * c.head_dim, c.hidden_size],
                    s + 3.0,
                ),
            );
            tensors.insert(
                format!("{p}.self_attn.v_proj.weight"),
                make_bf16(
                    &[c.num_key_value_heads * c.head_dim, c.hidden_size],
                    s + 4.0,
                ),
            );
            tensors.insert(
                format!("{p}.self_attn.o_proj.weight"),
                make_bf16(
                    &[c.hidden_size, c.num_attention_heads * c.head_dim],
                    s + 5.0,
                ),
            );
            tensors.insert(
                format!("{p}.self_attn.q_norm.weight"),
                make_norm(c.head_dim, s + 6.0),
            );
            tensors.insert(
                format!("{p}.self_attn.k_norm.weight"),
                make_norm(c.head_dim, s + 7.0),
            );
            tensors.insert(
                format!("{p}.mlp.gate_proj.weight"),
                make_bf16(&[c.intermediate_size, c.hidden_size], s + 8.0),
            );
            tensors.insert(
                format!("{p}.mlp.up_proj.weight"),
                make_bf16(&[c.intermediate_size, c.hidden_size], s + 9.0),
            );
            tensors.insert(
                format!("{p}.mlp.down_proj.weight"),
                make_bf16(&[c.hidden_size, c.intermediate_size], s + 10.0),
            );
        }
        tensors.insert(
            "talker.model.norm.weight".into(),
            make_norm(c.hidden_size, 99.0),
        );
        tensors.insert(
            "talker.codec_head.weight".into(),
            make_bf16(&[vocab, c.hidden_size], 123.0),
        );
        let weights = Weights::from_tensors_for_test(tensors);
        let head = weights.linear("talker.codec_head")?;
        let eager = Decoder::load(&weights, "talker.model", &c, true, false)?;
        let fused =
            Decoder::load_talker_deferred(&weights, "talker.model", "talker.codec_head", &c)?;
        assert!(fused.has_fused_plan());
        assert_eq!(fused.eager_layer_count(), 0);
        assert_eq!(fused.extra_weight_bytes()?, 0);
        assert!(eager.extra_weight_bytes()? > 0);

        // Exercise prefix KV prefill, body prefill, and 3 decode steps.
        let prefix = make_bf16(&[1, 3, c.hidden_size], 200.0);
        let body = make_bf16(&[1, 4, c.hidden_size], 210.0);
        let dec0 = make_bf16(&[1, 1, c.hidden_size], 220.0);
        let dec1 = make_bf16(&[1, 1, c.hidden_size], 230.0);

        let mut e_state = eager.state();
        let mut f_state = fused.state();
        assert_eq!(f_state.len(), c.num_hidden_layers);
        eager.prefill_kv(&prefix, &mut e_state)?;
        fused.prefill_kv(&prefix, &mut f_state)?;

        for (idx, step) in [&body, &dec0, &dec1].iter().enumerate() {
            let (eh, el) = eager.forward_step_with_logits(step, &mut e_state, Some(&head), true)?;
            let (fh, fl) = fused.forward_step_with_logits(step, &mut f_state, None, true)?;
            assert_eq!(eh.shape()?.as_ref(), fh.shape()?.as_ref());
            assert_eq!(el.shape()?.as_ref(), fl.shape()?.as_ref());
            for (label, a, b) in [("hidden", &fh, &eh), ("logits", &fl, &el)] {
                let av = a.astype(DType::Float32)?.to_float32_vec()?;
                let bv = b.astype(DType::Float32)?.to_float32_vec()?;
                let max_diff = av
                    .iter()
                    .zip(&bv)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 0.03,
                    "step {idx} {label}: fused vs eager max_diff={max_diff}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn talker_fused_plan_honors_bounded_kv_reservation_and_growth_step() -> Result<()> {
        use std::collections::HashMap;
        let c = TransformerConfig {
            hidden_size: 64,
            intermediate_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            hidden_act: "silu".to_string(),
            rms_norm_eps: 1e-6,
            rope_theta: 1e6,
            max_position_embeddings: 2048,
            attention_bias: false,
            sliding_window: None,
        };
        let vocab = 32i64;
        let make_bf16 = |shape: &[i64], seed: f32| -> MxArray {
            let n: i64 = shape.iter().product();
            let data: Vec<f32> = (0..n)
                .map(|i| ((i as f32 + seed) * 0.13).sin() * 0.1)
                .collect();
            let a = MxArray::from_float32(&data, shape)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            a.eval();
            a
        };
        let make_norm = |dim: i64, seed: f32| -> MxArray {
            let data: Vec<f32> = (0..dim)
                .map(|i| 0.9 + ((i as f32 + seed) * 0.07).cos() * 0.1)
                .collect();
            let a = MxArray::from_float32(&data, &[dim])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            a.eval();
            a
        };
        let mut tensors = HashMap::new();
        for l in 0..c.num_hidden_layers {
            let p = format!("talker.model.layers.{l}");
            let s = (l as f32 + 1.0) * 10.0;
            tensors.insert(
                format!("{p}.input_layernorm.weight"),
                make_norm(c.hidden_size, s),
            );
            tensors.insert(
                format!("{p}.post_attention_layernorm.weight"),
                make_norm(c.hidden_size, s + 1.0),
            );
            tensors.insert(
                format!("{p}.self_attn.q_proj.weight"),
                make_bf16(
                    &[c.num_attention_heads * c.head_dim, c.hidden_size],
                    s + 2.0,
                ),
            );
            tensors.insert(
                format!("{p}.self_attn.k_proj.weight"),
                make_bf16(
                    &[c.num_key_value_heads * c.head_dim, c.hidden_size],
                    s + 3.0,
                ),
            );
            tensors.insert(
                format!("{p}.self_attn.v_proj.weight"),
                make_bf16(
                    &[c.num_key_value_heads * c.head_dim, c.hidden_size],
                    s + 4.0,
                ),
            );
            tensors.insert(
                format!("{p}.self_attn.o_proj.weight"),
                make_bf16(
                    &[c.hidden_size, c.num_attention_heads * c.head_dim],
                    s + 5.0,
                ),
            );
            tensors.insert(
                format!("{p}.self_attn.q_norm.weight"),
                make_norm(c.head_dim, s + 6.0),
            );
            tensors.insert(
                format!("{p}.self_attn.k_norm.weight"),
                make_norm(c.head_dim, s + 7.0),
            );
            tensors.insert(
                format!("{p}.mlp.gate_proj.weight"),
                make_bf16(&[c.intermediate_size, c.hidden_size], s + 8.0),
            );
            tensors.insert(
                format!("{p}.mlp.up_proj.weight"),
                make_bf16(&[c.intermediate_size, c.hidden_size], s + 9.0),
            );
            tensors.insert(
                format!("{p}.mlp.down_proj.weight"),
                make_bf16(&[c.hidden_size, c.intermediate_size], s + 10.0),
            );
        }
        tensors.insert(
            "talker.model.norm.weight".into(),
            make_norm(c.hidden_size, 99.0),
        );
        tensors.insert(
            "talker.codec_head.weight".into(),
            make_bf16(&[vocab, c.hidden_size], 123.0),
        );
        let weights = Weights::from_tensors_for_test(tensors);
        let fused =
            Decoder::load_talker_deferred(&weights, "talker.model", "talker.codec_head", &c)?;
        assert!(fused.has_fused_plan());

        // 1. Empty-cache bounded reservation + custom growth_step (512 > C++ 256 chunk).
        let growth_step = 512usize;
        let bound = 512i64;
        let mut states = fused.state();
        for s in &mut states {
            s.kv = KVCache::with_growth_step(growth_step)?;
            s.kv.reserve(bound)?;
            assert_eq!(s.pending_rows(), bound);
            assert_eq!(s.kv.capacity()?, 0);
        }

        // First step with prompt_len = 250 (< C++ default 256 chunk) must allocate
        // >= bound (512) up front and clear pending_rows.
        let prompt = make_bf16(&[1, 250, c.hidden_size], 200.0);
        let (_, _) = fused.forward_step_with_logits(&prompt, &mut states, None, true)?;
        for s in &states {
            assert_eq!(s.kv.capacity()?, bound);
            assert_eq!(s.pending_rows(), 0);
            assert_eq!(s.kv.get_offset(), 250);
        }

        // Decode across the 256-row default chunk boundary with zero reallocations.
        for step in 0..10 {
            let tok = make_bf16(&[1, 1, c.hidden_size], 300.0 + step as f32);
            let (_, _) = fused.forward_step_with_logits(&tok, &mut states, None, true)?;
            for s in &states {
                assert_eq!(
                    s.kv.capacity()?,
                    bound,
                    "step {step} within reserved horizon must not reallocate KV"
                );
                assert_eq!(s.kv.get_offset(), 251 + step);
            }
        }

        // Fill right up to `bound` (260 + 252 = 512): still zero reallocations.
        let fill = make_bf16(&[1, 252, c.hidden_size], 400.0);
        let (_, _) = fused.forward_step_with_logits(&fill, &mut states, None, true)?;
        for s in &states {
            assert_eq!(s.kv.capacity()?, bound);
            assert_eq!(s.kv.get_offset(), 512);
        }

        // Exceeding `bound` (512 -> 513) must grow by `growth_step` (512 -> 1024),
        // not by C++'s 256-row default chunk (768).
        let overflow_tok = make_bf16(&[1, 1, c.hidden_size], 500.0);
        let (_, _) = fused.forward_step_with_logits(&overflow_tok, &mut states, None, true)?;
        for s in &states {
            assert_eq!(
                s.kv.capacity()?,
                bound + growth_step as i64,
                "growth past reserved horizon must advance by KVCache::growth_step"
            );
            assert_eq!(s.kv.get_offset(), 513);
        }

        // 2. Live-cache reservation (PrefixCache::prepare path): prefill a short
        //    prefix into default 256-row buffers, then `reserve(512)` grows once
        //    before decode and stays at 512 across subsequent steps.
        let mut live_states = fused.state();
        let prefix = make_bf16(&[1, 8, c.hidden_size], 600.0);
        fused.prefill_kv(&prefix, &mut live_states)?;
        for s in &live_states {
            assert_eq!(s.kv.capacity()?, 256);
            assert_eq!(s.kv.get_offset(), 8);
        }
        for s in &mut live_states {
            s.kv.reserve(512)?;
            assert_eq!(s.kv.capacity()?, 512);
        }
        let body = make_bf16(&[1, 250, c.hidden_size], 610.0);
        let (_, _) = fused.forward_step_with_logits(&body, &mut live_states, None, true)?;
        for s in &live_states {
            assert_eq!(s.kv.capacity()?, 512);
            assert_eq!(s.kv.get_offset(), 258);
        }
        Ok(())
    }

    #[test]
    fn sliding_window_fast_path_matches_explicit_mask() -> Result<()> {
        struct ResetTf32;
        impl Drop for ResetTf32 {
            fn drop(&mut self) {
                mlx_core::array::set_thread_tf32(None);
            }
        }
        // Force true f32 on NAX GPUs (M5+) so M > 1 GEMM/SDPA matches M == 1
        // GEMV without 11-bit TF32 input truncation.
        mlx_core::array::set_thread_tf32(Some(false));
        let _reset = ResetTf32;

        let mut c = tiny_config(16);
        c.hidden_size = 32;
        c.intermediate_size = 32;
        c.num_attention_heads = 2;
        c.num_key_value_heads = 2;
        c.sliding_window = Some(6);
        let rand = |shape: &[i64], seed: f32| {
            let n: i64 = shape.iter().product();
            let v: Vec<f32> = (0..n)
                .map(|i| ((i as f32 + seed) * 0.21).sin() * 0.25)
                .collect();
            MxArray::from_float32(&v, shape).unwrap()
        };
        let fl = |shape: &[i64], seed: f32| {
            FastLinear::from_linear(Linear::from_weights(&rand(shape, seed), None).unwrap())
                .unwrap()
        };
        let make_layer = |window: Option<usize>| -> Result<DecoderLayer> {
            Ok(DecoderLayer {
                q: fl(&[32, 32], 1.0),
                k: fl(&[32, 32], 2.0),
                v: fl(&[32, 32], 3.0),
                o: fl(&[32, 32], 4.0),
                q_norm: None,
                k_norm: None,
                norm1: Norm::Rms(RMSNorm::new(32, Some(1e-6))?),
                norm2: Norm::Rms(RMSNorm::new(32, Some(1e-6))?),
                gate: Some(fl(&[32, 32], 5.0)),
                up: fl(&[32, 32], 6.0),
                down: fl(&[32, 32], 7.0),
                qkv: None,
                gate_up: None,
                attn_scale: None,
                mlp_scale: None,
                config: c.clone(),
                attention_window: window,
                rope: RoPE::new(16, Some(false), Some(1e6), None),
            })
        };
        // Windowed decoder across total <= window (1..=6) and total > window (7..10).
        let windowed = Decoder {
            layers: vec![make_layer(Some(6))?, make_layer(Some(6))?],
            num_layers: 2,
            norm: Some(RMSNorm::new(32, Some(1e-6))?),
            fused_plan: None,
            dtype: DType::Float32,
        };
        let full_seq = rand(&[1, 10, 32], 11.0);
        let full_out = windowed
            .forward(&full_seq, &mut windowed.state())?
            .to_float32_vec()?;

        let mut chunked_state = windowed.state();
        let mut parts = Vec::new();
        let mut at = 0i64;
        for chunk in [2i64, 1, 3, 1, 3] {
            let out =
                windowed.forward(&full_seq.slice_axis(1, at, at + chunk)?, &mut chunked_state)?;
            parts.extend(out.to_float32_vec()?);
            at += chunk;
        }
        assert_eq!(parts.len(), full_out.len());
        let max_diff = parts
            .iter()
            .zip(&full_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "sliding-window chunked vs full max_diff={max_diff}"
        );
        Ok(())
    }

    #[test]
    fn sliding_window_multi_chunk_deferred_compaction_matches_full() -> Result<()> {
        struct ResetTf32;
        impl Drop for ResetTf32 {
            fn drop(&mut self) {
                mlx_core::array::set_thread_tf32(None);
            }
        }
        mlx_core::array::set_thread_tf32(Some(false));
        let _reset = ResetTf32;

        let mut c = tiny_config(16);
        c.hidden_size = 32;
        c.intermediate_size = 32;
        c.num_attention_heads = 2;
        c.num_key_value_heads = 2;
        c.sliding_window = Some(6);
        let rand = |shape: &[i64], seed: f32| {
            let n: i64 = shape.iter().product();
            let v: Vec<f32> = (0..n)
                .map(|i| ((i as f32 + seed) * 0.17).sin() * 0.2)
                .collect();
            MxArray::from_float32(&v, shape).unwrap()
        };
        let fl = |shape: &[i64], seed: f32| {
            FastLinear::from_linear(Linear::from_weights(&rand(shape, seed), None).unwrap())
                .unwrap()
        };
        let make_layer = || -> Result<DecoderLayer> {
            Ok(DecoderLayer {
                q: fl(&[32, 32], 1.0),
                k: fl(&[32, 32], 2.0),
                v: fl(&[32, 32], 3.0),
                o: fl(&[32, 32], 4.0),
                q_norm: None,
                k_norm: None,
                norm1: Norm::Rms(RMSNorm::new(32, Some(1e-6))?),
                norm2: Norm::Rms(RMSNorm::new(32, Some(1e-6))?),
                gate: Some(fl(&[32, 32], 5.0)),
                up: fl(&[32, 32], 6.0),
                down: fl(&[32, 32], 7.0),
                qkv: None,
                gate_up: None,
                attn_scale: None,
                mlp_scale: None,
                config: c.clone(),
                attention_window: Some(6),
                rope: RoPE::new(16, Some(false), Some(1e6), None),
            })
        };
        let windowed = Decoder {
            layers: vec![make_layer()?],
            num_layers: 1,
            norm: Some(RMSNorm::new(32, Some(1e-6))?),
            fused_plan: None,
            dtype: DType::Float32,
        };

        // Total length 160 crosses window(6) + SLIDING_TRIM_SLACK(128) = 134,
        // exercising both deferred slicing (offset > window, < 134) and compaction (>= 134).
        let total_len = 160i64;
        let full_seq = rand(&[1, total_len, 32], 29.0);
        let full_out = windowed
            .forward(&full_seq, &mut windowed.state())?
            .to_float32_vec()?;

        let mut chunked_state = windowed.state();
        let mut parts = Vec::new();
        let mut at = 0i64;
        let mut saw_deferred = false;
        let mut saw_compacted = false;
        let pattern = [4i64, 8, 2, 6];
        let mut idx = 0usize;
        while at < total_len {
            let chunk = pattern[idx % pattern.len()].min(total_len - at);
            idx += 1;
            let prev_off = chunked_state[0].kv.get_offset();
            let out =
                windowed.forward(&full_seq.slice_axis(1, at, at + chunk)?, &mut chunked_state)?;
            parts.extend(out.to_float32_vec()?);
            let cur_off = chunked_state[0].kv.get_offset();
            if cur_off > 6 {
                saw_deferred = true;
            }
            if prev_off > 6 && cur_off == 5 {
                saw_compacted = true;
            }
            at += chunk;
        }
        assert!(
            saw_deferred,
            "multi-frame chunks should defer retain_recent"
        );
        assert!(
            saw_compacted,
            "multi-frame chunks must compact back to window-1 past window + slack"
        );
        assert_eq!(parts.len(), full_out.len());
        let max_diff = parts
            .iter()
            .zip(&full_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "deferred-compaction multi-chunk vs full max_diff={max_diff}"
        );
        Ok(())
    }
}
