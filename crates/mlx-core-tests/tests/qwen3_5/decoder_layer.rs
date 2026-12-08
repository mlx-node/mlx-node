pub(crate) use mlx_core::models::qwen3_5::decoder_layer::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quantized_linear::{MLPVariant, QuantizedLinear};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::attention::{
    AttentionMask, PagedPass, PagedWaveLane, Qwen3_5Attention, RopeMode,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::config::{Qwen3_5Config, Qwen35MoeParams};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::gated_delta_net::GatedDeltaNet;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::gdn_blob::{GdnWaveCells, gdn_wave_layer};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::layer_cache::Qwen3_5LayerCache;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::sparse_moe::SparseMoeBlock;
#[allow(unused_imports)]
pub(crate) use mlx_core::nn::RMSNorm;
#[allow(unused_imports)]
pub(crate) use mlx_core::transformer::MLP;
#[allow(unused_imports)]
pub(crate) use mlx_core::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter;
#[allow(unused_imports)]
pub(crate) use mlx_core::transformer::paged_kv_cache_adapter::SeqId;

mod tests {
    use super::*;

    #[test]
    fn test_compute_layer_kinds_dense_qwen35_default_interval() {
        // Default `full_attention_interval = 4` makes layer 3, 7, 11,
        // ... full-attention; everything else is GDN.
        let n = 12usize;
        let kinds = compute_layer_kinds(n, |i| (i + 1) % 4 != 0);

        let mut paged_idx = 0u32;
        #[allow(clippy::needless_range_loop)]
        for i in 0..n {
            let expected_full = (i + 1).is_multiple_of(4);
            match kinds[i] {
                Qwen3_5LayerKind::Linear => {
                    assert!(!expected_full, "layer {i} should be Linear");
                }
                Qwen3_5LayerKind::FullAttentionPaged { paged_idx: pidx } => {
                    assert!(expected_full, "layer {i} should be FullAttentionPaged");
                    assert_eq!(pidx, paged_idx, "paged_idx mismatch at layer {i}");
                    paged_idx += 1;
                }
            }
        }
        // 12/4 = 3 full attention layers expected
        assert_eq!(paged_idx, 3);
    }

    #[test]
    fn test_compute_layer_kinds_all_linear() {
        // full_attention_interval <= 0 → all linear
        let n = 5usize;
        let kinds = compute_layer_kinds(n, |_| true);
        for k in &kinds {
            assert!(matches!(k, Qwen3_5LayerKind::Linear));
        }
    }

    #[test]
    fn test_compute_layer_kinds_all_full_attention() {
        // is_linear always false → all paged
        let n = 4usize;
        let kinds = compute_layer_kinds(n, |_| false);
        for (i, k) in kinds.iter().enumerate() {
            match k {
                Qwen3_5LayerKind::FullAttentionPaged { paged_idx } => {
                    assert_eq!(*paged_idx, i as u32);
                }
                _ => panic!("expected FullAttentionPaged at {i}"),
            }
        }
    }

    #[test]
    fn forward_batched_flat_routes_linear_and_full_masks() {
        let cfg = Qwen3_5Config {
            rope_scaling: None,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            vocab_size: 32,
            hidden_size: 64,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 128,
            rms_norm_eps: 1e-6,
            head_dim: 16,
            tie_word_embeddings: true,
            attention_bias: false,
            max_position_embeddings: 128,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 2,
            linear_num_value_heads: 4,
            linear_num_key_heads: 2,
            linear_key_head_dim: 16,
            linear_value_head_dim: 16,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 2,
            partial_rotary_factor: 0.5,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
        };
        let mut linear_layer = DecoderLayer::new(&cfg, 0).unwrap();
        let mut full_layer = DecoderLayer::new(&cfg, 1).unwrap();
        assert!(linear_layer.is_linear());
        assert!(!full_layer.is_linear());

        // set_rope_mode is a no-op on linear layers and updates full layers.
        linear_layer.set_rope_mode(RopeMode::Temporal);
        full_layer.set_rope_mode(RopeMode::Temporal);

        let x_data: Vec<f32> = (0..(2 * 4 * 64))
            .map(|i| ((i as f32) * 0.031).sin() * 0.2)
            .collect();
        let x = MxArray::from_float32(&x_data, &[2, 4, 64]).unwrap();
        let linear_mask = MxArray::from_int32(&[1, 1, 1, 0, 1, 1, 1, 1], &[2, 4])
            .unwrap()
            .greater(&MxArray::scalar_int(0).unwrap())
            .unwrap();

        let mut linear_cache = Qwen3_5LayerCache::new_linear();
        let mut full_cache = Qwen3_5LayerCache::new_full_attention();
        let out_lin = linear_layer
            .forward_batched_flat(
                &x,
                None,
                Some(&linear_mask),
                Some(&[3, 4]),
                Some(&mut linear_cache),
                None,
            )
            .unwrap();
        let out_full = full_layer
            .forward_batched_flat(&out_lin, None, None, None, Some(&mut full_cache), None)
            .unwrap();
        assert_eq!(out_full.shape().unwrap().as_ref(), &[2, 4, 64]);
        assert_eq!(full_cache.as_kv_cache_mut().unwrap().get_offset(), 4);
    }
}
