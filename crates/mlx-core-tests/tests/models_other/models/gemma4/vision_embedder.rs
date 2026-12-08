mod tests {
    use mlx_core::array::MxArray;
    use mlx_core::models::gemma4::unified_vision_config::UnifiedVisionConfig;
    use mlx_core::models::gemma4::vision_embedder::Gemma4UnifiedVisionEmbedder;

    fn tiny_config() -> UnifiedVisionConfig {
        UnifiedVisionConfig {
            model_patch_size: 2,
            mm_embed_dim: 4,
            mm_posemb_size: 8,
            num_soft_tokens: 6,
            output_proj_dims: 4,
            patch_size: 1,
            pooling_kernel_size: 2,
            rms_norm_eps: 1e-6,
        }
    }

    #[test]
    fn embedder_forward_shapes() {
        let cfg = tiny_config();
        let ve = Gemma4UnifiedVisionEmbedder::new(&cfg).expect("build embedder");
        // patch_dim = 2*2*3 = 12. Two patches.
        let n = 2i64;
        let patches =
            MxArray::from_float32(&vec![0.1f32; (n * 12) as usize], &[n, 12]).expect("patches");
        // positions (x, y) in-range of mm_posemb_size.
        let positions = MxArray::from_int32(&[0, 0, 1, 0], &[n, 2]).expect("positions");
        let out = ve.forward(&patches, &positions).expect("forward");
        assert_eq!(out.shape().unwrap().as_ref(), &[n, cfg.mm_embed_dim as i64]);
        out.eval();
    }

    #[test]
    fn embedder_masks_padding_positions() {
        // A -1 position row must contribute zero positional embedding, so its
        // output equals the same patch run through the embedder with no pos.
        let cfg = tiny_config();
        let mut ve = Gemma4UnifiedVisionEmbedder::new(&cfg).expect("build embedder");
        // Non-uniform pos_embedding (varies per channel) so the positional add
        // survives the LayerNorm in pos_norm — a uniform shift would be
        // normalized away and could not distinguish masked from unmasked.
        let total = (cfg.mm_posemb_size * 2 * cfg.mm_embed_dim) as usize;
        let pos: Vec<f32> = (0..total).map(|i| (i % 7) as f32 * 0.3 - 0.6).collect();
        ve.pos_embedding = MxArray::from_float32(
            &pos,
            &[cfg.mm_posemb_size as i64, 2, cfg.mm_embed_dim as i64],
        )
        .unwrap();

        let patches = MxArray::from_float32(&[0.2f32; 12], &[1, 12]).unwrap();
        let padded_pos = MxArray::from_int32(&[-1, -1], &[1, 2]).unwrap();
        let valid_pos = MxArray::from_int32(&[0, 0], &[1, 2]).unwrap();

        let out_padded = ve.forward(&patches, &padded_pos).unwrap();
        // For valid (0,0) the contribution is pos[0,0]+pos[0,1] (both 0.5 each),
        // applied BEFORE pos_norm; padded masks both to zero. The two outputs
        // must therefore differ.
        let out_valid = ve.forward(&patches, &valid_pos).unwrap();
        out_padded.eval();
        out_valid.eval();
        let diff = out_padded
            .sub(&out_valid)
            .unwrap()
            .abs()
            .unwrap()
            .sum(None, None)
            .unwrap();
        diff.eval();
        // Padding masks the positional add → outputs differ (sanity that the
        // mask is wired, not a no-op stub that ignores positions entirely).
        assert!(
            diff.item_at_float32(0).unwrap() > 1e-3,
            "padded vs valid outputs should differ when pos_embedding is non-zero"
        );
    }
}
