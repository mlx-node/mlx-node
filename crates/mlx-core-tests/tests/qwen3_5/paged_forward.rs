pub(crate) use mlx_core::models::qwen3_5::paged_forward::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::array::MxArray;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::governor::governor::Reservation;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::vision::VisionMerge;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quantized_linear::LinearProj;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::attention::PagedPass;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::decoder_layer::{
    DecoderLayer, LayerResidual, Qwen3_5LayerKind,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2_state::paged::PagedAnchor;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::draft_context::DraftContextWindow;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::layer_cache::Qwen3_5LayerCache;
#[allow(unused_imports)]
pub(crate) use mlx_core::nn::{Embedding, RMSNorm};
#[allow(unused_imports)]
pub(crate) use mlx_core::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter;
#[allow(unused_imports)]
pub(crate) use std::ops::Range;
#[allow(unused_imports)]
pub(crate) use std::sync::atomic::{AtomicBool, Ordering};
#[allow(unused_imports)]
pub(crate) use std::time::Instant;

#[path = "paged_forward_moe_tests.rs"]
mod paged_forward_moe_tests;
#[cfg(target_os = "macos")]
mod wave_tests;

mod gdn_checkpoint_tests {
    use super::{gdn_checkpoint_target, media_prefill_ranges, paged_prefill_ranges};

    fn assert_contiguous_cover(ranges: &[std::ops::Range<usize>], suffix_len: usize) {
        let mut cursor = 0;
        for range in ranges {
            assert_eq!(range.start, cursor, "range gap or overlap at {cursor}");
            assert!(range.end > range.start, "ranges must be non-empty");
            cursor = range.end;
        }
        assert_eq!(cursor, suffix_len);
    }

    #[test]
    fn checkpoint_target_matches_largest_reusable_block_boundary() {
        assert_eq!(gdn_checkpoint_target(37, 0, 16), Some(32));
        assert_eq!(gdn_checkpoint_target(33, 0, 16), Some(32));
        assert_eq!(gdn_checkpoint_target(32, 0, 16), Some(16));
        assert_eq!(gdn_checkpoint_target(17, 0, 16), Some(16));
        assert_eq!(gdn_checkpoint_target(37, 16, 16), Some(32));
        assert_eq!(gdn_checkpoint_target(37, 32, 16), None);
        assert_eq!(gdn_checkpoint_target(37, 33, 16), None);
        assert_eq!(gdn_checkpoint_target(32, 16, 16), None);
        assert_eq!(gdn_checkpoint_target(16, 16, 16), None);
        assert_eq!(gdn_checkpoint_target(16, 0, 16), None);
        assert_eq!(gdn_checkpoint_target(1, 0, 16), None);
        assert_eq!(gdn_checkpoint_target(0, 0, 16), None);
        assert_eq!(gdn_checkpoint_target(37, 0, 0), None);

        // These block-aligned boundaries are the three costly rollback cases
        // observed in the live agent trace.
        assert_eq!(gdn_checkpoint_target(41_216, 0, 16), Some(41_200));
        assert_eq!(gdn_checkpoint_target(45_360, 0, 16), Some(45_344));
        assert_eq!(gdn_checkpoint_target(47_488, 0, 16), Some(47_472));
    }

    #[test]
    fn prefill_ranges_split_at_checkpoint_inside_chunk() {
        let non_aligned_target = gdn_checkpoint_target(37, 0, 16);
        let ranges = paged_prefill_ranges(
            37,
            2048,
            &non_aligned_target
                .map(|v| v as usize)
                .into_iter()
                .collect::<Vec<_>>(),
        );
        assert_eq!(ranges, vec![0..32, 32..37]);
        assert_contiguous_cover(&ranges, 37);

        let aligned_target = gdn_checkpoint_target(32, 0, 16);
        let ranges = paged_prefill_ranges(
            32,
            2048,
            &aligned_target
                .map(|v| v as usize)
                .into_iter()
                .collect::<Vec<_>>(),
        );
        assert_eq!(ranges, vec![0..16, 16..32]);
        assert_contiguous_cover(&ranges, 32);

        // Cached prefix 16, full prompt 37: checkpoint 32 is suffix offset 16.
        let ranges = paged_prefill_ranges(21, 2048, &[16]);
        assert_eq!(ranges, vec![0..16, 16..21]);
        assert_contiguous_cover(&ranges, 21);
    }

    /// A ladder puts several boundaries inside one chunk. Every rung must end
    /// up a chunk edge, otherwise the snapshot for it is never taken.
    #[test]
    fn prefill_ranges_split_at_every_ladder_rung() {
        let ranges = paged_prefill_ranges(4080, 8192, &[64, 256, 1024, 4080]);
        assert_eq!(ranges, vec![0..64, 64..256, 256..1024, 1024..4080]);
        assert_contiguous_cover(&ranges, 4080);
    }

    #[test]
    fn prefill_ranges_keep_existing_chunk_boundary() {
        let ranges = paged_prefill_ranges(2053, 2048, &[2048]);
        assert_eq!(ranges, vec![0..2048, 2048..2053]);
        assert_contiguous_cover(&ranges, 2053);
    }

    #[test]
    fn prefill_ranges_cover_suffix_without_checkpoint() {
        let ranges = paged_prefill_ranges(5000, 2048, &[]);
        assert_eq!(ranges, vec![0..2048, 2048..4096, 4096..5000]);
        assert_contiguous_cover(&ranges, 5000);
    }

    /// A media prefill runs in chunks of at most the active backend step
    /// (2,048 on Metal/Splash, 4,096 on CUDA), never the whole suffix.
    #[test]
    fn media_prefill_runs_in_step_sized_chunks() {
        if mlx_core::array::paged_prefill_chunk_size() != 0 {
            return;
        }
        let step = mlx_paged_attn::prefill_plan::max_prefill_rows(
            mlx_core::accelerator::cuda_ops_available(),
        ) as usize;
        let expected_chunks = 49_152usize.div_ceil(step) + (50_000 - 49_152usize).div_ceil(step);
        let ranges = media_prefill_ranges(50_000, &[49_152], 0);
        assert_eq!(ranges.len(), expected_chunks);
        assert!(ranges.iter().all(|range| range.len() <= step), "{ranges:?}");
        assert!(ranges.iter().any(|range| range.end == 49_152));
        assert_contiguous_cover(&ranges, 50_000);
    }
}

mod rope_offset_tests {
    //! Model-free coverage for the paged scalar-offset RoPE position helper.
    //!
    //! The cross-turn image-decode fix decouples the rotation position from the
    //! physical KV slot: image prefill compresses ~hundreds of placeholder
    //! tokens into far fewer M-RoPE positions, so a warm-continuation turn must
    //! rotate its queries at `physical_slot + cached_rope_deltas` (the delta is
    //! negative) while K/V still writes at the physical slot. These tests pin
    //! that arithmetic — including the cast-before-add type-safety guard — and
    //! the text-turn identity (`delta == 0`) that keeps text decode
    //! byte-identical. They construct no model, so they run on any host.

    use super::{paged_rope_offset, rope_delta_for_paged_turn};

    #[test]
    fn live_continuation_preserves_image_delta() {
        // A live continuation re-attends the image request's physically-resident
        // compressed-position K/V, so the negative delta MUST survive to keep the
        // text suffix rotating at the compressed position.
        assert_eq!(rope_delta_for_paged_turn(Some(-726), true), Some(-726));
        // Suffix at physical slot 754 then rotates at the compressed position 28.
        let delta = rope_delta_for_paged_turn(Some(-726), true).unwrap_or(0);
        assert_eq!(paged_rope_offset(754, delta), 28);
    }

    #[test]
    fn cold_start_clears_delta() {
        // A fresh/miss turn (no reused prefix) carries no cross-turn delta.
        assert_eq!(rope_delta_for_paged_turn(Some(-726), false), None);
        assert_eq!(rope_delta_for_paged_turn(None, false), None);
    }

    #[test]
    fn non_live_prefix_cache_hit_clears_stale_image_delta() {
        // Regression: a prior image turn leaves a stale negative delta on the
        // shared model. A later TEXT request that merely HITS the cross-request
        // prefix cache (cached_prefix_len > 0) is NOT a live image continuation
        // (continued_live_prefix == false) — its restored blocks can only be the
        // pure-text prefix. The stale delta must be dropped so text rotates at
        // the raw physical slot, NOT at physical + stale_negative_delta.
        let stale_image_delta = Some(-726);
        let after_text_hit = rope_delta_for_paged_turn(stale_image_delta, false);
        assert_eq!(after_text_hit, None);
        assert_eq!(paged_rope_offset(42, after_text_hit.unwrap_or(0)), 42);
    }

    #[test]
    fn text_turn_zero_delta_is_identity() {
        // Text-only turns store delta 0 -> the rotation offset equals the
        // physical KV slot exactly, keeping text decode byte-identical.
        assert_eq!(paged_rope_offset(0, 0), 0);
        assert_eq!(paged_rope_offset(42, 0), 42);
        assert_eq!(paged_rope_offset(1_000_000, 0), 1_000_000);
    }

    #[test]
    fn image_turn_negative_delta_shifts_offset_down() {
        // An image turn compressing ~754 placeholder tokens to ~28 M-RoPE
        // positions stores delta = 28 - 754 = -726. Decode at physical slot
        // 754 must rotate at the compressed position 28, NOT 754; the next
        // physical slot (755) rotates at 29.
        let delta = -726;
        assert_eq!(paged_rope_offset(754, delta), 28);
        assert_eq!(paged_rope_offset(755, delta), 29);
    }

    #[test]
    fn offset_casts_to_i32_before_adding_negative_delta() {
        // Type-safety guard: the cast to i32 happens BEFORE the add, so a small
        // physical position with a large negative delta yields a negative i32
        // rather than wrapping a u32 subtraction. In practice the physical
        // position always exceeds |delta| on a warm continuation, but the
        // helper must not underflow if it ever did not.
        assert_eq!(paged_rope_offset(10, -726), -716);
        // Physical position equal to |delta| collapses to exactly 0.
        assert_eq!(paged_rope_offset(726, -726), 0);
    }

    #[test]
    fn resetting_delta_to_zero_restores_physical_offset() {
        // Round-trip of the stored cross-turn delta: applying a negative delta
        // shifts the offset, and clearing it back to 0 (a fresh text turn /
        // `Option::unwrap_or(0)`) restores the physical position unchanged.
        let physical = 800;
        let with_image_delta = paged_rope_offset(physical, -726);
        assert_eq!(with_image_delta, 74);
        let after_reset = paged_rope_offset(physical, 0);
        assert_eq!(after_reset, physical as i32);
    }
}

mod last_row_projection_tests {
    use super::*;
    #[test]
    fn retained_prefill_seed_and_logits_match_full_projection() {
        let input = MxArray::from_float32(
            &(0..19 * 128)
                .map(|i| (i as f32 * 0.017).sin())
                .collect::<Vec<_>>(),
            &[1, 19, 128],
        )
        .unwrap()
        .astype(mlx_core::array::DType::BFloat16)
        .unwrap();
        let mut norm = RMSNorm::new(128, Some(1e-6)).unwrap();
        norm.set_weight(
            &norm
                .get_weight()
                .astype(mlx_core::array::DType::BFloat16)
                .unwrap(),
        )
        .unwrap();
        let mut embed = Embedding::new(64, 128).unwrap();
        embed
            .set_weight(
                &embed
                    .get_weight()
                    .astype(mlx_core::array::DType::BFloat16)
                    .unwrap(),
            )
            .unwrap();
        let full_hidden = norm.forward(&input).unwrap();
        let expected_hidden = full_hidden.slice_axis(1, 18, 19).unwrap();
        let (logits, hidden) =
            project_last_token_logits_with_full_hidden(&input, &norm, &None, &embed, Some(1))
                .unwrap();
        let expected_logits = embed
            .as_linear(&expected_hidden)
            .unwrap()
            .squeeze(Some(&[0, 1]))
            .unwrap();
        assert_eq!(hidden.shape().unwrap().as_ref(), [1, 1, 128]);
        assert_eq!(
            hidden
                .astype(mlx_core::array::DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .as_ref(),
            expected_hidden
                .astype(mlx_core::array::DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .as_ref()
        );
        let actual = logits
            .astype(mlx_core::array::DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let expected = expected_logits
            .astype(mlx_core::array::DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let scale = expected.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
        let error = actual
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            error <= scale * 0.01,
            "prefill head error {error} scale {scale}"
        );
    }
}

mod pass_sizing_tests {
    use super::*;

    const L: Qwen3_5LayerKind = Qwen3_5LayerKind::Linear;
    const A: Qwen3_5LayerKind = Qwen3_5LayerKind::FullAttentionPaged { paged_idx: 0 };

    fn rates(linear: Option<f64>, attention: Option<f64>) -> PassRates {
        PassRates {
            linear_ms: linear,
            attention_ms: attention,
            rows: 2048,
            pairs: 0,
        }
    }

    /// Layers are added while their estimates fit the budget; a pass runs
    /// at least one, never past the launch's last; a layer with no
    /// estimate runs alone. The 27B's grid at 24K (46 ms linear, 101 ms
    /// attention) in 100 ms passes is [L L] [L] [A].
    /// Mutations, each → red: zero layers when the first does not fit; the
    /// layer that overruns the budget is added.
    #[test]
    fn a_pass_takes_the_layers_that_fit() {
        let kinds = [L, L, L, A, L, L, L, A];
        let known = rates(Some(46.0), Some(101.0));
        assert_eq!(pass_layers(&kinds, 0, 100.0, &known), 2);
        assert_eq!(pass_layers(&kinds, 2, 100.0, &known), 1);
        assert_eq!(pass_layers(&kinds, 3, 100.0, &known), 1);
        assert_eq!(pass_layers(&kinds, 0, 1000.0, &known), 8);
        assert_eq!(pass_layers(&kinds, 7, 1000.0, &known), 1);
        assert_eq!(pass_layers(&kinds, 0, 0.0, &known), 1);
        let unknown = rates(Some(46.0), None);
        assert_eq!(pass_layers(&kinds, 0, 1000.0, &unknown), 3);
        assert_eq!(pass_layers(&kinds, 3, 1000.0, &unknown), 1);
        assert_eq!(pass_layers(&kinds, 0, 1000.0, &rates(None, None)), 1);
    }

    /// The passes a launch takes on the 27B's grid (L L L A x 16) at a
    /// 100 ms budget, from `rates`, when its layers really take `linear`
    /// and `attention` ms.
    fn passes_of_a_launch(mut rates: PassRates, linear: f64, attention: f64) -> Vec<usize> {
        let kinds: Vec<Qwen3_5LayerKind> = (0..64)
            .map(|layer| if (layer + 1) % 4 == 0 { A } else { L })
            .collect();
        let mut passes = Vec::new();
        let mut from = 0;
        while from < kinds.len() {
            let layers = pass_layers(&kinds, from, 100.0, &rates);
            let attention_layers = kinds[from..from + layers]
                .iter()
                .filter(|kind| !matches!(kind, Qwen3_5LayerKind::Linear))
                .count();
            let linear_layers = layers - attention_layers;
            rates.observe(
                linear_layers,
                attention_layers,
                linear_layers as f64 * linear + attention_layers as f64 * attention,
            );
            passes.push(layers);
            from += layers;
        }
        passes
    }

    /// A 20-row launch at 24K whose 64 layers take 40 ms in all runs in one
    /// pass after a 2048-row launch at 22K (46 ms linear, 101 ms
    /// attention): its numbers scale down too.
    /// Mutation: the numbers scale up only → red ([2, 1, 1, 60]).
    #[test]
    fn a_short_launch_after_a_deep_one_runs_in_one_pass() {
        let deep = PassRates {
            linear_ms: Some(46.0),
            attention_ms: Some(101.0),
            rows: 2048,
            pairs: mlx_core::engine::scheduler::dense_attention_pairs(22_000, 2048),
        };
        let passes = passes_of_a_launch(deep.for_launch(24_000, 20), 0.6, 0.7);
        assert_eq!(passes, vec![64]);
        let deeper = passes_of_a_launch(deep.for_launch(24_000, 2048), 46.0, 101.0);
        assert!(deeper.len() > 30, "{deeper:?}");
    }

    #[test]
    fn verify_submit_decode_cadence_feeds_deep_models_without_breaking_eight_layer_waves() {
        let on_8: Vec<usize> = (0..8)
            .filter(|&layer| {
                should_submit_verify_layer_with_early(VerifySubmit::Decode, layer, 8, 4)
            })
            .collect();
        assert_eq!(on_8, vec![0, 1, 2, 3]);

        let on_64: Vec<usize> = (0..64)
            .filter(|&layer| {
                should_submit_verify_layer_with_early(VerifySubmit::Decode, layer, 64, 4)
            })
            .collect();
        assert_eq!(on_64, vec![0, 1, 2, 3, 11, 19, 27, 35, 43, 51, 59]);

        let early_zero: Vec<usize> = (0..64)
            .filter(|&layer| {
                should_submit_verify_layer_with_early(VerifySubmit::Decode, layer, 64, 0)
            })
            .collect();
        assert!(early_zero.is_empty());

        let every_8: Vec<usize> = (0..8)
            .filter(|&layer| {
                should_submit_verify_layer_with_early(VerifySubmit::EveryLayer, layer, 8, 4)
            })
            .collect();
        assert_eq!(every_8, vec![0, 1, 2, 3, 4, 5, 6]);
    }

    /// A launch starts from the last launch's numbers scaled by rows and
    /// by attention pairs; a pass of linear layers sets the linear number,
    /// one with attention the attention number net of its linear layers.
    #[test]
    fn launch_rates_scale_up_and_passes_measure_them() {
        let last = PassRates {
            linear_ms: Some(40.0),
            attention_ms: Some(80.0),
            rows: 1024,
            pairs: mlx_core::engine::scheduler::dense_attention_pairs(0, 1024),
        };
        let next = last.for_launch(1024, 2048);
        assert_eq!(next.linear_ms, Some(80.0));
        let pairs = mlx_core::engine::scheduler::dense_attention_pairs(1024, 2048) as f64
            / mlx_core::engine::scheduler::dense_attention_pairs(0, 1024) as f64;
        assert_eq!(next.attention_ms, Some(80.0 * pairs));
        let smaller = next.for_launch(3072, 16);
        assert_eq!(smaller.linear_ms, Some(80.0 * 16.0 / 2048.0));
        let mut measured = rates(None, None);
        measured.observe(2, 0, 90.0);
        assert_eq!(measured.linear_ms, Some(45.0));
        measured.observe(1, 1, 145.0);
        assert_eq!(measured.attention_ms, Some(100.0));
    }
}

mod paged_prefill_layer_submit_tests {
    use super::{
        PAGED_PREFILL_LAYER_SUBMITS, maybe_submit_paged_prefill_layer,
        maybe_submit_paged_prefill_layer_with_interval, should_submit_paged_prefill_layer,
    };
    use mlx_core::array::MxArray;
    use napi::Result;

    fn prefill_submits() -> u64 {
        PAGED_PREFILL_LAYER_SUBMITS.with(std::cell::Cell::get)
    }

    #[test]
    fn layer_submit_boundary_rules() {
        // Non-positive interval disables periodic submission.
        for interval in [0, -1, -8] {
            for layer_idx in 0..16 {
                assert!(
                    !should_submit_paged_prefill_layer(layer_idx, 16, interval),
                    "interval={interval} must never submit at layer {layer_idx}"
                );
            }
        }

        // Standard 64-layer chunk with interval=8 submits at 7,15,...,55 and
        // skips the final layer 63 (`next == layers_end`).
        let fired: Vec<usize> = (0..64)
            .filter(|&layer_idx| should_submit_paged_prefill_layer(layer_idx, 64, 8))
            .collect();
        assert_eq!(fired, vec![7, 15, 23, 31, 39, 47, 55]);

        // Exact-multiple single pass/chunk (`layers_end == interval`) skips its
        // final layer because pass-pause / end_launch immediately follows.
        assert!(!should_submit_paged_prefill_layer(7, 8, 8));
        assert!(!should_submit_paged_prefill_layer(8, 8, 8));

        // Partial pass `4..16` with interval=8 submits only at layer 7, skipping 15.
        let pass_fired: Vec<usize> = (4..16)
            .filter(|&layer_idx| should_submit_paged_prefill_layer(layer_idx, 16, 8))
            .collect();
        assert_eq!(pass_fired, vec![7]);

        // Interval=1 submits every interior layer and skips the last.
        let every_fired: Vec<usize> = (0..4)
            .filter(|&layer_idx| should_submit_paged_prefill_layer(layer_idx, 4, 1))
            .collect();
        assert_eq!(every_fired, vec![0, 1, 2]);
    }

    #[test]
    fn maybe_submit_paged_prefill_layer_respects_boundaries() -> Result<()> {
        let a = MxArray::from_float32(&[1.0], &[1])?;
        let b = MxArray::from_float32(&[2.0], &[1])?;

        // interval = 0: never submits.
        let before = prefill_submits();
        for layer_idx in 0..16 {
            let lazy = a.add(&b)?;
            maybe_submit_paged_prefill_layer_with_interval(layer_idx, 16, 0, &lazy)?;
        }
        assert_eq!(prefill_submits() - before, 0);

        // next == layers_end (8 == 8): skipped.
        let before = prefill_submits();
        for layer_idx in 0..8 {
            let lazy = a.add(&b)?;
            maybe_submit_paged_prefill_layer_with_interval(layer_idx, 8, 8, &lazy)?;
        }
        assert_eq!(prefill_submits() - before, 0);

        // 24 layers with interval = 8: fires at layer 7 and 15, skips layer 23.
        let before = prefill_submits();
        let mut acc = a.clone();
        for layer_idx in 0..24 {
            acc = acc.add(&b)?;
            maybe_submit_paged_prefill_layer_with_interval(layer_idx, 24, 8, &acc)?;
        }
        assert_eq!(prefill_submits() - before, 2);
        acc.eval();
        assert_eq!(acc.to_float32()?.as_ref(), &[49.0]);

        // Wrapper skips the sole/final layer regardless of env interval.
        let before = prefill_submits();
        let lazy = a.add(&b)?;
        maybe_submit_paged_prefill_layer(0, 1, &lazy)?;
        assert_eq!(prefill_submits() - before, 0);
        Ok(())
    }
}

mod cuda_dflash2_verify_tests {
    use std::sync::{Arc, Mutex};

    use mlx_paged_attn::metal::MetalDtype;
    use mlx_paged_attn::{BlockAllocator, LayerKVPool, PageLayout, PagedAttentionConfig};

    use super::*;
    use mlx_core::array::DType;
    use mlx_core::models::qwen3_5::config::Qwen3_5Config;
    use mlx_core::models::qwen3_5::decoder_layer::AttentionType;
    use mlx_core::models::qwen3_5::gated_delta_net::GdnLayerTape;
    use mlx_core::models::qwen3_5::gdn_blob::GdnStateBlobs;
    use mlx_core::models::qwen3_5::model::Qwen35Inner;

    const BLOCK_SIZE: u32 = 16;
    const CONTEXT_WINDOW: u32 = 128;
    const VOCAB_SIZE: i32 = 64;
    const VERIFY_ROWS: usize = 8;
    const TAPS: [usize; 2] = [1, 3];

    fn cuda_only_host() -> bool {
        mlx_core::accelerator::cuda_ops_available()
            && !mlx_core::engine::persistence::compiled_forward_backend_available()
    }

    fn tiny_bf16_model(seed: u64, tiled: bool) -> Result<Qwen35Inner> {
        // SAFETY: deterministic seed for test weight construction.
        unsafe { mlx_sys::mlx_seed(seed) };
        let cfg = Qwen3_5Config {
            vocab_size: VOCAB_SIZE,
            hidden_size: 128,
            num_layers: 4,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 256,
            rms_norm_eps: 1e-6,
            head_dim: 128,
            tie_word_embeddings: true,
            attention_bias: false,
            max_position_embeddings: 512,
            pad_token_id: 0,
            eos_token_id: 1,
            bos_token_id: 2,
            linear_num_value_heads: 4,
            linear_num_key_heads: 2,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 4,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: Some(BLOCK_SIZE),
            n_mtp_layers: 0,
            qwen35_gguf_gdn_layout: tiled.then(|| "tiled".to_string()),
            kv_format: Some("bf16".to_string()),
            rope_scaling: None,
        };
        let mut inner = Qwen35Inner::new(cfg)?;
        let cast = |a: &MxArray| a.astype(DType::BFloat16);
        let w = inner.embedding.get_weight();
        inner.embedding.set_weight(&cast(&w)?)?;
        let w = inner.final_norm.get_weight();
        inner.final_norm.set_weight(&cast(&w)?)?;
        if let Some(head) = inner.lm_head.as_mut() {
            let w = head.get_weight();
            head.set_weight(&cast(&w)?, "lm_head")?;
        }
        for layer in inner.layers.iter_mut() {
            let w = layer.get_input_layernorm_weight();
            layer.set_input_layernorm_weight(&cast(&w)?, DType::BFloat16)?;
            let w = layer.get_post_attention_layernorm_weight();
            layer.set_post_attention_layernorm_weight(&cast(&w)?, DType::BFloat16)?;
            match &mut layer.attn {
                AttentionType::Linear(gdn) => {
                    let w = gdn.get_dt_bias();
                    gdn.set_dt_bias(&cast(&w)?);
                    let w = gdn.get_a_log();
                    gdn.set_a_log(&cast(&w)?)?;
                    let w = gdn.get_in_proj_qkvz_weight();
                    gdn.set_in_proj_qkvz_weight(&cast(&w)?)?;
                    let w = gdn.get_in_proj_ba_weight();
                    gdn.set_in_proj_ba_weight(&cast(&w)?)?;
                    let w = gdn.get_conv1d_weight();
                    gdn.set_conv1d_weight(&cast(&w)?, DType::BFloat16)?;
                    let w = gdn.get_norm_weight();
                    gdn.set_norm_weight(&cast(&w)?, DType::BFloat16)?;
                    let w = gdn.get_out_proj_weight();
                    gdn.set_out_proj_weight(&cast(&w)?)?;
                    assert_eq!(
                        gdn.deferred_verify_refusal(),
                        None,
                        "tiny BF16 CUDA GDN layer must satisfy deferred verify contract"
                    );
                }
                AttentionType::Full(attn) => {
                    let w = attn.get_q_proj_weight();
                    attn.set_q_proj_weight(&cast(&w)?)?;
                    let w = attn.get_k_proj_weight();
                    attn.set_k_proj_weight(&cast(&w)?)?;
                    let w = attn.get_v_proj_weight();
                    attn.set_v_proj_weight(&cast(&w)?)?;
                    let w = attn.get_o_proj_weight();
                    attn.set_o_proj_weight(&cast(&w)?)?;
                    let w = attn.get_q_norm_weight();
                    attn.set_q_norm_weight(&cast(&w)?, DType::BFloat16)?;
                    let w = attn.get_k_norm_weight();
                    attn.set_k_norm_weight(&cast(&w)?, DType::BFloat16)?;
                }
            }
            if let Some(mlp) = layer.mlp.as_dense_mut() {
                let w = mlp.get_gate_proj_weight();
                mlp.set_gate_proj_weight(&cast(&w)?)?;
                let w = mlp.get_up_proj_weight();
                mlp.set_up_proj_weight(&cast(&w)?)?;
                let w = mlp.get_down_proj_weight();
                mlp.set_down_proj_weight(&cast(&w)?)?;
            }
        }
        Ok(inner)
    }

    fn make_adapter(num_blocks: u32) -> Result<PagedKVCacheAdapter> {
        let cfg = PagedAttentionConfig {
            block_size: BLOCK_SIZE,
            num_kv_heads: 2,
            head_size: 128,
            num_layers: 1,
            gpu_memory_mb: 256,
            max_seq_len: Some(num_blocks * BLOCK_SIZE),
            max_batch_size: Some(4),
        };
        let pool = Arc::new(
            LayerKVPool::new_with_layout(
                cfg,
                num_blocks,
                num_blocks,
                MetalDtype::BFloat16,
                PageLayout::default(),
            )
            .map_err(Error::from_reason)?,
        );
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(
            num_blocks, num_blocks, BLOCK_SIZE,
        )));
        PagedKVCacheAdapter::new(allocator, pool, BLOCK_SIZE).map_err(Error::from_reason)
    }

    fn fresh_caches(kinds: &[Qwen3_5LayerKind]) -> Vec<Qwen3_5LayerCache> {
        kinds
            .iter()
            .map(|kind| match kind {
                Qwen3_5LayerKind::Linear => Qwen3_5LayerCache::new_linear(),
                Qwen3_5LayerKind::FullAttentionPaged { .. } => {
                    Qwen3_5LayerCache::new_full_attention()
                }
            })
            .collect()
    }

    fn prefill_seq(
        model: &mut Qwen35Inner,
        adapter: &mut PagedKVCacheAdapter,
        seq: u32,
        tokens: &[u32],
    ) -> Result<Vec<Qwen3_5LayerCache>> {
        let mut caches = fresh_caches(&model.layer_kinds);
        adapter.begin_request(seq).map_err(Error::from_reason)?;
        adapter
            .allocate_suffix_blocks(tokens.len() as u32)
            .map_err(Error::from_reason)?;
        adapter.record_tokens(tokens).map_err(Error::from_reason)?;
        let chunk = run_paged_prefill_one_chunk_tapped(
            tokens,
            0,
            &model.embedding,
            &mut model.layers,
            &mut caches,
            &model.layer_kinds,
            adapter,
            None,
            None,
            0,
            &[],
            ChunkOutput::Read,
        )?;
        chunk.eval_roots("cuda_dflash2_prefill")?;
        adapter
            .eval_pending_pool_writes()
            .map_err(Error::from_reason)?;
        Ok(caches)
    }

    fn to_f32_vec(arr: &MxArray) -> Result<Vec<f32>> {
        let f = arr.astype(DType::Float32)?;
        f.eval();
        let vals = f.to_float32()?.to_vec();
        for (i, &v) in vals.iter().enumerate() {
            assert!(v.is_finite(), "non-finite value at index {i}: {v}");
        }
        Ok(vals)
    }

    fn assert_arrays_close(tag: &str, got: &MxArray, want: &MxArray, tol: f32) -> Result<()> {
        assert_eq!(
            got.shape()?.as_ref(),
            want.shape()?.as_ref(),
            "{tag}: shape mismatch"
        );
        let g = to_f32_vec(got)?;
        let w = to_f32_vec(want)?;
        let mut worst = 0.0f32;
        let mut worst_idx = 0usize;
        for (i, (&x, &y)) in g.iter().zip(&w).enumerate() {
            let d = (x - y).abs();
            if d > worst {
                worst = d;
                worst_idx = i;
            }
        }
        assert!(
            worst <= tol,
            "{tag}: max_abs_diff={worst:.6} > tol={tol:.6} at idx {worst_idx} (got={}, want={})",
            g[worst_idx],
            w[worst_idx]
        );
        Ok(())
    }

    fn assert_linear_states_close(
        tag: &str,
        got: &[Qwen3_5LayerCache],
        want: &[Qwen3_5LayerCache],
        tol: f32,
    ) -> Result<()> {
        assert_eq!(got.len(), want.len());
        for (layer, (gc, wc)) in got.iter().zip(want).enumerate() {
            let (Qwen3_5LayerCache::Linear(ga), Qwen3_5LayerCache::Linear(wa)) = (gc, wc) else {
                continue;
            };
            assert_arrays_close(
                &format!("{tag} layer {layer} conv"),
                ga.get(0).expect("got conv"),
                wa.get(0).expect("want conv"),
                tol,
            )?;
            assert_arrays_close(
                &format!("{tag} layer {layer} recurrent"),
                ga.get(1).expect("got recurrent"),
                wa.get(1).expect("want recurrent"),
                tol,
            )?;
        }
        Ok(())
    }

    /// Reference causal prefill over `prefix + verify_ids`, returning the final
    /// `verify_ids.len()` logits, taps, and post-prefix caches over `prefix`.
    fn reference_verify_logits_and_taps(
        model: &mut Qwen35Inner,
        prefix: &[u32],
        verify_ids: &[u32],
    ) -> Result<(MxArray, Vec<MxArray>)> {
        let mut adapter = make_adapter(16)?;
        let mut caches = prefill_seq(model, &mut adapter, 1, prefix)?;
        adapter
            .reserve_rows(verify_ids.len() as u32)
            .map_err(Error::from_reason)?;
        let mut tape = Vec::new();
        let (out, taps) = paged_verify_core(
            VerifyInput::Host(verify_ids),
            &model.embedding,
            &mut model.layers,
            &mut caches,
            &model.final_norm,
            &model.lm_head,
            &model.layer_kinds,
            &mut adapter,
            &mut tape,
            0,
            &TAPS,
            None,
            None,
            false,
            true,
            VerifySubmit::Decode,
        )?;
        Ok((out.logits, taps))
    }

    fn run_cuda_paged_verify_core_two_cycle(tiled: bool) -> Result<()> {
        let layout = if tiled { "tiled" } else { "hf_grouped" };
        let mut model = tiny_bf16_model(4201 + u64::from(!tiled) * 100, tiled)?;
        let prompt: [u32; 6] = [1, 2, 3, 4, 5, 6];
        let cycle1: [u32; VERIFY_ROWS] = [7, 8, 9, 10, 11, 12, 13, 14];
        let retracted: [u32; VERIFY_ROWS] = [30, 31, 32, 33, 34, 35, 36, 37];
        let cycle2: [u32; VERIFY_ROWS] = [15, 16, 17, 18, 19, 20, 21, 22];
        let keep1 = 5usize;
        let keep2 = 3usize;

        let mut adapter = make_adapter(16)?;
        let mut caches = prefill_seq(&mut model, &mut adapter, 1, &prompt)?;
        let mut blobs = GdnStateBlobs::pack(&caches, tiled)?
            .ok_or_else(|| Error::from_reason("CUDA GdnStateBlobs::pack returned None"))?;
        assert!(blobs.uses_cuda_cells());
        assert!(blobs.destinations().state.is_empty());
        assert!(blobs.destinations().conv.is_empty());
        assert!(blobs.has_verify_cells(3));
        assert_eq!(blobs.verify_cell_count(), 3);
        blobs.apply_views(&mut caches)?;

        // Negative validation: mismatched linear-layer count must still fail cleanly.
        let short_kinds = vec![
            Qwen3_5LayerKind::Linear,
            Qwen3_5LayerKind::Linear,
            Qwen3_5LayerKind::Linear,
            Qwen3_5LayerKind::Linear,
        ];
        let mut bad_tape = Vec::new();
        let bad = paged_verify_core(
            VerifyInput::Host(&cycle1),
            &model.embedding,
            &mut model.layers,
            &mut caches,
            &model.final_norm,
            &model.lm_head,
            &short_kinds,
            &mut adapter,
            &mut bad_tape,
            0,
            &TAPS,
            Some(&blobs),
            None,
            false,
            true,
            VerifySubmit::Decode,
        );
        let bad_err = bad.err().expect("mismatched linear count must fail");
        assert!(
            bad_err.reason.contains("3 GDN cells for 4 linear layers"),
            "{layout}: unexpected error: {}",
            bad_err.reason
        );

        // Cycle 1: first verify with `pending == None`.
        adapter
            .reserve_rows(VERIFY_ROWS as u32)
            .map_err(Error::from_reason)?;
        let mut tape1 = Vec::new();
        let (logits1, taps1) = run_paged_dflash2_verify_step(
            VerifyInput::Host(&cycle1),
            &model.embedding,
            &mut model.layers,
            &mut caches,
            &model.final_norm,
            &model.lm_head,
            &model.layer_kinds,
            &mut adapter,
            &mut tape1,
            0,
            &TAPS,
            &blobs,
            None,
            CONTEXT_WINDOW,
        )?;
        let layer0_tape = tape1[0].as_ref().expect("linear layer 0 tape");
        assert_eq!(
            layer0_tape.kernel.tiled_heads, tiled,
            "{layout}: tape layout"
        );
        assert_eq!(
            layer0_tape.kernel.k.shape_at(2)?,
            2,
            "{layout}: compact Hk pending keys"
        );
        let (ref_logits1, ref_taps1) =
            reference_verify_logits_and_taps(&mut model, &prompt, &cycle1)?;
        assert_arrays_close(
            &format!("{layout} cycle1 logits"),
            &logits1,
            &ref_logits1,
            3e-2,
        )?;
        for (idx, (g, w)) in taps1.iter().zip(&ref_taps1).enumerate() {
            assert_arrays_close(&format!("{layout} cycle1 tap {idx}"), g, w, 3e-2)?;
        }

        // Commit `keep1 = 5` rows via `retain_from_caches` + KV rollback.
        adapter
            .rollback_last_tokens((VERIFY_ROWS - keep1) as u32)
            .map_err(Error::from_reason)?;
        blobs.retain_from_caches(&tape1, keep1, &caches)?;

        // Mid-turn retracted verify (`keep == 0`) must leave pending state intact.
        adapter
            .reserve_rows(VERIFY_ROWS as u32)
            .map_err(Error::from_reason)?;
        let mut retracted_tape = Vec::new();
        let _ = run_paged_dflash2_verify_step(
            VerifyInput::Host(&retracted),
            &model.embedding,
            &mut model.layers,
            &mut caches,
            &model.final_norm,
            &model.lm_head,
            &model.layer_kinds,
            &mut adapter,
            &mut retracted_tape,
            0,
            &TAPS,
            &blobs,
            None,
            CONTEXT_WINDOW,
        )?;
        adapter
            .rollback_last_tokens(VERIFY_ROWS as u32)
            .map_err(Error::from_reason)?;
        blobs.apply_views(&mut caches)?;

        // Cycle 2: verify with `pending == Some((tape1, keep1))`.
        adapter
            .reserve_rows(VERIFY_ROWS as u32)
            .map_err(Error::from_reason)?;
        let mut tape2 = Vec::new();
        let (logits2, taps2) = run_paged_dflash2_verify_step(
            VerifyInput::Host(&cycle2),
            &model.embedding,
            &mut model.layers,
            &mut caches,
            &model.final_norm,
            &model.lm_head,
            &model.layer_kinds,
            &mut adapter,
            &mut tape2,
            0,
            &TAPS,
            &blobs,
            None,
            CONTEXT_WINDOW,
        )?;
        let mut prefix2 = prompt.to_vec();
        prefix2.extend_from_slice(&cycle1[..keep1]);
        let (ref_logits2, ref_taps2) =
            reference_verify_logits_and_taps(&mut model, &prefix2, &cycle2)?;
        assert_arrays_close(
            &format!("{layout} cycle2 logits"),
            &logits2,
            &ref_logits2,
            4e-2,
        )?;
        for (idx, (g, w)) in taps2.iter().zip(&ref_taps2).enumerate() {
            assert_arrays_close(&format!("{layout} cycle2 tap {idx}"), g, w, 4e-2)?;
        }

        // Commit `keep2 = 3` and settle; verify settled GDN states match eager prefill.
        adapter
            .rollback_last_tokens((VERIFY_ROWS - keep2) as u32)
            .map_err(Error::from_reason)?;
        blobs.retain_from_caches(&tape2, keep2, &caches)?;
        blobs.settle(&mut caches)?;

        let mut final_tokens = prefix2;
        final_tokens.extend_from_slice(&cycle2[..keep2]);
        let mut ref_adapter = make_adapter(16)?;
        let ref_caches = prefill_seq(&mut model, &mut ref_adapter, 1, &final_tokens)?;
        assert_linear_states_close(
            &format!("{layout} settled after 2 cycles"),
            &caches,
            &ref_caches,
            2e-2,
        )?;
        Ok(())
    }

    #[test]
    fn cuda_paged_verify_core_two_cycle_matches_non_deferred_reference() -> Result<()> {
        if !cuda_only_host() {
            return Ok(());
        }
        for tiled in [true, false] {
            run_cuda_paged_verify_core_two_cycle(tiled)?;
        }
        Ok(())
    }

    fn run_cuda_paged_verify_wave_two_cycle(tiled: bool) -> Result<()> {
        let layout = if tiled { "tiled" } else { "hf_grouped" };
        let mut model = tiny_bf16_model(4202 + u64::from(!tiled) * 100, tiled)?;
        let prompt_a: [u32; 6] = [2, 4, 6, 8, 10, 12];
        let prompt_b: [u32; 11] = [3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23];
        let c1_a: [u32; VERIFY_ROWS] = [14, 16, 18, 20, 22, 24, 26, 28];
        let c1_b: [u32; VERIFY_ROWS] = [25, 27, 29, 31, 33, 35, 37, 39];
        let c2_a: [u32; VERIFY_ROWS] = [30, 32, 34, 36, 38, 40, 42, 44];
        let c2_b: [u32; VERIFY_ROWS] = [41, 43, 45, 47, 49, 51, 53, 55];
        let keep1 = [5usize, 2usize];
        let keep2 = [3usize, 6usize];

        // Wave rig (2 lanes in one adapter) and independent single-lane reference rig.
        let mut wave_adapter = make_adapter(24)?;
        let mut wave_caches_a = prefill_seq(&mut model, &mut wave_adapter, 10, &prompt_a)?;
        let mut wave_caches_b = prefill_seq(&mut model, &mut wave_adapter, 20, &prompt_b)?;
        let mut wave_gdn_a = GdnStateBlobs::pack(&wave_caches_a, tiled)?
            .ok_or_else(|| Error::from_reason("wave lane A pack failed"))?;
        let mut wave_gdn_b = GdnStateBlobs::pack(&wave_caches_b, tiled)?
            .ok_or_else(|| Error::from_reason("wave lane B pack failed"))?;
        wave_gdn_a.apply_views(&mut wave_caches_a)?;
        wave_gdn_b.apply_views(&mut wave_caches_b)?;

        let mut single_adapter = make_adapter(24)?;
        let mut single_caches_a = prefill_seq(&mut model, &mut single_adapter, 10, &prompt_a)?;
        let mut single_caches_b = prefill_seq(&mut model, &mut single_adapter, 20, &prompt_b)?;
        let mut single_gdn_a = GdnStateBlobs::pack(&single_caches_a, tiled)?
            .ok_or_else(|| Error::from_reason("single lane A pack failed"))?;
        let mut single_gdn_b = GdnStateBlobs::pack(&single_caches_b, tiled)?
            .ok_or_else(|| Error::from_reason("single lane B pack failed"))?;
        single_gdn_a.apply_views(&mut single_caches_a)?;
        single_gdn_b.apply_views(&mut single_caches_b)?;

        let cycles: [(&str, &[u32; VERIFY_ROWS], &[u32; VERIFY_ROWS], [usize; 2]); 2] = [
            ("wave_cycle1", &c1_a, &c1_b, keep1),
            ("wave_cycle2", &c2_a, &c2_b, keep2),
        ];

        for (tag, ids_a, ids_b, keeps) in cycles {
            for adapter in [&mut wave_adapter, &mut single_adapter] {
                for (seq, ids) in [(10u32, ids_a.as_slice()), (20u32, ids_b.as_slice())] {
                    adapter.activate_request(seq).map_err(Error::from_reason)?;
                    adapter
                        .reserve_rows(VERIFY_ROWS as u32)
                        .map_err(Error::from_reason)?;
                    adapter.record_tokens(ids).map_err(Error::from_reason)?;
                }
            }

            if tag == "wave_cycle1" {
                let bad_kinds = vec![Qwen3_5LayerKind::Linear; 4];
                let mut bad_tape_a: Vec<Option<GdnLayerTape>> = Vec::new();
                let mut bad_lanes = [VerifyWaveLane {
                    seq: 10,
                    ids: ids_a,
                    caches: &mut wave_caches_a,
                    gdn: &wave_gdn_a,
                    tape: &mut bad_tape_a,
                    rope_deltas: 0,
                }];
                let bad_err = paged_verify_wave(
                    &mut bad_lanes,
                    &model.embedding,
                    &model.layers,
                    &model.final_norm,
                    &model.lm_head,
                    &bad_kinds,
                    &mut wave_adapter,
                    &TAPS,
                )
                .err()
                .expect("wave with mismatched linear count must fail");
                assert!(
                    bad_err
                        .reason
                        .contains("lane 0 has 3 GDN cells for 4 linear layers"),
                    "{layout}: unexpected wave error: {}",
                    bad_err.reason
                );
            }

            let mut wave_tape_a: Vec<Option<GdnLayerTape>> = Vec::new();
            let mut wave_tape_b: Vec<Option<GdnLayerTape>> = Vec::new();
            let wave_outs = {
                let mut lanes = [
                    VerifyWaveLane {
                        seq: 10,
                        ids: ids_a,
                        caches: &mut wave_caches_a,
                        gdn: &wave_gdn_a,
                        tape: &mut wave_tape_a,
                        rope_deltas: 0,
                    },
                    VerifyWaveLane {
                        seq: 20,
                        ids: ids_b,
                        caches: &mut wave_caches_b,
                        gdn: &wave_gdn_b,
                        tape: &mut wave_tape_b,
                        rope_deltas: 0,
                    },
                ];
                paged_verify_wave(
                    &mut lanes,
                    &model.embedding,
                    &model.layers,
                    &model.final_norm,
                    &model.lm_head,
                    &model.layer_kinds,
                    &mut wave_adapter,
                    &TAPS,
                )?
            };

            let mut single_tape_a = Vec::new();
            single_adapter
                .activate_request(10)
                .map_err(Error::from_reason)?;
            let single_out_a = run_recorded_dflash2_verify_step(
                ids_a,
                &model.embedding,
                &mut model.layers,
                &mut single_caches_a,
                &model.final_norm,
                &model.lm_head,
                &model.layer_kinds,
                &mut single_adapter,
                &mut single_tape_a,
                0,
                &TAPS,
                &single_gdn_a,
            )?;

            let mut single_tape_b = Vec::new();
            single_adapter
                .activate_request(20)
                .map_err(Error::from_reason)?;
            let single_out_b = run_recorded_dflash2_verify_step(
                ids_b,
                &model.embedding,
                &mut model.layers,
                &mut single_caches_b,
                &model.final_norm,
                &model.lm_head,
                &model.layer_kinds,
                &mut single_adapter,
                &mut single_tape_b,
                0,
                &TAPS,
                &single_gdn_b,
            )?;

            assert_arrays_close(
                &format!("{layout} {tag} lane A logits"),
                &wave_outs[0].0,
                &single_out_a.0,
                2e-2,
            )?;
            assert_arrays_close(
                &format!("{layout} {tag} lane B logits"),
                &wave_outs[1].0,
                &single_out_b.0,
                2e-2,
            )?;
            for (t, (g, w)) in wave_outs[0].1.iter().zip(&single_out_a.1).enumerate() {
                assert_arrays_close(&format!("{layout} {tag} lane A tap {t}"), g, w, 2e-2)?;
            }
            for (t, (g, w)) in wave_outs[1].1.iter().zip(&single_out_b.1).enumerate() {
                assert_arrays_close(&format!("{layout} {tag} lane B tap {t}"), g, w, 2e-2)?;
            }

            // Commit unequal keeps on both rigs via `retain_from_caches`.
            wave_gdn_a.retain_from_caches(&wave_tape_a, keeps[0], &wave_caches_a)?;
            wave_gdn_b.retain_from_caches(&wave_tape_b, keeps[1], &wave_caches_b)?;
            single_gdn_a.retain_from_caches(&single_tape_a, keeps[0], &single_caches_a)?;
            single_gdn_b.retain_from_caches(&single_tape_b, keeps[1], &single_caches_b)?;
            for adapter in [&mut wave_adapter, &mut single_adapter] {
                adapter
                    .rollback_last_tokens_for(10, (VERIFY_ROWS - keeps[0]) as u32)
                    .map_err(Error::from_reason)?;
                adapter
                    .rollback_last_tokens_for(20, (VERIFY_ROWS - keeps[1]) as u32)
                    .map_err(Error::from_reason)?;
            }
        }

        wave_gdn_a.settle(&mut wave_caches_a)?;
        wave_gdn_b.settle(&mut wave_caches_b)?;
        single_gdn_a.settle(&mut single_caches_a)?;
        single_gdn_b.settle(&mut single_caches_b)?;
        assert_linear_states_close(
            &format!("{layout} wave lane A settled"),
            &wave_caches_a,
            &single_caches_a,
            2e-2,
        )?;
        assert_linear_states_close(
            &format!("{layout} wave lane B settled"),
            &wave_caches_b,
            &single_caches_b,
            2e-2,
        )?;
        Ok(())
    }

    #[test]
    fn cuda_paged_verify_wave_two_cycle_matches_single_lane_verify() -> Result<()> {
        if !cuda_only_host() {
            return Ok(());
        }
        for tiled in [true, false] {
            run_cuda_paged_verify_wave_two_cycle(tiled)?;
        }
        Ok(())
    }

    #[test]
    fn prefill_driver_pause_collapses_pending_residual_and_captures_taps() -> Result<()> {
        if mlx_core::test_support::paged_prefill_unsupported(
            "prefill_driver_pause_collapses_pending_residual_and_captures_taps",
        ) {
            return Ok(());
        }
        struct RecordingTapSink {
            tap_layers: Vec<usize>,
            chunks: Vec<Vec<MxArray>>,
        }
        impl PrefillTapSink for RecordingTapSink {
            fn tap_layers(&self) -> &[usize] {
                &self.tap_layers
            }
            fn chunk(&mut self, _first_row: usize, _chunk: &[u32], taps: &[MxArray]) -> Result<()> {
                self.chunks.push(taps.to_vec());
                Ok(())
            }
            fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
                for chunk in &self.chunks {
                    out.extend(chunk.iter());
                }
            }
        }
        let bits_of = |a: &MxArray| -> Result<Vec<u32>> {
            a.eval();
            Ok(a.astype(DType::Float32)?
                .to_float32()?
                .iter()
                .map(|v| v.to_bits())
                .collect())
        };

        // 4 layers: tap layer 0 (first), layer 1 (adjacent interior), and layer 3 (final);
        // leave layer 2 untapped so pause covers both tapped and untapped boundaries.
        let tap_layers = vec![0, 1, 3];
        let tokens: Vec<u32> = (0..12u32)
            .map(|i| (i * 5 + 3) % (VOCAB_SIZE as u32))
            .collect();
        let num_layers = 4usize;

        // Reference: unpaused single-shot PrefillDriver.
        let mut ref_model = tiny_bf16_model(0x5_7711, false)?;
        let mut ref_adapter = make_adapter(8)?;
        ref_adapter.begin_request(1).map_err(Error::from_reason)?;
        ref_adapter
            .allocate_suffix_blocks(tokens.len() as u32)
            .map_err(Error::from_reason)?;
        let mut ref_caches = fresh_caches(&ref_model.layer_kinds);
        let mut ref_sink = RecordingTapSink {
            tap_layers: tap_layers.clone(),
            chunks: Vec::new(),
        };
        let (ref_logits, ref_taps) = {
            let mut target = PrefillParts {
                layers: &mut ref_model.layers,
                caches: &mut ref_caches,
                final_norm: &ref_model.final_norm,
                lm_head: &ref_model.lm_head,
                adapter: &mut ref_adapter,
            };
            let mut driver = PrefillDriver::new(
                &tokens,
                &tokens,
                0,
                false,
                &mut target,
                64,
                0,
                Some(&ref_sink),
                PassRates::default(),
                ChunkOutput::Read,
            )?;
            let PrefillProgress::Done(Some(logits), _) = driver.run(
                &ref_model.embedding,
                &mut target,
                &ref_model.layer_kinds,
                None,
                Some(&mut ref_sink),
                None,
            )?
            else {
                panic!("unpaused PrefillDriver must finish with logits");
            };
            assert_eq!(ref_sink.chunks.len(), 1);
            (logits, ref_sink.chunks.pop().unwrap())
        };

        // Under test: 1-layer-per-pass paused PrefillDriver.
        let mut model = tiny_bf16_model(0x5_7711, false)?;
        let mut adapter = make_adapter(8)?;
        adapter.begin_request(1).map_err(Error::from_reason)?;
        adapter
            .allocate_suffix_blocks(tokens.len() as u32)
            .map_err(Error::from_reason)?;
        let mut caches = fresh_caches(&model.layer_kinds);
        let mut sink = RecordingTapSink {
            tap_layers: tap_layers.clone(),
            chunks: Vec::new(),
        };
        let mut target = PrefillParts {
            layers: &mut model.layers,
            caches: &mut caches,
            final_norm: &model.final_norm,
            lm_head: &model.lm_head,
            adapter: &mut adapter,
        };
        let mut driver = PrefillDriver::new(
            &tokens,
            &tokens,
            0,
            false,
            &mut target,
            64,
            0,
            Some(&sink),
            PassRates::default(),
            ChunkOutput::Read,
        )?;
        let hidden_bytes = (tokens.len() as u64)
            * (model.config.hidden_size as u64)
            * DType::BFloat16.byte_size() as u64;
        for step in 1..num_layers {
            let progress = driver.run(
                &model.embedding,
                &mut target,
                &model.layer_kinds,
                None,
                Some(&mut sink),
                Some(0.0),
            )?;
            assert!(
                matches!(progress, PrefillProgress::Paused),
                "step {step} must pause before final layer"
            );
            let launch = driver.launch.as_ref().expect("launch held while paused");
            assert_eq!(launch.next_layer, step);
            assert!(
                matches!(launch.state, LayerResidual::Hidden(_)),
                "step {step}: paused launch must collapse LayerResidual::Pending into Hidden"
            );
            // Tap on `step - 1` must be captured here and share the collapsed state handle;
            // earlier taps must be preserved without sharing the current state handle.
            for (slot, &tap_layer) in tap_layers.iter().enumerate() {
                if tap_layer < step {
                    let tap = launch.taps[slot]
                        .as_ref()
                        .unwrap_or_else(|| panic!("step {step}: tap layer {tap_layer} missing"));
                    assert_eq!(
                        launch.state.shares_handle(tap),
                        tap_layer + 1 == step,
                        "step {step}: tap layer {tap_layer} handle sharing mismatch"
                    );
                } else {
                    assert!(
                        launch.taps[slot].is_none(),
                        "step {step}: future tap layer {tap_layer} populated early"
                    );
                }
            }
            let distinct_earlier_taps =
                tap_layers.iter().filter(|&&layer| layer + 1 < step).count() as u64;
            let expected_cells = launch.cells.as_deref().map_or(0, |cells| {
                Qwen3_5LayerCache::linear_state_bytes(&cells[..step.min(cells.len())])
            });
            assert_eq!(
                driver.held_bytes(),
                hidden_bytes * (1 + distinct_earlier_taps) + expected_cells,
                "step {step}: held_bytes must count one hidden state and not double-count shared tap"
            );
        }

        let PrefillProgress::Done(Some(logits), _) = driver.run(
            &model.embedding,
            &mut target,
            &model.layer_kinds,
            None,
            Some(&mut sink),
            Some(0.0),
        )?
        else {
            panic!("final pass must finish with logits");
        };
        assert_eq!(sink.chunks.len(), 1);
        let paused_taps = sink.chunks.pop().unwrap();
        assert_eq!(paused_taps.len(), ref_taps.len());
        for (idx, (got, want)) in paused_taps.iter().zip(&ref_taps).enumerate() {
            assert_eq!(
                bits_of(got)?,
                bits_of(want)?,
                "tap slot {idx} (layer {}) must match unpaused run bit-for-bit",
                tap_layers[idx]
            );
        }
        assert_eq!(
            bits_of(&logits)?,
            bits_of(&ref_logits)?,
            "final logits must match unpaused run bit-for-bit"
        );
        Ok(())
    }
}
