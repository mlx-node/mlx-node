pub(crate) use mlx_core::models::qwen3_5::dflash2::spanned_head::*;
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::quantized_linear::{LinearProj, QuantizedLinear};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::{DFlash2Model, EmbeddedLmHead};
#[allow(unused_imports)]
pub(crate) use mlx_sys as sys;
#[allow(unused_imports)]
pub(crate) use std::sync::atomic::Ordering;
#[allow(unused_imports)]
pub(crate) use std::sync::{Arc, OnceLock, Weak};
#[allow(unused_imports)]
pub(crate) use std::time::Instant;

mod tests {
    use super::*;
    use mlx_core::models::quant_dispatch::kquant_tiled_enabled;
    use mlx_core::models::qwen3_5::config::Qwen3_5Config;
    use mlx_core::nn::Linear;

    fn build_sym_q8_head(w_vals: &[f32], vocab: usize, hidden: usize) -> LinearProj {
        let groups_q8 = hidden / 32;
        let mut q8_words = vec![0u32; vocab * (hidden / 4)];
        let mut q8_scales = vec![0.0f32; vocab * groups_q8];
        for row in 0..vocab {
            for g in 0..groups_q8 {
                let base = row * hidden + g * 32;
                let amax = w_vals[base..base + 32]
                    .iter()
                    .fold(0.0f32, |m, &v| m.max(v.abs()));
                let sc = if amax > 0.0 { amax / 127.0 } else { 1.0 };
                q8_scales[row * groups_q8 + g] = sc;
                for q in 0..8 {
                    let mut word = 0u32;
                    for b in 0..4 {
                        let v = w_vals[base + q * 4 + b];
                        let qi = (v / sc).round().clamp(-127.0, 127.0) as i8;
                        let byte = (qi as u8) ^ 0x80;
                        word |= u32::from(byte) << (b * 8);
                    }
                    q8_words[row * (hidden / 4) + g * 8 + q] = word;
                }
            }
        }
        let q8_w = MxArray::from_uint32(&q8_words, &[vocab as i64, (hidden / 4) as i64]).unwrap();
        let q8_s = MxArray::from_float32(&q8_scales, &[vocab as i64, groups_q8 as i64])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let q8_b = q8_s
            .mul_scalar(-128.0)
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let mut q8_ql = QuantizedLinear::new(q8_w, q8_s, Some(q8_b), None, 32, 8, "affine".into());
        assert!(q8_ql.try_compact_symmetric_q8_f16().unwrap());
        assert!(q8_ql.is_symmetric_q8());
        LinearProj::Quantized(q8_ql)
    }

    #[test]
    fn metal_inkling2_sym_q8_and_bf16_build_a4g64_t64_spanned_and_m8_nax_parity() {
        const VOCAB: usize = 512;
        const VALID_VOCAB: usize = 442;
        const PADDED_VALID: usize = 448;
        const LOW_END: usize = 256;
        const TAIL_START: usize = 384;
        const HIDDEN: usize = 1024;
        const BLOCK_ROWS: usize = 8;
        const DRAFT_ROWS: usize = 7;

        let spanned_layout = SpannedVocabLayout {
            vocab_size: VOCAB as i64,
            valid_vocab_size: VALID_VOCAB as i64,
            low_end: LOW_END as i64,
            high_start: TAIL_START as i64,
            tail_tile_start: TAIL_START as i64,
            tail_tile_end: PADDED_VALID as i64,
            tail_skip_front: 0,
            tail_keep_end: (VALID_VOCAB - TAIL_START) as i64,
            id_shift: (TAIL_START - LOW_END) as i32,
        };

        let mut state = 0x7A13_9C05u64;
        let mut next_f32 = || -> f32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32) / 16_777_216.0 * 2.0 - 1.0
        };

        let mut x_block_vals = Vec::with_capacity(BLOCK_ROWS * HIDDEN);
        for _ in 0..BLOCK_ROWS * HIDDEN {
            x_block_vals.push(next_f32() * 0.5 + 0.2);
        }
        let block_hidden =
            MxArray::from_float32(&x_block_vals, &[1, BLOCK_ROWS as i64, HIDDEN as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
        block_hidden.eval();
        let draft_hidden = block_hidden.slice_axis(1, 1, BLOCK_ROWS as i64).unwrap();

        let mut w_vals = vec![0.0f32; VOCAB * HIDDEN];
        for row in 0..VALID_VOCAB {
            let scale = 0.08 + ((row * 41) % 100) as f32 * 0.004;
            for col in 0..HIDDEN {
                w_vals[row * HIDDEN + col] = next_f32() * scale;
            }
        }
        for (k, row) in (TAIL_START..TAIL_START + 4).enumerate() {
            for col in 0..HIDDEN {
                w_vals[row * HIDDEN + col] = x_block_vals[(k + 1) * HIDDEN + col] * 0.45;
            }
        }
        // Poison padding rows `[442..512)` so any leak dominates top-16.
        for row in VALID_VOCAB..VOCAB {
            for col in 0..HIDDEN {
                w_vals[row * HIDDEN + col] = 10.0;
            }
        }
        let w_bf16 = MxArray::from_float32(&w_vals, &[VOCAB as i64, HIDDEN as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        w_bf16.eval();

        let bf16_head = LinearProj::Standard(Linear::from_weights(&w_bf16, None).unwrap());
        let sym_q8_head = build_sym_q8_head(&w_vals, VOCAB, HIDDEN);

        let top16_indices = |row: &[f32]| -> Vec<usize> {
            let mut idx: Vec<usize> = (0..row.len()).collect();
            idx.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then_with(|| a.cmp(&b)));
            idx.truncate(16);
            idx
        };

        for (label, target_head) in [("sym_q8", &sym_q8_head), ("bf16", &bf16_head)] {
            let cached = build_draft_af4g64_head_impl(
                EmbeddedLmHead::Proj(target_head),
                VALID_VOCAB as i64,
                HIDDEN as i64,
                Some(spanned_layout),
                128,
                true,
            )
            .unwrap()
            .expect("tiled af4g64 draft head must build");

            let full = cached.full_linear();
            let spanned = cached
                .spanned_heads()
                .expect("spanned zero-copy views must attach");
            if kquant_tiled_enabled() {
                assert_eq!(full.mode(), "a4g64@t64", "{label}: full mode");
                assert!(full.is_kquant_tiled(), "{label}: full must be tiled");
                assert_eq!(
                    spanned.low_linear().mode(),
                    "a4g64@t64",
                    "{label}: low mode"
                );
                assert_eq!(
                    spanned.tail_linear().mode(),
                    "a4g64@t64",
                    "{label}: tail mode"
                );
            } else {
                assert_eq!(full.mode(), "affine", "{label}");
            }

            // Reference exact target logits over `[0, VALID_VOCAB)`.
            let ref_logits = target_head
                .forward_logits(&draft_hidden)
                .unwrap()
                .slice_axis(2, 0, VALID_VOCAB as i64)
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();

            // Full head via `forward_proposal_logits` (`M=8` block -> slice `1..8` on Metal NAX)
            // vs `forward_full_logits` (`M=7`).
            let full_prop_arr = cached
                .forward_proposal_logits(&block_hidden, &draft_hidden, 1, BLOCK_ROWS as i64)
                .unwrap();
            let full_direct_arr = cached.forward_full_logits(&draft_hidden).unwrap();
            assert_eq!(
                full_prop_arr.shape().unwrap().as_ref(),
                &[1, DRAFT_ROWS as i64, VALID_VOCAB as i64],
                "{label}: full proposal logits shape"
            );
            let full_prop = full_prop_arr
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            let full_direct = full_direct_arr
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();

            let mut total_overlap = 0usize;
            for r in 0..DRAFT_ROWS {
                let ref_row = &ref_logits[r * VALID_VOCAB..(r + 1) * VALID_VOCAB];
                let got_row = &full_prop[r * VALID_VOCAB..(r + 1) * VALID_VOCAB];
                let dir_row = &full_direct[r * VALID_VOCAB..(r + 1) * VALID_VOCAB];

                let mut diff_sq = 0.0f64;
                let mut ref_sq = 0.0f64;
                let mut got_sq = 0.0f64;
                let mut dot = 0.0f64;
                for c in 0..VALID_VOCAB {
                    let tol = 2e-2 + 1e-2 * dir_row[c].abs();
                    assert!(
                        (got_row[c] - dir_row[c]).abs() <= tol,
                        "{label} row {r} col {c}: proposal(M=8) {} vs direct(M=7) {}",
                        got_row[c],
                        dir_row[c]
                    );
                    let d = f64::from(got_row[c] - ref_row[c]);
                    diff_sq += d * d;
                    ref_sq += f64::from(ref_row[c]) * f64::from(ref_row[c]);
                    got_sq += f64::from(got_row[c]) * f64::from(got_row[c]);
                    dot += f64::from(got_row[c]) * f64::from(ref_row[c]);
                }
                let rel_l2 = (diff_sq / ref_sq.max(1e-12)).sqrt();
                let cos = dot / (ref_sq.sqrt() * got_sq.sqrt()).max(1e-12);
                assert!(
                    rel_l2 < 0.15,
                    "{label} row {r}: rel L2 {rel_l2:.4} too high"
                );
                assert!(cos > 0.99, "{label} row {r}: cosine {cos:.4} too low");

                let ref_top = top16_indices(ref_row);
                let got_top = top16_indices(got_row);
                let overlap = got_top.iter().filter(|id| ref_top.contains(id)).count();
                total_overlap += overlap;
                assert!(
                    overlap >= 10,
                    "{label} row {r}: top-16 recall {overlap}/16 too low"
                );
            }
            assert!(
                total_overlap >= 12 * DRAFT_ROWS,
                "{label}: mean top-16 recall {:.1}/16 too low",
                total_overlap as f64 / DRAFT_ROWS as f64
            );

            // Spanned head via `forward_proposal_logits` matches full columns `[0..LOW_END) U [TAIL_START..VALID_VOCAB)`.
            let sp_prop_arr = spanned
                .forward_proposal_logits(&block_hidden, &draft_hidden, 1, BLOCK_ROWS as i64)
                .unwrap();
            let packed = spanned_layout.packed_vocab_size() as usize;
            assert_eq!(
                sp_prop_arr.shape().unwrap().as_ref(),
                &[1, DRAFT_ROWS as i64, packed as i64],
                "{label}: spanned proposal logits shape"
            );
            let sp_prop = sp_prop_arr
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            for r in 0..DRAFT_ROWS {
                let full_row = &full_prop[r * VALID_VOCAB..(r + 1) * VALID_VOCAB];
                let sp_row = &sp_prop[r * packed..(r + 1) * packed];
                for c in 0..LOW_END {
                    let tol = 2e-2 + 1e-2 * full_row[c].abs();
                    assert!(
                        (sp_row[c] - full_row[c]).abs() <= tol,
                        "{label} row {r} low col {c}: {} vs {}",
                        sp_row[c],
                        full_row[c]
                    );
                }
                for k in 0..(VALID_VOCAB - TAIL_START) {
                    let tol = 2e-2 + 1e-2 * full_row[TAIL_START + k].abs();
                    assert!(
                        (sp_row[LOW_END + k] - full_row[TAIL_START + k]).abs() <= tol,
                        "{label} row {r} tail col {k}: {} vs {}",
                        sp_row[LOW_END + k],
                        full_row[TAIL_START + k]
                    );
                }
            }

            // Batched N=2 (`M = 14`, `[2, 7, 1024]`) hits `qmm_m16_nax_t64` directly on `draft_hidden`
            // and matches solo rows.
            let bat_block = MxArray::concatenate(&block_hidden, &block_hidden, 0).unwrap();
            let bat_draft = bat_block.slice_axis(1, 1, BLOCK_ROWS as i64).unwrap();
            let bat_sp_arr = spanned
                .forward_proposal_logits(&bat_block, &bat_draft, 1, BLOCK_ROWS as i64)
                .unwrap();
            assert_eq!(
                bat_sp_arr.shape().unwrap().as_ref(),
                &[2, DRAFT_ROWS as i64, packed as i64],
                "{label}: batched spanned shape"
            );
            let bat_sp = bat_sp_arr
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            for lane in 0..2 {
                let lane_slice =
                    &bat_sp[lane * DRAFT_ROWS * packed..(lane + 1) * DRAFT_ROWS * packed];
                for (idx, (&b, &s)) in lane_slice.iter().zip(sp_prop.iter()).enumerate() {
                    let tol = 2e-2 + 1e-2 * s.abs();
                    assert!(
                        (b - s).abs() <= tol,
                        "{label} batched lane {lane} idx {idx}: {b} vs {s}"
                    );
                }
            }
        }
    }

    #[test]
    fn metal_a4g64_t64_large_n_m8_nax_matches_m7_and_keeps_qwen38_untouched() {
        // 1. Exercise real NAX `qmm_m8_nax_t64` dispatch on M5 Max (`N = 16_384` => 256 tiles >= 6 * 40 cores).
        if mlx_core::accelerator::metal_ops_available() && kquant_tiled_enabled() {
            const N_ROWS: i64 = 16_384;
            const K_DIM: i64 = 1024;
            let mut st = 0x3C4D_5E6Fu64;
            let mut next_u = || -> f32 {
                st = st
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((st >> 40) as f32) / 16_777_216.0 * 2.0 - 1.0
            };
            // Periodic 256-row pattern tiled to 16,384 rows: fast to build in Rust while
            // still giving distinct weights and hitting `tiles = 256 >= 6 * 40` NAX grid.
            let mut tile_w = Vec::with_capacity((256 * K_DIM) as usize);
            for _ in 0..(256 * K_DIM) {
                tile_w.push(next_u() * 0.08);
            }
            let tile_arr = MxArray::from_float32(&tile_w, &[256, K_DIM])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let w_bf16 = tile_arr.tile(&[(N_ROWS / 256) as i32, 1]).unwrap();
            w_bf16.eval();
            let std_head = LinearProj::Standard(Linear::from_weights(&w_bf16, None).unwrap());
            let cached = build_draft_af4g64_head_impl(
                EmbeddedLmHead::Proj(&std_head),
                N_ROWS,
                K_DIM,
                None,
                8_192,
                true,
            )
            .unwrap()
            .expect("16K a4g64@t64 head must build");
            assert_eq!(cached.full_linear().mode(), "a4g64@t64");

            let mut bx_vals = Vec::with_capacity((8 * K_DIM) as usize);
            for _ in 0..(8 * K_DIM) {
                bx_vals.push(next_u() * 0.5);
            }
            let block_x = MxArray::from_float32(&bx_vals, &[1, 8, K_DIM])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            block_x.eval();
            let draft_x = block_x.slice_axis(1, 1, 8).unwrap();

            assert_eq!(
                should_project_block_for_m8_nax(cached.full_linear(), &block_x, &draft_x, 1, 8)
                    .unwrap(),
                unsafe { sys::mlx_metal_is_nax_available() }
            );
            // Batched N=2 (`M=14`) must NOT take the solo M=8 block path.
            let bat_block = MxArray::concatenate(&block_x, &block_x, 0).unwrap();
            let bat_draft = bat_block.slice_axis(1, 1, 8).unwrap();
            assert!(
                !should_project_block_for_m8_nax(
                    cached.full_linear(),
                    &bat_block,
                    &bat_draft,
                    1,
                    8
                )
                .unwrap()
            );

            let y_m8 = cached
                .forward_proposal_logits(&block_x, &draft_x, 1, 8)
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            let y_m7 = cached
                .forward_full_logits(&draft_x)
                .unwrap()
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            assert_eq!(y_m8.len(), y_m7.len());
            for (i, (&a, &b)) in y_m8.iter().zip(y_m7.iter()).enumerate() {
                let tol = 3e-2 + 1.5e-2 * b.abs();
                assert!(
                    (a - b).abs() <= tol,
                    "16K a4g64@t64 M=8 NAX vs M=7 mismatch at {i}: {a} vs {b} (tol={tol})"
                );
            }
        }

        // 2. Qwen3.8 (`vocab_size = 248_320`) on Metal must always resolve to `None`
        //    so its existing Metal path stays 100% untouched.
        if mlx_core::accelerator::metal_ops_available() {
            let target = Qwen3_5Config {
                rope_scaling: None,
                qwen35_gguf_gdn_layout: None,
                kv_format: None,
                vocab_size: 64,
                hidden_size: 256,
                num_layers: 4,
                num_heads: 4,
                num_kv_heads: 2,
                intermediate_size: 512,
                rms_norm_eps: 1e-6,
                head_dim: 64,
                tie_word_embeddings: false,
                attention_bias: false,
                max_position_embeddings: 128,
                pad_token_id: 0,
                eos_token_id: 2,
                bos_token_id: 1,
                linear_num_value_heads: 2,
                linear_num_key_heads: 2,
                linear_key_head_dim: 8,
                linear_value_head_dim: 8,
                linear_conv_kernel_dim: 4,
                full_attention_interval: 4,
                partial_rotary_factor: 0.25,
                rope_theta: 10_000.0,
                paged_cache_memory_mb: None,
                paged_block_size: None,
                n_mtp_layers: 0,
            };
            let mut qwen38 = super::super::tiny_dflash2_model_with_block(&target, 7).unwrap();
            qwen38.config.vocab_size = QWEN38_SPANNED_VOCAB_SIZE as usize;
            let dummy_w = MxArray::zeros(&[64, 256], Some(DType::BFloat16)).unwrap();
            let dummy_head = LinearProj::Standard(Linear::from_weights(&dummy_w, None).unwrap());
            assert!(
                qwen38
                    .resolve_draft_head(Some(EmbeddedLmHead::Proj(&dummy_head)), false)
                    .unwrap()
                    .is_none(),
                "Qwen3.8 must remain 100% untouched on Metal"
            );
            assert!(
                qwen38
                    .resolve_draft_head(Some(EmbeddedLmHead::Proj(&dummy_head)), true)
                    .unwrap()
                    .is_none(),
                "Qwen3.8 wide_vocab must remain 100% untouched on Metal"
            );
        }
    }

    struct DraftAf4BuildHookGuard(Option<DraftAf4BuildHook>);

    impl DraftAf4BuildHookGuard {
        fn set(hook: DraftAf4BuildHook) -> Self {
            Self(TEST_DRAFT_AF4_BUILD_HOOK.with(|cell| cell.borrow_mut().replace(hook)))
        }
    }

    impl Drop for DraftAf4BuildHookGuard {
        fn drop(&mut self) {
            TEST_DRAFT_AF4_BUILD_HOOK.with(|cell| {
                *cell.borrow_mut() = self.0.take();
            });
        }
    }

    fn tiny_inkling2_draft_for_head_tests() -> DFlash2Model {
        let target = Qwen3_5Config {
            rope_scaling: None,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            vocab_size: 64,
            hidden_size: 256,
            num_layers: 4,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 512,
            rms_norm_eps: 1e-6,
            head_dim: 64,
            tie_word_embeddings: false,
            attention_bias: false,
            max_position_embeddings: 128,
            pad_token_id: 0,
            eos_token_id: 2,
            bos_token_id: 1,
            linear_num_value_heads: 2,
            linear_num_key_heads: 2,
            linear_key_head_dim: 8,
            linear_value_head_dim: 8,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 4,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
        };
        let mut draft = super::super::tiny_dflash2_model_with_block(&target, 7).unwrap();
        draft.config.vocab_size = INKLING2_VOCAB_SIZE as usize;
        draft.config.valid_vocab_size = Some(INKLING2_VALID_VOCAB_SIZE as usize);
        draft.config.hidden_size = 1024;
        draft
    }

    fn small_test_spanned_layout() -> SpannedVocabLayout {
        SpannedVocabLayout {
            vocab_size: 512,
            valid_vocab_size: 442,
            low_end: 256,
            high_start: 384,
            tail_tile_start: 384,
            tail_tile_end: 448,
            tail_skip_front: 0,
            tail_keep_end: 58,
            id_shift: 128,
        }
    }

    #[test]
    fn prebuild_draft_af4g64_head_populates_cache_accounts_weight_bytes_and_frees_on_drop() {
        use std::sync::atomic::AtomicUsize;

        if (!mlx_core::accelerator::metal_ops_available()
            && !mlx_core::accelerator::cuda_ops_available())
            || !draft_lm_head_q4_enabled()
        {
            return;
        }

        const BASE_BYTES: u64 = 123_456;
        let mut draft = tiny_inkling2_draft_for_head_tests();
        draft.weight_bytes = BASE_BYTES;

        let w = MxArray::zeros(&[512, 1024], Some(DType::BFloat16)).unwrap();
        w.eval();
        let target_head = LinearProj::Standard(Linear::from_weights(&w, None).unwrap());

        let build_calls = Arc::new(AtomicUsize::new(0));
        let build_calls_hook = Arc::clone(&build_calls);
        let small_layout = small_test_spanned_layout();
        let _hook = DraftAf4BuildHookGuard::set(Box::new(move |head, _layout, hidden, tile| {
            build_calls_hook.fetch_add(1, Ordering::Relaxed);
            build_draft_af4g64_head_impl(
                head,
                small_layout.valid_vocab_size,
                hidden,
                Some(small_layout),
                128,
                tile,
            )
        }));

        // First prebuild populates cache and adds exact resident_bytes() to draft.weight_bytes.
        let bytes1 = draft.prebuild_draft_af4g64_head(&target_head);
        assert!(bytes1 > 0, "prebuild must report non-zero resident bytes");
        assert_eq!(build_calls.load(Ordering::Relaxed), 1);
        assert_eq!(draft.weight_bytes, BASE_BYTES + bytes1);

        let weak_cached = {
            let guard = draft.compiled.draft_af4g64.lock().unwrap();
            match guard.as_ref() {
                Some(DraftAf4G64CacheEntry::Built(cached)) => {
                    assert_eq!(cached.resident_bytes(), bytes1);
                    Arc::downgrade(cached)
                }
                _ => panic!("prebuild must populate Built cache entry"),
            }
        };

        // Second prebuild for the same target_head is idempotent: cache hit, no double-count.
        let bytes2 = draft.prebuild_draft_af4g64_head(&target_head);
        assert_eq!(bytes2, bytes1);
        assert_eq!(build_calls.load(Ordering::Relaxed), 1);
        assert_eq!(draft.weight_bytes, BASE_BYTES + bytes1);

        // Runtime proposal resolution reuses the prebuilt cache without rebuilding.
        let resolved = draft
            .resolve_draft_head(Some(EmbeddedLmHead::Proj(&target_head)), false)
            .unwrap();
        assert!(resolved.is_some());
        assert_eq!(build_calls.load(Ordering::Relaxed), 1);
        drop(resolved);

        // Dropping `draft` (e.g. KV-budget auto-fallback releasing DFlash2) frees the cached head.
        assert!(weak_cached.upgrade().is_some());
        drop(draft);
        assert!(
            weak_cached.upgrade().is_none(),
            "dropping DFlash2Model must release cached CachedDraftAf4G64"
        );
    }

    #[test]
    fn disable_draft_af4g64_head_evicts_immediately_reclaims_bytes_and_prevents_rebuild() {
        use std::sync::atomic::AtomicUsize;

        if (!mlx_core::accelerator::metal_ops_available()
            && !mlx_core::accelerator::cuda_ops_available())
            || !draft_lm_head_q4_enabled()
        {
            return;
        }

        const BASE_BYTES: u64 = 98_765;
        let mut draft = tiny_inkling2_draft_for_head_tests();
        draft.weight_bytes = BASE_BYTES;

        let w = MxArray::zeros(&[512, 1024], Some(DType::BFloat16)).unwrap();
        w.eval();
        let target_head = LinearProj::Standard(Linear::from_weights(&w, None).unwrap());

        let build_calls = Arc::new(AtomicUsize::new(0));
        let build_calls_hook = Arc::clone(&build_calls);
        let small_layout = small_test_spanned_layout();
        let _hook = DraftAf4BuildHookGuard::set(Box::new(move |head, _layout, hidden, tile| {
            build_calls_hook.fetch_add(1, Ordering::Relaxed);
            build_draft_af4g64_head_impl(
                head,
                small_layout.valid_vocab_size,
                hidden,
                Some(small_layout),
                128,
                tile,
            )
        }));

        assert!(!draft.has_prebuilt_draft_af4g64_head());
        let built_bytes = draft.prebuild_draft_af4g64_head(&target_head);
        assert!(built_bytes > 0);
        assert!(draft.has_prebuilt_draft_af4g64_head());
        assert_eq!(draft.weight_bytes, BASE_BYTES + built_bytes);
        assert_eq!(build_calls.load(Ordering::Relaxed), 1);

        let weak_cached = {
            let guard = draft.compiled.draft_af4g64.lock().unwrap();
            match guard.as_ref() {
                Some(DraftAf4G64CacheEntry::Built(cached)) => Arc::downgrade(cached),
                _ => panic!("expected Built cache entry"),
            }
        };

        // Evict & disable: immediately drops Arc<CachedDraftAf4G64>, subtracts weight_bytes,
        // and sets per-instance kill switch.
        let reclaimed = draft.disable_draft_af4g64_head();
        assert_eq!(reclaimed, built_bytes);
        assert!(!draft.has_prebuilt_draft_af4g64_head());
        assert_eq!(draft.weight_bytes, BASE_BYTES);
        assert!(
            weak_cached.upgrade().is_none(),
            "disable_draft_af4g64_head must immediately drop CachedDraftAf4G64"
        );

        // Subsequent calls must be no-ops and never rebuild the optional Q4 head.
        assert_eq!(draft.disable_draft_af4g64_head(), 0);
        assert_eq!(draft.weight_bytes, BASE_BYTES);
        assert_eq!(draft.prebuild_draft_af4g64_head(&target_head), 0);
        assert!(
            draft
                .draft_af4g64_head(EmbeddedLmHead::Proj(&target_head))
                .unwrap()
                .is_none()
        );
        if mlx_core::accelerator::metal_ops_available() {
            assert!(
                draft
                    .resolve_draft_head(Some(EmbeddedLmHead::Proj(&target_head)), false)
                    .unwrap()
                    .is_none()
            );
        }
        assert_eq!(
            build_calls.load(Ordering::Relaxed),
            1,
            "disabled optional Q4 draft head must never rebuild at runtime"
        );
    }

    #[test]
    fn draft_af4g64_head_fails_soft_and_negative_caches_failed_source_handle() {
        use std::sync::atomic::AtomicUsize;

        if (!mlx_core::accelerator::metal_ops_available()
            && !mlx_core::accelerator::cuda_ops_available())
            || !draft_lm_head_q4_enabled()
        {
            return;
        }

        const BASE_BYTES: u64 = 65_536;
        let mut draft = tiny_inkling2_draft_for_head_tests();
        draft.weight_bytes = BASE_BYTES;

        let bad_w = MxArray::zeros(&[512, 1024], Some(DType::BFloat16)).unwrap();
        bad_w.eval();
        let bad_head = LinearProj::Standard(Linear::from_weights(&bad_w, None).unwrap());
        let bad_handle = target_head_weight_handle(EmbeddedLmHead::Proj(&bad_head)).unwrap();

        let good_w = MxArray::zeros(&[512, 1024], Some(DType::BFloat16)).unwrap();
        good_w.eval();
        let good_head = LinearProj::Standard(Linear::from_weights(&good_w, None).unwrap());

        let bad_calls = Arc::new(AtomicUsize::new(0));
        let good_calls = Arc::new(AtomicUsize::new(0));
        let bad_calls_hook = Arc::clone(&bad_calls);
        let good_calls_hook = Arc::clone(&good_calls);
        let small_layout = small_test_spanned_layout();
        let _hook = DraftAf4BuildHookGuard::set(Box::new(move |head, _layout, hidden, tile| {
            let src = target_head_weight_handle(head).unwrap();
            if Arc::ptr_eq(&src, &bad_handle) {
                bad_calls_hook.fetch_add(1, Ordering::Relaxed);
                return Err(Error::from_reason(
                    "simulated optional Q4 draft head failure",
                ));
            }
            good_calls_hook.fetch_add(1, Ordering::Relaxed);
            build_draft_af4g64_head_impl(
                head,
                small_layout.valid_vocab_size,
                hidden,
                Some(small_layout),
                128,
                tile,
            )
        }));

        // Optional build error must fail soft (Ok(None), NOT Err) and record Failed sentinel.
        let first = draft.draft_af4g64_head(EmbeddedLmHead::Proj(&bad_head));
        assert!(
            first.as_ref().is_ok_and(Option::is_none),
            "optional Q4 draft head build failure must return Ok(None), got err={:?}",
            first.err()
        );
        assert_eq!(bad_calls.load(Ordering::Relaxed), 1);
        assert!(matches!(
            draft.compiled.draft_af4g64.lock().unwrap().as_ref(),
            Some(DraftAf4G64CacheEntry::Failed(_))
        ));

        // Repeated calls and resolve_draft_head / prebuild for the same source_handle must NOT retry.
        assert!(
            draft
                .draft_af4g64_head(EmbeddedLmHead::Proj(&bad_head))
                .unwrap()
                .is_none()
        );
        assert!(
            draft
                .resolve_draft_head(Some(EmbeddedLmHead::Proj(&bad_head)), false)
                .unwrap()
                .is_none()
        );
        assert_eq!(draft.prebuild_draft_af4g64_head(&bad_head), 0);
        assert_eq!(draft.weight_bytes, BASE_BYTES);
        assert_eq!(
            bad_calls.load(Ordering::Relaxed),
            1,
            "failed source_handle must be negative-cached without retry thrashing"
        );

        // A distinct target_head still builds cleanly and replaces the Failed sentinel.
        let built = draft
            .draft_af4g64_head(EmbeddedLmHead::Proj(&good_head))
            .unwrap()
            .expect("distinct target_head must build after a prior Failed sentinel");
        assert!(built.resident_bytes() > 0);
        assert_eq!(good_calls.load(Ordering::Relaxed), 1);
        assert_eq!(
            draft.prebuild_draft_af4g64_head(&good_head),
            built.resident_bytes()
        );
        assert_eq!(draft.weight_bytes, BASE_BYTES + built.resident_bytes());
        assert_eq!(good_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn metal_inkling2_full_200k_draft_af4g64_build_timing() {
        if !mlx_core::accelerator::metal_ops_available() || !kquant_tiled_enabled() {
            return;
        }
        const VOCAB: i64 = INKLING2_VOCAB_SIZE;
        const VALID_VOCAB: i64 = INKLING2_VALID_VOCAB_SIZE;
        const HIDDEN: i64 = 2_304;

        let tile_w = MxArray::from_uint32(
            &vec![0x8180_7f82u32; (256 * (HIDDEN / 4)) as usize],
            &[256, HIDDEN / 4],
        )
        .unwrap();
        let tile_s = MxArray::from_float32(
            &vec![0.01f32; (256 * (HIDDEN / 32)) as usize],
            &[256, HIDDEN / 32],
        )
        .unwrap()
        .astype(DType::Float16)
        .unwrap();
        let reps = (VOCAB / 256) as i32;
        let w = tile_w
            .tile(&[reps + 1, 1])
            .unwrap()
            .slice_axis(0, 0, VOCAB)
            .unwrap();
        let s = tile_s
            .tile(&[reps + 1, 1])
            .unwrap()
            .slice_axis(0, 0, VOCAB)
            .unwrap();
        let b = s
            .mul_scalar(-128.0)
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        MxArray::eval_arrays(&[&w, &s, &b]).unwrap();
        let mut ql = QuantizedLinear::new(w, s, Some(b), None, 32, 8, "affine".into());
        assert!(ql.try_compact_symmetric_q8_f16().unwrap());
        assert!(ql.is_symmetric_q8());
        ql.eval_packed_arrays("inkling2_200k_sym_q8_init").unwrap();

        let target_head = LinearProj::Quantized(ql);
        let layout =
            spanned_vocab_layout_for(VOCAB as usize, Some(VALID_VOCAB as usize), None).unwrap();

        let started = Instant::now();
        let built = build_draft_af4g64_head_impl(
            EmbeddedLmHead::Proj(&target_head),
            VALID_VOCAB,
            HIDDEN,
            Some(layout),
            DRAFT_AF4_CHUNK_ROWS,
            true,
        )
        .unwrap()
        .expect("full Inkling-2-Mini 200k a4g64@t64 draft head must build");
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[spanned_head] full [{VALID_VOCAB}, {HIDDEN}] Sym-Q8_0 -> {} built in {elapsed_ms:.1}ms ({:.1} MiB)",
            built.full_linear().mode(),
            built.resident_bytes() as f64 / (1024.0 * 1024.0),
        );
        assert_eq!(built.full_linear().mode(), "a4g64@t64");
        assert!(built.spanned_heads().is_some());
        drop(built);
        drop(target_head);
        mlx_core::array::synchronize();
        mlx_core::array::clear_cache();
    }

    #[test]
    fn qwen4_flash_next_spanned_layout_remapping_and_64_token_sliding_window() {
        let layout = qwen4_flash_next_spanned_layout(Some(QWEN4_FLASH_NEXT_SPANNED_LOW_END));
        assert_eq!(layout.vocab_size, 248_320);
        assert_eq!(layout.valid_vocab_size, 248_320);
        assert_eq!(layout.low_end, 148_288);
        assert_eq!(layout.high_start, 248_000);
        assert_eq!(layout.tail_tile_start, 248_000);
        assert_eq!(layout.tail_tile_end, 248_320);
        assert_eq!(layout.tail_skip_front, 0);
        assert_eq!(layout.tail_keep_end, 320);
        assert_eq!(layout.tail_tile_len(), 320);
        assert_eq!(layout.packed_vocab_size(), 148_608);
        assert_eq!(layout.id_shift, 99_712);

        // Low-end override parsing (EN/code 98_304 accepted; unaligned / OOB fall back to 148_288).
        assert_eq!(parse_qwen4_spanned_low_end(None), 148_288);
        assert_eq!(parse_qwen4_spanned_low_end(Some("98304")), 98_304);
        assert_eq!(parse_qwen4_spanned_low_end(Some("100")), 148_288);
        assert_eq!(parse_qwen4_spanned_low_end(Some("248000")), 148_288);
        assert_eq!(parse_qwen4_spanned_low_end(Some("bogus")), 148_288);

        let override_98k = qwen4_flash_next_spanned_layout(Some(98_304));
        assert_eq!(override_98k.low_end, 98_304);
        assert_eq!(override_98k.packed_vocab_size(), 98_304 + 320);
        assert_eq!(override_98k.id_shift, 248_000 - 98_304);

        // Exact wide-token predicate boundaries.
        assert!(!layout.is_wide_token(0));
        assert!(!layout.is_wide_token(148_287));
        assert!(layout.is_wide_token(148_288));
        assert!(layout.is_wide_token(247_999));
        assert!(!layout.is_wide_token(248_000));
        assert!(!layout.is_wide_token(248_319));

        // Exact candidate ID remapping.
        let packed = MxArray::from_int32(&[0, 148_287, 148_288, 148_607], &[1, 4]).unwrap();
        let remapped = remap_spanned_candidate_ids(&packed, layout)
            .unwrap()
            .to_int32()
            .unwrap();
        assert_eq!(remapped.as_ref(), &[0, 148_287, 248_000, 248_319]);

        // 64-token sliding window recovery (`SPANNED_VOCAB_WINDOW = 64`):
        // 1 wide token in history stays wide for 63 subsequent narrow history tokens + anchor,
        // then recovers narrow on the 64th consecutive in-subset token!
        let mut draft = tiny_inkling2_draft_for_head_tests();
        draft.config.vocab_size = QWEN38_SPANNED_VOCAB_SIZE as usize;
        draft.configure_qwen4_flash_next_draft_head_with_layout(layout);
        let mut ctx = super::super::cache::DFlash2ContextCache::new(&draft.config);

        assert!(!ctx.wide_vocab_window(layout, 42));
        assert!(ctx.wide_vocab_window(layout, 150_000));
        assert!(!ctx.wide_vocab_window(layout, 248_077)); // mask / special token in tail span

        ctx.token_history.push(150_000); // 1 wide token in history
        for _ in 0..62 {
            ctx.token_history.push(100);
        }
        // History has [150_000, 100 x 62] (63 tokens): 150_000 is still in the last 63 tokens.
        assert!(draft.context_wide_vocab(&ctx, 100));

        // Push 1 more narrow token -> history tail of 63 is all 100, plus narrow anchor = 64 narrow tokens!
        ctx.token_history.push(100);
        assert!(
            !draft.context_wide_vocab(&ctx, 100),
            "64 consecutive narrow tokens must recover spanned head"
        );
        // A wide anchor immediately switches back to wide vocab.
        assert!(draft.context_wide_vocab(&ctx, 200_000));
    }

    #[test]
    fn qwen4_opt_in_prebuild_q4_and_zero_ram_spanned_q8_fallback_on_metal() {
        if !mlx_core::accelerator::metal_ops_available() {
            return;
        }
        // `low_end = 1536 > 1024` exercises `dense_nax` on Q8_0 fallback;
        // `tail = 128 <= 1024` exercises `dense_decode_rows` on Q8_0 fallback.
        const VOCAB: i64 = 2048;
        const HIDDEN: i64 = 1024;
        let layout = SpannedVocabLayout {
            vocab_size: VOCAB,
            valid_vocab_size: VOCAB,
            low_end: 1536,
            high_start: 1920,
            tail_tile_start: 1920,
            tail_tile_end: VOCAB,
            tail_skip_front: 0,
            tail_keep_end: 128,
            id_shift: 1920 - 1536,
        };

        // Build affine Q8_0 g32 with explicit Float16 scales + biases matching
        // `qwen4_exp`'s `output.weight` format.
        let groups_q8 = (HIDDEN / 32) as usize;
        let mut q8_words = vec![0u32; (VOCAB * (HIDDEN / 4)) as usize];
        let mut q8_scales = vec![0.0f32; VOCAB as usize * groups_q8];
        for row in 0..VOCAB as usize {
            for g in 0..groups_q8 {
                let sc = 0.002 + ((row * 31 + g * 7) % 19) as f32 * 0.0005;
                q8_scales[row * groups_q8 + g] = sc;
                for q in 0..8 {
                    let mut word = 0u32;
                    for b in 0..4 {
                        let qi = (((row * 17 + g * 13 + q * 5 + b * 3) % 201) as i32 - 100) as i8;
                        let byte = (qi as u8) ^ 0x80;
                        word |= u32::from(byte) << (b * 8);
                    }
                    q8_words[row * (HIDDEN / 4) as usize + g * 8 + q] = word;
                }
            }
        }
        let q8_w = MxArray::from_uint32(&q8_words, &[VOCAB, HIDDEN / 4]).unwrap();
        let q8_s = MxArray::from_float32(&q8_scales, &[VOCAB, groups_q8 as i64])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let q8_b = q8_s
            .mul_scalar(-128.0)
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        MxArray::eval_arrays(&[&q8_w, &q8_s, &q8_b]).unwrap();
        let target_ql = QuantizedLinear::new(q8_w, q8_s, Some(q8_b), None, 32, 8, "affine".into());

        let mut draft = tiny_inkling2_draft_for_head_tests();
        draft.config.vocab_size = VOCAB as usize;
        draft.config.valid_vocab_size = None;
        draft.config.hidden_size = HIDDEN as usize;
        draft.configure_qwen4_flash_next_draft_head_with_layout(layout);
        assert!(draft.has_spanned_metal_head());

        // 1. Eager Q4 prebuild from `&QuantizedLinear` builds a4g64@t64 + zero-copy spanned views.
        let base_weight_bytes = draft.weight_bytes;
        let built_bytes = draft.prebuild_draft_af4g64_head_from_qlinear(&target_ql);
        assert!(built_bytes > 0, "opt-in Q4 prebuild must succeed on Metal");
        assert_eq!(draft.weight_bytes, base_weight_bytes + built_bytes);
        assert!(draft.has_prebuilt_draft_af4g64_head());

        let narrow_q4 = draft
            .resolve_draft_head(Some(EmbeddedLmHead::Quantized(&target_ql)), false)
            .unwrap()
            .expect("narrow turn must resolve to Q4 spanned head");
        assert_eq!(narrow_q4.spanned_layout(), Some(layout));
        let wide_q4 = draft
            .resolve_draft_head(Some(EmbeddedLmHead::Quantized(&target_ql)), true)
            .unwrap()
            .expect("wide turn must resolve to full Q4 head");
        assert_eq!(wide_q4.spanned_layout(), None);

        // Verify M=8 NAX block proposal path produces expected packed spanned shape.
        let x_vals: Vec<f32> = (0..(8 * HIDDEN) as usize)
            .map(|i| (((i * 73 + 11) % 257) as f32 / 128.0 - 1.0) * 0.4)
            .collect();
        let block_x = MxArray::from_float32(&x_vals, &[1, 8, HIDDEN])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let draft_x = block_x.slice_axis(1, 1, 8).unwrap();
        let y_q4_prop = narrow_q4
            .forward_proposal_logits(&block_x, &draft_x, 1, 8)
            .unwrap();
        assert_eq!(y_q4_prop.shape().unwrap().as_ref(), &[1, 7, 1664]);

        // 2. Evicting Q4 head reclaims bytes AND falls back to zero-RAM spanned Q8_0 on narrow turns!
        let freed = draft.disable_draft_af4g64_head();
        assert_eq!(freed, built_bytes);
        assert_eq!(draft.weight_bytes, base_weight_bytes);
        assert!(!draft.has_prebuilt_draft_af4g64_head());

        let narrow_q8 = draft
            .resolve_draft_head(Some(EmbeddedLmHead::Quantized(&target_ql)), false)
            .unwrap()
            .expect("narrow turn after Q4 eviction must fall back to zero-RAM spanned Q8_0");
        assert_eq!(narrow_q8.spanned_layout(), Some(layout));
        let ResolvedDraftHead::Spanned(ref spanned_q8) = narrow_q8 else {
            panic!("expected ResolvedDraftHead::Spanned for zero-RAM Q8_0 fallback");
        };
        assert_eq!(spanned_q8.low_linear().mode(), "affine");
        assert_eq!(spanned_q8.low_linear().bits(), 8);

        // Wide turn after Q4 eviction falls back to `None` (caller runs full target Q8_0 head).
        assert!(
            draft
                .resolve_draft_head(Some(EmbeddedLmHead::Quantized(&target_ql)), true)
                .unwrap()
                .is_none()
        );

        // Verify zero-RAM spanned Q8_0 logits match exact slices of full Q8_0 logits!
        let y_spanned = narrow_q8
            .forward_proposal_logits(&block_x, &draft_x, 1, 8)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let y_full_arr = target_ql.forward(&draft_x).unwrap();
        let y_ref = MxArray::concatenate(
            &y_full_arr.slice_axis(2, 0, layout.low_end).unwrap(),
            &y_full_arr
                .slice_axis(2, layout.tail_tile_start, layout.tail_tile_end)
                .unwrap(),
            2,
        )
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();
        assert_eq!(y_spanned.len(), y_ref.len());
        for (i, (&got, &want)) in y_spanned.iter().zip(y_ref.iter()).enumerate() {
            let tol = 2e-2 + 1.5e-2 * want.abs();
            assert!(
                (got - want).abs() <= tol,
                "zero-RAM spanned Q8_0 fallback mismatch at {i}: got={got} want={want} (tol={tol})"
            );
        }
    }
}
