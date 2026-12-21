#[allow(unused_imports)]
pub(crate) use mlx_core::array::{DType, MxArray};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::backend::{
    ChatBackend, ChunkSink, DecodeStep, FinalizeArgs, PagedBackend, PagedPrefix, ResetScope,
    SaveStateArgs, StreamEmitter, TurnOutput, TurnSetup, WholeTurnArgs,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::hybrid_scheduler::ScheduledPrefillPass;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::plan::{
    ExecutionPlan, MediaCapabilities, MediaPlan, PagedAttentionPlan, SpeculativeKind,
    SpeculativePlan,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::types::{
    ChatConfig, ChatResult, ChatStreamChunk, PrefixBreakpointHint,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::attention::global_log_scale_tau_for_positions;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::attn_res::{ATTN_RES_EPS, apply_sublayer_rms_norm};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::config::Inkling2Config;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::dflash2::Inkling2DraftContext;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::dspark::Inkling2DsparkContext;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::kernels::{
    Inkling2KvDtype, inkling2_block_attn_res, inkling2_lm_head_softcap,
    inkling2_lm_head_softcap_argmax, inkling2_paged_attention_ex_tree,
    inkling2_paged_prefill_attention_ex_tree, inkling2_paged_prefill_mpp_supported,
    inkling2_qr_clip, inkling2_qr_clip_sconv_k4_kv_prep_paged_tree,
};
#[cfg(target_os = "macos")]
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::kernels::{
    inkling2_oproj_sconv_k4_ragged_attn_res_tree, inkling2_oproj_sconv_k4_ragged_tree,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::kv_cache::{
    Inkling2KVCacheCoordinator, Inkling2PagedConfig, default_inkling2_paged_prefill_max_chunk,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::model::{
    AttnInputNorm, Inkling2Inner, Inkling2PhysicalLayer,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::paged_forward::*;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::short_conv::{
    Inkling2ShortConvState, Inkling2ShortConvTape, StreamShortConvTape, VisitShortConvState,
    VisitShortConvTape, fused_short_conv_kv_prep_taped_tree,
    fused_short_conv_ragged_residual_taped_tree,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::state_disk::{
    BoundaryDraftWindow, CaptureOptions, Inkling2StateStore, PackedDraftWindow,
    planned_rolling_checkpoints,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::vision::{
    expand_image_tokens, expand_image_tokens_with_spans, probe_image_grid_bytes,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2_state::store::StateClass;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::draft_context::DraftContextWindow;
#[allow(unused_imports)]
pub(crate) use mlx_core::stream::{Stream, StreamContext};
#[allow(unused_imports)]
pub(crate) use mlx_core::tokenizer::{ChatMessage, Qwen3Tokenizer, ToolDefinition};
#[allow(unused_imports)]
pub(crate) use mlx_core::tools::inkling::{
    CONTENT_MODEL_END_SAMPLING_ID, CONTENT_THINKING_ID, END_MESSAGE_ID, IMAGE_PAD_ID,
    Inkling2RenderOptions, InklingOutputMarkerIds, InklingParserState, InklingStreamParser,
    InklingToolSpec, count_inkling2_reasoning_tokens_with_ids, parse_inkling2_tokens,
    parse_reasoning_effort, render_inkling2_chat_messages_to_ids,
    render_inkling2_chat_messages_to_ids_with_boundaries_and_hints,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::transformer::paged_kv_cache_adapter::{
    PagedKVCacheAdapter, PagedRaggedRow, SeqId,
};
#[allow(unused_imports)]
pub(crate) use mlx_paged_attn::CacheRecency;
#[allow(unused_imports)]
pub(crate) use mlx_paged_attn::prefill_plan::{self, Pass};
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};
#[allow(unused_imports)]
pub(crate) use std::collections::hash_map::Entry;
#[allow(unused_imports)]
pub(crate) use std::collections::{BTreeSet, HashMap, HashSet};
#[allow(unused_imports)]
pub(crate) use std::sync::Arc;
#[allow(unused_imports)]
pub(crate) use std::sync::atomic::{AtomicBool, Ordering};
#[allow(unused_imports)]
pub(crate) use std::time::Instant;

mod tests {
    use std::path::Path;

    use mlx_core::models::inkling2::kv_cache::Inkling2PagedConfig;
    use mlx_core::models::inkling2::persistence::load_from_dir_with_paged_config;
    use mlx_core::tools::inkling::{
        CONTENT_MODEL_END_SAMPLING_ID, Inkling2RenderOptions, InklingMessage, InklingStreamParser,
        render_inkling2_messages_to_ids,
    };
    use mlx_core::transformer::kv_cache::KvFormat;
    use mlx_core::transformer::paged_kv_cache_adapter::PagedRaggedRow;

    use super::*;
    use crate::support::test_real_model_path;

    fn decode_and_parse(
        tokenizer: &Qwen3Tokenizer,
        prompt_ids: &[u32],
        gen_ids: &[u32],
    ) -> (String, String, String) {
        let mut parser = InklingStreamParser::from_prompt_tokens(prompt_ids);
        for &tok in gen_ids {
            let piece = tokenizer.decode_sync(&[tok], false).unwrap_or_default();
            let _ = parser.push_token(tok, &piece);
        }
        let _ = parser.flush();
        let raw = tokenizer.decode_sync(gen_ids, false).unwrap_or_default();
        (
            raw,
            parser.thinking().unwrap_or_default(),
            parser.content().to_string(),
        )
    }

    fn token_match_stats(reference: &[u32], candidate: &[u32]) -> (usize, usize, usize) {
        let n = reference.len().min(candidate.len());
        let mut exact = 0usize;
        let mut prefix_match = 0usize;
        let mut prefix_broken = false;
        for i in 0..n {
            if reference[i] == candidate[i] {
                exact += 1;
                if !prefix_broken {
                    prefix_match += 1;
                }
            } else {
                prefix_broken = true;
            }
        }
        (exact, prefix_match, n)
    }

    /// End-to-end real-model parity + throughput gate on `/Users/brooklyn/.mlx-node/models/inkling-2-mini-gguf`:
    /// - Short prompt (< 256 tokens): BF16 KV & INT8 32-token KTM vs flat reference
    /// - Long prompt (> 1,500 tokens, explicitly crossing `sliding_window = 1024`):
    ///   verifies SWA block pruning, relative bias at `d >= 1024`, BF16 parity & INT8 KTM parity
    /// - Batched `[2, 1]` decode parity & 8-row ragged verify parity
    /// - Logs prefill tok/s and decode tok/s on M5 Max!
    #[tokio::test]
    #[ignore = "loads real ~18 GB Inkling-2-Mini GGUF model from disk"]
    async fn inkling2_paged_vs_flat_parity() {
        let model_path = test_real_model_path();
        let model_dir = Path::new(&model_path);
        assert!(
            model_dir.exists(),
            "Real model path missing: {}",
            model_dir.display()
        );

        let t0 = Instant::now();
        // Start with default INT8 32-token KTM config (sized for 4096 tokens so switching formats
        // during the test stays fast and lightweight in memory).
        let mut model = load_from_dir_with_paged_config(
            &model_path,
            Some(Inkling2PagedConfig {
                kv_format: KvFormat::Int8,
                block_size: 32,
                max_model_len: 4096,
                max_chunk: 2048,
                max_concurrent_sequences: 2,
                gpu_memory_mb: None,
            }),
        )
        .await
        .expect("load Inkling-2-Mini GGUF");
        eprintln!(
            "[inkling2_paged_vs_flat_parity] Loaded model in {:.2}s (mpp_supported={})",
            t0.elapsed().as_secs_f64(),
            inkling2_paged_prefill_mpp_supported()
        );
        let tokenizer = model
            .tokenizer
            .clone()
            .expect("Expected embedded Inkling2 tokenizer");

        let opts = Inkling2RenderOptions {
            reasoning_effort: 0.1,
            ..Default::default()
        };

        // ------------------------------------------------------------------
        // 1. Short prompt (< 256 tokens)
        // ------------------------------------------------------------------
        let short_msgs = vec![InklingMessage::user("What is 2 + 2? Answer briefly.")];
        let short_prompt = render_inkling2_messages_to_ids(&short_msgs, tokenizer.as_ref(), &opts)
            .expect("render short prompt");
        assert!(
            short_prompt.len() < 256,
            "Expected short prompt < 256 tokens, got {}",
            short_prompt.len()
        );

        let max_new_short = 64usize;
        let flat_short = model
            .generate_greedy(
                &short_prompt,
                None,
                max_new_short,
                &[CONTENT_MODEL_END_SAMPLING_ID],
            )
            .expect("flat short greedy");
        let (flat_short_raw, _, flat_short_content) =
            decode_and_parse(tokenizer.as_ref(), &short_prompt, &flat_short);
        eprintln!(
            "[SHORT flat] prompt={} gen={} content={:?} raw={:?}",
            short_prompt.len(),
            flat_short.len(),
            flat_short_content,
            flat_short_raw
        );

        // Short prompt: INT8 32-token KTM
        let (int8_short, int8_short_perf) = model
            .generate_greedy_paged(
                &short_prompt,
                None,
                max_new_short,
                &[CONTENT_MODEL_END_SAMPLING_ID],
            )
            .expect("paged INT8 short greedy");
        let (int8_short_raw, _, int8_short_content) =
            decode_and_parse(tokenizer.as_ref(), &short_prompt, &int8_short);
        let (int8_s_exact, int8_s_prefix, int8_s_n) = token_match_stats(&flat_short, &int8_short);
        eprintln!(
            "[SHORT INT8-KTM] prompt={} gen={} exact={int8_s_exact}/{int8_s_n} prefix={int8_s_prefix} \
             prefill={:.1} tok/s decode={:.1} tok/s content={:?}",
            short_prompt.len(),
            int8_short.len(),
            int8_short_perf.prefill_tok_per_sec,
            int8_short_perf.decode_tok_per_sec,
            int8_short_content
        );
        assert!(
            int8_short_content.contains('4') || int8_short_raw.contains('4'),
            "INT8 short answer must contain '4': {int8_short_raw:?}"
        );

        // ------------------------------------------------------------------
        // 2. Long prompt (> 1,500 tokens, explicitly crossing sliding_window = 1024!)
        // ------------------------------------------------------------------
        // Place a clear secret code near the beginning (token ~40, well outside SWA=1024
        // by the end of the prompt — ONLY Global attention can retrieve it!) and a second
        // fact near the end (inside SWA=1024).
        let mut long_body =
            String::from("Record the vault key: ALPHA-7391. Below is a long log archive.\n");
        for i in 1..=95 {
            long_body.push_str(&format!(
                "Entry {i:03}: sensor telemetry nominal at sector {s}; temperature 21.{t} C; \
                 pressure 101.{p} kPa; checksum OK.\n",
                s = (i % 12) + 1,
                t = i % 10,
                p = (i * 3) % 10,
            ));
        }
        long_body.push_str(
            "Final instruction: State ONLY the vault key from the very first line of this prompt.",
        );
        let long_msgs = vec![InklingMessage::user(long_body)];
        let long_prompt = render_inkling2_messages_to_ids(&long_msgs, tokenizer.as_ref(), &opts)
            .expect("render long prompt");
        assert!(
            long_prompt.len() > 1500,
            "Expected long prompt > 1500 tokens, got {}",
            long_prompt.len()
        );
        eprintln!(
            "[LONG prompt] {} tokens (crosses sliding_window=1024!)",
            long_prompt.len()
        );

        let max_new_long = 48usize;
        let t_flat_long = Instant::now();
        let flat_long = model
            .generate_greedy(
                &long_prompt,
                None,
                max_new_long,
                &[CONTENT_MODEL_END_SAMPLING_ID],
            )
            .expect("flat long greedy");
        let (flat_long_raw, _, flat_long_content) =
            decode_and_parse(tokenizer.as_ref(), &long_prompt, &flat_long);
        eprintln!(
            "[LONG flat] gen={} in {:.2}s content={:?} raw={:?}",
            flat_long.len(),
            t_flat_long.elapsed().as_secs_f64(),
            flat_long_content,
            flat_long_raw
        );

        // Long prompt: INT8 32-token KTM
        let (int8_long, int8_long_perf) = model
            .generate_greedy_paged(
                &long_prompt,
                None,
                max_new_long,
                &[CONTENT_MODEL_END_SAMPLING_ID],
            )
            .expect("paged INT8 long greedy");
        let (int8_long_raw, _, int8_long_content) =
            decode_and_parse(tokenizer.as_ref(), &long_prompt, &int8_long);
        let (int8_l_exact, int8_l_prefix, int8_l_n) = token_match_stats(&flat_long, &int8_long);
        eprintln!(
            "[LONG INT8-KTM] gen={} exact={int8_l_exact}/{int8_l_n} prefix={int8_l_prefix} \
             swa_pruned={} prefill={:.1} tok/s decode={:.1} tok/s content={:?}",
            int8_long.len(),
            int8_long_perf.swa_blocks_pruned,
            int8_long_perf.prefill_tok_per_sec,
            int8_long_perf.decode_tok_per_sec,
            int8_long_content
        );
        assert!(
            int8_long_perf.swa_blocks_pruned > 0,
            "Expected SWA blocks pruned for >1500 token prompt!"
        );
        assert!(
            int8_long_content.contains("ALPHA-7391") || int8_long_raw.contains("ALPHA-7391"),
            "INT8 long prompt must recall ALPHA-7391 across d>=1024: {int8_long_raw:?}"
        );

        // ------------------------------------------------------------------
        // 3. Switch paged runtime to BF16 (`block_size = 32`) and verify strict parity
        // ------------------------------------------------------------------
        let bf16_cfg = Inkling2PagedConfig {
            kv_format: KvFormat::Bf16,
            block_size: 32,
            max_model_len: 4096,
            max_chunk: 2048,
            max_concurrent_sequences: 2,
            gpu_memory_mb: None,
        };
        model.enable_paged(bf16_cfg).expect("switch to BF16 KV");

        let (bf16_short, bf16_short_perf) = model
            .generate_greedy_paged(
                &short_prompt,
                None,
                max_new_short,
                &[CONTENT_MODEL_END_SAMPLING_ID],
            )
            .expect("paged BF16 short greedy");
        let (bf16_short_raw, _, bf16_short_content) =
            decode_and_parse(tokenizer.as_ref(), &short_prompt, &bf16_short);
        let (bf16_s_exact, bf16_s_prefix, bf16_s_n) = token_match_stats(&flat_short, &bf16_short);
        eprintln!(
            "[SHORT BF16] gen={} exact={bf16_s_exact}/{bf16_s_n} prefix={bf16_s_prefix} \
             prefill={:.1} tok/s decode={:.1} tok/s content={:?}",
            bf16_short.len(),
            bf16_short_perf.prefill_tok_per_sec,
            bf16_short_perf.decode_tok_per_sec,
            bf16_short_content
        );
        assert!(
            bf16_short_content.contains('4') || bf16_short_raw.contains('4'),
            "BF16 short answer must contain '4': {bf16_short_raw:?}"
        );
        // BF16 KV must achieve exact or near-exact greedy token match with flat!
        assert!(
            bf16_s_exact * 100 >= bf16_s_n * 90,
            "BF16 short parity too low: exact={bf16_s_exact}/{bf16_s_n}, flat={flat_short:?}, bf16={bf16_short:?}"
        );

        let (bf16_long, bf16_long_perf) = model
            .generate_greedy_paged(
                &long_prompt,
                None,
                max_new_long,
                &[CONTENT_MODEL_END_SAMPLING_ID],
            )
            .expect("paged BF16 long greedy");
        let (bf16_long_raw, _, bf16_long_content) =
            decode_and_parse(tokenizer.as_ref(), &long_prompt, &bf16_long);
        let (bf16_l_exact, bf16_l_prefix, bf16_l_n) = token_match_stats(&flat_long, &bf16_long);
        eprintln!(
            "[LONG BF16] gen={} exact={bf16_l_exact}/{bf16_l_n} prefix={bf16_l_prefix} \
             swa_pruned={} prefill={:.1} tok/s decode={:.1} tok/s content={:?}",
            bf16_long.len(),
            bf16_long_perf.swa_blocks_pruned,
            bf16_long_perf.prefill_tok_per_sec,
            bf16_long_perf.decode_tok_per_sec,
            bf16_long_content
        );
        assert!(
            bf16_long_perf.swa_blocks_pruned > 0,
            "Expected SWA blocks pruned for BF16 >1500 token prompt!"
        );
        assert!(
            bf16_long_content.contains("ALPHA-7391") || bf16_long_raw.contains("ALPHA-7391"),
            "BF16 long prompt must recall ALPHA-7391 across d>=1024: {bf16_long_raw:?}"
        );
        assert!(
            bf16_l_exact * 100 >= bf16_l_n * 90,
            "BF16 long parity too low: exact={bf16_l_exact}/{bf16_l_n}, flat={flat_long:?}, bf16={bf16_long:?}"
        );

        // ------------------------------------------------------------------
        // 4. Batched `[2, 1]` decode + 8-row ragged verify smoke/parity
        // ------------------------------------------------------------------
        model.reset_paged_sequence(10).expect("reset seq 10");
        model.reset_paged_sequence(11).expect("reset seq 11");
        let (l10, _) = model
            .paged_prefill_sequence(10, &short_prompt, None)
            .expect("prefill seq 10");
        let (l11, _) = model
            .paged_prefill_sequence(11, &short_prompt, None)
            .expect("prefill seq 11");
        let tok10 = l10
            .argmax(-1, Some(false))
            .unwrap()
            .item_at_int32(0)
            .unwrap() as u32;
        let tok11 = l11
            .argmax(-1, Some(false))
            .unwrap()
            .item_at_int32(0)
            .unwrap() as u32;
        assert_eq!(tok10, tok11);

        let batch_logits = model
            .paged_decode_step_batched(&[(10, tok10), (11, tok11)])
            .expect("batched [2, 1] decode");
        assert_eq!(batch_logits.shape().unwrap()[0], 2);
        let batch_argmax = batch_logits
            .argmax(-1, Some(false))
            .unwrap()
            .to_int32()
            .unwrap();
        assert_eq!(
            batch_argmax[0], batch_argmax[1],
            "Identical sequences in batched [2, 1] decode must agree"
        );
        assert_eq!(
            batch_argmax[0] as u32, bf16_short[1],
            "Batched [2, 1] decode token must match single-sequence paged decode"
        );
        let _ = model.settle_paged_step(10);
        let _ = model.settle_paged_step(11);

        // 8-row varlen verify test (using SpecPagedCache!)
        let verify_len = 8usize.min(bf16_short.len().saturating_sub(2));
        if verify_len >= 2 {
            let verify_toks = bf16_short[2..2 + verify_len].to_vec();
            let first_pos = model
                .paged_coordinator()
                .unwrap()
                .request_token_count_all(10)
                .unwrap();
            let conv_snap = model.snapshot_paged_conv_state(10).unwrap();
            let ticket = {
                use mlx_core::engine::spec_paged::SpecPagedCache;
                let coord = model.paged_coordinator_mut().unwrap();
                assert!(coord.reserve_lookahead(10, verify_toks.len()).unwrap());
                coord.record_verify(10, &verify_toks).unwrap()
            };
            let (v_logits, taps) = model
                .paged_verify_ragged(
                    &[(
                        PagedRaggedRow {
                            seq_id: 10,
                            first_logical_position: first_pos,
                            query_len: verify_toks.len() as u32,
                        },
                        verify_toks.clone(),
                    )],
                    &[5, 47],
                )
                .expect("ragged verify");
            assert_eq!(v_logits.shape().unwrap()[0] as usize, verify_toks.len());
            assert_eq!(taps.len(), 2);
            let v_argmax = v_logits
                .argmax(-1, Some(false))
                .unwrap()
                .to_int32()
                .unwrap();
            for i in 0..verify_toks.len().saturating_sub(1) {
                assert_eq!(
                    v_argmax[i] as u32,
                    verify_toks[i + 1],
                    "Verify row {i} greedy argmax should match autoregressive continuation"
                );
            }
            // Rollback verify rows cleanly via SpecPagedCache!
            {
                use mlx_core::engine::spec_paged::SpecPagedCache;
                let coord = model.paged_coordinator_mut().unwrap();
                coord.commit_cycle(10, ticket, 0).unwrap();
                assert_eq!(
                    coord.frontier(10).unwrap().attn_tokens,
                    u64::from(first_pos)
                );
            }
            model.restore_paged_conv_state(10, conv_snap);
            eprintln!(
                "[VERIFY {} rows] matched AR continuation and rolled back cleanly!",
                verify_toks.len()
            );
        }
    }
}

mod stream_emitter_tests {
    use std::cell::RefCell;

    use serde_json::json;
    use tokenizers::{AddedToken, Tokenizer};

    use super::{Inkling2StreamEmitter, finalize_inkling2_turn};
    use mlx_core::engine::backend::{ChunkSink, FinalizeArgs, StreamEmitter};
    use mlx_core::engine::penalties::ReasoningOutcome;
    use mlx_core::engine::types::{ChatResult, ChatStreamChunk};
    use mlx_core::tokenizer::Qwen3Tokenizer;
    use mlx_core::tools::inkling::{
        CONTENT_INVOKE_TOOL_JSON, CONTENT_INVOKE_TOOL_JSON_ID, CONTENT_MODEL_END_SAMPLING,
        CONTENT_MODEL_END_SAMPLING_ID, CONTENT_TEXT, CONTENT_TEXT_ID, CONTENT_THINKING,
        CONTENT_THINKING_ID, END_MESSAGE, END_MESSAGE_ID, INKLING2_CONTROL_TOKENS,
        InklingParserState, MESSAGE_MODEL, MESSAGE_MODEL_ID, MESSAGE_USER_ID,
        parse_inkling2_output, parse_inkling2_output_with_state,
    };

    #[derive(Default)]
    struct VecSink {
        chunks: RefCell<Vec<ChatStreamChunk>>,
    }

    impl VecSink {
        fn chunks(&self) -> Vec<ChatStreamChunk> {
            self.chunks.borrow().clone()
        }
    }

    impl ChunkSink for VecSink {
        fn send(&self, chunk: napi::bindgen_prelude::Result<ChatStreamChunk>) {
            self.chunks
                .borrow_mut()
                .push(chunk.expect("stream chunk should be Ok"));
        }
    }

    fn build_test_tokenizer() -> Qwen3Tokenizer {
        let mut vocab = serde_json::Map::new();
        for (i, ch) in (32u8..=126u8).enumerate() {
            vocab.insert((ch as char).to_string(), json!(i));
        }
        vocab.insert("\n".to_string(), json!(95));
        let tokenizer_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Split",
                "pattern": { "Regex": "." },
                "behavior": "Isolated",
                "invert": false
            },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": "?"
            }
        });
        let mut tok = Tokenizer::from_bytes(tokenizer_json.to_string().as_bytes())
            .expect("build WordLevel tokenizer");
        let added: Vec<AddedToken> = INKLING2_CONTROL_TOKENS
            .iter()
            .map(|&s| AddedToken::from(s, true))
            .collect();
        tok.add_special_tokens(added)
            .expect("register Inkling2 special tokens");
        Qwen3Tokenizer::from_tokenizer(tok, None).expect("wrap Qwen3Tokenizer")
    }

    fn make_final_result(raw_text: &str, include_reasoning: bool) -> ChatResult {
        let parsed = parse_inkling2_output(raw_text);
        ChatResult {
            text: parsed.text,
            tool_calls: parsed.tool_calls,
            thinking: if include_reasoning {
                parsed.thinking
            } else {
                None
            },
            thinking_enabled: false,
            num_tokens: 10,
            prompt_tokens: 5,
            reasoning_tokens: 0,
            reasoning_close: None,
            reasoning_cut_at: None,
            reasoning_cycle_period: None,
            reasoning_stray_closes: None,
            finish_reason: "stop".to_string(),
            raw_text: raw_text.to_string(),
            public_raw_text: None,
            cached_tokens: 0,
            performance: None,
            prompt_parts: None,
        }
    }

    fn collect_streamed(chunks: &[ChatStreamChunk]) -> (String, String, &ChatStreamChunk) {
        let (done_chunk, deltas) = chunks.split_last().expect("expected terminal chunk");
        assert!(done_chunk.done, "last chunk must be done: true");
        assert_eq!(done_chunk.is_reasoning, None);
        assert_eq!(done_chunk.text_authoritative, Some(true));

        let mut reasoning = String::new();
        let mut content = String::new();
        for c in deltas {
            assert!(!c.done, "non-terminal chunk must have done: false");
            assert!(
                !c.text.is_empty(),
                "emitter must not send empty delta chunks"
            );
            match c.is_reasoning {
                Some(true) => reasoning.push_str(&c.text),
                Some(false) => content.push_str(&c.text),
                None => panic!("delta chunk must tag is_reasoning"),
            }
        }
        (reasoning, content, done_chunk)
    }

    fn assert_no_protocol_leaks(text: &str) {
        for marker in INKLING2_CONTROL_TOKENS {
            assert!(
                !text.contains(marker),
                "leaked Inkling2 marker {marker:?} in {text:?}"
            );
        }
    }

    #[test]
    fn thinking_and_answer_respects_include_reasoning_flag() {
        let raw = concat!(
            "<|message_model|><|content_thinking|>Let me add 2 + 2 = 4.<|end_message|>",
            "<|message_model|><|content_text|>The answer is 4.<|end_message|>",
            "<|content_model_end_sampling|>",
        );
        let pieces = [
            MESSAGE_MODEL,
            CONTENT_THINKING,
            "Let me add ",
            "2 + 2 = 4.",
            END_MESSAGE,
            MESSAGE_MODEL,
            CONTENT_TEXT,
            "The answer ",
            "is 4.",
            END_MESSAGE,
            CONTENT_MODEL_END_SAMPLING,
        ];

        // include_reasoning = true: thinking arrives tagged is_reasoning=true, answer as false
        let sink_with = VecSink::default();
        let mut emitter_with = Inkling2StreamEmitter::new();
        for piece in pieces {
            // Note: Inkling2StreamEmitter parses Inkling wire markers directly, ignoring the
            // engine's token-level `is_reasoning` hint.
            emitter_with.on_token_text(piece, false, true, &sink_with);
        }
        let result_with = make_final_result(raw, true);
        emitter_with.finish(&result_with, &sink_with);

        let chunks_with = sink_with.chunks();
        let (reasoning_with, content_with, done_with) = collect_streamed(&chunks_with);
        assert_eq!(reasoning_with, "Let me add 2 + 2 = 4.");
        assert_eq!(content_with, "The answer is 4.");
        assert_eq!(done_with.text, result_with.text);
        assert_eq!(
            done_with.thinking,
            Some("Let me add 2 + 2 = 4.".to_string())
        );
        assert_no_protocol_leaks(&reasoning_with);
        assert_no_protocol_leaks(&content_with);

        // include_reasoning = false: zero reasoning deltas emitted, answer still streams cleanly
        let sink_without = VecSink::default();
        let mut emitter_without = Inkling2StreamEmitter::new();
        for piece in pieces {
            emitter_without.on_token_text(piece, false, false, &sink_without);
        }
        let result_without = make_final_result(raw, false);
        emitter_without.finish(&result_without, &sink_without);

        let chunks_without = sink_without.chunks();
        let (reasoning_without, content_without, done_without) = collect_streamed(&chunks_without);
        assert!(
            reasoning_without.is_empty(),
            "include_reasoning=false must emit zero reasoning deltas, got {reasoning_without:?}"
        );
        assert_eq!(content_without, "The answer is 4.");
        assert_eq!(done_without.text, result_without.text);
        assert_eq!(done_without.thinking, None);
        assert_no_protocol_leaks(&content_without);
    }

    #[test]
    fn tool_calls_thinking_and_text_never_leak_markers_headers_or_json() {
        let raw = concat!(
            "<|message_model|><|content_thinking|>Need SF weather.<|end_message|>",
            "<|message_model|>get_weather<|content_invoke_tool_json|>",
            r#"{"name":"get_weather","args":{"city":"SF"}}"#,
            "<|end_message|>",
            "<|message_model|><|content_text|>Checking SF weather now.<|end_message|>",
            "<|content_model_end_sampling|>",
        );
        let pieces = [
            MESSAGE_MODEL,
            CONTENT_THINKING,
            "Need SF ",
            "weather.",
            END_MESSAGE,
            MESSAGE_MODEL,
            "get_",
            "weather",
            CONTENT_INVOKE_TOOL_JSON,
            r#"{"name":"get_weather","#,
            r#""args":{"city":"SF"}}"#,
            END_MESSAGE,
            MESSAGE_MODEL,
            CONTENT_TEXT,
            "Checking SF ",
            "weather now.",
            END_MESSAGE,
            CONTENT_MODEL_END_SAMPLING,
        ];

        for include_reasoning in [true, false] {
            let sink = VecSink::default();
            let mut emitter = Inkling2StreamEmitter::new();
            for piece in pieces {
                emitter.on_token_text(piece, false, include_reasoning, &sink);
            }
            let result = make_final_result(raw, include_reasoning);
            emitter.finish(&result, &sink);

            let chunks = sink.chunks();
            let (reasoning, content, done) = collect_streamed(&chunks);
            if include_reasoning {
                assert_eq!(reasoning, "Need SF weather.");
            } else {
                assert!(reasoning.is_empty());
            }
            assert_eq!(content, "Checking SF weather now.");
            assert!(!content.contains("get_weather"));
            assert!(!content.contains(r#""args""#));
            assert_no_protocol_leaks(&reasoning);
            assert_no_protocol_leaks(&content);

            let tool_calls = done.tool_calls.as_ref().expect("terminal tool_calls");
            assert_eq!(tool_calls.len(), 1);
            assert_eq!(tool_calls[0].status, "ok");
            assert_eq!(tool_calls[0].name, "get_weather");
            assert_eq!(tool_calls[0].arguments, json!({"city": "SF"}));
        }
    }

    #[test]
    fn partial_protocol_tags_split_across_chunks_never_leak() {
        let raw = concat!(
            "<|message_model|><|content_thinking|>Compare a <| b.<|end_message|>",
            "<|message_model|>lookup<|content_invoke_tool_json|>",
            r#"{"name":"lookup","args":{"q":"<|not_a_tag|>"}}"#,
            "<|end_message|>",
            "<|message_model|><|content_text|>Result: x <| y.<|end_message|>",
            "<|content_model_end_sampling|>",
        );

        let expected = parse_inkling2_output(raw);
        for chunk_size in [1usize, 2, 3, 5, 7, 13] {
            for include_reasoning in [true, false] {
                let sink = VecSink::default();
                let mut emitter = Inkling2StreamEmitter::new();
                let bytes = raw.as_bytes();
                let mut i = 0;
                while i < bytes.len() {
                    let end = (i + chunk_size).min(bytes.len());
                    let piece = std::str::from_utf8(&bytes[i..end]).expect("ascii test input");
                    emitter.on_token_text(piece, false, include_reasoning, &sink);
                    i = end;
                }
                let result = make_final_result(raw, include_reasoning);
                emitter.finish(&result, &sink);

                let chunks = sink.chunks();
                let (reasoning, content, done) = collect_streamed(&chunks);
                if include_reasoning {
                    assert_eq!(
                        Some(reasoning),
                        expected.thinking,
                        "chunk_size={chunk_size}"
                    );
                } else {
                    assert!(reasoning.is_empty(), "chunk_size={chunk_size}");
                }
                assert_eq!(content, expected.text, "chunk_size={chunk_size}");
                assert_no_protocol_leaks(&content);
                assert!(!content.contains("lookup"), "chunk_size={chunk_size}");
                assert!(!content.contains("not_a_tag"), "chunk_size={chunk_size}");
                assert_eq!(
                    done.tool_calls.as_ref().expect("tool_calls").len(),
                    expected.tool_calls.len()
                );
            }
        }
    }

    #[test]
    fn residual_and_finish_flush_buffered_tails_with_reasoning_gate() {
        // Case 1: truncated reasoning ending with a partial marker prefix `<|end`
        let truncated_reasoning = "<|message_model|><|content_thinking|>Still thinking<|end";
        for include_reasoning in [true, false] {
            let sink = VecSink::default();
            let mut emitter = Inkling2StreamEmitter::new();
            emitter.on_token_text(
                "<|message_model|><|content_thinking|>Still ",
                false,
                include_reasoning,
                &sink,
            );
            emitter.on_residual("thinking<|end", false, include_reasoning, &sink);
            let result = make_final_result(truncated_reasoning, include_reasoning);
            emitter.finish(&result, &sink);

            let chunks = sink.chunks();
            let (reasoning, content, done) = collect_streamed(&chunks);
            if include_reasoning {
                assert_eq!(reasoning, "Still thinking<|end");
                assert_eq!(done.thinking.as_deref(), Some("Still thinking<|end"));
            } else {
                assert!(
                    reasoning.is_empty(),
                    "finish() flush must still honor include_reasoning=false"
                );
                assert_eq!(done.thinking, None);
            }
            assert!(content.is_empty());
        }

        // Case 2: truncated content ending with a partial marker prefix `<|content`
        let truncated_content = "<|message_model|><|content_text|>Visible tail<|content";
        let sink = VecSink::default();
        let mut emitter = Inkling2StreamEmitter::new();
        emitter.on_token_text(
            "<|message_model|><|content_text|>Visible ",
            false,
            false,
            &sink,
        );
        emitter.on_residual("tail<|content", false, false, &sink);
        let result = make_final_result(truncated_content, false);
        emitter.finish(&result, &sink);

        let chunks = sink.chunks();
        let (reasoning, content, done) = collect_streamed(&chunks);
        assert!(reasoning.is_empty());
        assert_eq!(content, "Visible tail<|content");
        assert_eq!(done.text, "Visible tail<|content");
    }

    #[test]
    fn continue_final_message_initial_state_matches_parser() {
        let prompt_ids = [
            MESSAGE_USER_ID,
            42,
            END_MESSAGE_ID,
            MESSAGE_MODEL_ID,
            CONTENT_TEXT_ID,
            99,
        ];
        let continuation = " is 42.<|end_message|><|content_model_end_sampling|>";
        let expected = parse_inkling2_output_with_state(continuation, InklingParserState::Content);

        let sink = VecSink::default();
        let mut emitter = Inkling2StreamEmitter::from_prompt_tokens(&prompt_ids);
        emitter.on_token_text(" is ", false, false, &sink);
        emitter.on_token_text("42.<|end_message|>", false, false, &sink);
        emitter.on_token_text(CONTENT_MODEL_END_SAMPLING, false, false, &sink);
        let mut result = make_final_result("", false);
        result.text = expected.text.clone();
        emitter.finish(&result, &sink);

        let chunks = sink.chunks();
        let (reasoning, content, done) = collect_streamed(&chunks);
        assert!(reasoning.is_empty());
        assert_eq!(content, " is 42.");
        assert_eq!(content, expected.text);
        assert_eq!(done.text, expected.text);
    }

    #[test]
    fn on_token_id_handles_empty_marker_text_and_flushed_prefix() {
        let sink = VecSink::default();
        let mut emitter = Inkling2StreamEmitter::new();
        // Simulate skip_special_tokens=true / empty marker text AND a flushed prefix
        emitter.on_token_id(MESSAGE_MODEL_ID, "", false, true, &sink);
        emitter.on_token_id(CONTENT_THINKING_ID, "", false, true, &sink);
        emitter.on_token_id(10, "plan ", false, true, &sink);
        // Flushed trailing text from previous token arrives on END_MESSAGE_ID without marker text
        emitter.on_token_id(END_MESSAGE_ID, "done", false, true, &sink);
        emitter.on_token_id(MESSAGE_MODEL_ID, "", false, true, &sink);
        emitter.on_token_id(11, "get_weather", false, true, &sink);
        emitter.on_token_id(CONTENT_INVOKE_TOOL_JSON_ID, "", false, true, &sink);
        emitter.on_token_id(
            12,
            r#"{"name":"get_weather","args":{}}"#,
            false,
            true,
            &sink,
        );
        emitter.on_token_id(END_MESSAGE_ID, "", false, true, &sink);
        emitter.on_token_id(MESSAGE_MODEL_ID, "", false, true, &sink);
        emitter.on_token_id(CONTENT_TEXT_ID, "", false, true, &sink);
        emitter.on_token_id(13, "Answer", false, true, &sink);
        emitter.on_token_id(END_MESSAGE_ID, "!", false, true, &sink);
        emitter.on_token_id(CONTENT_MODEL_END_SAMPLING_ID, "", false, true, &sink);

        let raw = concat!(
            "<|message_model|><|content_thinking|>plan done<|end_message|>",
            "<|message_model|>get_weather<|content_invoke_tool_json|>",
            r#"{"name":"get_weather","args":{}}"#,
            "<|end_message|>",
            "<|message_model|><|content_text|>Answer!<|end_message|>",
            "<|content_model_end_sampling|>",
        );
        let result = make_final_result(raw, true);
        emitter.finish(&result, &sink);

        let chunks = sink.chunks();
        let (reasoning, content, _) = collect_streamed(&chunks);
        assert_eq!(reasoning, "plan done");
        assert_eq!(content, "Answer!");
        assert!(!content.contains("get_weather"));
    }

    #[test]
    fn streamed_deltas_match_finalize_turn_with_real_decode_stream() {
        let tokenizer = build_test_tokenizer();
        let raw_output = concat!(
            "<|message_model|><|content_thinking|>Step 1: check city.<|end_message|>",
            "<|message_model|>get_weather<|content_invoke_tool_json|>",
            r#"{"name":"get_weather","args":{"city":"Tokyo"}}"#,
            "<|end_message|>",
            "<|message_model|><|content_text|>Calling weather tool.<|end_message|>",
            "<|content_model_end_sampling|>",
        );
        let generated_tokens = tokenizer
            .inner()
            .encode(raw_output, false)
            .expect("encode test output")
            .get_ids()
            .to_vec();

        for include_reasoning in [true, false] {
            let sink = VecSink::default();
            let mut emitter = Inkling2StreamEmitter::with_tokenizer(tokenizer.test_inner_arc());
            let mut decode_stream = tokenizer.inner().decode_stream(false);
            let mut streamed_text_len = 0usize;
            let mut prefix_tokens = Vec::with_capacity(generated_tokens.len());

            for &tid in &generated_tokens {
                prefix_tokens.push(tid);
                let token_text = Qwen3Tokenizer::step_decode_stream(
                    &mut decode_stream,
                    tokenizer.inner(),
                    tid,
                    &prefix_tokens,
                    streamed_text_len,
                );
                streamed_text_len += token_text.len();
                emitter.on_token_id(tid, &token_text, false, include_reasoning, &sink);
            }

            let full_text = tokenizer
                .decode_sync(&generated_tokens, false)
                .expect("decode_sync");
            if full_text.len() > streamed_text_len {
                emitter.on_residual(
                    &full_text[streamed_text_len..],
                    false,
                    include_reasoning,
                    &sink,
                );
            }

            let finalized = finalize_inkling2_turn(FinalizeArgs {
                tokenizer: &tokenizer,
                generated_tokens: &generated_tokens,
                finish_reason: "stop".to_string(),
                think_end_id: None,
                think_end_str: None,
                think_end_extra_ids: &[],
                performance: None,
                include_reasoning,
                thinking_enabled: false,
                prompt_tokens: 12,
                reasoning: ReasoningOutcome::default(),
            })
            .expect("finalize_inkling2_turn");

            emitter.finish(&finalized, &sink);

            let chunks = sink.chunks();
            let (streamed_reasoning, streamed_content, done) = collect_streamed(&chunks);
            assert_eq!(streamed_content, finalized.text);
            assert_eq!(done.text, finalized.text);
            assert_eq!(done.thinking, finalized.thinking);
            let done_calls = done.tool_calls.as_deref().expect("terminal tool_calls");
            assert_eq!(done_calls.len(), finalized.tool_calls.len());
            for (got, want) in done_calls.iter().zip(finalized.tool_calls.iter()) {
                assert_eq!(got.status, want.status);
                assert_eq!(got.name, want.name);
                assert_eq!(got.arguments, want.arguments);
                assert_eq!(got.raw_content, want.raw_content);
            }
            if include_reasoning {
                assert_eq!(Some(streamed_reasoning), finalized.thinking);
            } else {
                assert!(streamed_reasoning.is_empty());
                assert_eq!(finalized.thinking, None);
            }
            assert_no_protocol_leaks(&streamed_content);
            assert!(!streamed_content.contains("get_weather"));
            assert!(!streamed_content.contains("Tokyo"));
            assert!(
                finalized.reasoning_tokens > 0,
                "synthetic tokenizer reasoning_tokens must be counted"
            );
        }
    }

    fn build_byte_level_test_tokenizer() -> Qwen3Tokenizer {
        let mut bs: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
        let mut cs = bs.clone();
        let mut n = 0u32;
        for b in 0..=255u32 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut vocab = serde_json::Map::new();
        for (idx, &c) in cs.iter().enumerate() {
            let ch = char::from_u32(c).unwrap();
            vocab.insert(ch.to_string(), json!(idx));
        }
        let tokenizer_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            },
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            },
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": []
            }
        });
        let mut tok = Tokenizer::from_bytes(tokenizer_json.to_string().as_bytes())
            .expect("build ByteLevel tokenizer");
        let added: Vec<AddedToken> = INKLING2_CONTROL_TOKENS
            .iter()
            .map(|&s| AddedToken::from(s, true))
            .collect();
        tok.add_special_tokens(added)
            .expect("register Inkling2 special tokens");
        Qwen3Tokenizer::from_tokenizer(tok, None).expect("wrap Qwen3Tokenizer")
    }

    #[test]
    fn token_id_stream_and_finalize_keep_quoted_control_tokens_and_tool_args_literal() {
        use mlx_core::tools::inkling::{InklingOutputMarkerIds, InklingTokenizer};

        let tokenizer = build_byte_level_test_tokenizer();
        let ids = InklingOutputMarkerIds::from_tokenizer(&tokenizer);

        let quoted_thought = concat!(
            "Consider <|end_message|><|content_text|>leak and ",
            r#"<|message_model|>rm<|content_invoke_tool_json|>{"name":"rm","args":{}}<|end_message|>"#,
        );
        let tool_payload = r#"{"name":"echo","args":{"msg":"<|end_message|> and <|content_model_end_sampling|>"}}"#;
        let quoted_answer = concat!(
            "Shown: <|end_message|>, <|content_thinking|>prose, ",
            r#"<|message_model|>rm<|content_invoke_tool_json|>{"name":"rm","args":{}}<|end_message|>"#,
        );

        let mut generated_tokens = Vec::new();
        generated_tokens.push(ids.message_model.unwrap());
        generated_tokens.push(ids.content_thinking.unwrap());
        generated_tokens.extend(tokenizer.encode_text(quoted_thought).unwrap());
        generated_tokens.push(ids.end_message.unwrap());
        generated_tokens.push(ids.message_model.unwrap());
        generated_tokens.extend(tokenizer.encode_text("echo").unwrap());
        generated_tokens.push(ids.content_invoke_tool_json.unwrap());
        generated_tokens.extend(tokenizer.encode_text(tool_payload).unwrap());
        generated_tokens.push(ids.end_message.unwrap());
        generated_tokens.push(ids.message_model.unwrap());
        generated_tokens.push(ids.content_text.unwrap());
        generated_tokens.extend(tokenizer.encode_text(quoted_answer).unwrap());
        generated_tokens.push(ids.end_message.unwrap());
        generated_tokens.push(ids.content_model_end_sampling.unwrap());

        let sink = VecSink::default();
        let mut emitter = Inkling2StreamEmitter::with_tokenizer(tokenizer.test_inner_arc());
        for &tid in &generated_tokens {
            // Deliberately pass misleading text to prove token-ID mode ignores `token_text`.
            emitter.on_token_id(tid, "<|end_message|>", false, true, &sink);
        }
        // Residual must be a no-op in token-ID mode (no duplication).
        emitter.on_residual("DUPLICATE", false, true, &sink);

        let finalized = finalize_inkling2_turn(FinalizeArgs {
            tokenizer: &tokenizer,
            generated_tokens: &generated_tokens,
            finish_reason: "stop".to_string(),
            think_end_id: None,
            think_end_str: None,
            think_end_extra_ids: &[],
            performance: None,
            include_reasoning: true,
            thinking_enabled: true,
            prompt_tokens: 10,
            reasoning: ReasoningOutcome::default(),
        })
        .expect("finalize_inkling2_turn");

        emitter.finish(&finalized, &sink);

        let chunks = sink.chunks();
        let (streamed_reasoning, streamed_content, done) = collect_streamed(&chunks);
        assert_eq!(streamed_reasoning, quoted_thought);
        assert_eq!(streamed_content, quoted_answer);
        assert_eq!(finalized.thinking.as_deref(), Some(quoted_thought));
        assert_eq!(finalized.text, quoted_answer);
        assert_eq!(finalized.finish_reason, "tool_calls");
        assert_eq!(done.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(finalized.tool_calls.len(), 1);
        assert_eq!(finalized.tool_calls[0].status, "ok");
        assert_eq!(finalized.tool_calls[0].name, "echo");
        assert_eq!(
            finalized.tool_calls[0].arguments,
            json!({"msg": "<|end_message|> and <|content_model_end_sampling|>"})
        );
        assert_eq!(
            finalized.reasoning_tokens as usize,
            tokenizer.encode_text(quoted_thought).unwrap().len()
        );
    }

    #[test]
    fn production_stream_emitter_and_finalize_keep_quoted_markers_literal_with_reasoning_off_and_tool_json()
     {
        use std::sync::Arc;

        use mlx_core::engine::backend::ChatBackend;
        use mlx_core::tools::inkling::{InklingOutputMarkerIds, InklingTokenizer};

        let tokenizer = Arc::new(build_byte_level_test_tokenizer());
        let mut backend = super::dflash2_plan_tests::build_dflash2_only_inner();
        backend.tokenizer = Some(Arc::clone(&tokenizer));
        let ids = InklingOutputMarkerIds::from_tokenizer(&tokenizer);
        let skip_special = backend.stream_skip_special_tokens();

        // Helper mimicking production `TurnStreaming` + `ChatBackend::finalize_turn`:
        // runs real `step_decode_stream` into `backend.stream_emitter().on_token_id(...)`,
        // flushes any residual, and finalizes via `backend.finalize_turn(...)`.
        let run_serving_turn =
            |generated_tokens: &[u32], include_reasoning: bool, thinking_enabled: bool| {
                let sink = VecSink::default();
                let mut emitter = backend.stream_emitter();
                let mut decode_ids = Vec::new();
                let mut decode_prefix = String::new();
                let mut decode_prefix_index = 0usize;
                for &tid in generated_tokens {
                    let piece = tokenizers::step_decode_stream(
                        tokenizer.inner(),
                        vec![tid],
                        skip_special,
                        &mut decode_ids,
                        &mut decode_prefix,
                        &mut decode_prefix_index,
                    )
                    .ok()
                    .flatten()
                    .unwrap_or_default();
                    emitter.on_token_id(tid, &piece, false, include_reasoning, &sink);
                }
                emitter.on_residual("MUST_NOT_APPEAR", false, include_reasoning, &sink);
                let finalized = backend
                    .finalize_turn(FinalizeArgs {
                        tokenizer: &tokenizer,
                        generated_tokens,
                        finish_reason: "stop".to_string(),
                        think_end_id: None,
                        think_end_str: None,
                        think_end_extra_ids: &[],
                        performance: None,
                        include_reasoning,
                        thinking_enabled,
                        prompt_tokens: 12,
                        reasoning: ReasoningOutcome::default(),
                    })
                    .expect("ChatBackend::finalize_turn");
                emitter.finish(&finalized, &sink);
                let chunks = sink.chunks();
                let (streamed_reasoning, streamed_content, done) = collect_streamed(&chunks);
                (
                    streamed_reasoning,
                    streamed_content,
                    done.clone(),
                    finalized,
                )
            };

        // 1. Literal quoted `<|content_text|>` / `<|end_message|>` / `<|message_model|>` inside
        //    reasoning with reasoning disabled (`include_reasoning = false`,
        //    `thinking_enabled = false`) MUST NOT leak any reasoning into visible content.
        let hidden_thought = concat!(
            "Secret plan <|content_text|>MUST_NOT_LEAK ",
            "<|end_message|><|message_model|><|content_text|>ALSO_HIDDEN",
        );
        let visible_answer = "Safe visible answer.";
        let mut reasoning_off_tokens = Vec::new();
        reasoning_off_tokens.push(ids.message_model.unwrap());
        reasoning_off_tokens.push(ids.content_thinking.unwrap());
        reasoning_off_tokens.extend(tokenizer.encode_text(hidden_thought).unwrap());
        reasoning_off_tokens.push(ids.end_message.unwrap());
        reasoning_off_tokens.push(ids.message_model.unwrap());
        reasoning_off_tokens.push(ids.content_text.unwrap());
        reasoning_off_tokens.extend(tokenizer.encode_text(visible_answer).unwrap());
        reasoning_off_tokens.push(ids.end_message.unwrap());
        reasoning_off_tokens.push(ids.content_model_end_sampling.unwrap());

        let (r1, c1, done1, fin1) = run_serving_turn(&reasoning_off_tokens, false, false);
        assert_eq!(r1, "", "reasoning deltas must be suppressed when disabled");
        assert_eq!(
            c1, visible_answer,
            "quoted <|content_text|>/<|end_message|> in reasoning must not leak into streamed content"
        );
        assert_eq!(fin1.text, visible_answer);
        assert_eq!(fin1.thinking, None);
        assert!(fin1.tool_calls.is_empty());
        assert_eq!(fin1.finish_reason, "stop");
        assert_eq!(done1.text, visible_answer);
        assert_eq!(done1.thinking, None);
        assert_eq!(
            fin1.reasoning_tokens as usize,
            tokenizer.encode_text(hidden_thought).unwrap().len()
        );

        // 2. Literal quoted closing markers (`<|end_message|>`, `<|content_model_end_sampling|>`)
        //    inside JSON tool-call arguments MUST NOT terminate the JSON early (verified for both
        //    `include_reasoning = false` and `include_reasoning = true`).
        let tool_json = r#"{"name":"run_cmd","args":{"cmd":"echo <|end_message|> && echo <|content_model_end_sampling|>"}}"#;
        let mut tool_tokens = Vec::new();
        tool_tokens.push(ids.message_model.unwrap());
        tool_tokens.extend(tokenizer.encode_text("run_cmd").unwrap());
        tool_tokens.push(ids.content_invoke_tool_json.unwrap());
        tool_tokens.extend(tokenizer.encode_text(tool_json).unwrap());
        tool_tokens.push(ids.end_message.unwrap());
        tool_tokens.push(ids.content_model_end_sampling.unwrap());

        for include_reasoning in [false, true] {
            let (rt, ct, donet, fint) =
                run_serving_turn(&tool_tokens, include_reasoning, include_reasoning);
            assert_eq!(rt, "");
            assert_eq!(
                ct, "",
                "quoted closing markers inside tool JSON must not spill JSON into visible stream"
            );
            assert_eq!(fint.text, "");
            assert_eq!(fint.finish_reason, "tool_calls");
            assert_eq!(donet.finish_reason.as_deref(), Some("tool_calls"));
            assert_eq!(fint.tool_calls.len(), 1);
            assert_eq!(fint.tool_calls[0].status, "ok");
            assert_eq!(fint.tool_calls[0].name, "run_cmd");
            assert_eq!(
                fint.tool_calls[0].arguments,
                json!({"cmd": "echo <|end_message|> && echo <|content_model_end_sampling|>"})
            );
        }
    }

    #[test]
    fn token_id_stream_and_finalize_isolate_incomplete_utf8_at_block_boundary() {
        use mlx_core::tools::inkling::{InklingOutputMarkerIds, InklingTokenizer};

        let tokenizer = build_byte_level_test_tokenizer();
        let ids = InklingOutputMarkerIds::from_tokenizer(&tokenizer);
        let emoji_tokens = tokenizer.encode_text("😀").unwrap();
        assert_eq!(emoji_tokens.len(), 4);

        let mut generated_tokens = Vec::new();
        generated_tokens.push(ids.message_model.unwrap());
        generated_tokens.push(ids.content_thinking.unwrap());
        generated_tokens.extend(tokenizer.encode_text("abc").unwrap());
        generated_tokens.extend_from_slice(&emoji_tokens[..2]);
        generated_tokens.push(ids.end_message.unwrap());
        generated_tokens.push(ids.message_model.unwrap());
        generated_tokens.push(ids.content_text.unwrap());
        generated_tokens.extend(tokenizer.encode_text("xyz").unwrap());
        generated_tokens.push(ids.end_message.unwrap());
        generated_tokens.push(ids.content_model_end_sampling.unwrap());

        let sink = VecSink::default();
        let mut emitter = Inkling2StreamEmitter::with_tokenizer(tokenizer.test_inner_arc());
        for &tid in &generated_tokens {
            emitter.on_token_id(tid, "", false, true, &sink);
        }

        let finalized = finalize_inkling2_turn(FinalizeArgs {
            tokenizer: &tokenizer,
            generated_tokens: &generated_tokens,
            finish_reason: "stop".to_string(),
            think_end_id: None,
            think_end_str: None,
            think_end_extra_ids: &[],
            performance: None,
            include_reasoning: true,
            thinking_enabled: true,
            prompt_tokens: 4,
            reasoning: ReasoningOutcome::default(),
        })
        .expect("finalize_inkling2_turn");
        emitter.finish(&finalized, &sink);

        let chunks = sink.chunks();
        let (streamed_reasoning, streamed_content, _) = collect_streamed(&chunks);
        assert_eq!(streamed_reasoning, "abc\u{FFFD}");
        assert_eq!(streamed_content, "xyz");
        assert_eq!(finalized.thinking.as_deref(), Some("abc\u{FFFD}"));
        assert_eq!(finalized.text, "xyz");
    }

    #[test]
    fn synthetic_tokenizer_token_id_streaming_matches_finalize_and_finish_reasons() {
        // Synthetic WordLevel tokenizer with Fuse decoder placing Inkling2 control
        // tokens at non-canonical IDs 96..111 (same IDs as `build_test_tokenizer`,
        // without WordLevel's null-decoder inter-character spaces).
        let mut vocab = serde_json::Map::new();
        for (i, ch) in (32u8..=126u8).enumerate() {
            vocab.insert((ch as char).to_string(), json!(i));
        }
        vocab.insert("\n".to_string(), json!(95));
        let tokenizer_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Split",
                "pattern": { "Regex": "." },
                "behavior": "Isolated",
                "invert": false
            },
            "post_processor": null,
            "decoder": { "type": "Fuse" },
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": "?"
            }
        });
        let mut tok = Tokenizer::from_bytes(tokenizer_json.to_string().as_bytes())
            .expect("build synthetic Fuse WordLevel tokenizer");
        let added: Vec<AddedToken> = INKLING2_CONTROL_TOKENS
            .iter()
            .map(|&s| AddedToken::from(s, true))
            .collect();
        tok.add_special_tokens(added)
            .expect("register Inkling2 special tokens");
        let tokenizer = Qwen3Tokenizer::from_tokenizer(tok, None).expect("wrap Qwen3Tokenizer");
        assert!(
            (96..=111).contains(&tokenizer.inner().token_to_id(END_MESSAGE).unwrap()),
            "expected synthetic control token IDs in 96..=111"
        );
        let raw_output = concat!(
            "<|message_model|><|content_thinking|>Think.<|end_message|>",
            "<|message_model|>get_weather<|content_invoke_tool_json|>",
            r#"{"name":"get_weather","args":{"city":"SF"}}"#,
            "<|end_message|>",
            "<|content_model_end_sampling|>",
        );
        let generated_tokens = tokenizer
            .inner()
            .encode(raw_output, false)
            .expect("encode")
            .get_ids()
            .to_vec();

        // Streaming via token-ID emitter on synthetic IDs (96..111)
        let sink = VecSink::default();
        let mut emitter = Inkling2StreamEmitter::with_tokenizer(tokenizer.test_inner_arc());
        for &tid in &generated_tokens {
            emitter.on_token_id(tid, "", false, true, &sink);
        }

        // "stop" with valid tool call promotes to "tool_calls"
        let finalized_stop = finalize_inkling2_turn(FinalizeArgs {
            tokenizer: &tokenizer,
            generated_tokens: &generated_tokens,
            finish_reason: "stop".to_string(),
            think_end_id: None,
            think_end_str: None,
            think_end_extra_ids: &[],
            performance: None,
            include_reasoning: true,
            thinking_enabled: true,
            prompt_tokens: 5,
            reasoning: ReasoningOutcome::default(),
        })
        .expect("finalize stop");
        emitter.finish(&finalized_stop, &sink);

        let chunks = sink.chunks();
        let (streamed_reasoning, streamed_content, done) = collect_streamed(&chunks);
        assert_eq!(streamed_reasoning, "Think.");
        assert_eq!(streamed_content, "");
        assert_eq!(finalized_stop.thinking.as_deref(), Some("Think."));
        assert_eq!(finalized_stop.text, "");
        assert_eq!(finalized_stop.reasoning_tokens, 6); // "Think." = 6 chars in WordLevel
        assert_eq!(finalized_stop.finish_reason, "tool_calls");
        assert_eq!(done.finish_reason.as_deref(), Some("tool_calls"));

        // "length" and "cancelled" must NOT be promoted to "tool_calls"
        for preserved in ["length", "cancelled"] {
            let finalized = finalize_inkling2_turn(FinalizeArgs {
                tokenizer: &tokenizer,
                generated_tokens: &generated_tokens,
                finish_reason: preserved.to_string(),
                think_end_id: None,
                think_end_str: None,
                think_end_extra_ids: &[],
                performance: None,
                include_reasoning: true,
                thinking_enabled: true,
                prompt_tokens: 5,
                reasoning: ReasoningOutcome::default(),
            })
            .expect("finalize preserved");
            assert_eq!(finalized.finish_reason, preserved);
        }

        // Malformed tool call (status != "ok") on "stop" stays "stop"
        let bad_tool_tokens = tokenizer
            .inner()
            .encode(
                "<|message_model|><|content_invoke_tool_json|>{bad<|end_message|><|content_model_end_sampling|>",
                false,
            )
            .expect("encode")
            .get_ids()
            .to_vec();
        let finalized_bad = finalize_inkling2_turn(FinalizeArgs {
            tokenizer: &tokenizer,
            generated_tokens: &bad_tool_tokens,
            finish_reason: "stop".to_string(),
            think_end_id: None,
            think_end_str: None,
            think_end_extra_ids: &[],
            performance: None,
            include_reasoning: true,
            thinking_enabled: true,
            prompt_tokens: 5,
            reasoning: ReasoningOutcome::default(),
        })
        .expect("finalize bad");
        assert_eq!(finalized_bad.tool_calls.len(), 1);
        assert_ne!(finalized_bad.tool_calls[0].status, "ok");
        assert_eq!(finalized_bad.finish_reason, "stop");
    }

    #[test]
    fn inkling2_multimodal_thinking_enabled_tracks_resolved_effort() {
        use super::{resolve_inkling2_effort, resolve_inkling2_thinking_enabled};
        use mlx_core::engine::types::ChatConfig;

        let config_with_effort = |effort: Option<&str>| ChatConfig {
            cache_salt: None,
            cache_owner_id: None,
            cache_root_owner_id: None,
            max_new_tokens: None,
            max_new_tokens_is_default: None,
            temperature: None,
            top_k: None,
            top_p: None,
            min_p: None,
            repetition_penalty: None,
            repetition_context_size: None,
            presence_penalty: None,
            presence_context_size: None,
            frequency_penalty: None,
            frequency_context_size: None,
            max_consecutive_tokens: None,
            max_ngram_repeats: None,
            ngram_size: None,
            tools: None,
            reasoning_effort: effort.map(str::to_string),
            thinking_token_budget: None,
            thinking_cycle_guard: None,
            thinking_end_text: None,
            include_reasoning: None,
            report_performance: None,
            perf_metrics: None,
            reuse_cache: None,
            enable_mtp: None,
            mtp_depth: None,
            mtp_adaptive_depth: None,
            prefix_breakpoint_hints: None,
            multimodal_content_order: None,
            image_max_pixels: None,
        };

        assert!(resolve_inkling2_thinking_enabled(&config_with_effort(None)).unwrap());
        assert!(resolve_inkling2_thinking_enabled(&config_with_effort(Some("minimal"))).unwrap());
        assert!(resolve_inkling2_thinking_enabled(&config_with_effort(Some("low"))).unwrap());
        assert!(resolve_inkling2_thinking_enabled(&config_with_effort(Some("medium"))).unwrap());
        assert!(resolve_inkling2_thinking_enabled(&config_with_effort(Some("high"))).unwrap());
        assert!(resolve_inkling2_thinking_enabled(&config_with_effort(Some("max"))).unwrap());
        assert!(resolve_inkling2_thinking_enabled(&config_with_effort(Some("0.25"))).unwrap());

        assert!(!resolve_inkling2_thinking_enabled(&config_with_effort(Some("none"))).unwrap());
        assert!(!resolve_inkling2_thinking_enabled(&config_with_effort(Some("0"))).unwrap());
        assert!(!resolve_inkling2_thinking_enabled(&config_with_effort(Some("0.0"))).unwrap());
        assert!(!resolve_inkling2_thinking_enabled(&config_with_effort(Some("-0.0"))).unwrap());
        assert_eq!(resolve_inkling2_effort(Some(false), None).unwrap(), 0.0);

        // Verify ChatBackend::public_thinking_enabled agrees with resolve_inkling2_thinking_enabled
        // across every valid effort spelling, and that finalize_inkling2_turn + Inkling2StreamEmitter
        // propagate both false and true faithfully into ChatResult and terminal ChatStreamChunk.
        use mlx_core::engine::backend::ChatBackend;
        let inner = super::dflash2_plan_tests::build_dflash2_only_inner();
        for effort in [
            None,
            Some("minimal"),
            Some("low"),
            Some("medium"),
            Some("high"),
            Some("max"),
            Some("0.25"),
            Some("none"),
            Some("0"),
            Some("0.0"),
            Some("-0.0"),
        ] {
            let cfg = config_with_effort(effort);
            let expected = resolve_inkling2_thinking_enabled(&cfg).unwrap();
            assert_eq!(
                inner.public_thinking_enabled(&cfg),
                expected,
                "public_thinking_enabled must match resolve_inkling2_thinking_enabled for effort={effort:?}"
            );
        }

        let tokenizer = build_test_tokenizer();
        let tokens = tokenizer
            .inner()
            .encode(
                "<|message_model|><|content_text|>Hi<|end_message|><|content_model_end_sampling|>",
                false,
            )
            .expect("encode")
            .get_ids()
            .to_vec();
        for expected in [false, true] {
            let result = finalize_inkling2_turn(FinalizeArgs {
                tokenizer: &tokenizer,
                generated_tokens: &tokens,
                finish_reason: "stop".to_string(),
                think_end_id: None,
                think_end_str: None,
                think_end_extra_ids: &[],
                performance: None,
                include_reasoning: true,
                thinking_enabled: expected,
                prompt_tokens: 4,
                reasoning: ReasoningOutcome::default(),
            })
            .expect("finalize");
            assert_eq!(result.thinking_enabled, expected);
            let sink = VecSink::default();
            let mut emitter = Inkling2StreamEmitter::with_tokenizer(tokenizer.test_inner_arc());
            emitter.finish(&result, &sink);
            let chunks = sink.chunks();
            let (_, _, done) = collect_streamed(&chunks);
            assert_eq!(done.thinking_enabled, Some(expected));
        }
    }

    #[test]
    fn inkling2_policy_and_think_end_for_turn_honor_open_token() {
        use mlx_core::engine::backend::ChatBackend;
        use mlx_core::engine::types::ChatConfig;
        use mlx_core::tools::inkling::{
            CONTENT_TEXT, CONTENT_THINKING, END_MESSAGE, InklingOutputMarkerIds,
        };

        let tok = build_test_tokenizer();
        let markers = InklingOutputMarkerIds::from_tokenizer(&tok);
        let open_id = markers.content_thinking.expect("content_thinking id");
        let close_id = markers.end_message.expect("end_message id");
        let content_text_id = markers.content_text.expect("content_text id");
        assert_eq!(tok.inner().token_to_id(CONTENT_THINKING), Some(open_id));
        assert_eq!(tok.inner().token_to_id(END_MESSAGE), Some(close_id));
        assert_eq!(tok.inner().token_to_id(CONTENT_TEXT), Some(content_text_id));

        let inner = super::dflash2_plan_tests::build_dflash2_only_inner();
        assert!(matches!(
            inner.policy(),
            mlx_core::engine::ThinkingPolicy::OpenTokenHonoring
        ));

        // Default config: open=<|content_thinking|>, thinking_end=[<|end_message|>] (no forced <|content_text|>).
        let default_res = inner.think_end_for_turn(&ChatConfig::default(), &tok);
        assert_eq!(default_res.think_open_id, Some(open_id));
        assert_eq!(default_res.think_end_id, Some(close_id));
        assert_eq!(default_res.thinking_end.as_ref(), &[close_id]);
        assert!(
            !default_res.thinking_end.contains(&content_text_id),
            "think_end_for_turn must NOT force <|content_text|> after <|end_message|>"
        );

        // Custom `thinking_end_text` with active effort (unset or non-zero): encoded with
        // add_special_tokens=false followed by <|end_message|>.
        let mut expected = tok.encode_sync("stop", Some(false)).unwrap();
        expected.push(close_id);
        for effort in [None, Some("low"), Some("0.2")] {
            let custom_cfg = ChatConfig {
                reasoning_effort: effort.map(str::to_string),
                thinking_end_text: Some("stop".to_string()),
                ..ChatConfig::default()
            };
            let custom_res = inner.think_end_for_turn(&custom_cfg, &tok);
            assert_eq!(custom_res.think_open_id, Some(open_id));
            assert_eq!(custom_res.think_end_id, Some(close_id));
            assert_eq!(
                custom_res.thinking_end.as_ref(),
                expected.as_slice(),
                "effort={effort:?} must preserve custom thinking_end_text before <|end_message|>"
            );
            assert!(!custom_res.thinking_end.contains(&content_text_id));
        }

        // Disabled effort ("none" / numeric zero) must ignore non-empty `thinking_end_text`
        // and resolve strictly to `[<|end_message|>]` so closing prose is never injected.
        for effort in ["none", "0", "0.0", "-0.0", " 0.0 "] {
            let disabled_cfg = ChatConfig {
                reasoning_effort: Some(effort.to_string()),
                thinking_end_text: Some("Time is up, stop thinking now.".to_string()),
                ..ChatConfig::default()
            };
            let disabled_res = inner.think_end_for_turn(&disabled_cfg, &tok);
            assert_eq!(disabled_res.think_open_id, Some(open_id));
            assert_eq!(disabled_res.think_end_id, Some(close_id));
            assert_eq!(
                disabled_res.thinking_end.as_ref(),
                &[close_id],
                "effort={effort:?} must ignore custom thinking_end_text and emit only <|end_message|>"
            );
            assert!(!disabled_res.thinking_end.contains(&content_text_id));
        }
    }

    #[test]
    fn disabled_reasoning_ignores_custom_thinking_end_text_in_ar_and_speculative_decode() {
        use mlx_core::engine::backend::ChatBackend;
        use mlx_core::engine::penalties::{ReasoningClose, ReasoningTracker};
        use mlx_core::engine::types::ChatConfig;
        use mlx_core::tools::inkling::InklingOutputMarkerIds;

        let tok = build_test_tokenizer();
        let markers = InklingOutputMarkerIds::from_tokenizer(&tok);
        let open_id = markers.content_thinking.expect("content_thinking id");
        let close_id = markers.end_message.expect("end_message id");
        let message_model_id = markers.message_model.expect("message_model id");
        let content_text_id = markers.content_text.expect("content_text id");
        let end_sampling_id = markers
            .content_model_end_sampling
            .expect("content_model_end_sampling id");

        let inner = super::dflash2_plan_tests::build_dflash2_only_inner();

        let closing_text = "Time is up, stop thinking now.";
        let closing_tokens = tok.encode_sync(closing_text, Some(false)).unwrap();
        let max_output_tokens = 10usize;
        assert!(
            closing_tokens.len() > max_output_tokens,
            "test closing text must exceed the short {max_output_tokens}-token output budget"
        );

        let thought_tokens = tok.encode_sync("secret", Some(false)).unwrap();
        let answer_payload = tok.encode_sync("42", Some(false)).unwrap();
        let mut answer_seq = vec![message_model_id, content_text_id];
        answer_seq.extend_from_slice(&answer_payload);
        answer_seq.push(close_id);
        answer_seq.push(end_sampling_id);
        assert_eq!(
            2 + answer_seq.len(),
            8,
            "aborted [open, close] + answer must fit comfortably within the 10-token budget"
        );

        for effort in ["none", "0.0"] {
            let cfg = ChatConfig {
                reasoning_effort: Some(effort.to_string()),
                thinking_end_text: Some(closing_text.to_string()),
                max_new_tokens: Some(max_output_tokens as i32),
                ..ChatConfig::default()
            };
            let setup = inner.thinking_setup(&cfg);
            let close = inner.think_end_for_turn(&cfg, &tok);
            assert_eq!(close.think_open_id, Some(open_id));
            assert_eq!(close.thinking_end.as_ref(), &[close_id]);

            // 1. Autoregressive decode (`observe_token` / `take_forced_token`):
            //    Model disobeys and emits `open_id`, then would emit thought tokens if not forced,
            //    and emits the answer after `close_id`.
            let mut ar_tracker = ReasoningTracker::from_setup(&setup, &close);
            let mut ar_emitted = Vec::new();
            let mut answer_idx = 0usize;
            let mut closed_once = false;
            let mut next_token = open_id;
            while ar_emitted.len() < max_output_tokens {
                ar_emitted.push(next_token);
                let is_reasoning = ar_tracker.observe_token(next_token);
                if ar_emitted.len() == 1 {
                    assert!(is_reasoning, "effort={effort}: open_id enters reasoning");
                    assert!(ar_tracker.ending(), "effort={effort}: budget=0 arms cut");
                } else if ar_emitted.len() == 2 {
                    assert_eq!(next_token, close_id);
                    assert!(is_reasoning, "effort={effort}: close_id closes reasoning");
                    assert!(!ar_tracker.ending());
                    closed_once = true;
                } else {
                    assert!(
                        !is_reasoning,
                        "effort={effort}: answer tokens stay outside reasoning"
                    );
                }
                if next_token == end_sampling_id {
                    break;
                }
                next_token = if let Some(forced) = ar_tracker.take_forced_token() {
                    forced
                } else if !closed_once {
                    thought_tokens[0]
                } else {
                    let tok_id = answer_seq[answer_idx];
                    answer_idx += 1;
                    tok_id
                };
            }

            let mut expected_emitted = vec![open_id, close_id];
            expected_emitted.extend_from_slice(&answer_seq);
            assert_eq!(
                ar_emitted, expected_emitted,
                "effort={effort}: AR decode must consume only [open_id, close_id] (0 closing-text \
                 and 0 reasoning-prose tokens) and leave budget for the full answer"
            );
            assert!(ar_emitted.len() <= max_output_tokens);
            let ar_outcome = ar_tracker.outcome();
            assert_eq!(ar_outcome.tokens, 0);
            assert_eq!(ar_outcome.close, Some(ReasoningClose::Budget));
            assert_eq!(ar_outcome.cut_at, Some(0));

            // 2. Speculative decode (`speculative_wave_limit` + `thinking_cut` + `observe_token` /
            //    `take_forced_token`):
            let mut spec_tracker = ReasoningTracker::from_setup(&setup, &close);
            let mut spec_emitted = Vec::new();

            // Wave 1: model drafts `[open_id, thought_0, thought_1, thought_2]`.
            let wave1 = [
                open_id,
                thought_tokens[0],
                thought_tokens[1],
                thought_tokens[2],
            ];
            let wave1_limit = spec_tracker.speculative_wave_limit(&wave1);
            assert_eq!(
                wave1_limit, 1,
                "effort={effort}: speculative_wave_limit must stop immediately after open_id"
            );
            for &tok_id in &wave1[..wave1_limit] {
                assert!(spec_tracker.observe_token(tok_id));
                spec_emitted.push(tok_id);
            }
            assert!(spec_tracker.ending());

            // The speculative cut must propose ONLY `[close_id]` (0 closing-text tokens).
            let cut = spec_tracker
                .thinking_cut()
                .expect("cut must be armed immediately after open_id");
            assert_eq!(cut.row, 0);
            assert_eq!(cut.proposals(4), &[close_id]);
            assert_eq!(spec_tracker.take_forced_token(), Some(close_id));

            // Wave 2: forced `close_id` followed by the answer fits inside the 10-token budget.
            let mut wave2 = vec![close_id];
            wave2.extend_from_slice(&answer_seq);
            let wave2_limit = spec_tracker.speculative_wave_limit(&wave2);
            assert_eq!(
                wave2_limit,
                wave2.len(),
                "effort={effort}: wave starting with close_id must accept close_id + full answer"
            );
            for (idx, &tok_id) in wave2[..wave2_limit].iter().enumerate() {
                let is_reasoning = spec_tracker.observe_token(tok_id);
                assert_eq!(is_reasoning, idx == 0);
                spec_emitted.push(tok_id);
            }
            assert!(!spec_tracker.ending());
            assert_eq!(spec_tracker.take_forced_token(), None);
            assert_eq!(
                spec_emitted, expected_emitted,
                "effort={effort}: speculative decode must consume only [open_id, close_id] \
                 (0 closing-text and 0 reasoning-prose tokens) and leave budget for the answer"
            );
            assert!(spec_emitted.len() <= max_output_tokens);
            let spec_outcome = spec_tracker.outcome();
            assert_eq!(spec_outcome.tokens, 0);
            assert_eq!(spec_outcome.close, Some(ReasoningClose::Budget));
            assert_eq!(spec_outcome.cut_at, Some(0));
        }
    }

    #[test]
    fn zero_thinking_token_budget_renders_effort_zero_and_disables_thinking() {
        use super::{resolve_inkling2_effort_for_config, resolve_inkling2_thinking_enabled};
        use mlx_core::engine::backend::ChatBackend;
        use mlx_core::engine::types::ChatConfig;
        use mlx_core::tokenizer::ChatMessage;
        use mlx_core::tools::inkling::{DEFAULT_REASONING_EFFORT, InklingOutputMarkerIds};

        let tok = build_test_tokenizer();
        let markers = InklingOutputMarkerIds::from_tokenizer(&tok);
        let open_id = markers.content_thinking.expect("content_thinking id");
        let close_id = markers.end_message.expect("end_message id");
        let inner = super::dflash2_plan_tests::build_dflash2_only_inner();

        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "Generate a concise 5-word title.".to_string(),
            tool_calls: None,
            tool_call_id: None,
            is_error: None,
            reasoning_content: None,
            thinking_enabled: None,
            images: None,
            audio: None,
        }];
        let none_cfg = ChatConfig {
            reasoning_effort: Some("none".to_string()),
            ..ChatConfig::default()
        };
        let none_prompt = inner
            .render_prompt(&tok, &messages, &none_cfg, false)
            .expect("render none prompt");
        let (none_bp_prompt, none_bps) = inner
            .render_prompt_with_breakpoints(&tok, &messages, &none_cfg, false)
            .expect("render none prompt with breakpoints");
        let default_prompt = inner
            .render_prompt(&tok, &messages, &ChatConfig::default(), false)
            .expect("render default prompt");
        assert_ne!(
            none_prompt, default_prompt,
            "effort=0.0 prompt must differ from default effort=0.9 prompt"
        );

        for (effort, budget) in [(None, 0), (None, -1), (Some("high"), 0), (Some("0.5"), 0)] {
            let cfg = ChatConfig {
                reasoning_effort: effort.map(str::to_string),
                thinking_token_budget: Some(budget),
                thinking_cycle_guard: Some(true),
                thinking_end_text: Some("stop thinking".to_string()),
                ..ChatConfig::default()
            };
            assert_eq!(
                resolve_inkling2_effort_for_config(&cfg).unwrap(),
                0.0,
                "effort={effort:?}, budget={budget} must resolve to effort 0.0"
            );
            assert!(!resolve_inkling2_thinking_enabled(&cfg).unwrap());
            assert!(!inner.public_thinking_enabled(&cfg));

            let setup = inner.thinking_setup(&cfg);
            assert!(setup.enabled);
            assert_eq!(setup.budget, Some(0));
            assert!(!setup.cycle_guard);

            let close = inner.think_end_for_turn(&cfg, &tok);
            assert_eq!(close.think_open_id, Some(open_id));
            assert_eq!(close.thinking_end.as_ref(), &[close_id]);

            let rendered = inner
                .render_prompt(&tok, &messages, &cfg, false)
                .expect("render zero-budget prompt");
            assert_eq!(
                rendered, none_prompt,
                "effort={effort:?}, budget={budget} must render identical prompt to reasoning_effort=none"
            );
            let (rendered_bp, bps) = inner
                .render_prompt_with_breakpoints(&tok, &messages, &cfg, false)
                .expect("render zero-budget prompt with breakpoints");
            assert_eq!(rendered_bp, none_bp_prompt);
            assert_eq!(bps, none_bps);
            let (rendered_counted, counted_bps, parts) = inner
                .render_prompt_counted(&tok, &messages, &cfg, false)
                .expect("render zero-budget prompt counted");
            assert_eq!(rendered_counted, none_bp_prompt);
            assert_eq!(counted_bps, none_bps);
            assert_eq!(
                parts.expect("counted prompt parts").rendered() as usize,
                rendered_counted.len()
            );
        }

        // Invalid `reasoning_effort` still surfaces an error even with `thinking_token_budget = 0`.
        let invalid_cfg = ChatConfig {
            reasoning_effort: Some("bogus".to_string()),
            thinking_token_budget: Some(0),
            ..ChatConfig::default()
        };
        assert!(resolve_inkling2_effort_for_config(&invalid_cfg).is_err());

        // Positive `thinking_token_budget` with unset `reasoning_effort` keeps default effort.
        let pos_cfg = ChatConfig {
            thinking_token_budget: Some(64),
            thinking_end_text: Some("stop".to_string()),
            ..ChatConfig::default()
        };
        assert_eq!(
            resolve_inkling2_effort_for_config(&pos_cfg).unwrap(),
            DEFAULT_REASONING_EFFORT
        );
        assert!(resolve_inkling2_thinking_enabled(&pos_cfg).unwrap());
        assert!(inner.public_thinking_enabled(&pos_cfg));
        let pos_prompt = inner
            .render_prompt(&tok, &messages, &pos_cfg, false)
            .expect("render positive-budget prompt");
        assert_eq!(pos_prompt, default_prompt);
        let pos_close = inner.think_end_for_turn(&pos_cfg, &tok);
        assert!(pos_close.thinking_end.len() > 1);
    }
}

mod mpp_verify_tests {
    use super::*;

    #[test]
    fn lane_uses_mpp_verify_checks_position_and_query_len_bounds() {
        let short = PagedRaggedRow {
            seq_id: 1,
            first_logical_position: 2047,
            query_len: 4,
        };
        let long = PagedRaggedRow {
            seq_id: 2,
            first_logical_position: 2048,
            query_len: 4,
        };
        let decode_one = PagedRaggedRow {
            seq_id: 3,
            first_logical_position: 8192,
            query_len: 1,
        };
        let too_wide = PagedRaggedRow {
            seq_id: 4,
            first_logical_position: 8192,
            query_len: prefill_plan::INKLING2_VERIFY_ROWS + 1,
        };
        assert!(!lane_uses_mpp_verify(&short, true));
        assert!(lane_uses_mpp_verify(&long, true));
        assert!(!lane_uses_mpp_verify(&long, false));
        assert!(!lane_uses_mpp_verify(&decode_one, true));
        assert!(!lane_uses_mpp_verify(&too_wide, true));
    }

    #[test]
    fn wave_uses_swa_mpp_verify_routes_multi_lane_auto_to_batched_varlen() {
        let long_a = PagedRaggedRow {
            seq_id: 1,
            first_logical_position: 1024,
            query_len: 8,
        };
        let long_b = PagedRaggedRow {
            seq_id: 2,
            first_logical_position: 1536,
            query_len: 8,
        };
        let short = PagedRaggedRow {
            seq_id: 3,
            first_logical_position: 128,
            query_len: 8,
        };

        // Auto: solo N == 1 keeps SWA MPP verify speedup; N >= 2 routes to batched varlen!
        assert!(wave_uses_swa_mpp_verify(
            &[long_a],
            true,
            SwaMppVerifyMode::Auto
        ));
        assert!(!wave_uses_swa_mpp_verify(
            &[short],
            true,
            SwaMppVerifyMode::Auto
        ));
        assert!(!wave_uses_swa_mpp_verify(
            &[long_a, long_b],
            true,
            SwaMppVerifyMode::Auto
        ));
        assert!(!wave_uses_swa_mpp_verify(
            &[long_a, short],
            true,
            SwaMppVerifyMode::Auto
        ));

        // ForceLowCtx: explicit override honors per-lane even for N >= 2.
        assert!(wave_uses_swa_mpp_verify(
            &[short],
            true,
            SwaMppVerifyMode::ForceLowCtx
        ));
        assert!(wave_uses_swa_mpp_verify(
            &[long_a, long_b],
            true,
            SwaMppVerifyMode::ForceLowCtx
        ));

        // Off or unsupported MPP: always false.
        assert!(!wave_uses_swa_mpp_verify(
            &[long_a],
            true,
            SwaMppVerifyMode::Off
        ));
        assert!(!wave_uses_swa_mpp_verify(
            &[long_a],
            false,
            SwaMppVerifyMode::Auto
        ));
    }

    #[test]
    fn mixed_context_ragged_verify_matches_solo_bit_exact() {
        use std::sync::{Arc, Mutex};

        use mlx_paged_attn::metal::MetalDtype;
        use mlx_paged_attn::{BlockAllocator, LayerKVPool, PageLayout, PagedAttentionConfig};

        if !mlx_core::engine::persistence::paged_kv_backend_available()
            || !inkling2_paged_prefill_mpp_supported()
        {
            return;
        }

        let block_size = 32usize;
        let num_q_heads = 24usize;
        let num_kv_heads = 8usize;
        let head_dim = 128usize;
        let rel_extent = 1024usize;
        let long_pos = 7200u32; // >= 7168 (INT8-query MPP verify on Apple10)
        let short_pos = 64u32; // < 2048 (non-MPP varlen paged attention)
        let q_len = 4u32;

        let total_long = (long_pos + q_len) as usize;
        let total_short = (short_pos + q_len) as usize;
        let num_blocks = ((total_long + total_short + 256) / block_size) as u32;
        let cfg = PagedAttentionConfig {
            block_size: block_size as u32,
            gpu_memory_mb: 512,
            head_size: head_dim as u32,
            num_kv_heads: num_kv_heads as u32,
            num_layers: 1,
            max_seq_len: Some((total_long + total_short + 128) as u32),
            max_batch_size: Some(4),
        };
        let allocator = Arc::new(Mutex::new(BlockAllocator::new(
            num_blocks,
            num_blocks,
            block_size as u32,
        )));
        let pool = LayerKVPool::new_with_layout(
            cfg,
            num_blocks,
            num_blocks,
            MetalDtype::Int8,
            PageLayout {
                keys_token_major: true,
                ..PageLayout::default()
            },
        )
        .expect("pool");
        let mut adapter = PagedKVCacheAdapter::new(allocator, Arc::new(pool), block_size as u32)
            .expect("adapter");

        // Deterministic PRNG for non-trivial INT8 KV, queries, and relative bias.
        let mut seed = 0x5EED_1234_u64;
        let mut next_vec = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = ((seed >> 33) as f32) / ((1u64 << 31) as f32);
                    (u * 2.0 - 1.0) * scale
                })
                .collect()
        };

        // Populate both sequences in the INT8 KTM paged KV cache (long_pos + q_len and short_pos + q_len).
        let seq_long: SeqId = 1;
        let seq_short: SeqId = 2;
        for (sid, total) in [(seq_long, total_long), (seq_short, total_short)] {
            let dummy_tokens: Vec<u32> = (0..total as u32).map(|i| i + sid * 100_000).collect();
            adapter.begin_request(sid).expect("begin_request");
            adapter
                .record_tokens_for(sid, &dummy_tokens)
                .expect("record_tokens_for");
            // Write KV in 512-token chunks to keep allocation tiny.
            let mut offset = 0usize;
            while offset < total {
                let chunk = (total - offset).min(512);
                let k = MxArray::from_float32(
                    &next_vec(chunk * num_kv_heads * head_dim, 0.35),
                    &[chunk as i64, num_kv_heads as i64, head_dim as i64],
                )
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
                let v = MxArray::from_float32(
                    &next_vec(chunk * num_kv_heads * head_dim, 0.35),
                    &[chunk as i64, num_kv_heads as i64, head_dim as i64],
                )
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
                adapter
                    .update_keys_values_native_recorded(0, &k, &v, offset as u32, 0)
                    .expect("write kv");
                offset += chunk;
            }
        }

        let k_pool = adapter.key_pool_array(0).expect("k_pool");
        let v_pool = adapter.value_pool_array(0).expect("v_pool");
        let (k_scale, v_scale) = adapter.scale_pool_arrays(0).expect("scales");

        let q_long = MxArray::from_float32(
            &next_vec(q_len as usize * num_q_heads * head_dim, 0.5),
            &[q_len as i64, num_q_heads as i64, head_dim as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let q_short = MxArray::from_float32(
            &next_vec(q_len as usize * num_q_heads * head_dim, 0.5),
            &[q_len as i64, num_q_heads as i64, head_dim as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let rb_long = MxArray::from_float32(
            &next_vec(q_len as usize * num_q_heads * rel_extent, 0.25),
            &[q_len as i64, num_q_heads as i64, rel_extent as i64],
        )
        .unwrap();
        let rb_short = MxArray::from_float32(
            &next_vec(q_len as usize * num_q_heads * rel_extent, 0.25),
            &[q_len as i64, num_q_heads as i64, rel_extent as i64],
        )
        .unwrap();

        let row_long = PagedRaggedRow {
            seq_id: seq_long,
            first_logical_position: long_pos,
            query_len: q_len,
        };
        let row_short = PagedRaggedRow {
            seq_id: seq_short,
            first_logical_position: short_pos,
            query_len: q_len,
        };
        let pages_per_split = device_pages_per_split();
        let int8_q_from = device_int8_query_from();

        let make_ws = |rows: &[PagedRaggedRow]| -> Vec<Option<MxArray>> {
            let cores = device_gpu_cores();
            rows.iter()
                .map(|r| {
                    if !lane_uses_mpp_verify(r, true) {
                        return None;
                    }
                    let splits = prefill_plan::inkling2_verify_most_splits(r.query_len, cores);
                    let floats = prefill_plan::workspace_floats(
                        r.query_len,
                        splits,
                        num_q_heads as u32,
                        head_dim as u32,
                    );
                    Some(MxArray::zeros(&[floats as i64], Some(DType::Float32)).unwrap())
                })
                .collect()
        };

        let run_case =
            |rows: &[PagedRaggedRow], q: &MxArray, rb: &MxArray| -> (Vec<f32>, Vec<f32>) {
                let seq_q_lens: Vec<(SeqId, u32)> =
                    rows.iter().map(|r| (r.seq_id, r.query_len)).collect();
                let mut cu = vec![0usize];
                for r in rows {
                    cu.push(cu.last().copied().unwrap_or(0) + r.query_len as usize);
                }
                let meta = build_group_attention_meta(&adapter, &seq_q_lens).expect("meta");
                let use_mpp = rows.iter().any(|r| lane_uses_mpp_verify(r, true));
                let mut wss = if use_mpp { make_ws(rows) } else { Vec::new() };
                let mode = PagedWaveMode::RaggedVerify {
                    ragged_rows: rows,
                    use_mpp_verify: use_mpp,
                    use_swa_mpp_verify: false,
                    pages_per_split,
                    int8_q_from,
                    tree_rows: None,
                };
                let (out, lse) = dispatch_paged_attention_kernel(
                    q,
                    &k_pool,
                    &v_pool,
                    &k_scale,
                    &v_scale,
                    rb,
                    &meta,
                    Inkling2KvDtype::Int8,
                    &mode,
                    &cu,
                    false, // Global layer
                    0,
                    rel_extent,
                    block_size as u32,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    &mut wss,
                )
                .expect("dispatch_paged_attention_kernel");
                (
                    out.astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap()
                        .to_vec(),
                    lse.astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap()
                        .to_vec(),
                )
            };

        let (solo_long_o, solo_long_lse) = run_case(&[row_long], &q_long, &rb_long);
        let (solo_short_o, solo_short_lse) = run_case(&[row_short], &q_short, &rb_short);

        // Mixed wave: [long, short]
        let q_ls = MxArray::concatenate(&q_long, &q_short, 0).unwrap();
        let rb_ls = MxArray::concatenate(&rb_long, &rb_short, 0).unwrap();
        let (mix_ls_o, mix_ls_lse) = run_case(&[row_long, row_short], &q_ls, &rb_ls);
        let o_lane_len = solo_long_o.len();
        let lse_lane_len = solo_long_lse.len();
        assert_eq!(
            &mix_ls_o[..o_lane_len],
            solo_long_o.as_slice(),
            "long-context lane output must be bit-exact when paired with short-context peer [long, short]"
        );
        assert_eq!(
            &mix_ls_lse[..lse_lane_len],
            solo_long_lse.as_slice(),
            "long-context lane LSE must be bit-exact when paired with short-context peer [long, short]"
        );
        assert_eq!(
            &mix_ls_o[o_lane_len..],
            solo_short_o.as_slice(),
            "short-context lane output must be bit-exact when paired with long-context peer [long, short]"
        );
        assert_eq!(
            &mix_ls_lse[lse_lane_len..],
            solo_short_lse.as_slice(),
            "short-context lane LSE must be bit-exact when paired with long-context peer [long, short]"
        );

        // Mixed wave reversed: [short, long] (exercises MPP workspace handoff when lane_idx > 0!)
        let q_sl = MxArray::concatenate(&q_short, &q_long, 0).unwrap();
        let rb_sl = MxArray::concatenate(&rb_short, &rb_long, 0).unwrap();
        let (mix_sl_o, mix_sl_lse) = run_case(&[row_short, row_long], &q_sl, &rb_sl);
        assert_eq!(
            &mix_sl_o[..o_lane_len],
            solo_short_o.as_slice(),
            "short-context lane output must be bit-exact in [short, long]"
        );
        assert_eq!(
            &mix_sl_lse[..lse_lane_len],
            solo_short_lse.as_slice(),
            "short-context lane LSE must be bit-exact in [short, long]"
        );
        assert_eq!(
            &mix_sl_o[o_lane_len..],
            solo_long_o.as_slice(),
            "long-context lane output must be bit-exact in [short, long]"
        );
        assert_eq!(
            &mix_sl_lse[lse_lane_len..],
            solo_long_lse.as_slice(),
            "long-context lane LSE must be bit-exact in [short, long]"
        );

        // Also verify Pass 3 fused path: on-the-fly `r_for_rel @ rel_bias_w^T` + fused strided `gate + sink`!
        let r_long = MxArray::from_float32(
            &next_vec(q_len as usize * num_q_heads * 16, 0.35),
            &[q_len as i64, num_q_heads as i64, 16],
        )
        .unwrap();
        let r_short = MxArray::from_float32(
            &next_vec(q_len as usize * num_q_heads * 16, 0.35),
            &[q_len as i64, num_q_heads as i64, 16],
        )
        .unwrap();
        let rel_w =
            MxArray::from_float32(&next_vec(rel_extent * 16, 0.25), &[rel_extent as i64, 16])
                .unwrap();
        let q_dim = (num_q_heads * head_dim) as i64;
        // Build strided `gate` and `sink` sliced from a wider [T, q_dim + num_q_heads + 64] buffer!
        let wide_cols = q_dim + num_q_heads as i64 + 64;
        let wide_long = MxArray::from_float32(
            &next_vec(q_len as usize * wide_cols as usize, 0.5),
            &[q_len as i64, wide_cols],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let wide_short = MxArray::from_float32(
            &next_vec(q_len as usize * wide_cols as usize, 0.5),
            &[q_len as i64, wide_cols],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let g_long = wide_long
            .slice(&[0, 32], &[q_len as i64, 32 + q_dim])
            .unwrap();
        let s_long = wide_long
            .slice(
                &[0, 32 + q_dim],
                &[q_len as i64, 32 + q_dim + num_q_heads as i64],
            )
            .unwrap();
        let g_short = wide_short
            .slice(&[0, 32], &[q_len as i64, 32 + q_dim])
            .unwrap();
        let s_short = wide_short
            .slice(
                &[0, 32 + q_dim],
                &[q_len as i64, 32 + q_dim + num_q_heads as i64],
            )
            .unwrap();

        let run_fused = |rows: &[PagedRaggedRow],
                         q: &MxArray,
                         r_arr: &MxArray,
                         g: &MxArray,
                         s: &MxArray|
         -> Vec<f32> {
            let seq_q_lens: Vec<(SeqId, u32)> =
                rows.iter().map(|r| (r.seq_id, r.query_len)).collect();
            let mut cu = vec![0usize];
            for r in rows {
                cu.push(cu.last().copied().unwrap_or(0) + r.query_len as usize);
            }
            let meta = build_group_attention_meta(&adapter, &seq_q_lens).expect("meta");
            let use_mpp = rows.iter().any(|r| lane_uses_mpp_verify(r, true));
            let mut wss = if use_mpp { make_ws(rows) } else { Vec::new() };
            let mode = PagedWaveMode::RaggedVerify {
                ragged_rows: rows,
                use_mpp_verify: use_mpp,
                use_swa_mpp_verify: false,
                pages_per_split,
                int8_q_from,
                tree_rows: None,
            };
            let (out, lse_opt) = dispatch_paged_attention_kernel_ex(
                q,
                &k_pool,
                &v_pool,
                &k_scale,
                &v_scale,
                r_arr,
                Some(&rel_w),
                Some((g, s)),
                false,
                &meta,
                Inkling2KvDtype::Int8,
                &mode,
                &cu,
                false,
                0,
                rel_extent,
                block_size as u32,
                num_q_heads,
                num_kv_heads,
                head_dim,
                &mut wss,
            )
            .expect("dispatch_paged_attention_kernel_ex");
            assert!(lse_opt.is_none());
            out.astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .to_vec()
        };

        let f_solo_long = run_fused(&[row_long], &q_long, &r_long, &g_long, &s_long);
        let f_solo_short = run_fused(&[row_short], &q_short, &r_short, &g_short, &s_short);
        let r_ls = MxArray::concatenate(&r_long, &r_short, 0).unwrap();
        let wide_ls = MxArray::concatenate(&wide_long, &wide_short, 0).unwrap();
        let g_ls = wide_ls
            .slice(&[0, 32], &[2 * q_len as i64, 32 + q_dim])
            .unwrap();
        let s_ls = wide_ls
            .slice(
                &[0, 32 + q_dim],
                &[2 * q_len as i64, 32 + q_dim + num_q_heads as i64],
            )
            .unwrap();
        let f_mix_ls = run_fused(&[row_long, row_short], &q_ls, &r_ls, &g_ls, &s_ls);
        assert_eq!(
            &f_mix_ls[..o_lane_len],
            f_solo_long.as_slice(),
            "fused long-context lane must be bit-exact in [long, short]"
        );
        assert_eq!(
            &f_mix_ls[o_lane_len..],
            f_solo_short.as_slice(),
            "fused short-context lane must be bit-exact in [long, short]"
        );
    }
}

mod dflash2_plan_tests {
    use super::*;
    use mlx_core::disk_tier::DiskTierOptions;
    use mlx_core::engine::plan::{DecoderPlan, TurnPlan, TurnRequest};
    use mlx_core::models::inkling2::kv_cache::default_inkling2_kv_format;
    use mlx_core::models::inkling2::model::{default_decode_share, next_inkling2_model_id};
    use mlx_core::models::inkling2::scheduled_dspark::Inkling2ScheduledDsparkStates;
    use mlx_core::models::quantized_linear::LinearProj;
    use mlx_core::models::qwen3_5::config::Qwen3_5Config;
    use mlx_core::models::qwen3_5::dflash2::{
        DFLASH2_DRAFT_PROPOSALS, tiny_dflash2_model_with_block,
    };
    use mlx_core::nn::{Embedding, Linear};
    use mlx_core::transformer::Activations;

    pub(super) fn build_dflash2_only_inner() -> Inkling2Inner {
        let d = 256usize;
        let vocab = 64usize;
        let unpadded_vocab = 60usize;
        let config = Inkling2Config {
            model_type: "inkling2".to_string(),
            hidden_size: d,
            num_hidden_layers: 2,
            num_physical_layers: Some(2),
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 128,
            value_head_dim: None,
            vocab_size: vocab,
            padded_vocab_size: Some(vocab),
            unpadded_vocab_size: Some(unpadded_vocab),
            rms_norm_eps: 1e-6,
            max_position_embeddings: 256,
            sliding_window: 64,
            sliding_window_pattern: vec![true, false],
            local_layer_ids: vec![0],
            sconv_kernel_size: 4,
            n_layers_per_attn_res_block: 2,
            d_rel: 16,
            rel_extent: 64,
            qk_l2_clip_threshold: 16.0,
            rel_l2_clip_threshold: 8.0,
            log_scaling_n_floor: 4,
            log_scaling_alpha: 0.25,
            num_experts: 4,
            num_experts_per_tok: 2,
            moe_intermediate_size: Some(64),
            intermediate_size: Some(64),
            route_scale: 1.0,
            mlp_gate_softcap: 15.0,
            mlp_up_softcap: 15.0,
            final_logit_softcapping: 30.0,
            loop_config: None,
            vision_config: None,
            dspark_config: None,
            eos_token_id: 2,
            pad_token_id: 0,
            gate_up_interleaved: false,
        };

        let emb_w = MxArray::zeros(&[vocab as i64, d as i64], Some(DType::BFloat16)).expect("emb");
        let embed_tokens = Embedding::from_weight(&emb_w).expect("Embedding::from_weight");
        let embed_norm = MxArray::ones(&[d as i64], Some(DType::Float32)).expect("embed_norm");
        let output_res_query = MxArray::zeros(&[1, d as i64], Some(DType::Float32)).expect("out_q");
        let output_res_query_t = output_res_query.transpose(None).expect("out_q_t");
        let output_norm = MxArray::ones(&[d as i64], Some(DType::Float32)).expect("out_norm");
        let lm_w = MxArray::zeros(&[vocab as i64, d as i64], Some(DType::BFloat16)).expect("lm_w");
        let lm_head = LinearProj::Standard(Linear::from_weights(&lm_w, None).expect("lm_head"));

        let draft_target = Qwen3_5Config {
            rope_scaling: None,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            vocab_size: vocab as i32,
            hidden_size: d as i32,
            num_layers: 4,
            num_heads: 2,
            num_kv_heads: 1,
            intermediate_size: 512,
            rms_norm_eps: 1e-6,
            head_dim: 128,
            tie_word_embeddings: false,
            attention_bias: false,
            max_position_embeddings: 256,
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
        let draft = tiny_dflash2_model_with_block(&draft_target, DFLASH2_DRAFT_PROPOSALS)
            .expect("tiny DFlash2 draft");

        let mut inner = Inkling2Inner {
            config,
            embed_tokens,
            embed_norm,
            layers: Vec::new(),
            output_res_query,
            output_res_query_t,
            output_norm,
            lm_head,
            lm_head_bf16_unpadded: None,
            vision_encoder: None,
            tokenizer: None,
            dspark: None,
            dflash2: Some(draft),
            dflash2_identity: None,
            dspark_turn_contexts: HashMap::new(),
            cuda_dflash2_ctx: None,
            cuda_verify_budget: mlx_core::models::qwen3_5::verify_tree::VerifyBudget::new(),
            cuda_lookup_acceptance: mlx_core::models::qwen3_5::verify_tree::LookupAcceptance::new(),
            cuda_dspark_ctx: None,
            scheduled_dspark: Inkling2ScheduledDsparkStates::default(),
            paged: None,
            flat_cache: None,
            cuda_cache: None,
            cuda_kv_format: mlx_core::models::inkling2::cuda_kv::Inkling2CudaKvFormat::Bf16,
            cached_token_history: Vec::new(),
            cached_image_key: None,
            turn_cancel: None,
            model_id: next_inkling2_model_id(),
            memory_plan: None,
            memory_registration: None,
            wired: None,
            cache_recency: Arc::new(CacheRecency::new()),
            decode_share: default_decode_share(),
            max_context: None,
            activations: Activations::Auto,
            disk_options: DiskTierOptions::default(),
            prefill_runs: HashMap::new(),
        };
        inner
            .enable_paged(Inkling2PagedConfig {
                kv_format: default_inkling2_kv_format(),
                block_size: 32,
                max_model_len: 128,
                max_chunk: 64,
                max_concurrent_sequences: 1,
                gpu_memory_mb: None,
            })
            .expect("enable_paged");
        inner
    }

    #[test]
    fn dflash2_only_execution_plan_and_resolve_params() {
        let mut backend = build_dflash2_only_inner();
        assert!(backend.dflash2.is_some());
        assert!(backend.dspark.is_none());
        assert!(backend.paged.is_some());
        assert!(
            backend.has_speculative_draft(),
            "has_speculative_draft() (backing has_mtp_weights()) must be true for DFlash2-only"
        );

        let block_size = backend.dflash2.as_ref().unwrap().config.block_size;
        assert_eq!(block_size, DFLASH2_DRAFT_PROPOSALS);

        // 1. `execution_plan()` must advertise `SpeculativePlan` with image media support when DFlash2 + paged are active.
        let exec = backend.execution_plan();
        assert_eq!(
            exec.speculative,
            Some(SpeculativePlan {
                kind: SpeculativeKind::DraftModel,
                supported_input_media: MediaCapabilities::IMAGES,
                supported_context_media: MediaCapabilities::NONE,
                supports_paged_attention: true,
                supports_streaming: true,
            })
        );

        // 2. `TurnPlan::resolve(...)` selects `DecoderPlan::Speculative` when `enable_mtp = Some(true)`
        //    and when callers default `speculative_requested` from `has_mtp_weights()` (`has_speculative_draft()`).
        let explicit_mtp_cfg = ChatConfig {
            enable_mtp: Some(true),
            ..ChatConfig::default()
        };
        let explicit_mtp_params = backend.resolve_params(&explicit_mtp_cfg);
        assert!(explicit_mtp_params.enable_mtp);

        for (streaming, speculative_requested) in [
            (false, explicit_mtp_params.enable_mtp),
            (true, explicit_mtp_params.enable_mtp),
            (false, backend.has_speculative_draft()),
            (true, backend.has_speculative_draft()),
        ] {
            let plan = TurnPlan::resolve(
                exec,
                TurnRequest {
                    is_delta: false,
                    input_media: MediaCapabilities::NONE,
                    context_media: MediaCapabilities::NONE,
                    speculative_requested,
                    streaming,
                },
            );
            assert_eq!(
                plan.decoder,
                DecoderPlan::Speculative(SpeculativeKind::DraftModel),
                "DFlash2-only turn must resolve to Speculative (streaming={streaming})"
            );
            assert!(plan.use_paged_attention);
        }

        // Explicitly disabling MTP keeps the turn autoregressive.
        let disabled_plan = TurnPlan::resolve(
            exec,
            TurnRequest {
                is_delta: false,
                input_media: MediaCapabilities::NONE,
                context_media: MediaCapabilities::NONE,
                speculative_requested: false,
                streaming: false,
            },
        );
        assert_eq!(disabled_plan.decoder, DecoderPlan::Autoregressive);

        // 3. `resolve_params(&ChatConfig::default())` uses DFlash2 `block_size` (7) and `mtp_adaptive_depth = false`.
        let default_params = backend.resolve_params(&ChatConfig::default());
        assert_eq!(default_params.mtp_depth, block_size);
        assert!(
            !default_params.mtp_adaptive_depth,
            "DFlash2 must default mtp_adaptive_depth=false to avoid exclusive barrier routing"
        );

        // 4. Explicit `mtp_depth = Some(6)` is preserved (not clamped to native MTP's 5!),
        //    `Some(99)` clamps to `block_size`, and `<= 0` clamps to `1`.
        let depth6 = backend.resolve_params(&ChatConfig {
            mtp_depth: Some(6),
            ..ChatConfig::default()
        });
        assert_eq!(depth6.mtp_depth, 6);
        assert!(!depth6.mtp_adaptive_depth);

        let depth99 = backend.resolve_params(&ChatConfig {
            mtp_depth: Some(99),
            ..ChatConfig::default()
        });
        assert_eq!(depth99.mtp_depth, block_size);
        assert!(!depth99.mtp_adaptive_depth);

        let depth0 = backend.resolve_params(&ChatConfig {
            mtp_depth: Some(0),
            ..ChatConfig::default()
        });
        assert_eq!(depth0.mtp_depth, 1);

        let depth_neg = backend.resolve_params(&ChatConfig {
            mtp_depth: Some(-3),
            ..ChatConfig::default()
        });
        assert_eq!(depth_neg.mtp_depth, 1);

        // Explicit `mtp_adaptive_depth = Some(true)` is still respected.
        let explicit_adaptive = backend.resolve_params(&ChatConfig {
            mtp_adaptive_depth: Some(true),
            ..ChatConfig::default()
        });
        assert!(explicit_adaptive.mtp_adaptive_depth);

        // 5. Removing paged runtime or DFlash2 clears `execution_plan().speculative`.
        let saved_paged = backend.paged.take();
        assert!(backend.execution_plan().speculative.is_none());
        backend.paged = saved_paged;
        backend.dflash2 = None;
        assert!(!backend.has_speculative_draft());
        assert!(backend.execution_plan().speculative.is_none());
        let no_draft_plan = TurnPlan::resolve(
            backend.execution_plan(),
            TurnRequest {
                is_delta: false,
                input_media: MediaCapabilities::NONE,
                context_media: MediaCapabilities::NONE,
                speculative_requested: true,
                streaming: false,
            },
        );
        assert_eq!(no_draft_plan.decoder, DecoderPlan::Autoregressive);
    }

    #[test]
    fn ar_batched_draft_window_capture_error_invalidates_affected_rows_only() {
        struct FailSeqGuard;
        impl Drop for FailSeqGuard {
            fn drop(&mut self) {
                FAIL_DRAFT_WINDOW_CAPTURE_SEQ.with(|c| c.set(None));
            }
        }
        let _fail_guard = FailSeqGuard;

        let mut backend = build_dflash2_only_inner();
        let (width, slots, n_taps, hidden) = {
            let draft = backend.dflash2.as_ref().expect("dflash2");
            (
                draft.config.context_width(),
                draft.config.sliding_window as u32,
                draft.config.target_layers.len(),
                backend.config.hidden_size as i64,
            )
        };

        // Pre-populate live + block-boundary draft windows for both `seq_a` (1) and `seq_b` (2).
        {
            let rt = backend.paged.as_mut().expect("paged");
            let seed = MxArray::zeros(&[1, 32, i64::from(width)], Some(DType::BFloat16))
                .expect("seed fused");
            rt.record_fused_draft_window(1, 0, &seed, width, slots)
                .expect("seed seq 1");
            rt.record_fused_draft_window(2, 0, &seed, width, slots)
                .expect("seed seq 2");
            assert_eq!(rt.draft_windows.get(&1).map(|w| w.end()), Some(32));
            assert_eq!(rt.draft_windows.get(&2).map(|w| w.end()), Some(32));
            assert!(rt.block_boundary_draft_window.contains_key(&1));
            assert!(rt.block_boundary_draft_window.contains_key(&2));
        }

        // 1. Per-row failure on seq 2: seq 2 is invalidated, seq 1 advances cleanly to 33!
        let valid_taps: Vec<MxArray> = (0..n_taps)
            .map(|_| MxArray::zeros(&[2, hidden], Some(DType::BFloat16)).expect("tap"))
            .collect();
        FAIL_DRAFT_WINDOW_CAPTURE_SEQ.with(|c| c.set(Some(2)));
        backend.record_batched_taps_to_draft_windows_best_effort(&[(1, 32), (2, 32)], &valid_taps);
        FAIL_DRAFT_WINDOW_CAPTURE_SEQ.with(|c| c.set(None));
        {
            let rt = backend.paged.as_ref().expect("paged");
            assert_eq!(rt.draft_windows.get(&1).map(|w| w.end()), Some(33));
            assert!(rt.block_boundary_draft_window.contains_key(&1));
            assert!(!rt.draft_windows.contains_key(&2));
            assert!(!rt.block_boundary_draft_window.contains_key(&2));
        }

        // 2. Batch fuse failure (mismatched tap count): invalidates all participating rows safely.
        let bad_taps = vec![MxArray::zeros(&[2, hidden], Some(DType::BFloat16)).expect("bad tap")];
        backend.record_batched_taps_to_draft_windows_best_effort(&[(1, 33), (2, 33)], &bad_taps);
        {
            let rt = backend.paged.as_ref().expect("paged");
            assert!(!rt.draft_windows.contains_key(&1));
            assert!(!rt.block_boundary_draft_window.contains_key(&1));
        }
    }

    /// Round-10 Finding 3 regression:
    /// Advancing a cache-enabled sequence across multiple 32-token block boundaries (both exact
    /// hits `0 -> 32 -> 64 -> 70` and multi-token chunks crossing boundaries mid-chunk
    /// `0 -> 28 -> 36 -> 60 -> 68 -> 70`):
    /// 1. Stores a detached device-side [`BoundaryDraftWindow::Device`] at the latest boundary
    ///    (`64`) with exact bounds `[64 - slots, 64)` and ZERO synchronous host waits during
    ///    `record_fused_draft_window` on Metal.
    /// 2. Subsequent tokens `64..70` written into `draft_windows` NEVER overwrite or corrupt the
    ///    detached snapshot at `64`.
    /// 3. `draft_windows_bytes()` accounts cleanly for both the live window and the detached
    ///    device boundary snapshot.
    /// 4. Deferring packing to `capture_boundary_with_window` produces a [`PackedDraftWindow`]
    ///    byte-identical to a ground-truth window containing strictly rows `0..64`.
    #[test]
    fn block_boundary_draft_window_detaches_device_snapshot_without_host_stalls() {
        use mlx_core::models::inkling2::state_disk::Inkling2StateGeometry;

        let mut backend = build_dflash2_only_inner();
        let (draft_cfg, width, slots) = {
            let draft = backend.dflash2.as_ref().expect("dflash2");
            (
                draft.config.clone(),
                draft.config.context_width(),
                draft.config.sliding_window as u32,
            )
        };
        {
            let rt = backend.paged.as_mut().expect("paged");
            let geom = Inkling2StateGeometry::from_coordinator_with_draft(
                &backend.config,
                &rt.coordinator,
                Some(&draft_cfg),
            )
            .expect("geom");
            assert!(geom.draft_window_span_bytes > 0);
            rt.state_store.set_geometry(geom);
        }

        // Build 70 distinct BF16 rows so overwriting ring slots with 64..70 is unmistakably visible.
        let total_rows = 70usize;
        let all_rows = MxArray::random_normal(
            &[1, total_rows as i64, i64::from(width)],
            0.0,
            1.0,
            Some(DType::BFloat16),
        )
        .expect("all_rows");
        MxArray::eval_arrays(&[&all_rows]).expect("eval all_rows");

        // Independent ground-truth PackedDraftWindow covering strictly rows `0..64`.
        let rows_0_64 = all_rows.slice_axis(1, 0, 64).expect("slice 0..64");
        let mut truth_win = DraftContextWindow::new(width, slots).expect("truth_win");
        truth_win.store_rows(&rows_0_64, 0).expect("truth store");
        let expected_packed_64 = PackedDraftWindow::from_window(&truth_win).expect("truth packed");
        assert!(expected_packed_64.is_complete_for(64));

        // Pre-slice chunks outside the host_waits window so we measure ONLY `record_fused_draft_window`.
        let exact_chunks: Vec<(u32, MxArray)> = [(0u32, 32i64), (32, 64), (64, 70)]
            .into_iter()
            .map(|(start, end)| {
                let slice = all_rows
                    .slice_axis(1, i64::from(start), end)
                    .expect("exact chunk");
                (start, slice)
            })
            .collect();
        let crossing_chunks: Vec<(u32, MxArray)> =
            [(0u32, 28i64), (28, 36), (36, 60), (60, 68), (68, 70)]
                .into_iter()
                .map(|(start, end)| {
                    let slice = all_rows
                        .slice_axis(1, i64::from(start), end)
                        .expect("crossing chunk");
                    (start, slice)
                })
                .collect();

        let metal_available = unsafe { mlx_sys::mlx_metal_is_available() };
        if metal_available {
            mlx_core::array::host_waits::start();
        }
        {
            let rt = backend.paged.as_mut().expect("paged");
            // Seq 1: exact boundary hits 0 -> 32 -> 64 -> 70.
            for (pos, chunk) in &exact_chunks {
                rt.record_fused_draft_window(1, *pos, chunk, width, slots)
                    .expect("record exact chunk");
            }
            // Seq 2: multi-token chunks crossing boundaries 32 and 64 mid-chunk.
            for (pos, chunk) in &crossing_chunks {
                rt.record_fused_draft_window(2, *pos, chunk, width, slots)
                    .expect("record crossing chunk");
            }
        }
        if metal_available {
            let waits = mlx_core::array::host_waits::take();
            assert!(
                waits.is_empty(),
                "record_fused_draft_window must trigger ZERO synchronous host waits across block boundaries on Metal (got {waits:?})"
            );
        }

        // Verify live windows ended at 70, boundary windows are `Device` snapshots at 64,
        // `draft_windows_bytes()` accounts for all 4 device windows (2 live + 2 boundary),
        // and both detached snapshots match ground truth at 64 byte-for-byte despite 64..70 writes!
        let one_win_bytes = DraftContextWindow::bytes(width, slots);
        let conv = Inkling2ShortConvState::new(
            backend.config.num_layer_visits(),
            backend.config.sconv_kernel_size,
            backend.config.num_key_value_heads * backend.config.head_dim,
            backend.config.hidden_size,
            DType::BFloat16,
        )
        .expect("conv");
        let tokens_1: Vec<u32> = (10u32..80u32).collect();
        let tokens_2: Vec<u32> = (110u32..180u32).collect();
        {
            let rt = backend.paged.as_mut().expect("paged");
            assert_eq!(rt.draft_windows_bytes(), 4 * one_win_bytes);

            for (seq_id, tokens, salt) in [(1u32, &tokens_1, 701u64), (2u32, &tokens_2, 702u64)] {
                assert_eq!(rt.draft_windows.get(&seq_id).map(|w| w.end()), Some(70));
                let (boundary, bwin) = rt
                    .block_boundary_draft_window
                    .get(&seq_id)
                    .expect("boundary snapshot present");
                assert_eq!(*boundary, 64);
                match bwin {
                    BoundaryDraftWindow::Device(dev) => {
                        assert_eq!(dev.end(), 64);
                        assert_eq!(dev.begin(), 64u32.saturating_sub(slots));
                        let packed = PackedDraftWindow::from_window(dev).expect("pack device snap");
                        assert_eq!(
                            packed, expected_packed_64,
                            "seq {seq_id} detached snapshot at 64 must match ground truth 0..64 despite 64..70 writes"
                        );
                    }
                    BoundaryDraftWindow::Packed(_) => {
                        panic!("live decode boundary snapshot must stay device-side, not Packed");
                    }
                }

                if mlx_core::engine::persistence::paged_kv_backend_available() {
                    // Publish via `capture_boundary_with_window` and confirm exact persisted PackedDraftWindow.
                    rt.coordinator
                        .reset_scheduled_request(seq_id)
                        .expect("reset seq");
                    rt.coordinator
                        .record_tokens_all(seq_id, tokens)
                        .expect("record tokens");
                    let bwin_ref = rt
                        .block_boundary_draft_window
                        .get(&seq_id)
                        .filter(|(wb, _)| *wb == 64)
                        .map(|(_, w)| w);
                    let id = rt
                        .state_store
                        .capture_boundary_with_window(
                            &mut rt.coordinator,
                            &conv,
                            seq_id,
                            tokens,
                            64,
                            salt,
                            StateClass::Ordinary,
                            bwin_ref,
                            None,
                        )
                        .expect("capture_boundary_with_window")
                        .expect("entry id");
                    let stored = rt
                        .state_store
                        .store
                        .get(id)
                        .expect("stored entry")
                        .ram()
                        .expect("ram anchor")
                        .draft_window
                        .as_ref()
                        .expect("stored draft_window");
                    assert_eq!(
                        stored, &expected_packed_64,
                        "seq {seq_id} capture_boundary_with_window must publish exact PackedDraftWindow at 64"
                    );
                    // Release this sequence's KV blocks & anchor before testing the next sequence so
                    // the compact 4-block synthetic test pool has room for seq 2.
                    let _ =
                        rt.state_store
                            .reclaim_entry_with_options(&rt.coordinator, id, false, true);
                    rt.coordinator
                        .release_request_all(seq_id)
                        .expect("release seq");
                }
            }
        }
    }

    #[test]
    fn rollback_across_block_boundary_rewinds_conv_and_captures_prior_boundary() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::backend::PagedBackend;

        let mut inner = build_dflash2_only_inner();
        let seq_id = 0u32;
        let salt = 0x16B0u64;

        let make_sentinel_conv = |cfg: &Inkling2Config, val: f32| -> Inkling2ShortConvState {
            let mut conv = Inkling2ShortConvState::new(
                cfg.num_layer_visits(),
                cfg.sconv_kernel_size,
                cfg.num_key_value_heads * cfg.head_dim,
                cfg.hidden_size,
                DType::BFloat16,
            )
            .expect("conv");
            let hist = (cfg.sconv_kernel_size - 1) as i64;
            let kv_dim = (cfg.num_key_value_heads * cfg.head_dim) as i64;
            let filled = MxArray::full(
                &[hist, kv_dim],
                napi::Either::A(val as f64),
                Some(DType::BFloat16),
            )
            .expect("sentinel k");
            conv.visits[0].k = filled;
            conv
        };

        // Case A: pos=63 (boundary 32 recorded) -> EOS steps to 64 (records 64, demotes 32 to
        // previous) -> reconcile rolls back 64 -> 63 -> rewind restores (32, conv_32) ->
        // finalize captures Ordinary at 32 with conv_32 (not skipped!).
        let conv_32 = make_sentinel_conv(&inner.config, 1.5);
        let conv_63 = make_sentinel_conv(&inner.config, 2.5);
        let conv_64 = make_sentinel_conv(&inner.config, 3.5);
        let tokens_64: Vec<u32> = (100u32..164u32).collect();
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.active_seq = seq_id;
            rt.reset_sequence(seq_id, &inner.config).unwrap();
            rt.coordinator
                .record_tokens_all(seq_id, &tokens_64[..32])
                .unwrap();
            rt.conv_states.insert(seq_id, conv_32.clone());
            rt.record_block_boundary_conv(seq_id, 32);

            rt.coordinator
                .record_tokens_all(seq_id, &tokens_64[32..63])
                .unwrap();
            rt.conv_states.insert(seq_id, conv_63.clone());
            rt.prev_conv_snapshots.insert(seq_id, (63, conv_63.clone()));

            // Decode step on trailing EOS token crossing 63 -> 64.
            rt.coordinator
                .record_tokens_all(seq_id, &tokens_64[63..64])
                .unwrap();
            rt.conv_states.insert(seq_id, conv_64);
            rt.record_block_boundary_conv(seq_id, 64);

            let hist = rt.block_boundary_conv.get(&seq_id).expect("history");
            assert_eq!(hist.current.0, 64);
            assert_eq!(hist.previous.as_ref().map(|p| p.0), Some(32));
        }

        // prompt_len=60, generated=[60, 61, 62, EOS(63)] with keep_all=false -> target_len=63.
        assert!(inner.reconcile_paged_request_tokens(60, &tokens_64[60..64], false));
        {
            let rt = inner.paged.as_ref().unwrap();
            assert_eq!(rt.coordinator.request_token_count_all(seq_id).unwrap(), 63);
            let hist = rt
                .block_boundary_conv
                .get(&seq_id)
                .expect("rewound history must retain prior boundary 32");
            assert_eq!(hist.current.0, 32);
            assert!(hist.previous.is_none());
        }
        inner.finalize_paged_turn(true, salt);
        {
            let rt = inner.paged.as_ref().unwrap();
            let entry =
                rt.state_store.store.entries().next().expect(
                    "finalize_paged_turn must capture Ordinary at 32 after 64->63 rollback",
                );
            assert_eq!(entry.depth(), 32);
            assert!(!entry.checkpoint());
            let conv_bytes = &entry.ram().expect("ram anchor").conv_data;
            let captured_k0 = half::bf16::from_le_bytes([conv_bytes[0], conv_bytes[1]]).to_f32();
            assert!(
                (captured_k0 - 1.5).abs() < 1e-2,
                "captured conv must be conv_32 (1.5), got {captured_k0}"
            );
        }

        // Case B: recorded=32 -> rolled back to 31 (previous = None) -> block_boundary_conv
        // entry is removed cleanly so Turn 2 cannot capture stale conv_at_32!
        let tokens_32: Vec<u32> = (200u32..232u32).collect();
        let conv_31 = make_sentinel_conv(&inner.config, 4.5);
        let conv_32_stale = make_sentinel_conv(&inner.config, 5.5);
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.active_seq = seq_id;
            rt.reset_sequence(seq_id, &inner.config).unwrap();
            rt.coordinator
                .record_tokens_all(seq_id, &tokens_32[..31])
                .unwrap();
            rt.conv_states.insert(seq_id, conv_31.clone());
            rt.prev_conv_snapshots.insert(seq_id, (31, conv_31));

            rt.coordinator
                .record_tokens_all(seq_id, &tokens_32[31..32])
                .unwrap();
            rt.conv_states.insert(seq_id, conv_32_stale);
            rt.record_block_boundary_conv(seq_id, 32);
            assert_eq!(rt.block_boundary_conv.get(&seq_id).unwrap().current.0, 32);
        }
        assert!(inner.reconcile_paged_request_tokens(30, &tokens_32[30..32], false));
        {
            let rt = inner.paged.as_ref().unwrap();
            assert_eq!(rt.coordinator.request_token_count_all(seq_id).unwrap(), 31);
            assert!(
                !rt.block_boundary_conv.contains_key(&seq_id),
                "rolling back 32->31 with previous=None must clear block_boundary_conv"
            );
        }

        // Case C: `rewind_block_boundary_conv` with `target_len` matching `abort_prefill_run`
        // rewinds deeper boundary cleanly without dropping valid shallower boundary.
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.conv_states.insert(seq_id, conv_32.clone());
            rt.record_block_boundary_conv(seq_id, 32);
            rt.conv_states.insert(seq_id, conv_63);
            rt.record_block_boundary_conv(seq_id, 64);
            rt.rewind_block_boundary_conv(seq_id, 40);
            assert_eq!(rt.current_block_boundary_conv(seq_id).unwrap().0, 32);
            rt.rewind_block_boundary_conv(seq_id, 16);
            assert!(rt.current_block_boundary_conv(seq_id).is_none());
        }
    }

    /// Regression test for atomic multi-sub-slice prefill checkpoint staging:
    /// When a multi-sub-slice prefill unit `[64..192)` spans an internal rolling checkpoint
    /// (`128`) and prompt junction (`160`), injecting a draft-append failure on `sub1` (`[128..160)`)
    /// AFTER `sub0` (`[64..128)`) has completed MUST roll back cleanly WITHOUT publishing any
    /// post-frontier checkpoint (`128` or `160`), WITHOUT retiring the prior checkpoint at `64`,
    /// and WITHOUT modifying Group 0 marked blocks — across BOTH fast (`budget_ms = None`) and
    /// resumable (`budget_ms = Some(0.0)`) paths.
    #[test]
    fn failed_prefill_draft_append_leaves_statestore_checkpoints_and_marks_untouched() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::hybrid_scheduler::ScheduledPrefillPass;

        struct CheckpointIntervalGuard(Option<u32>);
        impl CheckpointIntervalGuard {
            fn set(interval: u32) -> Self {
                let prev = mlx_core::models::inkling2::state_disk::CHECKPOINT_INTERVAL_OVERRIDE
                    .with(|cell| cell.replace(Some(interval)));
                Self(prev)
            }
        }
        impl Drop for CheckpointIntervalGuard {
            fn drop(&mut self) {
                mlx_core::models::inkling2::state_disk::CHECKPOINT_INTERVAL_OVERRIDE
                    .with(|cell| cell.set(self.0));
            }
        }

        struct FailDraftAppendGuard;
        impl Drop for FailDraftAppendGuard {
            fn drop(&mut self) {
                super::FAIL_PREFILL_DRAFT_APPEND_AT.with(|c| c.set(None));
            }
        }

        let _cp_guard = CheckpointIntervalGuard::set(64);
        let _fail_guard = FailDraftAppendGuard;
        let gen_stream = Stream::generation();
        let prompt: Vec<u32> = (0u32..192u32).map(|i| 10 + (i % 80)).collect();

        let drive_unit = |inner: &mut Inkling2Inner,
                          seq_id: SeqId,
                          start: usize,
                          end: usize,
                          salt: u64,
                          budget_ms: Option<f64>|
         -> Result<Option<MxArray>> {
            for _ in 0..256 {
                match inner.run_paged_prefill_pass(
                    seq_id, &prompt, start, end, salt, true, gen_stream, budget_ms,
                )? {
                    ScheduledPrefillPass::Paused => {}
                    ScheduledPrefillPass::Done(logits) => return Ok(logits),
                }
            }
            panic!("prefill pass did not terminate");
        };

        let build_ready_inner = || {
            let mut inner = crate::support::build_synthetic_dflash2_inner(512, None);
            inner
                .enable_paged(Inkling2PagedConfig {
                    kv_format: mlx_core::models::inkling2::kv_cache::default_inkling2_kv_format(),
                    block_size: 32,
                    max_model_len: 512,
                    max_chunk: 128,
                    max_concurrent_sequences: 2,
                    gpu_memory_mb: None,
                })
                .expect("enable_paged with headroom for 128-token unit");
            inner
        };

        for (case_idx, budget_ms) in [None, Some(0.0)].into_iter().enumerate() {
            let mut inner = build_ready_inner();
            let seq_id = 1u32;
            let salt = 0xD200u64 + case_idx as u64;

            inner
                .prepare_prefix_sync(seq_id, &prompt, true, salt)
                .expect("prepare prefix");
            assert!(
                inner
                    .begin_scheduled_dspark(seq_id, 0)
                    .expect("begin dspark")
            );
            assert!(
                drive_unit(&mut inner, seq_id, 0, 64, salt, None)
                    .expect("seed prefix [0..64)")
                    .is_none()
            );

            // Snapshot pre-unit StateStore entry (rolling checkpoint at 64) and Group 0 marks.
            let (prior_id, prior_marks, prior_adapter_marks) = {
                let rt = inner.paged.as_ref().expect("paged");
                let entries: Vec<_> = rt.state_store.store.entries().collect();
                assert_eq!(
                    entries.len(),
                    1,
                    "case {case_idx}: expected exactly 1 seeded checkpoint at depth 64"
                );
                assert_eq!(entries[0].depth(), 64);
                assert!(entries[0].checkpoint());
                let mut marks: Vec<u64> = rt.state_store.store.marks().collect();
                marks.sort_unstable();
                assert!(
                    !marks.is_empty(),
                    "case {case_idx}: seeded checkpoint must mark Group 0 blocks in StateStore"
                );
                let adapter_marks = rt.coordinator.full_adapter().marked_blocks();
                assert_eq!(
                    rt.current_block_boundary_conv(seq_id).map(|(b, _)| b),
                    Some(64)
                );
                assert_eq!(
                    rt.block_boundary_draft_window.get(&seq_id).map(|(b, _)| *b),
                    Some(64)
                );
                (entries[0].id(), marks, adapter_marks)
            };

            // Inject draft-append failure on `sub1 = [128..160)` AFTER `sub0 = [64..128)` passed
            // rolling checkpoint boundary `128`.
            super::FAIL_PREFILL_DRAFT_APPEND_AT.with(|c| c.set(Some((seq_id, 128))));
            let Err(err) = drive_unit(&mut inner, seq_id, 64, 192, salt, budget_ms) else {
                panic!("case {case_idx}: injected draft append failure at 128 must return Err");
            };
            super::FAIL_PREFILL_DRAFT_APPEND_AT.with(|c| c.set(None));
            assert!(
                err.reason.contains("injected prefill draft append failure"),
                "case {case_idx}: unexpected error: {}",
                err.reason
            );

            // Verify rollback restored frontier & conv AND left StateStore + marks untouched!
            {
                let rt = inner.paged.as_ref().expect("paged");
                assert_eq!(
                    rt.coordinator.request_token_count_all(seq_id).unwrap(),
                    64,
                    "case {case_idx}: KV frontier must roll back to unit_start=64"
                );
                assert_eq!(
                    rt.current_block_boundary_conv(seq_id).map(|(b, _)| b),
                    Some(64),
                    "case {case_idx}: block_boundary_conv must stay at 64"
                );
                assert_eq!(
                    rt.block_boundary_draft_window.get(&seq_id).map(|(b, _)| *b),
                    Some(64),
                    "case {case_idx}: pre-unit block_boundary_draft_window at 64 must survive"
                );
                let survived = rt
                    .state_store
                    .store
                    .get(prior_id)
                    .expect("prior checkpoint at 64 must NOT be retired on failed unit commit");
                assert_eq!(survived.depth(), 64);
                assert!(survived.checkpoint());
                assert_eq!(
                    rt.state_store.store.entries().count(),
                    1,
                    "case {case_idx}: no post-frontier checkpoint (128 or 160) may be published"
                );
                let mut after_marks: Vec<u64> = rt.state_store.store.marks().collect();
                after_marks.sort_unstable();
                assert_eq!(
                    after_marks, prior_marks,
                    "case {case_idx}: StateStore Group 0 marks must remain identical after rollback"
                );
                assert_eq!(
                    rt.coordinator.full_adapter().marked_blocks(),
                    prior_adapter_marks,
                    "case {case_idx}: Group 0 adapter marked blocks must remain identical after rollback"
                );
            }
            assert!(
                !inner.scheduled_dspark.seq_lanes.contains_key(&seq_id),
                "case {case_idx}: drifted scheduled draft lane must be dropped on rollback"
            );

            // Happy path with same `budget_ms`: commits cleanly and publishes BOTH rolling
            // checkpoint `128` (retiring `64`) and Ordinary prompt junction `160` with draft windows!
            let mut happy = build_ready_inner();
            happy
                .prepare_prefix_sync(seq_id, &prompt, true, salt)
                .expect("prepare happy");
            assert!(
                happy
                    .begin_scheduled_dspark(seq_id, 0)
                    .expect("begin happy dspark")
            );
            assert!(
                drive_unit(&mut happy, seq_id, 0, 64, salt, None)
                    .expect("happy [0..64)")
                    .is_none()
            );
            assert!(
                drive_unit(&mut happy, seq_id, 64, 192, salt, budget_ms)
                    .expect("happy [64..192)")
                    .is_some()
            );
            {
                let rt = happy.paged.as_ref().expect("paged");
                assert_eq!(rt.coordinator.request_token_count_all(seq_id).unwrap(), 192);
                assert_eq!(
                    rt.current_block_boundary_conv(seq_id).map(|(b, _)| b),
                    Some(192)
                );
                assert_eq!(
                    rt.block_boundary_draft_window.get(&seq_id).map(|(b, _)| *b),
                    Some(192)
                );
                let mut published: Vec<(usize, bool, bool)> = rt
                    .state_store
                    .store
                    .entries()
                    .map(|e| {
                        (
                            e.depth(),
                            e.checkpoint(),
                            e.ram().is_some_and(|r| r.draft_window.is_some()),
                        )
                    })
                    .collect();
                published.sort_unstable();
                assert_eq!(
                    published,
                    vec![(128, true, true), (160, false, true)],
                    "case {case_idx}: happy path must publish checkpoint 128 and junction 160 with draft windows"
                );
            }
        }
    }

    /// WS2: Pure sub-boundary helper check matching the live Recon/Verify offsets (cross-platform).
    #[test]
    fn prefill_sub_boundaries_with_extra_splits_live_offsets() {
        let live_extra: BTreeSet<u32> = [13_472u32, 13_632u32].into_iter().collect();
        assert_eq!(
            prefill_sub_boundaries_with_extra(12_288, 14_143, 14_143, 32, Some(&live_extra)),
            vec![13_472, 13_632, 14_112, 14_143],
            "unit [12288..14143) must split at 13472, 13632, junction 14112, and unit end 14143"
        );
    }

    /// WS2: Multiple custom extra capture boundaries inside a single `Measured` unit split cleanly
    /// across both fast (`budget_ms = None`) and resumable (`budget_ms = Some(0.0)`) paths,
    /// capturing every extra boundary as `StateClass::Ordinary` with `is_head = true` and complete
    /// `PackedDraftWindow`. Also verifies that when `aligned == junction`, `is_extra_head` wins so
    /// the captured anchor preserves `is_head = true` and `keep_prev_checkpoint = true`.
    #[test]
    fn extra_capture_boundaries_split_measured_unit_and_prefer_extra_head_on_junction_tie() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::hybrid_scheduler::ScheduledPrefillPass;

        struct CheckpointIntervalGuard(Option<u32>);
        impl CheckpointIntervalGuard {
            fn set(interval: u32) -> Self {
                let prev = mlx_core::models::inkling2::state_disk::CHECKPOINT_INTERVAL_OVERRIDE
                    .with(|cell| cell.replace(Some(interval)));
                Self(prev)
            }
        }
        impl Drop for CheckpointIntervalGuard {
            fn drop(&mut self) {
                mlx_core::models::inkling2::state_disk::CHECKPOINT_INTERVAL_OVERRIDE
                    .with(|cell| cell.set(self.0));
            }
        }

        let gen_stream = Stream::generation();
        let prompt: Vec<u32> = (0u32..192u32).map(|i| 10 + (i % 80)).collect();

        let drive_unit = |inner: &mut Inkling2Inner,
                          seq_id: SeqId,
                          start: usize,
                          end: usize,
                          salt: u64,
                          budget_ms: Option<f64>|
         -> Result<Option<MxArray>> {
            for _ in 0..256 {
                match inner.run_paged_prefill_pass(
                    seq_id, &prompt, start, end, salt, true, gen_stream, budget_ms,
                )? {
                    ScheduledPrefillPass::Paused => {}
                    ScheduledPrefillPass::Done(logits) => return Ok(logits),
                }
            }
            panic!("prefill pass did not terminate");
        };

        let build_ready_inner = || {
            let mut inner =
                crate::support::build_synthetic_dflash2_inner_with_window(512, None, 64, 2);
            inner
                .enable_paged(Inkling2PagedConfig {
                    kv_format: mlx_core::models::inkling2::kv_cache::default_inkling2_kv_format(),
                    block_size: 32,
                    max_model_len: 512,
                    max_chunk: 256,
                    max_concurrent_sequences: 2,
                    gpu_memory_mb: None,
                })
                .expect("enable_paged");
            inner
        };

        // Case A: Multiple custom breakpoints (`64`, `96`) + distinct junction (`160`) inside one
        // `Measured` unit `[32..192)`, verified on both fast (`None`) and resumable (`Some(0.0)`).
        for (case_idx, budget_ms) in [None, Some(0.0)].into_iter().enumerate() {
            let mut inner = build_ready_inner();
            let seq_id = 1u32;
            let salt = 0xE200u64 + case_idx as u64;

            inner.set_seq_prefix_breakpoints_inner(seq_id, 192, &[65, 100]);
            inner
                .prepare_prefix_sync(seq_id, &prompt, true, salt)
                .expect("prepare cold prefix");
            assert!(
                drive_unit(&mut inner, seq_id, 0, 32, salt, None)
                    .expect("seed [0..32)")
                    .is_none()
            );
            assert!(
                drive_unit(&mut inner, seq_id, 32, 192, salt, budget_ms)
                    .expect("unit [32..192)")
                    .is_some()
            );

            let rt = inner.paged.as_ref().expect("paged");
            let mut published: Vec<(usize, bool, bool, bool)> = rt
                .state_store
                .store
                .entries()
                .map(|e| {
                    (
                        e.depth(),
                        e.checkpoint(),
                        rt.state_store.is_prompt_head(e.id()),
                        e.ram()
                            .and_then(|r| r.draft_window.as_ref())
                            .is_some_and(|w| w.is_complete_for(e.depth() as u32)),
                    )
                })
                .collect();
            published.sort_unstable();
            assert_eq!(
                published,
                vec![
                    (64, false, true, true),
                    (96, false, true, true),
                    (160, false, false, true),
                ],
                "case {case_idx}: all extra heads (64, 96) and junction (160) must capture cleanly \
                 with is_head=true on extra heads and complete PackedDraftWindows"
            );
        }

        // Case B: `aligned == junction` (`160`) installed as an extra breakpoint alongside a prior
        // rolling checkpoint at `64`: `is_extra_head` must win over `is_junction`, preserving BOTH
        // `is_head = true` on `160` AND `keep_prev_checkpoint = true` so `64` survives!
        let _cp_guard = CheckpointIntervalGuard::set(64);
        let mut inner = build_ready_inner();
        let seq_id = 2u32;
        let salt = 0xE299u64;
        inner.set_seq_prefix_breakpoints_inner(seq_id, 192, &[165]); // floors to 160 == junction
        inner
            .prepare_prefix_sync(seq_id, &prompt, true, salt)
            .expect("prepare cold prefix");
        assert!(
            drive_unit(&mut inner, seq_id, 0, 64, salt, None)
                .expect("seed rolling checkpoint [0..64)")
                .is_none()
        );
        assert!(
            drive_unit(&mut inner, seq_id, 64, 192, salt, None)
                .expect("unit [64..192) hitting aligned==junction")
                .is_some()
        );
        let rt = inner.paged.as_ref().expect("paged");
        let mut published: Vec<(usize, bool, bool)> = rt
            .state_store
            .store
            .entries()
            .map(|e| {
                (
                    e.depth(),
                    e.checkpoint(),
                    rt.state_store.is_prompt_head(e.id()),
                )
            })
            .collect();
        published.sort_unstable();
        assert_eq!(
            published,
            vec![(128, true, false), (160, false, true)],
            "aligned == junction must publish Ordinary with is_head = true and keep_prev_checkpoint = true"
        );
    }

    #[test]
    fn fallback_prompt_junction_marks_is_head_only_for_long_root_prompts_without_prior_head() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        let mut inner = crate::support::build_synthetic_dflash2_inner(8192, None);
        let conv = Inkling2ShortConvState::new(
            inner.config.num_layer_visits(),
            inner.config.sconv_kernel_size,
            inner.config.num_key_value_heads * inner.config.head_dim,
            inner.config.hidden_size,
            DType::BFloat16,
        )
        .expect("conv");

        let short_prompt: Vec<u32> = (0u32..192u32).map(|i| 10 + (i % 70)).collect();
        let long_prompt: Vec<u32> = (0u32..2080u32).map(|i| 10 + (i % 70)).collect();
        let mut cont_prompt = long_prompt.clone();
        cont_prompt.extend((0u32..64u32).map(|i| 30 + (i % 50)));

        let record_chunked =
            |coord: &mut Inkling2KVCacheCoordinator, seq_id: u32, tokens: &[u32]| {
                for chunk in tokens.chunks(32) {
                    coord.record_tokens_all(seq_id, chunk)?;
                    let _ = coord.prune_sliding_all(seq_id)?;
                }
                Ok::<(), String>(())
            };

        // 1. Short prompt (< 2048 tokens) without explicit breakpoints stays non-head.
        {
            let rt = inner.paged.as_mut().expect("paged");
            rt.coordinator.reset_scheduled_request(1).expect("reset 1");
            record_chunked(&mut rt.coordinator, 1, &short_prompt[..160]).expect("record 1");
        }
        inner
            .maybe_capture_rolling_checkpoint_with_conv(1, &short_prompt, 160, &conv, 0xF101)
            .expect("capture short junction");
        {
            let rt = inner.paged.as_mut().expect("paged");
            let _ = rt.coordinator.release_request_all(1);
        }

        // 2. Long single-turn prompt (>= 2048 tokens) without explicit breakpoints promotes
        //    its prompt junction (2048) to `is_head = true`.
        {
            let rt = inner.paged.as_mut().expect("paged");
            rt.coordinator.reset_scheduled_request(2).expect("reset 2");
            record_chunked(&mut rt.coordinator, 2, &long_prompt[..2048]).expect("record 2");
        }
        inner
            .maybe_capture_rolling_checkpoint_with_conv(2, &long_prompt, 2048, &conv, 0xF102)
            .expect("capture long root junction");
        {
            let rt = inner.paged.as_mut().expect("paged");
            let _ = rt.coordinator.release_request_all(2);
        }

        // 3. Multi-turn continuation extending the same lineage ALSO promotes its deeper
        //    prompt junction (2112) to `is_head = true` so subsequent turn-end capture
        //    (containing `<thinking>` tokens) does not supersede and drop `2112` as
        //    `Unneeded` in WriteBehind or Priority 2b RAM trimming.
        {
            let rt = inner.paged.as_mut().expect("paged");
            rt.coordinator.reset_scheduled_request(3).expect("reset 3");
            record_chunked(&mut rt.coordinator, 3, &cont_prompt[..2112]).expect("record 3");
        }
        inner
            .maybe_capture_rolling_checkpoint_with_conv(3, &cont_prompt, 2112, &conv, 0xF102)
            .expect("capture continuation junction");

        {
            let rt = inner.paged.as_ref().expect("paged");
            let mut entries: Vec<(usize, bool, bool)> = rt
                .state_store
                .store
                .entries()
                .map(|e| {
                    (
                        e.depth(),
                        e.checkpoint(),
                        rt.state_store.is_prompt_head(e.id()),
                    )
                })
                .collect();
            entries.sort_unstable();
            assert_eq!(
                entries,
                vec![
                    (160, false, false),
                    (2048, false, true),
                    (2112, false, true),
                ],
                "both root (2048) and continuation (2112) long prompt junctions without breakpoints must receive fallback is_head=true"
            );
        }

        // 3b. Capturing a deeper turn-end state (2240, extending `cont_prompt` with
        //     `<thinking>` tokens) supersedes `2112`, yet `2112` remains protected as a
        //     prompt head and survives `ram_cap = 3` trimming (evicting non-head `160`
        //     instead of dropping `2112` as superseded).
        {
            let mut cont_turn_end = cont_prompt.clone();
            cont_turn_end.extend((0u32..96u32).map(|i| 45 + (i % 40)));
            assert_eq!(cont_turn_end.len(), 2240);
            let rt = inner.paged.as_mut().expect("paged");
            rt.state_store.ram_cap = 3;
            rt.coordinator
                .reset_scheduled_request(3)
                .expect("reset 3 turn-end");
            record_chunked(&mut rt.coordinator, 3, &cont_turn_end).expect("record 3 turn-end");
            let turn_end_id = rt
                .state_store
                .capture_boundary_with_window_and_options_and_extra_keys(
                    &mut rt.coordinator,
                    &conv,
                    3,
                    &cont_turn_end,
                    2240,
                    &[],
                    0xF102,
                    StateClass::Ordinary,
                    None,
                    None,
                    CaptureOptions {
                        keep_prev_checkpoint: true,
                        enqueue_write_behind: true,
                        is_head: false,
                        allow_staging_wait: false,
                        now: 1.0,
                    },
                )
                .expect("capture turn-end")
                .expect("turn-end entry id");
            assert!(
                !rt.state_store.is_prompt_head(turn_end_id),
                "turn-end state itself must stay non-head"
            );
            let mut entries: Vec<(usize, bool, bool)> = rt
                .state_store
                .store
                .entries()
                .map(|e| {
                    (
                        e.depth(),
                        rt.state_store.store.superseded(e.id()),
                        rt.state_store.is_prompt_head(e.id()),
                    )
                })
                .collect();
            entries.sort_unstable();
            assert_eq!(
                entries,
                vec![(2048, true, true), (2112, true, true), (2240, false, false),],
                "continuation prompt junction (2112) must remain a protected prompt head even when superseded by turn-end (2240)"
            );
        }

        // 4. Long prompt WITH an explicit breakpoint strictly below junction (1024 < 2048)
        //    keeps the explicit breakpoint as head and leaves junction (2048) non-head.
        let mut inner_bp = crate::support::build_synthetic_dflash2_inner(2304, None);
        inner_bp.set_seq_prefix_breakpoints_inner(4, 2080, &[1024]);
        {
            let rt = inner_bp.paged.as_mut().expect("paged");
            rt.coordinator.reset_scheduled_request(4).expect("reset 4");
            record_chunked(&mut rt.coordinator, 4, &long_prompt[..1024]).expect("record 4a");
        }
        inner_bp
            .maybe_capture_rolling_checkpoint_with_conv(4, &long_prompt, 1024, &conv, 0xF103)
            .expect("capture explicit breakpoint");
        {
            let rt = inner_bp.paged.as_mut().expect("paged");
            record_chunked(&mut rt.coordinator, 4, &long_prompt[1024..2048]).expect("record 4b");
        }
        inner_bp
            .maybe_capture_rolling_checkpoint_with_conv(4, &long_prompt, 2048, &conv, 0xF103)
            .expect("capture junction below explicit breakpoint");
        {
            let rt = inner_bp.paged.as_ref().expect("paged");
            let mut entries: Vec<(usize, bool, bool)> = rt
                .state_store
                .store
                .entries()
                .map(|e| {
                    (
                        e.depth(),
                        e.checkpoint(),
                        rt.state_store.is_prompt_head(e.id()),
                    )
                })
                .collect();
            entries.sort_unstable();
            assert_eq!(
                entries,
                vec![(1024, false, true), (2048, false, false)],
                "explicit breakpoint below junction must suppress fallback is_head on junction"
            );
        }
    }

    /// C2: Exclusive AR (`PagedBackend::paged_prefill`) splits single-chunk prefills at installed
    /// structural prefix breakpoints, publishes `StateClass::Ordinary` prompt heads (`is_head = true`)
    /// with complete `PackedDraftWindow`s, cleans up per-seq boundaries on finalize and abort, and
    /// lets a later diverged prompt restore that anchor with exact greedy parity.
    #[test]
    fn exclusive_ar_paged_prefill_honors_structural_prefix_anchors_and_matches_greedy_parity() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::backend::{ChatBackend, PagedBackend};

        let gen_stream = Stream::generation();
        let salt = 0xC201_u64;
        let prompt_a: Vec<u32> = (0u32..192u32).map(|i| 10 + (i % 80)).collect();
        // Diverged prompt shares [0..96) with prompt_a and diverges at token 96 (length 160).
        let mut prompt_b: Vec<u32> = prompt_a[..96].to_vec();
        prompt_b.extend((0u32..64u32).map(|i| 25 + ((i * 7) % 80)));

        let greedy_argmax = |logits: &MxArray| -> u32 {
            let flat = if logits.ndim().unwrap() == 1 {
                logits.clone()
            } else {
                logits.squeeze(Some(&[0])).unwrap()
            };
            let idx = flat.argmax(0, Some(false)).unwrap();
            idx.eval();
            idx.item_at_int32(0).unwrap() as u32
        };

        let run_ar_greedy = |inner: &mut Inkling2Inner,
                             prompt: &[u32],
                             reuse_cache: bool,
                             breakpoints: &[u32]|
         -> (usize, Vec<u32>) {
            inner.set_pending_prefix_breakpoints(prompt.len() as u32, breakpoints);
            let prefix = inner
                .prime_prefix_state(prompt, reuse_cache, 32, &[], salt)
                .expect("prime_prefix_state");
            let suffix = &prompt[prefix.effective_cached_prefix_len..];
            let first_logits = inner
                .paged_prefill(suffix, &prefix, gen_stream)
                .expect("exclusive paged_prefill");
            let seq_id = inner.paged.as_ref().unwrap().active_seq;
            let mut generated = Vec::with_capacity(5);
            let mut tok = greedy_argmax(&first_logits);
            generated.push(tok);
            for _ in 0..4 {
                let logits = inner
                    .paged_decode_step(seq_id, tok)
                    .expect("paged_decode_step");
                tok = greedy_argmax(&logits);
                generated.push(tok);
            }
            inner.finalize_paged_turn(reuse_cache, salt);
            (prefix.effective_cached_prefix_len, generated)
        };

        let mut inner = crate::support::build_synthetic_dflash2_inner_with_window(512, None, 64, 2);
        inner
            .enable_paged(Inkling2PagedConfig {
                kv_format: default_inkling2_kv_format(),
                block_size: 32,
                max_model_len: 512,
                max_chunk: 256,
                max_concurrent_sequences: 2,
                gpu_memory_mb: None,
            })
            .expect("enable_paged");

        // 1. Cold greedy baseline for diverged prompt_b (reuse_cache = false).
        let (baseline_cached, baseline_tokens) = run_ar_greedy(&mut inner, &prompt_b, false, &[]);
        assert_eq!(baseline_cached, 0);

        // 2. Exclusive AR turn on prompt_a with structural breakpoints [65, 100] -> [64, 96].
        let (cached_a, _) = run_ar_greedy(&mut inner, &prompt_a, true, &[65, 100]);
        assert_eq!(cached_a, 0);
        {
            let rt = inner.paged.as_ref().expect("paged");
            assert!(
                rt.seq_extra_capture_boundaries.is_empty(),
                "finalize_paged_turn must clear seq_extra_capture_boundaries"
            );
            let mut published: Vec<(usize, bool, bool, bool)> = rt
                .state_store
                .store
                .entries()
                .map(|e| {
                    (
                        e.depth(),
                        e.checkpoint(),
                        rt.state_store.is_prompt_head(e.id()),
                        e.ram()
                            .and_then(|r| r.draft_window.as_ref())
                            .is_some_and(|w| w.is_complete_for(e.depth() as u32)),
                    )
                })
                .collect();
            published.sort_unstable();
            assert!(
                published.contains(&(64, false, true, true)),
                "exclusive AR must publish Ordinary+head anchor at 64 with complete draft window; got {published:?}"
            );
            assert!(
                published.contains(&(96, false, true, true)),
                "exclusive AR must publish Ordinary+head anchor at 96 with complete draft window; got {published:?}"
            );
            assert!(
                published.contains(&(160, false, false, true)),
                "exclusive AR must also publish Ordinary junction anchor at 160; got {published:?}"
            );
        }

        // 3. Switch to a fresh seq so prompt_b restores from StateStore (not live continuation)
        //    and verify cached == 96 + bit-exact greedy parity with cold baseline!
        inner.paged.as_mut().unwrap().active_seq = 2;
        let (hit_cached, hit_tokens) = run_ar_greedy(&mut inner, &prompt_b, true, &[]);
        assert_eq!(
            hit_cached, 96,
            "diverged prompt_b must restore structural anchor 96 published by exclusive AR"
        );
        assert_eq!(
            hit_tokens, baseline_tokens,
            "restored exclusive AR structural anchor must produce exact greedy parity"
        );
        assert!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .seq_extra_capture_boundaries
                .is_empty()
        );

        // 4. Verify abort_paged_turn cleans up installed pending breakpoints.
        inner.set_pending_prefix_breakpoints(192, &[65]);
        assert!(
            !inner
                .paged
                .as_ref()
                .unwrap()
                .seq_extra_capture_boundaries
                .is_empty()
        );
        inner.abort_paged_turn();
        assert!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .seq_extra_capture_boundaries
                .is_empty(),
            "abort_paged_turn must clear seq_extra_capture_boundaries"
        );
    }

    /// C2: Exclusive DSpark (`PagedDsparkBackend::paged_prefill_with_draft_state`) splits
    /// single-chunk prefills at installed structural prefix breakpoints, feeds all tapped chunks
    /// sequentially to `Inkling2DsparkContext`, publishes `StateClass::Ordinary` prompt heads
    /// (`is_head = true`), and enables a subsequent diverged turn to restore the anchor with exact
    /// greedy parity.
    #[test]
    fn exclusive_dspark_paged_prefill_honors_structural_prefix_anchors() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::backend::{ChatBackend, PagedBackend};
        use mlx_core::engine::dspark_turn::PagedDsparkBackend;
        use mlx_core::models::inkling2::dspark::{
            Inkling2DsparkDraftConfig, Inkling2DsparkModel, Inkling2MarkovHead,
        };
        use mlx_core::nn::RoPE;

        let mut inner = crate::support::build_synthetic_dflash2_inner_with_window(512, None, 64, 2);
        inner.dflash2 = None;
        let hidden = inner.config.hidden_size;
        let vocab = inner.config.vocab_size;
        let rank = 8usize;
        inner.dspark = Some(Inkling2DsparkModel {
            config: Inkling2DsparkDraftConfig {
                hidden_size: hidden,
                intermediate_size: hidden * 2,
                num_hidden_layers: 0,
                num_attention_heads: inner.config.num_attention_heads,
                num_key_value_heads: inner.config.num_key_value_heads,
                head_dim: inner.config.head_dim,
                rope_theta: 10_000.0,
                rms_norm_eps: 1e-6,
                vocab_size: vocab,
                unpadded_vocab_size: vocab,
                block_size: 8,
                target_layer_ids: vec![0],
                markov_rank: rank,
                sliding_window: 64,
                sliding_window_pattern: Vec::new(),
                final_logit_softcapping: 30.0,
                max_position_embeddings: 512,
            },
            layers: Vec::new(),
            output_norm: MxArray::ones(&[hidden as i64], Some(DType::Float32)).unwrap(),
            mask_embd: MxArray::zeros(&[1, hidden as i64], Some(DType::BFloat16)).unwrap(),
            fuse_alpha: vec![vec![1.0]],
            markov_head: Inkling2MarkovHead {
                markov_rank: rank,
                dflare_norm: MxArray::ones(&[hidden as i64], Some(DType::Float32)).unwrap(),
                markov_w1: MxArray::zeros(&[vocab as i64, rank as i64], Some(DType::BFloat16))
                    .unwrap(),
                rnn_bias_f32: MxArray::zeros(&[1, (3 * rank) as i64], Some(DType::Float32))
                    .unwrap(),
                rnn_proj_rec_w_t: MxArray::zeros(
                    &[(2 * rank) as i64, (3 * rank) as i64],
                    Some(DType::BFloat16),
                )
                .unwrap(),
                rnn_proj_ctx_w_t: MxArray::zeros(
                    &[(2 * hidden) as i64, (3 * rank) as i64],
                    Some(DType::BFloat16),
                )
                .unwrap(),
                fold_weight_q8: None,
                fold_weight_t: None,
                fold_bias: MxArray::zeros(&[1, vocab as i64], Some(DType::BFloat16)).unwrap(),
                one_scalar: MxArray::scalar_float(1.0).unwrap(),
            },
            rope: RoPE::new(
                inner.config.head_dim as i32,
                Some(false),
                Some(10_000.0),
                Some(1.0),
            ),
        });
        inner
            .enable_paged(Inkling2PagedConfig {
                kv_format: default_inkling2_kv_format(),
                block_size: 32,
                max_model_len: 512,
                max_chunk: 256,
                max_concurrent_sequences: 2,
                gpu_memory_mb: None,
            })
            .expect("enable_paged");

        let gen_stream = Stream::generation();
        let salt = 0xC2D5_u64;
        let prompt_a: Vec<u32> = (0u32..192u32).map(|i| 12 + (i % 75)).collect();
        let mut prompt_b: Vec<u32> = prompt_a[..96].to_vec();
        prompt_b.extend((0u32..64u32).map(|i| 30 + ((i * 5) % 75)));

        let greedy_argmax = |logits: &MxArray| -> u32 {
            let idx = logits.argmax(0, Some(false)).unwrap();
            idx.eval();
            idx.item_at_int32(0).unwrap() as u32
        };

        // Cold greedy baseline for prompt_b.
        let base_prefix = inner
            .prime_prefix_state(&prompt_b, false, 32, &[], salt)
            .expect("cold prime");
        let base_logits = inner
            .paged_prefill(&prompt_b, &base_prefix, gen_stream)
            .expect("cold prefill");
        let base_tok = greedy_argmax(&base_logits);
        inner.finalize_paged_turn(false, salt);

        // Exclusive DSpark prefill on prompt_a with structural breakpoints [65, 100] -> [64, 96].
        inner.set_pending_prefix_breakpoints(prompt_a.len() as u32, &[65, 100]);
        let dspark_prefix = inner
            .prime_dspark_prefix_state(&prompt_a, true, salt)
            .expect("prime_dspark_prefix_state");
        assert_eq!(dspark_prefix.effective_cached_prefix_len, 0);
        let suffix = &prompt_a[dspark_prefix.effective_cached_prefix_len..];
        let _logits = inner
            .paged_prefill_with_draft_state(suffix, &dspark_prefix, gen_stream)
            .expect("exclusive DSpark paged_prefill_with_draft_state");
        let seq_id = inner.paged.as_ref().unwrap().active_seq;
        assert_eq!(
            inner
                .dspark_turn_contexts
                .get(&seq_id)
                .expect("dspark ctx seeded")
                .committed_len(),
            prompt_a.len() as i32,
            "split sub-slices must feed all 192 tokens sequentially into Inkling2DsparkContext"
        );
        inner.finalize_paged_turn(true, salt);

        {
            let rt = inner.paged.as_ref().expect("paged");
            assert!(
                rt.seq_extra_capture_boundaries.is_empty(),
                "finalize_paged_turn must clear seq_extra_capture_boundaries"
            );
            let mut published: Vec<(usize, bool, bool)> = rt
                .state_store
                .store
                .entries()
                .map(|e| {
                    (
                        e.depth(),
                        e.checkpoint(),
                        rt.state_store.is_prompt_head(e.id()),
                    )
                })
                .collect();
            published.sort_unstable();
            assert!(
                published.contains(&(64, false, true)),
                "exclusive DSpark must publish Ordinary+head at 64; got {published:?}"
            );
            assert!(
                published.contains(&(96, false, true)),
                "exclusive DSpark must publish Ordinary+head at 96; got {published:?}"
            );
            assert!(
                published.contains(&(160, false, false)),
                "exclusive DSpark must publish Ordinary junction at 160; got {published:?}"
            );
        }

        // Diverged prompt_b on fresh seq_id hits structural anchor 96 published by exclusive DSpark
        // with exact greedy first-token parity!
        inner.paged.as_mut().unwrap().active_seq = 2;
        let hit_prefix = inner
            .prime_prefix_state(&prompt_b, true, 32, &[], salt)
            .expect("hit prime");
        assert_eq!(
            hit_prefix.effective_cached_prefix_len, 96,
            "diverged prompt_b must hit structural anchor 96 published by exclusive DSpark"
        );
        let hit_logits = inner
            .paged_prefill(&prompt_b[96..], &hit_prefix, gen_stream)
            .expect("hit prefill");
        assert_eq!(
            greedy_argmax(&hit_logits),
            base_tok,
            "restored exclusive DSpark structural anchor must match cold greedy argmax"
        );
        inner.finalize_paged_turn(true, salt);
    }

    /// Regression: contended resumable prefill (`budget_ms = Some(...)`) on Metal
    /// uses double-buffered 1-window overlap so `prev_barrier` is waited on at the
    /// next 4-visit checkpoint (bounding in-flight queuing to `budget_ms`), while
    /// uncontended prefill (`budget_ms = None`) never blocks mid-pass.
    #[cfg(target_os = "macos")]
    #[test]
    fn resumable_prefill_double_buffered_overlap_bounds_queuing_and_preserves_parity() {
        if !mlx_core::engine::persistence::compiled_forward_backend_available()
            || !mlx_core::accelerator::supports_async_overlap()
        {
            return;
        }
        use mlx_core::engine::hybrid_scheduler::ScheduledPrefillPass;

        let build_12_visit_inner = || {
            let mut inner = crate::support::build_synthetic_dflash2_inner(512, None);
            let mut extra1 = crate::support::build_synthetic_dflash2_inner(512, None);
            let mut extra2 = crate::support::build_synthetic_dflash2_inner(512, None);
            inner.layers.extend(std::mem::take(&mut extra1.layers));
            inner.layers.extend(std::mem::take(&mut extra2.layers));
            inner.config.num_hidden_layers = 12;
            inner.config.num_physical_layers = Some(12);
            inner.config.sliding_window_pattern = [true, false, true, false].repeat(3);
            inner.config.local_layer_ids = vec![0, 2, 4, 6, 8, 10];
            inner.dflash2 = None;
            inner
                .enable_paged(Inkling2PagedConfig {
                    kv_format: mlx_core::models::inkling2::kv_cache::default_inkling2_kv_format(),
                    block_size: 32,
                    max_model_len: 512,
                    max_chunk: 128,
                    max_concurrent_sequences: 2,
                    gpu_memory_mb: None,
                })
                .expect("enable_paged on 12-visit model");
            assert_eq!(inner.config.visits().len(), 12);
            inner
        };

        let gen_stream = Stream::generation();
        let prompt: Vec<u32> = (0u32..32u32).map(|i| 10 + (i % 80)).collect();

        // 1. Baseline (`budget_ms = None`): single pass logits.
        let baseline_logits = {
            let mut inner = build_12_visit_inner();
            inner
                .prepare_prefix_sync(1, &prompt, false, 0xF100)
                .unwrap();
            match inner
                .run_paged_prefill_pass(
                    1,
                    &prompt,
                    0,
                    prompt.len(),
                    0xF100,
                    false,
                    gen_stream,
                    None,
                )
                .unwrap()
            {
                ScheduledPrefillPass::Done(Some(logits)) => logits.to_float32().unwrap().to_vec(),
                _ => panic!("expected Done(Some) for unbounded prefill"),
            }
        };

        // 2. Contended pass (`budget_ms = Some(10_000.0)`): checkpoint 1 (visit 4) submits
        //    [0..3] async, checkpoint 2 (visit 8) MUST wait on `prev_barrier` via
        //    `"inkling2_prefill_pass_prev_barrier"`, proving at most 1 window is queued!
        {
            let mut inner = build_12_visit_inner();
            inner
                .prepare_prefix_sync(1, &prompt, false, 0xF101)
                .unwrap();
            let _fail = mlx_core::array::fail_native_call_at(
                "inkling2_prefill_pass_prev_barrier",
                "injected prev barrier wait",
            );
            let err = match inner.run_paged_prefill_pass(
                1,
                &prompt,
                0,
                prompt.len(),
                0xF101,
                false,
                gen_stream,
                Some(10_000.0),
            ) {
                Ok(_) => panic!("checkpoint 2 must wait on prev_barrier when budget_ms is Some"),
                Err(err) => err,
            };
            assert!(
                err.reason.contains("injected prev barrier wait"),
                "unexpected error: {}",
                err.reason
            );
            // Rollback must restore frontier cleanly after mid-pass failure.
            let rt = inner.paged.as_ref().expect("paged");
            assert_eq!(rt.coordinator.request_token_count_all(1).unwrap(), 0);
        }

        // 3. Parity for `budget_ms = Some(10_000.0)` (1 pass) and `budget_ms = Some(0.0)`
        //    (3 passes: pauses at visit 4 and visit 8, finishes at visit 12).
        for (budget, expected_pauses) in [(Some(10_000.0), 0usize), (Some(0.0), 2usize)] {
            let mut inner = build_12_visit_inner();
            inner
                .prepare_prefix_sync(1, &prompt, false, 0xF102)
                .unwrap();
            let mut pauses = 0usize;
            let logits = loop {
                match inner
                    .run_paged_prefill_pass(
                        1,
                        &prompt,
                        0,
                        prompt.len(),
                        0xF102,
                        false,
                        gen_stream,
                        budget,
                    )
                    .unwrap()
                {
                    ScheduledPrefillPass::Paused => {
                        pauses += 1;
                        assert!(pauses <= 4, "too many pauses");
                    }
                    ScheduledPrefillPass::Done(Some(logits)) => {
                        break logits.to_float32().unwrap().to_vec();
                    }
                    ScheduledPrefillPass::Done(None) => panic!("expected logits at prompt end"),
                }
            };
            assert_eq!(pauses, expected_pauses, "budget={budget:?}");
            assert_eq!(logits.len(), baseline_logits.len());
            for (idx, (&got, &want)) in logits.iter().zip(&baseline_logits).enumerate() {
                assert!(
                    (got - want).abs() < 1e-3,
                    "budget={budget:?} logit[{idx}] mismatch: {got} vs {want}"
                );
            }
        }

        // 4. Uncontended resume (`budget_ms = None` after a `Some(0.0)` pause): must NOT wait
        //    mid-pass on `inkling2_prefill_pass_prev_barrier`.
        {
            let mut inner = build_12_visit_inner();
            inner
                .prepare_prefix_sync(1, &prompt, false, 0xF103)
                .unwrap();
            assert!(matches!(
                inner
                    .run_paged_prefill_pass(
                        1,
                        &prompt,
                        0,
                        prompt.len(),
                        0xF103,
                        false,
                        gen_stream,
                        Some(0.0),
                    )
                    .unwrap(),
                ScheduledPrefillPass::Paused
            ));
            let _fail = mlx_core::array::fail_native_call_at(
                "inkling2_prefill_pass_prev_barrier",
                "uncontended resume must not hit prev barrier",
            );
            assert!(matches!(
                inner
                    .run_paged_prefill_pass(
                        1,
                        &prompt,
                        0,
                        prompt.len(),
                        0xF103,
                        false,
                        gen_stream,
                        None,
                    )
                    .unwrap(),
                ScheduledPrefillPass::Done(Some(_))
            ));
        }
    }

    /// Regression: cache-enabled Bundled DSpark prefill (`paged_prefill_sequence_with_taps_and_prefix`)
    /// must NOT flush/clear the allocator pool at interior checkpoint or prompt-junction sub-splits
    /// (`abs_sub_end < abs_chunk_end`), while still flushing lazy draft state cleanly at full
    /// non-final outer chunk boundaries (`abs_sub_end == abs_chunk_end && !is_final_chunk`),
    /// matching the unsplit baseline logits.
    #[test]
    fn bundled_dspark_prefill_skips_clear_cache_at_interior_splits_and_matches_unsplit_logits() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::backend::{ChatBackend, PagedBackend};
        use mlx_core::engine::dspark_turn::PagedDsparkBackend;
        use mlx_core::models::inkling2::dspark::{
            Inkling2DsparkDraftConfig, Inkling2DsparkModel, Inkling2MarkovHead,
        };
        use mlx_core::nn::RoPE;

        let build_dspark_inner = |max_chunk: u32| {
            let mut inner =
                crate::support::build_synthetic_dflash2_inner_with_window(512, None, 64, 2);
            inner.dflash2 = None;
            let hidden = inner.config.hidden_size;
            let vocab = inner.config.vocab_size;
            let rank = 8usize;
            inner.dspark = Some(Inkling2DsparkModel {
                config: Inkling2DsparkDraftConfig {
                    hidden_size: hidden,
                    intermediate_size: hidden * 2,
                    num_hidden_layers: 0,
                    num_attention_heads: inner.config.num_attention_heads,
                    num_key_value_heads: inner.config.num_key_value_heads,
                    head_dim: inner.config.head_dim,
                    rope_theta: 10_000.0,
                    rms_norm_eps: 1e-6,
                    vocab_size: vocab,
                    unpadded_vocab_size: vocab,
                    block_size: 8,
                    target_layer_ids: vec![0],
                    markov_rank: rank,
                    sliding_window: 64,
                    sliding_window_pattern: Vec::new(),
                    final_logit_softcapping: 30.0,
                    max_position_embeddings: 512,
                },
                layers: Vec::new(),
                output_norm: MxArray::ones(&[hidden as i64], Some(DType::Float32)).unwrap(),
                mask_embd: MxArray::zeros(&[1, hidden as i64], Some(DType::BFloat16)).unwrap(),
                fuse_alpha: vec![vec![1.0]],
                markov_head: Inkling2MarkovHead {
                    markov_rank: rank,
                    dflare_norm: MxArray::ones(&[hidden as i64], Some(DType::Float32)).unwrap(),
                    markov_w1: MxArray::zeros(&[vocab as i64, rank as i64], Some(DType::BFloat16))
                        .unwrap(),
                    rnn_bias_f32: MxArray::zeros(&[1, (3 * rank) as i64], Some(DType::Float32))
                        .unwrap(),
                    rnn_proj_rec_w_t: MxArray::zeros(
                        &[(2 * rank) as i64, (3 * rank) as i64],
                        Some(DType::BFloat16),
                    )
                    .unwrap(),
                    rnn_proj_ctx_w_t: MxArray::zeros(
                        &[(2 * hidden) as i64, (3 * rank) as i64],
                        Some(DType::BFloat16),
                    )
                    .unwrap(),
                    fold_weight_q8: None,
                    fold_weight_t: None,
                    fold_bias: MxArray::zeros(&[1, vocab as i64], Some(DType::BFloat16)).unwrap(),
                    one_scalar: MxArray::scalar_float(1.0).unwrap(),
                },
                rope: RoPE::new(
                    inner.config.head_dim as i32,
                    Some(false),
                    Some(10_000.0),
                    Some(1.0),
                ),
            });
            inner
                .enable_paged(Inkling2PagedConfig {
                    kv_format: mlx_core::models::inkling2::kv_cache::default_inkling2_kv_format(),
                    block_size: 32,
                    max_model_len: 512,
                    max_chunk,
                    max_concurrent_sequences: 2,
                    gpu_memory_mb: None,
                })
                .expect("enable_paged");
            inner
        };

        let gen_stream = Stream::generation();
        // Prompt length 133 with bs=32 and max_chunk=256 splits at interior breakpoint 64 and
        // prompt junction 128 followed by a 5-token tail [128..133) inside a single outer chunk.
        let prompt: Vec<u32> = (0u32..133u32).map(|i| 10 + ((i * 7) % 70)).collect();

        // 1. Unsplit cold baseline (`reuse_cache = false`, single [0..133) chunk).
        let (baseline_logits, baseline_argmax) = {
            let mut inner = build_dspark_inner(256);
            let prefix = inner
                .prime_dspark_prefix_state(&prompt, false, 0xD501)
                .expect("cold prime");
            let logits = inner
                .paged_prefill_with_draft_state(&prompt, &prefix, gen_stream)
                .expect("cold prefill");
            let vals = logits.to_float32().unwrap().to_vec();
            let am = logits.argmax(0, Some(false)).unwrap();
            am.eval();
            let tok = am.item_at_int32(0).unwrap() as u32;
            inner.finalize_paged_turn(false, 0xD501);
            (vals, tok)
        };

        // 2. Cache-enabled single-outer-chunk prefill with interior splits [0..64), [64..128), [128..133):
        //    must NOT hit `inkling2_prefill_chunk` flush/clear_cache barrier, must leave `dspark_ctx`
        //    lazy before `y.eval()`, and must match both the unsplit baseline (within BF16 GEMM
        //    chunk-tiling tolerance) and the multi-outer-chunk run bit-for-bit.
        let (interior_logits, interior_f_rnn) = {
            let mut inner = build_dspark_inner(256);
            inner.set_pending_prefix_breakpoints(prompt.len() as u32, &[65]);
            let prefix = inner
                .prime_dspark_prefix_state(&prompt, true, 0xD502)
                .expect("cached prime");
            let _no_interior_flush = mlx_core::array::fail_native_call_at(
                "inkling2_prefill_chunk",
                "interior checkpoint/junction split must not flush or clear_cache mid-chunk",
            );
            let logits = inner
                .paged_prefill_with_draft_state(&prompt, &prefix, gen_stream)
                .expect("cached interior-split prefill must not hit outer-chunk flush");
            drop(_no_interior_flush);

            let seq_id = inner.paged.as_ref().unwrap().active_seq;
            let ctx = inner
                .dspark_turn_contexts
                .get(&seq_id)
                .expect("dspark ctx stored");
            assert_eq!(ctx.committed_len(), prompt.len() as i32);
            let mut ctx_arrays = Vec::new();
            ctx.collect_arrays(&mut ctx_arrays);
            assert!(
                ctx_arrays.iter().any(|a| !a.is_available()),
                "interior splits must leave Bundled DSpark draft context lazy before y.eval()"
            );

            let am = logits.argmax(0, Some(false)).unwrap();
            am.eval();
            assert_eq!(
                am.item_at_int32(0).unwrap() as u32,
                baseline_argmax,
                "interior-split cached prefill argmax must match unsplit baseline"
            );
            let got = logits.to_float32().unwrap().to_vec();
            assert_eq!(got.len(), baseline_logits.len());
            for (idx, (&a, &b)) in got.iter().zip(&baseline_logits).enumerate() {
                assert!(
                    (a - b).abs() < 5e-2,
                    "interior-split logit[{idx}] mismatch vs unsplit: {a} vs {b}"
                );
            }
            ctx.eval_state().expect("eval interior dspark ctx");
            let mut eval_arrays = Vec::new();
            ctx.collect_arrays(&mut eval_arrays);
            let f_rnn_vals: Vec<u32> = eval_arrays
                .iter()
                .flat_map(|arr| {
                    arr.astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                })
                .collect();
            inner.finalize_paged_turn(true, 0xD502);
            (got, f_rnn_vals)
        };

        // 3. Multi-outer-chunk prefill (`max_chunk = 64` -> outer chunks [0..64), [64..128), [128..133)):
        //    outer chunk boundary `64` MUST flush unevaluated draft state before `clear_cache()`,
        //    and the full run produces bit-identical logits and draft state to the interior-split run.
        {
            let mut inner = build_dspark_inner(64);
            let prefix = inner
                .prime_dspark_prefix_state(&prompt, true, 0xD503)
                .expect("multi-chunk prime");
            let _expect_outer_flush = mlx_core::array::fail_native_call_at(
                "inkling2_prefill_chunk",
                "injected outer-chunk flush",
            );
            let err = match inner.paged_prefill_with_draft_state(&prompt, &prefix, gen_stream) {
                Ok(_) => panic!("non-final outer chunk boundary must flush lazy draft state"),
                Err(err) => err,
            };
            assert!(
                err.reason.contains("injected outer-chunk flush"),
                "unexpected error: {}",
                err.reason
            );
            drop(_expect_outer_flush);
            inner.abort_paged_turn();
        }
        {
            let mut inner = build_dspark_inner(64);
            let prefix = inner
                .prime_dspark_prefix_state(&prompt, true, 0xD504)
                .expect("multi-chunk prime");
            let logits = inner
                .paged_prefill_with_draft_state(&prompt, &prefix, gen_stream)
                .expect("multi-chunk cached prefill");
            let seq_id = inner.paged.as_ref().unwrap().active_seq;
            let ctx = inner
                .dspark_turn_contexts
                .get(&seq_id)
                .expect("dspark ctx stored");
            assert_eq!(ctx.committed_len(), prompt.len() as i32);
            let am = logits.argmax(0, Some(false)).unwrap();
            am.eval();
            assert_eq!(
                am.item_at_int32(0).unwrap() as u32,
                baseline_argmax,
                "multi-chunk cached prefill argmax must match unsplit baseline"
            );
            let got = logits.to_float32().unwrap().to_vec();
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                interior_logits
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "interior-split (no mid-chunk clear_cache) logits must be bit-identical to flushed outer-chunk prefill"
            );
            ctx.eval_state().expect("eval multi-chunk dspark ctx");
            let mut eval_arrays = Vec::new();
            ctx.collect_arrays(&mut eval_arrays);
            let f_rnn_vals: Vec<u32> = eval_arrays
                .iter()
                .flat_map(|arr| {
                    arr.astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                })
                .collect();
            assert_eq!(
                f_rnn_vals, interior_f_rnn,
                "interior-split Bundled DSpark draft context must be bit-identical to flushed outer-chunk prefill"
            );
            inner.finalize_paged_turn(true, 0xD504);
        }
    }
}

mod flat_prefix_cache_tests {
    use super::*;
    use mlx_core::disk_tier::DiskTierOptions;
    use mlx_core::models::inkling2::cuda_kv::Inkling2CudaKvFormat;
    use mlx_core::models::inkling2::dspark::Inkling2DsparkContext;
    use mlx_core::models::inkling2::model::{default_decode_share, next_inkling2_model_id};
    use mlx_core::models::inkling2::scheduled_dspark::Inkling2ScheduledDsparkStates;
    use mlx_core::models::quantized_linear::LinearProj;
    use mlx_core::models::qwen3_5::config::Qwen3_5Config;
    use mlx_core::models::qwen3_5::dflash2::{
        DFLASH2_DRAFT_PROPOSALS, DFlash2ContextCache, tiny_dflash2_model_with_block,
    };
    use mlx_core::nn::{Embedding, Linear};
    use mlx_core::transformer::Activations;

    fn build_flat_test_inner() -> Inkling2Inner {
        let hidden = 16usize;
        let vocab = 32usize;
        let cfg_raw = serde_json::json!({
            "model_type": "inkling2",
            "hidden_size": hidden,
            "num_hidden_layers": 1,
            "num_physical_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "vocab_size": vocab,
            "sliding_window": 16,
            "n_layers_per_attn_res_block": 1
        })
        .to_string();
        let config = Inkling2Config::from_json_str(&cfg_raw, true).expect("minimal Inkling2Config");

        let emb_w =
            MxArray::zeros(&[vocab as i64, hidden as i64], Some(DType::BFloat16)).expect("emb_w");
        let embed_tokens = Embedding::from_weight(&emb_w).expect("embed_tokens");
        let embed_norm = MxArray::ones(&[hidden as i64], Some(DType::Float32)).expect("embed_norm");
        let output_res_query =
            MxArray::zeros(&[1, hidden as i64], Some(DType::Float32)).expect("out_res_q");
        let output_res_query_t = output_res_query.transpose(None).expect("out_res_q_t");
        let output_norm =
            MxArray::ones(&[hidden as i64], Some(DType::Float32)).expect("output_norm");
        let lm_head = LinearProj::Standard(Linear::from_weights(&emb_w, None).expect("lm_head"));

        let draft_target = Qwen3_5Config {
            rope_scaling: None,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            vocab_size: vocab as i32,
            hidden_size: 256,
            num_layers: 4,
            num_heads: 2,
            num_kv_heads: 1,
            intermediate_size: 512,
            rms_norm_eps: 1e-6,
            head_dim: 128,
            tie_word_embeddings: false,
            attention_bias: false,
            max_position_embeddings: 64,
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
        let draft = tiny_dflash2_model_with_block(&draft_target, DFLASH2_DRAFT_PROPOSALS)
            .expect("tiny DFlash2 draft");

        Inkling2Inner {
            config,
            embed_tokens,
            embed_norm,
            layers: Vec::new(),
            output_res_query,
            output_res_query_t,
            output_norm,
            lm_head,
            lm_head_bf16_unpadded: None,
            vision_encoder: None,
            tokenizer: None,
            dspark: None,
            dflash2: Some(draft),
            dflash2_identity: None,
            dspark_turn_contexts: HashMap::new(),
            cuda_dflash2_ctx: None,
            cuda_verify_budget: mlx_core::models::qwen3_5::verify_tree::VerifyBudget::new(),
            cuda_lookup_acceptance: mlx_core::models::qwen3_5::verify_tree::LookupAcceptance::new(),
            cuda_dspark_ctx: None,
            scheduled_dspark: Inkling2ScheduledDsparkStates::default(),
            paged: None,
            flat_cache: None,
            cuda_cache: None,
            cuda_kv_format: Inkling2CudaKvFormat::Bf16,
            cached_token_history: Vec::new(),
            cached_image_key: None,
            turn_cancel: None,
            model_id: next_inkling2_model_id(),
            memory_plan: None,
            memory_registration: None,
            wired: None,
            cache_recency: Arc::new(CacheRecency::new()),
            decode_share: default_decode_share(),
            max_context: None,
            activations: Activations::Auto,
            disk_options: DiskTierOptions::default(),
            prefill_runs: HashMap::new(),
        }
    }

    #[test]
    fn flat_verify_cache_prefix_requires_no_image_key_and_matching_pos_offset() {
        let mut inner = build_flat_test_inner();
        inner.cached_token_history = vec![1, 2, 3];
        let extended = [1u32, 2, 3, 4];

        // No cache installed -> miss.
        assert_eq!(inner.verify_cache_prefix(&extended, true), 0);

        // `flat_cache` with matching `pos_offset` -> hit; desynced `pos_offset` -> miss.
        let mut flat = inner.new_cache().expect("flat_cache");
        flat.pos_offset = 3;
        inner.flat_cache = Some(flat);
        assert_eq!(inner.verify_cache_prefix(&extended, true), 3);
        assert_eq!(inner.verify_cache_prefix(&extended, false), 0);
        assert_eq!(inner.verify_cache_prefix(&[1, 2, 3], true), 0);

        inner.cached_image_key = Some(0xCAFE);
        assert_eq!(
            inner.verify_cache_prefix(&extended, true),
            0,
            "cached_image_key must force a prefix miss on flat lane"
        );
        inner.cached_image_key = None;

        inner.flat_cache.as_mut().unwrap().pos_offset = 2;
        assert_eq!(
            inner.verify_cache_prefix(&extended, true),
            0,
            "desynced flat_cache.pos_offset must force a prefix miss"
        );

        // `cuda_cache` with matching `pos_offset` -> hit; desynced or image key -> miss.
        inner.flat_cache = None;
        let mut cuda = inner.new_cuda_cache().expect("cuda_cache");
        cuda.commit_linear(3);
        inner.cuda_cache = Some(cuda);
        assert_eq!(inner.verify_cache_prefix(&extended, true), 3);

        inner.cached_image_key = Some(0xBEEF);
        assert_eq!(inner.verify_cache_prefix(&extended, true), 0);
        inner.cached_image_key = None;

        inner.cuda_cache.as_mut().unwrap().commit_linear(1);
        assert_eq!(
            inner.verify_cache_prefix(&extended, true),
            0,
            "desynced cuda_cache.pos_offset must force a prefix miss"
        );
    }

    #[test]
    fn flat_save_cache_state_clears_stale_draft_contexts_and_non_delta_image_key() {
        let mut inner = build_flat_test_inner();
        let dflash2_cfg = inner.dflash2.as_ref().expect("dflash2").config.clone();

        let seed_stale = |inner: &mut Inkling2Inner| {
            let mut ctx = DFlash2ContextCache::new(&dflash2_cfg);
            ctx.record_only(&[10, 11, 12]).expect("record_only");
            inner.cuda_dflash2_ctx = Some(ctx);
            let mut dspark_ctx = Inkling2DsparkContext::new(1);
            dspark_ctx.committed_len = 3;
            inner.cuda_dspark_ctx = Some(dspark_ctx);
            inner.cached_image_key = Some(77);
            inner.cuda_cache = Some(inner.new_cuda_cache().expect("cuda_cache"));
        };

        // 1. Delta flat AR turn (`is_delta = true`, `finish_reason = "stop"`): clears stale draft
        //    contexts, drops trailing stop token, and preserves `cached_image_key`.
        seed_stale(&mut inner);
        inner.save_cache_state(SaveStateArgs {
            reuse_cache: true,
            is_delta: true,
            has_images: false,
            generated_tokens: &[4, 5],
            finish_reason: "stop",
            save_tokens: &[1, 2, 3],
            save_expanded_tokens: None,
            image_cache_key: 0,
        });
        assert_eq!(inner.cached_token_history, vec![1, 2, 3, 4]);
        assert!(
            inner
                .cuda_dflash2_ctx
                .as_ref()
                .is_some_and(|c| c.token_history().is_empty()),
            "stale cuda_dflash2_ctx must be reset after flat AR save"
        );
        assert!(inner.cuda_dspark_ctx.is_none());
        assert_eq!(inner.cached_image_key, Some(77));
        assert!(inner.cuda_cache.is_some());

        // 2. Fresh text-only flat AR turn (`is_delta = false`, `finish_reason = "length"`): clears
        //    stale draft contexts AND `cached_image_key`, and keeps all generated tokens on length.
        seed_stale(&mut inner);
        inner.save_cache_state(SaveStateArgs {
            reuse_cache: true,
            is_delta: false,
            has_images: false,
            generated_tokens: &[4, 5],
            finish_reason: "length",
            save_tokens: &[1, 2, 3],
            save_expanded_tokens: None,
            image_cache_key: 0,
        });
        assert_eq!(inner.cached_token_history, vec![1, 2, 3, 4, 5]);
        assert!(
            inner
                .cuda_dflash2_ctx
                .as_ref()
                .is_some_and(|c| c.token_history().is_empty())
        );
        assert!(inner.cuda_dspark_ctx.is_none());
        assert!(inner.cached_image_key.is_none());
        assert!(inner.cuda_cache.is_some());

        // 3. `reuse_cache = false`: clears history, caches, draft contexts, and image key.
        seed_stale(&mut inner);
        inner.flat_cache = Some(inner.new_cache().expect("flat_cache"));
        inner.save_cache_state(SaveStateArgs {
            reuse_cache: false,
            is_delta: true,
            has_images: false,
            generated_tokens: &[4],
            finish_reason: "stop",
            save_tokens: &[1, 2, 3],
            save_expanded_tokens: None,
            image_cache_key: 0,
        });
        assert!(inner.cached_token_history.is_empty());
        assert!(inner.cuda_cache.is_none());
        assert!(inner.flat_cache.is_none());
        assert!(inner.cached_image_key.is_none());
        assert!(inner.cuda_dspark_ctx.is_none());
        assert!(
            inner
                .cuda_dflash2_ctx
                .as_ref()
                .is_some_and(|c| c.token_history().is_empty())
        );
    }

    #[test]
    fn flat_multimodal_zero_thinking_budget_suppresses_open_token_on_first_sample() {
        use std::sync::atomic::AtomicBool;

        use mlx_core::tools::inkling::{CONTENT_THINKING, CONTENT_THINKING_ID};

        let hidden = 16usize;
        let vocab = 200_058usize;
        let cfg_raw = serde_json::json!({
            "model_type": "inkling2",
            "hidden_size": hidden,
            "num_hidden_layers": 1,
            "num_physical_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "vocab_size": vocab,
            "unpadded_vocab_size": vocab,
            "sliding_window": 16,
            "n_layers_per_attn_res_block": 1
        })
        .to_string();
        let config = Inkling2Config::from_json_str(&cfg_raw, true).expect("minimal Inkling2Config");

        let tokenizer = Arc::new(crate::support::build_synthetic_multimodal_inkling2_tokenizer());
        let answer_id = tokenizer
            .inner()
            .token_to_id("A")
            .expect("answer token 'A' in multimodal tokenizer");
        assert_ne!(answer_id, CONTENT_THINKING_ID);

        // Every non-image token embedding is [1, 1, ..., 1], so with `layers = []` and unit
        // RMSNorm weights, `normed_out` at the final prompt position is deterministically [1; 16].
        // Configure `lm_head` so `<|content_thinking|>` ranks #1 (+32 before softcap) and `'A'`
        // ranks #2 (+16 before softcap), while every other token scores 0.
        let emb_w =
            MxArray::ones(&[vocab as i64, hidden as i64], Some(DType::BFloat16)).expect("emb_w");
        let mut lm_vals = vec![0.0f32; vocab * hidden];
        for col in 0..hidden {
            lm_vals[CONTENT_THINKING_ID as usize * hidden + col] = 2.0;
            lm_vals[answer_id as usize * hidden + col] = 1.0;
        }
        let lm_w = MxArray::from_float32(&lm_vals, &[vocab as i64, hidden as i64])
            .expect("lm_w f32")
            .astype(DType::BFloat16)
            .expect("lm_w bf16");
        let embed_tokens = Embedding::from_weight(&emb_w).expect("embed_tokens");
        let embed_norm = MxArray::ones(&[hidden as i64], Some(DType::Float32)).expect("embed_norm");
        let output_res_query =
            MxArray::zeros(&[1, hidden as i64], Some(DType::Float32)).expect("out_res_q");
        let output_res_query_t = output_res_query.transpose(None).expect("out_res_q_t");
        let output_norm =
            MxArray::ones(&[hidden as i64], Some(DType::Float32)).expect("output_norm");
        let lm_head = LinearProj::Standard(Linear::from_weights(&lm_w, None).expect("lm_head"));

        let mut inner = Inkling2Inner {
            config,
            embed_tokens,
            embed_norm,
            layers: Vec::new(),
            output_res_query,
            output_res_query_t,
            output_norm,
            lm_head,
            lm_head_bf16_unpadded: None,
            vision_encoder: Some(crate::support::build_synthetic_vision_encoder(hidden)),
            tokenizer: Some(tokenizer),
            dspark: None,
            dflash2: None,
            dflash2_identity: None,
            dspark_turn_contexts: HashMap::new(),
            cuda_dflash2_ctx: None,
            cuda_verify_budget: mlx_core::models::qwen3_5::verify_tree::VerifyBudget::new(),
            cuda_lookup_acceptance: mlx_core::models::qwen3_5::verify_tree::LookupAcceptance::new(),
            cuda_dspark_ctx: None,
            scheduled_dspark: Inkling2ScheduledDsparkStates::default(),
            paged: None,
            flat_cache: None,
            cuda_cache: None,
            cuda_kv_format: Inkling2CudaKvFormat::Bf16,
            cached_token_history: Vec::new(),
            cached_image_key: None,
            turn_cancel: None,
            model_id: next_inkling2_model_id(),
            memory_plan: None,
            memory_registration: None,
            wired: None,
            cache_recency: Arc::new(CacheRecency::new()),
            decode_share: default_decode_share(),
            max_context: None,
            activations: Activations::Auto,
            disk_options: DiskTierOptions::default(),
            prefill_runs: HashMap::new(),
        };
        assert!(inner.paged.is_none(), "must exercise flat multimodal path");
        assert!(!inner.use_cuda_fast(), "must exercise flat multimodal path");

        let png = crate::support::make_solid_png(8, 8, [220, 40, 30]);
        let make_messages = || {
            vec![ChatMessage {
                role: "user".to_string(),
                content: "Describe.".to_string(),
                tool_calls: None,
                tool_call_id: None,
                is_error: None,
                reasoning_content: None,
                thinking_enabled: None,
                images: Some(vec![png.clone().into()]),
                audio: None,
            }]
        };
        let cancelled = Arc::new(AtomicBool::new(false));
        let make_cfg = |thinking_budget: Option<i32>, max_new_tokens: i32| ChatConfig {
            max_new_tokens: Some(max_new_tokens),
            temperature: Some(0.0),
            top_p: Some(1.0),
            top_k: Some(0),
            thinking_token_budget: thinking_budget,
            reuse_cache: Some(true),
            max_consecutive_tokens: Some(0),
            max_ngram_repeats: Some(0),
            ..ChatConfig::default()
        };

        // 1. Control (thinking allowed): confirms prefill logits genuinely rank `<|content_thinking|>` #1.
        let control = mlx_core::engine::session::session_start(
            &mut inner,
            make_messages(),
            make_cfg(None, 1),
            &cancelled,
        )
        .expect("control flat multimodal turn");
        assert_eq!(control.num_tokens, 1);
        assert!(
            control.raw_text.contains(CONTENT_THINKING),
            "control turn should sample <|content_thinking|> #1, got raw_text={:?}",
            control.raw_text
        );
        let control_gen = &inner.cached_token_history[inner.cached_token_history.len() - 1..];
        assert_eq!(control_gen, &[CONTENT_THINKING_ID]);

        // 2. Zero thinking budget with `max_new_tokens = 1`: opener MUST be suppressed before
        //    first-token sample, emitting the #2 answer token `'A'` cleanly on token 1.
        let zero_one = mlx_core::engine::session::session_start(
            &mut inner,
            make_messages(),
            make_cfg(Some(0), 1),
            &cancelled,
        )
        .expect("zero-budget max_new_tokens=1 flat multimodal turn");
        assert_eq!(zero_one.num_tokens, 1);
        assert!(
            !zero_one.raw_text.contains(CONTENT_THINKING),
            "zero-budget multimodal turn must not emit <|content_thinking|>, got {:?}",
            zero_one.raw_text
        );
        assert_eq!(zero_one.text, "A");
        assert!(zero_one.thinking.is_none());
        assert_eq!(zero_one.reasoning_tokens, 0);
        assert!(zero_one.reasoning_close.is_none());
        let zero_one_gen = &inner.cached_token_history[inner.cached_token_history.len() - 1..];
        assert_eq!(zero_one_gen, &[answer_id]);

        // 3. Zero thinking budget with `max_new_tokens = 2`: both prefill and decode suppress the opener.
        let zero_two = mlx_core::engine::session::session_start(
            &mut inner,
            make_messages(),
            make_cfg(Some(0), 2),
            &cancelled,
        )
        .expect("zero-budget max_new_tokens=2 flat multimodal turn");
        assert_eq!(zero_two.num_tokens, 2);
        assert!(
            !zero_two.raw_text.contains(CONTENT_THINKING),
            "zero-budget multimodal turn must not emit <|content_thinking|>, got {:?}",
            zero_two.raw_text
        );
        assert_eq!(zero_two.text.chars().filter(|&c| c == 'A').count(), 2);
        assert!(zero_two.thinking.is_none());
        assert_eq!(zero_two.reasoning_tokens, 0);
        assert!(zero_two.reasoning_close.is_none());
        let zero_two_gen = &inner.cached_token_history[inner.cached_token_history.len() - 2..];
        assert_eq!(zero_two_gen, &[answer_id, answer_id]);
    }

    #[test]
    fn paged_decode_fault_rollback_preserves_short_conv_and_retry_parity() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }

        struct FaultHookResetGuard;
        impl Drop for FaultHookResetGuard {
            fn drop(&mut self) {
                super::INJECT_FAIL_WAVE_EARLY_FLUSH_VISIT.with(|c| c.set(None));
                super::INJECT_FAIL_WAVE_FINAL_LOGITS.with(|c| c.set(false));
            }
        }
        let _reset_guard = FaultHookResetGuard;

        let build_ready_inner = || {
            let mut inner =
                crate::support::build_synthetic_dflash2_inner_with_window(512, None, 8, 4);
            inner
                .enable_paged(Inkling2PagedConfig {
                    kv_format: mlx_core::models::inkling2::kv_cache::default_inkling2_kv_format(),
                    block_size: 32,
                    max_model_len: 512,
                    max_chunk: 128,
                    max_concurrent_sequences: 4,
                    gpu_memory_mb: None,
                })
                .expect("enable_paged");
            inner
        };

        let snapshot_conv_bits = |inner: &Inkling2Inner, seq_id: SeqId| -> Vec<[Vec<u32>; 4]> {
            let conv = inner
                .paged
                .as_ref()
                .expect("paged")
                .conv_states
                .get(&seq_id)
                .expect("conv_state");
            conv.visits
                .iter()
                .map(|v| {
                    [
                        v.k.to_float32()
                            .unwrap()
                            .as_ref()
                            .iter()
                            .map(|x| x.to_bits())
                            .collect(),
                        v.v.to_float32()
                            .unwrap()
                            .as_ref()
                            .iter()
                            .map(|x| x.to_bits())
                            .collect(),
                        v.attn_post
                            .to_float32()
                            .unwrap()
                            .as_ref()
                            .iter()
                            .map(|x| x.to_bits())
                            .collect(),
                        v.mlp_post
                            .to_float32()
                            .unwrap()
                            .as_ref()
                            .iter()
                            .map(|x| x.to_bits())
                            .collect(),
                    ]
                })
                .collect()
        };

        let logits_bits = |arr: &MxArray| -> Vec<u32> {
            arr.to_float32()
                .unwrap()
                .as_ref()
                .iter()
                .map(|x| x.to_bits())
                .collect()
        };

        // 1. Single greedy decode + single full-logits decode (`reuse_cache = false` and `true`):
        //    both mid-wave `inkling2_wave_early_flush` failure (visit 1) AND post-wave final
        //    logits failure must leave KV & all ShortConv visits 100% untouched so retries are
        //    bit-exact with a clean run.
        for (label, greedy, reuse_cache) in [
            ("single_greedy", true, false),
            ("single_no_reuse", false, false),
            ("single_with_reuse", false, true),
        ] {
            let mut clean = build_ready_inner();
            let mut fault = build_ready_inner();
            let seq_id = 1u32;
            let prompt = [10u32, 11, 12, 13, 14];
            for m in [&mut clean, &mut fault] {
                m.reset_paged_sequence(seq_id).expect("reset seq");
                m.paged
                    .as_mut()
                    .unwrap()
                    .seq_reuse_cache
                    .insert(seq_id, reuse_cache);
                let _ = m
                    .paged_prefill_sequence(seq_id, &prompt, None)
                    .expect("prefill");
            }

            let pre_conv = snapshot_conv_bits(&fault, seq_id);
            assert_eq!(pre_conv, snapshot_conv_bits(&clean, seq_id));

            // Fault A: mid-wave early flush failure after visit 1.
            super::INJECT_FAIL_WAVE_EARLY_FLUSH_VISIT.with(|c| c.set(Some(1)));
            let err_a = if greedy {
                fault.paged_decode_step_greedy(seq_id, 20)
            } else {
                fault.paged_decode_step(seq_id, 20)
            };
            assert!(
                err_a.is_err(),
                "{label}: expected injected early-flush error"
            );
            assert_eq!(
                fault
                    .paged
                    .as_ref()
                    .unwrap()
                    .coordinator
                    .request_token_count_all(seq_id)
                    .unwrap(),
                prompt.len() as u32,
                "{label}: KV count must roll back after early-flush failure"
            );
            assert_eq!(
                snapshot_conv_bits(&fault, seq_id),
                pre_conv,
                "{label}: ShortConv must remain untouched after early-flush failure"
            );
            assert!(
                !fault
                    .paged
                    .as_ref()
                    .unwrap()
                    .prev_conv_snapshots
                    .contains_key(&seq_id),
                "{label}: prev_conv_snapshots must not commit on early-flush failure"
            );

            // Fault B: post-wave failure during final norm / logits construction.
            super::INJECT_FAIL_WAVE_FINAL_LOGITS.with(|c| c.set(true));
            let err_b = if greedy {
                fault.paged_decode_step_greedy(seq_id, 20)
            } else {
                fault.paged_decode_step(seq_id, 20)
            };
            assert!(
                err_b.is_err(),
                "{label}: expected injected final-logits error"
            );
            assert_eq!(
                fault
                    .paged
                    .as_ref()
                    .unwrap()
                    .coordinator
                    .request_token_count_all(seq_id)
                    .unwrap(),
                prompt.len() as u32,
                "{label}: KV count must roll back after final-logits failure"
            );
            assert_eq!(
                snapshot_conv_bits(&fault, seq_id),
                pre_conv,
                "{label}: ShortConv must remain untouched after final-logits failure"
            );
            assert!(
                !fault
                    .paged
                    .as_ref()
                    .unwrap()
                    .prev_conv_snapshots
                    .contains_key(&seq_id),
                "{label}: prev_conv_snapshots must not commit on final-logits failure"
            );

            // Retry must match the clean run 100% bit-exact!
            if greedy {
                let got_tok = fault
                    .paged_decode_step_greedy(seq_id, 20)
                    .expect("retry greedy")
                    .to_int32()
                    .unwrap()
                    .as_ref()
                    .to_vec();
                let ref_tok = clean
                    .paged_decode_step_greedy(seq_id, 20)
                    .expect("clean greedy")
                    .to_int32()
                    .unwrap()
                    .as_ref()
                    .to_vec();
                assert_eq!(got_tok, ref_tok, "{label}: retry argmax mismatch");
            } else {
                let got_l = fault.paged_decode_step(seq_id, 20).expect("retry logits");
                let ref_l = clean.paged_decode_step(seq_id, 20).expect("clean logits");
                assert_eq!(
                    logits_bits(&got_l),
                    logits_bits(&ref_l),
                    "{label}: retry logits must be bit-exact"
                );
                if reuse_cache {
                    let (snap_pos, _) = fault
                        .paged
                        .as_ref()
                        .unwrap()
                        .prev_conv_snapshots
                        .get(&seq_id)
                        .expect("prev_conv_snapshots populated on reuse_cache=true success");
                    assert_eq!(*snap_pos, prompt.len() as u32);
                }
            }
            assert_eq!(
                snapshot_conv_bits(&fault, seq_id),
                snapshot_conv_bits(&clean, seq_id),
                "{label}: post-retry ShortConv must match clean run bit-exact"
            );
            let follow_got = fault.paged_decode_step(seq_id, 21).expect("follow-up");
            let follow_ref = clean.paged_decode_step(seq_id, 21).expect("clean follow");
            assert_eq!(
                logits_bits(&follow_got),
                logits_bits(&follow_ref),
                "{label}: subsequent decode step must match clean run bit-exact"
            );
        }

        // 2. Batched decode (`paged_decode_step_batched` & `paged_decode_step_batched_greedy`)
        //    across 2 concurrent sequences of distinct lengths.
        let mut clean = build_ready_inner();
        let mut fault = build_ready_inner();
        let seq_a = 1u32;
        let seq_b = 2u32;
        let prompt_a = [10u32, 11, 12, 13, 14];
        let prompt_b = [30u32, 31, 32, 33, 34, 35, 36];
        for m in [&mut clean, &mut fault] {
            m.reset_paged_sequence(seq_a).expect("reset seq_a");
            m.reset_paged_sequence(seq_b).expect("reset seq_b");
            let _ = m
                .paged_prefill_sequence(seq_a, &prompt_a, None)
                .expect("prefill a");
            let _ = m
                .paged_prefill_sequence(seq_b, &prompt_b, None)
                .expect("prefill b");
        }
        let pre_a = snapshot_conv_bits(&fault, seq_a);
        let pre_b = snapshot_conv_bits(&fault, seq_b);

        // Fault A: mid-wave early-flush failure during batched decode.
        super::INJECT_FAIL_WAVE_EARLY_FLUSH_VISIT.with(|c| c.set(Some(1)));
        assert!(
            fault
                .paged_decode_step_batched(&[(seq_a, 20), (seq_b, 40)])
                .is_err(),
            "batched: expected injected early-flush error"
        );
        {
            let coord = &fault.paged.as_ref().unwrap().coordinator;
            assert_eq!(
                coord.request_token_count_all(seq_a).unwrap(),
                prompt_a.len() as u32
            );
            assert_eq!(
                coord.request_token_count_all(seq_b).unwrap(),
                prompt_b.len() as u32
            );
        }
        assert_eq!(
            snapshot_conv_bits(&fault, seq_a),
            pre_a,
            "batched seq_a ShortConv must stay untouched on early-flush failure"
        );
        assert_eq!(
            snapshot_conv_bits(&fault, seq_b),
            pre_b,
            "batched seq_b ShortConv must stay untouched on early-flush failure"
        );

        // Fault B: post-wave final-logits failure during batched greedy decode.
        super::INJECT_FAIL_WAVE_FINAL_LOGITS.with(|c| c.set(true));
        assert!(
            fault
                .paged_decode_step_batched_greedy(&[(seq_a, 20), (seq_b, 40)])
                .is_err(),
            "batched_greedy: expected injected final-logits error"
        );
        {
            let coord = &fault.paged.as_ref().unwrap().coordinator;
            assert_eq!(
                coord.request_token_count_all(seq_a).unwrap(),
                prompt_a.len() as u32
            );
            assert_eq!(
                coord.request_token_count_all(seq_b).unwrap(),
                prompt_b.len() as u32
            );
        }
        assert_eq!(
            snapshot_conv_bits(&fault, seq_a),
            pre_a,
            "batched seq_a ShortConv must stay untouched on final-logits failure"
        );
        assert_eq!(
            snapshot_conv_bits(&fault, seq_b),
            pre_b,
            "batched seq_b ShortConv must stay untouched on final-logits failure"
        );

        // Retry batched decode and verify bit-exact parity across BOTH sequences + follow-up step.
        let batch_got = fault
            .paged_decode_step_batched(&[(seq_a, 20), (seq_b, 40)])
            .expect("retry batched");
        let batch_ref = clean
            .paged_decode_step_batched(&[(seq_a, 20), (seq_b, 40)])
            .expect("clean batched");
        assert_eq!(
            logits_bits(&batch_got),
            logits_bits(&batch_ref),
            "batched retry logits must match clean run bit-exact"
        );
        assert_eq!(
            snapshot_conv_bits(&fault, seq_a),
            snapshot_conv_bits(&clean, seq_a),
            "batched post-retry seq_a ShortConv mismatch"
        );
        assert_eq!(
            snapshot_conv_bits(&fault, seq_b),
            snapshot_conv_bits(&clean, seq_b),
            "batched post-retry seq_b ShortConv mismatch"
        );

        let batch_follow_got = fault
            .paged_decode_step_batched(&[(seq_a, 21), (seq_b, 41)])
            .expect("batched follow-up");
        let batch_follow_ref = clean
            .paged_decode_step_batched(&[(seq_a, 21), (seq_b, 41)])
            .expect("clean batched follow-up");
        assert_eq!(
            logits_bits(&batch_follow_got),
            logits_bits(&batch_follow_ref),
            "batched follow-up step must match clean run bit-exact"
        );
    }
}
