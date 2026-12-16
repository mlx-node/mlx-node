use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use mlx_audio::wav::decode_wav_mono_f32;
use mlx_core::array::set_thread_tf32;
use mlx_core::models::fish_atd::{
    AggregatorParams, BG_SILENT, BG_SPEAK, BG_THIRD_PARTY, EV_BACKCHANNEL, EV_EAGER, EV_RESUMED,
    EV_TAKEN, EV_TURN_END, FishAtdConfig, FishAtdInner, FishAtdSessionConfig, FishAtdSessionState,
    STATE_PLAYING, SessionReset, SessionResetPolicy, TURN_TOKEN_ORDER, TurnStateMachine,
    TwoChunkAggregator, is_voice_token,
};
use mlx_core::models::fish_audio::{
    CHUNK_OVERHANG_SAMPLES, CHUNK_SAMPLES, SAMPLE_RATE, chunk_available_at_samples,
};
use serde::Deserialize;
use serde_json::{Value, json};

/// Disable TF32 on Apple NAX GPUs for exact IEEE F32 mel/encoder parity,
/// restoring thread-local default on drop.
struct DisableTf32Guard;

impl DisableTf32Guard {
    fn new() -> Self {
        set_thread_tf32(Some(false));
        Self
    }
}

impl Drop for DisableTf32Guard {
    fn drop(&mut self) {
        set_thread_tf32(None);
    }
}

#[derive(Debug, Deserialize)]
struct ReferenceChunkRow {
    chunk: usize,
    engine_chunk: usize,
    ctx_chunk: usize,
    t_end_s: f64,
    state: String,
    raw: String,
    aggregated: String,
    decoded: String,
    aggregator_rule: Option<String>,
    state_machine_rule: Option<String>,
    reset_reason: Option<String>,
    probs: HashMap<String, f64>,
    logits: HashMap<String, f64>,
}

fn load_reference_rows(path: &Path) -> Vec<ReferenceChunkRow> {
    let text = fs::read_to_string(path).expect("failed to read reference JSONL fixture");
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("failed to parse reference JSONL row"))
        .collect()
}

fn probs_in_order(probs_map: &HashMap<String, f64>) -> Vec<f64> {
    TURN_TOKEN_ORDER
        .iter()
        .map(|&name| *probs_map.get(name).expect("missing turn token prob"))
        .collect()
}

fn probs_for(entries: &[(&str, f64)]) -> [f64; 8] {
    let mut out = [0.0f64; 8];
    for &(tok, p) in entries {
        let idx = TURN_TOKEN_ORDER
            .iter()
            .position(|&name| name == tok)
            .expect("unknown turn token");
        out[idx] = p;
    }
    out
}

fn workspace_model_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.cache/models/realtime1-mini-atd")
}

fn valid_config_json() -> Value {
    let mut layer_types = Vec::with_capacity(32);
    for i in 0..32 {
        layer_types.push(if (i + 1) % 4 == 0 {
            "full_attention"
        } else {
            "linear_attention"
        });
    }
    json!({
        "model_type": "fish_atd",
        "tie_word_embeddings": true,
        "audio_encoder_config": {
            "model_type": "fish_atd_audio_encoder",
            "attention_segment_mode": "sample",
            "attention_window_size": [255, 0],
            "conv_block_limit": 500,
            "d_model": 1280,
            "downsample_hidden_size": 480,
            "encoder_attention_heads": 20,
            "encoder_ffn_dim": 5120,
            "encoder_layers": 32,
            "max_source_positions": 32000,
            "n_window": 50,
            "n_window_infer": 800,
            "num_mel_bins": 128,
            "output_dim": 2560,
            "pe_mode": "rope",
            "rope_base": 10000.0,
            "scale_embedding": false
        },
        "text_config": {
            "model_type": "fish_atd_text",
            "attention_bias": false,
            "attn_output_gate": true,
            "eos_token_id": 248046,
            "full_attention_interval": 4,
            "head_dim": 256,
            "hidden_size": 2560,
            "intermediate_size": 9216,
            "layer_types": layer_types,
            "layernorm_zero_centered_gamma": true,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "max_position_embeddings": 262144,
            "mlp_layer_types": vec!["dense"; 32],
            "num_attention_heads": 16,
            "num_hidden_layers": 32,
            "num_key_value_heads": 4,
            "pad_token_id": 248044,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000.0,
                "rope_type": "default"
            },
            "rotary_interleaved": false,
            "tie_word_embeddings": true,
            "use_qk_norm": true,
            "vocab_size": 252288
        },
        "turn_detection": {
            "chunk_duration_sec": 0.32,
            "tokens_per_chunk": 8,
            "audio_slots_per_chunk": 4,
            "chunk_frames": 300,
            "chunk_encoder_frames": [35, 39],
            "preroll_chunks": 4,
            "max_chunks": 2000,
            "turn_token_ids": [252230, 252221, 252231, 252232, 252227, 252233, 252234, 252229],
            "turn_token_names": [
                "<|background_user_silent|>",
                "<|background_user_speak|>",
                "<|background_third_party|>",
                "<|user_turn_taken|>",
                "<|user_backchannel|>",
                "<|user_turn_end_eager|>",
                "<|user_turn_resumed|>",
                "<|user_turn_end|>"
            ],
            "background_token_ids": [252230, 252221, 252231],
            "state_token_ids": {
                "playing": 252235,
                "idle": 252236
            },
            "turn_slot_token_id": 252237,
            "audio_start_token_id": 248070,
            "audio_end_token_id": 248071,
            "audio_pad_token_id": 248076,
            "mel_calibration": {
                "sample_rate": 16000,
                "n_fft": 400,
                "win_length": 400,
                "hop_length": 160,
                "n_mels": 128,
                "f_min": 0.0,
                "f_max": 8000.0,
                "center": false,
                "floor": -6.558402478694916,
                "norm_offset": 4.0,
                "norm_scale": 4.0
            },
            "decode_defaults": {
                "theta": 0.6,
                "theta_ev": 0.2,
                "tol": 2,
                "voice_rearm": ["<|user_turn_end_eager|>"],
                "k_confirm": 2,
                "max_silent_chunks": 6,
                "confirm_extra_chunks": 1,
                "soft_reset_chunks": 906,
                "hard_reset_chunks": 2000,
                "reset_quiet_chunks": 6
            }
        }
    })
}

#[test]
fn test_two_chunk_aggregator_summation_cooldown_and_voice_rearm() {
    let mut agg = TwoChunkAggregator::new(&TURN_TOKEN_ORDER, AggregatorParams::default())
        .expect("default aggregator");

    // Step 0: sub-threshold raw event (0.45 < 0.6) -> downgraded to CLASS_BACKGROUND[EV_TAKEN] = BG_SPEAK.
    let (tok, rule) = agg
        .step(EV_TAKEN, &probs_for(&[(BG_SPEAK, 0.55), (EV_TAKEN, 0.45)]))
        .unwrap();
    assert_eq!(tok, BG_SPEAK);
    assert_eq!(rule, Some("aggregator_suppressed"));

    // Step 1: raw is BG_SPEAK, but two-chunk sum for EV_TAKEN is 0.45 + 0.20 = 0.65 >= 0.60 -> fires!
    let (tok, rule) = agg
        .step(BG_SPEAK, &probs_for(&[(BG_SPEAK, 0.80), (EV_TAKEN, 0.20)]))
        .unwrap();
    assert_eq!(tok, EV_TAKEN);
    assert_eq!(rule, Some("aggregator_fired"));

    // Step 2: k=2, anchor=1, ref=1, k-ref=1 <= tol(2) -> cooldown OPEN!
    // Even with score 0.20 + 0.50 = 0.70 >= 0.60, EV_TAKEN is suppressed, AND pk=0.50 >= theta_ev(0.2)
    // extends ref to k=2!
    let (tok, rule) = agg
        .step(EV_TAKEN, &probs_for(&[(BG_SPEAK, 0.50), (EV_TAKEN, 0.50)]))
        .unwrap();
    assert_eq!(tok, BG_SPEAK);
    assert_eq!(rule, Some("aggregator_suppressed"));

    // Step 3: k=3, ref=2, k-ref=1 <= 2 -> still open (because step 2 extended ref).
    let (tok, rule) = agg
        .step(EV_TAKEN, &probs_for(&[(BG_SPEAK, 0.20), (EV_TAKEN, 0.80)]))
        .unwrap();
    assert_eq!(tok, BG_SPEAK);
    assert_eq!(rule, Some("aggregator_suppressed"));
    // Step 3 had pk=0.80 >= 0.2, so ref extended to k=3.

    // Step 4..6: low EV_TAKEN prob (< 0.2) lets cooldown expire once k - 3 > 2 (i.e. k = 6).
    for _ in 0..2 {
        let (tok, rule) = agg.step(BG_SPEAK, &probs_for(&[(BG_SPEAK, 1.0)])).unwrap();
        assert_eq!(tok, BG_SPEAK);
        assert_eq!(rule, None);
    }
    // Now k=6 (6 - 3 = 3 > tol=2), EV_TAKEN can fire again!
    let (tok, rule) = agg
        .step(EV_TAKEN, &probs_for(&[(BG_SPEAK, 0.30), (EV_TAKEN, 0.70)]))
        .unwrap();
    assert_eq!(tok, EV_TAKEN);
    assert_eq!(rule, None);

    // Now test voice_rearm on EV_EAGER:
    agg.reset();
    // k=0: EV_EAGER fires (anchor=0, ref=0, voice_since=false).
    let (tok, rule) = agg
        .step(EV_EAGER, &probs_for(&[(BG_SILENT, 0.2), (EV_EAGER, 0.8)]))
        .unwrap();
    assert_eq!(tok, EV_EAGER);
    assert_eq!(rule, None);

    // k=1: BG_SPEAK (voice token) with k > anchor(0) sets voice_since[EV_EAGER] = true!
    let (tok, rule) = agg.step(BG_SPEAK, &probs_for(&[(BG_SPEAK, 1.0)])).unwrap();
    assert_eq!(tok, BG_SPEAK);
    assert_eq!(rule, None);

    // k=2: k - ref(0) = 2 <= tol(2), normally cooldown would block EV_EAGER,
    // BUT voice_rearm includes EV_EAGER and voice_since[EV_EAGER] is true -> re-armed and fires!
    let (tok, rule) = agg
        .step(EV_EAGER, &probs_for(&[(BG_SILENT, 0.3), (EV_EAGER, 0.7)]))
        .unwrap();
    assert_eq!(tok, EV_EAGER);
    assert_eq!(rule, None);
}

#[test]
fn test_two_chunk_aggregator_tie_breaking() {
    let mut agg = TwoChunkAggregator::new(&TURN_TOKEN_ORDER, AggregatorParams::default())
        .expect("default aggregator");

    // 1. Equal score (0.80) AND equal pk (0.80): lexicographical event string wins.
    // Exact Python descending order (`'|'` (0x7C) > `'_'` (0x5F)):
    // EV_TAKEN ("<|user_turn_taken|>") > EV_RESUMED ("<|user_turn_resumed|>")
    // > EV_TURN_END ("<|user_turn_end|>") > EV_EAGER ("<|user_turn_end_eager|>")
    // > EV_BACKCHANNEL ("<|user_backchannel|>").
    let (tok, rule) = agg
        .step(
            BG_SILENT,
            &probs_for(&[(EV_TURN_END, 0.80), (EV_EAGER, 0.80)]),
        )
        .unwrap();
    assert_eq!(tok, EV_TURN_END);
    assert_eq!(rule, Some("aggregator_fired"));

    agg.reset();
    let (tok, rule) = agg
        .step(
            BG_SILENT,
            &probs_for(&[(EV_EAGER, 0.80), (EV_BACKCHANNEL, 0.80)]),
        )
        .unwrap();
    assert_eq!(tok, EV_EAGER);
    assert_eq!(rule, Some("aggregator_fired"));

    agg.reset();
    let (tok, rule) = agg
        .step(
            BG_SILENT,
            &probs_for(&[(EV_RESUMED, 0.70), (EV_TAKEN, 0.70)]),
        )
        .unwrap();
    assert_eq!(tok, EV_TAKEN);
    assert_eq!(rule, Some("aggregator_fired"));

    // 2. Equal score (0.70), different pk: higher pk wins even if event string is smaller!
    agg.reset();
    // Step 0: EV_TAKEN has 0.50, EV_BACKCHANNEL has 0.20 (neither reaches 0.60).
    let _ = agg
        .step(
            BG_SPEAK,
            &probs_for(&[(EV_TAKEN, 0.50), (EV_BACKCHANNEL, 0.20)]),
        )
        .unwrap();
    // Step 1: EV_TAKEN gets 0.20 (score 0.70, pk 0.20), EV_BACKCHANNEL gets 0.50 (score 0.70, pk 0.50).
    // EV_BACKCHANNEL has higher pk (0.50 > 0.20) so it MUST beat EV_TAKEN despite smaller string!
    let (tok, rule) = agg
        .step(
            BG_SPEAK,
            &probs_for(&[(EV_TAKEN, 0.20), (EV_BACKCHANNEL, 0.50)]),
        )
        .unwrap();
    assert_eq!(tok, EV_BACKCHANNEL);
    assert_eq!(rule, Some("aggregator_fired"));
}

#[test]
fn test_turn_state_machine_grammar_rules() {
    let mut sm = TurnStateMachine::new(2, 6, 1);

    // Orphan eager / turn_end dropped before any voice.
    assert_eq!(
        sm.step(EV_EAGER),
        (BG_SILENT.to_owned(), Some("orphan_eager_dropped"))
    );
    assert_eq!(
        sm.step(EV_TURN_END),
        (BG_SILENT.to_owned(), Some("orphan_turn_end_dropped"))
    );
    assert!(!sm.is_turn_active());

    // Resumed on no turn opens turn as BG_SPEAK.
    assert_eq!(
        sm.step(EV_RESUMED),
        (BG_SPEAK.to_owned(), Some("resumed_on_no_turn_as_speak"))
    );
    assert!(sm.is_turn_active());

    // In-turn events masked to BG_SPEAK.
    assert_eq!(
        sm.step(EV_TAKEN),
        (BG_SPEAK.to_owned(), Some("in_turn_event_masked"))
    );
    assert_eq!(
        sm.step(EV_BACKCHANNEL),
        (BG_SPEAK.to_owned(), Some("in_turn_event_masked"))
    );
    assert_eq!(
        sm.step(EV_RESUMED),
        (BG_SPEAK.to_owned(), Some("in_turn_event_masked"))
    );

    // Eager arms confirmation window (k_confirm + confirm_extra_chunks = 3).
    assert_eq!(sm.step(EV_EAGER), (EV_EAGER.to_owned(), None));
    assert!(sm.is_pending());
    // Duplicate eager during pending is masked to BG_SILENT (n_since_eager -> 1).
    assert_eq!(
        sm.step(EV_EAGER),
        (BG_SILENT.to_owned(), Some("duplicate_eager_masked"))
    );
    // Voice during pending cancels pending and rewrites BG_SPEAK -> EV_RESUMED ("resumed_written").
    assert_eq!(
        sm.step(BG_SPEAK),
        (EV_RESUMED.to_owned(), Some("resumed_written"))
    );
    assert!(sm.is_turn_active());
    assert!(!sm.is_pending());

    // Arm eager again and let 3 silent chunks confirm turn end.
    assert_eq!(sm.step(EV_EAGER), (EV_EAGER.to_owned(), None));
    assert_eq!(sm.step(BG_SILENT), (BG_SILENT.to_owned(), None)); // n_since_eager = 1
    assert_eq!(sm.step(BG_SILENT), (BG_SILENT.to_owned(), None)); // n_since_eager = 2
    assert_eq!(
        sm.step(BG_SILENT),
        (EV_TURN_END.to_owned(), Some("eager_confirm_turn_end"))
    );
    assert!(!sm.is_turn_active());

    // Test silence timeout (max_silent_chunks = 6).
    assert_eq!(sm.step(EV_TAKEN), (EV_TAKEN.to_owned(), None));
    assert!(sm.is_turn_active());
    for _ in 0..5 {
        assert_eq!(sm.step(BG_SILENT), (BG_SILENT.to_owned(), None));
        assert!(sm.is_turn_active());
    }
    assert_eq!(
        sm.step(BG_SILENT),
        (EV_TURN_END.to_owned(), Some("silence_timeout_turn_end"))
    );
    assert!(!sm.is_turn_active());

    // After commit, orphan eager is dropped again until voice reappears.
    assert_eq!(
        sm.step(EV_EAGER),
        (BG_SILENT.to_owned(), Some("orphan_eager_dropped"))
    );
    assert_eq!(sm.step(BG_SPEAK), (BG_SPEAK.to_owned(), None));
    // Voice occurred without EV_TAKEN -> EV_TURN_END commits cleanly.
    assert_eq!(sm.step(EV_TURN_END), (EV_TURN_END.to_owned(), None));
    assert!(!sm.is_turn_active());
}

#[test]
fn test_session_reset_policy_quiet_and_hard() {
    assert!(SessionResetPolicy::new(10, 10, 2, BG_SILENT).is_err());
    assert!(SessionResetPolicy::new(10, 5, 2, EV_TAKEN).is_err());

    let mut policy = SessionResetPolicy::new(10, 4, 2, BG_SILENT).unwrap();
    // Chunks 1..=4: below/at soft_limit (4), never quiet-resets.
    for _ in 0..4 {
        assert_eq!(policy.check_after_chunk(BG_SILENT, true, 10), None);
    }
    // Chunk 5 (> soft_limit=4), but turn active (no_turn=false) -> no quiet reset.
    assert_eq!(policy.check_after_chunk(BG_SPEAK, false, 10), None);
    // Chunk 6 (> soft_limit=4), no_turn=true, n_no_onset=1 < quiet_chunks(2) -> no quiet reset.
    assert_eq!(policy.check_after_chunk(BG_THIRD_PARTY, true, 1), None);
    // Chunk 7 (> soft_limit=4), no_turn=true, n_no_onset=2 >= 2 -> quiet reset carrying last_background!
    assert_eq!(
        policy.check_after_chunk(EV_TURN_END, true, 2),
        Some(SessionReset {
            reason: "quiet".to_owned(),
            prefix: BG_THIRD_PARTY.to_owned(),
            ctx_chunks: 7,
        })
    );
    assert_eq!(policy.ctx_chunks(), 0);
    policy.reset(Some(BG_THIRD_PARTY)).unwrap();

    // Hard reset at chunk 10 even while turn is active.
    for _ in 0..9 {
        assert_eq!(policy.check_after_chunk(BG_SPEAK, false, 0), None);
    }
    assert_eq!(
        policy.check_after_chunk(BG_SPEAK, false, 0),
        Some(SessionReset {
            reason: "hard".to_owned(),
            prefix: BG_SPEAK.to_owned(),
            ctx_chunks: 10,
        })
    );
    assert_eq!(policy.ctx_chunks(), 0);
}

#[test]
fn test_decode_chain_replay_reference_fixtures() {
    let model_dir = workspace_model_dir();
    let examples_dir = model_dir.join("examples");

    // Always verify inline replay even when `.cache/models` is absent in CI.
    {
        let mut agg = TwoChunkAggregator::new(&TURN_TOKEN_ORDER, AggregatorParams::default())
            .expect("aggregator");
        let mut sm = TurnStateMachine::new(2, 6, 1);
        let (a, ar) = agg
            .step(
                EV_TAKEN,
                &probs_for(&[(BG_SPEAK, 0.0015), (EV_TAKEN, 0.99849)]),
            )
            .unwrap();
        let (d, sr) = sm.step(&a);
        assert_eq!(
            (a.as_str(), ar, d.as_str(), sr),
            (EV_TAKEN, None, EV_TAKEN, None)
        );
        let (a, ar) = agg
            .step(
                EV_EAGER,
                &probs_for(&[(BG_SILENT, 0.00062), (EV_EAGER, 0.99605)]),
            )
            .unwrap();
        let (d, sr) = sm.step(&a);
        assert_eq!(
            (a.as_str(), ar, d.as_str(), sr),
            (EV_EAGER, None, EV_EAGER, None)
        );
        let (a, ar) = agg
            .step(
                EV_TURN_END,
                &probs_for(&[(BG_SILENT, 0.13295), (EV_TURN_END, 0.86692)]),
            )
            .unwrap();
        let (d, sr) = sm.step(&a);
        assert_eq!(
            (a.as_str(), ar, d.as_str(), sr),
            (EV_TURN_END, None, EV_TURN_END, None)
        );
    }

    if !examples_dir.is_dir() {
        return;
    }

    let fixtures = [
        (
            "reference_chunks_preroll4.jsonl",
            4usize,
            906usize,
            2000usize,
        ),
        (
            "reference_chunks_preroll0.jsonl",
            0usize,
            906usize,
            2000usize,
        ),
        (
            "reference_chunks_multiturn_reset.jsonl",
            4usize,
            45usize,
            50usize,
        ),
    ];

    for (filename, preroll, soft_limit, hard_limit) in fixtures {
        let path = examples_dir.join(filename);
        if !path.is_file() {
            continue;
        }
        let rows = load_reference_rows(&path);
        assert!(!rows.is_empty(), "{filename} should not be empty");

        let mut agg = TwoChunkAggregator::new(&TURN_TOKEN_ORDER, AggregatorParams::default())
            .expect("aggregator");
        let mut sm = TurnStateMachine::new(2, 6, 1);
        let mut policy = SessionResetPolicy::new(hard_limit, soft_limit, 6, BG_SILENT).unwrap();
        policy.set_ctx_chunks(preroll);
        let mut n_no_onset = 0usize;

        for row in &rows {
            let probs = probs_in_order(&row.probs);
            let (agg_tok, agg_rule) = agg.step(&row.raw, &probs).unwrap();
            let (dec_tok, sm_rule) = sm.step(&agg_tok);
            assert_eq!(
                agg_tok, row.aggregated,
                "{filename} chunk {}: aggregated mismatch",
                row.chunk
            );
            assert_eq!(
                agg_rule.map(str::to_owned),
                row.aggregator_rule,
                "{filename} chunk {}: aggregator_rule mismatch",
                row.chunk
            );
            assert_eq!(
                dec_tok, row.decoded,
                "{filename} chunk {}: decoded mismatch",
                row.chunk
            );
            assert_eq!(
                sm_rule.map(str::to_owned),
                row.state_machine_rule,
                "{filename} chunk {}: state_machine_rule mismatch",
                row.chunk
            );

            n_no_onset = if is_voice_token(&dec_tok) || dec_tok == EV_TURN_END {
                0
            } else {
                n_no_onset + 1
            };
            let reset_due = policy.check_after_chunk(&row.raw, !sm.is_turn_active(), n_no_onset);
            assert_eq!(
                reset_due.as_ref().map(|r| r.reason.as_str()),
                row.reset_reason.as_deref(),
                "{filename} chunk {}: reset_reason mismatch",
                row.chunk
            );
            if let Some(due) = reset_due {
                policy.reset(Some(&due.prefix)).unwrap();
                if !sm.is_turn_active() {
                    agg.reset();
                    sm.reset();
                }
            }
        }
    }
}

#[test]
fn test_fish_atd_config_validation() {
    let base = valid_config_json();
    let parsed = FishAtdConfig::from_json_value(&base).expect("valid config should parse");
    assert_eq!(parsed.audio_encoder_config.output_dim, 2560);
    assert_eq!(parsed.text_config.hidden_size, 2560);
    assert_eq!(parsed.text_config.num_layers, 32);
    assert_eq!(parsed.turn_detection.chunk_encoder_frames, [35, 39]);
    assert_eq!(parsed.turn_detection.turn_token_ids.len(), 8);

    // Wrong model_type rejected.
    let mut bad = base.clone();
    bad["model_type"] = json!("qwen3_5");
    assert!(FishAtdConfig::from_json_value(&bad).is_err());

    // Mismatched audio_slots_per_chunk vs chunk_encoder_frames rejected.
    let mut bad = base.clone();
    bad["turn_detection"]["chunk_encoder_frames"] = json!([34, 39]);
    assert!(FishAtdConfig::from_json_value(&bad).is_err());

    let mut bad = base.clone();
    bad["turn_detection"]["audio_slots_per_chunk"] = json!(5);
    assert!(FishAtdConfig::from_json_value(&bad).is_err());

    // Wrong turn_token_ids / turn_token_names length rejected.
    let mut bad = base.clone();
    bad["turn_detection"]["turn_token_ids"] = json!([252230, 252221]);
    assert!(FishAtdConfig::from_json_value(&bad).is_err());

    // Mismatched audio_encoder_config.output_dim vs text_config.hidden_size rejected.
    let mut bad = base.clone();
    bad["audio_encoder_config"]["output_dim"] = json!(2048);
    assert!(FishAtdConfig::from_json_value(&bad).is_err());

    // Non-periodic text_config.layer_types rejected.
    let mut bad = base.clone();
    bad["text_config"]["layer_types"][0] = json!("full_attention");
    assert!(FishAtdConfig::from_json_value(&bad).is_err());

    // Missing mel_calibration.floor rejected.
    let mut bad = base.clone();
    bad["turn_detection"]["mel_calibration"]
        .as_object_mut()
        .unwrap()
        .remove("floor");
    assert!(FishAtdConfig::from_json_value(&bad).is_err());

    // Non-zero-centered RMSNorm rejected.
    let mut bad = base.clone();
    bad["text_config"]["layernorm_zero_centered_gamma"] = json!(false);
    assert!(FishAtdConfig::from_json_value(&bad).is_err());

    // Test mel_calibration.json override from directory.
    let tmp_dir =
        std::env::temp_dir().join(format!("fish_atd_cfg_override_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).expect("create temp dir");
    fs::write(tmp_dir.join("config.json"), base.to_string()).expect("write config.json");
    fs::write(
        tmp_dir.join("mel_calibration.json"),
        json!({
            "sample_rate": 16000,
            "n_fft": 400,
            "win_length": 400,
            "hop_length": 160,
            "n_mels": 128,
            "f_min": 0.0,
            "f_max": 8000.0,
            "center": false,
            "floor": -7.25,
            "norm_offset": 4.0,
            "norm_scale": 4.0
        })
        .to_string(),
    )
    .expect("write mel_calibration.json");
    let (overridden, _) = FishAtdConfig::load_from_dir(&tmp_dir).expect("override dir should load");
    assert_eq!(overridden.turn_detection.mel_calibration.floor, Some(-7.25));
    let _ = fs::remove_dir_all(&tmp_dir);

    // Test real config.json + mel_calibration.json override loading if checkpoint is cached.
    let model_dir = workspace_model_dir();
    if model_dir.join("config.json").is_file() {
        let (loaded, _) = FishAtdConfig::load_from_dir(&model_dir)
            .expect("real checkpoint config.json should load and validate");
        assert_eq!(loaded.audio_encoder_config.output_dim, 2560);
        assert_eq!(loaded.text_config.hidden_size, 2560);
        assert_eq!(loaded.turn_detection.turn_token_names.len(), 8);
    }
}

#[test]
fn test_fish_atd_session_state_contract() {
    let config = FishAtdConfig::from_json_value(&valid_config_json()).expect("valid config");

    // Default preroll=4 session expects 5360 samples on chunk 0 and rejects reset_context before preroll.
    let mut sess = FishAtdSessionState::new(&config).expect("default session");
    assert_eq!(
        sess.samples_needed(),
        CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES
    );
    assert!(sess.reset_context(&config, BG_SILENT).is_err());
    assert!(sess.reset_context(&config, EV_TAKEN).is_err());
    sess.reset(&config).expect("reset succeeds");
    assert_eq!(
        sess.samples_needed(),
        CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES
    );

    // preroll=0 session also expects 5360 samples on chunk 0 and allows reset_context with background token.
    let cfg_p0 =
        FishAtdSessionConfig::from_overrides(&config, Some(0), None, None, None, None, None)
            .expect("preroll=0 config");
    let mut sess_p0 =
        FishAtdSessionState::new_with_config(&config, cfg_p0).expect("preroll=0 session");
    assert_eq!(
        sess_p0.samples_needed(),
        CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES
    );
    assert!(sess_p0.reset_context(&config, EV_TAKEN).is_err());
    sess_p0
        .reset_context(&config, BG_SPEAK)
        .expect("preroll=0 reset_context with background token succeeds");

    // Invalid overrides rejected cleanly.
    assert!(
        FishAtdSessionConfig::from_overrides(
            &config,
            None,
            None,
            Some(EV_TAKEN.to_owned()),
            None,
            None,
            None
        )
        .is_err()
    );
    assert!(
        FishAtdSessionConfig::from_overrides(&config, None, None, None, Some(100), Some(100), None)
            .is_err()
    );
    assert!(
        FishAtdSessionConfig::from_overrides(&config, None, None, None, None, Some(2001), None)
            .is_err()
    );
}

#[test]
#[ignore = "requires local fishaudio/realtime1-mini-atd checkpoint in .cache/models/realtime1-mini-atd"]
fn test_fish_atd_real_weights_golden_parity() {
    let _tf32_guard = DisableTf32Guard::new();
    let model_dir = workspace_model_dir();
    assert!(
        model_dir.join("config.json").is_file(),
        "missing checkpoint at {}",
        model_dir.display()
    );

    let load_t0 = std::time::Instant::now();
    let (mut model, weight_bytes) =
        FishAtdInner::load(&model_dir).expect("failed to load FishAtdInner");
    let load_secs = load_t0.elapsed().as_secs_f64();
    let active_gib = mlx_core::array::get_active_memory() / (1024.0 * 1024.0 * 1024.0);
    let peak_gib = mlx_core::array::get_peak_memory() / (1024.0 * 1024.0 * 1024.0);
    assert!(weight_bytes > 0, "weight_bytes should be positive");
    eprintln!(
        "Loaded FishAtdInner in {load_secs:.2}s ({:.2} GiB resident weights, active={active_gib:.2} GiB, peak={peak_gib:.2} GiB)",
        weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );

    let wav_path = model_dir.join("examples/sample_speech.wav");
    let wav_bytes = fs::read(&wav_path).expect("failed to read sample_speech.wav");
    let (pcm, sr) = decode_wav_mono_f32(&wav_bytes).expect("failed to decode sample_speech.wav");
    assert_eq!(sr, SAMPLE_RATE, "expected 16 kHz sample_speech.wav");

    let n_chunks = pcm.len().saturating_sub(CHUNK_OVERHANG_SAMPLES) / CHUNK_SAMPLES;

    // 1. Verify default preroll_chunks = 4 against reference_chunks_preroll4.jsonl.
    let ref_p4 = load_reference_rows(&model_dir.join("examples/reference_chunks_preroll4.jsonl"));
    assert_eq!(n_chunks, ref_p4.len(), "chunk count mismatch");

    let mut session = FishAtdSessionState::new(&model.config).expect("failed to create session");
    let mut fed = 0usize;
    let mut max_prob_diff = 0.0f64;
    let mut max_logit_diff = 0.0f64;

    for (k, ref_row) in ref_p4.iter().enumerate() {
        let need = chunk_available_at_samples(k);
        assert_eq!(
            session.samples_needed(),
            need - fed,
            "chunk {k}: samples_needed mismatch"
        );
        let out = session
            .step(&mut model, &pcm[fed..need], false)
            .unwrap_or_else(|e| panic!("chunk {k} step failed: {e}"));
        fed = need;

        assert_eq!(out.chunk, ref_row.chunk, "chunk {k}: chunk index mismatch");
        assert_eq!(
            out.engine_chunk, ref_row.engine_chunk,
            "chunk {k}: engine_chunk mismatch"
        );
        assert_eq!(
            out.ctx_chunk, ref_row.ctx_chunk,
            "chunk {k}: ctx_chunk mismatch"
        );
        assert!(
            (out.t_end_s - ref_row.t_end_s).abs() <= 1e-6,
            "chunk {k}: t_end_s {} != {}",
            out.t_end_s,
            ref_row.t_end_s
        );
        assert_eq!(out.state, ref_row.state, "chunk {k}: state mismatch");
        assert_eq!(
            out.raw_token, ref_row.raw,
            "chunk {k}: raw_token mismatch (got probs={:?}, ref probs={:?})",
            out.probs, ref_row.probs
        );
        assert_eq!(
            out.aggregated_token, ref_row.aggregated,
            "chunk {k}: aggregated_token mismatch"
        );
        assert_eq!(
            out.decoded_token, ref_row.decoded,
            "chunk {k}: decoded_token mismatch"
        );
        assert_eq!(
            out.aggregator_rule, ref_row.aggregator_rule,
            "chunk {k}: aggregator_rule mismatch"
        );
        assert_eq!(
            out.state_machine_rule, ref_row.state_machine_rule,
            "chunk {k}: state_machine_rule mismatch"
        );
        assert_eq!(
            out.reset_due.as_ref().map(|r| r.reason.as_str()),
            ref_row.reset_reason.as_deref(),
            "chunk {k}: reset_reason mismatch"
        );

        for (i, name) in out.turn_names.iter().enumerate() {
            let ref_p = ref_row.probs[name];
            let ref_l = ref_row.logits[name];
            max_prob_diff = max_prob_diff.max((out.probs[i] - ref_p).abs());
            max_logit_diff = max_logit_diff.max((f64::from(out.logits[i]) - ref_l).abs());
        }
    }

    eprintln!(
        "preroll=4 golden parity PASS: {n_chunks}/{n_chunks} chunks exact tokens, \
         max_prob_abs_diff={max_prob_diff:.6}, max_logit_abs_diff={max_logit_diff:.6}"
    );
    assert!(
        max_prob_diff <= 0.05,
        "preroll=4 max_prob_abs_diff {max_prob_diff:.6} exceeded tolerance 0.05"
    );
    assert!(
        max_logit_diff <= 0.20,
        "preroll=4 max_logit_abs_diff {max_logit_diff:.6} exceeded tolerance 0.20"
    );

    // 2. Also verify preroll_chunks = 0 against reference_chunks_preroll0.jsonl.
    let ref_p0_path = model_dir.join("examples/reference_chunks_preroll0.jsonl");
    if ref_p0_path.is_file() {
        let ref_p0 = load_reference_rows(&ref_p0_path);
        let cfg_p0 = FishAtdSessionConfig::from_overrides(
            &model.config,
            Some(0),
            None,
            None,
            None,
            None,
            None,
        )
        .expect("preroll=0 session config");
        let mut session_p0 =
            FishAtdSessionState::new_with_config(&model.config, cfg_p0).expect("preroll=0 session");
        let mut fed0 = 0usize;
        let mut max_p0_prob_diff = 0.0f64;
        let mut max_p0_logit_diff = 0.0f64;

        for (k, ref_row) in ref_p0.iter().enumerate() {
            let need = chunk_available_at_samples(k);
            assert_eq!(session_p0.samples_needed(), need - fed0);
            let out = session_p0
                .step(&mut model, &pcm[fed0..need], false)
                .unwrap_or_else(|e| panic!("preroll=0 chunk {k} step failed: {e}"));
            fed0 = need;
            assert_eq!(out.chunk, ref_row.chunk);
            assert_eq!(out.engine_chunk, ref_row.engine_chunk);
            assert_eq!(out.ctx_chunk, ref_row.ctx_chunk);
            assert_eq!(
                out.raw_token, ref_row.raw,
                "preroll=0 chunk {k} raw mismatch"
            );
            assert_eq!(
                out.aggregated_token, ref_row.aggregated,
                "preroll=0 chunk {k} aggregated mismatch"
            );
            assert_eq!(
                out.decoded_token, ref_row.decoded,
                "preroll=0 chunk {k} decoded mismatch"
            );
            for (i, name) in out.turn_names.iter().enumerate() {
                max_p0_prob_diff = max_p0_prob_diff.max((out.probs[i] - ref_row.probs[name]).abs());
                max_p0_logit_diff =
                    max_p0_logit_diff.max((f64::from(out.logits[i]) - ref_row.logits[name]).abs());
            }
        }
        eprintln!(
            "preroll=0 golden parity PASS: {n_chunks}/{n_chunks} chunks exact tokens, \
             max_prob_abs_diff={max_p0_prob_diff:.6}, max_logit_abs_diff={max_p0_logit_diff:.6}"
        );
        assert!(
            max_p0_prob_diff <= 0.05,
            "preroll=0 max_prob_abs_diff {max_p0_prob_diff:.6} exceeded tolerance 0.05"
        );
        assert!(
            max_p0_logit_diff <= 0.20,
            "preroll=0 max_logit_abs_diff {max_p0_logit_diff:.6} exceeded tolerance 0.20"
        );
    }

    // 3. Verify multiturn with playing state + quiet/hard auto-reset against reference_chunks_multiturn_reset.jsonl.
    let multi_wav_path = model_dir.join("examples/sample_multiturn.wav");
    let multi_ref_path = model_dir.join("examples/reference_chunks_multiturn_reset.jsonl");
    if multi_wav_path.is_file() && multi_ref_path.is_file() {
        let multi_ref = load_reference_rows(&multi_ref_path);
        let wav_bytes = fs::read(&multi_wav_path).expect("failed to read sample_multiturn.wav");
        let (multi_pcm, multi_sr) =
            decode_wav_mono_f32(&wav_bytes).expect("failed to decode sample_multiturn.wav");
        assert_eq!(multi_sr, SAMPLE_RATE);

        let cfg_multi = FishAtdSessionConfig::from_overrides(
            &model.config,
            Some(4),
            Some(true),
            None,
            Some(45),
            Some(50),
            Some(6),
        )
        .expect("multiturn session config");
        let mut session_m = FishAtdSessionState::new_with_config(&model.config, cfg_multi)
            .expect("multiturn session");
        let mut fed_m = 0usize;
        let mut max_m_prob_diff = 0.0f64;
        let mut max_m_logit_diff = 0.0f64;

        for (k, ref_row) in multi_ref.iter().enumerate() {
            let need = chunk_available_at_samples(k);
            let playing = ref_row.state == STATE_PLAYING;
            let out = session_m
                .step(&mut model, &multi_pcm[fed_m..need], playing)
                .unwrap_or_else(|e| panic!("multiturn chunk {k} step failed: {e}"));
            fed_m = need;
            assert_eq!(out.chunk, ref_row.chunk);
            assert_eq!(out.engine_chunk, ref_row.engine_chunk);
            assert_eq!(out.ctx_chunk, ref_row.ctx_chunk);
            assert_eq!(out.state, ref_row.state);
            assert_eq!(
                out.raw_token, ref_row.raw,
                "multiturn chunk {k} raw mismatch"
            );
            assert_eq!(
                out.aggregated_token, ref_row.aggregated,
                "multiturn chunk {k} aggregated mismatch"
            );
            assert_eq!(
                out.decoded_token, ref_row.decoded,
                "multiturn chunk {k} decoded mismatch"
            );
            assert_eq!(
                out.aggregator_rule, ref_row.aggregator_rule,
                "multiturn chunk {k} aggregator_rule mismatch"
            );
            assert_eq!(
                out.state_machine_rule, ref_row.state_machine_rule,
                "multiturn chunk {k} state_machine_rule mismatch"
            );
            assert_eq!(
                out.reset_due.as_ref().map(|r| r.reason.as_str()),
                ref_row.reset_reason.as_deref(),
                "multiturn chunk {k} reset_reason mismatch"
            );
            for (i, name) in out.turn_names.iter().enumerate() {
                max_m_prob_diff = max_m_prob_diff.max((out.probs[i] - ref_row.probs[name]).abs());
                max_m_logit_diff =
                    max_m_logit_diff.max((f64::from(out.logits[i]) - ref_row.logits[name]).abs());
            }
        }
        eprintln!(
            "multiturn+reset golden parity PASS: {}/{} chunks exact tokens+rules+resets, \
             max_prob_abs_diff={max_m_prob_diff:.6}, max_logit_abs_diff={max_m_logit_diff:.6}",
            multi_ref.len(),
            multi_ref.len()
        );
        assert!(
            max_m_prob_diff <= 0.05,
            "multiturn max_prob_abs_diff {max_m_prob_diff:.6} exceeded tolerance 0.05"
        );
        assert!(
            max_m_logit_diff <= 0.20,
            "multiturn max_logit_abs_diff {max_m_logit_diff:.6} exceeded tolerance 0.20"
        );
    }
}

#[test]
fn test_fish_atd_compact_embedding_file_precedence_matches_loader() {
    use mlx_core::array::{DType, MxArray};
    use mlx_core::models::fish_atd::model::test_hooks::read_dense_embedding_rows_from_safetensors;
    use mlx_core::utils::safetensors::save_safetensors;

    let base = std::env::temp_dir().join(format!(
        "fish_atd_emb_precedence_{}_{}",
        std::process::id(),
        uuid::Uuid::new_v4()
    ));
    fs::create_dir_all(&base).expect("create temp dir");

    const VOCAB: i64 = 8;
    const HIDDEN: i64 = 4;
    let needed_ids = [1i32, 4, 7];
    let embed_key = "model.language_model.embed_tokens.weight";

    let make_rows = |base_val: f32| -> MxArray {
        let mut data = Vec::with_capacity((VOCAB * HIDDEN) as usize);
        for r in 0..VOCAB {
            for c in 0..HIDDEN {
                data.push(base_val + (r as f32) * 0.01 + (c as f32) * 0.001);
            }
        }
        MxArray::from_float32(&data, &[VOCAB, HIDDEN]).expect("from_float32")
    };
    let expected_rows = |base_val: f32| -> Vec<f32> {
        let mut out = Vec::with_capacity(needed_ids.len() * HIDDEN as usize);
        for &r in &needed_ids {
            for c in 0..HIDDEN {
                out.push(base_val + (r as f32) * 0.01 + (c as f32) * 0.001);
            }
        }
        out
    };

    // Write a stale `model.safetensors.index.json` pointing at a stale shard (-9.0)
    // alongside a single-file `weights.safetensors` (+1.5). `load_all_safetensors`
    // loads `weights.safetensors`, so compact row reading MUST match it and NEVER
    // read the stale indexed shard.
    let stale_shard = "model-00001-of-00001.safetensors";
    {
        let mut stale_tensors = HashMap::from([(embed_key.to_string(), make_rows(-9.0))]);
        save_safetensors(base.join(stale_shard), &mut stale_tensors, None)
            .expect("write stale shard");
    }
    fs::write(
        base.join("model.safetensors.index.json"),
        json!({
            "metadata": { "total_size": VOCAB * HIDDEN * 4 },
            "weight_map": {
                embed_key: stale_shard
            }
        })
        .to_string(),
    )
    .expect("write stale index");
    {
        let mut weights_tensors = HashMap::from([(embed_key.to_string(), make_rows(1.5))]);
        save_safetensors(base.join("weights.safetensors"), &mut weights_tensors, None)
            .expect("write weights.safetensors");
    }

    // Both explicit `embed_key` and candidate fallback (`None`) must read `weights.safetensors`.
    for key_opt in [Some(embed_key), None] {
        let arr = read_dense_embedding_rows_from_safetensors(
            &base,
            key_opt,
            &needed_ids,
            VOCAB,
            HIDDEN,
            DType::Float32,
        )
        .expect("read compact rows from weights.safetensors")
        .expect("expected direct read hit from weights.safetensors");
        assert_eq!(
            arr.shape().unwrap().as_ref(),
            &[needed_ids.len() as i64, HIDDEN]
        );
        assert_eq!(
            arr.to_float32_vec().unwrap(),
            expected_rows(1.5),
            "weights.safetensors (1.5) must win over stale index + shard (-9.0) for key={key_opt:?}"
        );
    }

    // Remove `weights.safetensors` and add `model.safetensors` (+2.5):
    // `model.safetensors` must still win over the stale index + shard (-9.0).
    fs::remove_file(base.join("weights.safetensors")).expect("remove weights.safetensors");
    {
        let mut model_tensors = HashMap::from([(embed_key.to_string(), make_rows(2.5))]);
        save_safetensors(base.join("model.safetensors"), &mut model_tensors, None)
            .expect("write model.safetensors");
    }
    let arr_model = read_dense_embedding_rows_from_safetensors(
        &base,
        Some(embed_key),
        &needed_ids,
        VOCAB,
        HIDDEN,
        DType::Float32,
    )
    .expect("read compact rows from model.safetensors")
    .expect("expected direct read hit from model.safetensors");
    assert_eq!(arr_model.to_float32_vec().unwrap(), expected_rows(2.5));

    // Sharded mode: later shard (`model-00002-of-00002.safetensors`, +3.5) overwrites
    // earlier shard (`model-00001-of-00002.safetensors`, -9.0) via `params.extend`,
    // even when `model.safetensors.index.json` still points at shard 1.
    fs::remove_file(base.join("model.safetensors")).expect("remove model.safetensors");
    fs::remove_file(base.join(stale_shard)).expect("remove stale 1-of-1 shard");
    {
        let mut s1 = HashMap::from([(embed_key.to_string(), make_rows(-9.0))]);
        save_safetensors(base.join("model-00001-of-00002.safetensors"), &mut s1, None)
            .expect("write shard 1");
    }
    {
        let mut s2 = HashMap::from([(embed_key.to_string(), make_rows(3.5))]);
        save_safetensors(base.join("model-00002-of-00002.safetensors"), &mut s2, None)
            .expect("write shard 2");
    }
    fs::write(
        base.join("model.safetensors.index.json"),
        json!({
            "weight_map": {
                embed_key: "model-00001-of-00002.safetensors"
            }
        })
        .to_string(),
    )
    .expect("update stale index");

    let arr_sharded = read_dense_embedding_rows_from_safetensors(
        &base,
        Some(embed_key),
        &needed_ids,
        VOCAB,
        HIDDEN,
        DType::Float32,
    )
    .expect("read compact rows from shards")
    .expect("expected direct read hit from shard 2");
    assert_eq!(
        arr_sharded.to_float32_vec().unwrap(),
        expected_rows(3.5),
        "later shard must win over earlier shard matching params.extend"
    );

    // If shard 2 does not contain the embedding key, reverse scan skips it and reads shard 1.
    {
        let mut s2_other = HashMap::from([(
            "other.weight".to_string(),
            MxArray::ones(&[2, 2], Some(DType::Float32)).unwrap(),
        )]);
        save_safetensors(
            base.join("model-00002-of-00002.safetensors"),
            &mut s2_other,
            None,
        )
        .expect("overwrite shard 2 without embed key");
    }
    let arr_shard1 = read_dense_embedding_rows_from_safetensors(
        &base,
        Some(embed_key),
        &needed_ids,
        VOCAB,
        HIDDEN,
        DType::Float32,
    )
    .expect("read compact rows from shard 1")
    .expect("expected direct read hit from shard 1");
    assert_eq!(arr_shard1.to_float32_vec().unwrap(), expected_rows(-9.0));

    // Explicit `embed_key` disambiguates when a file contains multiple candidate keys.
    {
        let mut multi = HashMap::from([
            ("model.embed_tokens.weight".to_string(), make_rows(-4.0)),
            (embed_key.to_string(), make_rows(5.25)),
        ]);
        save_safetensors(base.join("weights.safetensors"), &mut multi, None)
            .expect("write multi-key weights.safetensors");
    }
    let arr_exact_a = read_dense_embedding_rows_from_safetensors(
        &base,
        Some("model.embed_tokens.weight"),
        &needed_ids,
        VOCAB,
        HIDDEN,
        DType::Float32,
    )
    .expect("read model.embed_tokens.weight")
    .expect("expected exact key match");
    assert_eq!(arr_exact_a.to_float32_vec().unwrap(), expected_rows(-4.0));
    let arr_exact_b = read_dense_embedding_rows_from_safetensors(
        &base,
        Some(embed_key),
        &needed_ids,
        VOCAB,
        HIDDEN,
        DType::Float32,
    )
    .expect("read model.language_model.embed_tokens.weight")
    .expect("expected exact key match");
    assert_eq!(arr_exact_b.to_float32_vec().unwrap(), expected_rows(5.25));

    let _ = fs::remove_dir_all(&base);
}
