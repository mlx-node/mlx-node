use mlx_core::engine::types::ChatConfig;
use mlx_core::tokenizer::prefix_breakpoints::*;
use mlx_core::tokenizer::{
    ChatMessage, FunctionDefinition, FunctionParameters, Qwen3Tokenizer, ToolCall, ToolDefinition,
};
use mlx_core::tools::inkling::MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS;
use napi::bindgen_prelude::Uint8Array;
use tokenizers::{
    AddedToken, Tokenizer, normalizers::unicode::NFC, pre_tokenizers::byte_level::ByteLevel,
};

const QWEN38_TEMPLATE: &str =
    include_str!("../../../../mlx-core/src/tokenizer/fixtures/qwen3.8-27b/chat_template.jinja");
const QWEN36_TEMPLATE: &str =
    include_str!("../../../../mlx-core/src/tokenizer/fixtures/qwen3.6-27b/chat_template.jinja");
const NEMOTRON_TEMPLATE: &str = include_str!(
    "../../../../mlx-core/src/tokenizer/fixtures/nemotron-3.5-lightning-58933db77d30.jinja"
);
const DEEPSEEK_V41_TEMPLATE: &str =
    include_str!("../../../../mlx-core/src/tokenizer/fixtures/hf/deepseek-v4.1-06cada875e3a.jinja");

/// Minimal Gemma4-like template supporting `developer` + `system` roles,
/// `<|turn>` markers, and multimodal audio/text content parts.
const GEMMA4_LIKE_TEMPLATE: &str = r#"{%- if messages and messages[0].role in ['system', 'developer'] or tools -%}
{{- '<|turn>system\n' -}}
{%- if messages and messages[0].role in ['system', 'developer'] -%}{{- messages[0].content | trim -}}{%- endif -%}
{%- if tools -%}{{- '\n' ~ (tools | tojson) -}}{%- endif -%}
{{- '<turn|>\n' -}}
{%- endif -%}
{%- for message in messages -%}
{%- if not (loop.first and message.role in ['system', 'developer']) -%}
{%- set role = 'system' if message.role == 'developer' else message.role -%}
{{- '<|turn>' ~ role ~ '\n' -}}
{%- if message.content is string -%}
{{- message.content | trim -}}
{%- else -%}
{%- for item in message.content -%}
{%- if item.type == 'audio' -%}{{- '<|audio|>' -}}{%- elif item.type == 'text' -%}{{- item.text | trim -}}{%- endif -%}
{%- endfor -%}
{%- endif -%}
{{- '<turn|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|turn>model\n' -}}{%- endif -%}"#;

/// Build a ByteLevel BPE tokenizer matching Qwen3.5/3.6/3.8's pipeline
/// (`NFC` normalizer + `ByteLevel` pre-tokenizer/post-processor with
/// `trim_offsets: false` + real added special tokens and optional BPE merges).
fn build_bpe_tokenizer(template: &str, extra_merges: &[(&str, &str)]) -> Qwen3Tokenizer {
    let mut vocab: serde_json::Map<String, serde_json::Value> = ByteLevel::alphabet()
        .into_iter()
        .enumerate()
        .map(|(id, c)| (c.to_string(), serde_json::json!(id)))
        .collect();
    let mut next_id = vocab.len();
    let mut merges: Vec<serde_json::Value> = Vec::new();
    for &(a, b) in extra_merges {
        let merged = format!("{a}{b}");
        if !vocab.contains_key(&merged) {
            vocab.insert(merged, serde_json::json!(next_id));
            next_id += 1;
        }
        merges.push(serde_json::json!([a, b]));
    }

    let model: tokenizers::models::bpe::BPE = serde_json::from_str(
        &serde_json::json!({
            "type": "BPE",
            "vocab": vocab,
            "merges": merges,
        })
        .to_string(),
    )
    .unwrap();

    let mut tok = Tokenizer::new(model);
    tok.with_normalizer(Some(NFC)).unwrap();
    tok.with_pre_tokenizer(Some(ByteLevel::new(false, true, false)));
    tok.with_post_processor(Some(ByteLevel::new(false, false, false)));
    tok.with_decoder(Some(ByteLevel::default()));
    tok.add_special_tokens([
        AddedToken::from("<|im_start|>", true),
        AddedToken::from("<|im_end|>", true),
        AddedToken::from("<|endoftext|>", true),
        AddedToken::from("<think>", true),
        AddedToken::from("</think>", true),
        AddedToken::from("<|turn>", true),
        AddedToken::from("<turn|>", true),
        AddedToken::from("<｜begin▁of▁sentence｜>", true),
        AddedToken::from("<｜System｜>", true),
        AddedToken::from("<｜User｜>", true),
        AddedToken::from("<｜Assistant｜>", true),
    ])
    .unwrap();

    Qwen3Tokenizer::from_tokenizer(tok, Some(template.to_string())).unwrap()
}

fn msg(role: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: role.to_string(),
        content: content.to_string(),
        tool_calls: None,
        tool_call_id: None,
        is_error: None,
        reasoning_content: None,
        thinking_enabled: None,
        images: None,
        audio: None,
    }
}

fn sample_tool(name: &str, desc: &str) -> ToolDefinition {
    ToolDefinition {
        r#type: "function".to_string(),
        function: FunctionDefinition {
            name: name.to_string(),
            description: Some(desc.to_string()),
            parameters: Some(FunctionParameters {
                r#type: "object".to_string(),
                properties: Some(r#"{"path": {"type": "string"}}"#.to_string()),
                required: Some(vec!["path".to_string()]),
            }),
        },
    }
}

fn config_with_tools(tools: Vec<ToolDefinition>) -> ChatConfig {
    ChatConfig {
        tools: Some(tools),
        ..Default::default()
    }
}

#[test]
fn special_token_offsets_and_byte_offset_to_token_count() {
    let tok = build_bpe_tokenizer(QWEN38_TEMPLATE, &[]);
    let text = "<|im_start|>system\nhello<|im_end|>\n<|im_start|>user\nworld<|im_end|>\n";
    let encoding =
        Qwen3Tokenizer::encode_internal(tok.inner_tokenizer_arc(), text, Some(false)).unwrap();
    let ids = encoding.get_ids();
    let offsets = encoding.get_offsets();
    let im_start_id = tok.inner().token_to_id("<|im_start|>").unwrap();
    let im_end_id = tok.inner().token_to_id("<|im_end|>").unwrap();

    // HF `tokenizers` assigns real original UTF-8 byte spans to added
    // special tokens matched in the input string (not `(0, 0)`).
    assert_eq!(ids[0], im_start_id);
    assert_eq!(offsets[0], (0, "<|im_start|>".len()));
    let first_end_idx = ids.iter().position(|&id| id == im_end_id).unwrap();
    let first_end_byte = text.find("<|im_end|>").unwrap();
    assert_eq!(
        offsets[first_end_idx],
        (first_end_byte, first_end_byte + "<|im_end|>".len())
    );

    let user_content_byte = text.find("world").unwrap();
    let tok_count = byte_offset_to_token_count(offsets, user_content_byte);
    assert_eq!(
        tok.decode_sync(&ids[..tok_count], false).unwrap(),
        &text[..user_content_byte]
    );
    assert_eq!(
        tok.decode_sync(&ids[tok_count..], false).unwrap(),
        &text[user_content_byte..]
    );

    // Synthetic offset edge cases:
    // 1. Leading BOS (0, 0), mid-sequence zeroed special (0, 0), trailing EOS (0, 0).
    let with_zero_specials = [(0, 0), (0, 5), (5, 10), (0, 0), (20, 25), (25, 30), (0, 0)];
    assert_eq!(byte_offset_to_token_count(&with_zero_specials, 0), 0);
    assert_eq!(byte_offset_to_token_count(&with_zero_specials, 5), 2);
    // Right at `end == 10`, the immediately following `(0, 0)` starts at/after byte 10 -> excluded.
    assert_eq!(byte_offset_to_token_count(&with_zero_specials, 10), 3);
    // Past byte 10 (at byte 20), the mid-sequence `(0, 0)` covering 10..20 is included.
    assert_eq!(byte_offset_to_token_count(&with_zero_specials, 20), 4);
    assert_eq!(byte_offset_to_token_count(&with_zero_specials, 25), 5);
    // Trailing EOS `(0, 0)` after `last_end == 30` is excluded.
    assert_eq!(byte_offset_to_token_count(&with_zero_specials, 30), 6);

    // 2. Straddling token `(10, 12)` across `byte_pos == 11` is excluded.
    let straddling = [(0, 10), (10, 12), (12, 16)];
    assert_eq!(byte_offset_to_token_count(&straddling, 11), 1);
    assert_eq!(byte_offset_to_token_count(&straddling, 12), 2);

    // 3. Multi-token byte-fallback sharing the same span `(10, 12)`.
    let byte_fallback = [(0, 10), (10, 12), (10, 12), (12, 15)];
    assert_eq!(byte_offset_to_token_count(&byte_fallback, 10), 1);
    assert_eq!(byte_offset_to_token_count(&byte_fallback, 12), 3);

    // 4. Trimmed zero-width space tokens `(10, 10)` before vs `(11, 11)` after `byte_pos = 10`.
    let trimmed_spaces = [(0, 9), (10, 10), (11, 11), (11, 15)];
    assert_eq!(byte_offset_to_token_count(&trimmed_spaces, 10), 2);

    // 5. Non-monotonic earlier offset does not corrupt left-to-right scan.
    let non_monotonic = [(0, 10), (8, 9), (10, 15), (15, 20)];
    assert_eq!(byte_offset_to_token_count(&non_monotonic, 15), 3);
}

#[test]
fn portato_four_user_layout_qwen38_and_qwen36_real_threshold() {
    for (label, template) in [("qwen3.8", QWEN38_TEMPLATE), ("qwen3.6", QWEN36_TEMPLATE)] {
        let tok = build_bpe_tokenizer(template, &[]);
        let tools = vec![sample_tool(
            "read_file",
            &format!("Read a file from disk. {}", "D".repeat(400)),
        )];
        let cfg = config_with_tools(tools);

        // Real >= 2048-token preamble and >= 2048-token gap between BP1 and BP2.
        let sys = format!("You are a coding assistant. {}", "S".repeat(1600));
        let u0_repo_a = format!(
            "<user_info>Workspace Path: /repo/a {}</user_info>",
            "A".repeat(700)
        );
        let u0_repo_b = format!(
            "<user_info>Workspace Path: /repo/b {}</user_info>",
            "B".repeat(700)
        );
        let u1_skills = format!("<skills>{}</skills>", "K".repeat(900));
        let u2_mcp = format!("<mcp>{}</mcp>", "M".repeat(700));
        let u3_query_a = "<user_query>How do you want to polish this pr?</user_query>";
        let u3_query_b = "<user_query>Fix clippy</user_query>";

        let turn1_a = vec![
            msg("system", &sys),
            msg("user", &u0_repo_a),
            msg("user", &u1_skills),
            msg("user", &u2_mcp),
            msg("user", u3_query_a),
        ];
        let turn1_diff_repo = vec![
            msg("system", &sys),
            msg("user", &u0_repo_b),
            msg("user", &u1_skills),
            msg("user", &u2_mcp),
            msg("user", u3_query_a),
        ];
        let turn1_diff_query = vec![
            msg("system", &sys),
            msg("user", &u0_repo_a),
            msg("user", &u1_skills),
            msg("user", &u2_mcp),
            msg("user", u3_query_b),
        ];

        let expected_ids = tok
            .apply_chat_template_with_config(&turn1_a, true, &cfg, false)
            .unwrap();
        let (ids_a, bps_a) = tok
            .apply_chat_template_with_breakpoints(&turn1_a, true, &cfg, false)
            .unwrap();
        assert_eq!(ids_a, expected_ids, "{label}: bit-exact token parity");
        assert_eq!(
            bps_a.len(),
            2,
            "{label}: expected [BP1, BP2], got {bps_a:?}"
        );
        let bp1 = bps_a[0] as usize;
        let bp2 = bps_a[1] as usize;
        assert!(
            bp1 >= MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS,
            "{label}: bp1={bp1}"
        );
        assert!(
            bp2 - bp1 >= MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS,
            "{label}: bp2-bp1={}",
            bp2 - bp1
        );
        assert!(bp2 < ids_a.len(), "{label}: bp2 < total");

        // Decode checks: BP1 sits immediately before u0; BP2 immediately before u3.
        let after_bp1 = tok.decode_sync(&ids_a[bp1..], false).unwrap();
        assert!(
            after_bp1.starts_with("<user_info>Workspace Path: /repo/a"),
            "{label}: suffix after BP1 was {:?}",
            &after_bp1[..after_bp1.len().min(60)]
        );
        let before_bp1 = tok.decode_sync(&ids_a[..bp1], false).unwrap();
        assert!(
            before_bp1.ends_with("<|im_start|>user\n"),
            "{label}: prefix before BP1 ended with {:?}",
            &before_bp1[before_bp1.len().saturating_sub(40)..]
        );
        let after_bp2 = tok.decode_sync(&ids_a[bp2..], false).unwrap();
        assert!(
            after_bp2.starts_with(u3_query_a),
            "{label}: suffix after BP2 was {:?}",
            &after_bp2[..after_bp2.len().min(60)]
        );

        // Cross-repo prefix invariance at BP1.
        let (ids_diff_repo, bps_diff_repo) = tok
            .apply_chat_template_with_breakpoints(&turn1_diff_repo, true, &cfg, false)
            .unwrap();
        assert_eq!(bps_diff_repo[0] as usize, bp1, "{label}: BP1 cross-repo");
        assert_eq!(
            &ids_a[..bp1],
            &ids_diff_repo[..bp1],
            "{label}: tokens[..BP1] must match across different u0"
        );
        assert_ne!(
            ids_a[bp1..],
            ids_diff_repo[bp1..],
            "{label}: tokens after BP1 must diverge for different u0"
        );

        // Cross-session query invariance at BP2.
        let (ids_diff_query, bps_diff_query) = tok
            .apply_chat_template_with_breakpoints(&turn1_diff_query, true, &cfg, false)
            .unwrap();
        assert_eq!(bps_diff_query, bps_a, "{label}: [BP1, BP2] cross-query");
        assert_eq!(
            &ids_a[..bp2],
            &ids_diff_query[..bp2],
            "{label}: tokens[..BP2] must match across different u3"
        );
        assert_ne!(
            ids_a[bp2..],
            ids_diff_query[bp2..],
            "{label}: tokens after BP2 must diverge for different u3"
        );

        // Turn 1 vs Turn 2 (and multi-step tool turn) invariance — both preserve_thinking=false and true.
        for preserve_thinking in [false, true] {
            let mut turn2 = turn1_a.clone_messages_for_test();
            turn2.push(ChatMessage {
                reasoning_content: Some("Let me inspect the PR.".to_string()),
                tool_calls: Some(vec![ToolCall {
                    id: Some("call_1".to_string()),
                    name: "read_file".to_string(),
                    arguments: r#"{"path": "Cargo.toml"}"#.to_string(),
                }]),
                ..msg("assistant", "")
            });
            turn2.push(ChatMessage {
                tool_call_id: Some("call_1".to_string()),
                ..msg("tool", "[package]\nname = \"mlx-core\"")
            });
            turn2.push(ChatMessage {
                reasoning_content: Some("All clear.".to_string()),
                ..msg("assistant", "I checked Cargo.toml.")
            });
            turn2.push(msg("user", "Now run clippy."));

            let expected_t2 = tok
                .apply_chat_template_with_config(&turn2, true, &cfg, preserve_thinking)
                .unwrap();
            let (ids_t2, bps_t2) = tok
                .apply_chat_template_with_breakpoints(&turn2, true, &cfg, preserve_thinking)
                .unwrap();
            assert_eq!(ids_t2, expected_t2, "{label}: Turn 2 parity");
            assert_eq!(
                bps_t2, bps_a,
                "{label} preserve_thinking={preserve_thinking}: Turn 2 must keep exact [BP1, BP2]"
            );
            assert_eq!(&ids_t2[..bp2], &ids_a[..bp2]);
        }
    }
}

#[test]
fn spacing_and_threshold_filtering_rules() {
    let tok = build_bpe_tokenizer(QWEN38_TEMPLATE, &[]);
    let cfg = ChatConfig::default();

    // 1. BP2 - BP1 < min_tokens -> keep BP1, drop BP2 (tested at real 2048 threshold).
    let close = vec![
        msg("system", &"S".repeat(2200)),
        msg("user", &"U".repeat(400)),
        msg("user", "Final query"),
    ];
    let (ids_close, bps_close) = tok
        .apply_chat_template_with_breakpoints(&close, true, &cfg, false)
        .unwrap();
    assert_eq!(bps_close.len(), 1, "BP2 within 2048 of BP1 must be dropped");
    assert!(bps_close[0] as usize >= MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS);
    assert!(
        tok.decode_sync(&ids_close[bps_close[0] as usize..], false)
            .unwrap()
            .starts_with("UUUU")
    );

    // Verify with smaller min_tokens=100 that BOTH BP1 and BP2 exist for the same prompt.
    let (_, bps_both) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&close, true, &cfg, false, 100)
        .unwrap();
    assert_eq!(bps_both.len(), 2);
    assert_eq!(bps_both[0], bps_close[0]);
    assert!(bps_both[1] - bps_both[0] < MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS as u32);

    // 2. BP1 < min_tokens while BP2 >= min_tokens -> drop BP1, keep ONLY BP2.
    let short_sys_long_u0 = vec![
        msg("system", "Short sys."),
        msg("user", &"L".repeat(2200)),
        msg("user", "Task."),
    ];
    let (ids_s, bps_s) = tok
        .apply_chat_template_with_breakpoints(&short_sys_long_u0, true, &cfg, false)
        .unwrap();
    assert_eq!(bps_s.len(), 1, "short BP1 must be dropped, long BP2 kept");
    let bp = bps_s[0] as usize;
    assert!(bp >= MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS);
    assert!(
        tok.decode_sync(&ids_s[bp..], false)
            .unwrap()
            .starts_with("Task.")
    );

    // 3. Short prompt (tokens.len() <= min_tokens) -> fast path returns empty.
    let short = vec![msg("system", "Short"), msg("user", "Hi")];
    let (ids_short, bps_short) = tok
        .apply_chat_template_with_breakpoints(&short, true, &cfg, false)
        .unwrap();
    assert_eq!(
        ids_short,
        tok.apply_chat_template_with_config(&short, true, &cfg, false)
            .unwrap()
    );
    assert!(bps_short.is_empty());
}

#[test]
fn edge_cases_empty_collision_single_user_no_sys_media_and_tool_calls() {
    let tok = build_bpe_tokenizer(QWEN38_TEMPLATE, &[]);
    let cfg = ChatConfig::default();

    // 1. Empty user content (both u0 empty and u1 empty) + whitespace-only user content.
    for (u0, u1) in [
        ("", "non-empty"),
        ("   \n\t ", "non-empty"),
        ("prefix_content_1234567890", ""),
        ("prefix_content_1234567890", "   "),
    ] {
        let msgs = vec![
            msg("system", &"S".repeat(60)),
            msg("user", u0),
            msg("user", u1),
        ];
        let (ids, bps) = tok
            .apply_chat_template_with_breakpoints_with_min_tokens(&msgs, true, &cfg, false, 10)
            .unwrap();
        assert_eq!(
            ids,
            tok.apply_chat_template_with_config(&msgs, true, &cfg, false)
                .unwrap()
        );
        assert!(
            !bps.is_empty(),
            "empty/ws user content ({u0:?}, {u1:?}) should still extract breakpoints"
        );
        let bp1 = bps[0] as usize;
        let prefix = tok.decode_sync(&ids[..bp1], false).unwrap();
        assert!(prefix.ends_with("<|im_start|>user\n"), "prefix={prefix:?}");
        if bps.len() == 2 {
            let bp2 = bps[1] as usize;
            let prefix2 = tok.decode_sync(&ids[..bp2], false).unwrap();
            assert!(
                prefix2.ends_with("<|im_start|>user\n"),
                "prefix2={prefix2:?}"
            );
            assert!(
                tok.decode_sync(&ids[bp2..], false)
                    .unwrap()
                    .starts_with(u1.trim())
            );
        }
    }

    // 2. Sentinel collision: prompt already contains `__MLX_PREFIX_BP_SENTINEL_0__`
    //    and leading messages start with X / Y / whitespace+X / `<|im_start|>X`.
    let collision_msgs = vec![
        msg(
            "system",
            &format!("sys __MLX_PREFIX_BP_SENTINEL_0__ {}", "S".repeat(80)),
        ),
        msg(
            "user",
            &format!(
                "   <|im_start|>X__MLX_PREFIX_BP_SENTINEL_0__ {}",
                "U".repeat(80)
            ),
        ),
        msg("user", "Y__MLX_PREFIX_BP_SENTINEL_0__ query"),
    ];
    let (ids_col, bps_col) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(
            &collision_msgs,
            true,
            &cfg,
            false,
            10,
        )
        .unwrap();
    assert_eq!(
        bps_col.len(),
        2,
        "sentinel collision must advance salt and keep both BPs"
    );
    assert!(
        tok.decode_sync(&ids_col[bps_col[0] as usize..], false)
            .unwrap()
            .starts_with("X__MLX_PREFIX_BP_SENTINEL_0__")
    );
    assert!(
        tok.decode_sync(&ids_col[bps_col[1] as usize..], false)
            .unwrap()
            .starts_with("Y__MLX_PREFIX_BP_SENTINEL_0__")
    );

    // 3. Single user message (Turn 1 and Turn 2): ONLY BP1, NO BP2.
    let single_t1 = vec![msg("system", &"S".repeat(80)), msg("user", &"U".repeat(80))];
    let (_, bps_s1) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&single_t1, true, &cfg, false, 10)
        .unwrap();
    assert_eq!(bps_s1.len(), 1);

    let single_t2 = vec![
        msg("system", &"S".repeat(80)),
        msg("user", &"U".repeat(80)),
        msg("assistant", "Reply."),
        msg("user", "Follow up."),
    ];
    let (_, bps_s2) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&single_t2, true, &cfg, false, 10)
        .unwrap();
    assert_eq!(bps_s2, bps_s1, "single-user Turn 2 must emit ONLY BP1");

    // 4. No system & no tools:
    //    - single user -> []
    //    - two users -> ONLY BP2 (no BP1)
    let no_sys_1 = vec![msg("user", &"U".repeat(80))];
    let (_, bps_ns1) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&no_sys_1, true, &cfg, false, 10)
        .unwrap();
    assert!(
        bps_ns1.is_empty(),
        "no system & no tools & 1 user -> no breakpoints"
    );

    let no_sys_2 = vec![msg("user", &"U".repeat(80)), msg("user", "Second question")];
    let (ids_ns2, bps_ns2) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&no_sys_2, true, &cfg, false, 10)
        .unwrap();
    assert_eq!(
        bps_ns2.len(),
        1,
        "no system & no tools & 2 users -> ONLY BP2"
    );
    assert!(
        tok.decode_sync(&ids_ns2[bps_ns2[0] as usize..], false)
            .unwrap()
            .starts_with("Second question")
    );

    // 5. Tools WITHOUT a system message -> BP1 (after tools) + BP2!
    let tools_cfg = config_with_tools(vec![sample_tool("lookup", &"D".repeat(80))]);
    let (ids_tw, bps_tw) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(
            &no_sys_2, true, &tools_cfg, false, 10,
        )
        .unwrap();
    assert_eq!(
        bps_tw.len(),
        2,
        "tools with no system message must emit BP1 + BP2"
    );
    assert!(
        tok.decode_sync(&ids_tw[bps_tw[0] as usize..], false)
            .unwrap()
            .starts_with("UUUU")
    );
    assert!(
        tok.decode_sync(&ids_tw[bps_tw[1] as usize..], false)
            .unwrap()
            .starts_with("Second question")
    );

    // 6. Media messages (images or audio):
    //    - Pure-text leading system prefix + media in later user messages emits
    //      ONLY BP1 (BP2 stays disabled on media turns), with exact token parity.
    //    - Media in the leading system message itself emits empty breakpoints.
    let mut with_image = vec![
        msg("system", &"S".repeat(80)),
        msg("user", &"U".repeat(80)),
        msg("user", "Describe it"),
    ];
    with_image[2].images = Some(vec![Uint8Array::new(vec![1, 2, 3, 4])]);
    let (ids_img, bps_img) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&with_image, true, &cfg, false, 10)
        .unwrap();
    assert_eq!(
        ids_img,
        tok.apply_chat_template_with_config(&with_image, true, &cfg, false)
            .unwrap()
    );
    assert_eq!(
        bps_img.len(),
        1,
        "image turn with pure-text system prompt must emit only BP1 (not BP2): {bps_img:?}"
    );
    assert!(
        tok.decode_sync(&ids_img[bps_img[0] as usize..], false)
            .unwrap()
            .starts_with("UUUU"),
        "BP1 on image turn must align before the first user message"
    );

    let mut sys_with_image = vec![msg("system", &"S".repeat(80)), msg("user", "Describe it")];
    sys_with_image[0].images = Some(vec![Uint8Array::new(vec![1, 2, 3, 4])]);
    let (_, bps_sys_img) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(
            &sys_with_image,
            true,
            &cfg,
            false,
            10,
        )
        .unwrap();
    assert!(
        bps_sys_img.is_empty(),
        "system message containing image must return empty breakpoints"
    );

    let audio_tok = build_bpe_tokenizer(GEMMA4_LIKE_TEMPLATE, &[]);
    let mut with_audio = vec![
        msg("system", &"S".repeat(80)),
        msg("user", &"U".repeat(80)),
        msg("user", "Transcribe it"),
    ];
    with_audio[1].audio = Some(vec![Uint8Array::new(vec![5, 6, 7, 8])]);
    let (ids_aud, bps_aud) = audio_tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&with_audio, true, &cfg, false, 10)
        .unwrap();
    assert_eq!(
        ids_aud,
        audio_tok
            .apply_chat_template_with_config(&with_audio, true, &cfg, false)
            .unwrap()
    );
    assert_eq!(
        bps_aud.len(),
        1,
        "audio turn with pure-text system prompt must emit only BP1: {bps_aud:?}"
    );

    let mut sys_with_audio = vec![msg("system", &"S".repeat(80)), msg("user", "Transcribe it")];
    sys_with_audio[0].audio = Some(vec![Uint8Array::new(vec![5, 6, 7, 8])]);
    let (_, bps_sys_aud) = audio_tok
        .apply_chat_template_with_breakpoints_with_min_tokens(
            &sys_with_audio,
            true,
            &cfg,
            false,
            10,
        )
        .unwrap();
    assert!(
        bps_sys_aud.is_empty(),
        "system message containing audio must return empty breakpoints"
    );

    // Empty `images: Some(vec![])` is NOT media.
    let mut empty_media = vec![
        msg("system", &"S".repeat(80)),
        msg("user", &"U".repeat(80)),
        msg("user", "Plain text"),
    ];
    empty_media[1].images = Some(vec![]);
    let (_, bps_empty_media) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&empty_media, true, &cfg, false, 10)
        .unwrap();
    assert_eq!(bps_empty_media.len(), 2);

    // 7. Leading user message with `tool_calls` stops `leading_user_count`.
    let mut user_with_tc = vec![
        msg("system", &"S".repeat(80)),
        msg("user", &"U".repeat(80)),
        msg("user", "second"),
    ];
    user_with_tc[2].tool_calls = Some(vec![ToolCall {
        id: Some("c1".to_string()),
        name: "f".to_string(),
        arguments: "{}".to_string(),
    }]);
    let (_, bps_tc) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&user_with_tc, true, &cfg, false, 10)
        .unwrap();
    assert_eq!(
        bps_tc.len(),
        1,
        "user message with tool_calls must not count as leading user"
    );
}

#[test]
fn other_templates_nemotron_deepseek_gemma4_and_straddling_bpe_merge() {
    // 1. Nemotron-3.5-lightning (no `|trim` on user content!) + BPE merge `("\n", "\n")` -> `"ĊĊ"`.
    //    When u0 starts with `\n`, the template's trailing `\n` after `user` merges with u0's
    //    leading `\n` into a single token straddling `byte_pos`. `byte_offset_to_token_count`
    //    must exclude that straddling token so `tokens[..BP1]` is STILL a strict prefix of a
    //    second prompt whose u0 starts with `"World"`!
    let nemotron_tok = build_bpe_tokenizer(NEMOTRON_TEMPLATE, &[("Ċ", "Ċ")]);
    let cfg = ChatConfig::default();
    let m_newline = vec![
        msg("system", &"S".repeat(80)),
        msg("user", "\nHello from repo A"),
    ];
    let m_plain = vec![
        msg("system", &"S".repeat(80)),
        msg("user", "World from repo B"),
    ];
    let (ids_nl, bps_nl) = nemotron_tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&m_newline, true, &cfg, false, 10)
        .unwrap();
    let (ids_pl, _) = nemotron_tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&m_plain, true, &cfg, false, 10)
        .unwrap();
    assert_eq!(bps_nl.len(), 1);
    let bp1_nl = bps_nl[0] as usize;
    assert_eq!(
        &ids_nl[..bp1_nl],
        &ids_pl[..bp1_nl],
        "straddling \\n\\n token must be excluded from BP1 so cross-prompt prefix still matches"
    );

    // Post-user system message closes consecutive leading users on Nemotron -> ONLY BP1.
    let post_sys = vec![
        msg("system", &"S".repeat(80)),
        msg("user", &"U".repeat(80)),
        msg("system", "Late reminder"),
        msg("user", "Follow up"),
    ];
    let (_, bps_post_sys) = nemotron_tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&post_sys, true, &cfg, false, 10)
        .unwrap();
    assert_eq!(bps_post_sys.len(), 1);

    // 2. DeepSeek-V4.1 merges consecutive leading users into one `<｜User｜>` turn joined by `\n\n`.
    let ds_tok = build_bpe_tokenizer(DEEPSEEK_V41_TEMPLATE, &[]);
    let ds_msgs = vec![
        msg("system", &"S".repeat(80)),
        msg("user", &format!("info {}", "I".repeat(80))),
        msg("user", &format!("skills {}", "K".repeat(80))),
        msg("user", "Final DeepSeek query"),
    ];
    let (ids_ds, bps_ds) = ds_tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&ds_msgs, true, &cfg, false, 10)
        .unwrap();
    assert_eq!(
        ids_ds,
        ds_tok
            .apply_chat_template_with_config(&ds_msgs, true, &cfg, false)
            .unwrap()
    );
    assert_eq!(
        bps_ds.len(),
        2,
        "DeepSeek-V4.1 merged leading users must still find BP1 + BP2"
    );
    assert!(
        ds_tok
            .decode_sync(&ids_ds[bps_ds[0] as usize..], false)
            .unwrap()
            .starts_with("info III")
    );
    assert!(
        ds_tok
            .decode_sync(&ids_ds[bps_ds[1] as usize..], false)
            .unwrap()
            .starts_with("Final DeepSeek query")
    );

    // 3. Gemma4-like template with `developer` leading role.
    let gemma_tok = build_bpe_tokenizer(GEMMA4_LIKE_TEMPLATE, &[]);
    let gemma_msgs = vec![
        msg("developer", &"D".repeat(80)),
        msg("user", &format!("context {}", "C".repeat(80))),
        msg("user", "Gemma query"),
    ];
    let (ids_g, bps_g) = gemma_tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&gemma_msgs, true, &cfg, false, 10)
        .unwrap();
    assert_eq!(bps_g.len(), 2);
    assert!(
        gemma_tok
            .decode_sync(&ids_g[bps_g[0] as usize..], false)
            .unwrap()
            .starts_with("context CCC")
    );
    assert!(
        gemma_tok
            .decode_sync(&ids_g[bps_g[1] as usize..], false)
            .unwrap()
            .starts_with("Gemma query")
    );
}

#[test]
fn false_divergence_and_shadow_error_fail_open() {
    let cfg = ChatConfig::default();

    // 1. Template that branches earlier in system prompt based on user content ->
    //    `shadow[byte_pos..]` does NOT start with `sentinel`, so false divergence is rejected.
    let branching_tmpl = r#"{%- if 'SECRET' in messages[1].content -%}
{{- '<|im_start|>system\nALT_PREFIX ' ~ messages[0].content ~ '<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>system\nSTD_PREFIX ' ~ messages[0].content ~ '<|im_end|>\n' -}}
{%- endif -%}
{{- '<|im_start|>user\n' ~ messages[1].content ~ '<|im_end|>\n' -}}"#;
    let tok_branch = build_bpe_tokenizer(branching_tmpl, &[]);
    let msgs_branch = vec![
        msg("system", &"S".repeat(80)),
        msg("user", "SECRET payload"),
    ];
    let (ids_b, bps_b) = tok_branch
        .apply_chat_template_with_breakpoints_with_min_tokens(&msgs_branch, true, &cfg, false, 5)
        .unwrap();
    assert_eq!(
        ids_b,
        tok_branch
            .apply_chat_template_with_config(&msgs_branch, true, &cfg, false)
            .unwrap()
    );
    assert!(
        bps_b.is_empty(),
        "earlier false divergence must be rejected, got {bps_b:?}"
    );

    // 2. Template that raises during shadow render -> fail open, never fail the turn.
    let failing_shadow_tmpl = r#"{%- for m in messages -%}
{%- if '__MLX_PREFIX_BP_SENTINEL_' in m.content -%}
{{- raise_exception('sentinel rejected by quirky template') -}}
{%- endif -%}
{{- '<|im_start|>' ~ m.role ~ '\n' ~ m.content ~ '<|im_end|>\n' -}}
{%- endfor -%}"#;
    let tok_fail = build_bpe_tokenizer(failing_shadow_tmpl, &[]);
    let msgs_fail = vec![
        msg("system", &"S".repeat(80)),
        msg("user", &"U".repeat(80)),
        msg("user", "Question"),
    ];
    let (ids_f, bps_f) = tok_fail
        .apply_chat_template_with_breakpoints_with_min_tokens(&msgs_fail, true, &cfg, false, 10)
        .unwrap();
    assert_eq!(
        ids_f,
        tok_fail
            .apply_chat_template_with_config(&msgs_fail, true, &cfg, false)
            .unwrap()
    );
    assert!(bps_f.is_empty(), "shadow render failure must fail open");
}

#[test]
#[ignore = "requires local model cache (.cache/models or MLX_TEST_MODEL_CACHE_DIR)"]
fn real_checkpoints_offsets_and_portato_breakpoints() {
    let cache_dir = std::env::var("MLX_TEST_MODEL_CACHE_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| mlx_core_tests::mlx_core_dir().join("../../.cache/models"));
    let checkpoints = [
        "Qwen3.6-35B-A3B-nvfp4-mlx",
        "Qwen3.5-0.8B-mlx",
        "gemma-4-12b-it",
        "lfm2.5-1.2b-thinking",
    ];
    let mut tested = 0usize;
    for name in checkpoints {
        let tok_path = cache_dir.join(name).join("tokenizer.json");
        if !tok_path.exists() {
            continue;
        }
        tested += 1;
        let tok = Qwen3Tokenizer::load_from_file_sync(tok_path.to_str().unwrap()).unwrap();
        let cfg = config_with_tools(vec![sample_tool(
            "read_file",
            &"Read a workspace file and return its contents. ".repeat(120),
        )]);

        // Real BPE text (> 2048 tokens for system+tools and > 2048 tokens for u0+u1+u2).
        let sys = (0..600)
            .map(|i| format!("System rule #{i}: always verify code paths before editing. "))
            .collect::<String>();
        let u0_a = format!(
            "<user_info>Workspace Path: /repo/alpha\n{}</user_info>",
            (0..250)
                .map(|i| format!("repo_alpha_file_{i}.rs "))
                .collect::<String>()
        );
        let u0_b = format!(
            "<user_info>Workspace Path: /repo/beta\n{}</user_info>",
            (0..250)
                .map(|i| format!("repo_beta_file_{i}.rs "))
                .collect::<String>()
        );
        let u1_skills = (0..300)
            .map(|i| format!("Skill #{i}: run cargo test and inspect diagnostics. "))
            .collect::<String>();
        let u2_mcp = (0..300)
            .map(|i| format!("MCP server #{i}: schema summary and usage notes. "))
            .collect::<String>();
        let u3_a = "<user_query>How do you want to polish this pr?</user_query>";
        let u3_b = "<user_query>Fix clippy warnings</user_query>";

        let t1_a = vec![
            msg("system", &sys),
            msg("user", &u0_a),
            msg("user", &u1_skills),
            msg("user", &u2_mcp),
            msg("user", u3_a),
        ];
        let t1_b_repo = vec![
            msg("system", &sys),
            msg("user", &u0_b),
            msg("user", &u1_skills),
            msg("user", &u2_mcp),
            msg("user", u3_a),
        ];
        let t1_b_query = vec![
            msg("system", &sys),
            msg("user", &u0_a),
            msg("user", &u1_skills),
            msg("user", &u2_mcp),
            msg("user", u3_b),
        ];
        let mut t2_a = t1_a.clone_messages_for_test();
        t2_a.push(msg("assistant", "I will inspect the pull request first."));
        t2_a.push(msg("user", "Great, go ahead."));

        let expected = tok
            .apply_chat_template_with_config(&t1_a, true, &cfg, false)
            .unwrap();
        let (ids_a, bps_a) = tok
            .apply_chat_template_with_breakpoints(&t1_a, true, &cfg, false)
            .unwrap();
        assert_eq!(ids_a, expected, "{name}: bit-exact token parity");
        assert_eq!(bps_a.len(), 2, "{name}: expected [BP1, BP2], got {bps_a:?}");
        let bp1 = bps_a[0] as usize;
        let bp2 = bps_a[1] as usize;
        assert!(bp1 >= MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS);
        assert!(bp2 - bp1 >= MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS);
        assert!(bp2 < ids_a.len());

        // Verify real checkpoint `get_offsets()` spans start cleanly at u0 and u3.
        let after_bp1 = tok.decode_sync(&ids_a[bp1..], false).unwrap();
        assert!(
            after_bp1.starts_with("<user_info>Workspace Path: /repo/alpha"),
            "{name}: after_bp1 started with {:?}",
            &after_bp1[..after_bp1.len().min(60)]
        );
        let after_bp2 = tok.decode_sync(&ids_a[bp2..], false).unwrap();
        assert!(
            after_bp2.starts_with(u3_a),
            "{name}: after_bp2 started with {:?}",
            &after_bp2[..after_bp2.len().min(60)]
        );

        let (ids_repo, bps_repo) = tok
            .apply_chat_template_with_breakpoints(&t1_b_repo, true, &cfg, false)
            .unwrap();
        assert_eq!(bps_repo[0] as usize, bp1, "{name}: cross-repo BP1");
        assert_eq!(&ids_a[..bp1], &ids_repo[..bp1], "{name}: cross-repo prefix");

        let (ids_query, bps_query) = tok
            .apply_chat_template_with_breakpoints(&t1_b_query, true, &cfg, false)
            .unwrap();
        assert_eq!(bps_query, bps_a, "{name}: cross-query [BP1, BP2]");
        assert_eq!(
            &ids_a[..bp2],
            &ids_query[..bp2],
            "{name}: cross-query prefix"
        );

        let (ids_t2, bps_t2) = tok
            .apply_chat_template_with_breakpoints(&t2_a, true, &cfg, true)
            .unwrap();
        assert_eq!(bps_t2, bps_a, "{name}: Turn 2 invariance");
        assert_eq!(&ids_a[..bp2], &ids_t2[..bp2], "{name}: Turn 2 prefix");
    }
    assert!(
        tested > 0,
        "no local checkpoints found under {}",
        cache_dir.display()
    );
}

trait CloneMessagesForTest {
    fn clone_messages_for_test(&self) -> Vec<ChatMessage>;
}

#[test]
fn claude_code_single_multi_block_user_message_hint_and_cross_session_prefix_invariance() {
    use mlx_core::engine::types::PrefixBreakpointHint;

    for (label, template) in [("qwen3.8", QWEN38_TEMPLATE), ("qwen3.6", QWEN36_TEMPLATE)] {
        let tok = build_bpe_tokenizer(template, &[]);
        let sys = format!("System instructions. {}", "S".repeat(2200));
        let reminder = format!(
            "<system-reminder>CLAUDE.md workspace context 日本語🚀 {}</system-reminder>\n\n",
            "R".repeat(2200)
        );
        let query_a = "Fix the prefix breakpoint test.";
        let query_b = "Explain the scheduler lane.";

        let turn1_a = vec![
            msg("system", &sys),
            msg("user", &format!("{reminder}{query_a}")),
        ];
        let turn1_b = vec![
            msg("system", &sys),
            msg("user", &format!("{reminder}{query_b}")),
        ];
        let cfg = ChatConfig {
            prefix_breakpoint_hints: Some(vec![PrefixBreakpointHint {
                message_index: 1,
                byte_offset: reminder.len() as u32,
                priority: None,
            }]),
            ..Default::default()
        };

        let expected_a = tok
            .apply_chat_template_with_config(&turn1_a, true, &cfg, false)
            .unwrap();
        let (ids_a, bps_a) = tok
            .apply_chat_template_with_breakpoints(&turn1_a, true, &cfg, false)
            .unwrap();
        assert_eq!(ids_a, expected_a, "{label}: bit-exact token parity");
        assert_eq!(
            bps_a.len(),
            2,
            "{label}: expected [BP1, BP_hint], got {bps_a:?}"
        );
        let bp1 = bps_a[0] as usize;
        let bp_hint = bps_a[1] as usize;
        assert!(bp1 >= MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS);
        assert!(bp_hint - bp1 >= MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS);
        assert!(bp_hint < ids_a.len());
        assert!(
            tok.decode_sync(&ids_a[bp_hint..], false)
                .unwrap()
                .starts_with(query_a),
            "{label}: suffix after BP_hint must start with query_a"
        );

        // Session 2 with a different query must share exact [..BP_hint] prefix.
        let (ids_b, bps_b) = tok
            .apply_chat_template_with_breakpoints(&turn1_b, true, &cfg, false)
            .unwrap();
        assert_eq!(
            bps_b, bps_a,
            "{label}: identical [BP1, BP_hint] across queries"
        );
        assert_eq!(
            &ids_a[..bp_hint],
            &ids_b[..bp_hint],
            "{label}: tokens[..BP_hint] must match across different user queries"
        );
        assert_ne!(&ids_a[bp_hint..], &ids_b[bp_hint..]);

        // Turn 2 must preserve identical [BP1, BP_hint] and [..BP_hint] prefix.
        let mut turn2 = turn1_a.clone_messages_for_test();
        turn2.push(msg("assistant", "Done."));
        turn2.push(msg("user", "Run clippy too."));
        let (ids_t2, bps_t2) = tok
            .apply_chat_template_with_breakpoints(&turn2, true, &cfg, false)
            .unwrap();
        assert_eq!(
            ids_t2,
            tok.apply_chat_template_with_config(&turn2, true, &cfg, false)
                .unwrap()
        );
        assert_eq!(bps_t2, bps_a, "{label}: Turn 2 preserves [BP1, BP_hint]");
        assert_eq!(&ids_t2[..bp_hint], &ids_a[..bp_hint]);
    }

    // Fast-path check: NO system and NO tools, single multi-block user message ->
    // must NOT skip breakpoint extraction when `prefix_breakpoint_hints` is non-empty!
    let tok = build_bpe_tokenizer(QWEN38_TEMPLATE, &[]);
    let reminder = format!("<system-reminder>{}</system-reminder>\n", "R".repeat(2200));
    let q1 = "Question one";
    let q2 = "Question two";
    let msgs1 = vec![msg("user", &format!("{reminder}{q1}"))];
    let msgs2 = vec![msg("user", &format!("{reminder}{q2}"))];
    let cfg = ChatConfig {
        prefix_breakpoint_hints: Some(vec![PrefixBreakpointHint {
            message_index: 0,
            byte_offset: reminder.len() as u32,
            priority: None,
        }]),
        ..Default::default()
    };
    let (ids1, bps1) = tok
        .apply_chat_template_with_breakpoints(&msgs1, true, &cfg, false)
        .unwrap();
    let (ids2, bps2) = tok
        .apply_chat_template_with_breakpoints(&msgs2, true, &cfg, false)
        .unwrap();
    assert_eq!(bps1.len(), 1);
    assert_eq!(bps1, bps2);
    let bp = bps1[0] as usize;
    assert_eq!(&ids1[..bp], &ids2[..bp]);
    assert!(tok.decode_sync(&ids1[bp..], false).unwrap().starts_with(q1));
}

#[test]
fn intra_message_hints_sanitization_trim_spacing_structural_protection_and_cap() {
    use mlx_core::engine::types::PrefixBreakpointHint;

    let tok = build_bpe_tokenizer(QWEN38_TEMPLATE, &[]);

    // 1. Sanitization boundary fail-open: `<|im_start|>` straddling byte_offset must be skipped,
    //    while `<|im_start|>` strictly before byte_offset still resolves cleanly.
    let prefix_before_marker = format!("A{}", "x".repeat(40));
    let marker = "<|im_start|>";
    let after_marker = format!("{}TAIL_QUERY", "y".repeat(40));
    let content = format!("{prefix_before_marker}{marker}{after_marker}");
    let straddle_offset = prefix_before_marker.len() + 4; // inside `<|im_start|>`
    let clean_offset = prefix_before_marker.len() + marker.len() + 40; // right before TAIL_QUERY

    let msgs_san = vec![msg("user", &content)];
    let cfg_straddle = ChatConfig {
        prefix_breakpoint_hints: Some(vec![PrefixBreakpointHint {
            message_index: 0,
            byte_offset: straddle_offset as u32,
            priority: None,
        }]),
        ..Default::default()
    };
    let (ids_s, bps_s) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(
            &msgs_san,
            true,
            &cfg_straddle,
            false,
            10,
        )
        .unwrap();
    assert_eq!(
        ids_s,
        tok.apply_chat_template_with_config(&msgs_san, true, &cfg_straddle, false)
            .unwrap()
    );
    assert!(
        bps_s.is_empty(),
        "straddling stripped ChatML marker must fail open, got {bps_s:?}"
    );

    let cfg_clean = ChatConfig {
        prefix_breakpoint_hints: Some(vec![PrefixBreakpointHint {
            message_index: 0,
            byte_offset: clean_offset as u32,
            priority: None,
        }]),
        ..Default::default()
    };
    let (ids_c, bps_c) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(
            &msgs_san, true, &cfg_clean, false, 10,
        )
        .unwrap();
    assert_eq!(ids_c, ids_s);
    assert_eq!(bps_c.len(), 1);
    assert!(
        tok.decode_sync(&ids_c[bps_c[0] as usize..], false)
            .unwrap()
            .starts_with("TAIL_QUERY")
    );

    // 2. End-of-message hint with trailing whitespace on a `| trim` template (`QWEN38_TEMPLATE`)
    //    plus mid-system cache_control hint.
    let sys_part1 = format!("Part one {} ", "P".repeat(40));
    let sys_part2 = format!("Part two {}", "Q".repeat(40));
    let u0_ws = format!("Earlier user message {}\n  ", "U".repeat(50));
    let msgs_end = vec![
        msg("system", &format!("{sys_part1}{sys_part2}")),
        msg("user", &u0_ws),
        msg("assistant", "Reply."),
        msg("user", "Follow-up."),
    ];
    let cfg_end = ChatConfig {
        prefix_breakpoint_hints: Some(vec![
            PrefixBreakpointHint {
                message_index: 0,
                byte_offset: sys_part1.len() as u32,
                priority: None,
            },
            PrefixBreakpointHint {
                message_index: 1,
                byte_offset: u0_ws.len() as u32,
                priority: None,
            },
        ]),
        ..Default::default()
    };
    let (ids_e, bps_e) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&msgs_end, true, &cfg_end, false, 20)
        .unwrap();
    assert_eq!(
        ids_e,
        tok.apply_chat_template_with_config(&msgs_end, true, &cfg_end, false)
            .unwrap()
    );
    // Expect [mid-system hint, structural BP1, end-of-u0 hint].
    assert_eq!(bps_e.len(), 3, "expected 3 well-spaced BPs, got {bps_e:?}");
    assert!(
        tok.decode_sync(&ids_e[bps_e[0] as usize..], false)
            .unwrap()
            .starts_with("Part two")
    );
    assert!(
        tok.decode_sync(&ids_e[bps_e[1] as usize..], false)
            .unwrap()
            .starts_with("Earlier user message")
    );
    assert!(
        tok.decode_sync(&ids_e[bps_e[2] as usize..], false)
            .unwrap()
            .starts_with("<|im_end|>")
    );

    // 3. Structural BP1 protection: a mid-system hint < min_tokens before BP1 must NOT drop BP1.
    let sys_a = format!("SysA {}", "A".repeat(40));
    let sys_b = "short";
    let msgs_prot = vec![
        msg("system", &format!("{sys_a}{sys_b}")),
        msg("user", &"U".repeat(40)),
    ];
    let cfg_prot = ChatConfig {
        prefix_breakpoint_hints: Some(vec![PrefixBreakpointHint {
            message_index: 0,
            byte_offset: sys_a.len() as u32,
            priority: None,
        }]),
        ..Default::default()
    };
    let (ids_p, bps_p) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(
            &msgs_prot, true, &cfg_prot, false, 25,
        )
        .unwrap();
    assert_eq!(bps_p.len(), 1);
    assert!(
        tok.decode_sync(&ids_p[bps_p[0] as usize..], false)
            .unwrap()
            .starts_with("UUUU"),
        "structural BP1 must survive when hint is too close before it"
    );

    // 4. Invalid hints (out-of-bounds index, zero offset, past-end offset, mid-UTF8 char)
    //    all fail open cleanly without error.
    let utf8_user = format!("prefix 日本語 {} suffix", "Z".repeat(40));
    let mid_char = "prefix 日".len() - 1; // invalid UTF-8 char boundary
    let msgs_bad = vec![msg("user", &utf8_user)];
    let cfg_bad = ChatConfig {
        prefix_breakpoint_hints: Some(vec![
            PrefixBreakpointHint {
                message_index: 99,
                byte_offset: 10,
                priority: None,
            },
            PrefixBreakpointHint {
                message_index: 0,
                byte_offset: 0,
                priority: None,
            },
            PrefixBreakpointHint {
                message_index: 0,
                byte_offset: (utf8_user.len() + 5) as u32,
                priority: None,
            },
            PrefixBreakpointHint {
                message_index: 0,
                byte_offset: mid_char as u32,
                priority: None,
            },
        ]),
        ..Default::default()
    };
    let (ids_bad, bps_bad) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&msgs_bad, true, &cfg_bad, false, 10)
        .unwrap();
    assert_eq!(
        ids_bad,
        tok.apply_chat_template_with_config(&msgs_bad, true, &cfg_bad, false)
            .unwrap()
    );
    assert!(bps_bad.is_empty());

    // 5. Cap at 4 total breakpoints (structural BP1 + BP2 + 4 hints -> keeps BP1, BP2 + first 2 hints).
    let big_sys = format!("{}{}", "A".repeat(40), "B".repeat(40));
    let big_u0 = format!("{}{}", "C".repeat(40), "D".repeat(40));
    let big_u1 = format!("{}{}", "E".repeat(40), "F".repeat(40));
    let big_a0 = format!("{}{}", "G".repeat(40), "H".repeat(40));
    let msgs_cap = vec![
        msg("system", &big_sys),
        msg("user", &big_u0),
        msg("user", &big_u1),
        msg("assistant", &big_a0),
        msg("user", "End."),
    ];
    let cfg_cap = ChatConfig {
        prefix_breakpoint_hints: Some(vec![
            PrefixBreakpointHint {
                message_index: 0,
                byte_offset: 40,
                priority: None,
            },
            PrefixBreakpointHint {
                message_index: 1,
                byte_offset: 40,
                priority: None,
            },
            PrefixBreakpointHint {
                message_index: 2,
                byte_offset: 40,
                priority: None,
            },
            PrefixBreakpointHint {
                message_index: 3,
                byte_offset: 40,
                priority: None,
            },
        ]),
        ..Default::default()
    };
    let (_, bps_cap) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&msgs_cap, true, &cfg_cap, false, 20)
        .unwrap();
    assert_eq!(bps_cap.len(), 4, "must cap at 4 breakpoints: {bps_cap:?}");
    assert!(bps_cap.windows(2).all(|w| w[1] - w[0] >= 20));

    // 6. Straddling BPE merge across hint boundary on Nemotron (`\n` + `\n` -> single `ĊĊ` token)
    //    must exclude the straddling token so cross-query `[..BP_hint]` still matches!
    let nemotron_tok = build_bpe_tokenizer(NEMOTRON_TEMPLATE, &[("Ċ", "Ċ")]);
    let rem_nl = format!("<system-reminder>{}</system-reminder>\n", "R".repeat(40));
    let m_a = vec![msg("user", &format!("{rem_nl}\nQuery A"))];
    let m_b = vec![msg("user", &format!("{rem_nl}Query B"))];
    let cfg_nl = ChatConfig {
        prefix_breakpoint_hints: Some(vec![PrefixBreakpointHint {
            message_index: 0,
            byte_offset: rem_nl.len() as u32,
            priority: None,
        }]),
        ..Default::default()
    };
    let (ids_na, bps_na) = nemotron_tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&m_a, true, &cfg_nl, false, 10)
        .unwrap();
    let (ids_nb, _) = nemotron_tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&m_b, true, &cfg_nl, false, 10)
        .unwrap();
    assert_eq!(bps_na.len(), 1);
    let bp_na = bps_na[0] as usize;
    assert_eq!(
        &ids_na[..bp_na],
        &ids_nb[..bp_na],
        "straddling \\n\\n token across hint boundary must be excluded"
    );
}

#[test]
fn unique_sentinel_linear_selection_overlapping_and_u64_max_fail_open() {
    use mlx_core::engine::types::PrefixBreakpointHint;

    // 1. Pre-populate 0..=200 plus overlapping `__` and `_` prefix edges:
    //    single linear scan picks salt 201 immediately (no O(k*N) collision loop).
    let mut adversarial = String::new();
    for i in 0..=200u64 {
        adversarial.push_str(&format!("__MLX_PREFIX_BP_SENTINEL_{i}__"));
    }
    // Adjacent/overlapping suffix `__` + prefix `__` and trailing `_` overlap.
    adversarial.push_str("__MLX_PREFIX_BP_SENTINEL_201__MLX_PREFIX_BP_SENTINEL_205__");
    adversarial.push_str("__MLX_PREFIX_BP_SENTINEL__MLX_PREFIX_BP_SENTINEL_210__");
    let msgs = vec![msg("user", &adversarial)];
    let sentinel = make_unique_sentinel(&adversarial, &msgs, "hello", "hello")
        .expect("must pick salt past max_seen=210");
    assert!(
        sentinel.ends_with("__MLX_PREFIX_BP_SENTINEL_211__"),
        "expected salt 211 after max_seen=210, got {sentinel}"
    );
    assert!(!adversarial.contains(&sentinel));

    // 2. End-to-end prompt containing 0..=200 sentinels still extracts exact BP1 and hint.
    let tok = build_bpe_tokenizer(QWEN38_TEMPLATE, &[]);
    let sys = format!("System preamble {adversarial}");
    let reminder = format!("<system-reminder>{}</system-reminder>\n", "R".repeat(60));
    let query = "Answer the question.";
    let prompt_msgs = vec![
        msg("system", &sys),
        msg("user", &format!("{reminder}{query}")),
    ];
    let cfg = ChatConfig {
        prefix_breakpoint_hints: Some(vec![PrefixBreakpointHint {
            message_index: 1,
            byte_offset: reminder.len() as u32,
            priority: None,
        }]),
        ..Default::default()
    };
    let expected_ids = tok
        .apply_chat_template_with_config(&prompt_msgs, true, &cfg, false)
        .unwrap();
    let (ids, bps) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&prompt_msgs, true, &cfg, false, 20)
        .unwrap();
    assert_eq!(ids, expected_ids);
    assert_eq!(bps.len(), 2, "expected [BP1, hint], got {bps:?}");
    assert!(
        tok.decode_sync(&ids[bps[1] as usize..], false)
            .unwrap()
            .starts_with(query)
    );

    // 3. `u64::MAX` sentinel already present -> salt exhaustion returns `None` and
    //    both `probe_message_start_byte` and `probe_message_byte_offset` fail open
    //    without error or hanging, keeping bit-exact token IDs.
    let exhausted = format!("{}__MLX_PREFIX_BP_SENTINEL_{}__", "S".repeat(60), u64::MAX);
    let msgs_max = vec![
        msg("system", &exhausted),
        msg("user", &format!("{reminder}{query}")),
    ];
    assert!(
        make_unique_sentinel(&exhausted, &msgs_max, "hello", "hello").is_none(),
        "u64::MAX salt exhaustion must return None"
    );
    let expected_max = tok
        .apply_chat_template_with_config(&msgs_max, true, &cfg, false)
        .unwrap();
    let (ids_max, bps_max) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&msgs_max, true, &cfg, false, 20)
        .unwrap();
    assert_eq!(ids_max, expected_max);
    assert!(
        bps_max.is_empty(),
        "exhausted sentinel must fail open and skip breakpoints cleanly, got {bps_max:?}"
    );
}

#[test]
fn early_short_hints_below_min_tokens_do_not_crowd_out_later_valid_hint() {
    use mlx_core::engine::types::PrefixBreakpointHint;

    let tok = build_bpe_tokenizer(QWEN38_TEMPLATE, &[]);
    // Short system prompt with 4 tiny `cache_control`-like splits (all < min_tokens=260,
    // and even the template's system preamble end is < 260), followed by a large
    // `<system-reminder>` + query split in messages[1] (>= min_tokens=260).
    let sys = "B1|B2|B3|B4|end";
    let reminder = format!("<system-reminder>{}</system-reminder>\n", "R".repeat(320));
    let query = "Explain the fix.";
    let msgs = vec![
        msg("system", sys),
        msg("user", &format!("{reminder}{query}")),
    ];
    let cfg = ChatConfig {
        prefix_breakpoint_hints: Some(vec![
            PrefixBreakpointHint {
                message_index: 0,
                byte_offset: 3,
                priority: None,
            },
            PrefixBreakpointHint {
                message_index: 0,
                byte_offset: 6,
                priority: None,
            },
            PrefixBreakpointHint {
                message_index: 0,
                byte_offset: 9,
                priority: None,
            },
            PrefixBreakpointHint {
                message_index: 0,
                byte_offset: 12,
                priority: None,
            },
            // 5th hint is the first valid hint >= min_tokens=260!
            PrefixBreakpointHint {
                message_index: 1,
                byte_offset: reminder.len() as u32,
                priority: None,
            },
        ]),
        ..Default::default()
    };
    let expected = tok
        .apply_chat_template_with_config(&msgs, true, &cfg, false)
        .unwrap();
    let (ids, bps) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&msgs, true, &cfg, false, 260)
        .unwrap();
    assert_eq!(ids, expected);
    assert_eq!(
        bps.len(),
        1,
        "4 invalid early hints must be rejected and the 5th valid hint must survive: {bps:?}"
    );
    assert!(
        tok.decode_sync(&ids[bps[0] as usize..], false)
            .unwrap()
            .starts_with(query),
        "surviving 5th hint must land immediately before query"
    );
}

#[test]
fn priority_leading_user_split_wins_slot_over_third_early_system_hint() {
    use mlx_core::engine::types::PrefixBreakpointHint;

    let tok = build_bpe_tokenizer(QWEN38_TEMPLATE, &[]);
    // Four well-spaced system segments (>= min_tokens=30 each) give:
    //   - 3 valid ordinary mid-system hints
    //   - 1 structural BP1 right before the leading user message
    // Plus a later leading-user `<system-reminder>` | query split.
    let s1 = format!("S1_{}", "A".repeat(40));
    let s2 = format!("S2_{}", "B".repeat(40));
    let s3 = format!("S3_{}", "C".repeat(40));
    let s4 = format!("S4_{}", "D".repeat(40));
    let sys = format!("{s1}{s2}{s3}{s4}");
    let reminder = format!("<system-reminder>{}</system-reminder>\n", "R".repeat(40));
    let query = "Solve the priority regression.";
    let msgs = vec![
        msg("system", &sys),
        msg("user", &format!("{reminder}{query}")),
    ];

    let early_system_hints = vec![
        PrefixBreakpointHint {
            message_index: 0,
            byte_offset: s1.len() as u32,
            priority: None,
        },
        PrefixBreakpointHint {
            message_index: 0,
            byte_offset: (s1.len() + s2.len()) as u32,
            priority: None,
        },
        PrefixBreakpointHint {
            message_index: 0,
            byte_offset: (s1.len() + s2.len() + s3.len()) as u32,
            priority: None,
        },
    ];

    // Control: WITHOUT `priority: Some(true)`, BP1 + all 3 early system
    // hints fill the 4 slots and crowd out the leading-user split.
    let mut ordinary_hints = early_system_hints.clone();
    ordinary_hints.push(PrefixBreakpointHint {
        message_index: 1,
        byte_offset: reminder.len() as u32,
        priority: None,
    });
    let cfg_ordinary = ChatConfig {
        prefix_breakpoint_hints: Some(ordinary_hints),
        ..Default::default()
    };
    let (ids_ord, bps_ord) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&msgs, true, &cfg_ordinary, false, 30)
        .unwrap();
    assert_eq!(bps_ord.len(), 4, "expected 4 anchors: {bps_ord:?}");
    assert!(
        tok.decode_sync(&ids_ord[bps_ord[3] as usize..], false)
            .unwrap()
            .starts_with("<system-reminder>"),
        "without priority, structural BP1 is the 4th anchor and crowds out leading-user split"
    );

    // Fix: WITH `priority: Some(true)` on the final leading-user split, it
    // wins a slot ahead of the 3rd ordinary system hint while keeping BP1.
    let mut prio_hints = early_system_hints.clone();
    prio_hints.push(PrefixBreakpointHint {
        message_index: 1,
        byte_offset: reminder.len() as u32,
        priority: Some(true),
    });
    let cfg_prio = ChatConfig {
        prefix_breakpoint_hints: Some(prio_hints),
        ..Default::default()
    };
    let expected_ids = tok
        .apply_chat_template_with_config(&msgs, true, &cfg_prio, false)
        .unwrap();
    let (ids_prio, bps_prio) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&msgs, true, &cfg_prio, false, 30)
        .unwrap();
    assert_eq!(ids_prio, expected_ids);
    assert_eq!(bps_prio.len(), 4, "expected 4 anchors: {bps_prio:?}");
    assert!(bps_prio.windows(2).all(|w| w[1] - w[0] >= 30));
    // Order: [sys_hint_1, sys_hint_2, structural BP1, priority leading-user split].
    assert!(
        tok.decode_sync(&ids_prio[bps_prio[0] as usize..], false)
            .unwrap()
            .starts_with("S2_")
    );
    assert!(
        tok.decode_sync(&ids_prio[bps_prio[1] as usize..], false)
            .unwrap()
            .starts_with("S3_")
    );
    assert!(
        tok.decode_sync(&ids_prio[bps_prio[2] as usize..], false)
            .unwrap()
            .starts_with("<system-reminder>"),
        "structural BP1 must be preserved as the 3rd anchor"
    );
    assert!(
        tok.decode_sync(&ids_prio[bps_prio[3] as usize..], false)
            .unwrap()
            .starts_with(query),
        "priority leading-user split must win the 4th slot instead of the 3rd system hint"
    );

    // Dedup check: an earlier duplicate without priority followed by one
    // with `priority: Some(true)` still preserves priority.
    let mut dup_hints = early_system_hints;
    dup_hints.push(PrefixBreakpointHint {
        message_index: 1,
        byte_offset: reminder.len() as u32,
        priority: None,
    });
    dup_hints.push(PrefixBreakpointHint {
        message_index: 1,
        byte_offset: reminder.len() as u32,
        priority: Some(true),
    });
    let cfg_dup = ChatConfig {
        prefix_breakpoint_hints: Some(dup_hints),
        ..Default::default()
    };
    let (_, bps_dup) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&msgs, true, &cfg_dup, false, 30)
        .unwrap();
    assert_eq!(bps_dup, bps_prio);
}

#[test]
fn priority_hint_after_sixteen_early_or_duplicate_hints_survives_in_jinja_renderer() {
    use mlx_core::engine::types::PrefixBreakpointHint;

    let tok = build_bpe_tokenizer(QWEN38_TEMPLATE, &[]);
    let sys = format!("SYS_{}", "S".repeat(200));
    let reminder = format!("<system-reminder>{}</system-reminder>\n", "R".repeat(60));
    let query = "Keep the 17th priority hint!";
    let msgs = vec![
        msg("system", &sys),
        msg("user", &format!("{reminder}{query}")),
    ];

    // 1. 16 distinct early ordinary hints followed by a 17th valid
    //    `priority: Some(true)` hint on the leading-user split: the 17th
    //    priority hint MUST NOT be truncated before priority selection and
    //    MUST survive into the final `<= 4` breakpoints.
    let mut sixteen_distinct: Vec<PrefixBreakpointHint> = (1u32..=16)
        .map(|i| PrefixBreakpointHint {
            message_index: 0,
            byte_offset: i * 10,
            priority: None,
        })
        .collect();
    sixteen_distinct.push(PrefixBreakpointHint {
        message_index: 1,
        byte_offset: reminder.len() as u32,
        priority: Some(true),
    });
    assert_eq!(
        sixteen_distinct.len(),
        MAX_INPUT_PREFIX_BREAKPOINT_HINTS + 1
    );

    let cfg_distinct = ChatConfig {
        prefix_breakpoint_hints: Some(sixteen_distinct),
        ..Default::default()
    };
    let expected_ids = tok
        .apply_chat_template_with_config(&msgs, true, &cfg_distinct, false)
        .unwrap();
    let (ids, bps) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&msgs, true, &cfg_distinct, false, 30)
        .unwrap();
    assert_eq!(ids, expected_ids);
    assert!(bps.len() <= MAX_PREFIX_BREAKPOINTS);
    assert!(
        bps.iter().any(|&bp| {
            tok.decode_sync(&ids[bp as usize..], false)
                .unwrap()
                .starts_with(query)
        }),
        "17th priority hint after 16 distinct ordinary hints must survive into final breakpoints: {bps:?}"
    );

    // 2. 16 duplicate early ordinary hints followed by the 17th priority hint.
    let mut sixteen_dups: Vec<PrefixBreakpointHint> = (0..16)
        .map(|_| PrefixBreakpointHint {
            message_index: 0,
            byte_offset: 50,
            priority: None,
        })
        .collect();
    sixteen_dups.push(PrefixBreakpointHint {
        message_index: 1,
        byte_offset: reminder.len() as u32,
        priority: Some(true),
    });
    let cfg_dups = ChatConfig {
        prefix_breakpoint_hints: Some(sixteen_dups),
        ..Default::default()
    };
    let (ids_dups, bps_dups) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&msgs, true, &cfg_dups, false, 30)
        .unwrap();
    assert_eq!(ids_dups, expected_ids);
    assert!(bps_dups.len() <= MAX_PREFIX_BREAKPOINTS);
    assert!(
        bps_dups.iter().any(|&bp| {
            tok.decode_sync(&ids_dups[bp as usize..], false)
                .unwrap()
                .starts_with(query)
        }),
        "17th priority hint after 16 duplicate ordinary hints must survive into final breakpoints: {bps_dups:?}"
    );

    // 3. Direct helper edge cases: > 16 priority hints preserves the last /
    //    highest-position priority hint; scan is bounded at 256 raw hints.
    let twenty_prio: Vec<PrefixBreakpointHint> = (1u32..=20)
        .map(|i| PrefixBreakpointHint {
            message_index: 0,
            byte_offset: i * 10,
            priority: Some(true),
        })
        .collect();
    let selected_prio = select_input_prefix_breakpoint_hints(&twenty_prio);
    assert_eq!(selected_prio.len(), MAX_INPUT_PREFIX_BREAKPOINT_HINTS);
    assert_eq!(
        selected_prio.last().map(|h| h.byte_offset),
        Some(200),
        "when > 16 priority hints are passed, the highest-position priority hint must be kept"
    );

    let mut hostile: Vec<PrefixBreakpointHint> = (1u32..=(MAX_RAW_PREFIX_BREAKPOINT_HINTS_SCAN
        as u32))
        .map(|i| PrefixBreakpointHint {
            message_index: 0,
            byte_offset: i,
            priority: None,
        })
        .collect();
    hostile.push(PrefixBreakpointHint {
        message_index: 1,
        byte_offset: 999,
        priority: Some(true),
    });
    let selected_hostile = select_input_prefix_breakpoint_hints(&hostile);
    assert_eq!(selected_hostile.len(), MAX_INPUT_PREFIX_BREAKPOINT_HINTS);
    assert!(
        selected_hostile.iter().all(|h| h.message_index == 0),
        "raw scan must remain bounded at MAX_RAW_PREFIX_BREAKPOINT_HINTS_SCAN"
    );
}

#[test]
fn turn_token_history_preserves_qwen38_breakpoints_under_bpe_drift() {
    use mlx_core::engine::params::cache_salt as compute_cache_salt;
    use mlx_core::engine::types::PrefixBreakpointHint;

    let tok = build_bpe_tokenizer(QWEN38_TEMPLATE, &[("a", "b"), ("c", "d")]);
    let tok_a = tok.encode_sync("a", Some(false)).unwrap();
    let tok_b = tok.encode_sync("b", Some(false)).unwrap();
    let tok_c = tok.encode_sync("c", Some(false)).unwrap();
    let tok_d = tok.encode_sync("d", Some(false)).unwrap();
    let tok_ab = tok.encode_sync("ab", Some(false)).unwrap();
    let tok_cd = tok.encode_sync("cd", Some(false)).unwrap();
    assert_eq!(tok_a.len(), 1);
    assert_eq!(tok_b.len(), 1);
    assert_eq!(tok_c.len(), 1);
    assert_eq!(tok_d.len(), 1);
    assert_eq!(tok_ab.len(), 1);
    assert_eq!(tok_cd.len(), 1);
    assert_ne!(tok_ab, vec![tok_a[0], tok_b[0]]);
    assert_ne!(tok_cd, vec![tok_c[0], tok_d[0]]);

    let im_end = tok.im_end_id().unwrap();
    let salt_str = "tenant-qwen38-bp";
    let salt = compute_cache_salt(Some(salt_str));

    let sys = format!("SYSTEM_{}", "S".repeat(120));
    let u0 = format!("<user_info>{}</user_info>", "I".repeat(120));
    let u1 = format!("<user_query>{}</user_query>", "Q".repeat(60));
    let turn1 = vec![msg("system", &sys), msg("user", &u0), msg("user", &u1)];
    let cfg_t1 = ChatConfig {
        cache_salt: Some(salt_str.to_string()),
        ..Default::default()
    };
    let (p1, bps1) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&turn1, true, &cfg_t1, true, 30)
        .unwrap();
    assert_eq!(bps1.len(), 2, "expected [BP1, BP2] on Turn 1: {bps1:?}");

    // Turn 1 generates split pairs [a, b, c, d] instead of merged [ab, cd],
    // followed by `<|im_end|>`. Note that QWEN38_TEMPLATE's generation prompt
    // already ends with `<|im_start|>assistant\n<think>\n`.
    let mut g1 = Vec::new();
    g1.extend(tok.encode_sync("plan ", Some(false)).unwrap());
    g1.push(tok_a[0]);
    g1.push(tok_b[0]);
    g1.extend(
        tok.encode_sync("\n</think>\n\nreply ", Some(false))
            .unwrap(),
    );
    g1.push(tok_c[0]);
    g1.push(tok_d[0]);
    g1.extend(tok.encode_sync(" end", Some(false)).unwrap());
    let g1_body = g1.clone();
    g1.push(im_end);
    tok.record_turn_token_history(salt, &p1, &g1, "stop", im_end, &[], false);

    // Turn 2 adds a multi-part follow-up user message with a post-reply hint.
    let mut assistant_t1 = msg("assistant", "reply cd end");
    assistant_t1.reasoning_content = Some("plan ab".to_string());
    let follow_prefix = format!("<reminder>{}</reminder>\n", "R".repeat(80));
    let follow_query = "Follow-up question after drifted reply";
    let turn2 = vec![
        msg("system", &sys),
        msg("user", &u0),
        msg("user", &u1),
        assistant_t1,
        msg("user", &format!("{follow_prefix}{follow_query}")),
    ];
    let cfg_t2 = ChatConfig {
        cache_salt: Some(salt_str.to_string()),
        prefix_breakpoint_hints: Some(vec![PrefixBreakpointHint {
            message_index: 4,
            byte_offset: follow_prefix.len() as u32,
            priority: Some(true),
        }]),
        ..Default::default()
    };

    let (p2_bp, bps2) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&turn2, true, &cfg_t2, true, 30)
        .unwrap();
    let p2_plain = tok
        .apply_chat_template_with_config(&turn2, true, &cfg_t2, true)
        .unwrap();
    assert_eq!(
        p2_bp, p2_plain,
        "breakpoint renderer and config renderer must produce bit-exact spliced tokens"
    );

    let mut expected_prefix = p1.clone();
    expected_prefix.extend_from_slice(&g1_body);
    assert!(
        p2_bp.starts_with(&expected_prefix),
        "Turn 2 must preserve split [a, b] and [c, d] from Turn 1"
    );

    // Verify BP1, BP2, and the post-reply hint align to exact decoded boundaries!
    assert_eq!(
        bps2.len(),
        3,
        "expected [BP1, BP2, post_reply_hint]: {bps2:?}"
    );
    assert_eq!(bps2[0], bps1[0], "BP1 unchanged");
    assert_eq!(bps2[1], bps1[1], "BP2 unchanged");
    assert!(
        tok.decode_sync(&p2_bp[bps2[2] as usize..], false)
            .unwrap()
            .starts_with(follow_query),
        "post-reply hint must align after spliced tokens with shifted token count"
    );

    // One-shot render (`preserve_thinking = false`) must NOT read TurnTokenHistory.
    let (p2_oneshot, _) = tok
        .apply_chat_template_with_breakpoints_with_min_tokens(&turn2, true, &cfg_t2, false, 30)
        .unwrap();
    assert!(
        !p2_oneshot.starts_with(&expected_prefix),
        "one-shot render must bypass TurnTokenHistory"
    );
}

#[test]
fn multimodal_turn_bp1_pure_text_system_prompt() {
    use mlx_core::engine::types::PrefixBreakpointHint;
    use mlx_core::tokenizer::MultimodalContentOrder;

    // Qwen-style multimodal template supporting both string and structured
    // `[text, image]` content arrays.
    const VLM_TEMPLATE: &str = "{%- for message in messages -%}<|im_start|>{{ message.role }}\n\
{%- if message.content is string -%}{{ message.content }}\
{%- else -%}{%- for part in message.content -%}\
{%- if part.type == 'image' -%}<|vision_start|><|image_pad|><|vision_end|>\
{%- elif part.type == 'text' -%}{{ part.text }}{%- endif -%}\
{%- endfor -%}{%- endif -%}<|im_end|>\n{%- endfor -%}\
{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}";

    let tok = build_bpe_tokenizer(VLM_TEMPLATE, &[]);
    let large_sys = "S".repeat(2500);
    let short_sys = "S".repeat(100);

    // 1. Large pure-text system prompt (>= 2048 tokens) + user message with image:
    //    must emit [BP1] strictly before both the user text and `<|vision_start|><|image_pad|>`
    //    under BOTH TextThenMedia and ImagesThenText, and even with empty user text.
    for (order, user_text) in [
        (MultimodalContentOrder::TextThenMedia, "Edit image A"),
        (MultimodalContentOrder::ImagesThenText, "Edit image A"),
        (MultimodalContentOrder::TextThenMedia, ""),
        (MultimodalContentOrder::ImagesThenText, ""),
    ] {
        let cfg = ChatConfig {
            multimodal_content_order: Some(order),
            ..Default::default()
        };
        let mut turn_a = vec![msg("system", &large_sys), msg("user", user_text)];
        turn_a[1].images = Some(vec![Uint8Array::new(vec![1, 2, 3, 4])]);
        let mut turn_b = vec![
            msg("system", &large_sys),
            msg("user", "Completely different prompt B"),
        ];
        turn_b[1].images = Some(vec![Uint8Array::new(vec![9, 8, 7, 6])]);

        let (ids_a, bps_a) = tok
            .apply_chat_template_with_breakpoints(&turn_a, true, &cfg, false)
            .unwrap();
        let plain_a = tok
            .apply_chat_template_with_config(&turn_a, true, &cfg, false)
            .unwrap();
        assert_eq!(
            ids_a, plain_a,
            "bit-exact token parity for order={order:?} user_text={user_text:?}"
        );
        assert_eq!(
            bps_a.len(),
            1,
            "large pure-text system + user image must emit [BP1] for order={order:?} user_text={user_text:?}: {bps_a:?}"
        );
        let bp1 = bps_a[0] as usize;
        assert!(bp1 >= 2048 && bp1 < ids_a.len(), "BP1 out of range: {bp1}");

        let prefix_decoded = tok.decode_sync(&ids_a[..bp1], false).unwrap();
        assert!(
            !prefix_decoded.contains("<|image_pad|>")
                && !prefix_decoded.contains("<|vision_start|>"),
            "BP1 prefix must NOT contain any vision/image placeholder tokens: {prefix_decoded:?}"
        );

        let (ids_b, bps_b) = tok
            .apply_chat_template_with_breakpoints(&turn_b, true, &cfg, false)
            .unwrap();
        assert_eq!(bps_b, bps_a, "same system prompt must yield identical BP1");
        assert_eq!(
            ids_a[..bp1],
            ids_b[..bp1],
            "tokens[..BP1] must be identical across turns with different images and prompts"
        );
    }

    // 2. System prompt itself contains media -> empty breakpoints.
    let cfg = ChatConfig::default();
    let mut sys_media = vec![msg("system", &large_sys), msg("user", "Edit image")];
    sys_media[0].images = Some(vec![Uint8Array::new(vec![1, 2, 3, 4])]);
    let (_, bps_sys_media) = tok
        .apply_chat_template_with_breakpoints(&sys_media, true, &cfg, false)
        .unwrap();
    assert!(
        bps_sys_media.is_empty(),
        "system prompt with media must return empty breakpoints: {bps_sys_media:?}"
    );

    // 3. Pure-text system prompt below default threshold (2048) + user image -> empty breakpoints.
    let mut small_sys_turn = vec![msg("system", &short_sys), msg("user", "Edit image")];
    small_sys_turn[1].images = Some(vec![Uint8Array::new(vec![1, 2, 3, 4])]);
    let (_, bps_small) = tok
        .apply_chat_template_with_breakpoints(&small_sys_turn, true, &cfg, false)
        .unwrap();
    assert!(
        bps_small.is_empty(),
        "system prompt below threshold must return empty breakpoints: {bps_small:?}"
    );

    // 4. Multiple leading user messages + intra-message hints on a media turn ->
    //    only BP1 is emitted; BP2 and hints stay disabled.
    let u0 = "U".repeat(2500);
    let mut multi_user_media = vec![
        msg("system", &large_sys),
        msg("user", &u0),
        msg("user", "Edit this photo"),
    ];
    multi_user_media[2].images = Some(vec![Uint8Array::new(vec![4, 3, 2, 1])]);
    let cfg_with_hint = ChatConfig {
        prefix_breakpoint_hints: Some(vec![PrefixBreakpointHint {
            message_index: 1,
            byte_offset: 2200,
            priority: Some(true),
        }]),
        ..Default::default()
    };
    let (_, bps_multi) = tok
        .apply_chat_template_with_breakpoints(&multi_user_media, true, &cfg_with_hint, false)
        .unwrap();
    assert_eq!(
        bps_multi.len(),
        1,
        "media turn must suppress BP2 and intra-message hints, keeping only BP1: {bps_multi:?}"
    );
}

impl CloneMessagesForTest for Vec<ChatMessage> {
    fn clone_messages_for_test(&self) -> Vec<ChatMessage> {
        self.iter()
            .map(|m| ChatMessage {
                role: m.role.clone(),
                content: m.content.clone(),
                tool_calls: m.tool_calls.clone(),
                tool_call_id: m.tool_call_id.clone(),
                is_error: m.is_error,
                reasoning_content: m.reasoning_content.clone(),
                thinking_enabled: m.thinking_enabled,
                images: None,
                audio: None,
            })
            .collect()
    }
}
