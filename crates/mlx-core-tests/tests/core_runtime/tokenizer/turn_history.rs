use mlx_core::engine::types::{ChatConfig, PrefixBreakpointHint};
use mlx_core::tokenizer::turn_history::*;
use mlx_core::tokenizer::{ChatMessage, Qwen3Tokenizer, encode_literal_text_encoding};
use tokenizers::decoders::metaspace::Metaspace as MetaspaceDecoder;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::metaspace::{Metaspace as MetaspacePreTokenizer, PrependScheme};
use tokenizers::{AddedToken, Tokenizer};

const SIMPLE_CHATML_TEMPLATE: &str = "{%- for message in messages -%}\
<|im_start|>{{ message.role }}\n\
{%- if message.role == 'assistant' and message.get('reasoning_content') and preserve_thinking -%}\
<think>\n{{ message.reasoning_content }}\n</think>\n\n\
{%- endif -%}\
{{ message.content }}<|im_end|>\n\
{%- endfor -%}\
{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}";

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

/// Encode UTF-8 bytes into ByteLevel alphabet characters so we can declare
/// exact BPE merges on arbitrary UTF-8 strings (including CJK and `\n\n`).
fn byte_level_str(s: &str) -> String {
    let mut tok_vocab: serde_json::Map<String, serde_json::Value> = ByteLevel::alphabet()
        .into_iter()
        .enumerate()
        .map(|(id, c)| (c.to_string(), serde_json::json!(id)))
        .collect();
    let _ = &mut tok_vocab;
    // Use HF's ByteLevel pre-tokenizer on a minimal BPE to get exact byte-level symbols.
    let model: tokenizers::models::bpe::BPE = serde_json::from_str(
        &serde_json::json!({ "type": "BPE", "vocab": tok_vocab, "merges": [] }).to_string(),
    )
    .unwrap();
    let mut tok = Tokenizer::new(model);
    tok.with_pre_tokenizer(Some(ByteLevel::new(false, true, false)));
    let enc = tok.encode(s, false).unwrap();
    enc.get_tokens().concat()
}

/// Build a ByteLevel BPE tokenizer with explicit BPE merges over UTF-8 pieces.
///
/// Each `(left, right)` in `utf8_merges` registers intermediate single-byte
/// merges as needed so both `left`, `right`, and `left ++ right` exist as
/// distinct token IDs where encoding `left ++ right` merges into a single
/// token while generating `[id(left), id(right)]` stays split.
fn build_drift_bpe_tokenizer(template: &str, utf8_merges: &[(&str, &str)]) -> Qwen3Tokenizer {
    let mut vocab: serde_json::Map<String, serde_json::Value> = ByteLevel::alphabet()
        .into_iter()
        .enumerate()
        .map(|(id, c)| (c.to_string(), serde_json::json!(id)))
        .collect();
    let mut next_id = vocab.len();
    let mut merges: Vec<serde_json::Value> = Vec::new();
    let mut seen_merges: std::collections::HashSet<(String, String)> =
        std::collections::HashSet::new();

    fn ensure_piece(
        piece: &str,
        vocab: &mut serde_json::Map<String, serde_json::Value>,
        merges: &mut Vec<serde_json::Value>,
        seen_merges: &mut std::collections::HashSet<(String, String)>,
        next_id: &mut usize,
    ) -> String {
        let bl = byte_level_str(piece);
        let chars: Vec<String> = bl.chars().map(|c| c.to_string()).collect();
        assert!(!chars.is_empty());
        let mut acc = chars[0].clone();
        for ch in &chars[1..] {
            let merged = format!("{acc}{ch}");
            if seen_merges.insert((acc.clone(), ch.clone())) {
                if !vocab.contains_key(&merged) {
                    vocab.insert(merged.clone(), serde_json::json!(*next_id));
                    *next_id += 1;
                }
                merges.push(serde_json::json!([acc, ch]));
            }
            acc = merged;
        }
        acc
    }

    for &(left, right) in utf8_merges {
        let l_sym = ensure_piece(
            left,
            &mut vocab,
            &mut merges,
            &mut seen_merges,
            &mut next_id,
        );
        let r_sym = ensure_piece(
            right,
            &mut vocab,
            &mut merges,
            &mut seen_merges,
            &mut next_id,
        );
        let combined = format!("{l_sym}{r_sym}");
        if seen_merges.insert((l_sym.clone(), r_sym.clone())) {
            if !vocab.contains_key(&combined) {
                vocab.insert(combined, serde_json::json!(next_id));
                next_id += 1;
            }
            merges.push(serde_json::json!([l_sym, r_sym]));
        }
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
    tok.with_pre_tokenizer(Some(ByteLevel::new(false, true, false)));
    tok.with_post_processor(Some(ByteLevel::new(false, false, false)));
    tok.with_decoder(Some(ByteLevel::default()));
    tok.add_special_tokens([
        AddedToken::from("<|im_start|>", true),
        AddedToken::from("<|im_end|>", true),
        AddedToken::from("<|endoftext|>", true),
        AddedToken::from("<think>", false),
        AddedToken::from("</think>", false),
    ])
    .unwrap();

    Qwen3Tokenizer::from_tokenizer(tok, Some(template.to_string())).unwrap()
}

fn build_metaspace_tokenizer(prepend_scheme: PrependScheme) -> Qwen3Tokenizer {
    let mut vocab = serde_json::Map::new();
    for (i, tok) in [
        "<unk>",
        "a",
        "b",
        "c",
        "ab",
        "\u{2581}a",
        "\u{2581}b",
        "\u{2581}c",
        "\u{2581}ab",
        "\u{2581}hello",
        "hello",
        "\u{2581}world",
        "world",
        "\u{2581}user",
        "\u{2581}assistant",
        "\n",
        "\u{2581}\n",
        " ",
        "\u{2581}",
    ]
    .iter()
    .enumerate()
    {
        vocab.insert((*tok).to_string(), serde_json::json!(i));
    }
    let merges = vec![serde_json::json!(["a", "b"])];
    let model: tokenizers::models::bpe::BPE = serde_json::from_str(
        &serde_json::json!({
            "type": "BPE",
            "vocab": vocab,
            "merges": merges,
            "unk_token": "<unk>",
        })
        .to_string(),
    )
    .unwrap();

    let mut tok = Tokenizer::new(model);
    tok.with_pre_tokenizer(Some(MetaspacePreTokenizer::new(
        '\u{2581}',
        prepend_scheme,
        true,
    )));
    tok.with_decoder(Some(MetaspaceDecoder::new(
        '\u{2581}',
        prepend_scheme,
        true,
    )));
    tok.add_special_tokens([
        AddedToken::from("<|im_start|>", true),
        AddedToken::from("<|im_end|>", true),
        AddedToken::from("</think>", false),
    ])
    .unwrap();

    Qwen3Tokenizer::from_tokenizer(tok, Some(SIMPLE_CHATML_TEMPLATE.to_string())).unwrap()
}

#[test]
fn jinja_bpe_drift_preserved_across_turn_start() {
    let tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可"), (".", "\n\n")]);
    let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
    let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
    let id_buke = tok.inner().token_to_id(&byte_level_str("不可")).unwrap();
    let id_dot = tok.inner().token_to_id(&byte_level_str(".")).unwrap();
    let id_nl2 = tok.inner().token_to_id(&byte_level_str("\n\n")).unwrap();
    let id_dot_nl2 = tok.inner().token_to_id(&byte_level_str(".\n\n")).unwrap();
    let im_end = tok.im_end_id().unwrap();

    // Confirm baseline re-encoding merges both pairs into single tokens.
    assert_eq!(tok.encode_sync("不可", Some(false)).unwrap(), vec![id_buke]);
    assert_eq!(
        tok.encode_sync(".\n\n", Some(false)).unwrap(),
        vec![id_dot_nl2]
    );

    let cfg = ChatConfig {
        cache_salt: Some("tenant-alpha".to_string()),
        ..Default::default()
    };
    let salt = mlx_core::engine::params::cache_salt(cfg.cache_salt.as_deref());

    // Turn 1 render (preserve_thinking = true).
    let t1_msgs = vec![msg("system", "You are helpful."), msg("user", "Explain.")];
    let p1 = tok
        .apply_chat_template_with_config(&t1_msgs, true, &cfg, true)
        .unwrap();

    // Simulate Turn 1 generating split tokens: `['不', '可', '.', '\n\n']` + EOS.
    let gen1 = vec![id_bu, id_ke, id_dot, id_nl2, im_end];
    tok.record_turn_token_history(salt, &p1, &gen1, "stop", im_end, &[], false);

    // Turn 2 fresh start render with Turn 1's decoded plain-text reply.
    let t2_msgs = vec![
        msg("system", "You are helpful."),
        msg("user", "Explain."),
        msg("assistant", "不可.\n\n"),
        msg("user", "More"),
    ];
    let p2 = tok
        .apply_chat_template_with_config(&t2_msgs, true, &cfg, true)
        .unwrap();
    let (p2_counted, p2_parts) = tok
        .apply_chat_template_counted(&t2_msgs, &cfg, true)
        .unwrap();
    assert_eq!(
        p2_counted, p2,
        "apply_chat_template_counted must preserve spliced BPE-drift tokens"
    );
    assert_eq!(
        p2_parts.expect("counted prompt parts").rendered() as usize,
        p2_counted.len()
    );

    // Prefix must preserve P1 + exact split generated tokens (NOT merged `id_buke`/`id_dot_nl2`).
    let mut expected_prefix = p1.clone();
    expected_prefix.extend_from_slice(&[id_bu, id_ke, id_dot, id_nl2]);
    assert!(
        p2.starts_with(&expected_prefix),
        "Turn 2 must preserve Turn 1's exact split BPE token IDs"
    );
    assert!(
        !p2[p1.len()..].contains(&id_buke) && !p2[p1.len()..].contains(&id_dot_nl2),
        "Turn 2 must not merge recorded split pairs"
    );
    // Decoded text must remain byte-identical to a fresh one-shot render.
    let one_shot = tok
        .apply_chat_template_with_config(&t2_msgs, true, &cfg, false)
        .unwrap();
    assert_eq!(
        tok.decode_sync(&p2, false).unwrap(),
        tok.decode_sync(&one_shot, false).unwrap()
    );
}

#[test]
fn multi_turn_chaining_and_branching_preserve_all_split_tokens() {
    let tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可"), ("a", "b")]);
    let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
    let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
    let id_a = tok.inner().token_to_id(&byte_level_str("a")).unwrap();
    let id_b = tok.inner().token_to_id(&byte_level_str("b")).unwrap();
    let id_ab = tok.inner().token_to_id(&byte_level_str("ab")).unwrap();
    let im_end = tok.im_end_id().unwrap();
    assert_eq!(tok.encode_sync("ab", Some(false)).unwrap(), vec![id_ab]);

    let cfg = ChatConfig {
        cache_salt: Some("chain-salt".to_string()),
        ..Default::default()
    };
    let salt = mlx_core::engine::params::cache_salt(cfg.cache_salt.as_deref());

    // Turn 1: generates split `['不', '可']`.
    let t1 = vec![msg("user", "Turn 1")];
    let p1 = tok
        .apply_chat_template_with_config(&t1, true, &cfg, true)
        .unwrap();
    let gen1 = vec![id_bu, id_ke, im_end];
    tok.record_turn_token_history(salt, &p1, &gen1, "stop", im_end, &[], false);

    // Turn 2: preserves Turn 1 split and generates split `['a', 'b']`.
    let t2 = vec![
        msg("user", "Turn 1"),
        msg("assistant", "不可"),
        msg("user", "Turn 2"),
    ];
    let p2 = tok
        .apply_chat_template_with_config(&t2, true, &cfg, true)
        .unwrap();
    assert_eq!(&p2[..p1.len()], p1.as_slice());
    assert_eq!(&p2[p1.len()..p1.len() + 2], &[id_bu, id_ke]);
    let gen2 = vec![id_a, id_b, im_end];
    tok.record_turn_token_history(salt, &p2, &gen2, "stop", im_end, &[], false);

    // Turn 3: preserves BOTH Turn 1 `['不', '可']` AND Turn 2 `['a', 'b']`.
    let t3 = vec![
        msg("user", "Turn 1"),
        msg("assistant", "不可"),
        msg("user", "Turn 2"),
        msg("assistant", "ab"),
        msg("user", "Turn 3"),
    ];
    let p3 = tok
        .apply_chat_template_with_config(&t3, true, &cfg, true)
        .unwrap();
    let mut expected_t3_prefix = p2.clone();
    expected_t3_prefix.extend_from_slice(&[id_a, id_b]);
    assert!(
        p3.starts_with(&expected_t3_prefix),
        "Turn 3 must preserve both Turn 1 and Turn 2 split tokens"
    );

    // Branching Turn 3' (different user_2) STILL preserves Turn 1's split `['不', '可']`!
    let t3_branch = vec![
        msg("user", "Turn 1"),
        msg("assistant", "不可"),
        msg("user", "Branching user 2"),
    ];
    let p3_branch = tok
        .apply_chat_template_with_config(&t3_branch, true, &cfg, true)
        .unwrap();
    let mut expected_t1 = p1.clone();
    expected_t1.extend_from_slice(&[id_bu, id_ke]);
    assert!(
        p3_branch.starts_with(&expected_t1),
        "Branching Turn 3' must still preserve Turn 1's split tokens"
    );
}

#[test]
fn breakpoint_offsets_stay_aligned_with_spliced_tokens() {
    let tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可")]);
    let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
    let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
    let im_end = tok.im_end_id().unwrap();

    let sys_body = "S".repeat(2200);
    let u0_body = "U".repeat(2200);
    let t1 = vec![
        msg("system", &sys_body),
        msg("user", &u0_body),
        msg("user", "Q1"),
    ];
    let cfg = ChatConfig {
        cache_salt: Some("bp-salt".to_string()),
        ..Default::default()
    };
    let salt = mlx_core::engine::params::cache_salt(cfg.cache_salt.as_deref());
    let (p1, bps1) = tok
        .apply_chat_template_with_breakpoints(&t1, true, &cfg, true)
        .unwrap();
    assert_eq!(bps1.len(), 2, "expected [BP1, BP2] on Turn 1");

    // Turn 1 emits 50 split pairs `['不', '可']` -> 100 tokens instead of 50 merged tokens!
    let mut gen1 = Vec::with_capacity(101);
    for _ in 0..50 {
        gen1.push(id_bu);
        gen1.push(id_ke);
    }
    gen1.push(im_end);
    tok.record_turn_token_history(salt, &p1, &gen1, "stop", im_end, &[], false);

    // Turn 2 adds a long user_3 with an intra-message cache_control hint AFTER Turn 1's reply.
    let reply1 = "不可".repeat(50);
    let u3_prefix = "P".repeat(2200);
    let u3_full = format!("{u3_prefix}tail query");
    let t2 = vec![
        msg("system", &sys_body),
        msg("user", &u0_body),
        msg("user", "Q1"),
        msg("assistant", &reply1),
        msg("user", &u3_full),
    ];
    let cfg_t2 = ChatConfig {
        cache_salt: Some("bp-salt".to_string()),
        prefix_breakpoint_hints: Some(vec![PrefixBreakpointHint {
            message_index: 4,
            byte_offset: u3_prefix.len() as u32,
            priority: Some(true),
        }]),
        ..Default::default()
    };

    let (p2, bps2) = tok
        .apply_chat_template_with_breakpoints(&t2, true, &cfg_t2, true)
        .unwrap();
    assert_eq!(bps2.len(), 3, "expected [BP1, BP2, post-reply hint]");
    assert_eq!(bps2[0], bps1[0], "BP1 must stay identical");
    assert_eq!(bps2[1], bps1[1], "BP2 must stay identical");

    // Verify the post-reply hint points to the EXACT spliced token right before "tail query"!
    let hint_tok = bps2[2] as usize;
    let decoded_before_hint = tok.decode_sync(&p2[..hint_tok], false).unwrap();
    let decoded_after_hint = tok.decode_sync(&p2[hint_tok..], false).unwrap();
    assert!(
        decoded_before_hint.ends_with(&u3_prefix),
        "spliced prefix up to hint must end exactly at u3_prefix"
    );
    assert!(
        decoded_after_hint.starts_with("tail query"),
        "spliced suffix after hint must start exactly at 'tail query', got: {decoded_after_hint:?}"
    );
    // Confirm the spliced hint token index is +50 larger than the unspliced one-shot index!
    let (_, unspliced_bps) = tok
        .apply_chat_template_with_breakpoints(&t2, true, &cfg_t2, false)
        .unwrap();
    assert_eq!(bps2[2], unspliced_bps[2] + 50);
}

#[test]
fn partial_turn_prefix_rescue_on_mid_reply_divergence() {
    let tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可"), ("x", "y")]);
    let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
    let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
    let id_x = tok.inner().token_to_id(&byte_level_str("x")).unwrap();
    let id_y = tok.inner().token_to_id(&byte_level_str("y")).unwrap();
    let id_sp = tok.inner().token_to_id(&byte_level_str(" ")).unwrap();
    let im_end = tok.im_end_id().unwrap();

    let cfg = ChatConfig {
        cache_salt: Some("partial".to_string()),
        ..Default::default()
    };
    let salt = mlx_core::engine::params::cache_salt(cfg.cache_salt.as_deref());

    let t1 = vec![msg("user", "Hello")];
    let p1 = tok
        .apply_chat_template_with_config(&t1, true, &cfg, true)
        .unwrap();
    // Turn 1 generates "不可 xy" with split tokens.
    let gen1 = vec![id_bu, id_ke, id_sp, id_x, id_y, im_end];
    tok.record_turn_token_history(salt, &p1, &gen1, "stop", im_end, &[], false);

    // Turn 2 has a whitespace/text diff mid-reply: "不可\nxy" instead of "不可 xy".
    let t2 = vec![
        msg("user", "Hello"),
        msg("assistant", "不可\nxy"),
        msg("user", "Next"),
    ];
    let p2 = tok
        .apply_chat_template_with_config(&t2, true, &cfg, true)
        .unwrap();

    // Must rescue `[id_bu, id_ke]` before the divergence, then cleanly encode `\nxy...`!
    let mut expected_prefix = p1.clone();
    expected_prefix.extend_from_slice(&[id_bu, id_ke]);
    assert!(p2.starts_with(&expected_prefix));
    let expected_text = tok
        .decode_sync(
            &tok.apply_chat_template_with_config(&t2, true, &cfg, false)
                .unwrap(),
            false,
        )
        .unwrap();
    assert_eq!(tok.decode_sync(&p2, false).unwrap(), expected_text);
}

#[test]
fn seam_safety_multibyte_combining_added_and_metaspace() {
    // 1. Multi-byte UTF-8 character split across 3 individual byte tokens:
    //    `"不"` is UTF-8 bytes `[0xE4, 0xB8, 0x8D]` (3 separate single-byte tokens).
    let tok_raw = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("a", "b")]);
    let id_a = tok_raw.inner().token_to_id(&byte_level_str("a")).unwrap();
    let id_b = tok_raw.inner().token_to_id(&byte_level_str("b")).unwrap();
    let bu_bytes = tok_raw.encode_sync("不", Some(false)).unwrap();
    assert_eq!(bu_bytes.len(), 3, "expected 3 byte-level tokens for '不'");
    let im_end = tok_raw.im_end_id().unwrap();

    let cfg = ChatConfig {
        cache_salt: Some("seam".to_string()),
        ..Default::default()
    };
    let salt = mlx_core::engine::params::cache_salt(cfg.cache_salt.as_deref());
    let p1 = tok_raw
        .apply_chat_template_with_config(&[msg("user", "Hi")], true, &cfg, true)
        .unwrap();
    // Generate split `['a', 'b']` followed by `"不"` (3 byte tokens) + EOS.
    let mut gen1 = vec![id_a, id_b];
    gen1.extend_from_slice(&bu_bytes);
    gen1.push(im_end);
    tok_raw.record_turn_token_history(salt, &p1, &gen1, "stop", im_end, &[], false);

    // Turn 2 diverges on the 2nd byte of `"不"` -> `"世"` (0xE4 0xB8 0x96 shares first 2 bytes!).
    // LCP in bytes must back off to before `"世"` and NEVER split inside the 3-byte char.
    let t2_utf8 = vec![
        msg("user", "Hi"),
        msg("assistant", "ab世"),
        msg("user", "ok"),
    ];
    let p2_utf8 = tok_raw
        .apply_chat_template_with_config(&t2_utf8, true, &cfg, true)
        .unwrap();
    assert_eq!(&p2_utf8[p1.len()..p1.len() + 2], &[id_a, id_b]);
    let ref_utf8 = tok_raw
        .apply_chat_template_with_config(&t2_utf8, true, &cfg, false)
        .unwrap();
    assert_eq!(
        tok_raw.decode_sync(&p2_utf8, false).unwrap(),
        tok_raw.decode_sync(&ref_utf8, false).unwrap()
    );

    // 2. Combining mark at seam: Turn 1 generates split `['a', 'b']` + `"e"`,
    //    Turn 2 has `"abe\u{0301}"` (combining acute accent right at seam!).
    let id_e = tok_raw.inner().token_to_id(&byte_level_str("e")).unwrap();
    let gen_comb = vec![id_a, id_b, id_e, im_end];
    tok_raw.clear_turn_token_history();
    let p1_c = tok_raw
        .apply_chat_template_with_config(&[msg("user", "Hi")], true, &cfg, true)
        .unwrap();
    tok_raw.record_turn_token_history(salt, &p1_c, &gen_comb, "stop", im_end, &[], false);
    let t2_comb = vec![
        msg("user", "Hi"),
        msg("assistant", "abe\u{0301}"),
        msg("user", "ok"),
    ];
    let p2_comb = tok_raw
        .apply_chat_template_with_config(&t2_comb, true, &cfg, true)
        .unwrap();
    // Must have backed off before `'e'` (preserving `['a', 'b']`) so `'e'` + `'\u{0301}'` encode together.
    assert_eq!(&p2_comb[p1_c.len()..p1_c.len() + 2], &[id_a, id_b]);
    let ref_comb = tok_raw
        .apply_chat_template_with_config(&t2_comb, true, &cfg, false)
        .unwrap();
    assert_eq!(
        tok_raw.decode_sync(&p2_comb, false).unwrap(),
        tok_raw.decode_sync(&ref_comb, false).unwrap()
    );

    // 3. Added token straddling seam: Turn 1 generates `"ab</thi"` (length cutoff),
    //    Turn 2 completes `"ab</think>done"`. Guard 2 must NOT split mid-`</think>`.
    tok_raw.clear_turn_token_history();
    let p1_add = tok_raw
        .apply_chat_template_with_config(&[msg("user", "Hi")], true, &cfg, true)
        .unwrap();
    let mut gen_add = vec![id_a, id_b];
    gen_add.extend(tok_raw.encode_sync("</thi", Some(false)).unwrap());
    tok_raw.record_turn_token_history(salt, &p1_add, &gen_add, "length", im_end, &[], false);
    let t2_add = vec![
        msg("user", "Hi"),
        msg("assistant", "ab</think>done"),
        msg("user", "ok"),
    ];
    let p2_add = tok_raw
        .apply_chat_template_with_config(&t2_add, true, &cfg, true)
        .unwrap();
    let think_end_id = tok_raw.think_end_id().unwrap();
    assert_eq!(&p2_add[p1_add.len()..p1_add.len() + 2], &[id_a, id_b]);
    assert!(
        p2_add[p1_add.len()..].contains(&think_end_id),
        "straddling `</think>` must be backed off and encoded as its real added token ID"
    );
    let ref_add = tok_raw
        .apply_chat_template_with_config(&t2_add, true, &cfg, false)
        .unwrap();
    assert_eq!(
        tok_raw.decode_sync(&p2_add, false).unwrap(),
        tok_raw.decode_sync(&ref_add, false).unwrap()
    );

    // 4. Metaspace `prepend_scheme = Always`: splitting `"ab"` -> `"abc"` mid-word would
    //    prepend a spurious `▁` to `"c"` (`▁c` -> `" c"`). Guard 3 must reject the
    //    spurious splice and preserve exact text fidelity.
    let tok_ms = build_metaspace_tokenizer(PrependScheme::Always);
    let ms_im_end = tok_ms.im_end_id().unwrap();
    let ms_a = tok_ms.inner().token_to_id("\u{2581}a").unwrap();
    let ms_b = tok_ms.inner().token_to_id("b").unwrap();
    let p1_ms = tok_ms
        .apply_chat_template_with_config(&[msg("user", "hello")], true, &cfg, true)
        .unwrap();
    tok_ms.record_turn_token_history(
        salt,
        &p1_ms,
        &[ms_a, ms_b, ms_im_end],
        "stop",
        ms_im_end,
        &[],
        false,
    );
    // Diverges mid-word (`"ab"` -> `"abc"`): suffix `"c..."` would encode with spurious `▁c`.
    let t2_ms_mid = vec![
        msg("user", "hello"),
        msg("assistant", "abc"),
        msg("user", "world"),
    ];
    let p2_ms_mid = tok_ms
        .apply_chat_template_with_config(&t2_ms_mid, true, &cfg, true)
        .unwrap();
    let ref_ms_mid = tok_ms
        .apply_chat_template_with_config(&t2_ms_mid, true, &cfg, false)
        .unwrap();
    assert_eq!(
        tok_ms.decode_sync(&p2_ms_mid, false).unwrap(),
        tok_ms.decode_sync(&ref_ms_mid, false).unwrap(),
        "Metaspace mid-word seam must never inject a spurious leading space"
    );

    // Normal Metaspace turn-end seam (`"ab"` followed by added token `<|im_end|>`):
    // MUST splice cleanly and preserve split `[▁a, b]`!
    let t2_ms_ok = vec![
        msg("user", "hello"),
        msg("assistant", "ab"),
        msg("user", "world"),
    ];
    let p2_ms_ok = tok_ms
        .apply_chat_template_with_config(&t2_ms_ok, true, &cfg, true)
        .unwrap();
    assert_eq!(
        &p2_ms_ok[p1_ms.len()..p1_ms.len() + 2],
        &[ms_a, ms_b],
        "Metaspace turn-end seam before added <|im_end|> must preserve split tokens"
    );

    // 5. NFC Hangul Jamo composition across seam (`U+1100` + `U+1161` -> `U+AC00`):
    //    `U+1161` has combining class 0, so combining-mark checks alone would miss it.
    //    `normalizer_crosses_seam` must back off past `U+1100` so the edited reply
    //    produces the exact NFC-composed `U+AC00` tokens while still preserving
    //    earlier split `[id_a, id_b]` before `U+1100`.
    {
        use tokenizers::normalizers::unicode::NFC;

        let base_nfc = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("a", "b")]);
        let mut raw_nfc = (*base_nfc.inner()).clone();
        raw_nfc.with_normalizer(Some(NFC)).unwrap();
        let tok_nfc =
            Qwen3Tokenizer::from_tokenizer(raw_nfc, Some(SIMPLE_CHATML_TEMPLATE.to_string()))
                .unwrap();
        let nfc_a = tok_nfc.inner().token_to_id(&byte_level_str("a")).unwrap();
        let nfc_b = tok_nfc.inner().token_to_id(&byte_level_str("b")).unwrap();
        let nfc_im_end = tok_nfc.im_end_id().unwrap();

        let p1_jamo = tok_nfc
            .apply_chat_template_with_config(&[msg("user", "Hi")], true, &cfg, true)
            .unwrap();
        let mut gen_jamo = vec![nfc_a, nfc_b];
        gen_jamo.extend(tok_nfc.encode_sync("\u{1100}", Some(false)).unwrap());
        gen_jamo.push(nfc_im_end);
        tok_nfc.record_turn_token_history(
            salt,
            &p1_jamo,
            &gen_jamo,
            "stop",
            nfc_im_end,
            &[],
            false,
        );

        // Caller extends the recorded reply ending in U+1100 with U+1161.
        let t2_jamo = vec![
            msg("user", "Hi"),
            msg("assistant", "ab\u{1100}\u{1161}"),
            msg("user", "ok"),
        ];
        let p2_jamo = tok_nfc
            .apply_chat_template_with_config(&t2_jamo, true, &cfg, true)
            .unwrap();
        let ref_jamo = tok_nfc
            .apply_chat_template_with_config(&t2_jamo, true, &cfg, false)
            .unwrap();
        assert_eq!(
            &p2_jamo[p1_jamo.len()..p1_jamo.len() + 2],
            &[nfc_a, nfc_b],
            "earlier split [a, b] before U+1100 must still be preserved"
        );
        assert_eq!(
            tok_nfc.decode_sync(&p2_jamo, false).unwrap(),
            tok_nfc.decode_sync(&ref_jamo, false).unwrap(),
            "NFC Hangul Jamo seam must compose U+1100 + U+1161 -> U+AC00 identically to cold render"
        );
        assert!(
            tok_nfc
                .decode_sync(&p2_jamo, false)
                .unwrap()
                .contains('\u{AC00}'),
            "spliced tokens must contain composed Hangul syllable U+AC00"
        );
    }
}

#[test]
fn cache_salt_isolation_clear_and_one_shot_bypass() {
    let tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可")]);
    let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
    let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
    let id_buke = tok.inner().token_to_id(&byte_level_str("不可")).unwrap();
    let im_end = tok.im_end_id().unwrap();

    let cfg_a = ChatConfig {
        cache_salt: Some("tenant-A".to_string()),
        ..Default::default()
    };
    let cfg_b = ChatConfig {
        cache_salt: Some("tenant-B".to_string()),
        ..Default::default()
    };
    let salt_a = mlx_core::engine::params::cache_salt(cfg_a.cache_salt.as_deref());

    let t1 = vec![msg("user", "Hi")];
    let p1_a = tok
        .apply_chat_template_with_config(&t1, true, &cfg_a, true)
        .unwrap();
    tok.record_turn_token_history(
        salt_a,
        &p1_a,
        &[id_bu, id_ke, im_end],
        "stop",
        im_end,
        &[],
        false,
    );

    let t2 = vec![
        msg("user", "Hi"),
        msg("assistant", "不可"),
        msg("user", "Go"),
    ];

    // Tenant B must NEVER see Tenant A's split tokens.
    let p2_b = tok
        .apply_chat_template_with_config(&t2, true, &cfg_b, true)
        .unwrap();
    assert!(
        p2_b[p1_a.len()..].contains(&id_buke),
        "salt B must re-encode cleanly without leaking salt A's split tokens"
    );

    // One-shot render (`preserve_thinking = false`) on Tenant A must NOT read history.
    let p2_oneshot = tok
        .apply_chat_template_with_config(&t2, true, &cfg_a, false)
        .unwrap();
    assert!(
        p2_oneshot[p1_a.len()..].contains(&id_buke),
        "preserve_thinking = false must bypass TurnTokenHistory"
    );

    // Tenant A with `preserve_thinking = true` hits history.
    let p2_a = tok
        .apply_chat_template_with_config(&t2, true, &cfg_a, true)
        .unwrap();
    assert_eq!(&p2_a[p1_a.len()..p1_a.len() + 2], &[id_bu, id_ke]);

    // Clearing history (`ResetScope::Command`) removes Tenant A's entry.
    tok.clear_turn_token_history();
    let p2_a_after_clear = tok
        .apply_chat_template_with_config(&t2, true, &cfg_a, true)
        .unwrap();
    assert!(
        p2_a_after_clear[p1_a.len()..].contains(&id_buke),
        "after clear_turn_token_history(), Turn 2 must re-encode cleanly"
    );
}

#[test]
fn eos_stripping_rules() {
    let tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("a", "b")]);
    let id_a = tok.inner().token_to_id(&byte_level_str("a")).unwrap();
    let id_b = tok.inner().token_to_id(&byte_level_str("b")).unwrap();
    let im_end = tok.im_end_id().unwrap();
    let extra_eos = tok.inner().token_to_id("<|endoftext|>").unwrap();

    let cfg = ChatConfig {
        cache_salt: Some("eos".to_string()),
        ..Default::default()
    };
    let salt = mlx_core::engine::params::cache_salt(cfg.cache_salt.as_deref());
    let t1 = vec![msg("user", "Hi")];

    // 1. "stop" with trailing primary EOS -> strips EOS, preserves [id_a, id_b].
    let p1 = tok
        .apply_chat_template_with_config(&t1, true, &cfg, true)
        .unwrap();
    tok.record_turn_token_history(salt, &p1, &[id_a, id_b, im_end], "stop", im_end, &[], false);
    {
        let guard = tok.turn_history_for_test().lock().unwrap();
        let entry = guard.jinja_entries.back().unwrap();
        assert_eq!(&entry.tokens[p1.len()..], &[id_a, id_b]);
    }

    // 2. "stop" (pre-finalize for tool_calls) with trailing extra EOS -> strips extra EOS.
    tok.clear_turn_token_history();
    let p1 = tok
        .apply_chat_template_with_config(&t1, true, &cfg, true)
        .unwrap();
    tok.record_turn_token_history(
        salt,
        &p1,
        &[id_a, id_b, extra_eos],
        "stop",
        im_end,
        &[extra_eos],
        false,
    );
    {
        let guard = tok.turn_history_for_test().lock().unwrap();
        let entry = guard.jinja_entries.back().unwrap();
        assert_eq!(&entry.tokens[p1.len()..], &[id_a, id_b]);
    }

    // 3. "length" -> keeps ALL generated tokens (never strips the last token).
    tok.clear_turn_token_history();
    let p1 = tok
        .apply_chat_template_with_config(&t1, true, &cfg, true)
        .unwrap();
    tok.record_turn_token_history(salt, &p1, &[id_a, id_b], "length", im_end, &[], false);
    {
        let guard = tok.turn_history_for_test().lock().unwrap();
        let entry = guard.jinja_entries.back().unwrap();
        assert_eq!(&entry.tokens[p1.len()..], &[id_a, id_b]);
    }

    // 4. "cancelled" -> keeps ALL generated tokens (even if last token isn't stripped).
    tok.clear_turn_token_history();
    let p1 = tok
        .apply_chat_template_with_config(&t1, true, &cfg, true)
        .unwrap();
    tok.record_turn_token_history(salt, &p1, &[id_a, id_b], "cancelled", im_end, &[], false);
    {
        let guard = tok.turn_history_for_test().lock().unwrap();
        let entry = guard.jinja_entries.back().unwrap();
        assert_eq!(&entry.tokens[p1.len()..], &[id_a, id_b]);
    }

    // 5. "stop" with ONLY EOS token -> generated_body is empty -> skips recording!
    tok.clear_turn_token_history();
    let p1 = tok
        .apply_chat_template_with_config(&t1, true, &cfg, true)
        .unwrap();
    tok.record_turn_token_history(salt, &p1, &[im_end], "stop", im_end, &[], false);
    {
        let guard = tok.turn_history_for_test().lock().unwrap();
        assert!(guard.jinja_entries.is_empty());
    }
}

#[test]
fn jinja_replay_preserves_real_control_delimiters_over_ordinary_tokens() {
    let tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("a", "b")]);
    let id_a = tok.inner().token_to_id(&byte_level_str("a")).unwrap();
    let id_b = tok.inner().token_to_id(&byte_level_str("b")).unwrap();
    let im_end = tok.im_end_id().unwrap();
    let think_end = tok.inner().token_to_id("</think>").unwrap();
    let salt = mlx_core::engine::params::cache_salt(Some("tenant-delim"));
    let cfg = ChatConfig {
        cache_salt: Some("tenant-delim".to_string()),
        ..Default::default()
    };

    // Helper: encode `text` strictly into ordinary single-byte tokens (never added tokens).
    let ordinary_bytes = |s: &str| -> Vec<u32> {
        s.as_bytes()
            .iter()
            .map(|&b| {
                let sym = byte_level_str(&String::from_utf8(vec![b]).unwrap());
                tok.inner().token_to_id(&sym).unwrap()
            })
            .collect()
    };

    // 1. Closing delimiter `<|im_end|>` covered entirely inside copied prefix:
    //    Turn 1 emits split `[a, b]` followed by ORDINARY byte tokens spelling
    //    `<|im_end|>` (not `im_end`!). On Turn 2, the template emits a real
    //    `<|im_end|>\n` right after `"ab"`. Guard 2 MUST back off before
    //    `<|im_end|>` so `[a, b]` is preserved AND `<|im_end|>` is the real
    //    control token ID!
    let p1 = tok
        .apply_chat_template_with_config(&[msg("user", "Hi")], true, &cfg, true)
        .unwrap();
    let mut gen1 = vec![id_a, id_b];
    gen1.extend(ordinary_bytes("<|im_end|>"));
    tok.record_turn_token_history(salt, &p1, &gen1, "length", im_end, &[], false);

    let t2 = vec![
        msg("user", "Hi"),
        msg("assistant", "ab"),
        msg("user", "Next"),
    ];
    let p2 = tok
        .apply_chat_template_with_config(&t2, true, &cfg, true)
        .unwrap();
    let p2_baseline = tok
        .apply_chat_template_with_config(&t2, true, &cfg, false)
        .unwrap();

    assert_eq!(
        &p2[p1.len()..p1.len() + 2],
        &[id_a, id_b],
        "split [a, b] before the closing delimiter must still be preserved"
    );
    assert_eq!(
        p2[p1.len() + 2],
        im_end,
        "template's real <|im_end|> delimiter must NOT be replaced with ordinary tokens"
    );
    assert_eq!(
        p2.iter().filter(|&&id| id == im_end).count(),
        p2_baseline.iter().filter(|&&id| id == im_end).count(),
        "exact same number of real <|im_end|> control tokens as canonical encoding"
    );
    assert_eq!(
        tok.decode_sync(&p2, false).unwrap(),
        tok.decode_sync(&p2_baseline, false).unwrap()
    );

    // 2. Added `</think>` delimiter emitted as ordinary bytes mid-reply:
    //    Turn 1 emits `<think>\nab` (split `[a, b]`) + ordinary bytes `</think>\n\nab`.
    //    Turn 2 renders with real `</think>` added token.
    tok.clear_turn_token_history();
    let p1_think = tok
        .apply_chat_template_with_config(&[msg("user", "Think")], true, &cfg, true)
        .unwrap();
    let mut gen_think = Vec::new();
    gen_think.extend(tok.encode_sync("<think>\n", Some(false)).unwrap());
    gen_think.push(id_a);
    gen_think.push(id_b);
    gen_think.extend(ordinary_bytes("\n</think>\n\nab"));
    tok.record_turn_token_history(salt, &p1_think, &gen_think, "length", im_end, &[], false);

    let mut asst_think = msg("assistant", "ab");
    asst_think.reasoning_content = Some("ab".to_string());
    let t2_think = vec![msg("user", "Think"), asst_think, msg("user", "More")];
    let p2_think = tok
        .apply_chat_template_with_config(&t2_think, true, &cfg, true)
        .unwrap();
    // Baseline on a different (empty) salt with `preserve_thinking = true` so
    // the template still renders `<think>...</think>` canonically.
    let cfg_clean = ChatConfig {
        cache_salt: Some("tenant-delim-clean-baseline".to_string()),
        ..Default::default()
    };
    let p2_think_base = tok
        .apply_chat_template_with_config(&t2_think, true, &cfg_clean, true)
        .unwrap();
    assert_eq!(
        p2_think.iter().filter(|&&id| id == think_end).count(),
        1,
        "spliced Turn 2 must emit the real </think> added token"
    );
    assert_eq!(
        p2_think.iter().filter(|&&id| id == think_end).count(),
        p2_think_base.iter().filter(|&&id| id == think_end).count(),
        "real </think> added token must never be replaced by ordinary byte tokens"
    );
    // Split [a, b] inside the thinking prefix BEFORE `</think>` is still rescued!
    let think_open_len = tok.encode_sync("<think>\n", Some(false)).unwrap().len();
    assert_eq!(
        &p2_think[p1_think.len() + think_open_len..p1_think.len() + think_open_len + 2],
        &[id_a, id_b]
    );

    // 3. Exact full-text match where recorded entry had ordinary `<|im_end|>` bytes:
    //    Guard 2 must run BEFORE the exact-match early return so ordinary bytes
    //    never replace the canonical `<|im_end|>` token.
    tok.clear_turn_token_history();
    let (p_exact_1, _) = tok
        .encode_prompt_with_history("<|im_start|>user\nhi<|im_end|>", Some(salt))
        .unwrap();
    let mut gen_exact = vec![id_a, id_b];
    gen_exact.extend(ordinary_bytes("<|im_end|>"));
    tok.record_turn_token_history(salt, &p_exact_1, &gen_exact, "length", im_end, &[], false);
    let exact_query = "<|im_start|>user\nhi<|im_end|>ab<|im_end|>";
    let (p_exact_2, _) = tok
        .encode_prompt_with_history(exact_query, Some(salt))
        .unwrap();
    assert_eq!(
        p_exact_2.last().copied(),
        Some(im_end),
        "exact-length match must still emit real <|im_end|> control token"
    );
    assert_eq!(
        &p_exact_2[p_exact_1.len()..p_exact_1.len() + 2],
        &[id_a, id_b]
    );
}

#[test]
fn active_prompt_pin_survives_concurrent_pending_eviction_and_releases_on_drop() {
    let tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可")]);
    let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
    let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
    let im_end = tok.im_end_id().unwrap();
    let salt_slow = mlx_core::engine::params::cache_salt(Some("slow-tenant"));
    let cfg_slow = ChatConfig {
        cache_salt: Some("slow-tenant".to_string()),
        ..Default::default()
    };

    // Slow Turn 1 renders and pins its prompt at admission.
    let slow_t1 = vec![msg("user", "Slow turn prompt")];
    let p1 = tok
        .apply_chat_template_with_config(&slow_t1, true, &cfg_slow, true)
        .unwrap();
    let pin = tok
        .pin_pending_prompt(salt_slow, &p1)
        .expect("rendered prompt must pin cleanly");
    {
        let guard = tok.turn_history_for_test().lock().unwrap();
        assert_eq!(guard.active_prompts.len(), 1);
        assert!(guard.active_bytes > 0);
    }

    // 100 distinct concurrent renders across other salts completely flush
    // `pending_prompts` (> MAX_PENDING_PROMPTS = 64).
    for i in 0..100usize {
        let other_cfg = ChatConfig {
            cache_salt: Some(format!("burst-tenant-{i}")),
            ..Default::default()
        };
        let _ = tok
            .apply_chat_template_with_config(
                &[msg("user", &format!("Burst request #{i} payload"))],
                true,
                &other_cfg,
                true,
            )
            .unwrap();
    }
    {
        let guard = tok.turn_history_for_test().lock().unwrap();
        assert!(
            guard.pending_prompts.len() <= MAX_PENDING_PROMPTS,
            "pending_prompts must remain bounded"
        );
        assert_eq!(
            guard.active_prompts.len(),
            1,
            "active pin must survive concurrent pending eviction"
        );
    }

    // Slow Turn 1 finally finishes while its pin is still live.
    tok.record_turn_token_history_with_pin(
        salt_slow,
        &p1,
        &[id_bu, id_ke, im_end],
        "stop",
        im_end,
        &[],
        false,
        TurnHistoryPin::Pinned(&pin),
    );
    drop(pin);
    {
        let guard = tok.turn_history_for_test().lock().unwrap();
        assert!(
            guard.active_prompts.is_empty(),
            "dropping PendingPromptPin must release active slot"
        );
        assert_eq!(
            guard.active_bytes, 0,
            "active_bytes must return to 0 on drop"
        );
    }

    // Slow Turn 2 must preserve split [id_bu, id_ke] from Slow Turn 1!
    let slow_t2 = vec![
        msg("user", "Slow turn prompt"),
        msg("assistant", "不可"),
        msg("user", "Next"),
    ];
    let p2 = tok
        .apply_chat_template_with_config(&slow_t2, true, &cfg_slow, true)
        .unwrap();
    assert_eq!(
        &p2[p1.len()..p1.len() + 2],
        &[id_bu, id_ke],
        "slow turn recorded via active pin must preserve split BPE tokens on Turn 2"
    );

    // Cancelled turn: pin acquired and dropped without completing leaks zero bytes.
    let cancel_pin = tok
        .pin_pending_prompt(salt_slow, &p2)
        .expect("second prompt must pin");
    drop(cancel_pin);
    {
        let guard = tok.turn_history_for_test().lock().unwrap();
        assert!(guard.active_prompts.is_empty());
        assert_eq!(guard.active_bytes, 0);
    }

    // Unpinned fallback: even if `pending_prompts` was flushed without holding
    // a pin, `record_turn_token_history` reconstructs prompt metadata from
    // `logical_prompt_tokens` and still records the turn!
    tok.clear_turn_token_history();
    let fallback_t1 = vec![msg("user", "Fallback turn prompt")];
    let p_fb1 = tok
        .apply_chat_template_with_config(&fallback_t1, true, &cfg_slow, true)
        .unwrap();
    for i in 0..80usize {
        let other_cfg = ChatConfig {
            cache_salt: Some(format!("flush-{i}")),
            ..Default::default()
        };
        let _ = tok
            .apply_chat_template_with_config(
                &[msg("user", &format!("Flush #{i}"))],
                true,
                &other_cfg,
                true,
            )
            .unwrap();
    }
    tok.record_turn_token_history(
        salt_slow,
        &p_fb1,
        &[id_bu, id_ke, im_end],
        "stop",
        im_end,
        &[],
        false,
    );
    let fallback_t2 = vec![
        msg("user", "Fallback turn prompt"),
        msg("assistant", "不可"),
        msg("user", "Again"),
    ];
    let p_fb2 = tok
        .apply_chat_template_with_config(&fallback_t2, true, &cfg_slow, true)
        .unwrap();
    assert_eq!(
        &p_fb2[p_fb1.len()..p_fb1.len() + 2],
        &[id_bu, id_ke],
        "unpinned fallback reconstruction must still record completed turn"
    );
}

#[test]
fn concurrent_same_salt_nfc_and_nfd_renders_keep_distinct_pins() {
    use tokenizers::normalizers::unicode::NFC;

    // Build a ByteLevel BPE tokenizer with NFC normalization (matching
    // Qwen3.5/3.6/3.8 checkpoints) so NFC `"Café"` and NFD `"Cafe\u{0301}"`
    // encode to identical token IDs while having different raw UTF-8 bytes.
    let mut tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可")]);
    let mut raw = (*tok.inner()).clone();
    raw.with_normalizer(Some(NFC)).unwrap();
    tok = Qwen3Tokenizer::from_tokenizer(raw, Some(SIMPLE_CHATML_TEMPLATE.to_string())).unwrap();

    let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
    let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
    let id_x = tok.inner().token_to_id(&byte_level_str("x")).unwrap();
    let im_end = tok.im_end_id().unwrap();
    let salt = mlx_core::engine::params::cache_salt(Some("shared-tenant"));
    let cfg = ChatConfig {
        cache_salt: Some("shared-tenant".to_string()),
        ..Default::default()
    };

    let nfc_prompt = "Caf\u{00E9}"; // composed (5 bytes)
    let nfd_prompt = "Cafe\u{0301}"; // decomposed (6 bytes)
    assert_ne!(nfc_prompt.as_bytes(), nfd_prompt.as_bytes());

    // Owner A renders NFC prompt and pins it while in-flight.
    let p_nfc = tok
        .apply_chat_template_with_config(&[msg("user", nfc_prompt)], true, &cfg, true)
        .unwrap();
    let pin_nfc = tok
        .pin_pending_prompt(salt, &p_nfc)
        .expect("NFC render must pin");

    // Concurrently (before Owner A completes!), Owner B renders NFD prompt
    // on the SAME cache_salt. NFC normalization yields identical token IDs!
    let p_nfd = tok
        .apply_chat_template_with_config(&[msg("user", nfd_prompt)], true, &cfg, true)
        .unwrap();
    assert_eq!(
        p_nfc, p_nfd,
        "NFC and NFD prompts must produce identical token IDs under NFC normalizer"
    );
    let pin_nfd = tok
        .pin_pending_prompt(salt, &p_nfd)
        .expect("NFD render must get its own distinct pin");

    {
        let guard = tok.turn_history_for_test().lock().unwrap();
        assert_eq!(
            guard.active_prompts.len(),
            2,
            "concurrent NFC and NFD renders must NOT clobber each other's active pin"
        );
    }

    // Owner B finishes first with `[不, 可]`; Owner A finishes second with `[不, 可, x]`.
    tok.record_turn_token_history_with_pin(
        salt,
        &p_nfd,
        &[id_bu, id_ke, im_end],
        "stop",
        im_end,
        &[],
        false,
        TurnHistoryPin::Pinned(&pin_nfd),
    );
    drop(pin_nfd);

    tok.record_turn_token_history_with_pin(
        salt,
        &p_nfc,
        &[id_bu, id_ke, id_x, im_end],
        "stop",
        im_end,
        &[],
        false,
        TurnHistoryPin::Pinned(&pin_nfc),
    );
    drop(pin_nfc);

    {
        let guard = tok.turn_history_for_test().lock().unwrap();
        assert!(guard.active_prompts.is_empty());
        assert_eq!(guard.active_bytes, 0);
    }

    // Owner B resends its original NFD spelling on Turn 2 -> preserves `[id_bu, id_ke]`!
    let p2_nfd = tok
        .apply_chat_template_with_config(
            &[
                msg("user", nfd_prompt),
                msg("assistant", "不可"),
                msg("user", "more"),
            ],
            true,
            &cfg,
            true,
        )
        .unwrap();
    assert_eq!(
        &p2_nfd[p_nfd.len()..p_nfd.len() + 2],
        &[id_bu, id_ke],
        "Owner B's NFD Turn 2 must match its own recorded NFD entry"
    );

    // Owner A resends its original NFC spelling on Turn 2 -> preserves `[id_bu, id_ke, id_x]`!
    let p2_nfc = tok
        .apply_chat_template_with_config(
            &[
                msg("user", nfc_prompt),
                msg("assistant", "不可x"),
                msg("user", "more"),
            ],
            true,
            &cfg,
            true,
        )
        .unwrap();
    assert_eq!(
        &p2_nfc[p_nfc.len()..p_nfc.len() + 3],
        &[id_bu, id_ke, id_x],
        "Owner A's NFC Turn 2 must match its own recorded NFC entry"
    );

    // Live continuation isolation (Round 3 Finding 1):
    // Peer A (NFC) pins Turn 2 (`p2_nfc_split`, containing `[id_bu, id_ke]`).
    // Concurrently, Peer B (NFD) renders `full_tokens` with merged `id_buke`
    // (different from `p2_nfc_split`), then runs `register_and_pin_continuation_prompt`
    // whose `continuation_comparison_tokens` happens to equal `p2_nfc_split`!
    // Peer B MUST get its OWN NFD pin (never borrowing Peer A's NFC pin).
    let peer_a_t2_msgs = vec![
        msg("user", nfc_prompt),
        msg("assistant", "不可"),
        msg("user", "more"),
    ];
    // Note: Turn 1 for Owner A had `"不可x"`, while Owner B had `"不可"`.
    // Record a fresh NFC Turn 1 `"不可"` too so BOTH NFC and NFD entries exist
    // for `cached_split = p_nfc ++ [id_bu, id_ke]`.
    let p_nfc_fresh = tok
        .apply_chat_template_with_config(&[msg("user", nfc_prompt)], true, &cfg, true)
        .unwrap();
    let pin_nfc_fresh = tok.pin_pending_prompt(salt, &p_nfc_fresh).unwrap();
    tok.record_turn_token_history_with_pin(
        salt,
        &p_nfc_fresh,
        &[id_bu, id_ke, im_end],
        "stop",
        im_end,
        &[],
        false,
        TurnHistoryPin::Pinned(&pin_nfc_fresh),
    );
    drop(pin_nfc_fresh);

    // Peer A renders Turn 2 (NFC) -> gets `p2_split`, pins it while in-flight.
    let p2_peer_a = tok
        .apply_chat_template_with_config(&peer_a_t2_msgs, true, &cfg, true)
        .unwrap();
    assert_eq!(&p2_peer_a[p_nfc.len()..p_nfc.len() + 2], &[id_bu, id_ke]);
    let pin_peer_a = tok
        .pin_pending_prompt(salt, &p2_peer_a)
        .expect("Peer A Turn 2 must pin");

    // Peer B (NFD) renders a fresh prompt whose `full_tokens` differ from
    // `p2_peer_a` (simulate `full_tokens` having merged `id_buke` by encoding
    // via a baseline render, then stashing NFD's raw render into pending_prompts).
    let peer_b_t2_msgs = vec![
        msg("user", nfd_prompt),
        msg("assistant", "不可"),
        msg("user", "more"),
    ];
    // Force a merged `full_tokens` for Peer B by rendering with a different text
    // or baseline, while its live continuation has `cached_split ++ suffix_tokens == p2_peer_a`.
    let mut cached_split = p_nfd.clone();
    cached_split.extend_from_slice(&[id_bu, id_ke]);
    let suffix_text = "<|im_end|><|im_start|>usermore<|im_end|><|im_start|>assistant";
    let suffix_tokens = tok.encode_sync(suffix_text, Some(false)).unwrap();
    let mut cont_tokens = cached_split.clone();
    cont_tokens.extend_from_slice(&suffix_tokens);
    assert_eq!(cont_tokens, p2_peer_a);

    // Render Peer B's NFD fresh prompt (we simulate a different `full_tokens`
    // length/hash so `cont_tokens != full_tokens`, e.g. from a fresh merged render).
    let full_tokens_merged = tok
        .apply_chat_template_with_config(&peer_b_t2_msgs, true, &cfg, false)
        .unwrap();
    assert_ne!(cont_tokens, full_tokens_merged);
    // Stash Peer B's NFD raw render under `full_tokens_merged` to mirror admission.
    let nfd_t2_text = tok.decode_sync(&p2_nfd, false).unwrap();
    let nfd_t2_raw = nfd_t2_text.replacen(nfc_prompt, nfd_prompt, 1);
    assert!(nfd_t2_raw.contains(nfd_prompt));
    let (full_offs_u32, full_clean) = offsets_and_clean_split_from_encode(
        &nfd_t2_raw,
        Qwen3Tokenizer::encode_internal(
            tok.inner_tokenizer_arc(),
            nfd_t2_raw.as_str(),
            Some(false),
        )
        .unwrap()
        .get_offsets(),
        0,
    )
    .unwrap();
    tok.turn_history_for_test()
        .lock()
        .unwrap()
        .stash_pending(PendingRenderedPrompt {
            prompt_hash: hash_tokens(&full_tokens_merged),
            cache_salt: salt,
            text_hash: hash_bytes(nfd_t2_raw.as_bytes()),
            text: nfd_t2_raw,
            prompt_ids_len: full_tokens_merged.len(),
            offsets: full_offs_u32,
            clean_split: full_clean,
            first_gen_byte: None,
            approx_bytes: 512,
            access_seq: 0,
        });

    let pin_peer_b_cont = tok
        .register_and_pin_continuation_prompt(
            salt,
            &full_tokens_merged,
            &cached_split,
            suffix_text,
            &suffix_tokens,
            &cont_tokens,
        )
        .expect("Peer B continuation must register its own NFD pin");

    {
        let guard = tok.turn_history_for_test().lock().unwrap();
        assert_eq!(
            guard.active_prompts.len(),
            2,
            "Peer B's NFD continuation must NOT borrow Peer A's active NFC pin"
        );
        assert_ne!(
            pin_peer_b_cont.key, pin_peer_a.key,
            "Peer B's NFD continuation pin must carry NFD text_hash, not Peer A's NFC text_hash"
        );
    }

    // Complete Peer B's continuation with `[id_bu, id_ke, id_x]` and verify
    // Peer B's next NFD SessionStart hits it!
    tok.record_turn_token_history_with_pin(
        salt,
        &cont_tokens,
        &[id_bu, id_ke, id_x, im_end],
        "stop",
        im_end,
        &[],
        false,
        TurnHistoryPin::Pinned(&pin_peer_b_cont),
    );
    drop(pin_peer_b_cont);
    drop(pin_peer_a);

    let peer_b_t3_msgs = vec![
        msg("user", nfd_prompt),
        msg("assistant", "不可"),
        msg("user", "more"),
        msg("assistant", "不可x"),
        msg("user", "next"),
    ];
    let p3_peer_b = tok
        .apply_chat_template_with_config(&peer_b_t3_msgs, true, &cfg, true)
        .unwrap();
    assert_eq!(
        &p3_peer_b[cont_tokens.len()..cont_tokens.len() + 3],
        &[id_bu, id_ke, id_x],
        "Peer B's NFD Turn 3 SessionStart must hit its continuation-recorded NFD entry"
    );
}

#[test]
fn divergent_continuation_preserves_raw_suffix_unicode_spelling_for_nfc_and_nfd() {
    use tokenizers::normalizers::unicode::NFC;

    let mut tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可")]);
    let mut raw = (*tok.inner()).clone();
    raw.with_normalizer(Some(NFC)).unwrap();
    tok = Qwen3Tokenizer::from_tokenizer(raw, Some(SIMPLE_CHATML_TEMPLATE.to_string())).unwrap();

    let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
    let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
    let id_x = tok.inner().token_to_id(&byte_level_str("x")).unwrap();
    let id_y = tok.inner().token_to_id(&byte_level_str("y")).unwrap();
    let im_end = tok.im_end_id().unwrap();
    let salt = mlx_core::engine::params::cache_salt(Some("shared-tenant-suffix"));
    let cfg = ChatConfig {
        cache_salt: Some("shared-tenant-suffix".to_string()),
        ..Default::default()
    };

    let nfc_msg = "Caf\u{00E9}"; // 5 bytes
    let nfd_msg = "Cafe\u{0301}"; // 6 bytes
    assert_ne!(nfc_msg.as_bytes(), nfd_msg.as_bytes());

    // Turn 1: ASCII user prompt, assistant generates split `[id_bu, id_ke]`.
    let p1 = tok
        .apply_chat_template_with_config(&[msg("user", "start")], true, &cfg, true)
        .unwrap();
    let pin1 = tok.pin_pending_prompt(salt, &p1).unwrap();
    tok.record_turn_token_history_with_pin(
        salt,
        &p1,
        &[id_bu, id_ke, im_end],
        "stop",
        im_end,
        &[],
        false,
        TurnHistoryPin::Pinned(&pin1),
    );
    drop(pin1);

    let mut cached_split = p1.clone();
    cached_split.extend_from_slice(&[id_bu, id_ke]);

    // Decoded suffix (as produced by `render_live_continuation` from NFC decode):
    let decoded_suffix_nfc =
        format!("<|im_end|><|im_start|>user{nfc_msg}<|im_end|><|im_start|>assistant");
    let suffix_tokens = tok.encode_sync(&decoded_suffix_nfc, Some(false)).unwrap();
    let mut cont_tokens = cached_split.clone();
    cont_tokens.extend_from_slice(&suffix_tokens);

    // Helper to simulate `admit_paged_turn` when `full_tokens` has merged `id_buke`
    // (divergent from `cont_tokens`) while `pending_prompts` holds the raw render.
    let stash_merged_full = |user_t2: &str| -> Vec<u32> {
        let msgs = vec![
            msg("user", "start"),
            msg("assistant", "不可"),
            msg("user", user_t2),
        ];
        let full_merged = tok
            .apply_chat_template_with_config(&msgs, true, &cfg, false)
            .unwrap();
        assert_ne!(full_merged, cont_tokens);
        let raw_text = format!(
            "<|im_start|>userstart<|im_end|><|im_start|>assistant不可<|im_end|><|im_start|>user{user_t2}<|im_end|><|im_start|>assistant"
        );
        let enc = Qwen3Tokenizer::encode_internal(
            tok.inner_tokenizer_arc(),
            raw_text.as_str(),
            Some(false),
        )
        .unwrap();
        assert_eq!(enc.get_ids(), full_merged.as_slice());
        let (offs_u32, clean) =
            offsets_and_clean_split_from_encode(&raw_text, enc.get_offsets(), 0).unwrap();
        tok.turn_history_for_test()
            .lock()
            .unwrap()
            .stash_pending(PendingRenderedPrompt {
                prompt_hash: hash_tokens(&full_merged),
                cache_salt: salt,
                text_hash: hash_bytes(raw_text.as_bytes()),
                text: raw_text,
                prompt_ids_len: full_merged.len(),
                offsets: offs_u32,
                clean_split: clean,
                first_gen_byte: None,
                approx_bytes: 512,
                access_seq: 0,
            });
        full_merged
    };

    // Peer A (NFC in new user message) and Peer B (NFD in new user message)
    // both run divergent live continuations concurrently on the same salt.
    let full_a = stash_merged_full(nfc_msg);
    let pin_a = tok
        .register_and_pin_continuation_prompt(
            salt,
            &full_a,
            &cached_split,
            &decoded_suffix_nfc,
            &suffix_tokens,
            &cont_tokens,
        )
        .expect("NFC divergent continuation must pin");

    let full_b = stash_merged_full(nfd_msg);
    assert_eq!(full_a, full_b);
    let pin_b = tok
        .register_and_pin_continuation_prompt(
            salt,
            &full_b,
            &cached_split,
            &decoded_suffix_nfc,
            &suffix_tokens,
            &cont_tokens,
        )
        .expect("NFD divergent continuation must pin");

    assert_ne!(
        pin_a.key, pin_b.key,
        "NFC and NFD newly appended user messages must produce distinct pin keys"
    );
    {
        let guard = tok.turn_history_for_test().lock().unwrap();
        assert_eq!(guard.active_prompts.len(), 2);
    }

    // Complete Peer A with `[id_bu, id_ke, id_x]` and Peer B with `[id_bu, id_ke, id_y]`.
    tok.record_turn_token_history_with_pin(
        salt,
        &cont_tokens,
        &[id_bu, id_ke, id_x, im_end],
        "stop",
        im_end,
        &[],
        false,
        TurnHistoryPin::Pinned(&pin_a),
    );
    drop(pin_a);

    tok.record_turn_token_history_with_pin(
        salt,
        &cont_tokens,
        &[id_bu, id_ke, id_y, im_end],
        "stop",
        im_end,
        &[],
        false,
        TurnHistoryPin::Pinned(&pin_b),
    );
    drop(pin_b);

    // Both follow-up SessionStarts preserve their split reply tokens!
    let t3_nfc = tok
        .apply_chat_template_with_config(
            &[
                msg("user", "start"),
                msg("assistant", "不可"),
                msg("user", nfc_msg),
                msg("assistant", "不可x"),
                msg("user", "next"),
            ],
            true,
            &cfg,
            true,
        )
        .unwrap();
    assert_eq!(
        &t3_nfc[cont_tokens.len()..cont_tokens.len() + 3],
        &[id_bu, id_ke, id_x],
        "NFC Turn 3 SessionStart must preserve Peer A's split reply tokens"
    );

    let t3_nfd = tok
        .apply_chat_template_with_config(
            &[
                msg("user", "start"),
                msg("assistant", "不可"),
                msg("user", nfd_msg),
                msg("assistant", "不可y"),
                msg("user", "next"),
            ],
            true,
            &cfg,
            true,
        )
        .unwrap();
    assert_eq!(
        &t3_nfd[cont_tokens.len()..cont_tokens.len() + 3],
        &[id_bu, id_ke, id_y],
        "NFD Turn 3 SessionStart must preserve Peer B's split reply tokens"
    );
}

#[test]
fn pin_refusal_under_budget_cap_never_borrows_active_peer_prompt() {
    use tokenizers::normalizers::unicode::NFC;

    let mut tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可")]);
    let mut raw = (*tok.inner()).clone();
    raw.with_normalizer(Some(NFC)).unwrap();
    tok = Qwen3Tokenizer::from_tokenizer(raw, Some(SIMPLE_CHATML_TEMPLATE.to_string())).unwrap();

    let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
    let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
    let id_x = tok.inner().token_to_id(&byte_level_str("x")).unwrap();
    let im_end = tok.im_end_id().unwrap();
    let salt = mlx_core::engine::params::cache_salt(Some("budget-cap-tenant"));
    let cfg = ChatConfig {
        cache_salt: Some("budget-cap-tenant".to_string()),
        ..Default::default()
    };

    let nfc_prompt = "Caf\u{00E9}";
    let nfd_prompt = "Cafe\u{0301}";

    // Peer A renders NFC prompt and pins it cleanly.
    let p_nfc = tok
        .apply_chat_template_with_config(&[msg("user", nfc_prompt)], true, &cfg, true)
        .unwrap();
    let pin_a = tok
        .pin_pending_prompt(salt, &p_nfc)
        .expect("Peer A NFC prompt must pin");

    // Saturate active_bytes to MAX_ACTIVE_PINNED_BYTES so the next distinct pin is refused.
    let filler_bytes = {
        let mut guard = tok.turn_history_for_test().lock().unwrap();
        let slack = MAX_ACTIVE_PINNED_BYTES - guard.active_bytes;
        guard.active_bytes += slack;
        slack
    };

    // Peer B renders NFD prompt on the SAME salt -> identical token IDs, pin refused!
    let p_nfd = tok
        .apply_chat_template_with_config(&[msg("user", nfd_prompt)], true, &cfg, true)
        .unwrap();
    assert_eq!(p_nfc, p_nfd);
    let pin_b = tok.pin_pending_prompt(salt, &p_nfd);
    assert!(
        pin_b.is_none(),
        "NFD pin must be refused when active_bytes is at cap"
    );
    {
        let guard = tok.turn_history_for_test().lock().unwrap();
        assert!(
            guard.pending_prompts.is_empty(),
            "refused pin entry must be dropped from pending_prompts"
        );
        assert_eq!(guard.active_prompts.len(), 1);
    }

    // Peer B completes with TurnHistoryPin::Refused, inside PendingPinScope::enter(None),
    // AND via bare record_turn_token_history while Peer A is still active:
    // NONE of them may borrow Peer A's active NFC prompt or record Peer B's reply!
    tok.record_turn_token_history_with_pin(
        salt,
        &p_nfd,
        &[id_bu, id_ke, id_x, im_end],
        "stop",
        im_end,
        &[],
        false,
        TurnHistoryPin::Refused,
    );
    {
        let _scope = PendingPinScope::enter(&tok, None);
        tok.record_turn_token_history(
            salt,
            &p_nfd,
            &[id_bu, id_ke, id_x, im_end],
            "stop",
            im_end,
            &[],
            false,
        );
    }
    tok.record_turn_token_history(
        salt,
        &p_nfd,
        &[id_bu, id_ke, id_x, im_end],
        "stop",
        im_end,
        &[],
        false,
    );
    {
        let guard = tok.turn_history_for_test().lock().unwrap();
        assert!(
            guard.jinja_entries.is_empty(),
            "refused NFD turn must NEVER record under active Peer A's NFC prompt"
        );
    }

    // Restore synthetic filler bytes, then complete Peer A through PendingPinScope
    // (WholeTurn path) and verify Peer A's NFC Turn 2 preserves `[id_bu, id_ke]`.
    {
        let mut guard = tok.turn_history_for_test().lock().unwrap();
        guard.active_bytes -= filler_bytes;
    }
    {
        let _scope = PendingPinScope::enter(&tok, Some(&pin_a));
        tok.record_turn_token_history(
            salt,
            &p_nfc,
            &[id_bu, id_ke, im_end],
            "stop",
            im_end,
            &[],
            false,
        );
    }
    drop(pin_a);

    let p2_nfc = tok
        .apply_chat_template_with_config(
            &[
                msg("user", nfc_prompt),
                msg("assistant", "不可"),
                msg("user", "next"),
            ],
            true,
            &cfg,
            true,
        )
        .unwrap();
    assert_eq!(
        &p2_nfc[p_nfc.len()..p_nfc.len() + 2],
        &[id_bu, id_ke],
        "Peer A's NFC Turn 2 must preserve its own split reply via PendingPinScope"
    );
}

#[test]
fn normalizer_seam_parity_for_jinja_and_inkling2() {
    use tokenizers::normalizers::unicode::NFC;
    use tokenizers::normalizers::{Prepend, Replace, Strip};

    let make_with_norm = |norm: tokenizers::NormalizerWrapper| -> Qwen3Tokenizer {
        let base = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("a", "b")]);
        let mut raw = (*base.inner()).clone();
        raw.with_normalizer(Some(norm)).unwrap();
        Qwen3Tokenizer::from_tokenizer(raw, Some(SIMPLE_CHATML_TEMPLATE.to_string())).unwrap()
    };

    let salt = mlx_core::engine::params::cache_salt(Some("norm-seam-tenant"));
    let cfg = ChatConfig {
        cache_salt: Some("norm-seam-tenant".to_string()),
        ..Default::default()
    };

    // Helper verifying warm-vs-cold decoded text parity (and optional split-token check)
    // on BOTH Jinja and Inkling2 for a given normalizer, Turn 1 reply tokens, and Turn 2 edited reply.
    let check_both = |label: &str,
                      tok: &Qwen3Tokenizer,
                      reply1_tokens: &[u32],
                      reply2_text: &str,
                      expect_split_prefix: Option<&[u32]>| {
        let im_end = tok.im_end_id().unwrap();

        // --- Jinja ---
        let p1 = tok
            .apply_chat_template_with_config(&[msg("user", "Hi")], true, &cfg, true)
            .unwrap();
        let mut gen1 = reply1_tokens.to_vec();
        gen1.push(im_end);
        tok.record_turn_token_history(salt, &p1, &gen1, "stop", im_end, &[], false);

        let t2 = vec![
            msg("user", "Hi"),
            msg("assistant", reply2_text),
            msg("user", "ok"),
        ];
        let warm = tok
            .apply_chat_template_with_config(&t2, true, &cfg, true)
            .unwrap();
        let cold = tok
            .apply_chat_template_with_config(&t2, true, &cfg, false)
            .unwrap();
        assert_eq!(
            tok.decode_sync(&warm, false).unwrap(),
            tok.decode_sync(&cold, false).unwrap(),
            "Jinja warm vs cold decoded mismatch for {label}"
        );
        if let Some(expected_prefix) = expect_split_prefix {
            assert_eq!(
                &warm[p1.len()..p1.len() + expected_prefix.len()],
                expected_prefix,
                "Jinja must preserve expected split prefix for {label}"
            );
        }

        // --- Inkling2 ---
        let prefix_ids = vec![im_end]; // synthetic wire prefix
        tok.record_turn_token_history(salt, &prefix_ids, &gen1, "stop", im_end, &[], true);
        let ink_cold = encode_literal_text_encoding(tok.inner(), reply2_text)
            .unwrap()
            .get_ids()
            .to_vec();
        let ink_warm = match tok
            .match_inkling2_assistant_block(salt, &prefix_ids, reply2_text, false)
            .unwrap()
        {
            Some((ids, _)) => ids,
            None => ink_cold.clone(),
        };
        assert_eq!(
            tok.decode_sync(&ink_warm, false).unwrap(),
            tok.decode_sync(&ink_cold, false).unwrap(),
            "Inkling2 warm vs cold decoded mismatch for {label}"
        );
        if let Some(expected_prefix) = expect_split_prefix {
            assert_eq!(
                &ink_warm[..expected_prefix.len()],
                expected_prefix,
                "Inkling2 must preserve expected split prefix for {label}"
            );
        }
    };

    // 1. NFC Hangul Jamo composition (`U+1100` + `U+1161` -> `U+AC00`) on BOTH renderers.
    {
        let tok = make_with_norm(NFC.into());
        let id_a = tok.inner().token_to_id(&byte_level_str("a")).unwrap();
        let id_b = tok.inner().token_to_id(&byte_level_str("b")).unwrap();
        let mut r1 = vec![id_a, id_b];
        r1.extend(tok.encode_sync("\u{1100}", Some(false)).unwrap());
        check_both(
            "NFC Hangul Jamo",
            &tok,
            &r1,
            "ab\u{1100}\u{1161}",
            Some(&[id_a, id_b]),
        );
    }

    // 2. Strip(left=true) at interior space (`"ab"` -> `"ab cd"`): standalone encode
    //    of `" cd"` would drop the space; guard must preserve `"ab cd"` on BOTH renderers.
    {
        let tok = make_with_norm(Strip::new(true, false).into());
        let id_a = tok.inner().token_to_id(&byte_level_str("a")).unwrap();
        let id_b = tok.inner().token_to_id(&byte_level_str("b")).unwrap();
        check_both("Strip interior space", &tok, &[id_a, id_b], "ab cd", None);
    }

    // 3. Prepend("▁"):
    //    - Mid-segment edit (`"ab"` -> `"abcd"`): must NOT inject spurious `▁` on BOTH renderers.
    //    - Turn-end Jinja seam (`"ab"` before added `<|im_end|>`): MUST preserve split `[a, b]`!
    {
        let tok = make_with_norm(Prepend::new("\u{2581}".to_string()).into());
        let id_a = tok.inner().token_to_id(&byte_level_str("a")).unwrap();
        let id_b = tok.inner().token_to_id(&byte_level_str("b")).unwrap();
        check_both("Prepend partial suffix", &tok, &[id_a, id_b], "abcd", None);

        // Jinja turn-end seam right before `<|im_end|>`: must still splice and keep `[id_a, id_b]`.
        let im_end = tok.im_end_id().unwrap();
        let p1 = tok
            .apply_chat_template_with_config(&[msg("user", "Hi")], true, &cfg, true)
            .unwrap();
        tok.record_turn_token_history(salt, &p1, &[id_a, id_b, im_end], "stop", im_end, &[], false);
        let p2 = tok
            .apply_chat_template_with_config(
                &[msg("user", "Hi"), msg("assistant", "ab"), msg("user", "ok")],
                true,
                &cfg,
                true,
            )
            .unwrap();
        assert_eq!(
            &p2[p1.len()..p1.len() + 2],
            &[id_a, id_b],
            "Prepend normalizer at Jinja added-token turn-end seam must still preserve split [a, b]"
        );
    }

    // 4a. Replace("00", "X"): `"ab0"` extended to `"ab00"` MUST rewrite to `"abX"` on BOTH renderers.
    {
        let tok = make_with_norm(Replace::new("00", "X").unwrap().into());
        let id_a = tok.inner().token_to_id(&byte_level_str("a")).unwrap();
        let id_b = tok.inner().token_to_id(&byte_level_str("b")).unwrap();
        let id_0 = tok.inner().token_to_id(&byte_level_str("0")).unwrap();
        check_both(
            "Replace(00->X)",
            &tok,
            &[id_a, id_b, id_0],
            "ab00",
            Some(&[id_a, id_b]),
        );
    }

    // 4b. Replace("0c", "X"): `"ab"` extended to `"abcd"` has NO `"0c"` in the real text,
    //     so BOTH renderers MUST preserve split `[a, b]` (no synthetic-sentinel false positive!).
    {
        let tok = make_with_norm(Replace::new("0c", "X").unwrap().into());
        let id_a = tok.inner().token_to_id(&byte_level_str("a")).unwrap();
        let id_b = tok.inner().token_to_id(&byte_level_str("b")).unwrap();
        check_both(
            "Replace(0c->X) no false positive",
            &tok,
            &[id_a, id_b],
            "abcd",
            Some(&[id_a, id_b]),
        );
    }

    // 5. Normalized added token (`normalized: true`) with left `Strip`:
    //    In `tokenizers` 0.23.2, normalized added tokens do NOT split the input
    //    before normalization. Extending `ab<mark>` to `ab<mark> cd` must NOT
    //    encode `" cd"` alone and drop its interior space.
    {
        let base = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("a", "b")]);
        let mut raw = (*base.inner()).clone();
        raw.with_normalizer(Some(Strip::new(true, false))).unwrap();
        raw.add_tokens([AddedToken::from("<mark>", false).normalized(true)])
            .unwrap();
        let tok =
            Qwen3Tokenizer::from_tokenizer(raw, Some(SIMPLE_CHATML_TEMPLATE.to_string())).unwrap();
        let id_a = tok.inner().token_to_id(&byte_level_str("a")).unwrap();
        let id_b = tok.inner().token_to_id(&byte_level_str("b")).unwrap();
        let id_mark = tok.inner().token_to_id("<mark>").unwrap();
        let im_end = tok.im_end_id().unwrap();

        let p1 = tok
            .apply_chat_template_with_config(&[msg("user", "Hi")], true, &cfg, true)
            .unwrap();
        tok.record_turn_token_history(
            salt,
            &p1,
            &[id_a, id_b, id_mark, im_end],
            "stop",
            im_end,
            &[],
            false,
        );
        let t2 = vec![
            msg("user", "Hi"),
            msg("assistant", "ab<mark> cd"),
            msg("user", "ok"),
        ];
        let warm = tok
            .apply_chat_template_with_config(&t2, true, &cfg, true)
            .unwrap();
        let cold = tok
            .apply_chat_template_with_config(&t2, true, &cfg, false)
            .unwrap();
        assert_eq!(
            tok.decode_sync(&warm, false).unwrap(),
            tok.decode_sync(&cold, false).unwrap(),
            "normalized added token edge under left Strip must preserve interior space"
        );
        assert!(
            tok.decode_sync(&warm, false)
                .unwrap()
                .contains("ab<mark> cd"),
            "decoded warm prompt must retain the space after <mark>"
        );
    }

    // 6. Right `Strip` at the Turn 1 prompt-to-generation join:
    //    When Turn 1's generation prompt ends in `assistant\n`, right Strip drops
    //    the trailing `\n` on Turn 1 cold encode, whereas Turn 2 cold encode keeps
    //    `\n` as interior text in `assistant\nab`. Recording must reject the altered
    //    prompt-to-generation join so Turn 2 keeps `\n`.
    {
        const NL_CHATML_TEMPLATE: &str = "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
        let base = build_drift_bpe_tokenizer(NL_CHATML_TEMPLATE, &[("a", "b")]);
        let mut raw = (*base.inner()).clone();
        raw.with_normalizer(Some(Strip::new(false, true))).unwrap();
        let tok =
            Qwen3Tokenizer::from_tokenizer(raw, Some(NL_CHATML_TEMPLATE.to_string())).unwrap();
        let id_a = tok.inner().token_to_id(&byte_level_str("a")).unwrap();
        let id_b = tok.inner().token_to_id(&byte_level_str("b")).unwrap();
        let im_end = tok.im_end_id().unwrap();

        let p1 = tok
            .apply_chat_template_with_config(&[msg("user", "Hi")], true, &cfg, true)
            .unwrap();
        tok.record_turn_token_history(salt, &p1, &[id_a, id_b, im_end], "stop", im_end, &[], false);
        let t2 = vec![msg("user", "Hi"), msg("assistant", "ab"), msg("user", "ok")];
        let warm = tok
            .apply_chat_template_with_config(&t2, true, &cfg, true)
            .unwrap();
        let cold = tok
            .apply_chat_template_with_config(&t2, true, &cfg, false)
            .unwrap();
        assert_eq!(
            tok.decode_sync(&warm, false).unwrap(),
            tok.decode_sync(&cold, false).unwrap(),
            "right Strip at prompt-to-generation join must not drop Turn 1 trailing newline"
        );
        assert!(
            tok.decode_sync(&warm, false)
                .unwrap()
                .contains("assistant\nab"),
            "decoded warm prompt must preserve the newline between assistant and ab"
        );
    }

    // 7. Configured tokenizer truncation limit:
    //    Each piece fits individually within `max_length`, but their sum exceeds it.
    //    Warm replay must fail open to cold encoding so it never exceeds `max_length`.
    {
        let base = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("a", "b")]);
        let mut raw = (*base.inner()).clone();
        let limit = 48usize;
        raw.with_truncation(Some(tokenizers::TruncationParams {
            max_length: limit,
            ..Default::default()
        }))
        .unwrap();
        let tok =
            Qwen3Tokenizer::from_tokenizer(raw, Some(SIMPLE_CHATML_TEMPLATE.to_string())).unwrap();
        let id_a = tok.inner().token_to_id(&byte_level_str("a")).unwrap();
        let id_b = tok.inner().token_to_id(&byte_level_str("b")).unwrap();
        let im_end = tok.im_end_id().unwrap();

        let p1 = tok
            .apply_chat_template_with_config(&[msg("user", "Hello world")], true, &cfg, true)
            .unwrap();
        assert!(p1.len() < limit);
        let reply1 = vec![id_a, id_b, id_a, id_b, id_a, id_b, im_end];
        assert!(p1.len() + reply1.len() <= limit);
        tok.record_turn_token_history(salt, &p1, &reply1, "stop", im_end, &[], false);

        let t2 = vec![
            msg("user", "Hello world"),
            msg("assistant", "ababab"),
            msg(
                "user",
                "follow-up message pushing combined tokens past limit",
            ),
        ];
        let warm = tok
            .apply_chat_template_with_config(&t2, true, &cfg, true)
            .unwrap();
        let cold = tok
            .apply_chat_template_with_config(&t2, true, &cfg, false)
            .unwrap();
        assert_eq!(warm.len(), limit, "cold and warm must respect max_length");
        assert_eq!(
            warm, cold,
            "configured truncation must fail open to exact cold encoding"
        );
    }
}

/// Finding 1: Adopting persistent SSD anchors into a brand-new tokenizer
/// (`seed_adopted_turn_tokens`) recovers split BPE tokenizations on Turn 2+
/// across cold restarts — lazily (zero full decode at startup), with
/// aligned prefix breakpoints, strict `cache_salt` isolation, short-prompt
/// support, Inkling2 support, and clean purge on `clear_turn_token_history`.
#[test]
fn seeded_adopted_ssd_tokens_recover_split_bpe_lazily_with_salt_isolation_and_clear() {
    let tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可"), (".", "\n\n")]);
    let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
    let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
    let id_buke = tok.inner().token_to_id(&byte_level_str("不可")).unwrap();
    let id_dot = tok.inner().token_to_id(&byte_level_str(".")).unwrap();
    let id_nl2 = tok.inner().token_to_id(&byte_level_str("\n\n")).unwrap();
    let id_dot_nl2 = tok.inner().token_to_id(&byte_level_str(".\n\n")).unwrap();

    let sys_content = "S".repeat(2200);
    assert!(sys_content.len() >= HEADER_HASH_BYTES);

    let salt_a = 0xA001u64;
    let salt_b = 0xB002u64;
    let follow_prefix = "P".repeat(2200);
    let follow_full = format!("{follow_prefix}question.");
    let hint = PrefixBreakpointHint {
        message_index: 3,
        byte_offset: follow_prefix.len() as u32,
        priority: Some(true),
    };
    let cfg_a = ChatConfig {
        cache_salt: Some("salt-a".to_string()),
        prefix_breakpoint_hints: Some(vec![hint.clone()]),
        ..Default::default()
    };
    let cfg_b = ChatConfig {
        cache_salt: Some("salt-b".to_string()),
        prefix_breakpoint_hints: Some(vec![hint]),
        ..Default::default()
    };
    // Resolve the exact u64 salts `apply_chat_template_with_breakpoints` derives.
    let derived_salt_a = mlx_core::engine::params::cache_salt(cfg_a.cache_salt.as_deref());
    let derived_salt_b = mlx_core::engine::params::cache_salt(cfg_b.cache_salt.as_deref());
    assert_ne!(derived_salt_a, derived_salt_b);

    // Simulate Turn 1 prompt + generated split BPE tokens saved on SSD:
    // prompt1 ++ [id_bu, id_ke, id_dot, id_nl2] (WITHOUT merging into id_buke / id_dot_nl2).
    let turn1_msgs = vec![msg("system", &sys_content), msg("user", "Explain drift.")];
    let prompt1 = tok
        .apply_chat_template_with_config(&turn1_msgs, true, &cfg_a, false)
        .unwrap();
    let tail_ok = tok.encode_sync("ok", Some(false)).unwrap();
    let mut adopted_ssd_tokens = prompt1.clone();
    adopted_ssd_tokens.extend_from_slice(&[id_bu, id_ke, id_dot, id_nl2]);
    adopted_ssd_tokens.extend_from_slice(&tail_ok);

    // Brand-new tokenizer after cold process restart (same vocabulary as `tok`,
    // completely empty `TurnTokenHistory`).
    let fresh_same_vocab = || {
        Qwen3Tokenizer::from_tokenizer(
            (*tok.inner()).clone(),
            Some(SIMPLE_CHATML_TEMPLATE.to_string()),
        )
        .unwrap()
    };
    let restarted = fresh_same_vocab();
    assert_eq!(restarted.seeded_jinja_len_for_test(), 0);
    assert_eq!(restarted.jinja_entries_len_for_test(), 0);

    // 1. Seed the adopted SSD anchor (lazy: must NOT materialize into jinja_entries yet).
    restarted.seed_adopted_turn_tokens(derived_salt_a, &adopted_ssd_tokens, false);
    assert_eq!(
        restarted.seeded_jinja_len_for_test(),
        1,
        "adopted Jinja entry must sit in lazy seeded queue at startup"
    );
    assert_eq!(
        restarted.jinja_entries_len_for_test(),
        0,
        "startup seeding must NOT eagerly decode full Jinja entries"
    );

    let turn2_msgs = vec![
        msg("system", &sys_content),
        msg("user", "Explain drift."),
        msg("assistant", "不可.\n\nok"),
        msg("user", &follow_full),
    ];

    // 2. Different cache_salt MUST NOT materialize or splice salt_a's seeded entry.
    let (other_salt_tokens, other_bps) = restarted
        .apply_chat_template_with_breakpoints(&turn2_msgs, true, &cfg_b, true)
        .unwrap();
    assert_eq!(
        restarted.seeded_jinja_len_for_test(),
        1,
        "unrelated salt lookup must leave salt_a's lazy entry untouched"
    );
    assert_eq!(restarted.jinja_entries_len_for_test(), 0);
    assert!(
        other_salt_tokens.contains(&id_buke) && other_salt_tokens.contains(&id_dot_nl2),
        "unrelated salt must fall back to merged BPE tokens"
    );
    assert_eq!(
        other_bps.len(),
        2,
        "expected [system BP1, post-reply user hint]"
    );

    // 3. Matching cache_salt lazily materializes ONCE, preserves exact split
    //    BPE tokens, and keeps prefix breakpoints aligned!
    let (warm_tokens, warm_bps) = restarted
        .apply_chat_template_with_breakpoints(&turn2_msgs, true, &cfg_a, true)
        .unwrap();
    assert_eq!(
        restarted.seeded_jinja_len_for_test(),
        0,
        "matching lookup must consume lazy entry once"
    );
    assert_eq!(
        restarted.jinja_entries_len_for_test(),
        1,
        "matching lookup must materialize entry into jinja_entries"
    );
    assert!(
        warm_tokens.starts_with(&adopted_ssd_tokens),
        "Turn 2 after cold restart must preserve exact adopted SSD split-BPE prefix"
    );
    assert!(
        !warm_tokens.contains(&id_buke) && !warm_tokens.contains(&id_dot_nl2),
        "spliced Turn 2 must NOT merge ['不','可'] or ['.','\\n\\n']"
    );
    assert_eq!(warm_bps.len(), 2);
    assert_eq!(
        warm_bps[0], other_bps[0],
        "static system-message prefix breakpoint must stay identical across splice"
    );
    // Two split BPE pairs add +2 tokens before the post-reply hint!
    assert_eq!(
        warm_bps[1],
        other_bps[1] + 2,
        "post-reply breakpoint must shift by exactly +2 split tokens"
    );
    assert!(
        restarted
            .decode_sync(&warm_tokens[warm_bps[1] as usize..], false)
            .unwrap()
            .starts_with("question."),
        "post-reply breakpoint must point right before 'question.'"
    );
    assert_eq!(
        restarted.decode_sync(&warm_tokens, false).unwrap(),
        restarted.decode_sync(&other_salt_tokens, false).unwrap(),
        "spliced Turn 2 must decode to the exact same text as cold BPE"
    );

    // 4. Short (< 64 bytes) adopted prompt also matches cleanly.
    let short_tok = fresh_same_vocab();
    let short_cfg = ChatConfig {
        cache_salt: Some("salt-a".to_string()),
        ..Default::default()
    };
    let short_t1 = vec![msg("user", "hi")];
    let short_p1 = short_tok
        .apply_chat_template_with_config(&short_t1, true, &short_cfg, false)
        .unwrap();
    let mut short_adopted = short_p1.clone();
    short_adopted.extend_from_slice(&[id_bu, id_ke]);
    assert!(
        short_tok.decode_sync(&short_adopted, false).unwrap().len() < HEADER_HASH_BYTES,
        "short adopted entry must be < HEADER_HASH_BYTES bytes"
    );
    short_tok.seed_adopted_turn_tokens(derived_salt_a, &short_adopted, false);
    let short_t2 = vec![
        msg("user", "hi"),
        msg("assistant", "不可"),
        msg("user", "next"),
    ];
    let (short_warm, _) = short_tok
        .apply_chat_template_with_breakpoints(&short_t2, true, &short_cfg, true)
        .unwrap();
    assert!(
        short_warm.starts_with(&short_adopted),
        "short (<64 byte) adopted SSD prompt must still splice exact split BPE tokens"
    );

    // 5. Inkling2 direct adopted seeding (zero decode at startup) + cache_salt isolation.
    let ink_tok = fresh_same_vocab();
    let prefix = ink_tok.encode_sync("hdr:", Some(false)).unwrap();
    let mut ink_adopted = prefix.clone();
    ink_adopted.extend_from_slice(&[id_bu, id_ke, id_dot, id_nl2]);
    ink_tok.seed_adopted_turn_tokens(salt_a, &ink_adopted, true);
    assert_eq!(
        ink_tok.seeded_jinja_len_for_test(),
        0,
        "Inkling2 seeding must go directly into inkling2_entries"
    );
    let (matched, _) = ink_tok
        .match_inkling2_assistant_block(salt_a, &prefix, "不可.\n\n", false)
        .unwrap()
        .expect("Inkling2 adopted entry must recover split BPE assistant block");
    assert_eq!(matched, vec![id_bu, id_ke, id_dot, id_nl2]);
    assert!(
        ink_tok
            .match_inkling2_assistant_block(salt_b, &prefix, "不可.\n\n", false)
            .unwrap()
            .is_none(),
        "Inkling2 adopted entry must respect cache_salt isolation"
    );

    // 6. `clear_turn_token_history()` (`ResetScope::Command`) purges lazy seeded,
    //    materialized Jinja, and Inkling2 adopted entries.
    restarted.seed_adopted_turn_tokens(derived_salt_b, &adopted_ssd_tokens, false);
    assert_eq!(restarted.seeded_jinja_len_for_test(), 1);
    assert_eq!(restarted.jinja_entries_len_for_test(), 1);
    restarted.clear_turn_token_history();
    assert_eq!(restarted.seeded_jinja_len_for_test(), 0);
    assert_eq!(restarted.jinja_entries_len_for_test(), 0);
    let (after_clear, _) = restarted
        .apply_chat_template_with_breakpoints(&turn2_msgs, true, &cfg_a, true)
        .unwrap();
    assert!(
        after_clear.contains(&id_buke) && after_clear.contains(&id_dot_nl2),
        "after clear_turn_token_history(), adopted entries must be purged"
    );
    ink_tok.clear_turn_token_history();
    assert!(
        ink_tok
            .match_inkling2_assistant_block(salt_a, &prefix, "不可.\n\n", false)
            .unwrap()
            .is_none(),
        "after clear_turn_token_history(), Inkling2 adopted entries must be purged"
    );
}

/// Round 2 Finding 1: When multiple seeded Jinja anchors share a 64-byte
/// system preamble and their combined expanded size exceeds the
/// `jinja_entries` byte budget, lookup must score seeds non-destructively
/// without draining & evicting the older matching seed, must promote ONLY
/// the single winning seed into `jinja_entries`, and must leave all unused
/// same-header seeds intact in `seeded_jinja_entries` for future turns.
#[test]
fn seeded_common_header_batch_exceeding_history_budget_preserves_older_match_and_unused_seeds() {
    let tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可"), (".", "\n\n")]);
    let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
    let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
    let id_buke = tok.inner().token_to_id(&byte_level_str("不可")).unwrap();
    let id_dot = tok.inner().token_to_id(&byte_level_str(".")).unwrap();
    let id_nl2 = tok.inner().token_to_id(&byte_level_str("\n\n")).unwrap();
    let id_dot_nl2 = tok.inner().token_to_id(&byte_level_str(".\n\n")).unwrap();

    let shared_sys = "S".repeat(256);
    assert!(shared_sys.len() >= HEADER_HASH_BYTES);

    let cfg = ChatConfig {
        cache_salt: Some("shared-preamble-salt".to_string()),
        ..Default::default()
    };
    let derived_salt = mlx_core::engine::params::cache_salt(cfg.cache_salt.as_deref());

    let make_seed = |user_tag: &str, reply_tail: &str| -> Vec<u32> {
        let prompt = tok
            .apply_chat_template_with_config(
                &[msg("system", &shared_sys), msg("user", user_tag)],
                true,
                &cfg,
                false,
            )
            .unwrap();
        let mut adopted = prompt;
        adopted.extend_from_slice(&[id_bu, id_ke, id_dot, id_nl2]);
        adopted.extend_from_slice(&tok.encode_sync(reply_tail, Some(false)).unwrap());
        adopted
    };

    let seed_a = make_seed("conversation-alpha-question", "alpha-done");
    let seed_b = make_seed("conversation-bravo-question", "bravo-done");
    let seed_c = make_seed("conversation-charlie-question", "charlie-done");

    // Compute the exact expanded size of a single materialized entry so we
    // can set the test budget to hold 1 expanded entry while 2+ exceed it.
    let (decoded_a, offsets_a, clean_a) =
        decode_generated_with_offsets(tok.inner(), 0, &seed_a).expect("decode seed_a");
    let single_expanded_bytes = decoded_a.len()
        + seed_a.len() * std::mem::size_of::<u32>()
        + offsets_a.len() * (2 * std::mem::size_of::<u32>())
        + clean_a.len();
    let one_entry_budget = single_expanded_bytes + 64;
    assert!(
        one_entry_budget < single_expanded_bytes * 2,
        "budget must fit 1 expanded entry while 2+ entries overflow and evict"
    );

    let fresh_same_vocab = || {
        Qwen3Tokenizer::from_tokenizer(
            (*tok.inner()).clone(),
            Some(SIMPLE_CHATML_TEMPLATE.to_string()),
        )
        .unwrap()
    };

    // 1. Seed older conv A first, followed by newer same-header convs B & C.
    let restarted = fresh_same_vocab();
    restarted.set_max_history_bytes_for_test(Some(one_entry_budget));
    restarted.seed_adopted_turn_tokens(derived_salt, &seed_a, false);
    restarted.seed_adopted_turn_tokens(derived_salt, &seed_b, false);
    restarted.seed_adopted_turn_tokens(derived_salt, &seed_c, false);
    assert_eq!(restarted.seeded_jinja_len_for_test(), 3);
    assert_eq!(restarted.jinja_entries_len_for_test(), 0);

    // Look up Turn 2 of the OLDEST seed (conv A): must select & splice A
    // without being evicted by B/C, and leave B and C intact in seeds!
    let conv_a_t2 = vec![
        msg("system", &shared_sys),
        msg("user", "conversation-alpha-question"),
        msg("assistant", "不可.\n\nalpha-done"),
        msg("user", "follow-up-alpha"),
    ];
    let (warm_a, _) = restarted
        .apply_chat_template_with_breakpoints(&conv_a_t2, true, &cfg, true)
        .unwrap();
    assert!(
        warm_a.starts_with(&seed_a),
        "older matching seed A must be spliced without eviction by newer same-header seeds B/C"
    );
    assert!(
        !warm_a.contains(&id_buke) && !warm_a.contains(&id_dot_nl2),
        "spliced conv A must preserve split BPE tokens"
    );
    assert_eq!(
        restarted.seeded_jinja_len_for_test(),
        2,
        "unused same-header seeds B and C must remain in seeded_jinja_entries"
    );
    assert_eq!(
        restarted.jinja_entries_len_for_test(),
        1,
        "only the single winning seed A may be promoted into jinja_entries"
    );

    // 2. Subsequent lookup for conv A again hits the materialized entry in
    //    `jinja_entries` and MUST NOT consume B or C from `seeded_jinja_entries`.
    let (warm_a_again, _) = restarted
        .apply_chat_template_with_breakpoints(&conv_a_t2, true, &cfg, true)
        .unwrap();
    assert!(warm_a_again.starts_with(&seed_a));
    assert_eq!(
        restarted.seeded_jinja_len_for_test(),
        2,
        "already-better jinja_entries match must leave remaining seeds untouched"
    );

    // 3. Subsequent lookup for unused same-header conv B still finds B in
    //    `seeded_jinja_entries`, splices exact split tokens, and leaves C!
    let conv_b_t2 = vec![
        msg("system", &shared_sys),
        msg("user", "conversation-bravo-question"),
        msg("assistant", "不可.\n\nbravo-done"),
        msg("user", "follow-up-bravo"),
    ];
    let (warm_b, _) = restarted
        .apply_chat_template_with_breakpoints(&conv_b_t2, true, &cfg, true)
        .unwrap();
    assert!(
        warm_b.starts_with(&seed_b),
        "unused same-header seed B must still match and splice on a later turn"
    );
    assert!(!warm_b.contains(&id_buke) && !warm_b.contains(&id_dot_nl2));
    assert_eq!(
        restarted.seeded_jinja_len_for_test(),
        1,
        "only seed C should remain in seeded_jinja_entries"
    );
    assert_eq!(restarted.jinja_entries_len_for_test(), 1);

    // 4. Subsequent lookup for conv C still matches from `seeded_jinja_entries`.
    let conv_c_t2 = vec![
        msg("system", &shared_sys),
        msg("user", "conversation-charlie-question"),
        msg("assistant", "不可.\n\ncharlie-done"),
        msg("user", "follow-up-charlie"),
    ];
    let (warm_c, _) = restarted
        .apply_chat_template_with_breakpoints(&conv_c_t2, true, &cfg, true)
        .unwrap();
    assert!(
        warm_c.starts_with(&seed_c),
        "unused same-header seed C must still match and splice on a later turn"
    );
    assert!(!warm_c.contains(&id_buke) && !warm_c.contains(&id_dot_nl2));
    assert_eq!(restarted.seeded_jinja_len_for_test(), 0);

    // 5. Even when a single expanded winning seed exceeds `max_history_bytes`,
    //    the current turn still splices directly using the winning entry in hand.
    let tiny_cap = fresh_same_vocab();
    tiny_cap.set_max_history_bytes_for_test(Some(single_expanded_bytes / 2));
    tiny_cap.seed_adopted_turn_tokens(derived_salt, &seed_a, false);
    let (warm_oversize, _) = tiny_cap
        .apply_chat_template_with_breakpoints(&conv_a_t2, true, &cfg, true)
        .unwrap();
    assert!(
        warm_oversize.starts_with(&seed_a),
        "winning seed exceeding history budget must still splice for the current turn"
    );
    assert_eq!(tiny_cap.seeded_jinja_len_for_test(), 0);
    assert_eq!(tiny_cap.jinja_entries_len_for_test(), 0);
}

/// Round 3 Finding 1: Same-header `seeded_jinja_entries` scoring must stop
/// at the first diverging byte (and skip already-verified `ByteLevel`
/// prefixes) without running `decode_generated_with_offsets` on losing
/// seeds or on warm requests where a materialized `jinja_entries` entry
/// already wins. Non-`ByteLevel` (`Metaspace`) tokenizers must still score
/// accurately without applying the `ByteLevel` skip shortcut.
#[test]
fn seeded_prefix_only_scoring_skips_losing_materializations_and_reuses_verified_prefixes() {
    let reset_counters = || {
        SEED_FULL_MATERIALIZATIONS.with(|c| c.set(0));
        SEED_STREAM_STEPS.with(|c| c.set(0));
    };
    let get_counters = || {
        (
            SEED_FULL_MATERIALIZATIONS.with(std::cell::Cell::get),
            SEED_STREAM_STEPS.with(std::cell::Cell::get),
        )
    };

    // Part 1: ByteLevel tokenizer with 4 same-header seeds sharing a long
    // system preamble and each carrying a long distinct conversation body.
    {
        let tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可"), (".", "\n\n")]);
        assert!(is_context_free_byte_level_decoder(tok.inner()));
        let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
        let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
        let id_buke = tok.inner().token_to_id(&byte_level_str("不可")).unwrap();
        let id_dot = tok.inner().token_to_id(&byte_level_str(".")).unwrap();
        let id_nl2 = tok.inner().token_to_id(&byte_level_str("\n\n")).unwrap();
        let id_dot_nl2 = tok.inner().token_to_id(&byte_level_str(".\n\n")).unwrap();

        let shared_sys = "S".repeat(512);
        let cfg = ChatConfig {
            cache_salt: Some("round3-fast-seed-salt".to_string()),
            ..Default::default()
        };
        let derived_salt = mlx_core::engine::params::cache_salt(cfg.cache_salt.as_deref());

        let make_long_seed = |user_tag: &str, filler: char| -> Vec<u32> {
            let long_user = format!("{user_tag}:{}", filler.to_string().repeat(256));
            let prompt = tok
                .apply_chat_template_with_config(
                    &[msg("system", &shared_sys), msg("user", &long_user)],
                    true,
                    &cfg,
                    false,
                )
                .unwrap();
            let mut adopted = prompt;
            adopted.extend_from_slice(&[id_bu, id_ke, id_dot, id_nl2]);
            let long_reply = filler.to_string().repeat(256);
            adopted.extend_from_slice(&tok.encode_sync(&long_reply, Some(false)).unwrap());
            adopted
        };

        let seed_a = make_long_seed("alpha", 'A');
        let seed_b = make_long_seed("bravo", 'B');
        let seed_c = make_long_seed("charlie", 'C');
        let seed_d = make_long_seed("delta", 'D');

        let restarted = Qwen3Tokenizer::from_tokenizer(
            (*tok.inner()).clone(),
            Some(SIMPLE_CHATML_TEMPLATE.to_string()),
        )
        .unwrap();
        restarted.seed_adopted_turn_tokens(derived_salt, &seed_a, false);
        restarted.seed_adopted_turn_tokens(derived_salt, &seed_b, false);
        restarted.seed_adopted_turn_tokens(derived_salt, &seed_c, false);
        restarted.seed_adopted_turn_tokens(derived_salt, &seed_d, false);
        assert_eq!(restarted.seeded_jinja_len_for_test(), 4);

        let shared_sys_toks = tok
            .apply_chat_template_with_config(
                &[msg("system", &shared_sys), msg("user", "")],
                false,
                &cfg,
                false,
            )
            .unwrap()
            .len();

        // 1a. Cold Turn 2 matching seed A: ONLY seed A is fully materialized
        //     (`SEED_FULL_MATERIALIZATIONS == 1`). Seed A verifies its full
        //     1058-token span, seed B decodes `shared_sys` once and stops at
        //     divergence (publishing `shared_sys` into `verified_prefixes`),
        //     and seeds C/D skip `shared_sys` completely via `verified_prefixes`
        //     and stop in ~1-3 tokens each (never decoding their 500+ token bodies).
        let conv_a_t2 = vec![
            msg("system", &shared_sys),
            msg("user", &format!("alpha:{}", "A".repeat(256))),
            msg("assistant", &format!("不可.\n\n{}", "A".repeat(256))),
            msg("user", "next-question-alpha"),
        ];
        reset_counters();
        let (warm_a, _) = restarted
            .apply_chat_template_with_breakpoints(&conv_a_t2, true, &cfg, true)
            .unwrap();
        let (mat_1, steps_1) = get_counters();
        assert!(warm_a.starts_with(&seed_a));
        assert!(!warm_a.contains(&id_buke) && !warm_a.contains(&id_dot_nl2));
        assert_eq!(
            mat_1, 1,
            "only the single winning seed A may run decode_generated_with_offsets"
        );
        assert!(
            steps_1 < seed_a.len() + shared_sys_toks + 32,
            "losing seeds B/C/D must stop at divergence and C/D must reuse verified shared_sys prefix (steps={steps_1}, seed_a.len={}, shared_sys_toks={shared_sys_toks})",
            seed_a.len()
        );
        assert_eq!(restarted.seeded_jinja_len_for_test(), 3);
        assert_eq!(restarted.jinja_entries_len_for_test(), 1);

        // 1b. Warm Turn 3 of Conv A while B/C/D remain in `seeded_jinja_entries`:
        //     already-materialized `jinja_entries` wins -> ZERO full
        //     materializations and tiny stream steps via ByteLevel prefix skip!
        let conv_a_t3 = vec![
            msg("system", &shared_sys),
            msg("user", &format!("alpha:{}", "A".repeat(256))),
            msg("assistant", &format!("不可.\n\n{}", "A".repeat(256))),
            msg("user", "next-question-alpha"),
            msg("assistant", "ok"),
            msg("user", "third-question-alpha"),
        ];
        reset_counters();
        let (warm_a3, _) = restarted
            .apply_chat_template_with_breakpoints(&conv_a_t3, true, &cfg, true)
            .unwrap();
        let (mat_2, steps_2) = get_counters();
        assert!(warm_a3.starts_with(&seed_a));
        assert_eq!(
            mat_2, 0,
            "warm lookup where jinja_entries wins must perform ZERO seed materializations"
        );
        assert!(
            steps_2 <= 12,
            "ByteLevel prefix skip from existing_entry must stop losing seeds in ~1-2 tokens each (steps={steps_2})"
        );
        assert_eq!(restarted.seeded_jinja_len_for_test(), 3);

        // 1c. Exact full-text match (`existing_lcp == full_text.len()`):
        //     skips scoring ALL seeds completely (0 materializations, 0 steps)!
        let exact_text = restarted.decode_sync(&seed_a, false).unwrap();
        reset_counters();
        let (exact_ids, _) = restarted
            .encode_prompt_with_history(&exact_text, Some(derived_salt))
            .unwrap();
        let (mat_3, steps_3) = get_counters();
        assert_eq!(exact_ids, seed_a);
        assert_eq!(mat_3, 0);
        assert_eq!(
            steps_3, 0,
            "exact existing_lcp == full_text.len() must skip scoring all seeds"
        );
    }

    // Part 2: Non-ByteLevel tokenizer (`Metaspace` with `PrependScheme::First`):
    // must NOT apply the ByteLevel prefix-skip shortcut (which would wrongly
    // strip leading `▁` on a mid-sequence token), yet still stop at
    // divergence and materialize only the winning seed.
    {
        let tok = build_metaspace_tokenizer(PrependScheme::First);
        assert!(!is_context_free_byte_level_decoder(tok.inner()));
        let id_a = tok.inner().token_to_id("a").unwrap();
        let id_b = tok.inner().token_to_id("b").unwrap();
        let id_ab = tok.inner().token_to_id("ab").unwrap();
        let id_ms_a = tok.inner().token_to_id("\u{2581}a").unwrap();
        let derived_salt = 0x5EED_0002u64;

        // Plain Metaspace prompts using in-vocab chars (`c`, `b`, `a`, ` `)
        // starting with `▁` as token 0 so `PrependScheme::First` round-trips
        // cleanly while mid-sequence `▁` / `▁a` keep their leading space.
        let shared_preamble = "c ".repeat(40);
        let p_a = tok
            .encode_sync(&format!("{shared_preamble}c"), Some(false))
            .unwrap();
        let p_b = tok
            .encode_sync(&format!("{shared_preamble}b"), Some(false))
            .unwrap();
        let mut seed_a = p_a.clone();
        seed_a.extend_from_slice(&[id_ms_a, id_b, id_a, id_b]);
        let mut seed_b = p_b.clone();
        seed_b.extend_from_slice(&[id_ms_a, id_b, id_a, id_b]);
        assert_eq!(
            tok.decode_sync(&seed_a, false).unwrap(),
            format!("{shared_preamble}c abab")
        );

        let restarted = Qwen3Tokenizer::from_tokenizer(
            (*tok.inner()).clone(),
            Some(SIMPLE_CHATML_TEMPLATE.to_string()),
        )
        .unwrap();
        restarted.seed_adopted_turn_tokens(derived_salt, &seed_a, false);
        restarted.seed_adopted_turn_tokens(derived_salt, &seed_b, false);

        let query_a = format!("{shared_preamble}c abab c");
        reset_counters();
        let (warm_a, _) = restarted
            .encode_prompt_with_history(&query_a, Some(derived_salt))
            .unwrap();
        let (mat_ms_1, _) = get_counters();
        assert!(warm_a.starts_with(&seed_a));
        assert!(!warm_a.contains(&id_ab));
        assert_eq!(
            mat_ms_1, 1,
            "Metaspace lookup must materialize only winning seed A"
        );
        assert_eq!(restarted.seeded_jinja_len_for_test(), 1);

        // Warm repeat lookup triggers ZERO seed materializations.
        reset_counters();
        let (warm_a2, _) = restarted
            .encode_prompt_with_history(&query_a, Some(derived_salt))
            .unwrap();
        let (mat_ms_2, _) = get_counters();
        assert!(warm_a2.starts_with(&seed_a));
        assert_eq!(mat_ms_2, 0);
        assert_eq!(restarted.seeded_jinja_len_for_test(), 1);
    }
}

/// Round 4 Finding 3: When a `ByteLevel` seed's final token decodes to valid
/// leading UTF-8 bytes followed by an incomplete UTF-8 lead byte
/// (e.g. `"ok\u{FFFD}"`), `DecodeStream::step` buffers the token (`Ok(None)`).
/// `score_seed_prefix_bytes` must still credit the valid leading `"ok"` bytes
/// toward `lcp_bytes` while keeping `verified_clean_toks` at the prior clean
/// token boundary, so the seed beats an incumbent that only matched up to the
/// prior boundary and wins selection.
#[test]
fn seed_scoring_credits_valid_leading_bytes_before_buffered_utf8_tail() {
    let tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可"), ("ok不", "!")]);
    assert!(is_context_free_byte_level_decoder(tok.inner()));

    let id_bu = tok.inner().token_to_id(&byte_level_str("不")).unwrap();
    let id_ke = tok.inner().token_to_id(&byte_level_str("可")).unwrap();
    let id_buke = tok.inner().token_to_id(&byte_level_str("不可")).unwrap();
    // `ensure_piece("ok不")` registers the progressive 3-byte merge
    // `[b'o', b'k', 0xE4]` whose ByteLevel decode is `"ok\u{FFFD}"`.
    let ok_lead_sym: String = byte_level_str("ok不").chars().take(3).collect();
    let id_ok_lead = tok
        .inner()
        .token_to_id(&ok_lead_sym)
        .expect("ok + UTF-8 lead byte token must exist");
    assert_eq!(tok.decode_sync(&[id_ok_lead], false).unwrap(), "ok\u{FFFD}");
    let mut ds = tok.inner().decode_stream(false);
    assert_eq!(
        ds.step(id_ok_lead).unwrap(),
        None,
        "DecodeStream must buffer trailing incomplete UTF-8 token"
    );

    let salt = 0x5EED_0004u64;
    let shared_sys = "S".repeat(HEADER_HASH_BYTES);
    let base_toks = tok.encode_sync(&shared_sys, Some(false)).unwrap();
    let incumbent_text = format!("{shared_sys}不可");
    let mut incumbent_toks = base_toks.clone();
    incumbent_toks.push(id_buke);
    assert_eq!(
        tok.decode_sync(&incumbent_toks, false).unwrap(),
        incumbent_text
    );

    let mut seed_toks = base_toks.clone();
    seed_toks.extend_from_slice(&[id_bu, id_ke, id_ok_lead]);
    assert_eq!(
        tok.decode_sync(&seed_toks, false).unwrap(),
        format!("{incumbent_text}ok\u{FFFD}")
    );

    let query = format!("{incumbent_text}ok world");

    // Direct unit check on `score_seed_prefix_bytes` (both from 0 and with
    // a ByteLevel prefix skip): `lcp_bytes` must include `"ok"` (+2 bytes),
    // while `verified_clean_toks` / `verified_clean_bytes` stay at the prior
    // clean boundary before `id_ok_lead`.
    let score_full = score_seed_prefix_bytes(tok.inner(), &seed_toks, &query, 0, 0);
    assert_eq!(score_full.lcp_bytes, incumbent_text.len() + 2);
    assert_eq!(score_full.verified_clean_toks, seed_toks.len() - 1);
    assert_eq!(score_full.verified_clean_bytes, incumbent_text.len());

    let score_skipped = score_seed_prefix_bytes(
        tok.inner(),
        &seed_toks,
        &query,
        base_toks.len(),
        shared_sys.len(),
    );
    assert_eq!(score_skipped.lcp_bytes, incumbent_text.len() + 2);
    assert_eq!(score_skipped.verified_clean_toks, seed_toks.len() - 1);
    assert_eq!(score_skipped.verified_clean_bytes, incumbent_text.len());

    // End-to-end selection: materialize the shorter incumbent first so it
    // lives in `jinja_entries`, then seed `seed_toks` and query `query`.
    // `seed_toks` must beat the incumbent (+2 bytes from `"ok"`), materialize
    // once, win selection, and preserve the split `[id_bu, id_ke]` prefix.
    let restarted = Qwen3Tokenizer::from_tokenizer(
        (*tok.inner()).clone(),
        Some(SIMPLE_CHATML_TEMPLATE.to_string()),
    )
    .unwrap();
    restarted.seed_adopted_turn_tokens(salt, &incumbent_toks, false);
    let (incumbent_out, _) = restarted
        .encode_prompt_with_history(&incumbent_text, Some(salt))
        .unwrap();
    assert_eq!(incumbent_out, incumbent_toks);
    assert_eq!(restarted.jinja_entries_len_for_test(), 1);
    assert_eq!(restarted.seeded_jinja_len_for_test(), 0);

    restarted.seed_adopted_turn_tokens(salt, &seed_toks, false);
    assert_eq!(restarted.seeded_jinja_len_for_test(), 1);

    SEED_FULL_MATERIALIZATIONS.with(|c| c.set(0));
    let (warm, _) = restarted
        .encode_prompt_with_history(&query, Some(salt))
        .unwrap();
    assert_eq!(
        SEED_FULL_MATERIALIZATIONS.with(std::cell::Cell::get),
        1,
        "buffered-tail seed must beat incumbent and materialize once"
    );
    assert_eq!(
        restarted.seeded_jinja_len_for_test(),
        0,
        "winning seed must be promoted out of seeded_jinja_entries"
    );
    assert!(
        warm.starts_with(&seed_toks[..seed_toks.len() - 1]),
        "winning seed must splice its split [id_bu, id_ke] prefix up to the clean boundary"
    );
    assert!(
        !warm.contains(&id_buke),
        "incumbent's merged id_buke must not win over the longer seed"
    );
    assert_eq!(tok.decode_sync(&warm, false).unwrap(), query);
}

#[test]
fn contiguous_sha256_hash_tokens_and_stashed_prompt_hash_roundtrip() {
    use sha2::{Digest, Sha256};

    let reference_hash = |tokens: &[u32]| -> u64 {
        let mut hasher = Sha256::new();
        hasher.update((tokens.len() as u64).to_le_bytes());
        for &t in tokens {
            hasher.update(t.to_le_bytes());
        }
        let digest = hasher.finalize();
        let mut out = [0u8; 8];
        out.copy_from_slice(&digest[..8]);
        u64::from_le_bytes(out)
    };

    for len in [0usize, 1, 2, 7, 64, 1025] {
        let tokens: Vec<u32> = (0..len as u32)
            .map(|i| i.wrapping_mul(2654435761) ^ 0xA5A5_5A5A)
            .collect();
        assert_eq!(
            hash_tokens(&tokens),
            reference_hash(&tokens),
            "contiguous hash_tokens must match per-element reference for len={len}"
        );
    }

    let tok = build_drift_bpe_tokenizer(SIMPLE_CHATML_TEMPLATE, &[("不", "可")]);
    let salt = mlx_core::engine::params::cache_salt(Some("stash-hash-test"));
    let (tokens, _) = tok
        .encode_prompt_with_history("<|im_start|>user\nhello<|im_end|>", Some(salt))
        .unwrap();
    assert!(
        Qwen3Tokenizer::stashed_prompt_hash_for_test().is_some_and(
            |(tokens_ptr, tokens_len, cache_salt, prompt_hash)| {
                tokens_ptr == tokens.as_ptr() as usize
                    && tokens_len == tokens.len()
                    && cache_salt == salt
                    && prompt_hash == hash_tokens(&tokens)
            }
        ),
        "encode_prompt_with_history must stash prompt hash for the returned Vec"
    );

    let pin = tok
        .pin_pending_prompt(salt, &tokens)
        .expect("pin must succeed using stashed hash");
    assert!(
        !Qwen3Tokenizer::has_stashed_prompt_hash_for_test(),
        "pin_pending_prompt must consume LAST_STASHED_PROMPT_HASH via .take()"
    );
    drop(pin);

    // Encoding again then clearing history drops the stashed slot.
    let (_tokens2, _) = tok
        .encode_prompt_with_history("<|im_start|>user\nworld<|im_end|>", Some(salt))
        .unwrap();
    assert!(Qwen3Tokenizer::has_stashed_prompt_hash_for_test());
    tok.clear_turn_token_history();
    assert!(!Qwen3Tokenizer::has_stashed_prompt_hash_for_test());
}
