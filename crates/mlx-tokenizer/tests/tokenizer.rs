use mlx_tokenizer::{
    AddedToken, OffsetEncoding, Tokenizer, TokenizerSpec, byte_level, byte_level_alphabet,
    byte_level_byte, byte_level_spelling,
};
use serde_json::{Map, Value, json};

/// A BPE model with one id for each byte, then one for each merge.
fn byte_level_spec(merges: &[(&str, &str)]) -> TokenizerSpec {
    let mut vocab: Map<String, Value> = byte_level_alphabet()
        .iter()
        .enumerate()
        .map(|(byte, ch)| (ch.to_string(), json!(byte)))
        .collect();
    for (left, right) in merges {
        let id = vocab.len();
        vocab.insert(format!("{left}{right}"), json!(id));
    }
    let model = json!({ "type": "BPE", "vocab": vocab, "merges": merges });
    TokenizerSpec::new(model)
        .pre_tokenizer(byte_level(true))
        .decoder(byte_level(true))
}

/// A SentencePiece-style BPE model. Ids are the positions in `pieces`; `<unk>` must be one of them.
fn sentencepiece_spec(pieces: &[&str], merges: &[(&str, &str)], options: Value) -> TokenizerSpec {
    let vocab: Map<String, Value> = pieces
        .iter()
        .enumerate()
        .map(|(id, piece)| (piece.to_string(), json!(id)))
        .collect();
    let mut model = json!({
        "type": "BPE",
        "vocab": vocab,
        "merges": merges,
        "unk_token": "<unk>",
    });
    for (key, value) in options.as_object().unwrap() {
        model[key] = value.clone();
    }
    TokenizerSpec::new(model)
}

fn space_to_block() -> Value {
    json!({ "type": "Replace", "pattern": { "String": " " }, "content": "▁" })
}

fn encode(tokenizer: &Tokenizer, text: &str) -> OffsetEncoding {
    let encoding = tokenizer.encode_with_offsets(text, false).unwrap();
    assert_eq!(
        encoding.ids(),
        tokenizer.encode(text, false).unwrap().ids(),
        "offsets must not change the ids of {text:?}"
    );
    encoding
}

/// Each token with the original text that its range covers.
fn pieces<'a>(tokenizer: &Tokenizer, text: &'a str) -> Vec<(String, &'a str)> {
    let encoding = encode(tokenizer, text);
    encoding
        .ids()
        .iter()
        .zip(encoding.offsets())
        .map(|(&id, &(start, end))| (tokenizer.id_to_token(id).unwrap(), &text[start..end]))
        .collect()
}

fn owned<'a>(expected: &[(&str, &'a str)]) -> Vec<(String, &'a str)> {
    expected.iter().map(|&(t, s)| (t.to_owned(), s)).collect()
}

#[test]
fn byte_level_tokens_cover_whole_characters() {
    let tokenizer = byte_level_spec(&[("h", "i"), ("Ġ", "hi")]).build().unwrap();
    assert_eq!(
        pieces(&tokenizer, "hi hi é"),
        owned(&[
            ("hi", "hi"),
            ("Ġhi", " hi"),
            ("Ġ", " "),
            ("Ã", "é"),
            ("©", "é"),
        ])
    );
    assert_eq!(encode(&tokenizer, "").ids(), &[] as &[u32]);
}

#[test]
fn composed_characters_keep_their_original_bytes() {
    let tokenizer = byte_level_spec(&[])
        .normalizer(json!({ "type": "NFC" }))
        .build()
        .unwrap();
    // `e` and U+0301 become one character, so no token boundary lies between them.
    let text = "e\u{301}a";
    assert_eq!(
        encode(&tokenizer, text).offsets(),
        &[(0, 3), (0, 3), (3, 4)]
    );

    let normalized = tokenizer.normalize(text).unwrap();
    assert_eq!(normalized.text(), "éa");
    assert_eq!(normalized.split_at_original(0), Some(0));
    assert_eq!(normalized.split_at_original(1), None);
    assert_eq!(normalized.split_at_original(3), Some(2));
    assert_eq!(normalized.split_at_original(4), Some(3));
}

#[test]
fn deleted_and_inserted_text_moves_the_offsets() {
    let stripped = byte_level_spec(&[])
        .normalizer(json!({ "type": "Strip", "strip_left": true, "strip_right": true }))
        .build()
        .unwrap();
    assert_eq!(encode(&stripped, "  ab ").offsets(), &[(2, 3), (3, 4)]);

    let prepended = sentencepiece_spec(&["<unk>", "▁", "a", "b"], &[], json!({}))
        .normalizer(json!({
            "type": "Sequence",
            "normalizers": [{ "type": "Prepend", "prepend": "▁" }, space_to_block()],
        }))
        .build()
        .unwrap();
    let encoding = encode(&prepended, "a b");
    assert_eq!(encoding.ids(), &[1, 2, 1, 3]);
    // The inserted `▁` shares the first character, so no cut can fall between them.
    assert_eq!(encoding.offsets(), &[(0, 1), (0, 1), (1, 2), (2, 3)]);
}

#[test]
fn a_replacement_that_repeats_its_pattern_stays_one_piece() {
    let tokenizer = byte_level_spec(&[])
        .normalizer(json!({ "type": "Replace", "pattern": { "String": "a" }, "content": "aa" }))
        .build()
        .unwrap();
    let encoding = encode(&tokenizer, "aab");
    assert_eq!(
        encoding.offsets(),
        &[(0, 1), (0, 1), (1, 2), (1, 2), (2, 3)]
    );
}

#[test]
fn byte_fallback_tokens_share_the_character() {
    let bytes: Vec<String> = (0..=255u8).map(|byte| format!("<0x{byte:02X}>")).collect();
    let mut vocab = vec!["<unk>", "▁", "a", "▁a"];
    vocab.extend(bytes.iter().map(String::as_str));
    let tokenizer = sentencepiece_spec(
        &vocab,
        &[("▁", "a")],
        json!({ "byte_fallback": true, "fuse_unk": true }),
    )
    .normalizer(space_to_block())
    .build()
    .unwrap();
    assert_eq!(
        pieces(&tokenizer, "a a😀 a"),
        owned(&[
            ("a", "a"),
            ("▁a", " a"),
            ("<0xF0>", "😀"),
            ("<0x9F>", "😀"),
            ("<0x98>", "😀"),
            ("<0x80>", "😀"),
            ("▁a", " a"),
        ])
    );
}

#[test]
fn unknown_characters_are_covered_joined_or_one_by_one() {
    let build = |fuse_unk: bool| {
        let options = json!({ "fuse_unk": fuse_unk });
        sentencepiece_spec(&["<unk>", "a", "b"], &[], options)
            .build()
            .unwrap()
    };
    assert_eq!(
        pieces(&build(true), "aé?b!"),
        owned(&[("a", "a"), ("<unk>", "é?"), ("b", "b"), ("<unk>", "!")])
    );
    assert_eq!(
        pieces(&build(false), "aé?b"),
        owned(&[("a", "a"), ("<unk>", "é"), ("<unk>", "?"), ("b", "b")])
    );
}

#[test]
fn metaspace_follows_the_prepend_scheme() {
    let build = |scheme: &str| {
        let metaspace = json!({
            "type": "Metaspace",
            "replacement": "▁",
            "prepend_scheme": scheme,
            "split": true,
        });
        sentencepiece_spec(
            &["<unk>", "▁", "a", "b", "▁a", "▁b"],
            &[("▁", "a"), ("▁", "b")],
            json!({}),
        )
        .pre_tokenizer(metaspace)
        .added_tokens([AddedToken::from("<x>", true)])
        .build()
        .unwrap()
    };
    let ranges = |scheme: &str| encode(&build(scheme), "a b<x>a").into_parts();
    assert_eq!(
        ranges("always"),
        (vec![4, 5, 6, 4], vec![(0, 1), (1, 3), (3, 6), (6, 7)])
    );
    assert_eq!(
        ranges("first"),
        (vec![4, 5, 6, 2], vec![(0, 1), (1, 3), (3, 6), (6, 7)])
    );
    assert_eq!(
        ranges("never"),
        (vec![2, 5, 6, 2], vec![(0, 1), (1, 3), (3, 6), (6, 7)])
    );
}

#[test]
fn unigram_and_word_piece_tokens_are_covered() {
    let unigram = TokenizerSpec::new(json!({
        "type": "Unigram",
        "unk_id": 0,
        "vocab": [["<unk>", 0.0], ["▁", -3.0], ["he", -1.0], ["llo", -1.0], ["▁he", -1.0]],
    }))
    .normalizer(space_to_block())
    .build()
    .unwrap();
    assert_eq!(
        pieces(&unigram, "hello héllo hello"),
        owned(&[
            ("he", "he"),
            ("llo", "llo"),
            ("▁", " "),
            ("<unk>", "hé"),
            ("llo", "llo"),
            ("▁he", " he"),
            ("llo", "llo"),
        ])
    );

    let word_piece = TokenizerSpec::new(json!({
        "type": "WordPiece",
        "unk_token": "[UNK]",
        "continuing_subword_prefix": "##",
        "max_input_chars_per_word": 100,
        "vocab": { "[UNK]": 0, "play": 1, "##ing": 2, "##s": 3 },
    }))
    .normalizer(json!({ "type": "Lowercase" }))
    .pre_tokenizer(json!({ "type": "Whitespace" }))
    .build()
    .unwrap();
    assert_eq!(
        pieces(&word_piece, "Playing  plays xyz"),
        owned(&[
            ("play", "Play"),
            ("##ing", "ing"),
            ("play", "play"),
            ("##s", "s"),
            ("[UNK]", "xyz"),
        ])
    );
}

#[test]
fn added_tokens_report_the_text_they_match() {
    let tokenizer = byte_level_spec(&[])
        .normalizer(json!({ "type": "Lowercase" }))
        .added_tokens([
            AddedToken::from("<raw>", true).lstrip(true),
            AddedToken::from("<folded>", false).normalized(true),
        ])
        .build()
        .unwrap();
    let text = "É  <raw><FOLDED><RAW>";
    let raw = tokenizer.token_to_id("<raw>").unwrap();
    let folded = tokenizer.token_to_id("<folded>").unwrap();
    assert_eq!(
        tokenizer.added_token_spans(text).unwrap(),
        vec![(2, 9, raw), (9, 17, folded)]
    );
    let encoding = encode(&tokenizer, text);
    assert_eq!(encoding.ids()[..4], [0xC3, 0xA9, raw, folded]);
    assert_eq!(encoding.offsets()[..4], [(0, 2), (0, 2), (2, 9), (9, 17)]);
    assert_eq!(encoding.ids().len(), 4 + "<RAW>".len());
    assert!(tokenizer.added_tokens()[&raw].special);
    assert!(!tokenizer.added_tokens()[&folded].special);
}

#[test]
fn an_added_token_is_found_when_the_normalizer_changes_it() {
    let tokenizer = byte_level_spec(&[])
        .normalizer(json!({ "type": "Prepend", "prepend": "_" }))
        .added_tokens([AddedToken::from("</think>", false).normalized(true)])
        .build()
        .unwrap();
    assert_eq!(tokenizer.token_to_id("</think>"), Some(256));
    assert_eq!(tokenizer.token_to_id("a"), Some(u32::from(b'a')));
    assert_eq!(tokenizer.token_to_id("<missing>"), None);
}

#[test]
fn literal_text_cannot_write_added_tokens() {
    let tokenizer = byte_level_spec(&[])
        .added_tokens([
            AddedToken::from("<|end|>", true),
            AddedToken::from("<think>", false).normalized(true),
        ])
        .build()
        .unwrap();
    let text = "a<|end|><think>";
    let bytes: Vec<u32> = text.bytes().map(u32::from).collect();
    assert_eq!(encode(&tokenizer, text).ids().len(), 3);
    assert_eq!(tokenizer.encode_literal(text).unwrap(), bytes);
    let literal = tokenizer.encode_literal_with_offsets(text).unwrap();
    assert_eq!(literal.ids(), bytes);
    assert_eq!(literal.offsets()[..2], [(0, 1), (1, 2)]);
    assert_eq!(tokenizer.encode_literal("").unwrap(), Vec::<u32>::new());
}

fn template_spec() -> TokenizerSpec {
    let special = |id: u32, token: &str| json!({ "id": token, "ids": [id], "tokens": [token] });
    byte_level_spec(&[])
        .added_tokens([
            AddedToken::from("<s>", true),
            AddedToken::from("</s>", true),
        ])
        .post_processor(json!({
            "type": "TemplateProcessing",
            "single": [
                { "SpecialToken": { "id": "<s>", "type_id": 0 } },
                { "Sequence": { "id": "A", "type_id": 0 } },
                { "SpecialToken": { "id": "</s>", "type_id": 0 } },
            ],
            "pair": [
                { "SpecialToken": { "id": "<s>", "type_id": 0 } },
                { "Sequence": { "id": "A", "type_id": 0 } },
                { "SpecialToken": { "id": "</s>", "type_id": 0 } },
                { "SpecialToken": { "id": "</s>", "type_id": 0 } },
                { "Sequence": { "id": "B", "type_id": 0 } },
                { "SpecialToken": { "id": "</s>", "type_id": 0 } },
            ],
            "special_tokens": { "<s>": special(256, "<s>"), "</s>": special(257, "</s>") },
        }))
}

#[test]
fn template_tokens_have_an_empty_range() {
    let tokenizer = template_spec().build().unwrap();
    let encoding = tokenizer.encode_with_offsets("ab", true).unwrap();
    assert_eq!(encoding.ids(), &[256, 97, 98, 257]);
    assert_eq!(encoding.offsets(), &[(0, 0), (0, 1), (1, 2), (0, 0)]);

    let pair = tokenizer.encode_pair("a", "b", true).unwrap();
    assert_eq!(pair.ids(), &[256, 97, 257, 257, 98, 257]);
    assert_eq!(tokenizer.join_pair(&[97], &[98]), pair.ids());
}

#[test]
fn truncation_cuts_ids_and_offsets_together() {
    let build = |direction: &str| {
        template_spec()
            .truncation(json!({
                "direction": direction,
                "max_length": 4,
                "strategy": "LongestFirst",
                "stride": 0,
            }))
            .build()
            .unwrap()
    };
    let right = build("Right").encode_with_offsets("abcd", true).unwrap();
    assert_eq!(right.ids(), &[256, 97, 98, 257]);
    assert_eq!(right.offsets(), &[(0, 0), (0, 1), (1, 2), (0, 0)]);
    let left = build("Left").encode_with_offsets("abcd", true).unwrap();
    assert_eq!(left.ids(), &[256, 99, 100, 257]);
    assert_eq!(left.offsets(), &[(0, 0), (2, 3), (3, 4), (0, 0)]);

    let literal = build("Right").encode_literal_with_offsets("a<s>b").unwrap();
    assert_eq!(literal.ids(), &[97, 60, 115, 62]);
    assert_eq!(literal.offsets(), &[(0, 1), (1, 2), (2, 3), (3, 4)]);
}

#[test]
fn padding_has_an_empty_range() {
    let build = |direction: &str, strategy: Value, multiple: Option<usize>| {
        let spec = template_spec().padding(json!({
            "strategy": strategy,
            "direction": direction,
            "pad_to_multiple_of": multiple,
            "pad_id": 0,
            "pad_type_id": 0,
            "pad_token": "<pad>",
        }));
        spec.build().unwrap()
    };
    let right = build("Right", json!({ "Fixed": 5 }), None);
    let encoding = encode(&right, "abc");
    assert_eq!(encoding.ids(), &[97, 98, 99, 0, 0]);
    assert_eq!(encoding.offsets()[2..], [(2, 3), (0, 0), (0, 0)]);
    assert_eq!(encode(&right, "abcdef").ids().len(), 6);

    let left = build("Left", json!("BatchLongest"), Some(4));
    let encoding = encode(&left, "abcdef");
    assert_eq!(encoding.ids(), &[0, 0, 97, 98, 99, 100, 101, 102]);
    assert_eq!(encoding.offsets()[..3], [(0, 0), (0, 0), (0, 1)]);
    let literal = left.encode_literal("a<s>b").unwrap();
    assert_eq!(literal, &[0, 0, 0, 97, 60, 115, 62, 98]);
}

#[test]
fn both_decode_steps_wait_for_whole_characters() {
    let tokenizer = byte_level_spec(&[])
        .added_tokens([AddedToken::from("<|end|>", true)])
        .build()
        .unwrap();
    let ids = encode(&tokenizer, "aé😀<|end|>b").into_parts().0;
    for skip in [false, true] {
        let mut stream = tokenizer.decode_stream(skip);
        let (mut kept, mut prefix, mut prefix_index) = (Vec::new(), String::new(), 0);
        let mut chunks = Vec::new();
        for &id in &ids {
            let step = tokenizer
                .step_decode_stream(id, skip, &mut kept, &mut prefix, &mut prefix_index)
                .unwrap();
            assert_eq!(step, stream.step(id).unwrap());
            chunks.extend(step);
        }
        let expected: &[&str] = if skip {
            &["a", "é", "😀", "b"]
        } else {
            &["a", "é", "😀", "<|end|>", "b"]
        };
        assert_eq!(chunks, expected);
    }
}

#[test]
fn spec_gives_added_tokens_the_next_free_ids() {
    let spec = byte_level_spec(&[]).added_tokens([
        AddedToken::from("<a>", true),
        AddedToken::from("b", false),
        AddedToken::from("<c>", true),
    ]);
    let spec = TokenizerSpec::from_bytes(spec.to_bytes().unwrap())
        .unwrap()
        .added_tokens([
            AddedToken::from("<a>", false),
            AddedToken::from("<d>", true),
        ]);
    let tokenizer = spec.build().unwrap();
    let id = |token: &str| tokenizer.token_to_id(token);
    assert_eq!(id("<a>"), Some(256));
    assert_eq!(id("b"), Some(u32::from(b'b')));
    assert_eq!(id("<c>"), Some(257));
    assert_eq!(id("<d>"), Some(258));
    assert!(!tokenizer.added_tokens()[&256].special);
}

#[test]
fn byte_level_alphabet_is_one_to_one() {
    for byte in 0..=255u8 {
        assert_eq!(
            byte_level_byte(byte_level_alphabet()[usize::from(byte)]),
            Some(byte)
        );
    }
    assert_eq!(byte_level_spelling(" é\n"), "ĠÃ©Ċ");
    assert_eq!(byte_level_byte('不'), None);
}
