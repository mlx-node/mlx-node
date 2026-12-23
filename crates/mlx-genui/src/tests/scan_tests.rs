use crate::scan::{FenceKind, MAX_UI_FENCES, Scan, fence_word, strip_bidi};

fn scan(s: &str) -> Scan {
    let mut sc = Scan::new();
    sc.push(s);
    sc.finish();
    sc
}

fn bodies(s: &str) -> Vec<(FenceKind, String)> {
    scan(s)
        .fences
        .iter()
        .map(|f| (f.kind, f.body.clone()))
        .collect()
}

#[test]
fn fence_word_matches_the_page() {
    assert_eq!(fence_word("ui").as_deref(), Some("ui"));
    assert_eq!(fence_word("UI").as_deref(), Some("ui"));
    assert_eq!(fence_word("  ui  ").as_deref(), Some("ui"));
    assert_eq!(fence_word("{.ui}").as_deref(), Some("ui"));
    assert_eq!(fence_word("{ .ui .other}").as_deref(), Some("ui"));
    assert_eq!(fence_word(".ui").as_deref(), Some("ui"));
    assert_eq!(fence_word("ui-request").as_deref(), Some("ui-request"));
    assert_eq!(fence_word("ui title=\"x\"").as_deref(), Some("ui"));
    assert_eq!(fence_word("ui,ignore").as_deref(), Some("ui"));
    assert_eq!(
        fence_word("abcdefghijklmnop").as_deref(),
        Some("abcdefghijklmnop")
    );
    assert_eq!(fence_word("abcdefghijklmnopq"), None);
    assert_eq!(fence_word("ui.x"), None);
    assert_eq!(fence_word("\"ui\""), None);
    assert_eq!(fence_word(""), None);
}

#[test]
fn openers_and_closers() {
    let s = "a\n```ui\n<Text>a</Text>\n```\n   ```ui\n   <Text>b</Text>\n   ```\n    ```ui\nnot a fence\n    ```\n~~~ui\n<Text>c</Text>\n~~~~\n";
    let b = bodies(s);
    assert_eq!(
        b,
        vec![
            (FenceKind::Inline, "<Text>a</Text>".into()),
            (FenceKind::Inline, "<Text>c</Text>".into()),
        ]
    );
}

#[test]
fn closer_needs_the_same_char_and_length() {
    let s = "````ui\n<Text>a</Text>\n```\n~~~~\n``````\nafter\n";
    let b = bodies(s);
    assert_eq!(
        b,
        vec![(FenceKind::Inline, "<Text>a</Text>\n```\n~~~~".into())]
    );
    let s = "```ui\nx\n```  \nafter\n```ui\ny\n``` z\n```\n";
    let b = bodies(s);
    assert_eq!(
        b,
        vec![
            (FenceKind::Inline, "x".into()),
            (FenceKind::Inline, "y\n``` z".into())
        ]
    );
}

#[test]
fn backtick_info_cannot_hold_a_backtick() {
    assert!(bodies("```ui`\n<Text>a</Text>\n```\n").is_empty());
    assert_eq!(
        bodies("~~~ui`\nx\n~~~\n").len(),
        0,
        "a word that runs into ` names nothing"
    );
}

#[test]
fn inside_other_fences_and_quotes() {
    let s =
        "````md\n```ui\nx\n```\n````\n> ```ui\n> x\n> ```\n```js\n```ui\n```\n```ui\nreal\n```\n";
    assert_eq!(bodies(s), vec![(FenceKind::Inline, "real".into())]);
}

#[test]
fn marker_fences() {
    let b = bodies("```ui-request\n{intent: \"x\"}\n```\n```ui-requests\ny\n```\n");
    assert_eq!(b, vec![(FenceKind::Marker, "{intent: \"x\"}".into())]);
}

#[test]
fn no_closer_settles_only_at_the_end() {
    let mut sc = Scan::new();
    sc.push("```ui\n<Text>a</Text>\n");
    assert_eq!(sc.fences.len(), 1);
    assert!(!sc.fences[0].settled);
    assert_eq!(sc.fences[0].body, "<Text>a</Text>");
    sc.push("<Text>b");
    assert_eq!(sc.fences[0].body, "<Text>a</Text>\n<Text>b");
    sc.finish();
    assert!(sc.fences[0].settled);
    assert_eq!(sc.fences[0].body, "<Text>a</Text>\n<Text>b");
}

#[test]
fn a_partial_line_that_may_close_is_held() {
    let mut sc = Scan::new();
    sc.push("```ui\n<Text>a</Text>\n``");
    assert_eq!(sc.fences[0].body, "<Text>a</Text>");
    sc.push("`");
    assert_eq!(sc.fences[0].body, "<Text>a</Text>");
    assert!(!sc.fences[0].settled);
    sc.push("\n");
    assert!(sc.fences[0].settled);
    assert_eq!(sc.fences[0].body, "<Text>a</Text>");
}

#[test]
fn indentation_is_stripped_up_to_the_opener() {
    let s = "  ```ui\n    <Text>a</Text>\n <Text>b</Text>\n  ```\n";
    assert!(bodies(s).is_empty(), "an indented ui fence is a code block");
    let mut sc = Scan::any_word();
    sc.push(s);
    sc.finish();
    assert_eq!(sc.fences[0].body, "  <Text>a</Text>\n<Text>b</Text>");
}

#[test]
fn crlf_lines() {
    let b = bodies("```ui\r\n<Text>a</Text>\r\n<Text>b</Text>\r\n```\r\n");
    assert_eq!(
        b,
        vec![(FenceKind::Inline, "<Text>a</Text>\n<Text>b</Text>".into())]
    );
}

#[test]
fn sixteen_fences_at_most() {
    let mut s = String::new();
    for i in 0..20 {
        s.push_str(&format!("```ui\n<Text>{i}</Text>\n```\n"));
    }
    let sc = scan(&s);
    assert_eq!(sc.fences.len(), MAX_UI_FENCES);
    assert_eq!(sc.fences[15].body, "<Text>15</Text>");
}

#[test]
fn bidi_controls_are_removed() {
    let s = "a\u{202E}b\u{2066}c\u{200E}\u{200F}d\u{061C}e\u{2069}";
    assert_eq!(strip_bidi(s), "abcde");
    assert!(matches!(
        strip_bidi("plain — text"),
        std::borrow::Cow::Borrowed(_)
    ));
}

#[test]
fn every_split_gives_the_same_bodies() {
    for (_, text) in super::corpus() {
        let whole = bodies(&text);
        for k in super::splits(&text) {
            let mut sc = Scan::new();
            sc.push(&text[..k]);
            sc.push(&text[k..]);
            sc.finish();
            let got: Vec<(FenceKind, String)> =
                sc.fences.iter().map(|f| (f.kind, f.body.clone())).collect();
            assert_eq!(got, whole, "split at {k}");
        }
    }
}
