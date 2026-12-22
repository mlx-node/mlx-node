use super::*;

#[test]
fn unknown_tags_are_groups_with_their_kids() {
    let (_, n, m) = tree("<Fancy a=\"1\"><Text>in</Text>loose</Fancy>");
    assert_eq!(node(&n, "0").tag, "Group");
    assert_eq!(node(&n, "0").kids.as_ref().unwrap(), &vec!["0/0", "0/1"]);
    assert_eq!(node(&n, "0/1").text.as_deref(), Some("loose"));
    assert_eq!(m.status, "settled");
}

#[test]
fn fragments_are_groups() {
    let (_, n, _) = tree("<><Text>a</Text></>");
    assert_eq!(node(&n, "0").tag, "Group");
    assert_eq!(node(&n, "0").kids.as_ref().unwrap(), &vec!["0/0"]);
}

#[test]
fn end_tags_close_down_to_their_element() {
    let (_, n, m) = tree("<Card><Stack><Text>a</Card><Text>b</Text>");
    assert_eq!(m.roots, vec!["0", "1"]);
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    assert_eq!(node(&n, "0/0/0").text.as_deref(), Some("a"));
    let (_, _, m) = tree("<Card></Stack><Text>b</Text></Card>");
    assert!(has_error(&m, "syntax", "</Stack> closes nothing"));
    let (_, n, _) = tree("<Card><Text>a</></Card>");
    assert_eq!(node(&n, "0/0").text.as_deref(), Some("a"));
}

#[test]
fn missing_end_tags_close_at_the_end() {
    let (_, n, m) = tree("<Card title=\"x\"><Stack><Text>a");
    assert!(m.errors.is_empty());
    assert_eq!(m.status, "settled");
    assert_eq!(node(&n, "0/0/0").text.as_deref(), Some("a"));
}

#[test]
fn tool_call_strings_stay_text() {
    for s in [
        "<tool_call>",
        "<|tool_call>",
        "<|channel>",
        "<tool_calls:x>",
        "<a.b>",
        "<1x>",
        "< Card>",
    ] {
        let (_, n, _) = tree(&format!("<Text>say {s} now</Text>"));
        assert_eq!(
            node(&n, "0").text.as_deref(),
            Some(format!("say {s} now").as_str()),
            "{s}"
        );
    }
}

#[test]
fn a_bad_tag_skips_to_the_next_angle() {
    let (_, n, m) = tree("<Card title=\"a\" =oops><Text>after</Text>");
    assert!(
        m.errors.iter().any(|e| e.code == "syntax"),
        "{:?}",
        m.errors
    );
    assert_eq!(node(&n, "0").text.as_deref(), Some("after"));
    assert_eq!(m.errors[0].line, 1);
}

#[test]
fn a_spread_attribute_is_skipped() {
    let (_, n, m) = tree("<Badge {...rest} tone=\"info\">x</Badge>");
    assert!(has_error(&m, "syntax", "without an attribute name"));
    assert_eq!(node(&n, "0").props["tone"], "info");
}

#[test]
fn duplicate_attributes_last_wins() {
    let (_, n, _) = tree("<Badge tone=\"info\" tone=\"danger\">x</Badge>");
    assert_eq!(node(&n, "0").props["tone"], "danger");
}

#[test]
fn a_slash_send_draws_disabled() {
    let (_, n, m) =
        tree("<Button send=\"/clear\">Clear</Button><Choice><Option>/model</Option></Choice>");
    assert_eq!(node(&n, "0").props["disabled"], true);
    assert!(node(&n, "0").props.get("send").is_none());
    assert_eq!(node(&n, "1/0").props["disabled"], true);
    assert_eq!(m.errors.iter().filter(|e| e.code == "prop").count(), 2);
}

#[test]
fn entities() {
    let (_, n, _) = tree("<Text>&lt;&gt;&amp;&quot;&apos;&nbsp;&#65;&#x1F600;&copy;&#xZZ;&</Text>");
    assert_eq!(
        node(&n, "0").text.as_deref(),
        Some("<>&\"'\u{a0}A😀&copy;&#xZZ;&")
    );
}

#[test]
fn whitespace_rules() {
    let (_, n, _) = tree("<Text>\n   a   b\n\n\n c \t\n</Text>");
    assert_eq!(node(&n, "0").text.as_deref(), Some("a b\n\nc"));
}

#[test]
fn a_stray_brace_is_text_at_the_end() {
    let (_, n, m) = tree("<Text>a { b</Text>");
    assert!(m.errors.iter().any(|e| e.code == "syntax"));
    assert!(node(&n, "0").text.as_deref().unwrap().starts_with("a {"));
}

#[test]
fn a_blank_body_is_not_broken() {
    let (d, _) = whole(0, "```ui\n\n```\n");
    assert_eq!(meta(&d, 0, 0).status, "settled");
    let (d, _) = whole(0, "```ui\n<Card\n```\n");
    let m = meta(&d, 0, 0);
    assert_eq!(m.status, "broken");
    assert!(has_error(&m, "syntax", "never closed"));
    let (d, _) = whole(0, "```ui\n<Foo></Foo>\n```\n");
    assert_eq!(
        meta(&d, 0, 0).status,
        "broken",
        "an empty group draws nothing"
    );
}

#[test]
fn limit_body_size() {
    let mut body = String::new();
    while body.len() < 70 * 1024 {
        body.push_str("<Text>0123456789 0123456789 0123456789</Text>\n");
    }
    let (_, n, m) = tree(&body);
    assert!(has_error(&m, "limit", "64 KiB"));
    let drawn: usize = n.len();
    assert!(drawn < 2000 && drawn > 1300, "{drawn}");
}

#[test]
fn limit_nodes() {
    let body = "<Badge>x</Badge>".repeat(2100);
    let (_, n, m) = tree(&body);
    assert_eq!(n.len(), 2000);
    assert_eq!(m.errors.iter().filter(|e| e.code == "limit").count(), 1);
}

#[test]
fn limit_depth() {
    let body = format!(
        "{}<Text>deep</Text>{}",
        "<Stack>".repeat(30),
        "</Stack>".repeat(30)
    );
    let (_, n, m) = tree(&body);
    assert!(has_error(&m, "limit", "deeper than 24"));
    let depth = n
        .values()
        .filter(|n| n.tag == "Stack")
        .map(|n| n.id.split('/').count())
        .max()
        .unwrap();
    assert_eq!(depth, 24);
    assert!(
        n.values().any(|n| n.text.as_deref() == Some("deep")),
        "deeper parts become text"
    );
}

#[test]
fn limit_attributes() {
    let attrs: String = (0..40).map(|i| format!(" a{i}=\"{i}\"")).collect();
    let (_, n, m) = tree(&format!("<Badge{attrs} tone=\"info\">x</Badge>"));
    assert!(
        m.errors
            .iter()
            .any(|e| e.code == "syntax" || e.code == "limit"),
        "{:?}",
        m.errors
    );
    assert_eq!(
        node(&n, "0").props["tone"],
        "neutral",
        "attributes past 32 are skipped"
    );
}

#[test]
fn limit_string_value() {
    let long = "x".repeat(9000);
    let (_, n, m) = tree(&format!("<Card title=\"{long}\"/>"));
    assert!(m.errors.iter().any(|e| e.code == "limit"));
    assert_eq!(node(&n, "0").props["title"].as_str().unwrap().len(), 8192);
    let long = "é".repeat(5000);
    let (_, n, _) = tree(&format!("<Card title=\"{long}\"/>"));
    assert_eq!(node(&n, "0").props["title"].as_str().unwrap().len(), 8192);
}

#[test]
fn limit_text_of_a_node() {
    let long = "word ".repeat(4000);
    let (_, n, m) = tree(&format!("<Text>{long}</Text>"));
    assert!(has_error(&m, "limit", "16 KiB"));
    assert!(node(&n, "0").text.as_deref().unwrap().len() <= 16 * 1024);
}

#[test]
fn limit_array_literal() {
    let items: Vec<String> = (0..1200).map(|i| i.to_string()).collect();
    let (_, n, _) = tree(&format!(
        "<Chart kind=\"line\" labels={{[{}]}} series={{[{{name: \"a\", values: [1]}}]}}/>",
        items.join(",")
    ));
    let labels = node(&n, "0").props["labels"].as_array().unwrap().len();
    assert!(labels <= 1000, "{labels}");
}

#[test]
fn limit_expression_size_and_nesting() {
    let deep = format!("{}1{}", "(".repeat(80), ")".repeat(80));
    let (_, n, m) = tree(&format!("<Stat label=\"a\" value={{{deep}}}/>"));
    assert!(has_error(&m, "limit", ""), "{:?}", m.errors);
    assert_eq!(node(&n, "0").tag, "Broken");
    let wide = vec!["1"; 3000].join("+");
    let (_, _, m) = tree(&format!("<Stat label=\"a\" value={{{wide}}}/>"));
    assert!(m.errors.iter().any(|e| e.code == "limit"), "{:?}", m.errors);
}

#[test]
fn limit_errors_kept() {
    let body = "</X>".repeat(30);
    let (_, _, m) = tree(&body);
    assert_eq!(m.errors.len(), 21);
    let last = m.errors.last().unwrap();
    assert_eq!(last.code, "limit");
    assert_eq!(last.message, "10 more errors");
}

#[test]
fn limit_fences_per_entry() {
    let s: String = (0..18).map(|i| ui(&format!("<Text>{i}</Text>"))).collect();
    let (d, _) = whole(0, &s);
    assert_eq!(d.snapshot()[0].fences.len(), 16);
}

#[test]
fn line_and_column_count_from_one_in_the_body() {
    let (_, _, m) = tree("<Text>a</Text>\n  </Nope>");
    assert_eq!((m.errors[0].line, m.errors[0].col), (2, 3));
    let (_, _, m) = tree("<Text>é😀</Text></Nope>");
    assert_eq!((m.errors[0].line, m.errors[0].col), (1, 16));
}
