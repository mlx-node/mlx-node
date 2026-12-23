use std::time::{Duration, Instant};

use super::alloc::peak_during;
use super::*;
use crate::format::format;
use crate::parse::Parser;

fn took<R>(f: impl FnOnce() -> R) -> (R, Duration) {
    let t = Instant::now();
    let r = f();
    (r, t.elapsed())
}

fn parsed(body: &str) -> (Parser, Duration) {
    took(|| {
        let mut p = Parser::default();
        p.feed(body, true);
        p
    })
}

fn longest_id(d: &Docs) -> usize {
    d.snapshot()
        .iter()
        .flat_map(|e| {
            e.fences
                .iter()
                .flat_map(|f| f.nodes.iter().map(|n| n.id.len()))
        })
        .max()
        .unwrap_or(0)
}

#[test]
fn long_keys_keep_ids_short() {
    let k = format!("[{}]+\"\"", vec!["1e200"; 26].join(","));
    let mut body = String::new();
    for i in 0..23 {
        body.push_str(&format!("<Stack key={{{k}+{i}}}>"));
    }
    while body.len() < 63_000 {
        body.push_str("<Card/>");
    }
    let s = ui(&body);
    let ((d, r), peak) = peak_during(|| whole(0, &s));
    let sent = serde_json::to_string(&r).unwrap().len();
    assert!(peak < 64 << 20, "peak {peak} bytes");
    assert!(sent < 16 << 20, "sent {sent} bytes");
    assert!(longest_id(&d) <= 3249, "an id of {} bytes", longest_id(&d));
    assert!(has_error(
        &meta(&d, 0, 0),
        "prop",
        "key is longer than 128 bytes"
    ));

    let key = "/".repeat(8000);
    let mut body = String::new();
    for i in 0..7 {
        body.push_str(&format!("<Stack key=\"{key}{i}\">"));
    }
    while body.len() < 63_000 {
        body.push_str("<Card/>");
    }
    let ((d, r), peak) = peak_during(|| whole(0, &ui(&body)));
    assert!(peak < 64 << 20, "peak {peak} bytes");
    assert!(serde_json::to_string(&r).unwrap().len() < 16 << 20);
    assert!(longest_id(&d) <= 3249);

    let edge = format!("{}%", "a".repeat(125));
    let (_, n, m) = tree(&format!(
        "<Stack key=\"tokyo\"><Card key=\"{edge}\"/><Card key=\"{edge}a\"/></Stack>"
    ));
    assert!(
        n.contains_key(&format!("=tokyo/={}%25", "a".repeat(125))),
        "a key of 128 escaped bytes stays"
    );
    assert!(n.contains_key("=tokyo/1"), "a longer one uses its place");
    assert!(has_error(&m, "prop", "key is longer"));
}

#[test]
fn comments_in_unclosed_tags_settle_in_linear_time() {
    let mut body = "<a {/*".repeat(64_000 / 6 - 1);
    body.push_str("*/}");
    let (p, spent) = parsed(&body);
    assert!(spent < Duration::from_millis(50), "settle took {spent:?}");
    let (q, _) = parsed(&"<a {/*".repeat(64_000 / 6 - 1));
    assert_eq!(p.nodes.len(), q.nodes.len());

    let (_, n, m) = tree("<Card {/* a */} title=\"x\" {/* b */}>\n<Text>t</Text>\n</Card>");
    assert_eq!(node(&n, "0").props["title"], json!("x"), "{:?}", m.errors);
}

#[test]
fn open_tags_past_the_cap_are_skipped() {
    let body = format!(
        "<Text>{}{}</Text>",
        "<b>".repeat(32_000 / 3),
        "x ".repeat(16_000)
    );
    let (p, spent) = parsed(&body);
    assert!(spent < Duration::from_millis(40), "words took {spent:?}");
    assert!(
        p.errors
            .iter()
            .any(|e| e.code == "limit" && e.message.contains("open tags"))
    );
    let body = format!(
        "<Text>{}{}</Text>",
        "<b>".repeat(32_000 / 3),
        "</q>".repeat(8_000)
    );
    let (_, spent) = parsed(&body);
    assert!(
        spent < Duration::from_millis(40),
        "unmatched closes took {spent:?}"
    );

    let body = format!(
        "<Text>{}y{}</Text>\n<Card title=\"after\"/>",
        "<b>".repeat(300),
        "</b>".repeat(300)
    );
    let (_, n, _) = tree(&body);
    assert_eq!(node(&n, "0").text.as_deref(), Some("y"));
    assert_eq!(
        node(&n, "1").props["title"],
        json!("after"),
        "the Text closed"
    );
    let (_, n, m) = tree("<Text>a <b>bold <i>both</i></b> c</Text>");
    assert_eq!(node(&n, "0").text.as_deref(), Some("a bold both c"));
    assert!(m.errors.is_empty(), "{:?}", m.errors);
}

#[test]
fn a_br_in_text_breaks_the_line() {
    for s in [
        "<Text>Line one<br/>Line two</Text>",
        "<Text>Line one<br>Line two</Text>",
        "<Text>Line one <br/>\nLine two</Text>",
        "<Text><br/>Line one<br/>Line two<br/></Text>",
    ] {
        let (_, n, m) = tree(s);
        assert_eq!(
            node(&n, "0").text.as_deref(),
            Some("Line one\n\nLine two"),
            "{s}"
        );
        assert!(m.errors.is_empty(), "{s}: {:?}", m.errors);
    }
    let body = format!("<Text>{}</Text>", "x<br>".repeat(12_000));
    let (p, spent) = parsed(&body);
    assert!(spent < Duration::from_millis(40), "took {spent:?}");
    assert!(
        !p.errors.iter().any(|e| e.message.contains("open tags")),
        "{:?}",
        p.errors
    );
}

#[test]
fn attribute_strings_decode_entities() {
    let (_, n, _) = tree(
        "<Card title=\"The &quot;Pro&quot; plan &amp; more\"><Text>x &quot;y&quot;</Text></Card>\n\
         <Card title='&#65;&#x42; &lt;tag&gt; &apos;s &nbsp;|&foo; &amp'/>",
    );
    assert_eq!(
        node(&n, "0").props["title"],
        json!("The \"Pro\" plan & more")
    );
    assert_eq!(node(&n, "0/0").text.as_deref(), Some("x \"y\""));
    assert_eq!(
        node(&n, "1").props["title"],
        json!("AB <tag> 's \u{a0}|&foo; &amp")
    );
}

fn fmt(x: Value, kind: &str, arg: Value) -> Value {
    format(&x, Some(&json!(kind)), Some(&arg))
}

#[test]
fn fixed_digits_use_the_shortest_decimal_text() {
    assert_eq!(
        fmt(json!(6.022e23), "number", json!(0)),
        json!("602,200,000,000,000,000,000,000")
    );
    assert_eq!(
        fmt(json!(1e23), "currency", json!("USD")),
        json!("$100,000,000,000,000,000,000,000.00")
    );
    assert_eq!(
        fmt(json!(1.2345678901234567e18), "number", json!(2)),
        json!("1,234,567,890,123,456,800.00")
    );
    assert_eq!(fmt(json!(1234.5), "number", json!(2)), json!("1,234.50"));
    assert_eq!(fmt(json!(-0.125), "number", json!(2)), json!("-0.13"));
    assert_eq!(fmt(json!(5), "number", json!(0)), json!("5"));
    assert_eq!(fmt(json!(0.000001), "number", json!(3)), json!("0.000"));
    assert_eq!(fmt(json!(12.3), "percent", json!(1)), json!("1,230.0%"));
    assert_eq!(fmt(json!(1234), "currency", json!("JPY")), json!("¥1,234"));
}

#[test]
fn folded_parts_act_as_runtime_parts() {
    let (_, n, m) = tree(&format!("<Text>{}{{1-\"a\"}}</Text>", "w ".repeat(9000)));
    assert!(!m.errors.iter().any(|e| e.code == "expr"), "{:?}", m.errors);
    assert!(n["0"].text.as_ref().unwrap().len() <= 16 * 1024);
    let (_, folded, _) = tree("<Text>a {\"\"} b</Text>");
    let (_, read, _) = tree("<State e=\"\"/><Text>a {e} b</Text>");
    assert_eq!(folded["0"].text, read["1"].text);
    assert_eq!(folded["0"].text.as_deref(), Some("a b"));
    let (_, folded, _) = tree("<Text>{\"\"} a {null}</Text>");
    assert_eq!(folded["0"].text.as_deref(), Some("a"));
}

#[test]
fn bytes_carry_below_a_kilobyte_and_huge_percents_print_their_digits() {
    let none = Value::Null;
    assert_eq!(fmt(json!(1023.7), "bytes", none.clone()), json!("1 KB"));
    assert_eq!(fmt(json!(1023.4), "bytes", none.clone()), json!("1023 B"));
    assert_eq!(fmt(json!(-1023.5), "bytes", none.clone()), json!("-1 KB"));
    let p = fmt(json!(1e307), "percent", none);
    let want = format!("1{}%", ",000".repeat(103));
    assert_eq!(p, json!(want));
    assert_eq!(
        fmt(json!(-2e307), "percent", json!(1)),
        json!(format!("-2{}.0%", ",000".repeat(103)))
    );
}
