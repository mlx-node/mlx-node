use super::*;
use crate::pass::{error_lines, parse_marker};
use crate::wire::{UiError, UiInput};

const PASS: &str = "```ui\n<Card title=\"Hotels\">\n  <Table columns={[\"Hotel\", {label: \"Price\", unit: \"$\"}]}>\n    <Row cells={[\"Sora\", 120]}/>\n    <Row cells={[\"Mori\", 95]}/>\n  </Table>\n  <State n={2}/>\n  <Slider bind=\"n\" min={1} max={5}/>\n  <Text>{n} nights</Text>\n</Card>\n```";

fn marker_answer() -> String {
    corpus().into_iter().find(|(n, _)| n == "marker").unwrap().1
}

fn settled_marker() -> (Docs, UiResult, String) {
    let s = marker_answer();
    let (d, r) = whole(0, &s);
    let key = meta(&d, 0, 0).key.unwrap();
    (d, r, key)
}

#[test]
fn marker_bodies() {
    let m = parse_marker("{intent: \"a view\", data: {x: [1, 2]}, extra: 1}").unwrap();
    assert_eq!(m.intent, "a view");
    assert_eq!(m.data, json!({"x": [1, 2]}));
    let m = parse_marker("{\"intent\": \"json works\"}").unwrap();
    assert_eq!(m.data, Value::Null);
    assert_eq!(parse_marker("{data: 1}").unwrap_err().code, "required");
    assert_eq!(
        parse_marker("{intent: \"  \"}").unwrap_err().code,
        "required"
    );
    assert_eq!(parse_marker("").unwrap_err().code, "required");
    assert_eq!(parse_marker("{intent: x}").unwrap_err().code, "syntax");
    assert_eq!(parse_marker("[1]").unwrap_err().code, "syntax");
    let e = parse_marker("{intent: \"a\",\n  data: {x: }}").unwrap_err();
    assert_eq!((e.code.as_str(), e.line), ("syntax", 2));
    let big = format!("{{intent: \"{}\"}}", "x".repeat(17 * 1024));
    assert_eq!(parse_marker(&big).unwrap_err().code, "limit");
}

#[test]
fn a_marker_waits_and_asks_at_settle() {
    let s = marker_answer();
    let mut d = docs();
    let cut = s.find("batteryShots").unwrap();
    let r = update(&mut d, text(0, &s[..cut], false));
    assert!(r.asks.is_empty());
    let m = meta(&d, 0, 0);
    assert_eq!((m.kind.as_str(), m.status.as_str()), ("pass", "waiting"));
    assert!(m.roots.is_empty());
    let r = update(&mut d, append(0, &s[cut..], false));
    assert_eq!(r.asks.len(), 1, "the closer settles the marker");
    let ask = &r.asks[0];
    assert_eq!(
        ask.intent,
        "compare the 3 cameras by price, weight and battery"
    );
    assert_eq!(ask.data["cameras"][1]["name"], "B2");
    assert_eq!(ask.context, s[..s.find("```ui-request").unwrap()]);
    assert_eq!(ask.key, meta(&d, 0, 0).key.unwrap());
    assert_eq!(d.ask(0, 0, &ask.key).as_ref(), Some(ask));
    let r = update(&mut d, append(0, "", true));
    assert!(r.asks.is_empty(), "one ask per marker");
}

#[test]
fn the_context_is_the_last_4000_units() {
    let s = format!(
        "{}\n```ui-request\n{{intent: \"x\"}}\n```\n",
        "😀".repeat(3000)
    );
    let (_, r) = whole(0, &s);
    let ctx = &r.asks[0].context;
    assert_eq!(
        ctx.encode_utf16().count(),
        3999,
        "a surrogate pair is never split"
    );
    let s = format!(
        "{}\n```ui-request\n{{intent: \"x\"}}\n```\n",
        "a".repeat(5000)
    );
    let (_, r) = whole(0, &s);
    assert_eq!(r.asks[0].context.len(), 4000);
}

#[test]
fn a_bad_marker_fails_without_a_pass() {
    let (d, r) = whole(0, "Text.\n```ui-request\n{data: 1}\n```\n");
    assert!(r.asks.is_empty());
    let m = meta(&d, 0, 0);
    assert_eq!(m.status, "failed");
    assert_eq!(codes(&m), vec!["required"]);
}

#[test]
fn a_pass_streams_then_settles() {
    let (mut d, first, key) = settled_marker();
    let mut results = vec![first];
    let mut rng = Rng::new(3);
    let ends = chunks(PASS, &mut rng);
    for &end in &ends[..ends.len() - 1] {
        let r = d.pass(0, 0, &key, &PASS[..end], false, false);
        assert!(r.refused.is_none());
        results.push(r);
        assert_eq!(meta(&d, 0, 0).status, "streaming");
    }
    results.push(d.pass(0, 0, &key, PASS, true, false));
    let m = meta(&d, 0, 0);
    assert_eq!(m.status, "settled", "{:?}", m.errors);
    assert_eq!(m.roots, vec!["0"]);
    assert!(m.source.is_none());
    assert_eq!(
        m.head, "{intent: \"compare the 3 cameras ",
        "the head stays the marker's"
    );
    assert_eq!(live(&d, 0, 0).unwrap().values["n"], 2);
    assert_eq!(replay(&results), Client::from_snapshot(&d.snapshot()));
    let i = UiInput {
        entry: 0,
        ordinal: 0,
        key: key.clone(),
        name: "n".into(),
        value: json!(4),
        client: "c".into(),
        n: 1.0,
    };
    let r = d.input(&i);
    assert!(r.refused.is_none(), "{r:?}");
    assert_eq!(nodes(&d, 0, 0)["0/3"].text.as_deref(), Some("4 nights"));
}

#[test]
fn a_pass_that_reads_a_name_nothing_declares_waits_for_repair() {
    let (mut d, _, key) = settled_marker();
    let bad = "```ui\n<State nights={2}/>\n<Text>A {days}-day trip, {nights} nights.</Text>\n```";
    d.pass(0, 0, &key, bad, true, false);
    let m = meta(&d, 0, 0);
    assert_eq!(m.status, "streaming");
    assert_eq!(m.errors[0].message, "no State or bind has the name days");
    d.pass(0, 0, &key, &bad.replace("{days}", "3"), true, false);
    assert_eq!(meta(&d, 0, 0).status, "settled");
}

#[test]
fn a_pass_with_errors_waits_for_repair() {
    let (mut d, first, key) = settled_marker();
    let bad = "```ui\n<Card title=\"Hotels\">\n  <Stat label=\"Cheapest\" value={95}/>\n  <Badge =x>oops</Badge>\n</Card>\n```";
    let r1 = d.pass(0, 0, &key, bad, true, false);
    let m = meta(&d, 0, 0);
    assert_eq!(
        m.status, "streaming",
        "the host repairs or calls passFailed"
    );
    assert!(m.errors.iter().any(|e| e.code == "syntax"));
    assert_eq!(m.source.as_deref(), Some(bad));
    let lines = error_lines(&m.errors);
    assert!(
        lines.starts_with("- line 3, column 10, syntax: "),
        "{lines}"
    );
    let i = UiInput {
        entry: 0,
        ordinal: 0,
        key: key.clone(),
        name: "n".into(),
        value: json!(4),
        client: "c".into(),
        n: 1.0,
    };
    assert_eq!(d.input(&i).refused.as_deref(), Some("ui-not-ready"));
    let before = nodes(&d, 0, 0);
    let r2 = d.pass(0, 0, &key, &PASS[..40], false, false);
    assert!(
        r2.ops.is_empty(),
        "a repair round keeps the last tree: {:?}",
        r2.ops
    );
    assert_eq!(nodes(&d, 0, 0), before);
    let r3 = d.pass(0, 0, &key, PASS, true, false);
    assert_eq!(meta(&d, 0, 0).status, "settled");
    assert!(r3.ops.iter().any(
        |op| matches!(op, UiOp::Node { node, .. } if node.id == "0/0" && node.tag == "Table")
    ));
    assert_eq!(
        replay(&[first, r1, r2, r3]),
        Client::from_snapshot(&d.snapshot())
    );
}

#[test]
fn pass_failed() {
    let (mut d, _, key) = settled_marker();
    d.pass(0, 0, &key, "no fence at all, <Card", true, false);
    let r = d.pass_failed(0, 0, &key);
    let m = meta(&d, 0, 0);
    assert_eq!(m.status, "failed");
    assert!(m.source.is_some());
    assert!(
        r.ops
            .iter()
            .any(|op| matches!(op, UiOp::Fence { meta, .. } if meta.status == "failed"))
    );
}

#[test]
fn pass_text_without_a_ui_fence() {
    let (mut d, _, key) = settled_marker();
    d.pass(
        0,
        0,
        &key,
        "<Card title=\"No fence\"><Text>x</Text></Card>",
        true,
        false,
    );
    assert_eq!(meta(&d, 0, 0).status, "settled");
    let (mut d, _, key) = settled_marker();
    d.pass(
        0,
        0,
        &key,
        "Here:\n```jsx\n<Badge>y</Badge>\n```\n",
        true,
        false,
    );
    assert_eq!(meta(&d, 0, 0).status, "settled", "{:?}", meta(&d, 0, 0));
}

#[test]
fn pass_refusals() {
    let (mut d, _, key) = settled_marker();
    assert_eq!(
        d.pass(0, 0, "0:0:nope", PASS, true, false)
            .refused
            .as_deref(),
        Some("ui-stale")
    );
    assert_eq!(
        d.pass(0, 1, &key, PASS, true, false).refused.as_deref(),
        Some("ui-stale")
    );
    assert_eq!(
        d.pass(3, 0, &key, PASS, true, false).refused.as_deref(),
        Some("ui-stale")
    );
    let mut d = docs();
    update(&mut d, text(0, "```ui-request\n{intent: \"x\"}", false));
    assert_eq!(
        d.pass(0, 0, "0:0:x", PASS, true, false).refused.as_deref(),
        Some("ui-not-ready")
    );
    let (mut d, _) = whole(0, &ui("<Text>inline</Text>"));
    let k = meta(&d, 0, 0).key.unwrap();
    assert_eq!(
        d.pass(0, 0, &k, PASS, true, false).refused.as_deref(),
        Some("ui-stale")
    );
}

#[test]
fn a_stored_pass_draws_at_settle() {
    let (_, _, key) = settled_marker();
    let stored = json!({"v": 1, "fences": {key.clone(): {
        "key": key, "values": {"n": 5},
        "pass": {"text": PASS, "status": "settled", "rounds": 0, "model": "m", "at": 1},
        "at": 1
    }}});
    let mut d = docs_with(stored);
    let r = update(&mut d, text(0, &marker_answer(), true));
    assert!(r.asks.is_empty());
    let m = meta(&d, 0, 0);
    assert_eq!(m.status, "settled");
    assert_eq!(live(&d, 0, 0).unwrap().values["n"], 5);
    assert_eq!(nodes(&d, 0, 0)["0/3"].text.as_deref(), Some("5 nights"));
    assert_eq!(replay(&[r]), Client::from_snapshot(&d.snapshot()));
}

#[test]
fn a_stored_failed_pass_shows_failed() {
    let (_, _, key) = settled_marker();
    let stored = json!({"v": 1, "fences": {key.clone(): {
        "key": key, "pass": {"text": "<Card", "status": "failed", "rounds": 2, "model": "m", "at": 1}, "at": 1
    }}});
    let mut d = docs_with(stored);
    let r = update(&mut d, text(0, &marker_answer(), true));
    assert!(r.asks.is_empty());
    assert_eq!(meta(&d, 0, 0).status, "failed");
    assert!(d.ask(0, 0, &key).is_some(), "Try again can still ask");
}

#[test]
fn error_line_format() {
    let e = UiError {
        line: 3,
        col: 14,
        code: "syntax".into(),
        message: "expected \">\" to end the start tag".into(),
    };
    assert_eq!(
        error_lines(&[e]),
        "- line 3, column 14, syntax: expected \">\" to end the start tag\n"
    );
}
