use std::time::{Duration, Instant};

use super::alloc::peak_during;
use super::*;
use crate::wire::UiInput;

fn key(d: &Docs) -> String {
    meta(d, 0, 0).key.unwrap()
}

fn values(d: &Docs) -> Value {
    Value::Object(live(d, 0, 0).unwrap().values)
}

#[test]
fn a_control_range_reads_the_values_of_the_same_refresh() {
    let body = "<State x={12} limit={5}/>\n<Slider bind=\"x\" max={limit}/>\n<Text>{x}</Text>";
    let s = ui(body);
    let (whole_doc, _) = whole(0, &s);
    let cut = s.find("<Slider").unwrap();
    let (split_doc, _) = stream(0, &s, &[cut, s.len()], true);
    assert_eq!(values(&whole_doc)["x"], json!(5), "max is 5 in one update");
    assert_eq!(
        values(&split_doc)["x"],
        json!(5),
        "max is 5 when State came first"
    );
    assert_eq!(snap_json(&whole_doc), snap_json(&split_doc));

    let body =
        "<State cap={10} x={8}/>\n<Slider bind=\"cap\" max={20}/>\n<Slider bind=\"x\" max={cap}/>";
    let (mut d, _) = whole(0, &ui(body));
    let r = d.input(&UiInput {
        entry: 0,
        ordinal: 0,
        key: key(&d),
        name: "cap".into(),
        value: json!(4),
        client: "c".into(),
        n: 1.0,
    });
    assert!(r.refused.is_none(), "{r:?}");
    assert_eq!(
        values(&d),
        json!({"cap": 4, "x": 4}),
        "x follows the new max"
    );
    assert_eq!(nodes(&d, 0, 0)["2"].props["max"], json!(4));
}

fn settle_time(body: &str) -> Duration {
    let s = ui(body);
    let t = Instant::now();
    let _ = whole(0, &s);
    t.elapsed()
}

#[test]
fn unclosed_braces_settle_in_linear_time() {
    for (name, unit) in [
        ("text {", "{"),
        ("text {\"", "{\""),
        ("attribute {", "<A b={ "),
        ("attribute comment", "<A {/* "),
    ] {
        let body = unit.repeat(60 * 1024 / unit.len());
        let took = settle_time(&body);
        assert!(
            took < Duration::from_millis(500),
            "{name}: settle took {took:?}"
        );
    }
}

#[test]
fn reading_a_large_state_value_is_charged_by_its_size() {
    let big = "x".repeat(8000);
    let reads = vec!["big"; 1000].join(", ");
    let body = format!("<State big={{[\"{big}\"]}}/>\n<Text>{{[{reads}]}}</Text>");
    let s = ui(&body);
    let ((d, _), peak) = peak_during(|| whole(0, &s));
    assert!(peak < 4 << 20, "peak {peak} bytes");
    assert!(has_error(&meta(&d, 0, 0), "limit", "budget"));
}

#[test]
fn a_text_stops_growing_past_its_limit() {
    let s8k = "x".repeat(8000);
    let segs = "{s}".repeat(2000);
    let body = format!("<State s=\"{s8k}\"/>\n<Text>{segs}</Text>");
    let s = ui(&body);
    let ((d, _), peak) = peak_during(|| whole(0, &s));
    assert!(peak < 4 << 20, "peak {peak} bytes");
    let text = nodes(&d, 0, 0)["1"].text.clone().unwrap();
    assert_eq!(text.len(), 16 * 1024);
}

#[test]
fn format_keeps_the_string_budget() {
    let code = "x".repeat(8190);
    let body = format!("<State c=\"{code}\"/>\n<Text>{{format(1, \"currency\", c)}}</Text>");
    let (_, n, m) = tree(&body);
    let text = node(&n, "1").text.clone().unwrap_or_default();
    assert!(text.len() <= 8 * 1024, "{} bytes", text.len());
    assert!(has_error(&m, "limit", ""), "{:?}", m.errors);
}

fn marker() -> (Docs, String) {
    let s = corpus().into_iter().find(|(n, _)| n == "marker").unwrap().1;
    let (d, _) = whole(0, &s);
    let k = key(&d);
    (d, k)
}

#[test]
fn a_try_again_after_a_failed_repair_draws_the_new_text() {
    let (mut d, k) = marker();
    let bad = "```ui\n<Card title=\"Old\">\n  <Table/>\n</Card>\n```";
    d.pass(0, 0, &k, bad, true, false);
    assert_eq!(meta(&d, 0, 0).status, "streaming");
    d.pass(0, 0, &k, "```ui\n", false, false);
    d.pass_failed(0, 0, &k);
    assert_eq!(meta(&d, 0, 0).status, "failed");
    let good = "```ui\n<Card title=\"New\">\n  <Text>fine</Text>\n</Card>\n```";
    d.pass(0, 0, &k, &good[..20], false, false);
    d.pass(0, 0, &k, good, true, false);
    let m = meta(&d, 0, 0);
    assert_eq!(m.status, "settled", "{:?}", m.errors);
    assert_eq!(nodes(&d, 0, 0)["0"].props["title"], json!("New"));
}

#[test]
fn a_blocking_error_past_the_shown_twenty_still_blocks_a_pass() {
    let (mut d, k) = marker();
    let mut text = String::from("```ui\n<Card title=\"Many\">\n");
    for i in 0..21 {
        text.push_str(&format!(
            "  <Stat label=\"s{i}\" value={{{i}}} tone=\"plaid\"/>\n"
        ));
    }
    text.push_str("  <Table/>\n</Card>\n```");
    d.pass(0, 0, &k, &text, true, false);
    let m = meta(&d, 0, 0);
    assert!(
        m.errors
            .last()
            .is_some_and(|e| e.message.ends_with("more errors")),
        "{:?}",
        m.errors
    );
    assert_eq!(m.status, "streaming", "the Table needs columns: repair");
}

#[test]
fn a_huge_number_input_keeps_its_value() {
    let (mut d, _) = whole(0, &ui("<NumberField bind=\"n\" min={0}/>"));
    let r = d.input(&UiInput {
        entry: 0,
        ordinal: 0,
        key: key(&d),
        name: "n".into(),
        value: json!(1e20),
        client: "c".into(),
        n: 1.0,
    });
    assert!(r.refused.is_none(), "{r:?}");
    assert_eq!(values(&d)["n"].as_f64(), Some(1e20));
}
