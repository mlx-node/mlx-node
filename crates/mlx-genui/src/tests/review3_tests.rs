use std::time::{Duration, Instant};

use super::alloc::peak_during;
use super::*;

fn key(d: &Docs) -> String {
    meta(d, 0, 0).key.unwrap()
}

fn took<R>(f: impl FnOnce() -> R) -> (R, Duration) {
    let t = Instant::now();
    let r = f();
    (r, t.elapsed())
}

#[test]
fn a_heading_of_unmatched_brackets_settles_in_linear_time() {
    let s = ui(&format!("<Heading>{}</Heading>", "[".repeat(16 * 1024)));
    let ((d, _), spent) = took(|| whole(0, &s));
    assert!(spent < Duration::from_millis(150), "settle took {spent:?}");
    let text = nodes(&d, 0, 0)["0"].text.clone().unwrap();
    assert_eq!(text, "[".repeat(16 * 1024), "unmatched brackets stay text");
    let ends: Vec<usize> = (1..s.len() / 256)
        .map(|i| i * 256)
        .chain([s.len()])
        .collect();
    let (_, spent) = took(|| stream(0, &s, &ends, true));
    assert!(spent < Duration::from_secs(2), "streaming took {spent:?}");
    let s = ui(&format!("<Text>{}</Text>", "![".repeat(8 * 1024)));
    let (_, spent) = took(|| whole(0, &s));
    assert!(
        spent < Duration::from_millis(150),
        "image marks took {spent:?}"
    );
}

#[test]
fn nested_link_labels_keep_a_small_heap() {
    let depth = 3000;
    let label = format!("{}x{}", "[".repeat(depth), "](u)".repeat(depth));
    let s = ui(&format!("<Heading>{label}</Heading>"));
    let ((d, _), peak) = peak_during(|| whole(0, &s));
    assert!(peak < 8 << 20, "peak {peak} bytes");
    let text = nodes(&d, 0, 0)["0"].text.clone().unwrap();
    assert!(text.contains('x'), "{}", &text[..40.min(text.len())]);
    let (_, n, _) =
        tree("<Heading>Read [the **guide**](https://x.test) and `code` ~~old~~</Heading>");
    assert_eq!(
        node(&n, "0").text.as_deref(),
        Some("Read the guide and code old"),
        "plain marks still go"
    );
}

#[test]
fn empty_rows_of_a_wide_table_stay_within_the_cell_budget() {
    let columns = vec!["\"c\""; 1000].join(",");
    let rows = "<Row cells={[]}/>\n".repeat(600);
    let body = format!("<Table columns={{[{columns}]}}>\n{rows}</Table>");
    let s = ui(&body);
    assert!(s.len() < 16 * 1024);
    let ((d, r), peak) = peak_during(|| whole(0, &s));
    let sent = serde_json::to_string(&r).unwrap().len();
    assert!(peak < 16 << 20, "peak {peak} bytes");
    assert!(sent < 400_000, "first update sent {sent} bytes");
    let m = meta(&d, 0, 0);
    assert!(has_error(&m, "limit", "cells"), "{:?}", m.errors);
    let n = nodes(&d, 0, 0);
    let drawn = n
        .values()
        .filter(|x| x.tag == "Row" && !x.hidden)
        .map(|x| x.props["cells"].as_array().unwrap().len())
        .collect::<Vec<_>>();
    assert_eq!(drawn, vec![1000; 10], "10 rows of 1,000 cells draw");
    let ends: Vec<usize> = (1..s.len() / 512)
        .map(|i| i * 512)
        .chain([s.len()])
        .collect();
    let (streamed, results) = stream(0, &s, &ends, true);
    assert_eq!(snap_json(&streamed), snap_json(&d), "streaming agrees");
    assert_eq!(replay(&results), Client::from_snapshot(&d.snapshot()));
    let mut replaced = docs();
    update(&mut replaced, text(0, &ui("<Text>first</Text>"), true));
    update(&mut replaced, text(0, &s, true));
    assert_eq!(
        snap_json(&replaced),
        snap_json(&d),
        "a whole-text replace agrees"
    );

    let (_, n, m) = tree(&format!(
        "<Table columns={{[\"a\", \"b\"]}}>\n{}</Table>",
        "<Row cells={[1]}/>\n".repeat(300)
    ));
    assert!(!has_error(&m, "limit", "cells"));
    assert_eq!(
        n.values().filter(|x| x.tag == "Row" && !x.hidden).count(),
        300
    );
}

fn marker() -> (Docs, String) {
    let s = corpus().into_iter().find(|(n, _)| n == "marker").unwrap().1;
    let (d, _) = whole(0, &s);
    let k = key(&d);
    (d, k)
}

fn marker_text() -> String {
    corpus().into_iter().find(|(n, _)| n == "marker").unwrap().1
}

fn reloaded(k: &str, pass_text: &str, status: &str) -> Docs {
    let stored = json!({"v": 1, "fences": {k: {
        "key": k,
        "pass": {"text": pass_text, "status": status, "rounds": 1, "model": "m", "at": 1},
        "at": 1
    }}});
    let mut d = docs_with(stored);
    update(&mut d, text(0, &marker_text(), true));
    d
}

#[test]
fn a_repair_without_state_clears_the_old_live_state() {
    let (mut d, k) = marker();
    let mut c = Client::from_snapshot(&d.snapshot());
    let first = "```ui\n<Card title=\"A\">\n  <State n={2}/>\n  <Slider bind=\"n\"/>\n  <Table/>\n</Card>\n```";
    c.apply(&d.pass(0, 0, &k, first, true, false).ops);
    assert!(live(&d, 0, 0).is_some(), "round 0 declares state");
    let fixed = "```ui\n<Card title=\"B\">\n  <Text>fixed</Text>\n</Card>\n```";
    c.apply(&d.pass(0, 0, &k, fixed, true, false).ops);
    c.check_reachable();
    assert_eq!(meta(&d, 0, 0).status, "settled");
    let cold = reloaded(&k, fixed, "settled");
    assert_eq!(snap_json(&d), snap_json(&cold), "the session snapshot");
    assert_eq!(
        c,
        Client::from_snapshot(&cold.snapshot()),
        "the ops a client got"
    );
}

#[test]
fn a_whole_text_without_state_clears_the_old_live_state() {
    let mut d = docs();
    let two = "A.\n\n```ui\n<State n={1}/>\n<Slider bind=\"n\"/>\n```\n\n```ui\n<Text>later</Text>\n```\n";
    let mut c = Client::default();
    c.apply(&update(&mut d, text(0, two, true)).ops);
    let none = "A.\n\n```ui\n<Text>no state</Text>\n```\n\n```ui\n<Text>later</Text>\n```\n";
    c.apply(&update(&mut d, text(0, none, true)).ops);
    c.check_reachable();
    let (cold, _) = whole(0, none);
    assert_eq!(snap_json(&d), snap_json(&cold), "a whole-text replace");
    assert_eq!(c, Client::from_snapshot(&cold.snapshot()));
}

#[test]
fn a_retried_pass_comes_back_after_the_marker_returns() {
    let (_, k) = marker();
    let stored = json!({"v": 1, "fences": {k.clone(): {
        "key": k,
        "pass": {"text": "<Card", "status": "failed", "rounds": 3, "model": "m", "at": 1},
        "at": 1
    }}});
    let mut d = docs_with(stored);
    update(&mut d, text(0, &marker_text(), true));
    assert_eq!(meta(&d, 0, 0).status, "failed");
    let good = "```ui\n<Card title=\"Good\">\n  <Text>now</Text>\n</Card>\n```";
    d.pass(0, 0, &k, good, true, false);
    assert_eq!(meta(&d, 0, 0).status, "settled");
    update(&mut d, text(0, "No view here.", true));
    update(&mut d, text(0, &marker_text(), true));
    let cold = reloaded(&k, good, "settled");
    assert_eq!(
        meta(&d, 0, 0).status,
        "settled",
        "the retry, not the old failure"
    );
    assert_eq!(snap_json(&d), snap_json(&cold));
}

#[test]
fn a_failed_pass_comes_back_after_the_marker_returns() {
    let (mut d, k) = marker();
    d.pass(0, 0, &k, "```ui\n<Card", false, false);
    d.pass_failed(0, 0, &k);
    update(&mut d, text(0, "No view here.", true));
    update(&mut d, text(0, &marker_text(), true));
    assert_eq!(
        snap_json(&d),
        snap_json(&reloaded(&k, "```ui\n<Card", "failed"))
    );
}
