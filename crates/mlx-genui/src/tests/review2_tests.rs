use std::time::{Duration, Instant};

use super::alloc::peak_during;
use super::*;
use crate::catalog::{ControlSpec, fix_value};
use crate::expr;
use crate::wire::{UiInput, UiStoredFence};

fn key(d: &Docs) -> String {
    meta(d, 0, 0).key.unwrap()
}

fn values(d: &Docs) -> Value {
    Value::Object(live(d, 0, 0).unwrap().values)
}

fn put(d: &mut Docs, name: &str, value: Value, n: f64) -> UiResult {
    let k = key(d);
    let r = d.input(&UiInput {
        entry: 0,
        ordinal: 0,
        key: k,
        name: name.into(),
        value,
        client: "c".into(),
        n,
    });
    assert!(r.refused.is_none(), "{r:?}");
    r
}

/// The ui-state file a host writes from engine records, read back as JSON text.
fn file_of(records: &[UiStoredFence]) -> Value {
    let mut fences = serde_json::Map::new();
    for r in records {
        fences.insert(r.key.clone(), serde_json::to_value(r).unwrap());
    }
    let text = serde_json::to_string(&json!({"v": 1, "fences": fences})).unwrap();
    serde_json::from_str(&text).unwrap()
}

#[test]
fn long_operator_chains_stay_within_the_test_stack() {
    let sum = vec!["n"; 2000].join("+");
    let members = format!("o{}", ".a".repeat(2000));
    let indexes = format!("arr{}", "[0]".repeat(1300));
    let ors = vec!["z"; 2000].join("||");
    let ands = vec!["t"; 2000].join("&&");
    for src in [&sum, &members, &indexes, &ors, &ands] {
        let err = expr::parse(src).expect_err("a chain this tall is over the limit");
        assert_eq!(err.code, expr::ErrCode::Limit, "{}", &src[..20]);
    }
    let ok = vec!["n"; 200].join("+");
    let e = expr::parse(&ok).unwrap();
    struct N;
    impl expr::Scope for N {
        fn get(&self, _: &str) -> Option<&Value> {
            static FOUR: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
            Some(FOUR.get_or_init(|| json!(4)))
        }
    }
    assert_eq!(expr::eval(&e, &N).0, json!(800));
    let body = format!("<State n={{4}}/>\n<Text>{{{sum}}}</Text>\n<Text>{{{ok}}}</Text>");
    let (_, n, m) = tree(&body);
    assert!(has_error(&m, "limit", "deep"), "{:?}", m.errors);
    assert_eq!(node(&n, "2").text.as_deref(), Some("800"));
}

fn took<R>(f: impl FnOnce() -> R) -> (R, Duration) {
    let t = Instant::now();
    let r = f();
    (r, t.elapsed())
}

#[test]
fn whitespace_reads_do_not_grow_a_text() {
    let w = " ".repeat(2000);
    let reads = "{w}".repeat(1500);
    for (name, body) in [
        (
            "leading",
            format!("<State w=\"{w}\"/>\n<Text>{reads}</Text>"),
        ),
        (
            "trailing",
            format!("<State w=\"{w}\"/>\n<Text>x{reads}</Text>"),
        ),
    ] {
        let s = ui(&body);
        let (((d, _), peak), spent) = took(|| peak_during(|| whole(0, &s)));
        assert!(spent < Duration::from_millis(300), "{name}: {spent:?}");
        assert!(peak < 1 << 20, "{name}: peak {peak} bytes");
        let text = nodes(&d, 0, 0)["1"].text.clone().unwrap_or_default();
        assert_eq!(text, if name == "leading" { "" } else { "x" }, "{name}");
    }
}

#[test]
fn an_unclosed_string_of_escaped_quotes_settles_in_linear_time() {
    for (name, head) in [("text", "{\""), ("attribute", "<A b={\"")] {
        let body = format!("{head}{}", "\\\"{".repeat(60 * 1024 / 3));
        let s = ui(&body);
        let ((d, _), spent) = took(|| whole(0, &s));
        assert!(spent < Duration::from_millis(500), "{name}: {spent:?}");
        assert!(has_error(&meta(&d, 0, 0), "syntax", ""), "{name}");
    }
}

#[test]
fn a_tiny_option_value_survives_the_round_trip() {
    let body = "<Select bind=\"v\" options={[1, 1e-30]}/>";
    let (mut d, n, _) = tree(body);
    let wire = serde_json::to_string(&node(&n, "0").props["options"][1]["value"]).unwrap();
    let k = key(&d);
    let input: UiInput = serde_json::from_str(&format!(
        "{{\"entry\":0,\"ordinal\":0,\"key\":\"{k}\",\"name\":\"v\",\"value\":{wire},\"client\":\"c\",\"n\":1}}"
    ))
    .unwrap();
    let r = d.input(&input);
    assert!(r.refused.is_none(), "{wire} comes back refused: {r:?}");
    let mut again = docs_with(file_of(&r.store));
    update(&mut again, text(0, &ui(body), true));
    assert_eq!(values(&again)["v"], values(&d)["v"], "a reload keeps 1e-30");
    assert_eq!(values(&again)["v"].as_f64(), Some(1e-30));
}

#[test]
fn a_reload_keeps_a_clamped_value_as_the_session_does() {
    let body =
        "<State cap={10} x={8}/>\n<Slider bind=\"cap\" max={20}/>\n<Slider bind=\"x\" max={cap}/>";
    let (mut session, _) = whole(0, &ui(body));
    let first = put(&mut session, "cap", json!(4), 1.0);
    assert_eq!(values(&session)["x"], json!(4));
    put(&mut session, "cap", json!(10), 2.0);
    assert_eq!(values(&session)["x"], json!(8), "the session gets x 8 back");

    let mut reload = docs_with(file_of(&first.store));
    update(&mut reload, text(0, &ui(body), true));
    assert_eq!(values(&reload), json!({"cap": 4, "x": 4}));
    put(&mut reload, "cap", json!(10), 1.0);
    assert_eq!(values(&reload)["x"], json!(8), "a reload gets x 8 back too");
}

#[test]
fn an_off_step_maximum_keeps_its_value_after_a_reload() {
    let body = "<Slider bind=\"x\" min={0} max={10} step={3}/>";
    let (mut d, _) = whole(0, &ui(body));
    let r = put(&mut d, "x", json!(12), 1.0);
    assert_eq!(values(&d)["x"], json!(10));
    let mut again = docs_with(file_of(&r.store));
    update(&mut again, text(0, &ui(body), true));
    assert_eq!(values(&again)["x"], json!(10));
}

#[test]
fn fixing_a_range_value_twice_changes_nothing() {
    let mins = [None, Some(0.0), Some(-5.0), Some(0.25), Some(1.0)];
    let maxs = [None, Some(10.0), Some(7.5), Some(100.0)];
    let steps = [1.0, 3.0, 0.1, 0.25, 2.5, 7.0];
    let mut checked = 0;
    for min in mins {
        for max in maxs {
            for step in steps {
                let spec = ControlSpec::Range {
                    min,
                    max,
                    step,
                    slider: false,
                };
                let mut x = -20.0;
                while x <= 120.0 {
                    let once = fix_value(&spec, &json!(x)).unwrap();
                    let twice = fix_value(&spec, &once).unwrap();
                    assert_eq!(once, twice, "{spec:?} x {x}");
                    checked += 1;
                    x += 0.37;
                }
            }
        }
    }
    assert!(checked > 10_000);
    let spec = ControlSpec::Range {
        min: Some(0.123_456_789_123),
        max: Some(1.0),
        step: 0.5,
        slider: false,
    };
    let once = fix_value(&spec, &json!(0.2)).unwrap();
    assert_eq!(fix_value(&spec, &once).unwrap(), once);
}

fn marker() -> (Docs, String) {
    let s = corpus().into_iter().find(|(n, _)| n == "marker").unwrap().1;
    let (d, _) = whole(0, &s);
    let k = key(&d);
    (d, k)
}

/// The marker answer reloaded with a stored failed pass of `text`.
fn reloaded_failed(k: &str, pass_text: &str) -> Docs {
    let stored = json!({"v": 1, "fences": {k: {
        "key": k,
        "pass": {"text": pass_text, "status": "failed", "rounds": 1, "model": "m", "at": 1},
        "at": 1
    }}});
    let mut d = docs_with(stored);
    let s = corpus().into_iter().find(|(n, _)| n == "marker").unwrap().1;
    update(&mut d, text(0, &s, true));
    d
}

#[test]
fn a_pass_that_times_out_between_flushes_draws_what_a_reload_draws() {
    let (mut d, k) = marker();
    let mut c = Client::from_snapshot(&d.snapshot());
    let partial =
        "```ui\n<Card title=\"Plan\">\n  <Stat label=\"Cost\" value={12}/>\n  <Text>Total {1 + ";
    c.apply(&d.pass(0, 0, &k, partial, false, false).ops);
    c.apply(&d.pass_failed(0, 0, &k).ops);
    assert_eq!(meta(&d, 0, 0).status, "failed");
    let reload = reloaded_failed(&k, partial);
    assert_eq!(snap_json(&d), snap_json(&reload));
    assert_eq!(c, Client::from_snapshot(&reload.snapshot()));
}

#[test]
fn a_pass_that_times_out_during_a_repair_draws_what_a_reload_draws() {
    let (mut d, k) = marker();
    let mut c = Client::from_snapshot(&d.snapshot());
    let bad = "```ui\n<Card title=\"Old\">\n  <Table/>\n</Card>\n```";
    c.apply(&d.pass(0, 0, &k, bad, true, false).ops);
    assert_eq!(meta(&d, 0, 0).status, "streaming");
    let partial = "```ui\n<Card title=\"New\">\n  <Text>half of the fix";
    c.apply(&d.pass(0, 0, &k, partial, false, false).ops);
    c.apply(&d.pass_failed(0, 0, &k).ops);
    let reload = reloaded_failed(&k, partial);
    assert_eq!(meta(&d, 0, 0).status, "failed");
    assert_eq!(snap_json(&d), snap_json(&reload));
    assert_eq!(c, Client::from_snapshot(&reload.snapshot()));
    assert_eq!(nodes(&d, 0, 0)["0"].props["title"], json!("New"));
}

#[test]
fn a_pass_answer_with_a_sentence_before_its_fence_reads_the_fence() {
    let (mut d, k) = marker();
    d.pass(
        0,
        0,
        &k,
        "Here is the view:\n\n```jsx\n<Card title=\"A\">\n  <Text>Hi</Text>\n</Card>\n```\nDone.",
        true,
        false,
    );
    let m = meta(&d, 0, 0);
    assert_eq!(m.status, "settled", "{:?}", m.errors);
    assert_eq!(m.roots, vec!["0".to_string()]);
    let n = nodes(&d, 0, 0);
    assert_eq!(node(&n, "0").tag, "Card");
    assert_eq!(n.len(), 2, "{:?}", n.keys().collect::<Vec<_>>());
}

#[test]
fn an_indented_ui_fence_is_a_code_block() {
    let same = "<Card title=\"The same first thirty-two units\">";
    let s = format!(
        "1. A list item\n\n   ```ui\n   {same}<Text>nested</Text></Card>\n   ```\n\n```ui\n{same}<Text>top</Text></Card>\n```\n\n  ```ui-request\n  {{intent: \"x\"}}\n  ```\n"
    );
    let (d, r) = whole(0, &s);
    assert!(r.asks.is_empty(), "an indented ui-request is no marker");
    let snap = d.snapshot();
    assert_eq!(snap.len(), 1);
    assert_eq!(snap[0].fences.len(), 1, "{snap:?}");
    let n = nodes(&d, 0, 0);
    assert_eq!(node(&n, "0/0").text.as_deref(), Some("top"));
    assert!(meta(&d, 0, 0).head.starts_with("<Card title=\"The same"));
    let (d, _) = whole(
        0,
        "```ui\n<Text>a</Text>\n   ```\n```ui\n<Text>b</Text>\n```\n",
    );
    assert_eq!(d.snapshot()[0].fences.len(), 2, "a closer may be indented");
}
