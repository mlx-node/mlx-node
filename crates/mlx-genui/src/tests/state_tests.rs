use super::*;
use crate::wire::{UiEvent, UiInput};

fn key(d: &Docs, e: u32, f: u32) -> String {
    meta(d, e, f).key.unwrap()
}

fn input(d: &Docs, name: &str, value: Value, n: f64) -> UiInput {
    UiInput {
        entry: 0,
        ordinal: 0,
        key: key(d, 0, 0),
        name: name.into(),
        value,
        client: "c1".into(),
        n,
    }
}

fn values(d: &Docs) -> Value {
    Value::Object(live(d, 0, 0).unwrap().values)
}

const CONTROLS: &str = "<State count={2}/>\n<Slider bind=\"count\" min={1} max={9} step={2}/>\n<NumberField bind=\"price\" min={0} max={100} step={0.5}/>\n<Toggle bind=\"on\"/>\n<Select bind=\"size\" options={[\"S\", \"M\", {label: \"L\", value: 3}]}/>\n<Input bind=\"name\"/>\n<Text>{count} {price} {on} {size} {name}</Text>";

#[test]
fn defaults_and_state_values() {
    let (d, n, _) = tree(CONTROLS);
    assert_eq!(
        values(&d),
        json!({"count": 3, "price": 0, "on": false, "size": "S", "name": ""}),
        "2 snaps to 3 (from 1, step 2)"
    );
    assert_eq!(
        node(&n, "6").text.as_deref(),
        Some("3 0 S"),
        "false and null draw nothing, as in JSX"
    );
}

#[test]
fn clamp_and_snap() {
    let (mut d, _, _) = tree(CONTROLS);
    let cases = [
        ("count", json!(100), json!(9)),
        ("count", json!(-4), json!(1)),
        ("count", json!(4), json!(5)),
        ("price", json!(12.3), json!(12.5)),
        ("price", json!(0.1), json!(0)),
        ("on", json!(true), json!(true)),
        ("size", json!(3), json!(3)),
        ("name", json!("é".repeat(600)), json!("é".repeat(500))),
    ];
    for (i, (name, value, want)) in cases.into_iter().enumerate() {
        let r = d.input(&input(&d, name, value, i as f64 + 1.0));
        assert!(r.refused.is_none(), "{name}: {r:?}");
        assert_eq!(values(&d)[name], want, "{name}");
    }
}

#[test]
fn wrong_inputs_are_refused() {
    let (mut d, _, _) = tree(CONTROLS);
    let bad = [
        ("on", json!(1)),
        ("size", json!("XL")),
        ("count", json!("7")),
        ("count", json!(null)),
        ("nobody", json!(1)),
        ("name", json!(5)),
    ];
    for (name, value) in bad {
        let r = d.input(&input(&d, name, value, 1.0));
        assert_eq!(r.refused.as_deref(), Some("bad-input"), "{name}");
        assert!(r.ops.is_empty());
    }
    let mut i = input(&d, "count", json!(3), 1.0);
    i.client = "x".repeat(65);
    assert_eq!(d.input(&i).refused.as_deref(), Some("bad-input"));
}

#[test]
fn stale_and_not_ready() {
    let (mut d, _, _) = tree(CONTROLS);
    let mut i = input(&d, "count", json!(3), 1.0);
    i.key = "0:0:0000000000000000".into();
    assert_eq!(d.input(&i).refused.as_deref(), Some("ui-stale"));
    i.ordinal = 5;
    assert_eq!(d.input(&i).refused.as_deref(), Some("ui-stale"));
    let mut d = docs();
    update(&mut d, text(0, &format!("```ui\n{CONTROLS}"), false));
    let i = UiInput {
        entry: 0,
        ordinal: 0,
        key: "0:0:x".into(),
        name: "count".into(),
        value: json!(3),
        client: "c".into(),
        n: 1.0,
    };
    assert_eq!(d.input(&i).refused.as_deref(), Some("ui-not-ready"));
    let i = UiInput { entry: 9, ..i };
    assert_eq!(d.input(&i).refused.as_deref(), Some("ui-stale"));
}

#[test]
fn only_nodes_that_read_the_name_change() {
    let (mut d, _, _) = tree(
        "<State a={1} b={1}/>\n<Text>a={a}</Text>\n<Text>b={b}</Text>\n<Slider bind=\"a\"/>\n<Slider bind=\"b\"/>",
    );
    let r = d.input(&input(&d, "a", json!(5), 1.0));
    let touched: Vec<String> = r
        .ops
        .iter()
        .filter_map(|op| match op {
            UiOp::Node { node, .. } => Some(node.id.clone()),
            UiOp::Text { id, .. } => Some(id.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(touched, vec!["1"]);
    assert!(
        matches!(r.ops.last(), Some(UiOp::Live { live, .. }) if live.values["a"] == 5 && live.echo.as_ref().unwrap()["c1"] == 1)
    );
    assert_eq!(r.store.len(), 1);
    assert_eq!(r.store[0].values.as_ref().unwrap()["a"], 5);
    assert_eq!(r.store[0].at, fixed_clock());
}

#[test]
fn echo_keeps_the_last_n_per_client() {
    let (mut d, _, _) = tree(CONTROLS);
    d.input(&input(&d, "count", json!(5), 4.0));
    let r = d.input(&input(&d, "count", json!(7), 3.0));
    assert!(
        r.ops.is_empty() && r.refused.is_none(),
        "an older n is ignored"
    );
    assert_eq!(values(&d)["count"], 5);
    for c in 0..10 {
        let mut i = input(&d, "count", json!(3), 1.0);
        i.client = format!("k{c}");
        d.input(&i);
    }
    let echo = live(&d, 0, 0).unwrap().echo.unwrap();
    assert_eq!(echo.len(), 8);
    assert!(echo.contains_key("k9") && !echo.contains_key("c1"));
}

#[test]
fn an_undeclared_name_is_null_with_an_error() {
    let (d, n, m) = tree("<Text>[{ghost}]</Text>");
    assert_eq!(node(&n, "0").text.as_deref(), Some("[]"));
    assert!(has_error(&m, "name", "name ghost"));
    assert!(live(&d, 0, 0).is_none());
}

#[test]
fn a_later_declaration_fixes_an_earlier_read() {
    let (_, n, m) = tree("<Text>{x}</Text>\n<State x={5}/>");
    assert_eq!(node(&n, "0").text.as_deref(), Some("5"));
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    let (_, n, _) = tree("<Text>{x}</Text>\n<Slider bind=\"x\" min={2}/>");
    assert_eq!(node(&n, "0").text.as_deref(), Some("2"));
}

#[test]
fn state_rules() {
    let (d, _, m) = tree("<State a={1}/>\n<State a={2} b={c}/>\n<State big={\"x\".repeat}/>");
    assert_eq!(values(&d)["a"], 1);
    assert!(has_error(&m, "state", "declared twice"));
    assert!(has_error(&m, "state", "must be a constant"));
    let big = format!(
        "[{}]",
        vec![format!("\"{}\"", "y".repeat(100)); 200].join(",")
    );
    let (d, _, m) = tree(&format!("<State big={{{big}}}/>"));
    assert!(has_error(&m, "limit", "16 KiB"));
    assert_eq!(values(&d)["big"], Value::Null);
    let tags: String = (0..3)
        .map(|t| {
            format!(
                "<State{}/>",
                (0..30)
                    .map(|i| format!(" n{t}_{i}={{{i}}}"))
                    .collect::<String>()
            )
        })
        .collect();
    let (d, _, m) = tree(&tags);
    assert!(has_error(&m, "limit", "64 state names"));
    assert_eq!(live(&d, 0, 0).unwrap().values.len(), 64);
}

#[test]
fn state_inside_any_tag_declares() {
    let (d, n, _) = tree(
        "<Table columns={[\"a\"]}><State x={4}/><Row cells={[\"r\"]}/></Table><Text>{x}</Text>",
    );
    assert_eq!(values(&d)["x"], 4);
    assert_eq!(node(&n, "1").text.as_deref(), Some("4"));
}

#[test]
fn when_hides_and_shows() {
    let (mut d, n, _) = tree(
        "<State on={false}/>\n<Toggle bind=\"on\"/>\n<Callout when={on} title=\"t\">x</Callout>",
    );
    assert!(node(&n, "2").hidden);
    let r = d.input(&input(&d, "on", json!(true), 1.0));
    assert!(
        r.ops
            .iter()
            .any(|op| matches!(op, UiOp::Node { node, .. } if node.id == "2" && !node.hidden))
    );
}

#[test]
fn the_budget_example_moves() {
    let s = corpus().into_iter().find(|(n, _)| n == "budget").unwrap().1;
    let (mut d, _) = whole(0, &s);
    let left = |d: &Docs| nodes(d, 0, 0)["1/0/0"].props["value"].clone();
    assert_eq!(left(&d), json!("$1,680.00"));
    let r = d.input(&input(&d, "rent", json!(3800), 1.0));
    assert!(r.refused.is_none());
    assert_eq!(left(&d), json!("-$620.00"));
    assert_eq!(nodes(&d, 0, 0)["1/0/0"].props["tone"], "danger");
    assert!(
        !nodes(&d, 0, 0)["1/4"].hidden,
        "the over-budget callout shows"
    );
}

fn send(d: &Docs, node: &str) -> UiEvent {
    UiEvent {
        entry: 0,
        ordinal: 0,
        key: key(d, 0, 0),
        node: node.into(),
        kind: "send".into(),
    }
}

#[test]
fn sent_marks_and_notes() {
    let s = corpus().into_iter().find(|(n, _)| n == "kyoto").unwrap().1;
    let (mut d, _) = whole(0, &s);
    let r = d.sent(&send(&d, "1/2"));
    assert!(!r.stale);
    assert_eq!(
        r.note.as_deref(),
        Some(
            "Portato ui event 1\nThe person pressed \"Find hotels\" in block 1 of your answer.\nThe values of that block now: {\"nights\": 3}"
        )
    );
    assert!(
        r.result.ops.iter().any(
            |op| matches!(op, UiOp::Live { live, .. } if live.sent == vec!["1/2".to_string()])
        )
    );
    assert_eq!(
        r.result.store[0].sent.as_ref().unwrap(),
        &vec!["1/2".to_string()]
    );
    let again = d.sent(&send(&d, "1/2"));
    assert!(!again.stale);
    assert!(
        again.result.ops.is_empty(),
        "a second send of the same node changes no mark"
    );
}

#[test]
fn a_choice_with_no_values_sends_no_note() {
    let s = corpus().into_iter().find(|(n, _)| n == "choice").unwrap().1;
    let (mut d, _) = whole(0, &s);
    let r = d.sent(&send(&d, "0/1"));
    assert!(!r.stale);
    assert_eq!(r.note, None);
    assert_eq!(live(&d, 0, 0).unwrap().sent, vec!["0/1"]);
}

#[test]
fn stale_sends() {
    let s = corpus().into_iter().find(|(n, _)| n == "kyoto").unwrap().1;
    let (mut d, _) = whole(0, &s);
    for node in ["1", "1/0", "9/9"] {
        assert!(
            d.sent(&send(&d, node)).stale,
            "{node} is no Button or Option"
        );
    }
    let mut ev = send(&d, "1/2");
    ev.key = "0:0:bad".into();
    assert!(d.sent(&ev).stale);
}

#[test]
fn fix_note_lists_the_errors() {
    let (mut d, _) = whole(0, &ui("<Card title=\"x\" =bad"));
    assert_eq!(meta(&d, 0, 0).status, "broken");
    let ev = UiEvent {
        entry: 0,
        ordinal: 0,
        key: key(&d, 0, 0),
        node: String::new(),
        kind: "fix".into(),
    };
    let r = d.sent(&ev);
    let note = r.note.unwrap();
    assert!(note.starts_with("Portato ui event 1\nBlock 1 of your answer did not draw. Its errors:\n- line 1, column 17, syntax: "), "{note}");
    assert!(note.ends_with(
        "Write that block again, fixed, as one new ```ui fence. Say nothing about the error."
    ));
    assert_eq!(
        d.errors(0, 0, &key(&d, 0, 0)).unwrap().len(),
        meta(&d, 0, 0).errors.len()
    );
    assert!(d.errors(0, 0, "nope").is_none());
}

#[test]
fn stored_values_apply_at_settle() {
    let s = corpus().into_iter().find(|(n, _)| n == "kyoto").unwrap().1;
    let (d0, _) = whole(0, &s);
    let k = key(&d0, 0, 0);
    let stored = json!({"v": 1, "fences": {
        k.clone(): {"key": k, "values": {"nights": 9, "other": 1}, "sent": ["1/2"], "at": 1},
        "0:0:0000000000000000": {"key": "0:0:0000000000000000", "values": {"nights": 2}, "at": 1},
        "bad": {"key": 5}
    }});
    let mut d = docs_with(stored);
    let mut ends = splits(&s);
    ends.push(s.len());
    let mut last_streaming_nights = None;
    let mut at = 0;
    for &end in &ends {
        let ch = if at == 0 {
            text(0, &s[..end], false)
        } else {
            append(0, &s[at..end], false)
        };
        update(&mut d, ch);
        at = end;
        if let Some(l) = live(&d, 0, 0)
            && meta(&d, 0, 0).status == "streaming"
        {
            last_streaming_nights = Some(l.values["nights"].clone());
        }
    }
    update(&mut d, append(0, "", true));
    assert_eq!(
        last_streaming_nights,
        Some(json!(3)),
        "stored values wait for settle"
    );
    assert_eq!(values(&d), json!({"nights": 9}));
    assert_eq!(live(&d, 0, 0).unwrap().sent, vec!["1/2"]);
    assert_eq!(
        nodes(&d, 0, 0)["1/2"].props["send"],
        "Find a Kyoto hotel for 9 nights."
    );
}

#[test]
fn stored_values_are_fixed_by_the_control() {
    let s = ui("<Slider bind=\"n\" min={0} max={10} step={5}/>");
    let (d0, _) = whole(0, &s);
    let k = key(&d0, 0, 0);
    let mut d =
        docs_with(json!({"v": 1, "fences": {k.clone(): {"key": k, "values": {"n": 99}, "at": 1}}}));
    update(&mut d, text(0, &s, true));
    assert_eq!(values(&d)["n"], 10);
    let mut d = docs_with(
        json!({"v": 1, "fences": {k.clone(): {"key": k, "values": {"n": "junk"}, "at": 1}}}),
    );
    update(&mut d, text(0, &s, true));
    assert_eq!(values(&d)["n"], 0);
}

#[test]
fn a_wrong_stored_shape_throws() {
    assert!(Docs::new(Some(json!({"v": 2, "fences": {}}))).is_err());
    assert!(Docs::new(Some(json!([]))).is_err());
    assert!(Docs::new(Some(json!({"v": 1, "fences": {}}))).is_ok());
}
