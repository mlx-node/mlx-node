use serde_json::Map;

use super::*;
use crate::wire::{UiEvent, UiInput, UiStoredFence, UiStoredFile};

/// The host side of 12.2 as the spec writes it: records by key, merged field by field; an engine record never
/// clears the pass result the pass runner wrote.
#[derive(Default)]
struct Store {
    fences: Map<String, Value>,
}

impl Store {
    fn write(&mut self, records: &[UiStoredFence]) {
        for rec in records {
            let new = serde_json::to_value(rec).unwrap();
            let slot = self
                .fences
                .entry(rec.key.clone())
                .or_insert_with(|| json!({}));
            let obj = slot.as_object_mut().unwrap();
            for (k, v) in new.as_object().unwrap() {
                obj.insert(k.clone(), v.clone());
            }
        }
    }

    fn file(&self) -> String {
        serde_json::to_string(&UiStoredFile {
            v: 1,
            fences: self.fences.clone(),
        })
        .unwrap()
    }
}

fn answer(name: &str) -> String {
    corpus().into_iter().find(|(n, _)| n == name).unwrap().1
}

fn strip_echo(mut v: Value) -> Value {
    for entry in v.as_array_mut().unwrap() {
        for fence in entry["fences"].as_array_mut().unwrap() {
            if let Some(live) = fence.get_mut("live").and_then(Value::as_object_mut) {
                live.remove("echo");
            }
        }
    }
    v
}

#[test]
fn values_sent_marks_and_passes_survive_a_reload() {
    let texts = [
        (1u32, answer("budget")),
        (3, answer("genui")),
        (5, answer("kyoto")),
    ];
    let mut store = Store::default();
    let mut d = docs();
    let mut asks = Vec::new();
    for (e, t) in &texts {
        let mut rng = Rng::new(u64::from(*e));
        let mut at = 0;
        for end in chunks(t, &mut rng) {
            let ch = if at == 0 {
                text(*e, &t[..end], false)
            } else {
                append(*e, &t[at..end], false)
            };
            let r = update(&mut d, ch);
            store.write(&r.store);
            asks.extend(r.asks);
            at = end;
        }
        let r = update(&mut d, append(*e, "", true));
        store.write(&r.store);
        asks.extend(r.asks);
    }
    assert!(store.fences.is_empty(), "settle alone writes nothing");
    let key = |d: &Docs, e: u32, f: u32| meta(d, e, f).key.unwrap();

    for (name, value, n) in [
        ("rent", json!(2000), 1.0),
        ("save", json!(25), 2.0),
        ("food", json!(333), 3.0),
    ] {
        let r = d.input(&UiInput {
            entry: 1,
            ordinal: 0,
            key: key(&d, 1, 0),
            name: name.into(),
            value,
            client: "page".into(),
            n,
        });
        assert!(r.refused.is_none());
        store.write(&r.store);
    }
    let r = d.input(&UiInput {
        entry: 5,
        ordinal: 0,
        key: key(&d, 5, 0),
        name: "nights".into(),
        value: json!(6),
        client: "phone".into(),
        n: 1.0,
    });
    store.write(&r.store);
    let s = d.sent(&UiEvent {
        entry: 5,
        ordinal: 0,
        key: key(&d, 5, 0),
        node: "1/2".into(),
        kind: "send".into(),
    });
    store.write(&s.result.store);
    let s = d.sent(&UiEvent {
        entry: 3,
        ordinal: 1,
        key: key(&d, 3, 1),
        node: "0/1".into(),
        kind: "send".into(),
    });
    assert!(!s.stale);
    store.write(&s.result.store);

    assert_eq!(asks.len(), 1);
    let ask = &asks[0];
    let pass_text = "```ui\n<Card title=\"Hotels\">\n  <State max={150}/>\n  <Slider bind=\"max\" min={50} max={200} step={10}/>\n  <Table columns={[\"Hotel\", \"Price\", \"km\"]}>\n    <Row cells={[\"Sora\", 120, 0.4]}/>\n    <Row cells={[\"Mori\", 95, 1.8]}/>\n  </Table>\n  <Text>Up to {format(max, \"currency\", \"USD\")} a night.</Text>\n</Card>\n```";
    let mut at = 0;
    let mut rng = Rng::new(9);
    for end in chunks(pass_text, &mut rng) {
        d.pass(
            ask.entry,
            ask.ordinal,
            &ask.key,
            &pass_text[..end],
            false,
            false,
        );
        at = end;
    }
    assert_eq!(at, pass_text.len());
    d.pass(ask.entry, ask.ordinal, &ask.key, pass_text, true, false);
    assert_eq!(meta(&d, 3, 2).status, "settled");
    store.write(&[UiStoredFence {
        key: ask.key.clone(),
        values: None,
        sent: None,
        pass: Some(crate::wire::UiStoredPass {
            text: pass_text.into(),
            status: "settled".into(),
            rounds: 0.0,
            model: "qwen".into(),
            at: fixed_clock(),
        }),
        at: fixed_clock(),
    }]);
    let r = d.input(&UiInput {
        entry: 3,
        ordinal: 2,
        key: ask.key.clone(),
        name: "max".into(),
        value: json!(87),
        client: "page".into(),
        n: 9.0,
    });
    assert!(r.refused.is_none(), "{r:?}");
    store.write(&r.store);
    assert!(
        store.fences[&ask.key].get("pass").is_some(),
        "an engine record never clears the pass"
    );

    let file: Value = serde_json::from_str(&store.file()).unwrap();
    let mut reloaded = docs_with(file);
    let mut all = Vec::new();
    for (e, t) in &texts {
        let r = update(&mut reloaded, text(*e, t, true));
        assert!(r.asks.is_empty(), "the stored pass draws, no new ask");
        all.push(r);
    }
    assert_eq!(strip_echo(snap_json(&reloaded)), strip_echo(snap_json(&d)));
    assert_eq!(replay(&all), Client::from_snapshot(&reloaded.snapshot()));
    assert_eq!(live(&reloaded, 1, 0).unwrap().values["rent"], 2000);
    assert_eq!(
        live(&reloaded, 1, 0).unwrap().values["food"],
        325,
        "333 snapped to the step of 25"
    );
    assert_eq!(live(&reloaded, 5, 0).unwrap().sent, vec!["1/2"]);
    assert_eq!(live(&reloaded, 3, 1).unwrap().sent, vec!["0/1"]);
    assert_eq!(live(&reloaded, 3, 2).unwrap().values["max"], 90);
    assert_eq!(
        nodes(&reloaded, 3, 2)["0/3"].text.as_deref(),
        Some("Up to $90.00 a night.")
    );
}

#[test]
fn a_new_answer_at_the_same_index_starts_clean() {
    let t = answer("kyoto");
    let mut store = Store::default();
    let mut d = docs();
    update(&mut d, text(0, &t, true));
    let k = meta(&d, 0, 0).key.unwrap();
    let r = d.input(&UiInput {
        entry: 0,
        ordinal: 0,
        key: k,
        name: "nights".into(),
        value: json!(10),
        client: "c".into(),
        n: 1.0,
    });
    store.write(&r.store);
    let mut reloaded = docs_with(serde_json::from_str(&store.file()).unwrap());
    update(
        &mut reloaded,
        text(0, &t.replace("Kyoto hotel", "Osaka hotel"), true),
    );
    assert_eq!(
        live(&reloaded, 0, 0).unwrap().values["nights"],
        3,
        "the hash makes a stale record miss"
    );
}

#[test]
fn cut_forgets_stored_records_at_and_after() {
    let t = answer("kyoto");
    let mut d = docs();
    update(&mut d, text(4, &t, true));
    let k = meta(&d, 4, 0).key.unwrap();
    let file = json!({"v": 1, "fences": {k.clone(): {"key": k, "values": {"nights": 8}, "at": 1}}});
    let mut d = docs_with(file);
    d.cut(4);
    update(&mut d, text(4, &t, true));
    assert_eq!(live(&d, 4, 0).unwrap().values["nights"], 3);
}
