//! The fixture traces of 11.5: real engine calls and their results, for the host script and the phone. Each step
//! is one `UiDocs` call (`call` + `args`, as the addon takes them) and what it returned. `MLX_GENUI_BLESS=1` writes
//! them; without it the test checks the committed files.

use super::*;
use crate::value::normalize;
use crate::wire::{UiEvent, UiInput};

struct Trace {
    d: Docs,
    steps: Vec<Value>,
}

impl Trace {
    fn new() -> Self {
        Trace {
            d: docs(),
            steps: Vec::new(),
        }
    }

    fn update(&mut self, ch: UiTextChange) -> UiResult {
        let r = self.d.update(std::slice::from_ref(&ch)).unwrap();
        self.steps
            .push(json!({"call": "update", "args": [[ch]], "result": r}));
        r
    }

    /// Stream `text` in chunks of `n` characters, as the harness does, then settle.
    fn stream(&mut self, entry: u32, text: &str, n: usize) -> Vec<UiResult> {
        let mut out = Vec::new();
        let ends: Vec<usize> = text
            .char_indices()
            .map(|(i, _)| i)
            .skip(n)
            .step_by(n)
            .chain([text.len()])
            .collect();
        let mut at = 0;
        for end in ends {
            let ch = if at == 0 {
                UiTextChange {
                    entry,
                    append: None,
                    text: Some(text[..end].into()),
                    done: false,
                }
            } else {
                UiTextChange {
                    entry,
                    append: Some(text[at..end].into()),
                    text: None,
                    done: false,
                }
            };
            out.push(self.update(ch));
            at = end;
        }
        out.push(self.update(UiTextChange {
            entry,
            append: None,
            text: None,
            done: true,
        }));
        out
    }

    /// The whole text of an entry again, as the host sends it when a text no longer starts with the old one.
    fn replace(&mut self, entry: u32, text: &str) -> UiResult {
        self.update(UiTextChange {
            entry,
            append: None,
            text: Some(text.into()),
            done: true,
        })
    }

    fn cut(&mut self, from: u32) {
        let r = self.d.cut(from);
        self.steps
            .push(json!({"call": "cut", "args": [from], "result": r}));
    }

    fn input(&mut self, i: UiInput) -> UiResult {
        let r = self.d.input(&i);
        self.steps
            .push(json!({"call": "input", "args": [i], "result": r}));
        r
    }

    fn sent(&mut self, ev: UiEvent) {
        let r = self.d.sent(&ev);
        self.steps
            .push(json!({"call": "sent", "args": [ev], "result": r}));
    }

    fn pass(&mut self, entry: u32, ordinal: u32, key: &str, text: &str, n: usize) {
        let ends: Vec<usize> = text
            .char_indices()
            .map(|(i, _)| i)
            .skip(n)
            .step_by(n)
            .chain([text.len()])
            .collect();
        let last = ends.len() - 1;
        for (i, end) in ends.into_iter().enumerate() {
            let done = i == last;
            let r = self.d.pass(entry, ordinal, key, &text[..end], done, false);
            self.steps.push(json!({"call": "pass", "args": [entry, ordinal, key, &text[..end], done], "result": r}));
        }
    }

    fn key(&self, e: u32, f: u32) -> String {
        meta(&self.d, e, f).key.unwrap()
    }

    fn finish(self, name: &str, entry: u32, about: &str) -> String {
        let doc = json!({
            "v": 1,
            "name": name,
            "about": about,
            "entry": entry,
            "steps": self.steps,
            "snapshot": self.d.snapshot(),
        });
        let mut s = serde_json::to_string_pretty(&normalize(doc)).unwrap();
        s.push('\n');
        s
    }
}

fn answer(name: &str) -> String {
    corpus().into_iter().find(|(n, _)| n == name).unwrap().1
}

fn tokyo() -> String {
    let mut t = Trace::new();
    t.stream(1, &answer("tokyo"), 9);
    let key = t.key(1, 0);
    for (n, v) in [(1.0, 4), (2.0, 5)] {
        t.input(UiInput {
            entry: 1,
            ordinal: 0,
            key: key.clone(),
            name: "nights".into(),
            value: json!(v),
            client: "page-a".into(),
            n,
        });
    }
    t.sent(UiEvent {
        entry: 1,
        ordinal: 0,
        key,
        node: "1/4".into(),
        kind: "send".into(),
    });
    t.finish(
        "tokyo",
        1,
        "The 5.6 example streamed in 9-character chunks, two Slider inputs, then the Button",
    )
}

fn genui() -> String {
    let mut t = Trace::new();
    let r = t.stream(1, &answer("genui"), 9);
    let ask = r.iter().flat_map(|r| r.asks.clone()).next().unwrap();
    let pass = "```ui\n<Card title=\"Hotels\">\n  <Table columns={[\"Hotel\", {label: \"Price\", unit: \"$\"}, {label: \"Distance\", unit: \"km\"}]}>\n    <Row cells={[\"Sora\", 120, 0.4]}/>\n    <Row cells={[\"Mori\", 95, 1.8]}/>\n  </Table>\n  <Choice prompt=\"Which one?\">\n    <Option send=\"Book Sora.\">Sora</Option>\n    <Option send=\"Book Mori.\">Mori</Option>\n  </Choice>\n</Card>\n```";
    t.pass(ask.entry, ask.ordinal, &ask.key, pass, 9);
    let key = t.key(1, 1);
    t.sent(UiEvent {
        entry: 1,
        ordinal: 1,
        key,
        node: "0/0".into(),
        kind: "send".into(),
    });
    t.finish(
        "genui",
        1,
        "Two inline fences and a ui-request marker, then the UI pass streamed and a sent Option",
    )
}

fn broken() -> String {
    let mut t = Trace::new();
    t.stream(1, "The view below went wrong.\n\n```ui\n<Card title=\"Plan\"\n  <Stat label=\"Cost\" value={12}/>\n</Card>\n```\n", 9);
    let key = t.key(1, 0);
    t.sent(UiEvent {
        entry: 1,
        ordinal: 0,
        key,
        node: String::new(),
        kind: "fix".into(),
    });
    t.stream(3, &answer("broken"), 9);
    t.finish("broken", 1, "A fence that draws nothing (status broken) with its Fix note, then an answer full of degraded parts")
}

fn budget() -> String {
    let mut t = Trace::new();
    t.stream(1, &answer("budget"), 9);
    let key = t.key(1, 0);
    for (n, (name, v)) in [
        ("rent", json!(2600)),
        ("save", json!(30)),
        ("food", json!(900)),
    ]
    .into_iter()
    .enumerate()
    {
        t.input(UiInput {
            entry: 1,
            ordinal: 0,
            key: key.clone(),
            name: name.into(),
            value: v,
            client: "phone-1".into(),
            n: n as f64 + 1.0,
        });
    }
    t.finish(
        "budget",
        1,
        "State, bound inputs and a when-hidden Callout that shows once the budget goes over",
    )
}

fn widgets() -> String {
    let mut t = Trace::new();
    t.stream(1, &answer("widgets"), 9);
    t.stream(3, &answer("setup"), 9);
    t.stream(5, &answer("cameras"), 9);
    t.finish(
        "widgets",
        1,
        "Every display tag and control of the catalog across three answers",
    )
}

fn parts() -> String {
    let mut t = Trace::new();
    t.stream(1, &answer("parts"), 9);
    let key = t.key(1, 2);
    for (n, (name, v)) in [
        ("end", json!("2027-05-08")),
        ("arrive", json!("16:30")),
        ("adapter", json!(true)),
        ("stars", json!(4)),
    ]
    .into_iter()
    .enumerate()
    {
        t.input(UiInput {
            entry: 1,
            ordinal: 2,
            key: key.clone(),
            name: name.into(),
            value: v,
            client: "page-a".into(),
            n: n as f64 + 1.0,
        });
    }
    t.finish(
        "parts",
        1,
        "Timeline, Flow, Rings, Rating, Details, Check, DateField, TimeField, a Stat trend and the share, radar and funnel charts, then four inputs",
    )
}

fn travel() -> String {
    let mut t = Trace::new();
    t.stream(1, &answer("code-steps"), 9);
    t.stream(3, &answer("travel"), 9);
    let key = t.key(3, 0);
    t.input(UiInput {
        entry: 3,
        ordinal: 0,
        key,
        name: "umbrella".into(),
        value: json!(true),
        client: "page-a".into(),
        n: 1.0,
    });
    t.finish(
        "travel",
        1,
        "CodeSteps, then Cover, Route, Event with parts, Ticket, Forecast, MapLink and Tab days, then a Check that hides a stop",
    )
}

fn edits() -> String {
    let card = |cost: bool| {
        format!(
            "```ui\n<Card title=\"Trip\">\n  <Stat label=\"Days\" value={{5}}/>\n{}  <Text>The numbers so far.</Text>\n</Card>\n```\n",
            if cost {
                "  <Stat label=\"Cost\" value={1200} unit=\"$\"/>\n"
            } else {
                ""
            }
        )
    };
    let weather = "```ui\n<Callout tone=\"info\" title=\"Weather\">Dry all week.</Callout>\n```\n";
    let first = format!("Two views for the trip.\n\n{}\n{weather}", card(true));
    let mut t = Trace::new();
    t.stream(1, &first, 9);
    t.replace(
        1,
        &format!("Two views for the trip.\n\n{}\n{weather}", card(false)),
    );
    t.replace(1, &format!("One view for the trip.\n\n{}", card(false)));
    t.stream(
        3,
        "A packing list.\n\n```ui\n<List>\n  <Item label=\"Boots\">1 pair</Item>\n</List>\n```\n",
        9,
    );
    t.cut(2);
    t.stream(
        3,
        "Pack light.\n\n```ui\n<Badge tone=\"success\">Carry-on only</Badge>\n```\n",
        9,
    );
    t.finish(
        "edits",
        1,
        "Whole-text replaces that remove a node (del) and a fence (drop), then a rewind (cut) and a new answer",
    )
}

type Make = fn() -> String;

const FIXTURES: &[(&str, Make)] = &[
    ("tokyo", tokyo),
    ("genui", genui),
    ("broken", broken),
    ("budget", budget),
    ("widgets", widgets),
    ("parts", parts),
    ("travel", travel),
    ("edits", edits),
];

#[test]
fn fixtures_match_the_engine() {
    let bless = std::env::var("MLX_GENUI_BLESS").is_ok_and(|v| v == "1");
    let dir = crate_dir().join("fixtures");
    for (name, make) in FIXTURES {
        let got = make();
        let path = dir.join(format!("ui-{name}.json"));
        if bless {
            std::fs::write(&path, &got).unwrap();
            continue;
        }
        let want = std::fs::read_to_string(&path).unwrap_or_default();
        assert!(
            want == got,
            "{} differs from the engine; run with MLX_GENUI_BLESS=1 and review the diff",
            path.display()
        );
    }
}

#[test]
fn fixture_steps_replay_to_their_snapshot() {
    for (name, make) in FIXTURES {
        let doc: Value = serde_json::from_str(&make()).unwrap();
        let mut c = Client::default();
        for step in doc["steps"].as_array().unwrap() {
            let result = if step["call"] == "sent" {
                &step["result"]["result"]
            } else {
                &step["result"]
            };
            let ops: Vec<UiOp> = serde_json::from_value(result["ops"].clone()).unwrap();
            c.apply(&ops);
            c.check_reachable();
        }
        let snap: Vec<UiEntry> = serde_json::from_value(doc["snapshot"].clone()).unwrap();
        assert_eq!(c, Client::from_snapshot(&snap), "{name}");
    }
}

#[test]
fn the_edits_fixture_holds_del_drop_and_cut() {
    let doc: Value = serde_json::from_str(&edits()).unwrap();
    let mut seen = std::collections::BTreeSet::new();
    for step in doc["steps"].as_array().unwrap() {
        for op in step["result"]["ops"].as_array().into_iter().flatten() {
            seen.insert(op["op"].as_str().unwrap().to_string());
        }
    }
    for op in ["del", "drop", "cut"] {
        assert!(seen.contains(op), "no {op} op in {seen:?}");
    }
}
