use std::cell::Cell;
use std::sync::Once;

use super::hooks::PANIC_TEXT;
use super::*;
use crate::expr::{self, NoScope};
use crate::parse::Parser;
use crate::wire::{UiEvent, UiInput};

thread_local! {
    static PANICS: Cell<usize> = const { Cell::new(0) };
}

/// Count panics per thread, and keep test-made panics quiet.
fn count_panics() {
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        let old = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            PANICS.with(|p| p.set(p.get() + 1));
            let quiet = info
                .payload()
                .downcast_ref::<&str>()
                .is_some_and(|s| *s == "test panic");
            if !quiet {
                old(info);
            }
        }));
    });
}

fn panics() -> usize {
    PANICS.with(|p| p.get())
}

#[test]
fn a_panic_drops_the_entry_and_shows_broken_fences() {
    count_panics();
    let mut d = docs();
    let s = format!("{}{}", ui("<Text>a</Text>"), "```ui\n<Text>b");
    let first = update(&mut d, text(0, &s, false));
    let other = update(&mut d, text(1, &ui("<Text>ok</Text>"), true));
    let before = panics();
    let r = update(&mut d, append(0, PANIC_TEXT, false));
    assert_eq!(panics(), before + 1);
    assert_eq!(r.ops[0], UiOp::Drop { e: 0, from: 0 });
    let fences: Vec<&UiFenceMeta> = r
        .ops
        .iter()
        .filter_map(|op| match op {
            UiOp::Fence { meta, .. } => Some(meta),
            _ => None,
        })
        .collect();
    assert_eq!(fences.len(), 2);
    assert!(
        fences
            .iter()
            .all(|m| m.status == "broken" && m.roots.is_empty())
    );
    let client = replay(&[first, other, r]);
    assert_eq!(client, Client::from_snapshot(&d.snapshot()));
    let later = update(&mut d, append(0, "more", true));
    assert!(later.ops.is_empty(), "the entry is ignored until it is cut");
    assert_eq!(
        meta(&d, 1, 0).status,
        "settled",
        "other entries keep working"
    );
    d.cut(0);
    let fresh = update(&mut d, text(0, &ui("<Text>again</Text>"), true));
    assert!(!fresh.ops.is_empty());
}

const PIECES: &[&str] = &[
    "<",
    ">",
    "/",
    "/>",
    "</",
    "<>",
    "</>",
    "{",
    "}",
    "{/*",
    "*/}",
    "\"",
    "'",
    "=",
    " ",
    "  ",
    "\n",
    "\n\n",
    "\t",
    "\r\n",
    "&",
    ";",
    "&amp;",
    "&#",
    "&#x",
    "1",
    "42",
    "-3.5",
    "e9",
    "x",
    "nights",
    "Card",
    "Text",
    "Table",
    "Row",
    "Stack",
    "Stat",
    "State",
    "Slider",
    "Button",
    "Choice",
    "Option",
    "Tabs",
    "Tab",
    "Chart",
    "Diff",
    "KeyValue",
    "Item",
    "Steps",
    "Step",
    "Badge",
    "Callout",
    "Progress",
    "Toggle",
    "Select",
    "Input",
    "NumberField",
    "Segmented",
    "Flow",
    "Rings",
    "Ring",
    "Timeline",
    "Event",
    "Details",
    "Rating",
    "Check",
    "DateField",
    "TimeField",
    "Columns",
    "Heading",
    "title",
    "label",
    "value",
    "cells",
    "columns",
    "bind",
    "min",
    "max",
    "step",
    "send",
    "tone",
    "key",
    "when",
    "options",
    "kind",
    "labels",
    "series",
    "before",
    "after",
    "[",
    "]",
    ",",
    ":",
    "(",
    ")",
    "+",
    "-",
    "*",
    "%",
    "?",
    "&&",
    "||",
    "!",
    "==",
    "<=",
    "round(",
    "format(",
    "min(",
    "max(",
    "days(",
    "addDays(",
    "minutes(",
    "addMinutes(",
    "links",
    "trend",
    "[\"a\", \"b\", 3]",
    "\"radar\"",
    "\"date\"",
    "\"2027-01-05\"",
    "\"09:30\"",
    "\"currency\"",
    "\"USD\"",
    "...",
    "=>",
    "`",
    "```",
    "```ui\n",
    "```ui-request\n",
    "~~~",
    "~~~ui\n",
    "> ",
    "   ",
    "\u{202e}",
    "\u{200f}",
    "é",
    "😀",
    "我",
    "\\",
    "\\n",
    "\\u00e9",
    "\\ud83d",
    "true",
    "false",
    "null",
    "undefined",
    "<tool_call>",
    "{intent: \"a\"}",
];

fn soup(rng: &mut Rng) -> String {
    let mut s = String::new();
    if rng.below(4) != 0 {
        s.push_str(if rng.below(5) == 0 {
            "```ui-request\n"
        } else {
            "```ui\n"
        });
    }
    let n = 1 + rng.below(120);
    for _ in 0..n {
        if rng.below(12) == 0 {
            let c = char::from_u32(rng.below(0x11_0000) as u32).unwrap_or('\u{fffd}');
            s.push(c);
        } else {
            s.push_str(PIECES[rng.below(PIECES.len())]);
        }
    }
    s
}

#[test]
fn byte_soup_never_panics() {
    count_panics();
    let before = panics();
    let mut rng = Rng::new(0x5eed);
    let (mut drawn, mut fences) = (0usize, 0usize);
    for case in 0..10_000 {
        let s = soup(&mut rng);
        let mut d = docs();
        let ends = chunks(&s, &mut rng);
        let mut at = 0;
        for &end in &ends {
            let ch = if at == 0 {
                text(0, &s[..end], false)
            } else {
                append(0, &s[at..end], false)
            };
            d.update(&[ch]).unwrap();
            at = end;
        }
        d.update(&[append(0, "", true)]).unwrap();
        let snap = d.snapshot();
        fences += snap.iter().map(|e| e.fences.len()).sum::<usize>();
        drawn += snap
            .iter()
            .flat_map(|e| &e.fences)
            .map(|f| f.nodes.len())
            .sum::<usize>();
        if case % 5 == 0 {
            let (w, _) = whole(0, &s);
            assert_eq!(
                serde_json::to_value(&snap).unwrap(),
                snap_json(&w),
                "case {case}: {s:?} by {ends:?}"
            );
        }
        for entry in &snap {
            for fence in &entry.fences {
                let key = fence.meta.key.clone().unwrap_or_default();
                let name = ["nights", "x", "value"][rng.below(3)].to_string();
                let value = [json!(1), json!("a"), json!(true), json!(null), json!([1])]
                    [rng.below(5)]
                .clone();
                d.input(&UiInput {
                    entry: 0,
                    ordinal: fence.f,
                    key: key.clone(),
                    name,
                    value,
                    client: "c".into(),
                    n: case as f64,
                });
                if let Some(n) = fence.nodes.get(rng.below(fence.nodes.len().max(1))) {
                    let kind = if rng.below(4) == 0 { "fix" } else { "send" };
                    d.sent(&UiEvent {
                        entry: 0,
                        ordinal: fence.f,
                        key: key.clone(),
                        node: n.id.clone(),
                        kind: kind.into(),
                    });
                }
                if fence.meta.kind == "pass" {
                    let t = soup(&mut rng);
                    d.pass(0, fence.f, &key, &t, rng.below(2) == 0, false);
                    d.pass(0, fence.f, &key, &format!("{t}<Card>"), true, false);
                }
                d.errors(0, fence.f, &key);
            }
        }
        if case % 3 == 0 {
            let other = soup(&mut rng);
            d.update(&[text(0, &other, rng.below(2) == 0)]).unwrap();
        }
        d.snapshot();
        let mut p = Parser::default();
        p.feed(&s, true);
        if let Ok(e) = expr::parse(&s) {
            expr::eval(&e, &NoScope);
        }
    }
    assert_eq!(panics(), before, "the engine panicked on soup");
    assert!(
        fences > 5_000 && drawn > 8_000,
        "the soup reaches the engine: {fences} fences, {drawn} nodes"
    );
}
