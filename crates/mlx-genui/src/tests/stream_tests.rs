use super::*;
use crate::lex::{self, Lexed, Tok};
use crate::parse::Parser;
use crate::scan::{FenceKind, Scan};

fn whole_snapshot(s: &str) -> Value {
    let (d, _) = whole(1, s);
    snap_json(&d)
}

fn check_stream(name: &str, s: &str, ends: &[usize], done_with_last: bool, want: &Value) {
    let (d, results) = stream(1, s, ends, done_with_last);
    let got = snap_json(&d);
    assert_eq!(&got, want, "{name}: streamed by {ends:?}");
    let client = replay(&results);
    assert_eq!(
        client,
        Client::from_snapshot(&d.snapshot()),
        "{name}: replayed ops differ from the snapshot"
    );
}

#[test]
fn every_split_point_gives_the_same_tree() {
    for (name, s) in corpus() {
        let want = whole_snapshot(&s);
        for k in splits(&s) {
            check_stream(&name, &s, &[k, s.len()], k % 2 == 0, &want);
        }
    }
}

#[test]
fn random_chunks_give_the_same_tree() {
    let mut rng = Rng::new(7);
    for (name, s) in corpus() {
        let want = whole_snapshot(&s);
        for round in 0..40 {
            let ends = chunks(&s, &mut rng);
            check_stream(&name, &s, &ends, round % 2 == 0, &want);
        }
    }
}

#[test]
fn byte_by_byte_gives_the_same_tree() {
    for (name, s) in corpus() {
        let want = whole_snapshot(&s);
        let mut ends: Vec<usize> = splits(&s);
        ends.push(s.len());
        check_stream(&name, &s, &ends, false, &want);
    }
}

#[test]
fn whole_text_each_flush_gives_the_same_tree() {
    for (name, s) in corpus() {
        let want = whole_snapshot(&s);
        let mut d = docs();
        let mut results = Vec::new();
        let mut rng = Rng::new(11);
        for end in chunks(&s, &mut rng) {
            results.push(update(&mut d, text(1, &s[..end], false)));
        }
        results.push(update(&mut d, text(1, &s, true)));
        assert_eq!(snap_json(&d), want, "{name}");
        assert_eq!(
            replay(&results),
            Client::from_snapshot(&d.snapshot()),
            "{name}"
        );
    }
}

/// The start tag of every node the parser holds is complete in the bytes it has read.
#[test]
fn no_node_before_its_closing_angle() {
    for (name, s) in corpus() {
        let mut sc = Scan::new();
        sc.push(&s);
        sc.finish();
        for span in sc.fences.iter().filter(|f| f.kind == FenceKind::Inline) {
            let body = &span.body;
            let mut p = Parser::default();
            for end in splits(body).into_iter().chain([body.len()]) {
                p.feed(&body[..end], false);
                for n in p.nodes.iter().filter(|n| !n.implicit) {
                    let at = n.at as usize;
                    match lex::next(body, at, true, &mut lex::Closes::default()) {
                        Lexed::Tok(Tok::Start(_), next) => {
                            assert!(
                                next <= end,
                                "{name}: node at {at} drew at {end}, its tag ends at {next}"
                            )
                        }
                        _ => panic!("{name}: node at {at} is not at a start tag"),
                    }
                }
            }
        }
    }
}

fn text_of(d: &Docs, id: &str) -> Option<String> {
    nodes(d, 0, 0).get(id).and_then(|n| n.text.clone())
}

#[test]
fn held_back_text() {
    let mut d = docs();
    update(&mut d, text(0, "```ui\n<Text>a &am", false));
    assert_eq!(text_of(&d, "0").as_deref(), Some("a"));
    update(&mut d, append(0, "p; b {1 + ", false));
    assert_eq!(text_of(&d, "0").as_deref(), Some("a & b"));
    update(&mut d, append(0, "1} <", false));
    assert_eq!(text_of(&d, "0").as_deref(), Some("a & b 2"));
    update(&mut d, append(0, " x and   ", false));
    assert_eq!(
        text_of(&d, "0").as_deref(),
        Some("a & b 2 < x and"),
        "a < that is no tag shows, trailing spaces wait"
    );
    update(&mut d, append(0, "c</Text>", false));
    assert_eq!(text_of(&d, "0").as_deref(), Some("a & b 2 < x and c"));
}

#[test]
fn a_start_tag_waits_for_its_end() {
    let mut d = docs();
    let r = update(&mut d, text(0, "```ui\n<Card title=\"Hi", false));
    assert!(
        r.ops.iter().all(|op| !matches!(op, UiOp::Node { .. })),
        "{r:?}"
    );
    let r = update(&mut d, append(0, "\" tone=\"info\"", false));
    assert!(r.ops.iter().all(|op| !matches!(op, UiOp::Node { .. })));
    let r = update(&mut d, append(0, ">", false));
    assert!(
        r.ops
            .iter()
            .any(|op| matches!(op, UiOp::Node { node, .. } if node.tag == "Card"))
    );
}

#[test]
fn text_grows_by_text_ops() {
    let mut d = docs();
    update(
        &mut d,
        text(
            0,
            "```ui\n<Text>Hello, this text is longer than the head",
            false,
        ),
    );
    let r = update(&mut d, append(0, " world", false));
    assert_eq!(
        r.ops,
        vec![UiOp::Text {
            e: 0,
            f: 0,
            id: "0".into(),
            append: " world".into()
        }],
        "only one text op"
    );
}

#[test]
fn kids_grow_by_kids_ops() {
    let mut d = docs();
    update(
        &mut d,
        text(
            0,
            "```ui\n<Table columns={[\"A\"]}>\n<Row cells={[\"x\"]}/>\n",
            false,
        ),
    );
    let r = update(&mut d, append(0, "<Row cells={[\"y\"]}/>\n", false));
    let kinds: Vec<&str> = r
        .ops
        .iter()
        .map(|op| match op {
            UiOp::Node { .. } => "node",
            UiOp::Kids { .. } => "kids",
            UiOp::Fence { .. } => "fence",
            _ => "other",
        })
        .collect();
    assert_eq!(kinds, vec!["node", "kids"], "{:?}", r.ops);
}

#[test]
fn op_order_puts_parents_first() {
    let s = ui("<Card><Stack><Text>a</Text></Stack></Card>");
    let (_, r) = whole(0, &s);
    let ids: Vec<&str> = r
        .ops
        .iter()
        .filter_map(|op| match op {
            UiOp::Node { node, .. } => Some(node.id.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(ids, vec!["0", "0/0", "0/0/0"]);
    assert!(
        matches!(r.ops[0], UiOp::Fence { .. }),
        "a new fence's meta comes first"
    );
}

#[test]
fn several_entries_in_one_call() {
    let mut d = docs();
    let r = d
        .update(&[
            text(1, &ui("<Text>a</Text>"), true),
            text(3, "```ui\n<Text>b</Text>", false),
        ])
        .unwrap();
    let mut c = Client::default();
    c.apply(&r.ops);
    assert_eq!(c.entries.len(), 2);
    assert_eq!(meta(&d, 1, 0).status, "settled");
    assert_eq!(meta(&d, 3, 0).status, "streaming");
}

#[test]
fn entries_without_fences_send_nothing() {
    let mut d = docs();
    let r = update(&mut d, text(0, "Just text.\n```js\nx\n```\n", true));
    assert!(r.ops.is_empty());
    assert!(d.snapshot().is_empty());
}

#[test]
fn append_to_an_unknown_entry_is_a_wrong_call() {
    let mut d = docs();
    assert!(d.update(&[append(4, "x", false)]).is_err());
}

#[test]
fn cut_drops_entries() {
    let mut d = docs();
    d.update(&[
        text(1, &ui("<Text>a</Text>"), true),
        text(3, &ui("<Text>b</Text>"), true),
    ])
    .unwrap();
    let r = d.cut(2);
    assert_eq!(r.ops, vec![UiOp::Cut { from: 2 }]);
    let snap = d.snapshot();
    assert_eq!(snap.len(), 1);
    assert_eq!(snap[0].e, 1);
    assert!(
        d.update(&[append(3, "x", false)]).is_err(),
        "a cut entry is unknown"
    );
}
