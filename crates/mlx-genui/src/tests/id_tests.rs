use super::*;

fn ids(d: &Docs, e: u32, f: u32) -> Vec<String> {
    let mut v: Vec<String> = nodes(d, e, f).into_keys().collect();
    v.sort();
    v
}

const BODY: &str = "<Card title=\"A card with a long title\">\n  <Text>One</Text>\n  <Stat label=\"High\" value={14}/>\n  <Text>Two</Text>\n</Card>";

#[test]
fn same_text_same_ids() {
    for (_, s) in corpus() {
        let (a, _) = whole(2, &s);
        let (b, _) = whole(2, &s);
        assert_eq!(snap_json(&a), snap_json(&b));
    }
}

#[test]
fn paths_count_every_node_but_comments_and_space() {
    let (_, n, _) = tree(
        "{/* c */}\n<State x={1}/>\n  <Text>a</Text>\n{/* c */}\nloose text\n<Card><Text>b</Text>c</Card>",
    );
    let mut got: Vec<(&str, &str)> = n
        .values()
        .map(|n| (n.id.as_str(), n.tag.as_str()))
        .collect();
    got.sort();
    assert_eq!(
        got,
        vec![
            ("1", "Text"),
            ("2", "Text"),
            ("3", "Card"),
            ("3/0", "Text"),
            ("3/1", "Text")
        ]
    );
}

#[test]
fn keys_replace_the_segment() {
    let (_, n, m) = tree(
        "<Card key=\"tokyo\"><Text key=\"a/b%\">x</Text><Text key={7}>y</Text><Text>z</Text></Card>",
    );
    assert_eq!(m.roots, vec!["=tokyo"]);
    assert_eq!(
        node(&n, "=tokyo").kids.as_ref().unwrap(),
        &vec!["=tokyo/=a%2Fb%25", "=tokyo/=7", "=tokyo/2"]
    );
}

#[test]
fn a_whole_text_call_with_the_same_text_sends_nothing() {
    for (_, s) in corpus() {
        let mut d = docs();
        update(&mut d, text(0, &s, true));
        let r = update(&mut d, text(0, &s, true));
        assert!(r.ops.is_empty(), "{:?}", r.ops);
        let mut d = docs();
        update(&mut d, text(0, &s, false));
        let r = update(&mut d, text(0, &s, false));
        assert!(r.ops.is_empty(), "{:?}", r.ops);
    }
}

#[test]
fn one_changed_char_in_a_prop_is_one_node_op() {
    let before = format!("Intro.\n```ui\n{BODY}");
    let after = before.replace("label=\"High\"", "label=\"Higg\"");
    let mut d = docs();
    update(&mut d, text(0, &before, false));
    let r = update(&mut d, text(0, &after, false));
    assert_eq!(r.ops.len(), 1, "{:?}", r.ops);
    match &r.ops[0] {
        UiOp::Node { node, .. } => {
            assert_eq!(node.id, "0/1");
            assert_eq!(node.props["label"], "Higg");
        }
        op => panic!("{op:?}"),
    }
}

#[test]
fn whole_text_replace_keeps_ids() {
    let before = ui(BODY);
    let (a, _) = whole(0, &before);
    let after = ui(&BODY.replace("<Text>Two</Text>", "<Text>Two and more</Text>"));
    let mut d = docs();
    update(&mut d, text(0, &before, true));
    let r = update(&mut d, text(0, &after, true));
    assert_eq!(ids(&a, 0, 0), ids(&d, 0, 0));
    let nodes_changed: Vec<&str> = r
        .ops
        .iter()
        .filter_map(|op| match op {
            UiOp::Node { node, .. } => Some(node.id.as_str()),
            UiOp::Text { id, .. } => Some(id.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(nodes_changed, vec!["0/2"]);
    assert!(
        r.ops
            .iter()
            .any(|op| matches!(op, UiOp::Fence { meta, .. } if meta.key.is_some())),
        "the key moves"
    );
}

#[test]
fn a_removed_node_is_deleted() {
    let before = ui(BODY);
    let after = ui(&BODY.replace("  <Stat label=\"High\" value={14}/>\n", ""));
    let mut d = docs();
    let first = update(&mut d, text(0, &before, true));
    let second = update(&mut d, text(0, &after, true));
    assert!(
        second
            .ops
            .iter()
            .any(|op| matches!(op, UiOp::Del { ids, .. } if ids == &vec!["0/2".to_string()])),
        "{:?}",
        second.ops
    );
    let client = replay(&[first, second]);
    assert_eq!(client, Client::from_snapshot(&d.snapshot()));
}

#[test]
fn fewer_fences_drop_the_rest() {
    let two = format!("{}{}", ui("<Text>a</Text>"), ui("<Text>b</Text>"));
    let one = ui("<Text>a</Text>");
    let mut d = docs();
    let first = update(&mut d, text(0, &two, true));
    let second = update(&mut d, text(0, &one, true));
    assert_eq!(second.ops, vec![UiOp::Drop { e: 0, from: 1 }]);
    assert_eq!(
        replay(&[first, second]),
        Client::from_snapshot(&d.snapshot())
    );
}

#[test]
fn an_append_after_done_goes_through_the_whole_text_path() {
    let s = ui("<Text>a</Text>");
    let mut d = docs();
    let first = update(&mut d, text(0, &s, true));
    let second = update(&mut d, append(0, &ui("<Text>b</Text>"), true));
    assert_eq!(nodes(&d, 0, 1).len(), 1);
    assert_eq!(
        replay(&[first, second]),
        Client::from_snapshot(&d.snapshot())
    );
}
