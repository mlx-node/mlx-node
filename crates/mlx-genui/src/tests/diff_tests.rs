use crate::diff::{MAX_EDITS, SegOp, segments, tokens};

fn segs(a: &str, b: &str) -> Vec<(&'static str, String)> {
    segments(a, b)
        .into_iter()
        .map(|(op, t)| (op.name(), t))
        .collect()
}

fn rebuild(a: &str, b: &str) {
    let s = segments(a, b);
    let before: String = s
        .iter()
        .filter(|(op, _)| *op != SegOp::Add)
        .map(|(_, t)| t.as_str())
        .collect();
    let after: String = s
        .iter()
        .filter(|(op, _)| *op != SegOp::Del)
        .map(|(_, t)| t.as_str())
        .collect();
    assert_eq!(before, a);
    assert_eq!(after, b);
    for w in s.windows(2) {
        assert_ne!(w[0].0, w[1].0, "adjacent segments merge");
    }
}

#[test]
fn token_rules() {
    assert_eq!(
        tokens("ab12  cd,e!"),
        vec!["ab12", "  ", "cd", ",", "e", "!"]
    );
    assert_eq!(tokens("我喜欢cat"), vec!["我", "喜", "欢", "cat"]);
    assert_eq!(tokens("naïve café"), vec!["naïve", " ", "café"]);
    assert_eq!(tokens("😀😀"), vec!["😀", "😀"]);
    assert!(tokens("").is_empty());
}

#[test]
fn word_segments() {
    assert_eq!(
        segs("the cat sat", "the dog sat"),
        vec![
            ("same", "the ".into()),
            ("del", "cat".into()),
            ("add", "dog".into()),
            ("same", " sat".into())
        ]
    );
    assert_eq!(segs("same", "same"), vec![("same", "same".into())]);
    assert_eq!(segs("", "new"), vec![("add", "new".into())]);
    assert_eq!(segs("old", ""), vec![("del", "old".into())]);
    assert!(segs("", "").is_empty());
}

#[test]
fn cjk_is_per_ideograph() {
    assert_eq!(
        segs("我喜欢猫", "我喜欢狗和猫"),
        vec![
            ("same", "我喜欢".into()),
            ("add", "狗和".into()),
            ("same", "猫".into())
        ]
    );
}

#[test]
fn segments_rebuild_both_sides() {
    let cases = [
        ("a b c d e", "a x c y e"),
        ("The quick brown fox", "A quick brown dog jumps"),
        ("one, two; three", "one; two, three!"),
        ("  lead", "lead  "),
        ("我喜欢猫和狗", "他喜欢狗"),
    ];
    for (a, b) in cases {
        rebuild(a, b);
    }
}

#[test]
fn past_the_cap_is_one_del_and_one_add() {
    let a: Vec<String> = (0..400).map(|i| format!("a{i}")).collect();
    let b: Vec<String> = (0..400).map(|i| format!("b{i}")).collect();
    let (a, b) = (a.join(" "), b.join(" "));
    let s = segs(&a, &b);
    assert_eq!(s, vec![("del", a.clone()), ("add", b.clone())]);
    let small_a: Vec<String> = (0..MAX_EDITS / 4).map(|i| format!("a{i}")).collect();
    let small_b: Vec<String> = (0..MAX_EDITS / 4).map(|i| format!("b{i}")).collect();
    let s = segments(&small_a.join(" "), &small_b.join(" "));
    assert!(s.len() > 2, "under the cap the diff is word by word");
}
