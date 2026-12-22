use serde_json::json;

use super::*;
use crate::code::{MAX_CODE, clean, language_of, of_template};

const STEPS: &str = "<CodeSteps language=\"TSX\" file=\"src/save-button.tsx\">
  <CodeStep title=\"Start\">
export function Save({ on }) {
\treturn <button a=\"x\">{on ? `a ${b}` : 'b' && c}</button>;
}
  </CodeStep>
  <CodeStep title=\"Track\" note=\"Keep a flag.\" file=\"other.tsx\">
    const [busy, set] = useState(false); // <CodeStep> in a comment

    if (a < b) return <></>;
  </CodeStep>
</CodeSteps>";

#[test]
fn code_is_read_as_it_stands() {
    let (_, n, m) = tree(STEPS);
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    assert_eq!(
        props(node(&n, "0")),
        json!({"language": "tsx", "file": "src/save-button.tsx"})
    );
    assert_eq!(node(&n, "0").kids, Some(vec!["0/0".into(), "0/1".into()]));
    assert_eq!(
        props(node(&n, "0/0")),
        json!({"title": "Start", "code": "export function Save({ on }) {\n  return <button a=\"x\">{on ? `a ${b}` : 'b' && c}</button>;\n}"})
    );
    assert_eq!(
        props(node(&n, "0/1")),
        json!({
            "title": "Track", "note": "Keep a flag.", "file": "other.tsx",
            "code": "const [busy, set] = useState(false); // <CodeStep> in a comment\n\nif (a < b) return <></>;",
        })
    );
    assert_eq!(node(&n, "0/0").text, None);
    assert_eq!(n.len(), 3);
}

#[test]
fn every_split_gives_the_same_steps() {
    let s = ui(STEPS);
    let (want, _) = whole(0, &s);
    for at in 1..s.len() {
        if s.is_char_boundary(at) {
            let (d, _) = stream(0, &s, &[at, s.len()], true);
            assert_eq!(d.snapshot(), want.snapshot(), "split at {at}");
        }
    }
    let every: Vec<usize> = (1..=s.len()).filter(|&i| s.is_char_boundary(i)).collect();
    let (d, _) = stream(0, &s, &every, true);
    assert_eq!(d.snapshot(), want.snapshot());
}

#[test]
fn a_step_is_partial_until_its_end_tag() {
    let head = "<CodeSteps><CodeStep title=\"One\">\nlet a = 1;\nlet b";
    let at = |body: &str| {
        let s = format!("```ui\n{body}");
        let mut d = docs();
        update(&mut d, text(0, &s, false));
        nodes(&d, 0, 0)
    };
    assert_eq!(
        props(node(&at(head), "0/0")),
        json!({"title": "One", "partial": true, "code": "let a = 1;\nlet b"})
    );
    // What may still grow into the end tag is not code yet.
    let n = at(&format!("{head} = 2;\n</CodeSt"));
    assert_eq!(node(&n, "0/0").props["code"], "let a = 1;\nlet b = 2;");
    let n = at(&format!("{head} = 2;\n</CodeStep><CodeStep>let c"));
    assert_eq!(node(&n, "0/0").props.get("partial"), None);
    assert_eq!(props(node(&n, "0/1")), json!({"partial": true, "code": ""}));
}

#[test]
fn a_forgotten_end_tag_ends_at_the_next_step() {
    let (_, n, _) = tree(
        "<CodeSteps>\n<CodeStep title=\"a\">\none();\n<CodeStep title=\"b\">\ntwo();\n</CodeSteps>\n<Text>After</Text>",
    );
    assert_eq!(node(&n, "0/0").props["code"], "one();");
    assert_eq!(node(&n, "0/1").props["code"], "two();");
    assert_eq!(node(&n, "1").text.as_deref(), Some("After"));
    let (_, n, _) = tree("<CodeSteps><CodeStep>\none();\ntwo();");
    assert_eq!(props(node(&n, "0/0")), json!({"code": "one();\ntwo();"}));
}

#[test]
fn code_can_be_a_value() {
    let (_, n, m) = tree(
        "<CodeSteps lang=\".py\"><CodeStep title=\"a\" code={`if (a) {\n  b(\\`x ${c}\\`);\n}`}/><CodeStep code=\"one()\"></CodeStep><CodeStep>{`\n    d(\"\\n\");\n  `}</CodeStep></CodeSteps>",
    );
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    assert_eq!(props(node(&n, "0")), json!({"language": "py"}));
    assert_eq!(node(&n, "0/0").props["code"], "if (a) {\n  b(`x ${c}`);\n}");
    assert_eq!(node(&n, "0/1").props["code"], "one()");
    assert_eq!(node(&n, "0/2").props["code"], "d(\"\\n\");");
    assert_eq!(of_template("`a` + `b`"), None);
    assert_eq!(of_template("`a\\`"), None);
}

#[test]
fn the_indent_of_the_view_is_not_code() {
    for (raw, want) in [
        ("\n    a {\n      b\n    }\n  ", "a {\n  b\n}"),
        ("\n\n  \na\n\n\n", "a"),
        ("def f():\n    return 1\n", "def f():\n    return 1"),
        ("def f():\n      return 1\n  ", "def f():\n    return 1"),
        ("f() {\n      go();\n    }\n  ", "f() {\n  go();\n}"),
        ("one line", "one line"),
        ("\n\ta\r\n\t\tb\r\n", "a\n  b"),
        ("\nif (a &lt; b &amp;&amp; c)\n", "if (a < b && c)"),
        ("\n<b>&lt;</b>\n", "<b>&lt;</b>"),
        (
            "\nf(() =&gt; <b>{a &amp;&amp; b}</b>)\n",
            "f(() => <b>{a && b}</b>)",
        ),
        ("\na &amp; b & c\n", "a & b & c"),
        (
            "\nconst label = \"Say &quot;hi&quot;\"\n",
            "const label = \"Say &quot;hi&quot;\"",
        ),
        (
            "\nt.replaceAll('&', '&amp;').replaceAll('\"', \"&quot;\")\n",
            "t.replaceAll('&', '&amp;').replaceAll('\"', \"&quot;\")",
        ),
        ("  ", ""),
        ("", ""),
    ] {
        assert_eq!(clean(raw, true), want, "{raw:?}");
    }
}

#[test]
fn a_step_without_code_or_outside_its_list_says_so() {
    let (_, n, m) = tree("<CodeSteps><CodeStep title=\"a\"> </CodeStep></CodeSteps>");
    assert_eq!(node(&n, "0/0").tag, "Broken");
    assert_eq!(codes(&m), ["required"]);
    let (_, _, m) = tree("<CodeSteps></CodeSteps>");
    assert_eq!(codes(&m), ["required"]);
    // Its text is still code: no part and no other error comes out of it.
    for body in [
        "<CodeStep>if (a < b) { <Stat/> {</CodeStep>",
        "<Card><CodeStep>if (a < b) { <Stat/> {</CodeStep></Card>",
    ] {
        let (_, n, m) = tree(body);
        assert_eq!(codes(&m), ["syntax"], "{body}");
        assert!(!n.values().any(|n| n.tag == "Stat" || n.tag == "Text"));
    }
    let (_, n, m) =
        tree("<Steps><Step title=\"a\"/><CodeStep>a < b {</CodeStep></Steps><Text>x</Text>");
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    assert_eq!(node(&n, "1").text.as_deref(), Some("x"));
}

#[test]
fn steps_have_limits() {
    let line = "let a = 1;\n";
    let long = format!(
        "<CodeSteps><CodeStep>\n{}</CodeStep></CodeSteps>",
        line.repeat(300)
    );
    let (_, n, m) = tree(&long);
    assert_eq!(codes(&m), ["limit"]);
    let code = node(&n, "0/0").props["code"].as_str().unwrap();
    assert_eq!(code.lines().count(), 200);
    let wide = format!(
        "<CodeSteps><CodeStep>\n{}</CodeStep></CodeSteps>",
        "名".repeat(80).as_str().to_owned().repeat(80)
    );
    let (_, n, m) = tree(&wide);
    assert_eq!(codes(&m), ["limit"]);
    assert!(node(&n, "0/0").props["code"].as_str().unwrap().len() <= MAX_CODE);
    let many = format!(
        "<CodeSteps>{}</CodeSteps>",
        "<CodeStep>a</CodeStep>".repeat(14)
    );
    let (_, n, m) = tree(&many);
    assert_eq!(codes(&m), ["limit"]);
    assert_eq!(
        n.values()
            .filter(|n| n.tag == "CodeStep" && !n.hidden)
            .count(),
        12
    );
}

#[test]
fn the_ending_of_the_file_names_the_language() {
    for (file, want) in [
        ("a.ts", Some("ts")),
        ("src/x.test.TSX", Some("tsx")),
        ("Makefile", None),
        (".env", None),
        ("a.", None),
        ("dir.d/file", None),
        ("no spaces.in name", None),
    ] {
        assert_eq!(language_of(file).as_deref(), want, "{file}");
    }
}
