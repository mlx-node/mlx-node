//! What models write from habit: JS number functions, template strings, other libraries' words.

use serde_json::{Value, json};

use super::*;
use crate::expr::{self, NoScope};
use crate::format::{show_num, to_fixed};

fn ev(src: &str) -> Value {
    let e = expr::parse(src).unwrap_or_else(|e| panic!("{src}: {e:?}"));
    expr::eval(&e, &NoScope).0
}

fn text_of(body: &str) -> String {
    let (_, n, m) = tree(body);
    assert!(m.errors.is_empty(), "{body}: {:?}", m.errors);
    let mut texts: Vec<_> = n
        .iter()
        .filter(|(_, n)| n.tag == "Text" && !n.hidden)
        .collect();
    texts.sort_by_key(|(id, _)| (*id).clone());
    texts
        .iter()
        .filter_map(|(_, n)| n.text.clone())
        .collect::<Vec<_>>()
        .join("|")
}

#[test]
fn number_functions() {
    assert_eq!(ev("2 ** 3 ** 2"), json!(512));
    assert_eq!(ev("-2 ** 2"), json!(-4));
    assert_eq!(ev("2 ** -1"), json!(0.5));
    assert_eq!(ev("pow(2, 10)"), json!(1024));
    assert_eq!(ev("Math.pow(1.005, 12) > 1.06"), json!(true));
    assert_eq!(
        ev("Math.round(2.5) + Math.floor(-1.5) + Math.ceil(1.2)"),
        json!(3)
    );
    assert_eq!(
        ev("abs(-3) + sqrt(16) + Math.max(1, 2) + Math.min(4, 3)"),
        json!(12)
    );
    assert_eq!(
        ev("Number('1,250') + parseFloat('0.5') + Number(true)"),
        json!(1251.5)
    );
    for bad in [
        "Math.PI",
        "Math.random()",
        "foo(1)",
        "Math.",
        "Math.round",
        "2 **",
        "(1).foo()",
    ] {
        assert!(expr::parse(bad).is_err(), "{bad}");
    }
}

#[test]
fn a_loan_payment_works() {
    let body = "<State amount={250000} rate={6.5} years={30}/>\n<Stat label=\"Monthly payment\" value={round(amount * (rate / 1200) * pow(1 + rate / 1200, years * 12) / (pow(1 + rate / 1200, years * 12) - 1), 2)} unit=\"$\"/>";
    let (_, n, m) = tree(body);
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    assert_eq!(node(&n, "1").props["value"], json!(1580.17));
}

#[test]
fn number_methods() {
    assert_eq!(ev("(1234.5).toFixed(2)"), json!("1234.50"));
    assert_eq!(ev("(2 / 3).toFixed()"), json!("1"));
    assert_eq!(ev("(-0.001).toFixed(2)"), json!("0.00"));
    assert_eq!(ev("(1234567.891).toLocaleString()"), json!("1,234,567.891"));
    assert_eq!(ev("(0.5).toLocaleString('en-US')"), json!("0.5"));
    assert_eq!(
        ev("(1234.5).toLocaleString('en-US', {style: 'currency', currency: 'USD'})"),
        json!("$1,234.50")
    );
    assert_eq!(
        ev(
            "(1234.5).toLocaleString('en-US', {style: 'currency', currency: 'USD', maximumFractionDigits: 0})"
        ),
        json!("$1,235")
    );
    assert_eq!(
        ev("(0.256).toLocaleString(undefined, {style: 'percent'})"),
        json!("26%")
    );
    assert_eq!(
        ev(
            "(1234.5).toLocaleString('en-US', {minimumFractionDigits: 2, maximumFractionDigits: 2})"
        ),
        json!("1,234.50")
    );
    assert_eq!(to_fixed(1e21, None), "1000000000000000000000");
}

#[test]
fn template_strings() {
    assert_eq!(ev("`a ${1 + 1} b`"), json!("a 2 b"));
    assert_eq!(ev("`${'x'}${`y${3}`}`"), json!("xy3"));
    assert_eq!(ev("`} \\` \\${ é`"), json!("} ` ${ é"));
    assert_eq!(ev("``"), json!(""));
    assert_eq!(ev("`${{a: '}'}.a}` + 1"), json!("}1"));
    for bad in ["`a", "`${1`", "`${}`", "`${1 2}`", "`${1"] {
        assert!(expr::parse(bad).is_err(), "{bad}");
    }
    let at = expr::parse("1 + `ab ${1 +}`").unwrap_err().at;
    assert!((10..=13).contains(&at), "{at}");
    assert_eq!(
        text_of("<State n={3}/><Text>{`You have ${n} item${n == 1 ? \"\" : \"s\"}`}</Text>"),
        "You have 3 items"
    );
    let (_, n, _) = tree("<Button send={`Order {x} for ${2} }`}>Go</Button>");
    assert_eq!(node(&n, "0").props["send"], "Order {x} for 2 }");
}

#[test]
fn deep_templates_end_with_a_limit() {
    let mut s = String::from("1");
    for _ in 0..200 {
        s = format!("`${{{s}}}`");
    }
    assert_eq!(expr::parse(&s).unwrap_err().code, expr::ErrCode::Limit);
}

#[test]
fn numbers_read_as_a_person_writes_them() {
    for (x, want) in [
        (100.0 / 3.0, "33.33"),
        (0.1 + 0.2, "0.3"),
        (0.0042, "0.0042"),
        (0.000_123_456, "0.000123"),
        (1.0842, "1.0842"),
        (1.08421, "1.08"),
        (1234567.0, "1,234,567"),
        (-1234.5, "-1,234.5"),
        (2026.0, "2026"),
        (1899.0, "1,899"),
        (2026.5, "2,026.5"),
        (0.0, "0"),
        (1e-9, "0.000000001"),
        (999.999_99, "1,000"),
    ] {
        assert_eq!(show_num(x), want);
    }
    assert_eq!(
        text_of("<State a={100} b={3}/><Text>Each pays ${a / b}</Text>"),
        "Each pays $33.33"
    );
    assert_eq!(text_of("<Text>{\"Total \" + 12500}</Text>"), "Total 12,500");
}

#[test]
fn numbers_side_by_side_read_the_same() {
    let (_, n, _) = tree(
        "<Chart kind=\"bar\" labels={[1500, 2000, 2500]} series={[{name: \"a\", values: [1, 2, 3]}]}/><Chart kind=\"bar\" labels={[2024, 2025]} series={[{label: \"a\", data: [1, 2]}]}/>",
    );
    assert_eq!(
        node(&n, "0").props["labels"],
        json!(["1,500", "2,000", "2,500"])
    );
    assert_eq!(node(&n, "1").props["labels"], json!(["2024", "2025"]));
    assert_eq!(
        node(&n, "1").props["series"],
        json!([{"name": "a", "values": [1, 2]}])
    );
}

#[test]
fn text_with_no_text_now_is_hidden() {
    let body = "<State over={false} note=\"\"/><Text>{over && \"Over budget\"}</Text><Badge>{note}</Badge><Callout>{note}</Callout><Heading text={note}/><Text></Text><Toggle bind=\"over\"/>";
    let (mut d, n, m) = tree(body);
    for id in ["1", "2", "3", "4"] {
        assert!(node(&n, id).hidden, "{id}");
        assert_ne!(node(&n, id).tag, "Broken", "{id}");
    }
    assert_eq!(node(&n, "5").tag, "Broken");
    assert_eq!(m.errors.len(), 1, "{:?}", m.errors);
    let key = m.key.unwrap();
    d.input(&crate::wire::UiInput {
        entry: 0,
        ordinal: 0,
        key,
        name: "over".into(),
        value: json!(true),
        client: "c".into(),
        n: 1.0,
    });
    let n = nodes(&d, 0, 0);
    assert!(!node(&n, "1").hidden);
    assert_eq!(node(&n, "1").text.as_deref(), Some("Over budget"));
}

#[test]
fn a_value_that_fails_is_a_dash() {
    let (_, n, m) =
        tree("<State a={1} b={0}/><Stat label=\"Rate\" value={a / b}/><Progress value={a / b}/>");
    assert_eq!(node(&n, "1").props["value"], "—");
    assert_eq!(node(&n, "2").props["value"], json!(0));
    assert!(m.errors.is_empty(), "{:?}", m.errors);
}

#[test]
fn state_idioms() {
    let (d, _, m) = tree(
        "<State name=\"amount\" value={250000}/>\n<State name=\"rate\" initial={6.5}/>\n<NumberField bind={amount} min={0}/>\n<Slider bind=\"rate\" max={10} step={0.5}/>",
    );
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    assert_eq!(
        Value::Object(live(&d, 0, 0).unwrap().values),
        json!({"amount": 250000, "rate": 6.5})
    );
    let (d, _, _) =
        tree("<State name=\"Ada\" age={36}/><Input bind=\"name\"/><NumberField bind=\"age\"/>");
    assert_eq!(
        Value::Object(live(&d, 0, 0).unwrap().values),
        json!({"name": "Ada", "age": 36})
    );
    let (d, _, _) = tree(
        "<State name=\"Ada Lovelace\" value={3}/><Input bind=\"name\"/><NumberField bind=\"value\"/>",
    );
    assert_eq!(
        Value::Object(live(&d, 0, 0).unwrap().values),
        json!({"name": "Ada Lovelace", "value": 3})
    );
}

#[test]
fn a_state_value_picks_the_option_that_reads_the_same() {
    let (d, _, _) = tree(
        "<State years={30}/><Segmented bind=\"years\" options={[\"15\", \"30\"]}/><Text>{years * 12}</Text>",
    );
    assert_eq!(live(&d, 0, 0).unwrap().values["years"], "30");
    assert_eq!(nodes(&d, 0, 0)["2"].text.as_deref(), Some("360"));
}

#[test]
fn when_as_text() {
    let (_, n, m) = tree(
        "<State n={3}/><Text when=\"n > 5\">a</Text><Text when=\"n < 5\">b</Text><Text when=\"true\">c</Text>",
    );
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    assert!(node(&n, "1").hidden);
    assert!(!node(&n, "2").hidden);
    assert!(!node(&n, "3").hidden);
}

#[test]
fn an_unknown_part_leaves_an_error() {
    let (_, _, m) = tree("<Metric label=\"Users\" value={5}/>");
    assert_eq!(m.errors[0].message, "there is no tag <Metric>");
    let (_, n, m) = tree("<Section><Text>kept</Text></Section><hr/>");
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    assert_eq!(node(&n, "0/0").text.as_deref(), Some("kept"));
}

#[test]
fn html_comments_and_double_spaces() {
    assert_eq!(text_of("<Text>a <!-- <b>no</b> --> b</Text>"), "a b");
    assert_eq!(text_of("<Text>Total{\" \"}\n<b>5</b></Text>"), "Total 5");
    assert_eq!(text_of("<Text>1 <! 2</Text>"), "1 <! 2");
    let (_, _, m) = tree("<Text>a</Text><!-- open");
    assert_eq!(m.errors[0].message, "a <!-- comment is never closed");
    let s = ui("<Text>a <!-- x --> b</Text>");
    let (one, _) = whole(0, &s);
    for end in 1..s.len() {
        let mut d = docs();
        update(&mut d, text(0, &s[..end], false));
        update(&mut d, append(0, &s[end..], true));
        assert_eq!(nodes(&d, 0, 0), nodes(&one, 0, 0), "split at {end}");
    }
}

#[test]
fn words_of_other_libraries() {
    let (_, n, m) = tree(
        "<Badge tone=\"error\">a</Badge><Badge tone=\"Positive\">b</Badge><Stack gap=\"medium\" align=\"right\"><Text>x</Text></Stack><Steps><Step title=\"a\" status=\"completed\"/><Step title=\"b\" status=\"in_progress\"/><Step title=\"c\" status=\"In progress\"/></Steps><Table columns={[{header: \"Paid\", align: \"right\"}]}><Row cells={[true]}/></Table><KeyValue><Item label=\"Active\" value={false}/></KeyValue>",
    );
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    assert_eq!(node(&n, "0").props["tone"], "danger");
    assert_eq!(node(&n, "1").props["tone"], "success");
    assert_eq!(node(&n, "2").props["gap"], "m");
    assert_eq!(node(&n, "2").props["align"], "end");
    assert_eq!(node(&n, "3/0").props["status"], "done");
    assert_eq!(node(&n, "3/1").props["status"], "current");
    assert_eq!(node(&n, "3/2").props["status"], "current");
    assert_eq!(
        node(&n, "4").props["columns"],
        json!([{"label": "Paid", "align": "end", "unit": null}])
    );
    assert_eq!(node(&n, "4/0").props["cells"], json!(["Yes"]));
    assert_eq!(node(&n, "5/0").text.as_deref(), Some("No"));
}

#[test]
fn a_control_with_no_label_reads_its_name() {
    for (name, want) in [
        ("monthlyRate", "Monthly rate"),
        ("loan_amount", "Loan amount"),
        ("tax2024Rate", "Tax2024 rate"),
        ("URL", "Url"),
        ("x", "X"),
    ] {
        let (_, n, _) = tree(&format!(
            "<Slider bind=\"{name}\"/><Segmented bind=\"{name}\" label=\"Own\" options={{[1]}}/>"
        ));
        assert_eq!(node(&n, "0").props["label"], want);
        assert_eq!(node(&n, "1").props["label"], "Own");
        let (_, n, _) = tree(&format!("<Segmented bind=\"{name}\" options={{[1]}}/>"));
        assert!(!node(&n, "0").props.contains_key("label"));
    }
}

#[test]
fn the_last_round_keeps_a_view_with_a_broken_part() {
    let marker = "```ui-request\n{\"intent\": \"a table\"}\n```";
    let partly = "```ui\n<Card title=\"Plan\"><Text>Good</Text><Stat label=\"x\"/></Card>\n```";
    let status = |text: &str, last: bool| {
        let (mut d, _) = whole(0, marker);
        let key = meta(&d, 0, 0).key.unwrap();
        d.pass(0, 0, &key, text, true, last);
        meta(&d, 0, 0).status
    };
    assert_eq!(status(partly, false), "streaming");
    assert_eq!(status(partly, true), "settled");
    assert_eq!(status("```ui\n<Stat label=\"x\"/>\n```", true), "streaming");
    assert_eq!(status("```ui\n<Table/>\n```", true), "streaming");
}

#[test]
fn a_column_of_numbers_with_units_aligns_to_the_end() {
    let (_, n, _) = tree(
        "<Table columns={[\"Year\", \"Growth\", \"Price\", \"Date\", \"Plan\", \"Range\"]}><Row cells={[2024, \"4%\", \"$1,200\", \"2024-05-01\", \"3 seats\", \"1-2\"]}/><Row cells={[2025, \"—\", \"-3.5 ms\", \"10:30\", \"Pro\", \"1/2\"]}/></Table>",
    );
    let aligns: Vec<&str> = node(&n, "0").props["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["align"].as_str().unwrap())
        .collect();
    assert_eq!(aligns, ["start", "end", "end", "start", "start", "start"]);
}

#[test]
fn an_element_where_a_value_goes_is_its_text() {
    assert_eq!(
        ev("[\"Web\", <Badge tone=\"success\">Up</Badge>]"),
        json!(["Web", "Up"])
    );
    assert_eq!(
        ev("<Text>\n  <strong>1 {2 + 1}</strong> of 4 </Text>"),
        json!("1 3 of 4")
    );
    assert_eq!(
        ev("1 < 2 ? <Badge>Low &amp; slow</Badge> : null"),
        json!("Low & slow")
    );
    assert_eq!(ev("[<Badge/>, 1]"), json!(["", 1]));
    assert_eq!(
        ev("(<Text>{<Badge>{`a ${1}`}</Badge>} b</Text>) + 1"),
        json!("a 1 b1")
    );
    for bad in [
        "[<Badge>Up]",
        "<Badge",
        "[<Badge>{1 2}</Badge>]",
        "<Badge>a</Badge> b",
        "[<]",
    ] {
        assert!(expr::parse(bad).is_err(), "{bad}");
    }
    let deep = format!("{}1{}", "<a>{".repeat(100), "}</a>".repeat(100));
    assert!(expr::parse(&deep).is_err());

    let body = "<Table columns={[\"Service\", \"Status\"]}>\n<Row cells={[\"Web\", <Badge tone=\"success\">Up</Badge>]}/>\n</Table>";
    let (_, n, m) = tree(body);
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    assert_eq!(node(&n, "0/0").props["cells"], json!(["Web", "Up"]));
}

#[test]
fn marks_in_labels_and_cells_do_not_show() {
    let body = "<Table columns={[\"Item\", \"**Cost**\"]}>\n<Row cells={[\"Rent\", 1500]}/>\n<Row cells={[\"**Total**\", \"**1,500**\"]}/>\n</Table>";
    let (_, n, m) = tree(body);
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    let columns = &node(&n, "0").props["columns"];
    assert_eq!(columns[1]["label"], json!("Cost"));
    assert_eq!(columns[1]["align"], json!("end"));
    assert_eq!(node(&n, "0/1").props["cells"], json!(["Total", "1,500"]));

    let (_, n, _) = tree("<Stat label=\"2 * 3 * 4 in snake_case\" value=\"`ok`\" unit=\" min\"/>");
    let props = &node(&n, "0").props;
    assert_eq!(props["label"], json!("2 * 3 * 4 in snake_case"));
    assert_eq!(props["value"], json!("ok"));
    assert_eq!(props["unit"], json!("min"));
}

#[test]
fn a_small_min_is_a_limit_and_not_the_start_of_the_steps() {
    let start = |min: f64, max: f64, step: f64, value: f64| {
        let body = format!(
            "<State a={{{value}}}/>\n<Slider bind=\"a\" min={{{min}}} max={{{max}}} step={{{step}}}/>\n<Text>{{a}}</Text>"
        );
        text_of(&body)
    };
    assert_eq!(start(1000.0, 1_000_000.0, 5000.0, 300_000.0), "300,000");
    assert_eq!(start(1000.0, 1_000_000.0, 5000.0, 1200.0), "1,000");
    assert_eq!(start(1.0, 100.0, 5.0, 42.0), "40");
    assert_eq!(start(1.0, 9.0, 2.0, 6.5), "7");
    assert_eq!(start(10.0, 35.0, 10.0, 24.0), "20");
}
