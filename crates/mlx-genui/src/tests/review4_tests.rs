use std::time::{Duration, Instant};

use super::*;
use crate::wire::UiInput;

fn took<R>(f: impl FnOnce() -> R) -> (R, Duration) {
    let t = Instant::now();
    let r = f();
    (r, t.elapsed())
}

fn table_body(rows: usize, cell: &str, per: usize) -> String {
    let x: Vec<String> = (0..1000).map(|i| (i % 10).to_string()).collect();
    let mut s = format!(
        "<State x={{[{}]}} k={{3}}/>\n<NumberField bind=\"k\" min={{0}} max={{999}}/>\n<Table columns={{[\"a\"]}}>\n",
        x.join(",")
    );
    let cells = vec![cell; per].join(",");
    for _ in 0..rows {
        s.push_str(&format!("<Row cells={{[{cells}]}}/>\n"));
    }
    s.push_str("</Table>");
    s
}

fn streamed(s: &str) -> (Docs, Duration) {
    let mut rng = Rng::new(1);
    let ends = chunks(s, &mut rng);
    took(|| {
        let mut d = docs();
        let mut at = 0;
        for &end in &ends {
            let ch = if at == 0 {
                text(0, &s[..end], false)
            } else {
                append(0, &s[at..end], false)
            };
            update(&mut d, ch);
            at = end;
        }
        update(&mut d, append(0, "", true));
        d
    })
}

fn put(d: &mut Docs, name: &str, value: Value) -> (UiResult, Duration) {
    let key = meta(d, 0, 0).key.unwrap();
    let r = took(|| {
        d.input(&UiInput {
            entry: 0,
            ordinal: 0,
            key,
            name: name.into(),
            value,
            client: "c".into(),
            n: 1.0,
        })
    });
    assert!(r.0.refused.is_none(), "{:?}", r.0);
    r
}

fn align(n: &HashMap<String, UiNode>, table: &str, c: usize) -> Value {
    n[table].props["columns"][c]["align"].clone()
}

#[test]
fn a_streamed_table_costs_about_its_whole_text() {
    for (cell, per, rows) in [("x[3]", 10, 800), ("max(x)", 10, 400), ("x[3]", 5, 800)] {
        let s = ui(&table_body(rows, cell, per));
        let ((d, _), whole_took) = took(|| whole(0, &s));
        let (st, stream_took) = streamed(&s);
        assert!(
            stream_took < whole_took * 6 + Duration::from_millis(30),
            "{cell}: streamed {stream_took:?}, whole {whole_took:?}"
        );
        assert_eq!(snap_json(&st), snap_json(&d), "{cell}");
        let over = has_error(&meta(&d, 0, 0), "limit", "over its budget");
        assert_eq!(over, per == 10, "{cell} x{per}");
        let want = if over { "start" } else { "end" };
        assert_eq!(align(&nodes(&d, 0, 0), "2", 0), json!(want));
    }
}

#[test]
fn one_input_on_a_long_table_costs_about_one_resolve() {
    let s = ui(&table_body(800, "x[k]", 5));
    let ((mut d, _), whole_took) = took(|| whole(0, &s));
    let mut c = Client::from_snapshot(&d.snapshot());
    let (r, input_took) = put(&mut d, "k", json!(5));
    c.apply(&r.ops);
    assert!(
        input_took < whole_took * 4 + Duration::from_millis(10),
        "input {input_took:?}, whole {whole_took:?}"
    );
    assert_eq!(c, Client::from_snapshot(&d.snapshot()));
    assert_eq!(nodes(&d, 0, 0)["2/0"].props["cells"], json!([5]));
}

#[test]
fn a_row_that_stops_being_a_number_moves_its_column_back() {
    let body = "<State k={1}/>\n<NumberField bind=\"k\" min={0} max={9}/>\n\
                <Table columns={[\"a\"]}>\n<Row cells={[1]}/>\n<Row cells={[k > 5 ? \"big\" : k]}/>\n</Table>";
    let (mut d, _) = whole(0, &ui(body));
    assert_eq!(align(&nodes(&d, 0, 0), "2", 0), json!("end"));
    let mut c = Client::from_snapshot(&d.snapshot());
    c.apply(&put(&mut d, "k", json!(7)).0.ops);
    assert_eq!(
        align(&nodes(&d, 0, 0), "2", 0),
        json!("start"),
        "a text cell"
    );
    assert_eq!(c, Client::from_snapshot(&d.snapshot()));
    let cold = body.replace("<State k={1}/>", "<State k={7}/>");
    assert_eq!(nodes(&d, 0, 0)["2"], tree(&cold).1["2"]);

    let body = "<Select bind=\"plan\" options={[\"one\", \"two\"]}/>\n\
                <Table columns={plan === \"two\" ? [\"a\", \"b\"] : [\"a\"]}>\n<Row cells={[1, 2]}/>\n<Row cells={[3]}/>\n</Table>";
    let (mut d, _) = whole(0, &ui(body));
    assert_eq!(nodes(&d, 0, 0)["1/0"].props["cells"], json!([1]));
    let mut c = Client::from_snapshot(&d.snapshot());
    c.apply(&put(&mut d, "plan", json!("two")).0.ops);
    assert_eq!(
        align(&nodes(&d, 0, 0), "1", 1),
        json!("end"),
        "a new number column"
    );
    assert_eq!(
        nodes(&d, 0, 0)["1/1"].props["cells"],
        json!([3, null]),
        "the Row reads the new count"
    );
    assert_eq!(c, Client::from_snapshot(&d.snapshot()));
    let cold = body.replace(
        "<Select bind=\"plan\"",
        "<State plan=\"two\"/>\n<Select bind=\"plan\"",
    );
    let cold = tree(&cold).1;
    assert_eq!(nodes(&d, 0, 0)["1"].props, cold["2"].props);
    assert_eq!(nodes(&d, 0, 0)["1/0"].props, cold["2/0"].props);
    assert_eq!(nodes(&d, 0, 0)["1/1"].props, cold["2/1"].props);
}
