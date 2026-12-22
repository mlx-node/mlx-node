//! The chart kinds `share`, `radar` and `funnel`, and `Flow`, `Rings`, `Timeline`, `Details`, `Rating`, `Check`,
//! `DateField`, `TimeField` and the trend of a `Stat`.

use super::*;
use crate::wire::UiInput;

fn one(body: &str) -> (UiNode, UiFenceMeta) {
    let (_, n, m) = tree(body);
    (node(&n, "0").clone(), m)
}

fn clean(body: &str) -> UiNode {
    let (n, m) = one(body);
    assert!(m.errors.is_empty(), "{body}: {:?}", m.errors);
    n
}

fn list(n: usize) -> String {
    let items: Vec<String> = (0..n).map(|i| format!("\"l{i}\"")).collect();
    format!("[{}]", items.join(", "))
}

fn chart(kind: &str, series: usize, labels: usize, more: &str) -> String {
    let values: Vec<String> = (1..=labels).map(|i| i.to_string()).collect();
    let one = format!("{{name: \"s\", values: [{}]}}", values.join(", "));
    format!(
        "<Chart kind=\"{kind}\" labels={{{}}} series={{[{}]}} {more}/>",
        list(labels),
        vec![one; series].join(", ")
    )
}

fn values(d: &Docs) -> Value {
    Value::Object(live(d, 0, 0).unwrap().values)
}

pub fn put_in(d: &mut Docs, name: &str, value: Value, n: f64) -> UiResult {
    d.input(&UiInput {
        entry: 0,
        ordinal: 0,
        key: meta(d, 0, 0).key.unwrap(),
        name: name.into(),
        value,
        client: "c".into(),
        n,
    })
}

// ---------------------------------------------------------------------------------------------------------------
// Charts

#[test]
fn chart_kinds_and_their_other_names() {
    for (kind, words) in [
        (
            "share",
            &["share", "split", "pie", "donut", "doughnut", "ring"][..],
        ),
        ("radar", &["radar", "spider", "web", "polar"]),
        ("funnel", &["funnel", "pipeline"]),
        ("bar", &["bar", "bars", "column"]),
        ("line", &["line"]),
        ("area", &["area"]),
    ] {
        for word in words {
            assert_eq!(clean(&chart(word, 1, 4, "")).props["kind"], kind, "{word}");
        }
    }
    assert_eq!(clean(&chart(" Donut", 1, 4, "")).props["kind"], "share");
    let (n, m) = one(&chart("scatter", 1, 4, ""));
    assert_eq!(n.props["kind"], "bar");
    assert_eq!(codes(&m), ["prop"]);
}

#[test]
fn a_kind_that_does_not_fit_the_data_is_bars() {
    for (kind, series, labels, fits) in [
        ("share", 1, 2, true),
        ("share", 1, 12, true),
        ("share", 1, 1, false),
        ("share", 1, 13, false),
        ("share", 0, 4, false),
        ("share", 2, 4, false),
        ("radar", 1, 3, true),
        ("radar", 3, 8, true),
        ("radar", 0, 5, false),
        ("radar", 4, 5, false),
        ("radar", 1, 2, false),
        ("radar", 1, 9, false),
        ("funnel", 1, 2, true),
        ("funnel", 1, 8, true),
        ("funnel", 1, 1, false),
        ("funnel", 1, 9, false),
        ("funnel", 2, 4, false),
    ] {
        let (n, m) = one(&chart(kind, series, labels, ""));
        let what = format!("{kind}, {series} series, {labels} labels");
        if fits {
            assert_eq!(n.props["kind"], kind, "{what}");
            assert!(m.errors.is_empty(), "{what}: {:?}", m.errors);
            assert!(!n.props.contains_key("stacked"), "{what}");
            continue;
        }
        assert_eq!(n.props["kind"], "bar", "{what}");
        assert_eq!(codes(&m), ["prop"], "{what}");
        assert!(
            m.errors[0].message.contains(&format!("kind {kind} takes")),
            "{what}: {}",
            m.errors[0].message
        );
        assert_eq!(
            n.props["stacked"],
            json!(kind == "share" && series > 1),
            "{what}"
        );
        assert!(!n.props.contains_key("max"), "{what}");
        assert_eq!(n.props["labels"].as_array().unwrap().len(), labels);
        assert_eq!(n.props["series"].as_array().unwrap().len(), series);
    }
}

#[test]
fn the_values_never_decide_the_kind() {
    let (mut d, _, _) = tree(
        "<State a={5}/><Slider bind=\"a\"/><Chart kind=\"share\" labels={[\"x\", \"y\"]} series={[{name: \"s\", values: [a, null]}]}/><Chart kind=\"funnel\" labels={[\"x\", \"y\"]} series={[{name: \"s\", values: [a, -1]}]}/>",
    );
    put_in(&mut d, "a", json!(0), 1.0);
    let n = nodes(&d, 0, 0);
    assert_eq!(node(&n, "2").props["kind"], "share");
    assert_eq!(
        node(&n, "2").props["series"][0]["values"],
        json!([0, null]),
        "sent as given: the clients draw no part for them"
    );
    assert_eq!(node(&n, "3").props["kind"], "funnel");
    assert!(meta(&d, 0, 0).errors.is_empty());
}

#[test]
fn a_kind_sends_only_the_props_it_uses() {
    let more = "unit=\"k\" title=\"T\" stacked max={50}";
    for (kind, keys) in [
        ("share", &["kind", "labels", "series", "unit", "title"][..]),
        (
            "radar",
            &["kind", "labels", "series", "unit", "max", "title"],
        ),
        ("funnel", &["kind", "labels", "series", "unit", "title"]),
        (
            "bar",
            &["kind", "labels", "series", "unit", "stacked", "title"],
        ),
        (
            "line",
            &["kind", "labels", "series", "unit", "stacked", "title"],
        ),
    ] {
        let n = clean(&chart(kind, 1, 4, more));
        let sent: Vec<&str> = n.props.keys().map(String::as_str).collect();
        assert_eq!(sent, keys, "{kind}");
    }
    assert_eq!(clean(&chart("radar", 1, 4, more)).props["max"], 50);
}

fn radar_top(values: &str, max: &str) -> (Value, Vec<String>) {
    let (n, m) = one(&format!(
        "<Chart kind=\"radar\" labels={{[\"a\", \"b\", \"c\"]}} series={{[{{name: \"s\", values: [{values}]}}]}} {max}/>"
    ));
    assert_eq!(n.props["kind"], "radar");
    (n.props["max"].clone(), codes(&m))
}

#[test]
fn a_radar_always_has_the_top_of_its_axes() {
    for (values, want) in [
        ("1, 2, 5", json!(5)),
        ("1, 2, 5.1", json!(10)),
        ("1, 2, 10", json!(10)),
        ("11, 2, 3", json!(100)),
        ("100, 2, 3", json!(100)),
        ("101, 2, 3", json!(200)),
        ("200, 2, 3", json!(200)),
        ("201, 2, 3", json!(250)),
        ("251, 2, 3", json!(500)),
        ("501, 2, 3", json!(1000)),
        ("1000, 2, 3", json!(1000)),
        ("1001, 2, 3", json!(2000)),
        ("12000, 2, 3", json!(20000)),
        ("9e22, 2, 3", json!(1e23)),
        ("null, null, null", json!(5)),
        ("-40, -2, 0", json!(5)),
        ("0, 0, 0", json!(5)),
    ] {
        assert_eq!(radar_top(values, ""), (want, vec![]), "{values}");
    }
    let huge = format!("{}, 2, 3", f64::MAX);
    assert_eq!(radar_top(&huge, "").0.as_f64(), Some(f64::MAX));
}

#[test]
fn a_radar_takes_the_max_of_the_model() {
    for (max, want, errors) in [
        ("max={8}", json!(8), 0),
        ("max={1.5}", json!(1.5), 0),
        ("max=\"40\"", json!(40), 0),
        ("max={null}", json!(10), 0),
        ("max={0}", json!(10), 1),
        ("max={-5}", json!(10), 1),
        ("max=\"high\"", json!(10), 1),
    ] {
        assert_eq!(
            radar_top("9, 2, 3", max),
            (want, vec!["prop".to_string(); errors]),
            "{max}"
        );
    }
}

#[test]
fn a_radar_reads_every_series_for_its_top() {
    let n = clean(
        "<Chart kind=\"radar\" labels={[\"a\", \"b\", \"c\"]} series={[{name: \"s\", values: [1, 2, 3]}, {name: \"t\", values: [1, 70, 3]}]}/>",
    );
    assert_eq!(n.props["max"], 100);
}

// ---------------------------------------------------------------------------------------------------------------
// Flow

fn links(links: &str) -> (UiNode, UiFenceMeta) {
    one(&format!("<Flow links={{[{links}]}}/>"))
}

/// The nodes as `name:column` and the links as `from>to=value`, by name.
fn drawn(n: &UiNode) -> (String, String) {
    let nodes = n.props["nodes"].as_array().unwrap();
    let name = |i: &Value| {
        let node = &nodes[i.as_u64().unwrap() as usize];
        node["name"].as_str().unwrap().to_string()
    };
    let names: Vec<String> = nodes
        .iter()
        .map(|n| format!("{}:{}", n["name"].as_str().unwrap(), n["column"]))
        .collect();
    let ways: Vec<String> = n.props["links"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| format!("{}>{}={}", name(&l["from"]), name(&l["to"]), l["value"]))
        .collect();
    (names.join(" "), ways.join(" "))
}

#[test]
fn a_flow_sends_its_nodes_and_links() {
    let n = clean(
        "<Flow title=\"**Money**\" unit=\" $ \" links={[[\"Pay\", \"Budget\", 10], {source: \"Budget\", target: \"Rent\", value: \"7\"}]}/>",
    );
    assert_eq!(
        serde_json::to_string(&n.props).unwrap(),
        r#"{"title":"Money","unit":"$","nodes":[{"name":"Pay","column":0},{"name":"Budget","column":1},{"name":"Rent","column":2}],"links":[{"from":0,"to":1,"value":10},{"from":1,"to":2,"value":7}]}"#
    );
    assert_eq!(n.kids, None);
}

#[test]
fn two_links_with_the_same_ends_add_up() {
    let (n, m) = links(
        "[\"a\", \"b\", 1], [\"b\", \"c\", 5], {from: \" a \", to: \"**b**\", value: 2}, [\"a\", \"b\", 4]",
    );
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    assert_eq!(drawn(&n), ("a:0 b:1 c:2".into(), "a>b=7 b>c=5".into()));
    let (n, _) = links("[\"a\", \"b\", 1e308], [\"a\", \"b\", 1e308]");
    assert_eq!(n.props["links"][0]["value"].as_f64(), Some(f64::MAX));
}

#[test]
fn a_bad_link_is_dropped_with_an_error() {
    for (bad, why) in [
        ("[\"b\", \"b\", 1]", "link 2 goes to itself"),
        ("[\"b\", \" b\", 1]", "link 2 goes to itself"),
        ("[\"b\", \"a\", 1]", "link 2 closes a circle"),
        ("[\"b\", \"x\", 0]", "link 2 needs a value above 0"),
        ("[\"b\", \"x\", -3]", "link 2 needs a value above 0"),
        ("[\"b\", \"x\", null]", "link 2 needs a value above 0"),
        ("[\"b\", \"x\", \"much\"]", "link 2 needs a value above 0"),
        ("[\"b\", \"x\"]", "link 2 needs a value above 0"),
        ("[\"b\"]", "link 2 is not [from, to, value]"),
        ("[\"\", \"x\", 1]", "link 2 is not [from, to, value]"),
        ("{from: \"b\", value: 1}", "link 2 is not [from, to, value]"),
        ("\"b\"", "link 2 is not [from, to, value]"),
        ("7", "link 2 is not [from, to, value]"),
    ] {
        let (n, m) = links(&format!("[\"a\", \"b\", 1], {bad}, [\"b\", \"c\", 1]"));
        assert_eq!(codes(&m), ["prop"], "{bad}");
        assert_eq!(m.errors[0].message, format!("Flow {why}"), "{bad}");
        assert_eq!(
            drawn(&n),
            ("a:0 b:1 c:2".into(), "a>b=1 b>c=1".into()),
            "{bad}: the names of a dropped link are no nodes"
        );
    }
}

#[test]
fn a_circle_over_several_links_is_cut_at_its_last_one() {
    let (n, m) = links(
        "[\"a\", \"b\", 1], [\"b\", \"c\", 1], [\"c\", \"d\", 1], [\"d\", \"a\", 1], [\"d\", \"b\", 1], [\"a\", \"d\", 2]",
    );
    assert_eq!(
        m.errors
            .iter()
            .map(|e| e.message.as_str())
            .collect::<Vec<_>>(),
        ["Flow link 4 closes a circle", "Flow link 5 closes a circle"]
    );
    assert_eq!(
        drawn(&n),
        ("a:0 b:1 c:2 d:3".into(), "a>b=1 b>c=1 c>d=1 a>d=2".into())
    );
}

#[test]
fn a_column_is_the_longest_way_in() {
    // The last links come first, so the columns do not follow the order of the links.
    let (n, m) = links(
        "[\"d\", \"e\", 1], [\"c\", \"d\", 1], [\"b\", \"c\", 1], [\"a\", \"b\", 1], [\"a\", \"e\", 1], [\"x\", \"d\", 1], [\"p\", \"q\", 1]",
    );
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    assert_eq!(drawn(&n).0, "d:3 e:4 c:2 b:1 a:0 x:0 p:0 q:1");
    let mut chain: Vec<String> = (0..23)
        .map(|i| format!("[\"n{i}\", \"n{}\", 1]", i + 1))
        .collect();
    chain.reverse();
    let (n, m) = links(&chain.join(", "));
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    let nodes = n.props["nodes"].as_array().unwrap();
    assert_eq!(nodes.len(), 24);
    for node in nodes {
        assert_eq!(
            node["name"].as_str().unwrap(),
            format!("n{}", node["column"])
        );
    }
}

#[test]
fn a_flow_holds_40_links_and_24_names() {
    let from: Vec<String> = (0..25).map(|i| format!("[\"hub\", \"n{i}\", 1]")).collect();
    let (n, m) = links(&from[..23].join(", "));
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    assert_eq!(n.props["nodes"].as_array().unwrap().len(), 24);
    let (n, m) = links(&format!(
        "{}, [\"hub\", \"n3\", 4], [\"n3\", \"n4\", 1]",
        from.join(", ")
    ));
    assert_eq!(codes(&m), ["limit"], "one error for all that is dropped");
    assert_eq!(n.props["nodes"].as_array().unwrap().len(), 24);
    let ways = n.props["links"].as_array().unwrap();
    assert_eq!(ways.len(), 24, "links between the kept names still come");
    assert_eq!(ways[3]["value"], 5);

    let grid: Vec<String> = (0..7)
        .flat_map(|a| (0..6).map(move |b| format!("[\"a{a}\", \"b{b}\", 1]")))
        .collect();
    let (n, m) = links(&grid[..40].join(", "));
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    assert_eq!(n.props["links"].as_array().unwrap().len(), 40);
    let (n, m) = links(&format!("{}, [\"a0\", \"b0\", 2]", grid.join(", ")));
    assert_eq!(codes(&m), ["limit"]);
    let ways = n.props["links"].as_array().unwrap();
    assert_eq!(ways.len(), 40);
    assert_eq!(ways[0]["value"], 3, "a kept link still adds up");
}

#[test]
fn a_flow_needs_one_good_link() {
    for body in [
        "<Flow/>",
        "<Flow links={[]}/>",
        "<Flow links=\"a to b\"/>",
        "<Flow links={[[\"a\", \"a\", 1]]}/>",
    ] {
        let (n, m) = one(body);
        assert_eq!(n.tag, "Broken", "{body}");
        assert_eq!(n.props["reason"], "Flow needs links");
        assert!(has_error(&m, "required", "Flow needs links"), "{body}");
    }
}

#[test]
fn names_of_a_flow_may_be_numbers() {
    let (n, _) = links("[2024, 2025, 1], [2025, 1500, 1]");
    assert_eq!(drawn(&n).0, "2024:0 2025:1 1,500:2");
}

#[test]
fn a_flow_follows_the_state() {
    let (mut d, _, _) = tree(
        "<State rent={5}/><Slider bind=\"rent\"/><Flow links={[[\"Pay\", \"Rent\", rent], [\"Pay\", \"Food\", 3]]}/>",
    );
    put_in(&mut d, "rent", json!(0), 1.0);
    assert_eq!(
        drawn(&nodes(&d, 0, 0)["2"]),
        ("Pay:0 Food:1".into(), "Pay>Food=3".into())
    );
    put_in(&mut d, "rent", json!(9), 2.0);
    assert_eq!(drawn(&nodes(&d, 0, 0)["2"]).1, "Pay>Rent=9 Pay>Food=3");
    assert!(meta(&d, 0, 0).errors.is_empty());
}

// ---------------------------------------------------------------------------------------------------------------
// Rings, Timeline, Details, Rating, Stat trend

#[test]
fn rings_go_past_their_max() {
    let (_, n, m) = tree(
        "<Rings title=\"Today\"><Ring label=\"Steps\" value={12500} max={10000} unit=\"steps\"/><Ring label=\"Water\" value={-2}/><Ring label=\"Sleep\" value={null} max={8}/></Rings>",
    );
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    assert_eq!(props(node(&n, "0")), json!({"title": "Today"}));
    assert_eq!(
        props(node(&n, "0/0")),
        json!({"label": "Steps", "value": 12500, "max": 10000, "unit": "steps"})
    );
    assert_eq!(
        props(node(&n, "0/1")),
        json!({"label": "Water", "value": 0, "max": 100})
    );
    assert_eq!(
        props(node(&n, "0/2")),
        json!({"label": "Sleep", "value": null, "max": 8})
    );
    let (_, n, m) = tree("<Rings><Ring label=\"a\" value={1} max={0}/></Rings>");
    assert_eq!(node(&n, "0/0").props["max"], 100);
    assert_eq!(m.errors[0].message, "Ring max must be above 0");
}

/// The body with `n` children in a list tag.
fn many(list: &str, child: &str, n: usize) -> String {
    let kids: String = (0..n)
        .map(|i| format!("<{child} title=\"t{i}\" label=\"t{i}\" value={{1}}/>\n"))
        .collect();
    format!("<{list}>\n{kids}</{list}>")
}

#[test]
fn a_list_draws_4_rings_and_50_events() {
    for (list, child, most) in [("Rings", "Ring", 4), ("Timeline", "Event", 50)] {
        let (_, n, m) = tree(&many(list, child, most));
        assert!(m.errors.is_empty(), "{:?}", m.errors);
        assert!(!node(&n, &format!("0/{}", most - 1)).hidden);

        let body = many(list, child, most + 3);
        let (d, n, m) = tree(&body);
        assert_eq!(codes(&m), ["limit"], "one error for all of them");
        assert_eq!(
            m.errors[0].message,
            format!("a {list} has more than {most} parts; the rest are not drawn")
        );
        for i in 0..most + 3 {
            let kid = node(&n, &format!("0/{i}"));
            assert_eq!((kid.tag.as_str(), kid.hidden), (child, i >= most), "{i}");
            assert_eq!(kid.props.is_empty(), i >= most, "{i}");
        }
        let s = ui(&body);
        let (streamed, results) = stream(0, &s, &[s.len() / 2, s.len() - 30, s.len()], true);
        assert_eq!(snap_json(&streamed), snap_json(&d));
        assert_eq!(replay(&results), Client::from_snapshot(&d.snapshot()));
    }
}

#[test]
fn a_timeline_keeps_what_the_model_wrote() {
    let (_, n, m) = tree(
        "<Timeline><Event title=\"Land\" time=\"09:00\" tone=\"good\">Take the **train**.</Event><Event title=\"Rest\" time={2027}/></Timeline>",
    );
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    assert_eq!(props(node(&n, "0")), json!({}));
    assert_eq!(
        props(node(&n, "0/0")),
        json!({"title": "Land", "time": "09:00", "tone": "success"})
    );
    assert_eq!(node(&n, "0/0").text.as_deref(), Some("Take the **train**."));
    assert_eq!(
        props(node(&n, "0/1")),
        json!({"title": "Rest", "time": "2027", "tone": "neutral"})
    );
    assert_eq!(node(&n, "0/1").text.as_deref(), Some(""));
}

#[test]
fn details_hold_parts() {
    let (_, n, m) =
        tree("<Details label=\"More\"><Text>a</Text>loose</Details><Details title=\"b\" open/>");
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    assert_eq!(
        props(node(&n, "0")),
        json!({"label": "More", "open": false})
    );
    assert_eq!(node(&n, "0").kids.as_ref().unwrap(), &["0/0", "0/1"]);
    assert_eq!(props(node(&n, "1")), json!({"label": "b", "open": true}));
}

#[test]
fn a_rating_that_only_shows() {
    for (body, want, errors) in [
        (
            "<Rating value={4.3} label=\"Sora\"/>",
            json!({"value": 4.3, "max": 5, "label": "Sora"}),
            0,
        ),
        ("<Rating value={9}/>", json!({"value": 5, "max": 5}), 0),
        ("<Rating value={-1}/>", json!({"value": 0, "max": 5}), 0),
        (
            "<Rating value={null}/>",
            json!({"value": null, "max": 5}),
            0,
        ),
        (
            "<Rating value=\"7.5\" max={10}/>",
            json!({"value": 7.5, "max": 10}),
            0,
        ),
        (
            "<Rating value={2} max={3}/>",
            json!({"value": 2, "max": 3}),
            0,
        ),
        (
            "<Rating value={2} max={1}/>",
            json!({"value": 2, "max": 3}),
            1,
        ),
        (
            "<Rating value={87} max={100}/>",
            json!({"value": 10, "max": 10}),
            1,
        ),
        (
            "<Rating value={2} max={4.4}/>",
            json!({"value": 2, "max": 4}),
            1,
        ),
        (
            "<Rating value={2} max=\"many\"/>",
            json!({"value": 2, "max": 5}),
            1,
        ),
        (
            "<Rating value={2} bind={7}/>",
            json!({"value": 2, "max": 5}),
            1,
        ),
    ] {
        let (d, n, m) = tree(body);
        assert_eq!(props(node(&n, "0")), want, "{body}");
        assert_eq!(codes(&m), vec!["prop"; errors], "{body}");
        assert!(live(&d, 0, 0).is_none(), "{body} holds no state");
    }
}

#[test]
fn a_rating_that_asks() {
    let (mut d, n, m) =
        tree("<Rating bind=\"hotelStars\" value={3}/><Rating bind=\"b\" max={10} label=\"B\"/>");
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    assert_eq!(
        props(node(&n, "0")),
        json!({"bind": "hotelStars", "label": "Hotel stars", "max": 5})
    );
    assert_eq!(
        props(node(&n, "1")),
        json!({"bind": "b", "label": "B", "max": 10})
    );
    assert_eq!(values(&d), json!({"hotelStars": 0, "b": 0}));
    for (i, (given, want)) in [(4.0, 4), (3.4, 3), (3.5, 4), (9.0, 5), (-2.0, 0)]
        .into_iter()
        .enumerate()
    {
        let r = put_in(&mut d, "hotelStars", json!(given), i as f64 + 1.0);
        assert!(r.refused.is_none(), "{given}");
        assert_eq!(values(&d)["hotelStars"], want, "{given}");
    }
    for bad in [json!("4"), json!(true), json!(null)] {
        let r = put_in(&mut d, "hotelStars", bad, 99.0);
        assert_eq!(r.refused.as_deref(), Some("bad-input"));
    }
    let (d, _, _) = tree("<State a={4.6} b=\"good\"/><Rating bind=\"a\"/><Rating bind=\"b\"/>");
    assert_eq!(values(&d), json!({"a": 5, "b": 0}));
}

#[test]
fn a_stat_has_a_trend() {
    let long = |n: usize| {
        let items: Vec<String> = (0..n).map(|i| i.to_string()).collect();
        format!("[{}]", items.join(", "))
    };
    for (trend, want) in [
        ("[1, 2]".to_string(), Some(json!([1, 2]))),
        (
            "[1.5, null, \"1,200\", -3]".into(),
            Some(json!([1.5, 1200, -3])),
        ),
        (
            long(60),
            Some(Value::Array((0..60).map(|i| json!(i)).collect())),
        ),
        (long(61), None),
        ("[1]".into(), None),
        ("[1, null]".into(), None),
        ("[]".into(), None),
        ("[1, 2, \"up\"]".into(), None),
        ("[1, 2, [3]]".into(), None),
        ("5".into(), None),
        ("\"up\"".into(), None),
    ] {
        let (n, m) = one(&format!(
            "<Stat label=\"a\" value={{1}} trend={{{trend}}}/>"
        ));
        assert_eq!(n.tag, "Stat", "{trend}");
        assert_eq!(n.props.get("trend"), want.as_ref(), "{trend}");
        let errors = vec!["prop"; usize::from(want.is_none())];
        assert_eq!(codes(&m), errors, "{trend}");
    }
    let n = clean("<Stat label=\"a\" value={1} trend={null}/>");
    assert!(!n.props.contains_key("trend"));
}

// ---------------------------------------------------------------------------------------------------------------
// Controls

#[test]
fn a_check_is_true_or_false() {
    let (mut d, n, m) = tree(
        "<State a={true} b=\"yes\"/><Check bind=\"a\"/><Check bind=\"b\"/><Check bind=\"c\"/>",
    );
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    assert_eq!(props(node(&n, "1")), json!({"bind": "a", "label": "A"}));
    assert_eq!(values(&d), json!({"a": true, "b": false, "c": false}));
    put_in(&mut d, "c", json!(true), 1.0);
    assert_eq!(values(&d)["c"], true);
    let r = put_in(&mut d, "c", json!("true"), 2.0);
    assert_eq!(r.refused.as_deref(), Some("bad-input"));
    let (n, _) = one("<Check label=\"no bind\"/>");
    assert_eq!(props(&n), json!({"disabled": true, "label": "no bind"}));
}

#[test]
fn a_date_field_sends_its_good_limits() {
    for (limits, want, errors) in [
        ("", json!({}), 0),
        (
            "min=\"2027-05-01\" max=\"2027-05-31\"",
            json!({"min": "2027-05-01", "max": "2027-05-31"}),
            0,
        ),
        (
            "min=\"2027-05-31\" max=\"2027-05-01\"",
            json!({"min": "2027-05-31", "max": "2027-05-31"}),
            0,
        ),
        (
            "min=\"2027-02-30\" max=\"2027-05-31\"",
            json!({"max": "2027-05-31"}),
            1,
        ),
        ("min={2027} max=\"soon\"", json!({}), 2),
        ("min=\"\" max={null}", json!({}), 0),
    ] {
        let (n, m) = one(&format!("<DateField bind=\"d\" {limits}/>"));
        let mut all = json!({"bind": "d", "label": "D"});
        for (k, v) in want.as_object().unwrap() {
            all[k] = v.clone();
        }
        assert_eq!(props(&n), all, "{limits}");
        assert_eq!(codes(&m), vec!["prop"; errors], "{limits}");
    }
}

#[test]
fn two_dates_that_limit_each_other_settle_on_a_good_pair() {
    let fields = "<DateField bind=\"from\" max={addDays(to, -1)}/><DateField bind=\"to\" min={addDays(from, 1)}/>";
    for (from, to, want) in [
        ("2027-05-05", "2027-05-05", ("2027-05-04", "2027-05-05")),
        ("2027-05-09", "2027-05-05", ("2027-05-04", "2027-05-05")),
        ("2027-05-05", "2027-05-08", ("2027-05-05", "2027-05-08")),
        ("2027-05-05", "", ("2027-05-05", "")),
    ] {
        let (d, _, m) = tree(&format!("<State from=\"{from}\" to=\"{to}\"/>{fields}"));
        assert!(m.errors.is_empty(), "{:?}", m.errors);
        assert_eq!(
            values(&d),
            json!({"from": want.0, "to": want.1}),
            "{from} {to}"
        );
    }
}

#[test]
fn a_held_date_that_was_picked_again_stays() {
    let source = "<State start=\"2027-05-01\" end=\"2027-05-05\"/><DateField bind=\"start\"/><DateField bind=\"end\" min={start}/>";
    for (picks_again, want) in [(true, "2027-05-10"), (false, "2027-05-05")] {
        let (mut d, _, _) = tree(source);
        put_in(&mut d, "start", json!("2027-05-10"), 1.0);
        assert_eq!(values(&d)["end"], "2027-05-10");
        if picks_again {
            put_in(&mut d, "end", json!("2027-05-10"), 2.0);
        }
        put_in(&mut d, "start", json!("2027-05-01"), 3.0);
        assert_eq!(values(&d)["end"], want, "{picks_again}");
    }
}

#[test]
fn the_values_of_a_date_field() {
    let (mut d, _, m) = tree(
        "<State a=\"2027-05-20\" b=\"May 3\" c=\"2026-01-01\" e={null}/><DateField bind=\"a\"/><DateField bind=\"b\"/><DateField bind=\"c\" min={a}/><DateField bind=\"e\" min=\"2027-01-01\"/><DateField bind=\"f\"/>",
    );
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    assert_eq!(
        values(&d),
        json!({"a": "2027-05-20", "b": "", "c": "2027-05-20", "e": "", "f": ""})
    );
    for (i, (given, want)) in [
        ("2028-02-29", "2028-02-29"),
        ("2027-01-01", "2027-05-20"),
        ("", ""),
    ]
    .into_iter()
    .enumerate()
    {
        let r = put_in(&mut d, "c", json!(given), i as f64 + 1.0);
        assert!(r.refused.is_none(), "{given}");
        assert_eq!(values(&d)["c"], want, "{given}");
    }
    for bad in [
        json!("2027-02-29"),
        json!("2027-5-3"),
        json!(5),
        json!(null),
    ] {
        let r = put_in(&mut d, "c", bad.clone(), 99.0);
        assert_eq!(r.refused.as_deref(), Some("bad-input"), "{bad}");
        assert!(r.ops.is_empty() && r.store.is_empty());
    }
    assert_eq!(values(&d)["c"], "");
    put_in(&mut d, "a", json!(""), 100.0);
    assert!(
        meta(&d, 0, 0).errors.is_empty(),
        "a limit that is not picked yet is no error"
    );
}

#[test]
fn a_time_field_takes_the_nearest_step() {
    for (step, want, errors) in [
        ("", 5, 0),
        ("step={1}", 1, 0),
        ("step={5}", 5, 0),
        ("step={10}", 10, 0),
        ("step=\"15\"", 15, 0),
        ("step={30}", 30, 0),
        ("step={60}", 30, 0),
        ("step={0}", 1, 0),
        ("step={-9}", 1, 0),
        ("step={7}", 5, 0),
        ("step={8}", 10, 0),
        ("step={20}", 15, 0),
        ("step={25}", 30, 0),
        ("step={3}", 1, 0),
        ("step={null}", 5, 0),
        ("step=\"often\"", 5, 1),
    ] {
        let (n, m) = one(&format!("<TimeField bind=\"t\" {step}/>"));
        assert_eq!(
            props(&n),
            json!({"bind": "t", "label": "T", "step": want}),
            "{step}"
        );
        assert_eq!(codes(&m), vec!["prop"; errors], "{step}");
    }
}

#[test]
fn the_values_of_a_time_field() {
    let (mut d, _, m) = tree(
        "<State a=\"09:44\" b=\"9 am\"/><TimeField bind=\"a\" step={15}/><TimeField bind=\"b\"/><TimeField bind=\"c\"/>",
    );
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    assert_eq!(values(&d), json!({"a": "09:30", "b": "", "c": ""}));
    for (i, (given, want)) in [
        ("23:59", "23:45"),
        ("", ""),
        ("00:00", "00:00"),
        ("9:15", "09:15"),
    ]
    .into_iter()
    .enumerate()
    {
        let r = put_in(&mut d, "a", json!(given), i as f64 + 1.0);
        assert!(r.refused.is_none(), "{given}");
        assert_eq!(values(&d)["a"], want, "{given}");
    }
    for bad in [json!("24:00"), json!("9:3"), json!(570), json!(null)] {
        let r = put_in(&mut d, "a", bad.clone(), 99.0);
        assert_eq!(r.refused.as_deref(), Some("bad-input"), "{bad}");
    }
}

#[test]
fn stored_values_come_back_through_the_new_controls() {
    let s = ui(
        "<DateField bind=\"d\" max=\"2027-05-31\"/><TimeField bind=\"t\" step={30}/><Rating bind=\"r\"/><Check bind=\"c\"/>",
    );
    let (d, _) = whole(0, &s);
    let key = meta(&d, 0, 0).key.unwrap();
    let reload = |stored: Value| {
        let mut d = docs_with(
            json!({"v": 1, "fences": {key.clone(): {"key": key, "values": stored, "at": 1}}}),
        );
        update(&mut d, text(0, &s, true));
        values(&d)
    };
    let kept = json!({"d": "2027-05-30", "t": "08:30", "r": 4, "c": true});
    assert_eq!(reload(kept.clone()), kept);
    assert_eq!(
        reload(json!({"d": "2027-06-30", "t": "08:59", "r": 40, "c": 1})),
        json!({"d": "2027-05-31", "t": "08:30", "r": 5, "c": false})
    );
    assert_eq!(
        reload(json!({"d": "June", "t": 8, "r": "4", "c": null})),
        json!({"d": "", "t": "", "r": 0, "c": false})
    );
}

// ---------------------------------------------------------------------------------------------------------------
// All of them

#[test]
fn whole_tags_by_other_names() {
    for (word, tag, more) in [
        ("Accordion", "Details", "label=\"a\""),
        ("Collapsible", "Details", "label=\"a\""),
        ("Checkbox", "Check", "bind=\"a\""),
        ("DatePicker", "DateField", "bind=\"a\""),
        ("TimePicker", "TimeField", "bind=\"a\""),
        ("Sankey", "Flow", "links={[[\"a\", \"b\", 1]]}"),
        ("Stars", "Rating", "value={3}"),
    ] {
        for end in ["/>".to_string(), format!("></{word}>")] {
            let (_, n, m) = tree(&format!("<{word} {more}{end}<Badge>x</Badge>"));
            assert!(m.errors.is_empty(), "{word}: {:?}", m.errors);
            assert_eq!(node(&n, "0").tag, tag);
            assert_eq!(node(&n, "1").tag, "Badge", "{word}{end}");
        }
    }
    let (d, _, _) = tree("<Checkbox bind=\"a\"/>");
    assert_eq!(values(&d), json!({"a": false}));
}

#[test]
fn new_parts_need_their_props() {
    for (body, reason) in [
        ("<Rings></Rings>", "Rings needs a Ring"),
        ("<Rings/>", "Rings needs a Ring"),
        ("<Timeline></Timeline>", "Timeline needs an Event"),
        ("<Rings><Ring value={1}/></Rings>", "Ring needs a label"),
        ("<Rings><Ring label=\"a\"/></Rings>", "Ring needs a value"),
        (
            "<Timeline><Event>x</Event></Timeline>",
            "Event needs a title",
        ),
        ("<Details>x</Details>", "Details needs a label"),
        ("<Rating/>", "Rating needs a value or a bind"),
        ("<Rating label=\"a\"/>", "Rating needs a value or a bind"),
    ] {
        let (_, n, m) = tree(body);
        let broken: Vec<&UiNode> = n.values().filter(|n| n.tag == "Broken").collect();
        assert_eq!(broken.len(), 1, "{body}: {n:?}");
        assert_eq!(broken[0].props["reason"], reason, "{body}");
        assert_eq!(codes(&m), ["required"], "{body}");
    }
}

#[test]
fn a_child_outside_its_list_is_a_group() {
    let (_, n, m) = tree(
        "<Ring label=\"a\" value={1}/><Event title=\"b\">kept</Event><Rings><Event title=\"c\"/><Ring label=\"d\" value={1}/></Rings>",
    );
    assert_eq!(node(&n, "0").tag, "Group");
    assert_eq!(node(&n, "1/0").text.as_deref(), Some("kept"));
    assert_eq!(node(&n, "2").kids.as_ref().unwrap(), &["2/0"]);
    assert_eq!(node(&n, "2/0").tag, "Ring");
    assert_eq!(
        m.errors
            .iter()
            .map(|e| e.message.as_str())
            .collect::<Vec<_>>(),
        [
            "<Ring> goes inside <Rings>",
            "<Event> goes inside <Timeline>"
        ]
    );
}

#[test]
fn the_corpus_answer_holds_every_new_part() {
    let s = corpus().into_iter().find(|(n, _)| n == "parts").unwrap().1;
    let (d, _) = whole(1, &s);
    let mut seen: Vec<String> = Vec::new();
    for f in 0..3 {
        assert_eq!(meta(&d, 1, f).status, "settled");
        for n in nodes(&d, 1, f).values() {
            seen.push(n.tag.clone());
            if n.tag == "Chart" {
                seen.push(n.props["kind"].as_str().unwrap().into());
            }
            if n.props.contains_key("trend") {
                seen.push("trend".into());
            }
            if n.tag == "Rating" && n.props.contains_key("bind") {
                seen.push("asks".into());
            }
        }
    }
    for part in [
        "Flow",
        "Rings",
        "Ring",
        "Timeline",
        "Event",
        "Details",
        "Rating",
        "asks",
        "Check",
        "DateField",
        "TimeField",
        "share",
        "radar",
        "funnel",
        "trend",
    ] {
        assert!(seen.iter().any(|t| t == part), "no {part}");
    }
    assert!(!seen.iter().any(|t| t == "Broken"));
    for f in 0..3 {
        assert_eq!(codes(&meta(&d, 1, f)), Vec::<String>::new());
    }
}
