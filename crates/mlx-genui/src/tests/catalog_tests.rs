use super::*;

fn one(body: &str) -> (UiNode, UiFenceMeta) {
    let (_, n, m) = tree(body);
    (node(&n, "0").clone(), m)
}

#[test]
fn defaults() {
    let cases = [
        ("<Card/>", json!({"tone": "neutral"})),
        (
            "<Stack/>",
            json!({"direction": "column", "gap": "m", "align": "start"}),
        ),
        ("<Columns/>", json!({})),
        ("<Text>a</Text>", json!({"muted": false})),
        (
            "<Stat label=\"a\" value={1}/>",
            json!({"label": "a", "value": 1, "tone": "neutral"}),
        ),
        (
            "<Table columns={[\"a\"]}/>",
            json!({"columns": [{"label": "a", "align": "start", "unit": null}], "sort": true}),
        ),
        ("<Badge>a</Badge>", json!({"tone": "neutral"})),
        ("<Callout>a</Callout>", json!({"tone": "info"})),
        ("<Progress value={5}/>", json!({"value": 5, "max": 100})),
        (
            "<Button>a</Button>",
            json!({"tone": "neutral", "send": "a"}),
        ),
        (
            "<Slider bind=\"x\"/>",
            json!({"bind": "x", "label": "X", "min": 0, "max": 100, "step": 1}),
        ),
    ];
    for (body, want) in cases {
        let (n, m) = one(body);
        assert_eq!(props(&n), want, "{body}");
        assert!(m.errors.is_empty(), "{body}: {:?}", m.errors);
    }
}

#[test]
fn enums_and_aliases() {
    let (n, _) = one("<Stack direction=\"horizontal\" gap=\"l\" align=\"center\"/>");
    assert_eq!(
        props(&n),
        json!({"direction": "row", "gap": "l", "align": "center"})
    );
    let (n, _) = one("<Stack direction=\"vertical\"/>");
    assert_eq!(n.props["direction"], "column");
    let (n, m) = one("<Stack direction=\"sideways\" gap=\"xl\"/>");
    assert_eq!(
        props(&n),
        json!({"direction": "column", "gap": "m", "align": "start"})
    );
    assert_eq!(codes(&m), vec!["prop", "prop"]);
    for (kind, want) in [
        ("column", "bar"),
        ("bars", "bar"),
        ("line", "line"),
        ("area", "area"),
    ] {
        let (n, _) = one(&format!(
            "<Chart kind=\"{kind}\" labels={{[\"a\"]}} series={{[{{name: \"s\", values: [1]}}]}}/>"
        ));
        assert_eq!(n.props["kind"], want);
    }
    let (n, m) =
        one("<Chart kind=\"scatter\" labels={[\"a\"]} series={[{name: \"s\", values: [1]}]}/>");
    assert_eq!(n.props["kind"], "bar");
    assert_eq!(codes(&m), vec!["prop"]);
}

#[test]
fn tone_falls_back_to_neutral() {
    let (n, m) = one("<Badge tone=\"violet\">a</Badge>");
    assert_eq!(n.props["tone"], "neutral");
    assert_eq!(codes(&m), vec!["prop"]);
    let (n, _) = one("<Button tone=\"success\">a</Button>");
    assert_eq!(
        n.props["tone"], "neutral",
        "a Button has only neutral, info and danger"
    );
    let (n, _) = one("<Button tone=\"danger\">a</Button>");
    assert_eq!(n.props["tone"], "danger");
}

#[test]
fn numbers_as_strings() {
    let (n, _) = one("<Progress value=\"40\" max=\"80\"/>");
    assert_eq!(props(&n), json!({"value": 40, "max": 80}));
    let (n, _) = one("<Slider bind=\"x\" min=\"1.5\" max=\"9\" step=\"0.5\"/>");
    assert_eq!(n.props["min"], 1.5);
    let (n, _) = one("<Stat label=\"a\" value=\"12.5\"/>");
    assert_eq!(
        n.props["value"], "12.5",
        "Stat keeps a string value as text"
    );
}

#[test]
fn required_props_break_the_part() {
    let cases = [
        "<Stat value={1}/>",
        "<Stat label=\"a\"/>",
        "<Heading></Heading>",
        "<Text/>",
        "<Table/>",
        "<Chart kind=\"bar\" labels={[\"a\"]}/>",
        "<Diff before=\"a\"/>",
        "<Progress/>",
        "<Badge/>",
        "<Callout/>",
        "<KeyValue></KeyValue>",
        "<Steps></Steps>",
        "<Tabs></Tabs>",
        "<Choice></Choice>",
        "<Button/>",
        "<KeyValue><Item>no label</Item></KeyValue>",
        "<Steps><Step>no title</Step></Steps>",
        "<Tabs><Tab>no label</Tab></Tabs>",
        "<Choice><Option/></Choice>",
    ];
    for body in cases {
        let (_, n, m) = tree(body);
        let broken: Vec<&UiNode> = n.values().filter(|n| n.tag == "Broken").collect();
        assert_eq!(broken.len(), 1, "{body}: {n:?}");
        assert!(
            broken[0].props["reason"]
                .as_str()
                .unwrap()
                .contains("needs"),
            "{body}"
        );
        assert!(
            m.errors.iter().any(|e| e.code == "required"),
            "{body}: {:?}",
            m.errors
        );
    }
}

#[test]
fn fallback_props_give_the_main_text() {
    let (n, _) = one("<Heading text=\"Title\"/>");
    assert_eq!(n.text.as_deref(), Some("Title"));
    let (n, _) = one("<Callout title=\"Only\"/>");
    assert_eq!(n.props["title"], "Only");
    let (_, nodes, _) = tree("<KeyValue><Item label=\"a\" value=\"b\"/></KeyValue>");
    assert_eq!(node(&nodes, "0/0").text.as_deref(), Some("b"));
    let (_, nodes, _) = tree("<Choice><Option label=\"Yes\"/></Choice>");
    assert_eq!(node(&nodes, "0/0").text.as_deref(), Some("Yes"));
    assert_eq!(node(&nodes, "0/0").props["send"], "Yes");
}

#[test]
fn rows_pad_and_cut() {
    let (_, n, _) = tree(
        "<Table columns={[\"a\", \"b\", \"c\"]}><Row cells={[1]}/><Row cells={[1, 2, 3, 4]}/><Row cells={[\"x\", null, true]} tone=\"danger\"/></Table>",
    );
    assert_eq!(node(&n, "0/0").props["cells"], json!([1, null, null]));
    assert_eq!(node(&n, "0/1").props["cells"], json!([1, 2, 3]));
    assert_eq!(node(&n, "0/2").props["tone"], "danger");
}

#[test]
fn column_align() {
    let (_, n, _) = tree(
        "<Table columns={[\"Name\", {label: \"Price\", unit: \"$\"}, {label: \"Note\", align: \"center\"}, \"Mixed\"]}>\
         <Row cells={[\"a\", 1, \"x\", 1]}/><Row cells={[\"b\", null, \"y\", \"two\"]}/></Table>",
    );
    assert_eq!(
        node(&n, "0").props["columns"],
        json!([
            {"label": "Name", "align": "start", "unit": null},
            {"label": "Price", "align": "end", "unit": "$"},
            {"label": "Note", "align": "center", "unit": null},
            {"label": "Mixed", "align": "start", "unit": null}
        ])
    );
}

#[test]
fn column_align_follows_streamed_rows() {
    let mut d = docs();
    update(
        &mut d,
        text(
            0,
            "```ui\n<Table columns={[\"a\"]}>\n<Row cells={[1]}/>\n",
            false,
        ),
    );
    assert_eq!(nodes(&d, 0, 0)["0"].props["columns"][0]["align"], "end");
    update(&mut d, append(0, "<Row cells={[\"x\"]}/>\n", false));
    assert_eq!(nodes(&d, 0, 0)["0"].props["columns"][0]["align"], "start");
}

#[test]
fn chart_caps_and_padding() {
    let labels: Vec<String> = (0..600).map(|i| format!("\"l{i}\"")).collect();
    let series: Vec<String> = (0..10)
        .map(|i| format!("{{name: \"s{i}\", values: [1, 2]}}"))
        .collect();
    let (n, m) = one(&format!(
        "<Chart kind=\"line\" labels={{[{}]}} series={{[{}]}}/>",
        labels.join(","),
        series.join(",")
    ));
    assert_eq!(n.props["labels"].as_array().unwrap().len(), 500);
    let s = n.props["series"].as_array().unwrap();
    assert_eq!(s.len(), 8);
    assert_eq!(s[0]["values"].as_array().unwrap().len(), 500);
    assert_eq!(s[0]["values"][2], Value::Null);
    assert_eq!(m.errors.iter().filter(|e| e.code == "limit").count(), 2);
}

#[test]
fn progress_clamps() {
    let (n, _) = one("<Progress value={-5}/>");
    assert_eq!(n.props["value"], 0);
    let (n, _) = one("<Progress value={7} max={5}/>");
    assert_eq!(n.props["value"], 5);
}

#[test]
fn diff_sends_segments_only() {
    let (n, _) = one("<Diff before=\"a b c\" after=\"a x c\"/>");
    assert_eq!(
        props(&n),
        json!({"segments": [{"op": "same", "text": "a "}, {"op": "del", "text": "b"}, {"op": "add", "text": "x"}, {"op": "same", "text": " c"}]})
    );
}

#[test]
fn inline_marks() {
    let (n, _) = one("<Text>**bold** and ![a cat](https://x/c.png) and [link](https://x)</Text>");
    assert_eq!(
        n.text.as_deref(),
        Some("**bold** and a cat and [link](https://x)")
    );
    let (n, _) =
        one("<Heading>**Bold** _it_ `code` ~~gone~~ snake_case_name [link](https://x)</Heading>");
    assert_eq!(
        n.text.as_deref(),
        Some("Bold it code gone snake_case_name link")
    );
}

#[test]
fn step_status() {
    let (_, n, _) = tree(
        "<Steps><Step title=\"a\"/><Step title=\"b\" status=\"done\">detail</Step><Step title=\"c\" status=\"later\"/></Steps>",
    );
    assert_eq!(
        props(node(&n, "0/0")),
        json!({"title": "a", "status": "todo"})
    );
    assert_eq!(node(&n, "0/1").text.as_deref(), Some("detail"));
    assert_eq!(node(&n, "0/2").props["status"], "todo");
}

#[test]
fn child_only_tags_outside_their_parent_are_groups() {
    let (_, n, m) = tree(
        "<Row cells={[1]}/><Tab label=\"a\"><Text>kept</Text></Tab><Option>text</Option><Row><Stat label=\"a\" value={1}/></Row>",
    );
    for id in ["0", "1", "2", "3"] {
        assert_eq!(node(&n, id).tag, "Group", "{id}");
    }
    assert_eq!(node(&n, "1").kids.as_ref().unwrap(), &vec!["1/0"]);
    assert_eq!(node(&n, "2/0").text.as_deref(), Some("text"));
    assert_eq!(node(&n, "3/0").tag, "Stat");
    let errors: Vec<&str> = m.errors.iter().map(|e| e.message.as_str()).collect();
    assert_eq!(
        errors,
        [
            "<Row> goes inside <Table>",
            "<Tab> goes inside <Tabs>",
            "<Option> goes inside <Choice>",
            "<Row> goes inside <Table>"
        ]
    );
}

#[test]
fn list_tags_keep_only_their_child_tag() {
    let (_, n, _) = tree("<KeyValue><Text>no</Text><Item label=\"a\">b</Item>loose</KeyValue>");
    assert_eq!(node(&n, "0").kids.as_ref().unwrap(), &vec!["0/0"]);
}

#[test]
fn options_normalize() {
    let (n, _) = one(
        "<Select bind=\"s\" options={[\"a\", {label: \"B\", value: 2}, {label: \"C\", value: true}]}/>",
    );
    assert_eq!(
        n.props["options"],
        json!([{"label": "a", "value": "a"}, {"label": "B", "value": 2}, {"label": "C", "value": true}])
    );
    let (n, m) = one("<Select bind=\"s\"/>");
    assert_eq!(n.props["disabled"], true, "{m:?}");
    let (n, _) = one("<Toggle label=\"no bind\"/>");
    assert_eq!(n.props["disabled"], true);
}
