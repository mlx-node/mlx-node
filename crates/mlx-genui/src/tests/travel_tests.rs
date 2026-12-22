//! `Route`, `Cover`, `MapLink`, `Ticket`, `Forecast`, the day of a `Tab` and the parts in an `Event`.

use serde_json::json;

use super::parts_tests::put_in;
use super::*;
use crate::route::position;

fn clean(body: &str) -> HashMap<String, UiNode> {
    let (_, n, m) = tree(body);
    assert!(m.errors.is_empty(), "{body}: {:?}", m.errors);
    n
}

fn points(route: &UiNode) -> Vec<(f64, f64)> {
    let read = |p: &Value, k: &str| p[k].as_f64().unwrap();
    let places = route.props["places"].as_array().unwrap();
    places
        .iter()
        .map(|p| (read(p, "x"), read(p, "y")))
        .collect()
}

const LAKE: &str = r#"<Route title="Lake loop" areas={[{kind: "water", name: "Blue Lake", shape: [[35.236, 24.0], [35.2, 24.03], [35.19, 24.0]]}]}>
  <Stop name="North Pier" at={[35.2367, 24.0133]} time="09:00">First.</Stop>
  <Stop name="Hill Top" at={[35.2437, 24.0197]} by="ropeway" leg="20 min" time="09:20" end="10:30"><Callout>Eggs</Callout></Stop>
  <Stop name="north pier " by="cable car" leg="20 min"/>
  <Stop name="South Pier" at="35.2004, 24.0290" by="boat" place="South Pier Harbor"/>
</Route>"#;

#[test]
fn a_route_places_its_stops() {
    let n = clean(LAKE);
    let route = node(&n, "0");
    assert_eq!(
        route.props["stops"],
        json!([
            {"id": "0/0", "place": 0}, {"id": "0/1", "place": 1},
            {"id": "0/2", "place": 0}, {"id": "0/3", "place": 2},
        ])
    );
    let names: Vec<&str> = route.props["places"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["North Pier", "Hill Top", "South Pier"]);
    let p = points(route);
    // Hill Top is north and east of North Pier, South Pier south and east of both.
    assert!(p[1].1 < p[0].1 && p[1].0 > p[0].0 && p[2].1 > p[0].1 && p[2].0 > p[1].0);
    let height = route.props["height"].as_f64().unwrap();
    assert!((0.42..=0.72).contains(&height));
    assert!(
        p.iter()
            .all(|p| (0.05..=0.95).contains(&p.0) && (0.05..height).contains(&p.1))
    );
    let area = &route.props["areas"][0];
    assert_eq!(
        (&area["kind"], &area["name"]),
        (&json!("water"), &json!("Blue Lake"))
    );
    assert_eq!(area["shape"].as_array().unwrap().len(), 3);

    assert_eq!(
        props(node(&n, "0/1")),
        json!({"name": "Hill Top", "time": "09:20–10:30", "by": "cablecar", "leg": "20 min", "tone": "neutral", "find": "Hill Top"})
    );
    assert_eq!(node(&n, "0/1").kids, Some(vec!["0/1/0".into()]));
    assert_eq!(node(&n, "0/3").props["find"], "South Pier Harbor");
    assert_eq!(node(&n, "0/3").props["by"], "ship");
}

#[test]
fn near_places_are_moved_apart_and_a_place_with_no_position_stands_between() {
    let stops: String = (0..12)
        .map(|i| {
            format!(
                "<Stop name=\"s{i}\" at={{[35.69, {}]}}/>",
                24.7 + f64::from(i % 3) * 1e-6
            )
        })
        .collect();
    let far = "<Stop name=\"far\" at={[35.2, 24.0]}/>";
    let n = clean(&format!("<Route>{stops}{far}</Route>"));
    let p = points(node(&n, "0"));
    for a in 0..p.len() {
        for b in a + 1..p.len() {
            let d = (p[a].0 - p[b].0).hypot(p[a].1 - p[b].1);
            assert!(d > 0.07, "{a} and {b}: {d}");
        }
    }
    let n = clean(
        "<Route><Stop name=\"a\" at={[0.1, 10]}/><Stop name=\"b\"/><Stop name=\"c\" at={[0.1, 12]}/></Route>",
    );
    let p = points(node(&n, "0"));
    assert!((p[1].0 - 0.5).abs() < 0.01 && p[0].0 < p[1].0 && p[1].0 < p[2].0);
    // Over the date line the short way.
    let n = clean(
        "<Route><Stop name=\"Suva\" at={[-18.1, 178.4]}/><Stop name=\"Apia\" at={[-13.8, -171.8]}/></Route>",
    );
    let p = points(node(&n, "0"));
    assert!(p[0].0 < p[1].0);
}

#[test]
fn a_route_without_positions_has_no_map() {
    for body in [
        "<Route><Stop name=\"a\"/><Stop name=\"b\" by=\"walk\"/></Route>",
        "<Route><Stop name=\"a\" at={[35, 24]}/><Stop name=\"b\"/></Route>",
        "<Route><Stop name=\"a\" at={[0, 0]}/><Stop name=\"b\" at={[0, 0]}/></Route>",
    ] {
        let (_, n, _) = tree(body);
        let route = node(&n, "0");
        assert_eq!(route.props.get("height"), None, "{body}");
        assert_eq!(route.props["places"], json!([{"name": "a"}, {"name": "b"}]));
    }
    let (_, _, m) = tree("<Route><Stop name=\"a\" at=\"the lake\"/><Stop/></Route>");
    assert_eq!(codes(&m), ["prop", "required"]);
    let (_, _, m) = tree("<Route></Route>");
    assert_eq!(codes(&m), ["required"]);
}

#[test]
fn a_place_with_no_position_stands_on_the_way_that_goes_there() {
    let n = clean(
        r#"<Route><Stop name="Hotel" at={[35, 24]}/><Stop name="Museum" at={[35, 24.4]}/><Stop name="Hotel"/><Stop name="Cafe"/><Stop name="Station" at={[35.2, 24]}/></Route>"#,
    );
    let points = points(node(&n, "0"));
    let (hotel, cafe, station) = (points[0], points[2], points[3]);
    assert!((cafe.0 - hotel.0).abs() < 1e-3 && (station.0 - hotel.0).abs() < 1e-3);
    assert!((cafe.1 - (hotel.1 + station.1) / 2.0).abs() < 2e-3);
}

#[test]
fn both_sides_of_the_date_line_are_one_place() {
    let n =
        clean(r#"<Route><Stop name="A" at={[60, 180]}/><Stop name="B" at={[60, -180]}/></Route>"#);
    let route = node(&n, "0");
    assert!(route.props.get("height").is_none());
    assert_eq!(route.props["places"], json!([{"name": "A"}, {"name": "B"}]));
}

#[test]
fn a_booking_code_is_no_amount() {
    let n = clean(r#"<Ticket title="Train" code={1234567}/><Ticket title="Ship" code="1,2"/>"#);
    let codes: Vec<&Value> = n.values().filter_map(|n| n.props.get("code")).collect();
    assert_eq!(codes.len(), 2);
    assert!(codes.contains(&&json!("1234567")) && codes.contains(&&json!("1,2")));
}

#[test]
fn a_position_is_read_in_the_common_forms() {
    for (v, want) in [
        (json!([35.2, 120.0]), Some((35.2, 120.0))),
        (json!([120.0, 35.2]), Some((35.2, 120.0))),
        (json!(["35.2", "120"]), Some((35.2, 120.0))),
        (json!({"lat": 35.2, "lng": 120}), Some((35.2, 120.0))),
        (
            json!({"latitude": 35.2, "longitude": 120}),
            Some((35.2, 120.0)),
        ),
        (json!("35.2, 120"), Some((35.2, 120.0))),
        (json!([95, 200]), None),
        (json!([35.2]), None),
        (json!("Tokyo"), None),
        (json!(null), None),
    ] {
        assert_eq!(position(&v), want, "{v}");
    }
}

#[test]
fn a_hidden_stop_leaves_the_map() {
    let body = "<State ship={true}/><Toggle bind=\"ship\"/><Route><Stop name=\"a\" at={[1, 1]}/><Stop name=\"b\" when={ship} at={[2, 2]}/><Stop name=\"c\" at={[3, 3]}/></Route>";
    let (mut d, n, _) = tree(body);
    let route = n.values().find(|n| n.tag == "Route").unwrap().clone();
    assert_eq!(route.props["places"].as_array().unwrap().len(), 3);
    put_in(&mut d, "ship", json!(false), 1.0);
    let after = nodes(&d, 0, 0);
    let places = after[&route.id].props["places"].as_array().unwrap().clone();
    assert_eq!(places.len(), 2);
}

#[test]
fn a_view_names_what_its_expressions_read() {
    let (_, _, m) = tree(
        "<State a={1} b={2}/><Slider bind=\"a\"/><Check bind=\"c\" label=\"c\"/><Check bind=\"d\" label=\"d\"/><Text when={d}>{a * 2}</Text>",
    );
    assert_eq!(m.reads, ["a", "d"]);
    let mut d = docs();
    update(&mut d, text(0, "```ui\n<Text>{a}</Text>", false));
    assert!(meta(&d, 0, 0).reads.is_empty());
}

#[test]
fn an_event_holds_parts_after_its_text() {
    let n = clean(
        "<Timeline><Event time=\"13:00\" end=\"15:45\" title=\"Walk\" by=\"hike\" tone=\"warning\">Leave **on time**. <Text>Bring a lamp.</Text><Callout tone=\"danger\">Sunset 18:20</Callout>Then rest.<Steps><Step title=\"a\"/></Steps></Event><Event title=\"Rest\" by=\"magic\">Hot spring</Event></Timeline>",
    );
    let e = node(&n, "0/0");
    assert_eq!(
        props(e),
        json!({"title": "Walk", "time": "13:00–15:45", "by": "walk", "tone": "warning"})
    );
    assert_eq!(
        e.text.as_deref(),
        Some("Leave **on time**. Bring a lamp.\n\nThen rest.")
    );
    assert_eq!(e.kids, Some(vec!["0/0/0".into(), "0/0/1".into()]));
    assert_eq!(node(&n, "0/0/0").tag, "Callout");
    assert_eq!(node(&n, "0/0/1").kids, Some(vec!["0/0/1/0".into()]));
    let e = node(&n, "0/1");
    assert_eq!(props(e), json!({"title": "Rest", "tone": "neutral"}));
    assert_eq!((e.text.as_deref(), &e.kids), (Some("Hot spring"), &None));
}

#[test]
fn a_tab_has_a_day_and_can_start_open() {
    let n = clean(
        "<Tabs><Tab label=\"a\" date=\"2027-03-04\"/><Tab label=\"b\" date=\"2027-03-05\" open/></Tabs>",
    );
    assert_eq!(
        props(node(&n, "0/0")),
        json!({"label": "a", "date": "2027-03-04"})
    );
    assert_eq!(
        props(node(&n, "0/1")),
        json!({"label": "b", "date": "2027-03-05", "open": true})
    );
    let (_, _, m) = tree("<Tabs><Tab label=\"a\" date=\"Mar 4\"/></Tabs>");
    assert_eq!(codes(&m), ["prop"]);
}

#[test]
fn the_small_travel_parts() {
    let n = clean(
        "<Cover title=\"Lisbon\" subtitle=\"3 days\" tone=\"info\"><Badge>2 people</Badge></Cover>\
<MapLink place=\"Baker's Corner\"/><MapLink>Kinkaku-ji</MapLink><MapLink place=\"Nijo Castle\">Find it</MapLink>\
<Ticket kind=\"stay\" title=\"Hotel\" code=\"RM-20417\" time=\"Mar 4\" end=\"Mar 6\"><Item label=\"Room\">Twin</Item></Ticket><Ticket title=\"Pass\"/>\
<Forecast title=\"Hills\" unit=\"°C\"><Day label=\"Wed\" sky=\"Snowy\" low={-3} high={4} rain={160}/><Day label=\"Thu\" sky=\"frogs\"/></Forecast>",
    );
    assert_eq!(
        props(node(&n, "0")),
        json!({"title": "Lisbon", "subtitle": "3 days", "tone": "info"})
    );
    assert_eq!(node(&n, "0").kids, Some(vec!["0/0".into()]));
    assert_eq!(props(node(&n, "1")), json!({"find": "Baker's Corner"}));
    assert_eq!(node(&n, "2").props["find"], "Kinkaku-ji");
    assert_eq!(node(&n, "3").text.as_deref(), Some("Find it"));
    assert_eq!(
        props(node(&n, "4")),
        json!({"kind": "hotel", "title": "Hotel", "code": "RM-20417", "time": "Mar 4–Mar 6"})
    );
    assert_eq!(node(&n, "4/0").tag, "Item");
    assert_eq!(
        props(node(&n, "5")),
        json!({"kind": "pass", "title": "Pass"})
    );
    assert_eq!(
        props(node(&n, "6/0")),
        json!({"label": "Wed", "sky": "snow", "low": -3, "high": 4, "rain": 100})
    );
    assert_eq!(props(node(&n, "6/1")), json!({"label": "Thu"}));
}

#[test]
fn a_view_opened_twice_draws_no_fence_mark() {
    let want = clean("<Text>One</Text>\n<Text>Two</Text>");
    let s = "```ui\n<Text>One</Text>\n\n```ui\n<Text>Two</Text>\n```";
    let (d, _) = whole(0, s);
    assert_eq!(nodes(&d, 0, 0), want);
    for at in 1..s.len() {
        let (split, _) = stream(0, s, &[at, s.len()], true);
        assert_eq!(split.snapshot(), d.snapshot(), "split at {at}");
    }
    let n = clean("<Text>Run `ls` and\n```sh\nnow</Text>");
    assert_eq!(
        node(&n, "0").text.as_deref(),
        Some("Run `ls` and ```sh now")
    );
}

#[test]
fn every_split_gives_the_same_route() {
    every_split(&format!(
        "{LAKE}\n<Timeline><Event title=\"a\">Text <Callout>b</Callout> c</Event></Timeline>"
    ));
}

fn every_split(body: &str) {
    let s = ui(body);
    let (want, _) = whole(0, &s);
    for at in (1..s.len()).filter(|&at| s.is_char_boundary(at)) {
        let (d, r) = stream(0, &s, &[at, s.len()], true);
        assert_eq!(d.snapshot(), want.snapshot(), "split at {at}");
        assert_eq!(
            replay(&r),
            Client::from_snapshot(&d.snapshot()),
            "split at {at}"
        );
    }
}

#[test]
fn areas_in_a_stop_are_areas_of_the_route() {
    let area =
        r#"{kind: "park", name: "Garden", shape: [[35.236, 24.0], [35.2, 24.03], [35.19, 24.0]]}"#;
    let body = format!(
        "<Route>\n<Stop name=\"A\" at={{[35.2, 24.0]}}>Up the hill.\n  areas={{[{area}]}}\n</Stop>\n\
         <Stop name=\"B\" at={{[35.3, 24.1]}}><Callout>Eggs</Callout>\n areas={{{area}}} Then down.</Stop>\n\
         <Stop name=\"C\" at={{[35.1, 24.1]}} areas={{[{area}]}}/></Route>"
    );
    let n = clean(&body);
    let areas = node(&n, "0").props["areas"].as_array().unwrap();
    assert_eq!(areas.len(), 3);
    assert!(areas.iter().all(|a| a["name"] == "Garden"));
    assert_eq!(node(&n, "0/0/0").text.as_deref(), Some("Up the hill."));
    assert_eq!(node(&n, "0/1/1").text.as_deref(), Some("Then down."));

    let only = clean(&format!(
        "<Route><Stop name=\"A\" at={{[35.2, 24.0]}}><Badge>Hi</Badge>areas={{[{area}]}}</Stop></Route>"
    ));
    assert!(node(&only, "0/0/1").hidden);
    let gone = clean(&format!(
        "<Route><Stop name=\"A\" at={{[35.2, 24.0]}} when={{false}} areas={{[{area}]}}/><Stop name=\"B\"/></Route>"
    ));
    assert_eq!(node(&gone, "0").props.get("areas"), None);
    let other = clean("<Route><Stop name=\"A\">subareas={3}</Stop></Route><Text>areas={3}</Text>");
    assert_eq!(node(&other, "0/0/0").text.as_deref(), Some("subareas=3"));
    assert_eq!(node(&other, "1").text.as_deref(), Some("areas=3"));
    every_split(&body);
}
