//! Calendar math, the date functions of expressions, and the values of `DateField` and `TimeField`.

use super::*;
use crate::catalog::{ControlSpec, fix_value};
use crate::date::{parse_date, parse_time, print_date, print_time, show_date, show_weekday};
use crate::expr::{self, NoScope};

fn ev(src: &str) -> (Value, Vec<String>) {
    let e = expr::parse(src).unwrap_or_else(|e| panic!("{src}: {e:?}"));
    let (v, errors) = expr::eval(&e, &NoScope);
    (v, errors.iter().map(|e| e.code.to_string()).collect())
}

fn good(src: &str) -> Value {
    let (v, errors) = ev(src);
    assert!(errors.is_empty(), "{src}: {errors:?}");
    v
}

fn fails(src: &str) {
    assert_eq!(ev(src), (Value::Null, vec!["expr".to_string()]), "{src}");
}

#[test]
fn every_day_of_the_calendar_reads_back() {
    let first = parse_date("0001-01-01").unwrap();
    let last = parse_date("9999-12-31").unwrap();
    assert_eq!(last - first, 3_652_058);
    assert_eq!(parse_date("1970-01-01"), Some(0));
    let mut before = String::new();
    for day in first..=last {
        let text = print_date(day).unwrap();
        assert!(text > before, "{text} sorts after {before}");
        assert_eq!(parse_date(&text), Some(day), "{text}");
        before = text;
    }
    assert_eq!(print_date(first - 1), None);
    assert_eq!(print_date(last + 1), None);
}

#[test]
fn only_real_days_in_one_form() {
    for ok in ["2028-02-29", "2000-02-29", "2027-12-31", "0004-02-29"] {
        assert!(parse_date(ok).is_some(), "{ok}");
    }
    for bad in [
        "",
        "2027-02-29",
        "1900-02-29",
        "2027-02-30",
        "2027-04-31",
        "2027-13-01",
        "2027-00-10",
        "2027-01-00",
        "2027-01-32",
        "0000-01-01",
        "2027-1-5",
        "27-01-05",
        "2027/01/05",
        "2027-01-05T10:00",
        " 2027-01-5",
        "+027-01-05",
        "2027-01-0é",
        "tomorrow",
    ] {
        assert_eq!(parse_date(bad), None, "{bad:?}");
    }
}

#[test]
fn times_of_a_24_hour_clock() {
    for (text, minutes) in [("00:00", 0), ("09:30", 570), ("23:59", 1439)] {
        assert_eq!(parse_time(text), Some(minutes));
        assert_eq!(print_time(minutes), text);
    }
    assert_eq!(parse_time("9:30"), Some(570));
    for bad in [
        "", ":30", "009:30", "24:00", "12:60", "12.30", "12:3", "12:300", "1é:0", "noon",
    ] {
        assert_eq!(parse_time(bad), None, "{bad:?}");
    }
}

#[test]
fn days_between_two_dates() {
    for (a, b, want) in [
        ("2027-01-05", "2027-01-05", 0),
        ("2027-12-31", "2028-01-01", 1),
        ("2028-02-28", "2028-03-01", 2),
        ("2027-02-28", "2027-03-01", 1),
        ("2027-03-01", "2027-02-01", -28),
        ("2000-01-01", "2100-01-01", 36_525),
        ("0001-01-01", "9999-12-31", 3_652_058),
    ] {
        assert_eq!(good(&format!("days('{a}', '{b}')")), json!(want), "{a} {b}");
    }
    for bad in [
        "days('2027-01-05', '2027-02-30')",
        "days('2027-01-05')",
        "days()",
        "days(1, 2)",
        "days(null, '2027-01-05')",
    ] {
        fails(bad);
    }
}

#[test]
fn a_date_some_days_later() {
    for (a, n, want) in [
        ("2027-01-05", "0", "2027-01-05"),
        ("2027-12-31", "1", "2028-01-01"),
        ("2028-01-01", "-1", "2027-12-31"),
        ("2028-02-28", "1", "2028-02-29"),
        ("2027-02-28", "1", "2027-03-01"),
        ("2027-01-05", "'7'", "2027-01-12"),
        ("0001-01-01", "3652058", "9999-12-31"),
        ("0001-01-02", "-1", "0001-01-01"),
    ] {
        assert_eq!(
            good(&format!("addDays('{a}', {n})")),
            json!(want),
            "{a} {n}"
        );
    }
    for bad in [
        "addDays('9999-12-31', 1)",
        "addDays('0001-01-01', -1)",
        "addDays('2027-01-05', 1e300)",
        "addDays('2027-01-05', -1e18)",
        "addDays('2027-01-05', 1.5)",
        "addDays('2027-01-05', 'x')",
        "addDays('2027-01-05')",
        "addDays('2027-02-30', 3)",
        "addDays(5, 3)",
    ] {
        fails(bad);
    }
}

#[test]
fn dates_as_a_person_reads_them() {
    for (date, day, long) in [
        ("2027-01-05", "Tue", "Jan 5, 2027"),
        ("2028-02-29", "Tue", "Feb 29, 2028"),
        ("1970-01-01", "Thu", "Jan 1, 1970"),
        ("1969-12-31", "Wed", "Dec 31, 1969"),
        ("0001-01-01", "Mon", "Jan 1, 1"),
        ("9999-12-31", "Fri", "Dec 31, 9999"),
    ] {
        assert_eq!(good(&format!("format('{date}', 'date')")), json!(long));
        assert_eq!(good(&format!("format('{date}', 'weekday')")), json!(day));
        let days = parse_date(date).unwrap();
        assert_eq!((show_date(days).as_str(), show_weekday(days)), (long, day));
    }
    for kind in ["date", "weekday"] {
        assert_eq!(good(&format!("format('', '{kind}')")), json!(null));
        assert_eq!(
            good(&format!("format('Feb 29, 2028', '{kind}')")),
            good(&format!("format('2028-02-29', '{kind}')"))
        );
        assert_eq!(
            good(&format!("format('Feb 30, 2027', '{kind}')")),
            json!("Feb 30, 2027")
        );
        assert_eq!(good(&format!("format(null, '{kind}')")), json!(""));
        assert_eq!(good(&format!("format('soon', '{kind}')")), json!("soon"));
        assert_eq!(
            good(&format!("format('2027-02-30', '{kind}')")),
            json!("2027-02-30")
        );
        assert_eq!(good(&format!("format(1200, '{kind}')")), json!("1,200"));
    }
    assert_eq!(good("format('2027-01-05', 'number')"), json!("2027-01-05"));
}

#[test]
fn dates_compare_as_text() {
    assert_eq!(good("'2027-01-05' < '2027-01-06'"), json!(true));
    assert_eq!(good("'2027-12-31' < '2028-01-01'"), json!(true));
    assert_eq!(good("'0999-01-01' > '1000-01-01'"), json!(false));
    assert_eq!(good("'' < '2027-01-05'"), json!(true));
}

#[test]
fn a_state_may_have_the_name_of_a_function() {
    let (_, n, m) = tree("<State days={3} minutes={4}/><Text>{days * minutes}</Text>");
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    assert_eq!(node(&n, "1").text.as_deref(), Some("12"));
}

#[test]
fn a_view_with_no_date_yet_shows_a_dash() {
    let (_, n, m) = tree(
        "<State from=\"2027-01-05\" to=\"\"/><Stat label=\"Nights\" value={days(from, to)}/><Text>{format(to, \"date\")}</Text>",
    );
    assert_eq!(node(&n, "1").props["value"], "—");
    assert!(m.errors.is_empty(), "{:?}", m.errors);
    assert!(node(&n, "2").hidden);
}

#[test]
fn what_nobody_picked_yet_is_no_error() {
    for quiet in [
        "days('', '2027-01-05')",
        "days('2027-01-05', '')",
        "days('', '2027-01-05') * 120",
        "addDays('', 3)",
        "format(addDays('', 3), 'date')",
        "format(days('', '2027-01-05') * 120, 'currency', 'USD')",
        "minutes('', '09:30')",
        "addMinutes('', 5)",
        "round(minutes('09:30', '') / 60, 1)",
    ] {
        assert_eq!(good(quiet), json!(null), "{quiet}");
    }
    assert_eq!(
        good("'' ? days('', '') : 'Pick a date'"),
        json!("Pick a date")
    );
    fails("days('soon', '2027-01-05')");
}

#[test]
fn times_past_midnight() {
    for (time, n, want) in [
        ("07:00", "-480", "23:00"),
        ("07:30", "-7.5 * 60", "00:00"),
        ("23:59", "1", "00:00"),
        ("00:00", "-1", "23:59"),
        ("9:30", "'45'", "10:15"),
        ("12:00", "100.4", "13:40"),
        ("12:00", "1440 * 3", "12:00"),
    ] {
        assert_eq!(
            good(&format!("addMinutes('{time}', {n})")),
            json!(want),
            "{time} {n}"
        );
    }
    for (a, b, want) in [
        ("23:00", "07:00", 480),
        ("09:30", "10:15", 45),
        ("10:15", "09:30", 1395),
        ("08:00", "8:00", 0),
    ] {
        assert_eq!(
            good(&format!("minutes('{a}', '{b}')")),
            json!(want),
            "{a} {b}"
        );
    }
    for bad in [
        "addMinutes('24:00', 5)",
        "addMinutes('09:30')",
        "addMinutes('09:30', 'x')",
        "addMinutes('09:30', 1e10)",
        "addMinutes(570, 5)",
        "minutes('09:30')",
        "minutes('09:30', 'noon')",
        "minutes(1, 2)",
    ] {
        fails(bad);
    }
}

fn date(min: Option<&str>, max: Option<&str>) -> ControlSpec {
    ControlSpec::Date {
        min: min.map(Into::into),
        max: max.map(Into::into),
    }
}

/// What the control keeps, and that it keeps it again.
fn kept(spec: &ControlSpec, v: Value) -> Option<Value> {
    let first = fix_value(spec, &v)?;
    assert_eq!(fix_value(spec, &first).as_ref(), Some(&first), "{v}");
    Some(first)
}

#[test]
fn a_date_stays_in_its_limits() {
    let may = date(Some("2027-05-01"), Some("2027-05-31"));
    for (given, want) in [
        ("2027-05-01", "2027-05-01"),
        ("2027-05-17", "2027-05-17"),
        ("2027-05-31", "2027-05-31"),
        ("2027-04-30", "2027-05-01"),
        ("2028-01-01", "2027-05-31"),
        ("0001-01-01", "2027-05-01"),
        ("", ""),
    ] {
        assert_eq!(kept(&may, json!(given)), Some(json!(want)), "{given}");
    }
    let open = date(None, None);
    assert_eq!(kept(&open, json!("9999-12-31")), Some(json!("9999-12-31")));
    assert_eq!(
        kept(&date(Some("2027-05-01"), None), json!("2026-01-01")),
        Some(json!("2027-05-01"))
    );
    for bad in [
        json!("2027-02-29"),
        json!("5 May"),
        json!(20270505),
        json!(null),
        json!(true),
        json!(["2027-05-05"]),
    ] {
        assert_eq!(fix_value(&may, &bad), None, "{bad}");
    }
}

#[test]
fn a_time_goes_down_to_its_step() {
    for (step, given, want) in [
        (1, "09:07", "09:07"),
        (5, "09:07", "09:05"),
        (5, "09:09", "09:05"),
        (10, "23:59", "23:50"),
        (15, "09:14", "09:00"),
        (15, "09:45", "09:45"),
        (30, "00:29", "00:00"),
        (30, "23:59", "23:30"),
        (5, "9:07", "09:05"),
        (30, "", ""),
    ] {
        assert_eq!(
            kept(&ControlSpec::Time { step }, json!(given)),
            Some(json!(want)),
            "{given} by {step}"
        );
    }
    for bad in [json!("24:00"), json!("9:0"), json!(900), json!(null)] {
        assert_eq!(fix_value(&ControlSpec::Time { step: 5 }, &bad), None);
    }
}
