use std::collections::HashMap;

use serde_json::{Value, json};

use crate::expr::{self, ErrCode, Scope};
use crate::format::{format, round_to};
use crate::value::num;

struct Map(HashMap<String, Value>);

impl Scope for Map {
    fn get(&self, name: &str) -> Option<&Value> {
        self.0.get(name)
    }
}

fn scope() -> Map {
    let mut m = HashMap::new();
    m.insert("n".to_string(), json!(4));
    m.insert("s".to_string(), json!("hi"));
    m.insert(
        "o".to_string(),
        json!({"a": {"b": [10, 20, 30]}, "k": "v", "1": "one"}),
    );
    m.insert("arr".to_string(), json!([3, "x", null, 7]));
    m.insert("t".to_string(), json!(true));
    m.insert("z".to_string(), json!(null));
    Map(m)
}

fn ev(src: &str) -> Value {
    let e = expr::parse(src).unwrap_or_else(|e| panic!("{src}: {e:?}"));
    expr::eval(&e, &scope()).0
}

fn ev_err(src: &str) -> (Value, Vec<expr::EvalError>) {
    let e = expr::parse(src).unwrap();
    expr::eval(&e, &scope())
}

fn parse_fails(src: &str) -> ErrCode {
    match expr::parse(src) {
        Ok(e) => panic!("{src} parsed as {e:?}"),
        Err(e) => e.code,
    }
}

#[test]
fn literals() {
    assert_eq!(ev("1"), json!(1));
    assert_eq!(ev("1.5"), json!(1.5));
    assert_eq!(ev(".5"), json!(0.5));
    assert_eq!(ev("1e3"), json!(1000));
    assert_eq!(ev("2E-1"), json!(0.2));
    assert_eq!(ev("'a\\'b'"), json!("a'b"));
    assert_eq!(ev("\"\\n\\t\\r\\\\\\\"\""), json!("\n\t\r\\\""));
    assert_eq!(ev("\"\\u00e9\\ud83d\\ude00\""), json!("é😀"));
    assert_eq!(ev("\"\\ud83d\""), json!("\u{fffd}"));
    assert_eq!(ev("true"), json!(true));
    assert_eq!(ev("false"), json!(false));
    assert_eq!(ev("null"), Value::Null);
    assert_eq!(ev("[1, 'a', [2],]"), json!([1, "a", [2]]));
    assert_eq!(
        ev("{a: 1, 'b c': 2, \"d\": [3], 4: 5,}"),
        json!({"a": 1, "b c": 2, "d": [3], "4": 5})
    );
    assert_eq!(ev("(1)"), json!(1));
}

#[test]
fn names_and_members() {
    assert_eq!(ev("n"), json!(4));
    assert_eq!(ev("o.a.b[1]"), json!(20));
    assert_eq!(ev("o['k']"), json!("v"));
    assert_eq!(ev("o[1]"), json!("one"));
    assert_eq!(ev("arr[3]"), json!(7));
    assert_eq!(ev("arr[9]"), Value::Null);
    assert_eq!(ev("arr[1.5]"), Value::Null);
    assert_eq!(ev("arr[-1]"), Value::Null);
    assert_eq!(ev("o.missing.deeper"), Value::Null);
    assert_eq!(ev("z.x"), Value::Null);
    assert_eq!(ev("s.length + arr.length"), json!(6));
    assert_eq!(ev("n.length"), Value::Null);
    let (v, errs) = ev_err("nope + 1");
    assert_eq!(v, Value::Null);
    assert!(
        errs.iter()
            .any(|e| e.code == "name" && e.message.contains("name nope"))
    );
}

#[test]
fn arithmetic_and_concat() {
    assert_eq!(ev("1 + 2 * 3 - 4 / 2"), json!(5));
    assert_eq!(ev("7 % 3"), json!(1));
    assert_eq!(ev("-n + +2"), json!(-2));
    assert_eq!(ev("0.1 + 0.2"), json!(0.30000000000000004));
    assert_eq!(ev("'a' + 1"), json!("a1"));
    assert_eq!(ev("1 + 'a'"), json!("1a"));
    assert_eq!(ev("'x' + 0.5 + true + null"), json!("x0.5true"));
    assert_eq!(ev("'' + [1, 2]"), json!("1,2"));
    assert_eq!(ev("'' + {a: 1}"), json!("[object Object]"));
    assert_eq!(ev("'n=' + n * 2"), json!("n=8"));
    assert_eq!(ev("true + 1"), json!(2));
    let (v, errs) = ev_err("null + 1");
    assert_eq!(v, Value::Null);
    assert_eq!(errs.len(), 1);
    let (v, errs) = ev_err("'a' * 2");
    assert_eq!(v, Value::Null);
    assert_eq!(errs.len(), 1);
    assert_eq!(ev("1 / 0"), Value::Null, "a non-finite number is null");
    assert_eq!(ev("-0"), json!(0));
}

#[test]
fn equality_is_strict_and_deep() {
    assert_eq!(ev("1 == 1"), json!(true));
    assert_eq!(ev("1 === 1.0"), json!(true));
    assert_eq!(ev("1 == '1'"), json!(true));
    assert_eq!(ev("1 != '1'"), json!(false));
    assert_eq!(ev("1 === '1'"), json!(false));
    assert_eq!(ev("0 == null"), json!(false));
    assert_eq!(ev("null == null"), json!(true));
    assert_eq!(ev("[1, {a: 2}] == [1, {a: 2}]"), json!(true));
    assert_eq!(ev("{a: 1} != {a: 2}"), json!(true));
    assert_eq!(ev("'a' !== 'a'"), json!(false));
}

#[test]
fn comparisons() {
    assert_eq!(ev("1 < 2"), json!(true));
    assert_eq!(ev("2 <= 2"), json!(true));
    assert_eq!(ev("'b' > 'a'"), json!(true));
    assert_eq!(ev("'B' > 'a'"), json!(false));
    assert_eq!(ev("1 < '2'"), json!(true));
    assert_eq!(ev("null >= 0"), json!(false));
}

#[test]
fn truthiness_and_logic() {
    assert_eq!(ev("!0"), json!(true));
    assert_eq!(ev("!''"), json!(true));
    assert_eq!(ev("!null"), json!(true));
    assert_eq!(ev("![]"), json!(false));
    assert_eq!(ev("0 || 'x'"), json!("x"));
    assert_eq!(ev("'a' && 0"), json!(0));
    assert_eq!(ev("t ? 'y' : 'n'"), json!("y"));
    assert_eq!(ev("z ? 'y' : n > 3 ? 'big' : 'small'"), json!("big"));
    let (v, errs) = ev_err("false && nope");
    assert_eq!(v, json!(false));
    assert!(
        errs.is_empty(),
        "&& does not read its right side when the left is falsy"
    );
}

#[test]
fn builtins() {
    assert_eq!(ev("round(2.5)"), json!(3));
    assert_eq!(ev("round(-2.5)"), json!(-3));
    assert_eq!(ev("round(1.005, 2)"), json!(1.01));
    assert_eq!(ev("round(1.23456789, 9)"), json!(1.234568));
    assert_eq!(ev("min(3, 1, 2)"), json!(1));
    assert_eq!(ev("max([1, 5], 3, 'x')"), json!(5));
    assert_eq!(ev("min('a')"), Value::Null);
    assert_eq!(ev("max()"), Value::Null);
    assert_eq!(ev("format(1234.5, 'number')"), json!("1,234.5"));
}

#[test]
fn rejected_syntax() {
    assert_eq!(parse_fails("a = 1"), ErrCode::Syntax);
    assert_eq!(parse_fails("x => 1"), ErrCode::Syntax);
    assert_eq!(parse_fails("foo(1)"), ErrCode::Syntax);
    assert_eq!(parse_fails("s.trim()"), ErrCode::Syntax);
    assert_eq!(parse_fails("[...arr]"), ErrCode::Syntax);
    assert_eq!(parse_fails("1 +"), ErrCode::Syntax);
    assert_eq!(parse_fails("(1"), ErrCode::Syntax);
    assert_eq!(parse_fails("'open"), ErrCode::Syntax);
    assert_eq!(parse_fails("1 2"), ErrCode::Syntax);
}

#[test]
fn budgets() {
    let deep = format!("{}1{}", "[".repeat(70), "]".repeat(70));
    assert_eq!(parse_fails(&deep), ErrCode::Limit);
    let wide = vec!["1"; 5000].join("+");
    assert_eq!(parse_fails(&wide), ErrCode::Limit);
    let ok = vec!["n"; 250].join("+");
    assert_eq!(ev(&ok), json!(1000));
    let tall = vec!["n"; 300].join("+");
    assert_eq!(parse_fails(&tall), ErrCode::Limit);
    let big = format!("[{}]", vec!["1"; 1100].join(","));
    assert_eq!(ev(&big).as_array().unwrap().len(), 1000);
    let long = format!("'{}'", "x".repeat(5000));
    let (v, errs) = ev_err(&format!("{long} + {long}"));
    assert_eq!(v, Value::Null);
    assert!(errs.iter().any(|e| e.code == "limit"));
    let mut sc = scope();
    sc.0.insert(
        "big".into(),
        Value::Array((0..1000).map(|i| json!(i)).collect()),
    );
    let many = format!("max({})", ["big"; 8].join(","));
    let e = expr::parse(&many).unwrap();
    let (v, errs) = expr::eval(&e, &sc);
    assert_eq!(v, Value::Null);
    assert!(
        errs.iter()
            .any(|e| e.code == "limit" && e.message.contains("budget")),
        "{errs:?}"
    );
}

#[test]
fn constants_and_names() {
    assert!(expr::parse("1 + [2, {a: 3}]").unwrap().is_const());
    let e = expr::parse("a + b.c + round(d)").unwrap();
    assert!(!e.is_const());
    let mut names = Vec::new();
    e.names(&mut names);
    assert_eq!(names, vec!["a", "b", "d"]);
}

#[test]
fn round_half_away_from_zero() {
    assert_eq!(round_to(0.5, 0), 1.0);
    assert_eq!(round_to(-0.5, 0), -1.0);
    assert_eq!(round_to(2.675, 2), 2.68);
    assert_eq!(round_to(-0.0001, 2), 0.0);
    assert_eq!(round_to(1.005, 2), 1.01);
    assert_eq!(round_to(0.5, 3), 0.5);
    assert_eq!(round_to(123456.5, 0), 123457.0);
    assert_eq!(round_to(1e-7, 6), 0.0);
    assert_eq!(round_to(5e-7, 6), 1e-6);
    assert_eq!(round_to(-1.25, 1), -1.3);
    assert_eq!(round_to(1e300, 2), 1e300);
}

fn f(x: Value, kind: &str, arg: Option<Value>) -> String {
    format(&x, Some(&json!(kind)), arg.as_ref())
        .as_str()
        .unwrap()
        .to_string()
}

#[test]
fn format_kinds() {
    assert_eq!(f(json!(1234567.891), "number", None), "1,234,567.891");
    assert_eq!(f(json!(1234.5), "number", Some(json!(2))), "1,234.50");
    assert_eq!(f(json!(-0.001), "number", Some(json!(1))), "0.0");
    assert_eq!(f(json!("42"), "number", None), "42");
    assert_eq!(f(json!(0.25), "percent", None), "25%");
    assert_eq!(f(json!(0.1234), "percent", None), "12.3%");
    assert_eq!(f(json!(0.1234), "percent", Some(json!(2))), "12.34%");
    assert_eq!(
        f(json!(1234.5), "currency", Some(json!("USD"))),
        "$1,234.50"
    );
    assert_eq!(f(json!(-5), "currency", Some(json!("EUR"))), "-€5.00");
    assert_eq!(f(json!(9.99), "currency", Some(json!("GBP"))), "£9.99");
    assert_eq!(f(json!(1500.4), "currency", Some(json!("JPY"))), "¥1,500");
    assert_eq!(f(json!(88), "currency", Some(json!("CNY"))), "¥88.00");
    assert_eq!(f(json!(10), "currency", Some(json!("CHF"))), "CHF 10.00");
    assert_eq!(f(json!(10), "currency", None), "10.00");
    assert_eq!(f(json!(512), "bytes", None), "512 B");
    assert_eq!(f(json!(1536), "bytes", None), "1.5 KB");
    assert_eq!(f(json!(1048576), "bytes", None), "1 MB");
    assert_eq!(f(json!(5.5e9), "bytes", None), "5.1 GB");
    assert_eq!(f(json!(4.2), "duration", None), "4.2 s");
    assert_eq!(f(json!(42), "duration", None), "42 s");
    assert_eq!(f(json!(3900), "duration", None), "1 h 5 min");
    assert_eq!(f(json!(3600), "duration", None), "1 h");
    assert_eq!(f(json!(90061), "duration", None), "1 d 1 h");
    assert_eq!(f(json!(125), "duration", None), "2 min 5 s");
    assert_eq!(f(json!(3.5), "unknown", None), "3.5");
    assert_eq!(
        format(&json!("abc"), Some(&json!("number")), None),
        json!("abc")
    );
    assert_eq!(
        format(&Value::Null, Some(&json!("number")), None),
        json!("")
    );
}

#[test]
fn numbers_print_as_rust_display() {
    assert_eq!(num(3.0), json!(3));
    assert_eq!(ev("'' + 3"), json!("3"));
    assert_eq!(ev("'' + 0.5"), json!("0.5"));
    assert_eq!(ev("'' + 1e21"), json!("1,000,000,000,000,000,000,000"));
}
