//! Values of the expression grammar (4.3): `serde_json::Value` with numbers kept as f64 semantics.

use serde_json::{Map, Number, Value};

use crate::format::show_num;

/// 8 KiB: string props and string results of an expression.
pub const MAX_STR: usize = 8 * 1024;
/// Items of an array literal or an array result.
pub const MAX_ITEMS: usize = 1000;

/// A number as a value. Integral numbers in the exact f64 range are stored as integers, so two equal numbers always
/// have the same representation (serde_json compares `PosInt(3)` and `Float(3.0)` as different).
pub fn num(x: f64) -> Value {
    if !x.is_finite() {
        return Value::Null;
    }
    if x == 0.0 {
        return Value::Number(Number::from(0u64));
    }
    if x.fract() == 0.0 && x.abs() < 9_007_199_254_740_992.0 {
        if x > 0.0 {
            return Value::Number(Number::from(x as u64));
        }
        return Value::Number(Number::from(x as i64));
    }
    Number::from_f64(x).map_or(Value::Null, Value::Number)
}

/// What reading `v` costs in evaluation steps: one per value inside it and one per 32 bytes of text, so a read
/// copies about 32 bytes per step at most. Counting stops past `limit`.
pub fn weight(v: &Value, limit: usize) -> usize {
    let mut total = 0usize;
    let mut todo = vec![v];
    while let Some(v) = todo.pop() {
        match v {
            Value::String(s) => total += s.len() / 32,
            Value::Array(items) => {
                total += items.len();
                todo.extend(items);
            }
            Value::Object(map) => {
                total += map.len();
                for (k, item) in map {
                    total += k.len() / 32;
                    todo.push(item);
                }
            }
            _ => {}
        }
        if total > limit {
            break;
        }
    }
    total
}

pub fn as_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        _ => None,
    }
}

/// Rewrites every number of a value from outside (a client, the stored file) into the `num` form.
pub fn normalize(v: Value) -> Value {
    match v {
        Value::Number(n) => n.as_f64().map_or(Value::Null, num),
        Value::Array(items) => Value::Array(items.into_iter().map(normalize).collect()),
        Value::Object(map) => {
            Value::Object(map.into_iter().map(|(k, v)| (k, normalize(v))).collect())
        }
        other => other,
    }
}

/// JS truthiness: `false`, `null`, `0`, `""` are falsy.
pub fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(_) | Value::Object(_) => true,
    }
}

/// The one strict equality of the grammar: same type, same value, deep for arrays and objects.
pub fn strict_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| strict_eq(p, q))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, v)| y.get(k).is_some_and(|w| strict_eq(v, w)))
        }
        _ => false,
    }
}

/// A number as text: Rust `f64` `Display` (`3`, `0.5`), with `-0` as `0`.
pub fn fmt_num(x: f64) -> String {
    if x == 0.0 {
        return "0".to_string();
    }
    format!("{x}")
}

/// A value in a text that `+` or a template string builds: as JS joins it, but a value that failed adds nothing and
/// a number shows as a view shows it (`show_num`).
pub fn concat_text(v: &Value, out: &mut String) {
    match v {
        Value::Null => {}
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&show_num(n.as_f64().unwrap_or(0.0))),
        Value::String(s) => out.push_str(s),
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                concat_text(item, out);
            }
        }
        Value::Object(_) => out.push_str("[object Object]"),
    }
}

/// A value as a JSX child prints it: `null` and booleans print nothing, an array prints its items.
pub fn display_text(v: &Value, out: &mut String) {
    match v {
        Value::Null | Value::Bool(_) => {}
        Value::Number(n) => out.push_str(&show_num(n.as_f64().unwrap_or(0.0))),
        Value::String(s) => out.push_str(s),
        Value::Array(items) => {
            for item in items {
                display_text(item, out);
            }
        }
        Value::Object(_) => note_json(v, out),
    }
}

/// JSON with `": "` and `", "` separators, as the hidden note prints the values (12.4).
pub fn note_json(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&fmt_num(n.as_f64().unwrap_or(0.0))),
        Value::String(s) => json_string(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                note_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => note_object(map, out),
    }
}

pub fn note_object(map: &Map<String, Value>, out: &mut String) {
    out.push('{');
    for (i, (k, item)) in map.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        json_string(k, out);
        out.push_str(": ");
        note_json(item, out);
    }
    out.push('}');
}

pub fn json_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// The size of a value as compact JSON, stopping once past `cap`.
pub fn json_size(v: &Value, cap: usize) -> usize {
    fn walk(v: &Value, total: &mut usize, cap: usize) {
        if *total > cap {
            return;
        }
        match v {
            Value::Null => *total += 4,
            Value::Bool(_) => *total += 5,
            Value::Number(_) => *total += 8,
            Value::String(s) => *total += s.len() + 2,
            Value::Array(items) => {
                *total += 2;
                for item in items {
                    *total += 1;
                    walk(item, total, cap);
                }
            }
            Value::Object(map) => {
                *total += 2;
                for (k, item) in map {
                    *total += k.len() + 4;
                    walk(item, total, cap);
                }
            }
        }
    }
    let mut total = 0;
    walk(v, &mut total, cap);
    total
}

/// Cut a string to at most `max` bytes at a character edge. Returns whether it was cut.
pub fn cut_to(s: &mut String, max: usize) -> bool {
    if s.len() <= max {
        return false;
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    s.truncate(end);
    true
}

/// The length of a string in UTF-16 units, as JS `.length` counts it.
pub fn utf16_len(s: &str) -> usize {
    s.chars().map(char::len_utf16).sum()
}

/// The first `max` UTF-16 units of `s`, never splitting a surrogate pair.
pub fn utf16_prefix(s: &str, max: usize) -> &str {
    let mut units = 0;
    for (i, c) in s.char_indices() {
        let next = units + c.len_utf16();
        if next > max {
            return &s[..i];
        }
        units = next;
    }
    s
}

/// The last `max` UTF-16 units of `s`, never splitting a surrogate pair.
pub fn utf16_suffix(s: &str, max: usize) -> &str {
    let mut units = 0;
    for (i, c) in s.char_indices().rev() {
        let next = units + c.len_utf16();
        if next > max {
            return &s[i + c.len_utf8()..];
        }
        units = next;
    }
    s
}
