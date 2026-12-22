//! The `format(x, kind, arg?)` and `round(x, d?)` built-ins (4.3). One fixed style in every locale: `,` groups,
//! `.` decimals.

use serde_json::Value;

use crate::date::{read_date, show_date, show_weekday};
use crate::value::{as_f64, display_text, fmt_num};

/// Round half away from zero to `digits` (0-6) decimals, on the shortest decimal text of `x`, so `1.005` rounds
/// to `1.01` as it reads, not to `1` as its binary value would.
pub fn round_to(x: f64, digits: u32) -> f64 {
    round_at(x, digits.min(6) as i32)
}

fn round_at(x: f64, d: i32) -> f64 {
    if !x.is_finite() || x == 0.0 {
        return if x == 0.0 { 0.0 } else { x };
    }
    let sci = format!("{:e}", x.abs());
    let Some((mant, exp)) = sci.split_once('e') else {
        return x;
    };
    let Ok(exp) = exp.parse::<i32>() else {
        return x;
    };
    let sig: Vec<u8> = mant.bytes().filter(|b| b.is_ascii_digit()).collect();
    let keep = exp + 1 + d;
    if keep < 0 {
        return 0.0;
    }
    let keep = keep as usize;
    if keep >= sig.len() {
        return x;
    }
    let mut n: u64 = 0;
    for &b in &sig[..keep] {
        n = n * 10 + u64::from(b - b'0');
    }
    if sig[keep] >= b'5' {
        n += 1;
    }
    let r: f64 = format!("{n}e{}", -d).parse().unwrap_or(x.abs());
    if r == 0.0 {
        0.0
    } else if x < 0.0 {
        -r
    } else {
        r
    }
}

/// The digits a view shows of a number: up to 4 decimals as they are; a longer tail comes from a division or from
/// float noise, so it is cut to 2 decimals, or to 3 digits under 1. The clients show a `Stat` and a cell the same way.
fn tidy(x: f64) -> f64 {
    let kept = round_at(x, 4);
    if kept == x {
        return x;
    }
    let size = x.abs();
    if size >= 1.0 {
        return round_at(x, 2);
    }
    round_at(x, 2 - size.log10().floor() as i32)
}

/// A number in a text: tidy digits in groups of three. An integer from 1900 to 2100 reads as a year and has no comma.
pub fn show_num(x: f64) -> String {
    show_in(x, is_year(x))
}

/// Numbers that stand side by side (chart labels, options): all of them read as years, or none does.
pub fn show_nums<'v>(values: impl Iterator<Item = &'v Value>) -> impl Fn(f64) -> String {
    let years = values.filter_map(as_f64).all(is_year);
    move |x| show_in(x, years)
}

fn is_year(x: f64) -> bool {
    x.fract() == 0.0 && (1900.0..=2100.0).contains(&x)
}

fn show_in(x: f64, year: bool) -> String {
    let y = tidy(x);
    let text = fmt_num(y.abs());
    if year {
        return text;
    }
    format!("{}{}", if y < 0.0 { "-" } else { "" }, group(&text))
}

/// `x.toFixed(d)`: exactly `d` decimals and no commas, as JS prints it.
pub fn to_fixed(x: f64, digits: Option<&Value>) -> String {
    let d = digits_arg(digits).unwrap_or(0);
    format!("{}{}", sign(x, d), pad(fmt_num(round_to(x.abs(), d)), d))
}

/// `x.toLocaleString(locale, options)`: the `style`, `currency` and digit options, in the one style of `format`.
pub fn locale_text(x: f64, options: Option<&Value>) -> String {
    let option = |name: &str| options.and_then(|o| o.get(name));
    let digits = option("maximumFractionDigits").or(option("minimumFractionDigits"));
    match option("style").and_then(Value::as_str) {
        Some("currency") => currency(x, option("currency"), digits_arg(digits)),
        Some("percent") => {
            let (p, d) = (x * 100.0, digits_arg(digits).unwrap_or(0));
            format!("{}{}%", sign(p, d), fixed(p, d))
        }
        _ => match digits_arg(option("minimumFractionDigits")) {
            Some(d) => format!("{}{}", sign(x, d), fixed(x, d)),
            None => {
                let d = digits_arg(digits).unwrap_or(3);
                format!("{}{}", sign(x, d), shortest(x, d))
            }
        },
    }
}

/// A number given as a number or a numeric string.
pub fn number_of(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => parse_number(s),
        _ => None,
    }
}

/// A decimal number as text (`"12.5"`, `" 3 "`, `"1e3"`, `".5"`). No hex, no `Infinity`, no `NaN`.
pub fn parse_number(s: &str) -> Option<f64> {
    let t = s.trim();
    if t.is_empty() {
        return None;
    }
    let plain = t.contains(',').then(|| without_groups(t));
    let t = match &plain {
        Some(p) => p.as_deref()?,
        None => t,
    };
    let bytes = t.as_bytes();
    let mut i = 0;
    if bytes[i] == b'+' || bytes[i] == b'-' {
        i += 1;
    }
    let mut digits = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
        digits += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
            digits += 1;
        }
    }
    if digits == 0 {
        return None;
    }
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        i += 1;
        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == start {
            return None;
        }
    }
    if i != bytes.len() {
        return None;
    }
    t.parse::<f64>().ok().filter(|x| x.is_finite())
}

/// `-1,234,567.8` with no commas: groups of three digits, as `format` and `show_num` print them.
fn without_groups(t: &str) -> Option<String> {
    let whole = &t[..t.find('.').unwrap_or(t.len())];
    let mut groups = whole.trim_start_matches(['+', '-']).split(',');
    let first = groups.next()?;
    let digits = |g: &str| g.bytes().all(|b| b.is_ascii_digit());
    let good = (1..=3).contains(&first.len())
        && digits(first)
        && groups.all(|g| g.len() == 3 && digits(g))
        && !t[whole.len()..].contains(',');
    good.then(|| t.replace(',', ""))
}

fn digits_arg(arg: Option<&Value>) -> Option<u32> {
    let d = arg.and_then(as_f64)?;
    if d.fract() != 0.0 {
        return None;
    }
    Some(d.clamp(0.0, 6.0) as u32)
}

/// Insert `,` every three digits of the integer part of a plain decimal text (no sign).
fn group(text: &str) -> String {
    let (int, frac) = match text.find('.') {
        Some(at) => (&text[..at], &text[at..]),
        None => (text, ""),
    };
    let mut out = String::with_capacity(text.len() + int.len() / 3);
    let first = int.len() % 3;
    for (i, c) in int.chars().enumerate() {
        if i > 0 && (i + 3 - first) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out.push_str(frac);
    out
}

/// `|x|` with exactly `digits` decimals, rounded half away from zero, grouped. The digits are those of the
/// shortest decimal text, as JS prints them, not of the binary value: `6.022e23` has no `27,262,976` in it.
fn fixed(x: f64, digits: u32) -> String {
    group(&pad(fmt_num(round_to(x.abs(), digits)), digits))
}

/// A plain decimal text with zeros added up to `digits` decimals.
fn pad(mut text: String, digits: u32) -> String {
    let have = text.find('.').map_or(0, |at| text.len() - at - 1);
    if digits as usize > have {
        if have == 0 {
            text.push('.');
        }
        text.extend(std::iter::repeat_n('0', digits as usize - have));
    }
    text
}

/// `|x|` in its shortest text after rounding to at most `digits` decimals, grouped.
fn shortest(x: f64, digits: u32) -> String {
    group(&fmt_num(round_to(x.abs(), digits)))
}

fn sign(x: f64, digits: u32) -> &'static str {
    if x < 0.0 && round_to(x.abs(), digits) != 0.0 {
        "-"
    } else {
        ""
    }
}

pub fn format(x: &Value, kind: Option<&Value>, arg: Option<&Value>) -> Value {
    let kind = match kind {
        Some(Value::String(k)) => k.as_str(),
        _ => "",
    };
    if let Some(day) = x.as_str().and_then(read_date) {
        match kind {
            "date" => return Value::String(show_date(day)),
            "weekday" => return Value::String(show_weekday(day).into()),
            _ => {}
        }
    }
    let Some(n) = number_of(x) else {
        let mut out = String::new();
        display_text(x, &mut out);
        return Value::String(out);
    };
    let text = match kind {
        "number" => match digits_arg(arg) {
            Some(d) => format!("{}{}", sign(n, d), fixed(n, d)),
            None => format!("{}{}", sign(n, 6), shortest(n, 6)),
        },
        "percent" if !(n * 100.0).is_finite() => {
            let d = digits_arg(arg).unwrap_or(0);
            let whole = format!("{}00", fmt_num(n.abs()));
            format!("{}{}%", sign(n, d), group(&pad(whole, d)))
        }
        "percent" => {
            let p = n * 100.0;
            match digits_arg(arg) {
                Some(d) => format!("{}{}%", sign(p, d), fixed(p, d)),
                None => format!("{}{}%", sign(p, 1), shortest(p, 1)),
            }
        }
        "currency" => currency(n, arg, None),
        "bytes" => bytes(n),
        "duration" => duration(n),
        _ => show_num(n),
    };
    Value::String(text)
}

fn currency(n: f64, arg: Option<&Value>, digits: Option<u32>) -> String {
    let code = match arg {
        Some(Value::String(c)) => c.trim().to_ascii_uppercase(),
        _ => String::new(),
    };
    let digits = digits.unwrap_or(if code == "JPY" || code == "KRW" { 0 } else { 2 });
    let amount = fixed(n, digits);
    let s = sign(n, digits);
    let symbol = match code.as_str() {
        "USD" => "$",
        "EUR" => "€",
        "GBP" => "£",
        "JPY" | "CNY" => "¥",
        "INR" => "₹",
        "KRW" => "₩",
        "" => return format!("{s}{amount}"),
        _ => return format!("{s}{code} {amount}"),
    };
    format!("{s}{symbol}{amount}")
}

fn bytes(n: f64) -> String {
    const UNITS: [&str; 6] = ["B", "KB", "MB", "GB", "TB", "PB"];
    let s = if n < 0.0 { "-" } else { "" };
    let mut v = n.abs();
    if v.round() < 1024.0 {
        return format!("{s}{} B", fmt_num(v.round()));
    }
    if v < 1024.0 {
        return format!("{s}1 KB");
    }
    let mut unit = 0;
    while v >= 1024.0 && unit < UNITS.len() - 1 {
        v /= 1024.0;
        unit += 1;
    }
    let r = round_to(v, 1);
    if r >= 1024.0 && unit < UNITS.len() - 1 {
        return format!("{s}1 {}", UNITS[unit + 1]);
    }
    format!("{s}{} {}", fmt_num(r), UNITS[unit])
}

fn duration(n: f64) -> String {
    let s = if n < 0.0 { "-" } else { "" };
    let v = n.abs();
    if v < 60.0 {
        let shown = if v < 10.0 { round_to(v, 1) } else { v.round() };
        if shown < 60.0 {
            return format!("{s}{} s", fmt_num(shown));
        }
    }
    let total = v.round() as u64;
    let parts = [
        (total / 86_400, "d"),
        ((total % 86_400) / 3_600, "h"),
        ((total % 3_600) / 60, "min"),
        (total % 60, "s"),
    ];
    let first = parts.iter().position(|(count, _)| *count > 0).unwrap_or(3);
    let mut out = String::from(s);
    out.push_str(&format!("{} {}", parts[first].0, parts[first].1));
    if first + 1 < parts.len() && parts[first + 1].0 > 0 {
        out.push_str(&format!(" {} {}", parts[first + 1].0, parts[first + 1].1));
    }
    out
}
