//! The raw text of a `CodeStep` (5.2): where it ends, and the code in it.

use crate::catalog::{Content, Tag};

pub const MAX_CODE: usize = 8 * 1024;
pub const MAX_CODE_LINES: usize = 200;

/// Where the raw text from a position ends.
#[derive(Debug, PartialEq, Eq)]
pub enum End {
    /// At its own end tag: the text ends at the first offset, the body goes on at the second.
    Tag(usize, usize),
    /// At a tag that means the end tag was forgotten: the next step, or the end of the list.
    Next(usize),
    /// Not in these bytes. Those from the offset on may still grow into a tag.
    Open(usize),
}

fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

/// Only white space stands before `at` in its line.
fn starts_line(b: &[u8], at: usize) -> bool {
    let before = b[..at].iter().rposition(|&c| c == b'\n');
    b[before.map_or(0, |i| i + 1)..at].iter().all(|&c| is_ws(c))
}

/// The end of the raw text of `name` that is read up to `pos`.
pub fn end_of(src: &str, pos: usize, eof: bool, name: &str) -> End {
    let b = src.as_bytes();
    let mut i = pos;
    while let Some(found) = memchr::memchr(b'<', &b[i..]) {
        let at = i + found;
        let closing = b.get(at + 1) == Some(&b'/');
        let from = at + 1 + usize::from(closing);
        let mut end = from;
        while end < b.len() && b[end].is_ascii_alphanumeric() {
            end += 1;
        }
        if end == b.len() && !eof {
            return End::Open(at);
        }
        let word = &src[from..end];
        let tag = Tag::lookup(word);
        let is_step = word == name || tag.is_some_and(|t| t.content() == Content::Raw);
        if closing && is_step {
            let mut close = end;
            while close < b.len() && is_ws(b[close]) {
                close += 1;
            }
            if close == b.len() && !eof {
                return End::Open(at);
            }
            let past = usize::from(b.get(close) == Some(&b'>'));
            return End::Tag(at, close + past);
        }
        let ends_list = closing
            && matches!(tag.map(Tag::content), Some(Content::List(t)) if t.content() == Content::Raw);
        if ends_list || (!closing && is_step && starts_line(b, at)) {
            return End::Next(at);
        }
        i = at + 1;
    }
    End::Open(b.len())
}

/// The text of a template string: `\``, `\$` and `\\` are the sign, any other escape belongs to the code.
fn template(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        match chars.peek() {
            Some(&next @ ('`' | '$' | '\\')) if c == '\\' => {
                out.push(next);
                chars.next();
            }
            _ => out.push(c),
        }
    }
    out
}

/// The text of `` `…` `` given as a value, whatever `${…}` is in it.
pub fn of_template(src: &str) -> Option<String> {
    let inner = src.trim().strip_prefix('`')?.strip_suffix('`')?;
    let mut escaped = false;
    for c in inner.chars() {
        if c == '`' && !escaped {
            return None;
        }
        escaped = c == '\\' && !escaped;
    }
    (!escaped).then(|| template(inner))
}

fn indent(line: &str) -> usize {
    line.len() - line.trim_start_matches(' ').len()
}

const ENTITIES: [(&str, &str); 4] = [
    ("&lt;", "<"),
    ("&gt;", ">"),
    ("&quot;", "\""),
    ("&amp;", "&"),
];

/// Code that works with entities has one alone in quotes: `replace("&", "&amp;")`.
fn quotes_an_entity(text: &str) -> bool {
    ENTITIES.iter().any(|(entity, _)| {
        text.match_indices(entity).any(|(at, _)| {
            let before = text[..at].chars().next_back();
            let after = text[at + entity.len()..].chars().next();
            before == after && matches!(before, Some('"' | '\'' | '`'))
        })
    })
}

/// The code in the raw text of a step: no wrapper of a template string, no tab, no common indent, no empty line at an
/// end. `closed` says that the end tag was read, so what stands before it is known.
pub fn clean(raw: &str, closed: bool) -> String {
    let inner = raw.trim();
    let unwrapped = match inner.strip_prefix("{`") {
        Some(rest) => {
            let rest = rest.strip_suffix("`}").unwrap_or(rest);
            Some(template(rest))
        }
        None => None,
    };
    let mut text = unwrapped.unwrap_or_else(|| raw.to_string());
    // Written as in HTML. Code about HTML can hold entities of its own, but then it has a `<` and none of these two, or
    // it only has quotes.
    let is_escaped = text.contains("=&gt;")
        || text.contains("&amp;&amp;")
        || !text.contains('<') && ["&lt;", "&gt;", "&amp;"].iter().any(|e| text.contains(e));
    if is_escaped && !quotes_an_entity(&text) {
        for (entity, plain) in ENTITIES {
            text = text.replace(entity, plain);
        }
    }
    let text = text.replace('\t', "  ");
    let first_beside_tag = text
        .split('\n')
        .next()
        .is_some_and(|line| !line.trim().is_empty());
    let before_end_tag = text
        .rsplit_once('\n')
        .filter(|(_, last)| closed && last.trim().is_empty())
        .map_or(0, |(_, last)| indent(last));
    let mut lines: Vec<&str> = text.split('\n').map(str::trim_end).collect();
    while lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }
    let skip = lines.iter().take_while(|l| l.is_empty()).count();
    lines.drain(..skip);
    let rest = if first_beside_tag { 1 } else { 0 };
    let least = |from: usize| {
        lines[from.min(lines.len())..]
            .iter()
            .filter(|l| !l.is_empty())
            .map(|l| indent(l))
            .min()
            .unwrap_or(0)
    };
    // The first line stands beside the start tag, so it says nothing about the indent of the others.
    let cut = match lines.last() {
        Some(last) if first_beside_tag && lines.len() > 1 => {
            if last.trim_start().starts_with(['}', ')', ']']) {
                indent(last).min(least(rest))
            } else {
                least(rest).min(before_end_tag)
            }
        }
        _ => least(0),
    };
    let mut out = String::with_capacity(text.len());
    for (i, line) in lines.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        out.push_str(if first_beside_tag && i == 0 {
            line.trim_start()
        } else {
            &line[cut.min(line.len())..]
        });
    }
    out
}

/// `code` without the lines and bytes past the limits, and whether something was cut.
pub fn within_limits(mut code: String) -> (String, bool) {
    let mut cut = false;
    if let Some((at, _)) = code.match_indices('\n').nth(MAX_CODE_LINES - 1) {
        code.truncate(at);
        cut = true;
    }
    if code.len() > MAX_CODE {
        let mut at = MAX_CODE;
        while !code.is_char_boundary(at) {
            at -= 1;
        }
        code.truncate(code[..at].rfind('\n').unwrap_or(at));
        cut = true;
    }
    (code, cut)
}

/// The language a file name says: its ending.
pub fn language_of(file: &str) -> Option<String> {
    let name = file.rsplit(['/', '\\']).next()?;
    let (stem, ending) = name.rsplit_once('.')?;
    let good = !stem.is_empty()
        && (1..=10).contains(&ending.len())
        && ending.bytes().all(|b| b.is_ascii_alphanumeric());
    good.then(|| ending.to_ascii_lowercase())
}
