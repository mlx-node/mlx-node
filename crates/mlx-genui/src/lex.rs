//! Resumable body tokenizer (4.2). `next` reads one complete token at a byte offset, or says the bytes there may
//! still grow into a token (`Incomplete`). At the end of a settled body (`eof`) every token is complete.

use std::collections::HashMap;

use crate::expr::find_close;
use crate::value::{MAX_STR, cut_to};

pub const MAX_ATTRS: usize = 32;

#[derive(Debug)]
pub enum RawVal<'a> {
    True,
    Str { value: String, cut: bool },
    Expr { src: &'a str, at: usize },
}

#[derive(Debug)]
pub struct RawAttr<'a> {
    pub name: &'a str,
    pub val: RawVal<'a>,
    pub at: usize,
}

#[derive(Debug)]
pub struct StartTag<'a> {
    /// `None`: the fragment `<>`.
    pub name: Option<&'a str>,
    pub attrs: Vec<RawAttr<'a>>,
    pub self_closing: bool,
    pub at: usize,
    /// Errors inside a tag that still parses (a spread attribute, attributes past the limit).
    pub errors: Vec<(usize, &'static str)>,
}

#[derive(Debug)]
pub enum Tok<'a> {
    /// Plain text with no markup character in it.
    Text(&'a str),
    /// One decoded character (an entity) or one markup character taken as text.
    Char(char),
    /// A whitespace run; the count of line breaks in it.
    Ws(u32),
    Expr {
        src: &'a str,
        at: usize,
    },
    Comment,
    Start(StartTag<'a>),
    /// `None`: `</>`.
    End(Option<&'a str>),
    /// The tag at `at` does not parse. Skip from `resume` to the next `<`.
    Bad {
        at: usize,
        resume: usize,
        message: &'static str,
    },
    /// A construct that never closed, at the end of a settled body: an error, then `ch` as text.
    Stray {
        at: usize,
        ch: char,
        message: &'static str,
    },
    /// An unclosed comment at the end of a settled body: an error, and the rest is dropped.
    Unclosed {
        at: usize,
        message: &'static str,
    },
}

/// Bytes the brace searches of a settled body may read, per byte of the body. A `{` that one search saw inside a
/// string is a new start for the next search, so recovery could read the rest of the body once per `{`. Past the
/// budget a `{` that no search answered yet reads as never closed: it stays text, with its error.
const SETTLE_READS: usize = 8;

/// What the brace and comment searches of a settled body found when they ran to its end. Without it every unclosed
/// `{` of a settled body searches the rest of the body again, and a body of 64 KiB of `{` settles in seconds.
#[derive(Clone, Debug, Default)]
pub struct Closes {
    len: usize,
    known: HashMap<usize, Option<usize>>,
    no_comment_end_from: Option<usize>,
    /// The last comment end found: a search from `.0` up to its `*/` at `.1` finds the same end `.2`. Each start
    /// tag that a comment leaves unclosed resumes inside it, and would read to the same end again.
    comment_hit: Option<(usize, usize, usize)>,
    read: usize,
}

impl Closes {
    fn reset_for(&mut self, b: &[u8]) {
        if self.len != b.len() {
            *self = Closes {
                len: b.len(),
                ..Closes::default()
            };
        }
    }

    /// The `}` that closes the `{` at `open`.
    fn close(&mut self, b: &[u8], open: usize, eof: bool) -> Option<usize> {
        if !eof {
            return find_close(b, open + 1);
        }
        self.reset_for(b);
        if let Some(hit) = self.known.get(&open) {
            return *hit;
        }
        if self.read > SETTLE_READS * b.len() {
            return None;
        }
        let found = find_close(b, open + 1);
        self.read += found.map_or(b.len(), |c| c + 1) - open;
        if found.is_none() {
            self.fill(b, open);
            self.read += b.len() - open;
        }
        found
    }

    /// One pass from the unclosed `{` at `open` with `find_close`'s rules. A `{` the pass meets outside a string
    /// would start the same search from there, so its result is known too.
    fn fill(&mut self, b: &[u8], open: usize) {
        let mut stack = vec![open];
        let mut i = open + 1;
        while i < b.len() {
            match b[i] {
                b'"' | b'\'' | b'`' => {
                    let q = b[i];
                    i += 1;
                    while i < b.len() && b[i] != q {
                        if b[i] == b'\\' {
                            i += 1;
                        }
                        i += 1;
                    }
                    if i >= b.len() {
                        break;
                    }
                }
                b'{' => stack.push(i),
                b'}' => {
                    if let Some(j) = stack.pop() {
                        self.known.insert(j, Some(i));
                    }
                }
                _ => {}
            }
            i += 1;
        }
        for j in stack {
            self.known.insert(j, None);
        }
    }

    /// The end of a comment whose `/*` ended at `from`. A search that finds none finds none from any later point.
    fn comment_end(&mut self, b: &[u8], from: usize, eof: bool) -> Option<usize> {
        if eof {
            self.reset_for(b);
            if self.no_comment_end_from.is_some_and(|f| from >= f) {
                return None;
            }
            if let Some((lo, star, end)) = self.comment_hit
                && (lo..=star).contains(&from)
            {
                return Some(end);
            }
        }
        let found = find_comment_end(b, from);
        if eof {
            match found {
                None => {
                    self.no_comment_end_from =
                        Some(self.no_comment_end_from.map_or(from, |f| f.min(from)));
                }
                Some(end) => {
                    let mut star = end - 1;
                    while is_ws(b[star - 1]) {
                        star -= 1;
                    }
                    self.comment_hit = Some((from, star - 2, end));
                }
            }
        }
        found
    }
}

pub enum Lexed<'a> {
    Tok(Tok<'a>, usize),
    Incomplete,
}

fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

fn is_special(b: u8) -> bool {
    matches!(b, b'<' | b'{' | b'&' | b' ' | b'\t' | b'\r' | b'\n')
}

pub fn next<'a>(src: &'a str, pos: usize, eof: bool, closes: &mut Closes) -> Lexed<'a> {
    let b = src.as_bytes();
    let c = b[pos];
    match c {
        b'<' => tag(src, pos, eof, closes),
        b'{' => brace(src, pos, eof, closes),
        b'&' => entity(src, pos, eof),
        _ if is_ws(c) => {
            let mut i = pos;
            let mut breaks = 0;
            while i < b.len() && is_ws(b[i]) {
                if b[i] == b'\n' {
                    breaks += 1;
                }
                i += 1;
            }
            Lexed::Tok(Tok::Ws(breaks), i)
        }
        b'`' | b'~' if starts_line(b, pos) => match fence_line(b, pos, eof) {
            Some(Some(end)) => Lexed::Tok(Tok::Comment, end),
            Some(None) => Lexed::Incomplete,
            None => words(src, pos),
        },
        _ => words(src, pos),
    }
}

fn words(src: &str, pos: usize) -> Lexed<'_> {
    let b = src.as_bytes();
    let mut i = pos + 1;
    while i < b.len() && !is_special(b[i]) {
        i += 1;
    }
    Lexed::Tok(Tok::Text(&src[pos..i]), i)
}

fn starts_line(b: &[u8], pos: usize) -> bool {
    let before = b[..pos].iter().rev().find(|c| !matches!(c, b' ' | b'\t'));
    before.is_none_or(|&c| c == b'\n')
}

/// The end of a line that is only a fence mark, with or without `ui`: the model opened a view inside a view that it did
/// not end. `Some(None)`: it may still become one.
fn fence_line(b: &[u8], pos: usize, eof: bool) -> Option<Option<usize>> {
    let rest = &b[pos..];
    let marks = rest.iter().take_while(|&&c| c == b[pos]).count();
    let end = rest.iter().position(|&c| c == b'\n');
    let line = rest[marks..end.unwrap_or(rest.len())].trim_ascii();
    if end.is_some() || eof {
        let whole = marks >= 3 && (line.is_empty() || line == b"ui");
        return whole.then(|| Some(pos + end.unwrap_or(rest.len())));
    }
    let may_grow = line.is_empty() || (marks >= 3 && b"ui".starts_with(line));
    may_grow.then_some(None)
}

fn brace<'a>(src: &'a str, pos: usize, eof: bool, closes: &mut Closes) -> Lexed<'a> {
    let b = src.as_bytes();
    let mut i = pos + 1;
    while i < b.len() && is_ws(b[i]) {
        i += 1;
    }
    if i >= b.len() || (b[i] == b'/' && i + 1 >= b.len()) {
        if !eof {
            return Lexed::Incomplete;
        }
        return Lexed::Tok(
            Tok::Stray {
                at: pos,
                ch: '{',
                message: "a { is never closed",
            },
            pos + 1,
        );
    }
    if b[i] == b'/' && b[i + 1] == b'*' {
        return match find_comment_end(b, i + 2) {
            Some(end) => Lexed::Tok(Tok::Comment, end),
            None if eof => Lexed::Tok(
                Tok::Unclosed {
                    at: pos,
                    message: "a {/* comment is never closed",
                },
                b.len(),
            ),
            None => Lexed::Incomplete,
        };
    }
    match closes.close(b, pos, eof) {
        Some(close) => Lexed::Tok(
            Tok::Expr {
                src: &src[pos + 1..close],
                at: pos + 1,
            },
            close + 1,
        ),
        None if eof => Lexed::Tok(
            Tok::Stray {
                at: pos,
                ch: '{',
                message: "a { is never closed",
            },
            pos + 1,
        ),
        None => Lexed::Incomplete,
    }
}

/// The offset just past the `*/}` of a comment whose `/*` ended at `from`.
fn find_comment_end(b: &[u8], from: usize) -> Option<usize> {
    let mut i = from;
    while i + 1 < b.len() {
        if b[i] == b'*' && b[i + 1] == b'/' {
            let mut j = i + 2;
            while j < b.len() && is_ws(b[j]) {
                j += 1;
            }
            if j >= b.len() {
                return None;
            }
            if b[j] == b'}' {
                return Some(j + 1);
            }
        }
        i += 1;
    }
    None
}

fn entity(src: &str, pos: usize, eof: bool) -> Lexed<'_> {
    let b = src.as_bytes();
    let mut i = pos + 1;
    while i < b.len() && i - pos <= 33 && (b[i].is_ascii_alphanumeric() || b[i] == b'#') {
        i += 1;
    }
    if i >= b.len() {
        if eof {
            return Lexed::Tok(Tok::Char('&'), pos + 1);
        }
        return Lexed::Incomplete;
    }
    if b[i] != b';' || i == pos + 1 {
        return Lexed::Tok(Tok::Char('&'), pos + 1);
    }
    match decode_entity(&src[pos + 1..i]) {
        Some(c) => Lexed::Tok(Tok::Char(c), i + 1),
        None => Lexed::Tok(Tok::Text(&src[pos..i + 1]), i + 1),
    }
}

fn decode_entity(name: &str) -> Option<char> {
    match name {
        "lt" => Some('<'),
        "gt" => Some('>'),
        "amp" => Some('&'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        "nbsp" => Some('\u{a0}'),
        _ => numeric_entity(name),
    }
}

/// The entity at `pos` (an `&`) of a complete text, and the offset past its `;`.
fn entity_at(src: &str, pos: usize) -> Option<(char, usize)> {
    let b = src.as_bytes();
    let mut i = pos + 1;
    while i < b.len() && i - pos <= 33 && (b[i].is_ascii_alphanumeric() || b[i] == b'#') {
        i += 1;
    }
    if i >= b.len() || b[i] != b';' || i == pos + 1 {
        return None;
    }
    decode_entity(&src[pos + 1..i]).map(|c| (c, i + 1))
}

fn numeric_entity(name: &str) -> Option<char> {
    let rest = name.strip_prefix('#')?;
    let code = if let Some(hex) = rest.strip_prefix('x').or_else(|| rest.strip_prefix('X')) {
        if hex.is_empty() || !hex.bytes().all(|h| h.is_ascii_hexdigit()) {
            return None;
        }
        u32::from_str_radix(hex, 16).ok()?
    } else {
        if rest.is_empty() || !rest.bytes().all(|d| d.is_ascii_digit()) {
            return None;
        }
        rest.parse::<u32>().ok()?
    };
    char::from_u32(code).filter(|c| *c != '\0')
}

fn tag<'a>(src: &'a str, pos: usize, eof: bool, closes: &mut Closes) -> Lexed<'a> {
    let b = src.as_bytes();
    let Some(&c1) = b.get(pos + 1) else {
        return if eof {
            Lexed::Tok(Tok::Char('<'), pos + 1)
        } else {
            Lexed::Incomplete
        };
    };
    if c1 == b'/' {
        return end_tag(src, pos, eof);
    }
    if c1 == b'>' {
        return Lexed::Tok(
            Tok::Start(StartTag {
                name: None,
                attrs: Vec::new(),
                self_closing: false,
                at: pos,
                errors: Vec::new(),
            }),
            pos + 2,
        );
    }
    if c1 == b'!' {
        return html_comment(src, pos, eof);
    }
    if !c1.is_ascii_alphabetic() {
        return Lexed::Tok(Tok::Char('<'), pos + 1);
    }
    let mut i = pos + 2;
    while i < b.len() && b[i].is_ascii_alphanumeric() {
        i += 1;
    }
    if i >= b.len() {
        if eof {
            return Lexed::Tok(
                Tok::Bad {
                    at: pos,
                    resume: pos + 1,
                    message: "a start tag is never closed",
                },
                pos + 1,
            );
        }
        return Lexed::Incomplete;
    }
    if !(is_ws(b[i]) || b[i] == b'/' || b[i] == b'>') {
        return Lexed::Tok(Tok::Char('<'), pos + 1);
    }
    let name = &src[pos + 1..i];
    attrs(src, pos, name, i, eof, closes)
}

/// `<!-- … -->` at `pos`, dropped as `{/* … */}` is.
fn html_comment(src: &str, pos: usize, eof: bool) -> Lexed<'_> {
    const OPEN: &str = "<!--";
    let rest = &src[pos..];
    if !rest.starts_with(OPEN) {
        if !eof && OPEN.starts_with(rest) {
            return Lexed::Incomplete;
        }
        return Lexed::Tok(Tok::Char('<'), pos + 1);
    }
    match memchr::memmem::find(&rest.as_bytes()[OPEN.len()..], b"-->") {
        Some(end) => Lexed::Tok(Tok::Comment, pos + OPEN.len() + end + 3),
        None if eof => Lexed::Tok(
            Tok::Unclosed {
                at: pos,
                message: "a <!-- comment is never closed",
            },
            src.len(),
        ),
        None => Lexed::Incomplete,
    }
}

fn end_tag(src: &str, pos: usize, eof: bool) -> Lexed<'_> {
    let b = src.as_bytes();
    let Some(&c2) = b.get(pos + 2) else {
        return if eof {
            Lexed::Tok(Tok::Char('<'), pos + 1)
        } else {
            Lexed::Incomplete
        };
    };
    if c2 == b'>' {
        return Lexed::Tok(Tok::End(None), pos + 3);
    }
    if !c2.is_ascii_alphabetic() {
        return Lexed::Tok(Tok::Char('<'), pos + 1);
    }
    let mut i = pos + 3;
    while i < b.len() && b[i].is_ascii_alphanumeric() {
        i += 1;
    }
    let name_end = i;
    while i < b.len() && is_ws(b[i]) {
        i += 1;
    }
    if i >= b.len() {
        if eof {
            return Lexed::Tok(
                Tok::Bad {
                    at: pos,
                    resume: pos + 1,
                    message: "an end tag is never closed",
                },
                pos + 1,
            );
        }
        return Lexed::Incomplete;
    }
    if b[i] != b'>' {
        return Lexed::Tok(Tok::Char('<'), pos + 1);
    }
    Lexed::Tok(Tok::End(Some(&src[pos + 2..name_end])), i + 1)
}

fn attrs<'a>(
    src: &'a str,
    pos: usize,
    name: &'a str,
    mut i: usize,
    eof: bool,
    closes: &mut Closes,
) -> Lexed<'a> {
    let b = src.as_bytes();
    let mut list: Vec<RawAttr<'a>> = Vec::new();
    let mut errors: Vec<(usize, &'static str)> = Vec::new();
    let mut over = false;
    let unclosed = |eof: bool| {
        if eof {
            Lexed::Tok(
                Tok::Bad {
                    at: pos,
                    resume: pos + 1,
                    message: "a start tag is never closed",
                },
                pos + 1,
            )
        } else {
            Lexed::Incomplete
        }
    };
    loop {
        while i < b.len() && is_ws(b[i]) {
            i += 1;
        }
        if i >= b.len() {
            return unclosed(eof);
        }
        match b[i] {
            b'>' => {
                return Lexed::Tok(
                    Tok::Start(StartTag {
                        name: Some(name),
                        attrs: list,
                        self_closing: false,
                        at: pos,
                        errors,
                    }),
                    i + 1,
                );
            }
            b'/' => {
                if i + 1 >= b.len() {
                    return unclosed(eof);
                }
                if b[i + 1] != b'>' {
                    return Lexed::Tok(
                        Tok::Bad {
                            at: i,
                            resume: i,
                            message: "expected \">\" after \"/\"",
                        },
                        i,
                    );
                }
                return Lexed::Tok(
                    Tok::Start(StartTag {
                        name: Some(name),
                        attrs: list,
                        self_closing: true,
                        at: pos,
                        errors,
                    }),
                    i + 2,
                );
            }
            b'{' => {
                let mut j = i + 1;
                while j < b.len() && is_ws(b[j]) {
                    j += 1;
                }
                if j + 1 < b.len() && b[j] == b'/' && b[j + 1] == b'*' {
                    match closes.comment_end(b, j + 2, eof) {
                        Some(end) => {
                            i = end;
                            continue;
                        }
                        None => return unclosed(eof),
                    }
                }
                match closes.close(b, i, eof) {
                    Some(close) => {
                        errors.push((i, "a {...} without an attribute name is skipped"));
                        i = close + 1;
                    }
                    None => return unclosed(eof),
                }
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let at = i;
                let mut j = i + 1;
                while j < b.len() && (b[j].is_ascii_alphanumeric() || b[j] == b'_' || b[j] == b'-')
                {
                    j += 1;
                }
                let attr_name = &src[i..j];
                let mut k = j;
                while k < b.len() && is_ws(b[k]) {
                    k += 1;
                }
                if k >= b.len() {
                    return unclosed(eof);
                }
                let val = if b[k] == b'=' {
                    k += 1;
                    while k < b.len() && is_ws(b[k]) {
                        k += 1;
                    }
                    if k >= b.len() {
                        return unclosed(eof);
                    }
                    match b[k] {
                        q @ (b'"' | b'\'') => match string(src, k, q) {
                            Some((value, cut, end)) => {
                                i = end;
                                RawVal::Str { value, cut }
                            }
                            None => return unclosed(eof),
                        },
                        b'{' => match closes.close(b, k, eof) {
                            Some(close) => {
                                i = close + 1;
                                RawVal::Expr {
                                    src: &src[k + 1..close],
                                    at: k + 1,
                                }
                            }
                            None => return unclosed(eof),
                        },
                        _ => {
                            return Lexed::Tok(
                                Tok::Bad {
                                    at: k,
                                    resume: k,
                                    message: "an attribute value is a \"string\" or an {expression}",
                                },
                                k,
                            );
                        }
                    }
                } else {
                    i = j;
                    RawVal::True
                };
                if list.len() < MAX_ATTRS {
                    list.push(RawAttr {
                        name: attr_name,
                        val,
                        at,
                    });
                } else if !over {
                    over = true;
                    errors.push((
                        at,
                        "a tag has more than 32 attributes; the rest are skipped",
                    ));
                }
            }
            _ => {
                return Lexed::Tok(
                    Tok::Bad {
                        at: i,
                        resume: i,
                        message: "unexpected character in a tag",
                    },
                    i,
                );
            }
        }
    }
}

/// A quoted attribute string at `start` (the quote): its value, whether it was cut at 8 KiB, and the offset past
/// the closing quote. `None`: the closing quote has not arrived. Entities decode as in text.
fn string(src: &str, start: usize, quote: u8) -> Option<(String, bool, usize)> {
    let b = src.as_bytes();
    let mut out = String::new();
    let mut i = start + 1;
    let mut run = i;
    while i < b.len() {
        let c = b[i];
        if c == quote {
            out.push_str(&src[run..i]);
            let cut = cut_to(&mut out, MAX_STR);
            return Some((out, cut, i + 1));
        }
        if c == b'&'
            && let Some((ch, end)) = entity_at(src, i)
        {
            out.push_str(&src[run..i]);
            out.push(ch);
            i = end;
            run = i;
            continue;
        }
        if c == b'\\' {
            if i + 1 >= b.len() {
                return None;
            }
            out.push_str(&src[run..i]);
            let e = b[i + 1];
            match e {
                b'"' => out.push('"'),
                b'\'' => out.push('\''),
                b'\\' => out.push('\\'),
                b'n' => out.push('\n'),
                b't' => out.push('\t'),
                _ => {
                    out.push('\\');
                    run = i + 1;
                    i += 1;
                    continue;
                }
            }
            i += 2;
            run = i;
            continue;
        }
        i += 1;
    }
    None
}
