//! The closed expression grammar (4.3): parser and evaluator. No function values, no user calls, no assignment,
//! no loops.

use serde_json::{Map, Value};

use crate::date::{later, parse_time, print_date, print_time, read_date};
use crate::format::{format, locale_text, parse_number, round_to, to_fixed};
use crate::lex::{self, Closes, Lexed};
use crate::value::{
    MAX_ITEMS, MAX_STR, as_f64, concat_text, num, strict_eq, truthy, utf16_len, weight,
};

pub const MAX_NODES: usize = 4096;
pub const MAX_NESTING: usize = 64;
/// The tallest expression tree. Every walk of a tree (evaluation, drop, clone) recurses once per level, and a flat
/// chain such as `1+1+…` is one level per operator, so this bound keeps them inside a 2 MiB thread stack.
pub const MAX_HEIGHT: u32 = 256;
pub const MAX_STEPS: u32 = 10_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Un {
    Not,
    Neg,
    Plus,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bin {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Pow,
    Eq,
    Ne,
    /// `==` and `!=`: a number equals its text.
    LooseEq,
    LooseNe,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Builtin {
    Round,
    Min,
    Max,
    Format,
    Pow,
    Floor,
    Ceil,
    Abs,
    Sqrt,
    Number,
    ToFixed,
    ToLocale,
    Days,
    AddDays,
    Minutes,
    AddMinutes,
}

impl Builtin {
    /// The functions of the grammar. A `Math.` before one of them is read past.
    fn named(name: &str) -> Option<Builtin> {
        Some(match name {
            "round" => Builtin::Round,
            "min" => Builtin::Min,
            "max" => Builtin::Max,
            "format" => Builtin::Format,
            "pow" => Builtin::Pow,
            "floor" => Builtin::Floor,
            "ceil" => Builtin::Ceil,
            "abs" => Builtin::Abs,
            "sqrt" => Builtin::Sqrt,
            "Number" | "parseFloat" => Builtin::Number,
            "days" => Builtin::Days,
            "addDays" => Builtin::AddDays,
            "minutes" => Builtin::Minutes,
            "addMinutes" => Builtin::AddMinutes,
            _ => return None,
        })
    }

    /// The two methods of a number that views print with.
    fn method(name: &str) -> Option<Builtin> {
        Some(match name {
            "toFixed" => Builtin::ToFixed,
            "toLocaleString" => Builtin::ToLocale,
            _ => return None,
        })
    }
}

const CALLS: &str = "only round, min, max, abs, floor, ceil, pow, sqrt, format, days, addDays, minutes and \
                     addMinutes can be called";
/// Past the days of the years 1 to 9999, so a day plus this many is in no year of a date.
const MAX_DAYS: f64 = 4e6;
const MAX_MINUTES: f64 = 1e9;

#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    Const(Value),
    Name(Box<str>),
    Array(Vec<Expr>),
    Object(Vec<(String, Expr)>),
    Unary(Un, Box<Expr>),
    Bin(Bin, Box<Expr>, Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    Cond(Box<Expr>, Box<Expr>, Box<Expr>),
    Member(Box<Expr>, Box<str>),
    Index(Box<Expr>, Box<Expr>),
    Call(Builtin, Vec<Expr>),
    /// A template string: its texts and `${…}` parts in order.
    Template(Vec<Expr>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrCode {
    Syntax,
    Limit,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParseError {
    /// Byte offset in the expression source.
    pub at: usize,
    pub code: ErrCode,
    pub message: String,
}

impl Expr {
    pub fn is_const(&self) -> bool {
        match self {
            Expr::Const(_) => true,
            Expr::Name(_) => false,
            Expr::Array(items) | Expr::Call(_, items) | Expr::Template(items) => {
                items.iter().all(Expr::is_const)
            }
            Expr::Object(props) => props.iter().all(|(_, e)| e.is_const()),
            Expr::Unary(_, a) | Expr::Member(a, _) => a.is_const(),
            Expr::Bin(_, a, b) | Expr::And(a, b) | Expr::Or(a, b) | Expr::Index(a, b) => {
                a.is_const() && b.is_const()
            }
            Expr::Cond(a, b, c) => a.is_const() && b.is_const() && c.is_const(),
        }
    }

    /// Every state name the expression reads.
    pub fn names<'a>(&'a self, out: &mut Vec<&'a str>) {
        match self {
            Expr::Const(_) => {}
            Expr::Name(n) => {
                if !out.contains(&&**n) {
                    out.push(n);
                }
            }
            Expr::Array(items) | Expr::Call(_, items) | Expr::Template(items) => {
                items.iter().for_each(|e| e.names(out));
            }
            Expr::Object(props) => props.iter().for_each(|(_, e)| e.names(out)),
            Expr::Unary(_, a) | Expr::Member(a, _) => a.names(out),
            Expr::Bin(_, a, b) | Expr::And(a, b) | Expr::Or(a, b) | Expr::Index(a, b) => {
                a.names(out);
                b.names(out);
            }
            Expr::Cond(a, b, c) => {
                a.names(out);
                b.names(out);
                c.names(out);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Tokens

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64),
    Str(String),
    Ident(String),
    Template(Vec<Piece>),
    P(&'static str),
    End,
}

/// A piece of a template string.
#[derive(Clone, Debug, PartialEq)]
enum Piece {
    Text(String),
    /// The byte range of the expression in a `${…}`.
    Code(usize, usize),
}

struct Lexer<'a> {
    src: &'a str,
    pos: usize,
}

const PUNCT: [&str; 28] = [
    "===", "!==", "==", "!=", "<=", ">=", "&&", "||", "<", ">", "+", "-", "**", "*", "/", "%", "!",
    "?", ":", ".", ",", "(", ")", "[", "]", "{", "}", "...",
];

impl<'a> Lexer<'a> {
    fn err(&self, at: usize, message: impl Into<String>) -> ParseError {
        ParseError {
            at,
            code: ErrCode::Syntax,
            message: message.into(),
        }
    }

    fn skip_ws(&mut self) {
        let b = self.src.as_bytes();
        while self.pos < b.len() && matches!(b[self.pos], b' ' | b'\t' | b'\r' | b'\n') {
            self.pos += 1;
        }
    }

    fn next(&mut self) -> Result<(Tok, usize), ParseError> {
        self.skip_ws();
        let start = self.pos;
        let b = self.src.as_bytes();
        if start >= b.len() {
            return Ok((Tok::End, start));
        }
        let c = b[start];
        if c.is_ascii_digit() || (c == b'.' && start + 1 < b.len() && b[start + 1].is_ascii_digit())
        {
            return self.number(start).map(|t| (t, start));
        }
        if c == b'"' || c == b'\'' {
            return self.string(start, c).map(|t| (t, start));
        }
        if c == b'`' {
            return self.template(start).map(|t| (t, start));
        }
        if c.is_ascii_alphabetic() || c == b'_' || c == b'$' {
            let mut i = start + 1;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'$') {
                i += 1;
            }
            self.pos = i;
            return Ok((Tok::Ident(self.src[start..i].to_string()), start));
        }
        if self.src[start..].starts_with("...") {
            self.pos = start + 3;
            return Ok((Tok::P("..."), start));
        }
        for p in PUNCT {
            if self.src[start..].starts_with(p) {
                self.pos = start + p.len();
                return Ok((Tok::P(p), start));
            }
        }
        if self.src[start..].starts_with("=>") {
            return Err(self.err(start, "no arrow functions"));
        }
        if c == b'=' {
            return Err(self.err(start, "no assignment; use === to compare"));
        }
        let ch = self.src[start..].chars().next().unwrap_or('?');
        Err(self.err(start, format!("unexpected character {ch:?}")))
    }

    fn number(&mut self, start: usize) -> Result<Tok, ParseError> {
        let b = self.src.as_bytes();
        let mut i = start;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i < b.len() && b[i] == b'.' {
            i += 1;
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
        }
        if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
            let mut j = i + 1;
            if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
                j += 1;
            }
            let digits = j;
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            if j == digits {
                return Err(self.err(i, "a number's exponent needs digits"));
            }
            i = j;
        }
        if i < b.len() && (b[i].is_ascii_alphabetic() || b[i] == b'_') {
            return Err(self.err(i, "a number runs into a name"));
        }
        self.pos = i;
        let x: f64 = self.src[start..i]
            .parse()
            .map_err(|_| self.err(start, "not a number"))?;
        Ok(Tok::Num(x))
    }

    /// A template string at `start` (the backtick). Escapes are those of `string` but `\u`.
    fn template(&mut self, start: usize) -> Result<Tok, ParseError> {
        let b = self.src.as_bytes();
        let mut pieces = Vec::new();
        let mut text = String::new();
        let mut i = start + 1;
        while i < b.len() {
            match b[i] {
                b'`' => {
                    if text.len() > MAX_STR {
                        return Err(ParseError {
                            at: start,
                            code: ErrCode::Limit,
                            message: "a string is longer than 8 KiB".into(),
                        });
                    }
                    if !text.is_empty() {
                        pieces.push(Piece::Text(text));
                    }
                    self.pos = i + 1;
                    return Ok(Tok::Template(pieces));
                }
                b'$' if b.get(i + 1) == Some(&b'{') => {
                    let Some(close) = find_close(b, i + 2) else {
                        return Err(self.err(i, "a ${ in a template string has no }"));
                    };
                    if !text.is_empty() {
                        pieces.push(Piece::Text(std::mem::take(&mut text)));
                    }
                    pieces.push(Piece::Code(i + 2, close));
                    i = close + 1;
                }
                _ => {
                    let escaped = b[i] == b'\\';
                    let mut rest = self.src[i + usize::from(escaped)..].chars();
                    let Some(c) = rest.next() else { break };
                    text.push(match c {
                        'n' if escaped => '\n',
                        't' if escaped => '\t',
                        c => c,
                    });
                    i += usize::from(escaped) + c.len_utf8();
                }
            }
        }
        Err(self.err(start, "a string has no closing quote"))
    }

    fn string(&mut self, start: usize, quote: u8) -> Result<Tok, ParseError> {
        let mut out = String::new();
        let mut chars = self.src[start + 1..].char_indices();
        let mut pending_high: Option<u32> = None;
        loop {
            let Some((off, c)) = chars.next() else {
                return Err(self.err(start, "a string has no closing quote"));
            };
            if c != '\\' {
                flush_high(&mut pending_high, &mut out);
            }
            if c as u32 == quote as u32 {
                self.pos = start + 1 + off + 1;
                if out.len() > MAX_STR {
                    return Err(ParseError {
                        at: start,
                        code: ErrCode::Limit,
                        message: "a string is longer than 8 KiB".into(),
                    });
                }
                return Ok(Tok::Str(out));
            }
            if c != '\\' {
                out.push(c);
                continue;
            }
            let Some((eoff, e)) = chars.next() else {
                return Err(self.err(start, "a string has no closing quote"));
            };
            if e != 'u' {
                flush_high(&mut pending_high, &mut out);
            }
            match e {
                'n' => out.push('\n'),
                't' => out.push('\t'),
                'r' => out.push('\r'),
                'b' => out.push('\u{8}'),
                'f' => out.push('\u{c}'),
                'v' => out.push('\u{b}'),
                '0' => out.push('\0'),
                'u' => {
                    let hex_start = start + 1 + eoff + 1;
                    let hex = self.src.get(hex_start..hex_start + 4).unwrap_or("");
                    let code = if hex.len() == 4 && hex.bytes().all(|h| h.is_ascii_hexdigit()) {
                        u32::from_str_radix(hex, 16).ok()
                    } else {
                        None
                    };
                    let Some(code) = code else {
                        return Err(self.err(start + 1 + eoff, "\\u needs 4 hex digits"));
                    };
                    for _ in 0..4 {
                        chars.next();
                    }
                    if (0xD800..0xDC00).contains(&code) {
                        flush_high(&mut pending_high, &mut out);
                        pending_high = Some(code);
                    } else if (0xDC00..0xE000).contains(&code) {
                        match pending_high.take() {
                            Some(high) => {
                                let full = 0x10000 + ((high - 0xD800) << 10) + (code - 0xDC00);
                                out.push(char::from_u32(full).unwrap_or('\u{FFFD}'));
                            }
                            None => out.push('\u{FFFD}'),
                        }
                    } else {
                        flush_high(&mut pending_high, &mut out);
                        out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                    }
                }
                other => out.push(other),
            }
        }
    }
}

fn flush_high(pending: &mut Option<u32>, out: &mut String) {
    if pending.take().is_some() {
        out.push('\u{FFFD}');
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Parser

struct Parser<'a> {
    lex: Lexer<'a>,
    tok: Tok,
    at: usize,
    nodes: usize,
    depth: usize,
    /// The height of the tree the last parse step returned.
    h: u32,
}

/// Parse a whole expression. The source is the text between `{` and its `}`.
pub fn parse(src: &str) -> Result<Expr, ParseError> {
    let mut lex = Lexer { src, pos: 0 };
    let (tok, at) = lex.next()?;
    let mut p = Parser {
        lex,
        tok,
        at,
        nodes: 0,
        depth: 0,
        h: 0,
    };
    if p.tok == Tok::End {
        return Err(p.err("an empty {} has no expression"));
    }
    let e = p.expr()?;
    if p.tok != Tok::End {
        return Err(p.err(format!("unexpected {} after the expression", p.describe())));
    }
    Ok(e)
}

impl Parser<'_> {
    fn err(&self, message: impl Into<String>) -> ParseError {
        ParseError {
            at: self.at,
            code: ErrCode::Syntax,
            message: message.into(),
        }
    }

    fn describe(&self) -> String {
        match &self.tok {
            Tok::Num(_) => "a number".into(),
            Tok::Str(_) => "a string".into(),
            Tok::Ident(n) => format!("{n:?}"),
            Tok::Template(_) => "a template string".into(),
            Tok::P(p) => format!("{p:?}"),
            Tok::End => "the end".into(),
        }
    }

    fn bump(&mut self) -> Result<Tok, ParseError> {
        let (next, at) = self.lex.next()?;
        self.at = at;
        Ok(std::mem::replace(&mut self.tok, next))
    }

    fn eat(&mut self, p: &'static str) -> Result<bool, ParseError> {
        if self.tok == Tok::P(p) {
            self.bump()?;
            return Ok(true);
        }
        Ok(false)
    }

    fn expect(&mut self, p: &'static str) -> Result<(), ParseError> {
        if self.eat(p)? {
            return Ok(());
        }
        Err(self.err(format!("expected {p:?}, found {}", self.describe())))
    }

    fn node(&mut self) -> Result<(), ParseError> {
        self.nodes += 1;
        if self.nodes > MAX_NODES {
            return Err(ParseError {
                at: self.at,
                code: ErrCode::Limit,
                message: "the expression has more than 4,096 parts".into(),
            });
        }
        Ok(())
    }

    /// The height of a node over children of height `kids`.
    fn grow(&mut self, kids: u32) -> Result<u32, ParseError> {
        let h = kids + 1;
        if h > MAX_HEIGHT {
            return Err(ParseError {
                at: self.at,
                code: ErrCode::Limit,
                message: "the expression is more than 256 levels deep".into(),
            });
        }
        Ok(h)
    }

    fn enter(&mut self) -> Result<(), ParseError> {
        self.depth += 1;
        if self.depth > MAX_NESTING {
            return Err(ParseError {
                at: self.at,
                code: ErrCode::Limit,
                message: "the expression nests deeper than 64".into(),
            });
        }
        Ok(())
    }

    fn expr(&mut self) -> Result<Expr, ParseError> {
        self.enter()?;
        let c = self.or()?;
        let hc = self.h;
        let out = if self.eat("?")? {
            let a = self.expr()?;
            let ha = self.h;
            self.expect(":")?;
            let b = self.expr()?;
            self.node()?;
            self.h = self.grow(hc.max(ha).max(self.h))?;
            Expr::Cond(Box::new(c), Box::new(a), Box::new(b))
        } else {
            c
        };
        self.depth -= 1;
        Ok(out)
    }

    fn or(&mut self) -> Result<Expr, ParseError> {
        let mut left = self.and()?;
        let mut h = self.h;
        while self.eat("||")? {
            let right = self.and()?;
            self.node()?;
            h = self.grow(h.max(self.h))?;
            left = Expr::Or(Box::new(left), Box::new(right));
        }
        self.h = h;
        Ok(left)
    }

    fn and(&mut self) -> Result<Expr, ParseError> {
        let mut left = self.eq()?;
        let mut h = self.h;
        while self.eat("&&")? {
            let right = self.eq()?;
            self.node()?;
            h = self.grow(h.max(self.h))?;
            left = Expr::And(Box::new(left), Box::new(right));
        }
        self.h = h;
        Ok(left)
    }

    fn binary_loop(
        &mut self,
        ops: &[(&'static str, Bin)],
        next: fn(&mut Self) -> Result<Expr, ParseError>,
    ) -> Result<Expr, ParseError> {
        let mut left = next(self)?;
        let mut h = self.h;
        'outer: loop {
            for (p, op) in ops {
                if self.eat(p)? {
                    let right = next(self)?;
                    self.node()?;
                    h = self.grow(h.max(self.h))?;
                    left = Expr::Bin(*op, Box::new(left), Box::new(right));
                    continue 'outer;
                }
            }
            self.h = h;
            return Ok(left);
        }
    }

    fn eq(&mut self) -> Result<Expr, ParseError> {
        self.binary_loop(
            &[
                ("===", Bin::Eq),
                ("!==", Bin::Ne),
                ("==", Bin::LooseEq),
                ("!=", Bin::LooseNe),
            ],
            Self::cmp,
        )
    }

    fn cmp(&mut self) -> Result<Expr, ParseError> {
        self.binary_loop(
            &[
                ("<=", Bin::Le),
                (">=", Bin::Ge),
                ("<", Bin::Lt),
                (">", Bin::Gt),
            ],
            Self::add,
        )
    }

    fn add(&mut self) -> Result<Expr, ParseError> {
        self.binary_loop(&[("+", Bin::Add), ("-", Bin::Sub)], Self::mul)
    }

    fn mul(&mut self) -> Result<Expr, ParseError> {
        self.binary_loop(
            &[("*", Bin::Mul), ("/", Bin::Div), ("%", Bin::Rem)],
            Self::unary,
        )
    }

    fn unary(&mut self) -> Result<Expr, ParseError> {
        let op = if self.eat("!")? {
            Some(Un::Not)
        } else if self.eat("-")? {
            Some(Un::Neg)
        } else if self.eat("+")? {
            Some(Un::Plus)
        } else {
            None
        };
        match op {
            Some(op) => {
                self.enter()?;
                let inner = self.unary()?;
                self.depth -= 1;
                self.node()?;
                self.h = self.grow(self.h)?;
                Ok(Expr::Unary(op, Box::new(inner)))
            }
            None => self.power(),
        }
    }

    /// `a ** b`, from right to left. It binds closer than a sign before it, so `-2 ** 2` is `-4`.
    fn power(&mut self) -> Result<Expr, ParseError> {
        let base = self.post()?;
        let h = self.h;
        if !self.eat("**")? {
            return Ok(base);
        }
        self.enter()?;
        let exponent = self.unary()?;
        self.depth -= 1;
        self.node()?;
        self.h = self.grow(h.max(self.h))?;
        Ok(Expr::Bin(Bin::Pow, Box::new(base), Box::new(exponent)))
    }

    /// The arguments of a call after its name; the height of the call goes to `h`.
    fn args(&mut self, first: Option<Expr>, h: u32) -> Result<Vec<Expr>, ParseError> {
        self.expect("(")?;
        let mut args: Vec<Expr> = first.into_iter().collect();
        let mut h = h;
        loop {
            if self.eat(")")? {
                break;
            }
            args.push(self.expr()?);
            h = h.max(self.h);
            if self.eat(")")? {
                break;
            }
            self.expect(",")?;
        }
        self.h = self.grow(h)?;
        Ok(args)
    }

    /// The parts of a template string.
    fn template(&mut self, pieces: Vec<Piece>) -> Result<Expr, ParseError> {
        let mut h = 0;
        let mut parts = Vec::with_capacity(pieces.len());
        for piece in pieces {
            self.node()?;
            match piece {
                Piece::Text(text) => parts.push(Expr::Const(Value::String(text))),
                Piece::Code(from, to) => {
                    parts.push(self.inside(from, to)?);
                    h = h.max(self.h);
                }
            }
        }
        self.h = self.grow(h)?;
        Ok(Expr::Template(parts))
    }

    /// `<Badge tone="success">Up</Badge>` where a value goes, such as in a list of cells: its text.
    fn element(&mut self, at: usize) -> Result<Expr, ParseError> {
        self.enter()?;
        let src = self.lex.src;
        let unclosed = |at| ParseError {
            at,
            code: ErrCode::Syntax,
            message: "this tag does not close".into(),
        };
        let mut closes = Closes::default();
        let mut pos = at;
        let mut open = 0u32;
        let mut parts = Vec::new();
        let mut text = String::new();
        let mut h = 0;
        loop {
            if pos >= src.len() {
                return Err(unclosed(at));
            }
            let Lexed::Tok(tok, next) = lex::next(src, pos, true, &mut closes) else {
                return Err(unclosed(at));
            };
            pos = next;
            match tok {
                lex::Tok::Start(tag) => {
                    self.node()?;
                    open += u32::from(!tag.self_closing);
                }
                lex::Tok::End(_) => open = open.saturating_sub(1),
                lex::Tok::Text(s) => text.push_str(s),
                lex::Tok::Char(c) => text.push(c),
                lex::Tok::Ws(_) => {
                    let starts = text.is_empty() && parts.is_empty();
                    if !starts && !text.ends_with(' ') {
                        text.push(' ');
                    }
                }
                lex::Tok::Expr { src: code, at } => {
                    self.node()?;
                    if !text.is_empty() {
                        parts.push(Expr::Const(Value::String(std::mem::take(&mut text))));
                    }
                    parts.push(self.inside(at, at + code.len())?);
                    h = h.max(self.h);
                }
                lex::Tok::Comment => {}
                lex::Tok::Bad { at, .. }
                | lex::Tok::Stray { at, .. }
                | lex::Tok::Unclosed { at, .. } => return Err(unclosed(at)),
            }
            if open == 0 {
                break;
            }
        }
        text.truncate(text.trim_end().len());
        self.lex.pos = pos;
        self.bump()?;
        self.depth -= 1;
        self.h = self.grow(h)?;
        if parts.is_empty() {
            return Ok(Expr::Const(Value::String(text)));
        }
        if !text.is_empty() {
            parts.push(Expr::Const(Value::String(text)));
        }
        Ok(Expr::Template(parts))
    }

    /// The expression between two bytes of the source, read in place, so its errors point at it.
    fn inside(&mut self, from: usize, to: usize) -> Result<Expr, ParseError> {
        let inner = Lexer {
            src: &self.lex.src[..to],
            pos: from,
        };
        let after = std::mem::replace(&mut self.lex, inner);
        let (tok, at) = (self.tok.clone(), self.at);
        self.bump()?;
        let e = self.expr()?;
        if self.tok != Tok::End {
            return Err(self.err(format!(
                "unexpected {} after the expression",
                self.describe()
            )));
        }
        (self.lex, self.tok, self.at) = (after, tok, at);
        Ok(e)
    }

    fn post(&mut self) -> Result<Expr, ParseError> {
        let mut e = self.primary()?;
        let mut h = self.h;
        loop {
            if self.eat(".")? {
                let Tok::Ident(name) = self.bump()? else {
                    return Err(self.err("expected a name after \".\""));
                };
                self.node()?;
                if self.tok == Tok::P("(")
                    && let Some(f) = Builtin::method(&name)
                {
                    e = Expr::Call(f, self.args(Some(e), h)?);
                    h = self.h;
                    continue;
                }
                h = self.grow(h)?;
                e = Expr::Member(Box::new(e), name.into());
            } else if self.eat("[")? {
                let index = self.expr()?;
                self.expect("]")?;
                self.node()?;
                h = self.grow(h.max(self.h))?;
                e = Expr::Index(Box::new(e), Box::new(index));
            } else if self.tok == Tok::P("(") {
                return Err(self.err(CALLS));
            } else {
                self.h = h;
                return Ok(e);
            }
        }
    }

    fn primary(&mut self) -> Result<Expr, ParseError> {
        self.node()?;
        let at = self.at;
        self.h = 1;
        match self.bump()? {
            Tok::Num(x) => Ok(Expr::Const(num(x))),
            Tok::Str(s) => Ok(Expr::Const(Value::String(s))),
            Tok::Ident(name) => match name.as_str() {
                "true" => Ok(Expr::Const(Value::Bool(true))),
                "false" => Ok(Expr::Const(Value::Bool(false))),
                "null" | "undefined" => Ok(Expr::Const(Value::Null)),
                "Math" if self.tok == Tok::P(".") => {
                    self.bump()?;
                    let f = match self.bump()? {
                        Tok::Ident(name) if self.tok == Tok::P("(") => Builtin::named(&name),
                        _ => None,
                    };
                    match f {
                        Some(f) => Ok(Expr::Call(f, self.args(None, 0)?)),
                        None => Err(self.err(CALLS)),
                    }
                }
                _ if self.tok == Tok::P("(") && Builtin::named(&name).is_some() => {
                    let f = Builtin::named(&name).unwrap_or(Builtin::Format);
                    Ok(Expr::Call(f, self.args(None, 0)?))
                }
                _ if self.tok == Tok::P("(") => Err(ParseError {
                    at,
                    code: ErrCode::Syntax,
                    message: format!("{name} is not a function; {CALLS}"),
                }),
                _ => Ok(Expr::Name(name.into())),
            },
            Tok::Template(pieces) => {
                self.enter()?;
                let e = self.template(pieces)?;
                self.depth -= 1;
                Ok(e)
            }
            Tok::P("(") => {
                let e = self.expr()?;
                self.expect(")")?;
                Ok(e)
            }
            Tok::P("<") if matches!(self.tok, Tok::Ident(_)) => self.element(at),
            Tok::P("[") => {
                self.enter()?;
                let mut items = Vec::new();
                let mut h = 0;
                loop {
                    if self.eat("]")? {
                        break;
                    }
                    if self.tok == Tok::P("...") {
                        return Err(self.err("no spread"));
                    }
                    let item = self.expr()?;
                    h = h.max(self.h);
                    if items.len() < MAX_ITEMS {
                        items.push(item);
                    }
                    if self.eat("]")? {
                        break;
                    }
                    self.expect(",")?;
                }
                self.depth -= 1;
                self.h = self.grow(h)?;
                Ok(Expr::Array(items))
            }
            Tok::P("{") => {
                self.enter()?;
                let mut props = Vec::new();
                let mut h = 0;
                loop {
                    if self.eat("}")? {
                        break;
                    }
                    let key = match self.bump()? {
                        Tok::Ident(n) => n,
                        Tok::Str(s) => s,
                        Tok::Num(x) => crate::value::fmt_num(x),
                        Tok::P("...") => return Err(self.err("no spread")),
                        _ => return Err(self.err("expected a key")),
                    };
                    self.expect(":")?;
                    let value = self.expr()?;
                    h = h.max(self.h);
                    props.push((key, value));
                    if self.eat("}")? {
                        break;
                    }
                    self.expect(",")?;
                }
                self.depth -= 1;
                self.h = self.grow(h)?;
                Ok(Expr::Object(props))
            }
            Tok::End => Err(ParseError {
                at,
                code: ErrCode::Syntax,
                message: "the expression ends early".into(),
            }),
            Tok::P(p) => Err(ParseError {
                at,
                code: ErrCode::Syntax,
                message: format!("unexpected {p:?}"),
            }),
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Evaluation

/// Where a name's value comes from. `None`: no such state name.
pub trait Scope {
    fn get(&self, name: &str) -> Option<&Value>;
}

pub struct NoScope;

impl Scope for NoScope {
    fn get(&self, _name: &str) -> Option<&Value> {
        None
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EvalError {
    /// `limit`, `name` (no state has it) or `expr`.
    pub code: &'static str,
    pub message: String,
}

struct Abort;

struct Ev<'s> {
    scope: &'s dyn Scope,
    steps: u32,
    errors: Vec<EvalError>,
    /// A date or a time that nobody picked yet was read: what has no value because of it is no error.
    unset: bool,
}

/// Evaluate with the budgets of 4.3. A failed part gives `null` and one error; an expression over budget gives
/// `null` and a `limit` error.
pub fn eval(e: &Expr, scope: &dyn Scope) -> (Value, Vec<EvalError>) {
    eval_in(e, scope, &mut 0)
}

/// `eval` on a budget that several expressions share: `steps` holds what was spent before, and after.
pub fn eval_in(e: &Expr, scope: &dyn Scope, steps: &mut u32) -> (Value, Vec<EvalError>) {
    let mut ev = Ev {
        scope,
        steps: *steps,
        errors: Vec::new(),
        unset: false,
    };
    let r = ev.eval(e);
    *steps = ev.steps;
    match r {
        Ok(v) => (v, ev.errors),
        Err(Abort) => {
            ev.errors.push(EvalError {
                code: "limit",
                message: "the expression is over its budget".into(),
            });
            (Value::Null, ev.errors)
        }
    }
}

impl Ev<'_> {
    fn fail(&mut self, message: impl Into<String>) -> Value {
        self.fail_as("expr", message.into())
    }

    fn fail_as(&mut self, code: &'static str, message: String) -> Value {
        if self.errors.len() < 4 && !self.unset {
            self.errors.push(EvalError { code, message });
        }
        Value::Null
    }

    /// The day or the time in an argument; `""` is one that nobody picked yet.
    fn moment(&mut self, v: Option<&Value>, read: fn(&str) -> Option<i64>) -> Option<i64> {
        let text = v?.as_str()?;
        self.unset |= text.is_empty();
        read(text)
    }

    fn step(&mut self) -> Result<(), Abort> {
        self.charge(1)
    }

    fn charge(&mut self, n: usize) -> Result<(), Abort> {
        self.steps = self.steps.saturating_add(n.min(u32::MAX as usize) as u32);
        if self.steps > MAX_STEPS {
            return Err(Abort);
        }
        Ok(())
    }

    fn eval(&mut self, e: &Expr) -> Result<Value, Abort> {
        self.step()?;
        Ok(match e {
            Expr::Const(v) => v.clone(),
            Expr::Name(n) => match self.scope.get(n) {
                Some(v) => {
                    let left = (MAX_STEPS - self.steps.min(MAX_STEPS)) as usize;
                    self.charge(weight(v, left + 1))?;
                    v.clone()
                }
                None => self.fail_as("name", format!("no State or bind has the name {n}")),
            },
            Expr::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(self.eval(item)?);
                }
                Value::Array(out)
            }
            Expr::Object(props) => {
                let mut out = Map::new();
                for (k, item) in props {
                    let v = self.eval(item)?;
                    out.insert(k.clone(), v);
                }
                Value::Object(out)
            }
            Expr::Unary(op, a) => {
                let v = self.eval(a)?;
                match op {
                    Un::Not => Value::Bool(!truthy(&v)),
                    Un::Neg | Un::Plus => match to_num(&v) {
                        Some(x) => num(if *op == Un::Neg { -x } else { x }),
                        None => self.fail("- and + need a number"),
                    },
                }
            }
            Expr::Bin(op, a, b) => {
                let l = self.eval(a)?;
                let r = self.eval(b)?;
                self.binary(*op, &l, &r)?
            }
            Expr::And(a, b) => {
                let l = self.eval(a)?;
                if truthy(&l) { self.eval(b)? } else { l }
            }
            Expr::Or(a, b) => {
                let l = self.eval(a)?;
                if truthy(&l) { l } else { self.eval(b)? }
            }
            Expr::Cond(c, a, b) => {
                let t = self.eval(c)?;
                if truthy(&t) {
                    self.eval(a)?
                } else {
                    self.eval(b)?
                }
            }
            Expr::Member(a, name) => {
                let v = self.eval(a)?;
                match v {
                    Value::Object(mut map) => map.remove(&**name).unwrap_or(Value::Null),
                    Value::Array(items) if &**name == "length" => num(items.len() as f64),
                    Value::String(s) if &**name == "length" => num(utf16_len(&s) as f64),
                    _ => Value::Null,
                }
            }
            Expr::Index(a, i) => {
                let v = self.eval(a)?;
                let i = self.eval(i)?;
                match (v, i) {
                    (Value::Array(mut items), Value::Number(n)) => match n.as_f64() {
                        Some(x) if x >= 0.0 && x.fract() == 0.0 && (x as usize) < items.len() => {
                            items.swap_remove(x as usize)
                        }
                        _ => Value::Null,
                    },
                    (Value::Object(mut map), Value::String(k)) => {
                        map.remove(&k).unwrap_or(Value::Null)
                    }
                    (Value::Object(mut map), Value::Number(n)) => map
                        .remove(&crate::value::fmt_num(n.as_f64().unwrap_or(0.0)))
                        .unwrap_or(Value::Null),
                    _ => Value::Null,
                }
            }
            Expr::Call(f, args) => {
                let mut vals = Vec::with_capacity(args.len());
                for a in args {
                    vals.push(self.eval(a)?);
                }
                self.call(*f, &vals)?
            }
            Expr::Template(parts) => {
                let mut s = String::new();
                for part in parts {
                    concat_text(&self.eval(part)?, &mut s);
                    if s.len() > MAX_STR {
                        return Err(Abort);
                    }
                }
                Value::String(s)
            }
        })
    }

    fn binary(&mut self, op: Bin, l: &Value, r: &Value) -> Result<Value, Abort> {
        Ok(match op {
            Bin::Add => {
                if l.is_string() || r.is_string() {
                    let mut s = String::new();
                    concat_text(l, &mut s);
                    concat_text(r, &mut s);
                    if s.len() > MAX_STR {
                        return Err(Abort);
                    }
                    Value::String(s)
                } else {
                    match (to_num(l), to_num(r)) {
                        (Some(x), Some(y)) => num(x + y),
                        _ => self.fail("+ needs two numbers or a string"),
                    }
                }
            }
            Bin::Sub | Bin::Mul | Bin::Div | Bin::Rem | Bin::Pow => match (to_num(l), to_num(r)) {
                (Some(x), Some(y)) => num(match op {
                    Bin::Sub => x - y,
                    Bin::Mul => x * y,
                    Bin::Div => x / y,
                    Bin::Pow => x.powf(y),
                    _ => x % y,
                }),
                _ => self.fail("arithmetic needs numbers"),
            },
            Bin::Eq => Value::Bool(strict_eq(l, r)),
            Bin::Ne => Value::Bool(!strict_eq(l, r)),
            Bin::LooseEq => Value::Bool(loose_eq(l, r)),
            Bin::LooseNe => Value::Bool(!loose_eq(l, r)),
            Bin::Lt | Bin::Le | Bin::Gt | Bin::Ge => {
                let ord = match (l, r) {
                    (Value::String(x), Value::String(y)) => Some(x.cmp(y)),
                    _ => match (to_num(l), to_num(r)) {
                        (Some(x), Some(y)) => x.partial_cmp(&y),
                        _ => None,
                    },
                };
                Value::Bool(match ord {
                    Some(o) => match op {
                        Bin::Lt => o.is_lt(),
                        Bin::Le => o.is_le(),
                        Bin::Gt => o.is_gt(),
                        _ => o.is_ge(),
                    },
                    None => false,
                })
            }
        })
    }

    fn call(&mut self, f: Builtin, args: &[Value]) -> Result<Value, Abort> {
        Ok(match f {
            Builtin::Round => {
                let Some(x) = args.first().and_then(to_num) else {
                    return Ok(self.fail("round needs a number"));
                };
                let d = match args.get(1) {
                    None | Some(Value::Null) => 0,
                    Some(v) => match as_f64(v) {
                        Some(d) if d.fract() == 0.0 => d.clamp(0.0, 6.0) as u32,
                        _ => return Ok(self.fail("round's digits must be a whole number")),
                    },
                };
                num(round_to(x, d))
            }
            Builtin::Min | Builtin::Max => {
                for a in args {
                    if let Value::Array(items) = a {
                        self.charge(items.len())?;
                    }
                }
                let mut best: Option<f64> = None;
                let mut take = |x: f64| {
                    best = Some(match best {
                        None => x,
                        Some(b) if f == Builtin::Min => b.min(x),
                        Some(b) => b.max(x),
                    });
                };
                for a in args {
                    match a {
                        Value::Array(items) => items.iter().filter_map(to_num).for_each(&mut take),
                        a => to_num(a).into_iter().for_each(&mut take),
                    }
                }
                best.map_or(Value::Null, num)
            }
            Builtin::Format => {
                let Some(x) = args.first() else {
                    return Ok(self.fail("format needs a value"));
                };
                let kind = args.get(1).and_then(Value::as_str);
                self.unset |= matches!(kind, Some("date" | "weekday")) && x.as_str() == Some("");
                if self.unset
                    && matches!(x, Value::Null | Value::String(_))
                    && x.as_str().is_none_or(str::is_empty)
                {
                    return Ok(Value::Null);
                }
                let out = format(x, args.get(1), args.get(2));
                if out.as_str().is_some_and(|s| s.len() > MAX_STR) {
                    return Err(Abort);
                }
                out
            }
            Builtin::Pow => match (args.first().and_then(to_num), args.get(1).and_then(to_num)) {
                (Some(x), Some(y)) => num(x.powf(y)),
                _ => self.fail("pow needs two numbers"),
            },
            Builtin::Days => {
                let (a, b) = (
                    self.moment(args.first(), read_date),
                    self.moment(args.get(1), read_date),
                );
                match a.zip(b) {
                    Some((a, b)) => num((b - a) as f64),
                    None => self.fail("days needs two dates such as \"2027-01-05\""),
                }
            }
            Builtin::AddDays => {
                let n = args.get(1).and_then(to_num);
                let n = n.filter(|n| n.fract() == 0.0 && n.abs() <= MAX_DAYS);
                match self.moment(args.first(), read_date).zip(n) {
                    Some((day, n)) => match print_date(day + n as i64) {
                        Some(date) => Value::String(date),
                        None => self.fail("addDays leaves the years 1 to 9999"),
                    },
                    None => self.fail(
                        "addDays needs a date such as \"2027-01-05\" and a whole number of days",
                    ),
                }
            }
            Builtin::Minutes => {
                let (a, b) = (
                    self.moment(args.first(), parse_time),
                    self.moment(args.get(1), parse_time),
                );
                match a.zip(b) {
                    Some((a, b)) => num(later(b, -a) as f64),
                    None => self.fail("minutes needs two times such as \"09:30\""),
                }
            }
            Builtin::AddMinutes => {
                let n = args.get(1).and_then(to_num).map(f64::round);
                let n = n.filter(|n| n.abs() <= MAX_MINUTES);
                match self.moment(args.first(), parse_time).zip(n) {
                    Some((time, n)) => Value::String(print_time(later(time, n as i64))),
                    None => self
                        .fail("addMinutes needs a time such as \"09:30\" and a number of minutes"),
                }
            }
            Builtin::Floor
            | Builtin::Ceil
            | Builtin::Abs
            | Builtin::Sqrt
            | Builtin::Number
            | Builtin::ToFixed
            | Builtin::ToLocale => {
                let Some(x) = args.first().and_then(to_num) else {
                    return Ok(self.fail("a number function needs a number"));
                };
                match f {
                    Builtin::Floor => num(x.floor()),
                    Builtin::Ceil => num(x.ceil()),
                    Builtin::Abs => num(x.abs()),
                    Builtin::Sqrt => num(x.sqrt()),
                    Builtin::ToFixed => Value::String(to_fixed(x, args.get(1))),
                    Builtin::ToLocale => Value::String(locale_text(x, args.get(2))),
                    _ => num(x),
                }
            }
        })
    }
}

/// What JS reads as a number: a number, its text, true and false; a blank text is 0. `null` is no number here, so a
/// value that failed stays blank and does not count as 0.
fn to_num(v: &Value) -> Option<f64> {
    match v {
        Value::Number(_) => as_f64(v),
        Value::String(s) if s.trim().is_empty() => Some(0.0),
        Value::String(s) => parse_number(s),
        Value::Bool(b) => Some(f64::from(u8::from(*b))),
        _ => None,
    }
}

fn loose_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(_), Value::String(_)) | (Value::String(_), Value::Number(_)) => {
            to_num(a).is_some_and(|x| to_num(b) == Some(x))
        }
        _ => strict_eq(a, b),
    }
}

/// Find the `}` that closes the `{` just before `start`, skipping string literals. `None`: not in `src` yet.
pub fn find_close(src: &[u8], start: usize) -> Option<usize> {
    let mut depth = 1usize;
    let mut i = start;
    while i < src.len() {
        match src[i] {
            b'"' | b'\'' | b'`' => {
                let q = src[i];
                i += 1;
                while i < src.len() && src[i] != q {
                    if src[i] == b'\\' {
                        i += 1;
                    }
                    i += 1;
                }
                if i >= src.len() {
                    return None;
                }
            }
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}
