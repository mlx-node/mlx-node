//! Tolerant tree builder (4.2, 4.4, 4.5): a stack of open elements over the tokens of `lex`, with implicit closes,
//! text runs, limits and node ids. It keeps its state at the last complete token, so an append reads only the tail.

use serde_json::Value;

use crate::catalog::{Content, Tag};
use crate::code;
use crate::expr::{self, ErrCode, Expr, NoScope};
use crate::lex::{self, Lexed, RawVal, StartTag, Tok};
use crate::route::before_areas;
use crate::value::{display_text, fmt_num, json_size};

pub const MAX_BODY: usize = 64 * 1024;
pub const MAX_NODES: usize = 2000;
pub const MAX_DEPTH: u16 = 24;
pub const MAX_TEXT: usize = 16 * 1024;
pub const MAX_NAMES: usize = 64;
pub const MAX_STATE_VALUE: usize = 16 * 1024;
pub const MAX_ERRORS: usize = 20;
/// Bytes of a key after escaping. A node id joins one segment per level, so an id stays under 25 × 129 + 24 =
/// 3,249 bytes; with no cap 7 levels of an 8 KiB key make 2,000 ids of 168 KiB.
pub const MAX_KEY: usize = 128;
/// Open tags at once. Every text token looks for its node through the open tags, and every end tag searches
/// them, so 10,000 unclosed `<b>` read the stack once per word. Later start tags are skipped.
pub const MAX_OPEN: usize = 256;

#[derive(Clone, Debug)]
pub enum AttrVal {
    Const(Value),
    Expr(Expr),
}

#[derive(Clone, Debug)]
pub struct Attr {
    pub name: Box<str>,
    pub val: AttrVal,
    pub at: u32,
}

#[derive(Clone, Debug)]
pub enum Seg {
    Lit(String),
    Expr(Expr, u32),
}

/// Whitespace of a text sink: whether content started (leading space is dropped) and the line breaks of a held run.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ws {
    pub started: bool,
    pub held: Option<u32>,
}

/// The children bookkeeping of a container (or of the fence root).
#[derive(Clone, Debug, Default)]
pub struct Holder {
    pub kids: Vec<u32>,
    pub next: u32,
    /// The implicit `Text` node that stray text goes into now.
    pub run: Option<u32>,
    pub keys: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct SNode {
    pub tag: Tag,
    /// An implicit `Text` node made from stray text.
    pub implicit: bool,
    /// A child-only tag outside its parent: sent as `Group`.
    pub orphan: bool,
    pub id: String,
    pub parent: Option<u32>,
    pub depth: u16,
    /// Byte offset of the start tag (of the first text for an implicit node).
    pub at: u32,
    pub attrs: Vec<Attr>,
    pub segs: Vec<Seg>,
    pub ws: Ws,
    pub text_len: usize,
    pub text_cut: bool,
    /// The raw text of a `Content::Raw` tag, up to `MAX_TEXT` bytes.
    pub raw: String,
    pub holder: Holder,
    /// Bit set of the state names the node reads.
    pub names: u64,
    pub closed: bool,
}

impl SNode {
    pub fn attr(&self, name: &str) -> Option<&Attr> {
        self.attrs.iter().find(|a| &*a.name == name)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RawError {
    pub at: u32,
    pub code: &'static str,
    pub message: String,
}

/// The state names of a fence: bit index → name, the `State` value, the first control that binds it.
#[derive(Clone, Debug, Default)]
pub struct Names {
    pub list: Vec<String>,
    pub decl: Vec<Option<Value>>,
    pub binds: Vec<Option<u32>>,
}

impl Names {
    pub fn index(&self, name: &str) -> Option<usize> {
        self.list.iter().position(|n| n == name)
    }

    fn bit(&mut self, name: &str) -> Option<usize> {
        if let Some(i) = self.index(name) {
            return Some(i);
        }
        if self.list.len() >= MAX_NAMES {
            return None;
        }
        self.list.push(name.to_string());
        self.decl.push(None);
        self.binds.push(None);
        Some(self.list.len() - 1)
    }

    pub fn declared(&self, i: usize) -> bool {
        self.decl[i].is_some() || self.binds[i].is_some()
    }
}

#[derive(Clone, Debug)]
enum Frame {
    Node {
        idx: u32,
        name: Box<str>,
        content: Content,
    },
    Flat {
        name: Box<str>,
    },
    Drop {
        name: Box<str>,
    },
    /// Raw text of a tag that stands where it draws nothing.
    Skip {
        name: Box<str>,
    },
}

impl Frame {
    fn name(&self) -> &str {
        match self {
            Frame::Node { name, .. }
            | Frame::Flat { name }
            | Frame::Drop { name }
            | Frame::Skip { name } => name,
        }
    }

    /// The name of a tag whose text is raw.
    fn raw_name(&self) -> Option<&str> {
        match self {
            Frame::Node {
                name,
                content: Content::Raw,
                ..
            }
            | Frame::Skip { name } => Some(name),
            _ => None,
        }
    }

    /// The frame of a tag that makes no node.
    fn without_node(self, tag: Option<&str>) -> Frame {
        match tag.and_then(Tag::lookup).map(Tag::content) {
            Some(Content::Raw) => Frame::Skip {
                name: self.name().into(),
            },
            _ => self,
        }
    }
}

enum Sink {
    Node(u32),
    Run(Option<u32>),
    Drop,
}

enum Place {
    Flatten,
    Drop,
    /// In a `Content::Story`: a part, or a text tag that is flattened.
    Story(u32),
    List(u32, Tag),
    Parts(Option<u32>),
}

#[derive(Clone, Debug, Default)]
pub struct Parser {
    pub pos: usize,
    skip: bool,
    stack: Vec<Frame>,
    pub root: Holder,
    pub nodes: Vec<SNode>,
    pub errors: Vec<RawError>,
    pub errors_over: u32,
    /// An error past the kept ones would block a pass round (`blocks_pass`).
    pub blocking_over: bool,
    pub names: Names,
    /// Bit set of the names that an expression reads.
    pub reads: u64,
    /// Name bits declared or bound since the last `take_changes`.
    pub changed: u64,
    /// Nodes made or changed since the last `take_changes`.
    pub dirty: Vec<u32>,
    pub roots_changed: bool,
    pub settled: bool,
    pub over_cap: bool,
    limit_nodes: bool,
    limit_depth: bool,
    limit_names: bool,
    limit_open: bool,
    closes: lex::Closes,
}

/// The error codes a pass round must not settle with (14.5).
pub fn blocks_pass(code: &str) -> bool {
    matches!(code, "syntax" | "required" | "name")
}

/// The name in `<State name="amount" value={5} />`, which means `<State amount={5} />`: a constant name and one value.
fn named_state(attrs: &[Attr]) -> Option<&str> {
    let mut name = None;
    let mut values = 0;
    for a in attrs {
        match (&*a.name, &a.val) {
            ("key" | "when", _) => {}
            ("name", AttrVal::Const(Value::String(s))) => name = Some(s.as_str()),
            ("value" | "initial" | "default" | "initialValue" | "defaultValue", _) => values += 1,
            _ => return None,
        }
    }
    let name = name?;
    let mut bytes = name.bytes();
    let is_name = bytes
        .next()
        .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_' || b == b'$')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'$');
    (is_name && values == 1).then_some(name)
}

fn escape_key(key: &str) -> String {
    let mut out = String::with_capacity(key.len());
    for c in key.chars() {
        match c {
            '/' => out.push_str("%2F"),
            '%' => out.push_str("%25"),
            c => out.push(c),
        }
    }
    out
}

fn floor_boundary(s: &str, max: usize) -> usize {
    let mut end = max.min(s.len());
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    end
}

impl Parser {
    /// Read the body bytes past `pos`. With `eof`, the body is final: every construct closes.
    pub fn feed(&mut self, body: &str, eof: bool) {
        if self.settled {
            return;
        }
        let end = if body.len() > MAX_BODY {
            self.over_cap = true;
            floor_boundary(body, MAX_BODY)
        } else {
            body.len()
        };
        let src = &body[..end];
        while self.pos < src.len() {
            if self.skip {
                match memchr::memchr(b'<', &src.as_bytes()[self.pos..]) {
                    Some(i) => {
                        self.pos += i;
                        self.skip = false;
                    }
                    None => {
                        self.pos = src.len();
                        break;
                    }
                }
                continue;
            }
            if let Some(name) = self.stack.last().and_then(Frame::raw_name) {
                let (end, next, closed) = match code::end_of(src, self.pos, eof, name) {
                    code::End::Tag(at, next) => (at, next, true),
                    code::End::Next(at) => (at, at, true),
                    code::End::Open(at) => (at, at, false),
                };
                self.put_raw(&src[self.pos..end]);
                self.pos = next;
                if !closed {
                    break;
                }
                self.pop();
                continue;
            }
            match lex::next(src, self.pos, eof, &mut self.closes) {
                Lexed::Incomplete => break,
                Lexed::Tok(tok, next) => {
                    let at = self.pos;
                    self.pos = next;
                    self.apply(tok, at);
                }
            }
        }
        if eof {
            self.settle();
        }
    }

    fn settle(&mut self) {
        while !self.stack.is_empty() {
            self.pop();
        }
        self.end_run(None);
        if self.over_cap {
            self.error(
                MAX_BODY,
                "limit",
                "the view is longer than 64 KiB; the rest is not drawn".into(),
            );
        }
        self.settled = true;
    }

    pub fn error(&mut self, at: usize, code: &'static str, message: String) {
        if self.errors.len() < MAX_ERRORS {
            self.errors.push(RawError {
                at: at as u32,
                code,
                message,
            });
        } else {
            self.errors_over += 1;
            self.blocking_over |= blocks_pass(code);
        }
    }

    fn expr_error(&mut self, at: usize, e: expr::ParseError) {
        let code = if e.code == ErrCode::Limit {
            "limit"
        } else {
            "syntax"
        };
        self.error(at + e.at, code, e.message);
    }

    fn apply(&mut self, tok: Tok<'_>, at: usize) {
        match tok {
            Tok::Text(s) => self.put_lit(s, at),
            Tok::Char(c) => {
                let mut buf = [0u8; 4];
                self.put_lit(c.encode_utf8(&mut buf), at);
            }
            Tok::Ws(breaks) => self.put_ws(breaks),
            Tok::Expr { src, at } => match expr::parse(src) {
                Ok(e) if self.is_areas(&e, at) => {}
                Ok(e) if e.is_const() => {
                    let open = self.open_text();
                    if open.is_some_and(|i| self.nodes[i as usize].text_cut) {
                        return;
                    }
                    let (v, errors) = expr::eval(&e, &NoScope);
                    for err in errors {
                        self.error(at, err.code, err.message);
                    }
                    let mut text = String::new();
                    display_text(&v, &mut text);
                    if !text.is_empty() || open.is_some_and(|i| self.nodes[i as usize].ws.started) {
                        self.put_lit(&text, at);
                    }
                }
                Ok(e) => self.put_expr(e, at),
                Err(err) => self.expr_error(at, err),
            },
            Tok::Comment => {}
            Tok::Start(t) => self.open(t),
            Tok::End(name) => self.close(name, at),
            Tok::Bad {
                at,
                resume,
                message,
            } => {
                self.error(at, "syntax", message.into());
                self.skip = true;
                self.pos = resume;
            }
            Tok::Stray { at, ch, message } => {
                self.error(at, "syntax", message.into());
                let mut buf = [0u8; 4];
                self.put_lit(ch.encode_utf8(&mut buf), at);
            }
            Tok::Unclosed { at, message } => self.error(at, "syntax", message.into()),
        }
    }

    fn holder(&mut self, parent: Option<u32>) -> &mut Holder {
        match parent {
            Some(i) => &mut self.nodes[i as usize].holder,
            None => &mut self.root,
        }
    }

    fn mark(&mut self, idx: u32) {
        self.dirty.push(idx);
    }

    fn mark_parent(&mut self, parent: Option<u32>) {
        match parent {
            Some(p) => self.mark(p),
            None => self.roots_changed = true,
        }
    }

    fn sink(&self) -> Sink {
        for f in self.stack.iter().rev() {
            match f {
                Frame::Flat { .. } => continue,
                Frame::Drop { .. } | Frame::Skip { .. } => return Sink::Drop,
                Frame::Node { idx, content, .. } => {
                    return match content {
                        Content::Inline | Content::Story => Sink::Node(*idx),
                        Content::Parts => Sink::Run(Some(*idx)),
                        Content::List(_) | Content::Raw | Content::Leaf => Sink::Drop,
                    };
                }
            }
        }
        Sink::Run(None)
    }

    fn place(&self) -> Place {
        match self.stack.last() {
            None => Place::Parts(None),
            Some(Frame::Flat { .. }) => Place::Flatten,
            Some(Frame::Drop { .. } | Frame::Skip { .. }) => Place::Drop,
            Some(Frame::Node { idx, content, .. }) => match content {
                Content::Inline => Place::Flatten,
                Content::Story => Place::Story(*idx),
                Content::Raw | Content::Leaf => Place::Drop,
                Content::List(child) => Place::List(*idx, *child),
                Content::Parts => Place::Parts(Some(*idx)),
            },
        }
    }

    fn put_ws(&mut self, breaks: u32) {
        let target = match self.sink() {
            Sink::Node(i) => Some(i),
            Sink::Run(c) => {
                let h = match c {
                    Some(i) => &self.nodes[i as usize].holder,
                    None => &self.root,
                };
                h.run
            }
            Sink::Drop => None,
        };
        if let Some(i) = target {
            let ws = &mut self.nodes[i as usize].ws;
            if ws.started {
                ws.held = Some(ws.held.unwrap_or(0) + breaks);
            }
        }
    }

    /// The node that text goes into now, if it exists.
    fn open_text(&self) -> Option<u32> {
        match self.sink() {
            Sink::Node(i) => Some(i),
            Sink::Run(c) => match c {
                Some(i) => self.nodes[i as usize].holder.run,
                None => self.root.run,
            },
            Sink::Drop => None,
        }
    }

    /// The node that text goes into now, making a `Text` run in a container when needed.
    fn text_target(&mut self, at: usize) -> Option<u32> {
        match self.sink() {
            Sink::Node(i) => Some(i),
            Sink::Drop => None,
            Sink::Run(c) => {
                if let Some(r) = self.holder(c).run {
                    return Some(r);
                }
                self.new_run(c, at)
            }
        }
    }

    fn new_run(&mut self, parent: Option<u32>, at: usize) -> Option<u32> {
        if self.nodes.len() >= MAX_NODES {
            self.node_limit(at);
            return None;
        }
        let depth = parent.map_or(1, |p| self.nodes[p as usize].depth + 1);
        let idx = self.nodes.len() as u32;
        let parent_id = parent.map(|p| self.nodes[p as usize].id.clone());
        let h = self.holder(parent);
        let index = h.next;
        h.next += 1;
        h.kids.push(idx);
        h.run = Some(idx);
        let seg = index.to_string();
        let id = match parent_id {
            Some(p) => format!("{p}/{seg}"),
            None => seg,
        };
        self.nodes.push(SNode {
            tag: Tag::Text,
            implicit: true,
            orphan: false,
            id,
            parent,
            depth,
            at: at as u32,
            attrs: Vec::new(),
            segs: Vec::new(),
            ws: Ws::default(),
            text_len: 0,
            text_cut: false,
            raw: String::new(),
            holder: Holder::default(),
            names: 0,
            closed: false,
        });
        self.mark(idx);
        self.mark_parent(parent);
        Some(idx)
    }

    fn end_run(&mut self, parent: Option<u32>) {
        if let Some(r) = self.holder(parent).run.take() {
            let n = &mut self.nodes[r as usize];
            n.closed = true;
            n.ws.held = None;
        }
    }

    /// Text into the current sink, after the held whitespace it follows. The text of one node stops at
    /// `MAX_TEXT` bytes, cut at a character edge, so every split of the body gives the same text.
    fn put_text(&mut self, s: &str, e: Option<Expr>, at: usize) {
        let Some(target) = self.text_target(at) else {
            return;
        };
        if self.nodes[target as usize].text_cut {
            return;
        }
        let bits = match &e {
            Some(e) => self.name_bits(e, at),
            None => 0,
        };
        let n = &mut self.nodes[target as usize];
        let sep = if n.ws.started {
            match n.ws.held.take() {
                Some(b) if b >= 2 => "\n\n",
                Some(_) => " ",
                None => "",
            }
        } else {
            n.ws.started = true;
            n.ws.held = None;
            ""
        };
        let room = MAX_TEXT - n.text_len;
        let mut add = String::with_capacity(sep.len() + s.len());
        add.push_str(sep);
        add.push_str(s);
        let mut cut_at = None;
        if add.len() > room {
            let keep = floor_boundary(&add, room);
            cut_at = Some(if keep <= sep.len() {
                at
            } else {
                at + keep - sep.len()
            });
            add.truncate(keep);
            n.text_cut = true;
        }
        n.text_len += add.len();
        if !add.is_empty() {
            match n.segs.last_mut() {
                Some(Seg::Lit(t)) => t.push_str(&add),
                _ => n.segs.push(Seg::Lit(add)),
            }
        }
        if let Some(e) = e.filter(|_| cut_at.is_none()) {
            n.segs.push(Seg::Expr(e, at as u32));
            n.names |= bits;
        }
        self.mark(target);
        if let Some(at) = cut_at {
            self.error(
                at,
                "limit",
                "a node's text is longer than 16 KiB; the rest is dropped".into(),
            );
        }
    }

    fn put_raw(&mut self, s: &str) {
        let Some(&Frame::Node { idx, .. }) = self.stack.last() else {
            return;
        };
        let n = &mut self.nodes[idx as usize];
        if s.is_empty() || n.text_cut {
            return;
        }
        let end = floor_boundary(s, MAX_TEXT - n.raw.len());
        n.text_cut = end < s.len();
        n.raw.push_str(&s[..end]);
        self.mark(idx);
    }

    fn put_lit(&mut self, s: &str, at: usize) {
        self.put_text(s, None, at);
    }

    /// The `Stop` that this text stands in.
    pub fn stop_of(&self, text: &SNode) -> Option<u32> {
        let parent = text.parent.filter(|_| text.implicit)?;
        let stop = &self.nodes[parent as usize];
        (stop.tag == Tag::Stop && !stop.orphan).then_some(parent)
    }

    /// `areas={…}` in the text of a `Stop` is an attribute of it, and with that of its `Route`.
    fn is_areas(&mut self, e: &Expr, at: usize) -> bool {
        let Sink::Run(parent) = self.sink() else {
            return false;
        };
        let Some(run) = self.holder(parent).run else {
            return false;
        };
        let text = &self.nodes[run as usize];
        let Some(stop) = self.stop_of(text) else {
            return false;
        };
        let Some(Seg::Lit(s)) = text.segs.last() else {
            return false;
        };
        let Some(rest) = before_areas(s).map(str::len) else {
            return false;
        };
        if let Some(Seg::Lit(s)) = self.nodes[run as usize].segs.last_mut() {
            s.truncate(rest);
        }
        let bits = self.name_bits(e, at);
        let n = &mut self.nodes[stop as usize];
        n.names |= bits;
        n.attrs.push(Attr {
            name: "areas".into(),
            val: AttrVal::Expr(e.clone()),
            at: at as u32,
        });
        self.mark(run);
        self.mark(stop);
        true
    }

    fn put_expr(&mut self, e: Expr, at: usize) {
        self.put_text("", Some(e), at);
    }

    fn name_bits(&mut self, e: &Expr, at: usize) -> u64 {
        let mut names = Vec::new();
        e.names(&mut names);
        let mut bits = 0u64;
        for name in names {
            match self.names.bit(name) {
                Some(b) => bits |= 1 << b,
                None if !self.limit_names => {
                    self.limit_names = true;
                    self.error(at, "limit", "a view has more than 64 state names".into());
                }
                None => {}
            }
        }
        self.reads |= bits;
        bits
    }

    fn node_limit(&mut self, at: usize) {
        if !self.limit_nodes {
            self.limit_nodes = true;
            self.error(
                at,
                "limit",
                "a view has more than 2,000 parts; the rest are skipped".into(),
            );
        }
    }

    fn open(&mut self, t: StartTag<'_>) {
        for (at, message) in &t.errors {
            self.error(*at, "syntax", (*message).into());
        }
        if t.name == Some("br") && matches!(self.place(), Place::Flatten | Place::Story(_)) {
            self.put_ws(2);
            return;
        }
        if !t.self_closing && self.stack.len() >= MAX_OPEN {
            if !self.limit_open {
                self.limit_open = true;
                self.error(
                    t.at,
                    "limit",
                    "a view has more than 256 open tags; later start tags are skipped".into(),
                );
            }
            return;
        }
        let name: Box<str> = t.name.unwrap_or("").into();
        let part = t
            .name
            .and_then(Tag::lookup)
            .filter(|tag| tag.stands_in_story());
        let parent = match self.place() {
            Place::Story(idx) if part.is_some() => {
                // Text after the part is a paragraph of its own.
                self.put_ws(2);
                part.map(|tag| (Some(idx), tag, false))
            }
            Place::Flatten | Place::Story(_) => {
                self.declare_only(&t);
                if !t.self_closing {
                    self.stack.push(Frame::Flat { name }.without_node(t.name));
                }
                return;
            }
            Place::Drop => {
                self.declare_only(&t);
                if !t.self_closing {
                    self.stack.push(Frame::Drop { name }.without_node(t.name));
                }
                return;
            }
            Place::List(idx, child) => {
                if t.name.and_then(Tag::lookup) != Some(child) {
                    self.declare_only(&t);
                    if !t.self_closing {
                        self.stack.push(Frame::Drop { name }.without_node(t.name));
                    }
                    return;
                }
                Some((Some(idx), child, false))
            }
            Place::Parts(c) => {
                let known = t.name.map(|n| (n, Tag::lookup(n)));
                // A part that is lost with no word of it is worse than one that a pass repairs.
                match known {
                    Some((n, None)) if t.self_closing && n.starts_with(char::is_uppercase) => {
                        self.error(t.at, "syntax", format!("there is no tag <{n}>"));
                    }
                    Some((n, Some(tag))) => {
                        if let Some(parent) = tag.parent() {
                            let parent = parent.name();
                            self.error(t.at, "syntax", format!("<{n}> goes inside <{parent}>"));
                        }
                    }
                    _ => {}
                }
                let tag = known.and_then(|(_, tag)| tag).unwrap_or(Tag::Group);
                Some((c, tag, tag.parent().is_some()))
            }
        };
        let Some((parent, tag, orphan)) = parent else {
            return;
        };
        let depth = parent.map_or(1, |p| self.nodes[p as usize].depth + 1);
        if depth > MAX_DEPTH {
            if !self.limit_depth {
                self.limit_depth = true;
                self.error(
                    t.at,
                    "limit",
                    "a view nests deeper than 24; deeper parts become text".into(),
                );
            }
            self.declare_only(&t);
            if !t.self_closing {
                let in_parts = matches!(self.place(), Place::Parts(_));
                self.stack.push(if in_parts {
                    Frame::Flat { name }.without_node(t.name)
                } else {
                    Frame::Drop { name }.without_node(t.name)
                });
            }
            return;
        }
        if self.nodes.len() >= MAX_NODES {
            self.node_limit(t.at);
            self.declare_only(&t);
            if !t.self_closing {
                self.stack.push(Frame::Drop { name }.without_node(t.name));
            }
            return;
        }
        self.end_run(parent);
        let idx = self.create(parent, tag, orphan, depth, &t);
        if t.self_closing {
            self.nodes[idx as usize].closed = true;
        } else {
            // Outside its parent the tag draws nothing, but what is in it does: `<Row>` around two `Stat`s.
            let content = if orphan && tag.content() != Content::Raw {
                Content::Parts
            } else {
                tag.content()
            };
            self.stack.push(Frame::Node { idx, name, content });
        }
    }

    fn read_attrs(&mut self, t: &StartTag<'_>) -> Vec<Attr> {
        let mut attrs: Vec<Attr> = Vec::with_capacity(t.attrs.len());
        for raw in &t.attrs {
            let val = match &raw.val {
                RawVal::True => AttrVal::Const(Value::Bool(true)),
                RawVal::Str { value, cut } => {
                    if *cut {
                        self.error(
                            raw.at,
                            "limit",
                            "a string is longer than 8 KiB; it is cut".into(),
                        );
                    }
                    // `when="years > 10"` for `when={years > 10}`.
                    let read = (raw.name == "when").then(|| expr::parse(value));
                    match read {
                        Some(Ok(e)) if !e.is_const() => AttrVal::Expr(e),
                        _ => AttrVal::Const(Value::String(value.clone())),
                    }
                }
                RawVal::Expr { src, .. }
                    if raw.name == "code" && code::of_template(src).is_some() =>
                {
                    AttrVal::Const(Value::String(code::of_template(src).unwrap_or_default()))
                }
                RawVal::Expr { src, at } => match expr::parse(src) {
                    // `bind={amount}` for `bind="amount"`.
                    Ok(Expr::Name(name)) if raw.name == "bind" => {
                        AttrVal::Const(Value::String(name.into()))
                    }
                    Ok(e) if e.is_const() => {
                        let (v, errors) = expr::eval(&e, &NoScope);
                        for err in errors {
                            self.error(*at, err.code, err.message);
                        }
                        AttrVal::Const(v)
                    }
                    Ok(e) => AttrVal::Expr(e),
                    Err(err) => {
                        self.expr_error(*at, err);
                        continue;
                    }
                },
            };
            attrs.retain(|a| &*a.name != raw.name);
            attrs.push(Attr {
                name: raw.name.into(),
                val,
                at: raw.at as u32,
            });
        }
        attrs
    }

    /// A `State` where no node can go (inside an inline or list tag) still declares its names.
    fn declare_only(&mut self, t: &StartTag<'_>) {
        if t.name == Some("State") {
            let attrs = self.read_attrs(t);
            self.declare(&attrs);
        }
    }

    fn create(
        &mut self,
        parent: Option<u32>,
        tag: Tag,
        orphan: bool,
        depth: u16,
        t: &StartTag<'_>,
    ) -> u32 {
        let attrs = self.read_attrs(t);
        let mut key: Option<String> = None;
        if let Some(a) = attrs.iter().find(|a| &*a.name == "key") {
            match &a.val {
                AttrVal::Const(Value::String(s)) => key = Some(s.clone()),
                AttrVal::Const(Value::Number(n)) => key = Some(fmt_num(n.as_f64().unwrap_or(0.0))),
                _ => {
                    let at = a.at as usize;
                    self.error(at, "prop", "key must be a constant string".into());
                }
            }
        }
        let parent_id = parent.map(|p| self.nodes[p as usize].id.clone());
        let mut duplicate = false;
        let h = self.holder(parent);
        let index = h.next;
        h.next += 1;
        let escaped = key.as_deref().map(escape_key);
        let long = escaped.as_ref().is_some_and(|k| k.len() > MAX_KEY);
        let seg = match key {
            Some(k) if !long && !h.keys.contains(&k) => {
                let seg = format!("={}", escaped.unwrap_or_default());
                h.keys.push(k);
                seg
            }
            Some(_) if long => index.to_string(),
            Some(_) => {
                duplicate = true;
                index.to_string()
            }
            None => index.to_string(),
        };
        if duplicate {
            self.error(
                t.at,
                "prop",
                "two parts share one key; the second uses its place".into(),
            );
        }
        if long {
            self.error(
                t.at,
                "prop",
                "a key is longer than 128 bytes; the part uses its place".into(),
            );
        }
        let id = match parent_id {
            Some(p) => format!("{p}/{seg}"),
            None => seg,
        };
        let mut bits = 0u64;
        for a in &attrs {
            if let AttrVal::Expr(e) = &a.val {
                bits |= self.name_bits(e, a.at as usize);
            }
        }
        let idx = self.nodes.len() as u32;
        self.holder(parent).kids.push(idx);
        if tag == Tag::State && !orphan {
            self.declare(&attrs);
        }
        if tag.is_control()
            && let Some(AttrVal::Const(Value::String(name))) =
                attrs.iter().find(|a| &*a.name == "bind").map(|a| &a.val)
            && !name.is_empty()
        {
            match self.names.bit(name) {
                Some(b) => {
                    if self.names.binds[b].is_none() {
                        self.names.binds[b] = Some(idx);
                        self.changed |= 1 << b;
                    }
                }
                None if !self.limit_names => {
                    self.limit_names = true;
                    self.error(t.at, "limit", "a view has more than 64 state names".into());
                }
                None => {}
            }
        }
        self.nodes.push(SNode {
            tag,
            implicit: false,
            orphan,
            id,
            parent,
            depth,
            at: t.at as u32,
            attrs,
            segs: Vec::new(),
            ws: Ws::default(),
            text_len: 0,
            text_cut: false,
            raw: String::new(),
            holder: Holder::default(),
            names: bits,
            closed: false,
        });
        self.mark(idx);
        self.mark_parent(parent);
        idx
    }

    fn declare(&mut self, attrs: &[Attr]) {
        let named = named_state(attrs);
        for a in attrs {
            if matches!(&*a.name, "key" | "when") {
                continue;
            }
            let at = a.at as usize;
            let name: &str = match named {
                Some(_) if &*a.name == "name" => continue,
                Some(name) => name,
                None => &a.name,
            };
            let AttrVal::Const(v) = &a.val else {
                self.error(
                    at,
                    "state",
                    format!("the first value of {name} must be a constant"),
                );
                continue;
            };
            let v = if json_size(v, MAX_STATE_VALUE) > MAX_STATE_VALUE {
                self.error(
                    at,
                    "limit",
                    format!("the value of {name} is larger than 16 KiB"),
                );
                Value::Null
            } else {
                v.clone()
            };
            match self.names.bit(name) {
                Some(b) if self.names.decl[b].is_some() => {
                    self.error(
                        at,
                        "state",
                        format!("{name} is declared twice; the first one wins"),
                    );
                }
                Some(b) => {
                    self.names.decl[b] = Some(v);
                    self.changed |= 1 << b;
                }
                None if !self.limit_names => {
                    self.limit_names = true;
                    self.error(at, "limit", "a view has more than 64 state names".into());
                }
                None => {}
            }
        }
    }

    fn pop(&mut self) {
        if let Some(Frame::Node { idx, .. }) = self.stack.pop() {
            self.end_run(Some(idx));
            let n = &mut self.nodes[idx as usize];
            n.closed = true;
            n.ws.held = None;
            self.mark(idx);
        }
    }

    fn close(&mut self, name: Option<&str>, at: usize) {
        match name {
            None => {
                if self.stack.is_empty() {
                    self.error(at, "syntax", "</> closes nothing".into());
                } else {
                    self.pop();
                }
            }
            Some(n) => match self.stack.iter().rposition(|f| f.name() == n) {
                Some(i) => {
                    while self.stack.len() > i {
                        self.pop();
                    }
                }
                None => self.error(at, "syntax", format!("</{n}> closes nothing that is open")),
            },
        }
    }

    /// The nodes and name bits that changed since the last call.
    pub fn take_changes(&mut self) -> (Vec<u32>, u64, bool) {
        let dirty = std::mem::take(&mut self.dirty);
        let changed = std::mem::take(&mut self.changed);
        let roots = std::mem::take(&mut self.roots_changed);
        (dirty, changed, roots)
    }
}
