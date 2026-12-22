//! Fence scanner (4.1): finds the `ui` and `ui-request` fences of an entry text whose opener starts at column 0, line
//! by line, as the text grows. Openers with 1-3 spaces still open and close code blocks, but never count: both clients
//! align only top-level code blocks, and such a fence is usually inside a list item. A fence body is the fence's
//! content lines with the opener's indentation removed, joined by `\n`.

use std::borrow::Cow;

pub const MAX_UI_FENCES: usize = 16;
const MAX_WORD: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FenceKind {
    Inline,
    Marker,
}

fn is_bidi(c: char) -> bool {
    matches!(c as u32, 0x202A..=0x202E | 0x2066..=0x2069 | 0x200E | 0x200F | 0x061C)
}

/// The text without the bidi controls the page removes (`link-rule.ts` `isBidiControl`).
pub fn strip_bidi(s: &str) -> Cow<'_, str> {
    let bytes = s.as_bytes();
    let maybe = memchr::memchr2(0xE2, 0xD8, bytes).is_some();
    if !maybe || !s.chars().any(is_bidi) {
        return Cow::Borrowed(s);
    }
    Cow::Owned(s.chars().filter(|c| !is_bidi(*c)).collect())
}

fn is_space_code(b: u8) -> bool {
    b == 0x20 || (0x09..=0x0d).contains(&b)
}

fn is_word_code(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'+' || b == b'#' || b == b'-' || b == b'_'
}

fn is_break_code(b: u8) -> bool {
    matches!(b, b'{' | b'}' | b',' | b':' | b'=' | b';')
}

/// The page's `fenceWord` (`code-lang.ts`), byte for byte: the lower-case first word of an info string, or `None`.
pub fn fence_word(info: &str) -> Option<String> {
    let b = info.as_bytes();
    let end = b.len();
    let mut at = 0;
    while at < end && is_space_code(b[at]) {
        at += 1;
    }
    if at < end && b[at] == b'{' {
        at += 1;
        while at < end && is_space_code(b[at]) {
            at += 1;
        }
    }
    if at < end && b[at] == b'.' {
        at += 1;
    }
    let start = at;
    while at < end && is_word_code(b[at]) {
        at += 1;
        if at - start > MAX_WORD {
            return None;
        }
    }
    if at == start {
        return None;
    }
    if at < end && !is_space_code(b[at]) && !is_break_code(b[at]) {
        return None;
    }
    Some(info[start..at].to_ascii_lowercase())
}

struct Opener<'a> {
    ch: u8,
    count: usize,
    indent: usize,
    info: &'a str,
}

fn leading_spaces(line: &[u8]) -> usize {
    line.iter().take_while(|&&b| b == b' ').count()
}

fn opener(line: &str) -> Option<Opener<'_>> {
    let b = line.as_bytes();
    let indent = leading_spaces(b);
    if indent > 3 || indent >= b.len() {
        return None;
    }
    let ch = b[indent];
    if ch != b'`' && ch != b'~' {
        return None;
    }
    let count = b[indent..].iter().take_while(|&&c| c == ch).count();
    if count < 3 {
        return None;
    }
    let info = &line[indent + count..];
    if ch == b'`' && info.contains('`') {
        return None;
    }
    Some(Opener {
        ch,
        count,
        indent,
        info,
    })
}

fn is_closer(line: &[u8], ch: u8, count: usize) -> bool {
    let indent = leading_spaces(line);
    if indent > 3 {
        return false;
    }
    let run = line[indent..].iter().take_while(|&&c| c == ch).count();
    run >= count
        && line[indent + run..]
            .iter()
            .all(|&c| c == b' ' || c == b'\t' || c == b'\r')
}

/// A partial line that may still turn into a closer.
fn may_close(line: &[u8], ch: u8) -> bool {
    let indent = leading_spaces(line);
    if indent > 3 {
        return false;
    }
    let run = line[indent..].iter().take_while(|&&c| c == ch).count();
    line[indent + run..]
        .iter()
        .all(|&c| c == b' ' || c == b'\t' || c == b'\r')
}

#[derive(Clone, Debug)]
pub struct FenceSpan {
    pub kind: FenceKind,
    /// Byte offset in the entry text where the opener line starts.
    pub opener_at: usize,
    pub body: String,
    /// The closer line arrived, or the text ended.
    pub settled: bool,
    ch: u8,
    count: usize,
    indent: usize,
    pending_nl: bool,
    /// Bytes of the current line already put into the body.
    line_fed: usize,
}

#[derive(Clone, Copy, Debug)]
enum State {
    Top,
    Other { ch: u8, count: usize },
    Ui(usize),
}

#[derive(Clone, Debug)]
pub struct Scan {
    pub text: String,
    line_start: usize,
    state: State,
    pub fences: Vec<FenceSpan>,
    pub done: bool,
    /// Every fence counts as `Inline`, whatever its word and indent (the pass fallback, 14.5).
    any_word: bool,
}

impl Default for Scan {
    fn default() -> Self {
        Self::new()
    }
}

impl Scan {
    pub fn new() -> Self {
        Self {
            text: String::new(),
            line_start: 0,
            state: State::Top,
            fences: Vec::new(),
            done: false,
            any_word: false,
        }
    }

    /// A scanner that takes every fence of any word.
    pub fn any_word() -> Self {
        Self {
            any_word: true,
            ..Self::new()
        }
    }

    /// Add text at the end (already free of bidi controls).
    pub fn push(&mut self, s: &str) {
        if self.done || s.is_empty() {
            return;
        }
        self.text.push_str(s);
        while let Some(nl) = memchr::memchr(b'\n', &self.text.as_bytes()[self.line_start..]) {
            let end = self.line_start + nl;
            self.line(self.line_start, end);
            self.line_start = end + 1;
        }
        if self.line_start < self.text.len()
            && let State::Ui(i) = self.state
        {
            self.partial(i);
        }
    }

    /// The text ended: the last line counts as complete and every open fence settles.
    pub fn finish(&mut self) {
        if self.done {
            return;
        }
        if self.line_start < self.text.len() {
            let end = self.text.len();
            self.line(self.line_start, end);
            self.line_start = end;
        }
        for f in &mut self.fences {
            f.settled = true;
        }
        self.state = State::Top;
        self.done = true;
    }

    fn line(&mut self, start: usize, end: usize) {
        let state = self.state;
        match state {
            State::Top => {
                let line = &self.text[start..end];
                let Some(o) = opener(line) else { return };
                let word = fence_word(o.info);
                let kind = match word.as_deref() {
                    _ if self.any_word => Some(FenceKind::Inline),
                    _ if o.indent > 0 => None,
                    Some("ui") => Some(FenceKind::Inline),
                    Some("ui-request") => Some(FenceKind::Marker),
                    _ => None,
                };
                match kind {
                    Some(kind) if self.fences.len() < MAX_UI_FENCES => {
                        self.fences.push(FenceSpan {
                            kind,
                            opener_at: start,
                            body: String::new(),
                            settled: false,
                            ch: o.ch,
                            count: o.count,
                            indent: o.indent,
                            pending_nl: false,
                            line_fed: 0,
                        });
                        self.state = State::Ui(self.fences.len() - 1);
                    }
                    _ => {
                        self.state = State::Other {
                            ch: o.ch,
                            count: o.count,
                        }
                    }
                }
            }
            State::Other { ch, count } => {
                if is_closer(&self.text.as_bytes()[start..end], ch, count) {
                    self.state = State::Top;
                }
            }
            State::Ui(i) => {
                let (ch, count) = (self.fences[i].ch, self.fences[i].count);
                if is_closer(&self.text.as_bytes()[start..end], ch, count) {
                    let f = &mut self.fences[i];
                    f.settled = true;
                    f.pending_nl = false;
                    f.line_fed = 0;
                    self.state = State::Top;
                    return;
                }
                let mut stop = end;
                if stop > start && self.text.as_bytes()[stop - 1] == b'\r' {
                    stop -= 1;
                }
                self.feed(i, start, stop, true);
            }
        }
    }

    fn partial(&mut self, i: usize) {
        let start = self.line_start;
        let mut end = self.text.len();
        let ch = self.fences[i].ch;
        if may_close(&self.text.as_bytes()[start..end], ch) {
            return;
        }
        if self.text.as_bytes()[end - 1] == b'\r' {
            end -= 1;
        }
        self.feed(i, start, end, false);
    }

    /// Put the line bytes `[start, end)` that the body does not hold yet into it.
    fn feed(&mut self, i: usize, start: usize, end: usize, complete: bool) {
        let f = &mut self.fences[i];
        let line = &self.text.as_bytes()[start..end];
        let strip = line
            .iter()
            .take(f.indent)
            .take_while(|&&b| b == b' ')
            .count();
        let from = strip.max(f.line_fed);
        let has_new = from < line.len();
        if has_new || complete {
            if f.pending_nl {
                f.body.push('\n');
                f.pending_nl = false;
            }
            if has_new {
                f.body.push_str(&self.text[start + from..end]);
                f.line_fed = line.len();
            }
        }
        if complete {
            f.pending_nl = true;
            f.line_fed = 0;
        }
    }
}
