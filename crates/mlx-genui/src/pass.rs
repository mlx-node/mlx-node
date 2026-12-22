//! The UI pass (section 14): the marker body, the pass text, and the note texts that list errors.

use serde_json::Value;

use crate::expr::{self, ErrCode, NoScope};
use crate::scan::{FenceKind, Scan};
use crate::value::note_object;
use crate::wire::UiError;

pub const MAX_MARKER: usize = 16 * 1024;

#[derive(Clone, Debug, PartialEq)]
pub struct MarkerReq {
    pub intent: String,
    pub data: Value,
}

fn line_col(body: &str, at: usize) -> (u32, u32) {
    let mut at = at.min(body.len());
    while !body.is_char_boundary(at) {
        at -= 1;
    }
    let before = &body[..at];
    let line = before.matches('\n').count() as u32 + 1;
    let start = before.rfind('\n').map_or(0, |i| i + 1);
    (line, before[start..].chars().count() as u32 + 1)
}

fn error(body: &str, at: usize, code: &str, message: String) -> UiError {
    let (line, col) = line_col(body, at);
    UiError {
        line,
        col,
        code: code.to_string(),
        message,
    }
}

/// The marker body: one constant object with a string `intent` and any `data` (14.2).
pub fn parse_marker(body: &str) -> Result<MarkerReq, UiError> {
    if body.len() > MAX_MARKER {
        return Err(error(
            body,
            MAX_MARKER,
            "limit",
            "a ui-request is longer than 16 KiB".into(),
        ));
    }
    let lead = body.len() - body.trim_start().len();
    let src = body.trim();
    if src.is_empty() {
        return Err(error(
            body,
            0,
            "required",
            "a ui-request needs {intent: \"…\"}".into(),
        ));
    }
    let e = expr::parse(src).map_err(|err| {
        let code = if err.code == ErrCode::Limit {
            "limit"
        } else {
            "syntax"
        };
        error(body, lead + err.at, code, err.message)
    })?;
    if !e.is_const() {
        return Err(error(
            body,
            lead,
            "syntax",
            "a ui-request holds only constants, no names".into(),
        ));
    }
    let (value, _) = expr::eval(&e, &NoScope);
    let Value::Object(mut map) = value else {
        return Err(error(
            body,
            lead,
            "syntax",
            "a ui-request is one {object}".into(),
        ));
    };
    let intent = match map.remove("intent") {
        Some(Value::String(s)) if !s.trim().is_empty() => s,
        _ => {
            return Err(error(
                body,
                lead,
                "required",
                "a ui-request needs intent: \"…\"".into(),
            ));
        }
    };
    Ok(MarkerReq {
        intent,
        data: map.remove("data").unwrap_or(Value::Null),
    })
}

/// One pass text being read: the model's answer to the pass, and the ui fence in it.
#[derive(Clone, Debug)]
pub struct PassRun {
    pub text: String,
    pub scan: Scan,
    pub done: bool,
    /// The body when the text has no `ui` fence: the first fence of any word, or the whole text.
    fallback: Option<String>,
}

fn fallback_body(text: &str) -> String {
    let mut scan = Scan::any_word();
    scan.push(text);
    scan.finish();
    match scan.fences.into_iter().next() {
        Some(f) => f.body,
        None => text.trim().to_string(),
    }
}

impl PassRun {
    pub fn new(text: String) -> Self {
        let mut scan = Scan::new();
        scan.push(&text);
        Self {
            text,
            scan,
            done: false,
            fallback: None,
        }
    }

    pub fn extend(&mut self, text: String) {
        let delta = &text[self.text.len()..];
        self.scan.push(delta);
        self.text = text;
    }

    pub fn finish(&mut self) {
        self.scan.finish();
        self.done = true;
        if !self.scan.fences.iter().any(|f| f.kind == FenceKind::Inline) {
            self.fallback = Some(fallback_body(&self.text));
        }
    }

    /// The fence body the pass tree reads.
    pub fn body(&self) -> &str {
        if let Some(f) = self
            .scan
            .fences
            .iter()
            .find(|f| f.kind == FenceKind::Inline)
        {
            return &f.body;
        }
        self.fallback.as_deref().unwrap_or("")
    }
}

/// `- line 3, column 14, syntax: expected ">"` per error.
pub fn error_lines(errors: &[UiError]) -> String {
    let mut out = String::new();
    for e in errors {
        out.push_str(&format!(
            "- line {}, column {}, {}: {}\n",
            e.line, e.col, e.code, e.message
        ));
    }
    out
}

pub const NOTE_MARKER: &str = "Portato ui event 1";

/// The hidden note of a Button or Option that sent (12.4).
pub fn send_note(
    ordinal: u32,
    verb: &str,
    label: &str,
    values: &serde_json::Map<String, Value>,
) -> String {
    let mut label_json = String::new();
    crate::value::json_string(label, &mut label_json);
    let mut v = String::new();
    note_object(values, &mut v);
    format!(
        "{NOTE_MARKER}\nThe person {verb} {label_json} in block {} of your answer.\nThe values of that block now: {v}",
        ordinal + 1
    )
}

/// The hidden note of Fix (12.5).
pub fn fix_note(ordinal: u32, errors: &[UiError]) -> String {
    let mut lines = error_lines(errors);
    if lines.is_empty() {
        lines.push_str("- nothing in it could be drawn\n");
    }
    format!(
        "{NOTE_MARKER}\nBlock {} of your answer did not draw. Its errors:\n{lines}Write that block again, fixed, as one new ```ui fence. Say nothing about the error.",
        ordinal + 1
    )
}
