//! Word diff for `Diff` (6.6): tokens, Myers O(ND) with the edit distance capped at 256, merged segments.

use serde::{Deserialize, Serialize};

pub const MAX_EDITS: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SegOp {
    Same,
    Add,
    Del,
}

impl SegOp {
    pub fn name(self) -> &'static str {
        match self {
            SegOp::Same => "same",
            SegOp::Add => "add",
            SegOp::Del => "del",
        }
    }
}

fn is_ideograph(c: char) -> bool {
    matches!(c as u32,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2A6DF | 0x2A700..=0x2EBEF
        | 0x2F800..=0x2FA1F | 0x30000..=0x323AF)
}

#[derive(PartialEq, Eq)]
enum Class {
    Word,
    Space,
    Single,
}

fn class(c: char) -> Class {
    if is_ideograph(c) {
        Class::Single
    } else if c.is_alphanumeric() {
        Class::Word
    } else if c.is_whitespace() {
        Class::Space
    } else {
        Class::Single
    }
}

/// Runs of letters and digits, runs of whitespace, and every other character alone. An ideograph is one token.
pub fn tokens(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut prev: Option<Class> = None;
    for (i, c) in s.char_indices() {
        let k = class(c);
        let joins = matches!(
            (&prev, &k),
            (Some(Class::Word), Class::Word) | (Some(Class::Space), Class::Space)
        );
        if !joins && i > start {
            out.push(&s[start..i]);
            start = i;
        }
        prev = Some(k);
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

/// The segments of `before` → `after`. Adjacent segments with the same op are merged.
pub fn segments(before: &str, after: &str) -> Vec<(SegOp, String)> {
    let a = tokens(before);
    let b = tokens(after);
    let mut pre = 0;
    while pre < a.len() && pre < b.len() && a[pre] == b[pre] {
        pre += 1;
    }
    let mut suf = 0;
    while suf < a.len() - pre && suf < b.len() - pre && a[a.len() - 1 - suf] == b[b.len() - 1 - suf]
    {
        suf += 1;
    }
    let mid_a = &a[pre..a.len() - suf];
    let mid_b = &b[pre..b.len() - suf];
    let Some(script) = myers(mid_a, mid_b) else {
        let mut out = Vec::new();
        if !before.is_empty() {
            out.push((SegOp::Del, before.to_string()));
        }
        if !after.is_empty() {
            out.push((SegOp::Add, after.to_string()));
        }
        return out;
    };
    let mut out: Vec<(SegOp, String)> = Vec::new();
    let mut push = |op: SegOp, text: &str| {
        if text.is_empty() {
            return;
        }
        match out.last_mut() {
            Some((last, s)) if *last == op => s.push_str(text),
            _ => out.push((op, text.to_string())),
        }
    };
    for t in &a[..pre] {
        push(SegOp::Same, t);
    }
    for (op, t) in script {
        push(op, t);
    }
    for t in &a[a.len() - suf..] {
        push(SegOp::Same, t);
    }
    out
}

/// The edit script, or `None` when the edit distance is over the cap.
fn myers<'a>(a: &[&'a str], b: &[&'a str]) -> Option<Vec<(SegOp, &'a str)>> {
    let n = a.len() as isize;
    let m = b.len() as isize;
    let max = ((n + m) as usize).min(MAX_EDITS) as isize;
    let offset = max + 1;
    let width = (2 * max + 3) as usize;
    let mut v = vec![0isize; width];
    let mut trace: Vec<Vec<isize>> = Vec::new();
    let mut found = None;
    'outer: for d in 0..=max {
        trace.push(v.clone());
        let mut k = -d;
        while k <= d {
            let ki = (k + offset) as usize;
            let mut x = if k == -d || (k != d && v[ki - 1] < v[ki + 1]) {
                v[ki + 1]
            } else {
                v[ki - 1] + 1
            };
            let mut y = x - k;
            while x < n && y < m && a[x as usize] == b[y as usize] {
                x += 1;
                y += 1;
            }
            v[ki] = x;
            if x >= n && y >= m {
                found = Some(d);
                break 'outer;
            }
            k += 2;
        }
    }
    let d_end = found?;
    let mut script = Vec::new();
    let (mut x, mut y) = (n, m);
    for d in (1..=d_end).rev() {
        let v = &trace[d as usize];
        let k = x - y;
        let ki = (k + offset) as usize;
        let prev_k = if k == -d || (k != d && v[ki - 1] < v[ki + 1]) {
            k + 1
        } else {
            k - 1
        };
        let prev_x = v[(prev_k + offset) as usize];
        let prev_y = prev_x - prev_k;
        while x > prev_x && y > prev_y {
            script.push((SegOp::Same, a[(x - 1) as usize]));
            x -= 1;
            y -= 1;
        }
        if x == prev_x {
            script.push((SegOp::Add, b[(y - 1) as usize]));
        } else {
            script.push((SegOp::Del, a[(x - 1) as usize]));
        }
        x = prev_x;
        y = prev_y;
    }
    while x > 0 && y > 0 {
        script.push((SegOp::Same, a[(x - 1) as usize]));
        x -= 1;
        y -= 1;
    }
    script.reverse();
    Some(script)
}
