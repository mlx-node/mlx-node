//! Tests of the engine (docs/intelligent-ui.md 17.1). Shared helpers live here.

pub mod alloc;
pub mod hooks;

mod catalog_tests;
mod code_tests;
mod date_tests;
mod diff_tests;
mod expr_tests;
mod failure_tests;
mod fixture_tests;
mod id_tests;
mod parts_tests;
mod pass_tests;
mod polish_tests;
mod review2_tests;
mod review3_tests;
mod review3a_tests;
mod review4_tests;
mod review_tests;
mod scan_tests;
mod state_tests;
mod store_tests;
mod stream_tests;
mod tolerance_tests;
mod travel_tests;

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use serde_json::{Value, json};

use crate::docs::Docs;
use crate::wire::{UiEntry, UiFenceMeta, UiLive, UiNode, UiOp, UiResult, UiTextChange};

pub fn fixed_clock() -> f64 {
    1_766_300_000_000.0
}

pub fn docs() -> Docs {
    let mut d = Docs::new(None).unwrap();
    d.clock = fixed_clock;
    d
}

pub fn docs_with(stored: Value) -> Docs {
    let mut d = Docs::new(Some(stored)).unwrap();
    d.clock = fixed_clock;
    d
}

pub fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// The corpus answers, sorted by name.
pub fn corpus() -> Vec<(String, String)> {
    let dir = crate_dir().join("fixtures/corpus");
    let mut out: Vec<(String, String)> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "md"))
        .map(|p| {
            let name = p.file_stem().unwrap().to_string_lossy().into_owned();
            (name, std::fs::read_to_string(&p).unwrap())
        })
        .collect();
    out.sort();
    out
}

pub fn text(entry: u32, text: &str, done: bool) -> UiTextChange {
    UiTextChange {
        entry,
        append: None,
        text: Some(text.to_string()),
        done,
    }
}

pub fn append(entry: u32, s: &str, done: bool) -> UiTextChange {
    UiTextChange {
        entry,
        append: Some(s.to_string()),
        text: None,
        done,
    }
}

pub fn update(d: &mut Docs, ch: UiTextChange) -> UiResult {
    d.update(&[ch]).unwrap()
}

/// Feed one whole text and settle it.
pub fn whole(entry: u32, s: &str) -> (Docs, UiResult) {
    let mut d = docs();
    let r = update(&mut d, text(entry, s, true));
    (d, r)
}

/// A small xorshift generator, so the tests need no crate.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Char boundaries of `s` strictly inside it.
pub fn splits(s: &str) -> Vec<usize> {
    (1..s.len()).filter(|&i| s.is_char_boundary(i)).collect()
}

/// Random chunk ends of 1-64 bytes, on char boundaries.
pub fn chunks(s: &str, rng: &mut Rng) -> Vec<usize> {
    let mut ends = Vec::new();
    let mut at = 0;
    while at < s.len() {
        let mut end = (at + 1 + rng.below(64)).min(s.len());
        while !s.is_char_boundary(end) {
            end += 1;
        }
        ends.push(end);
        at = end;
    }
    ends
}

/// Stream `s` as appends ending at `ends`, then settle.
pub fn stream(entry: u32, s: &str, ends: &[usize], done_with_last: bool) -> (Docs, Vec<UiResult>) {
    let mut d = docs();
    let mut out = Vec::new();
    let mut at = 0;
    for (i, &end) in ends.iter().enumerate() {
        let last = i + 1 == ends.len();
        let done = last && done_with_last;
        let ch = if i == 0 {
            text(entry, &s[..end], done)
        } else {
            append(entry, &s[at..end], done)
        };
        out.push(update(&mut d, ch));
        at = end;
    }
    if !done_with_last {
        out.push(update(&mut d, append(entry, "", true)));
    }
    (d, out)
}

/// What a client holds: per entry, per fence ordinal, the meta, the nodes by id and the live state.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClientFence {
    pub meta: Option<UiFenceMeta>,
    pub nodes: BTreeMap<String, UiNode>,
    pub live: Option<UiLive>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Client {
    pub entries: BTreeMap<u32, Vec<ClientFence>>,
}

impl Client {
    pub fn from_snapshot(snap: &[UiEntry]) -> Self {
        let mut c = Client::default();
        for entry in snap {
            let fences = c.entries.entry(entry.e).or_default();
            for fence in &entry.fences {
                let f = fence.f as usize;
                if fences.len() <= f {
                    fences.resize(f + 1, ClientFence::default());
                }
                fences[f] = ClientFence {
                    meta: Some(fence.meta.clone()),
                    nodes: fence
                        .nodes
                        .iter()
                        .map(|n| (n.id.clone(), n.clone()))
                        .collect(),
                    live: fence.live.clone(),
                };
            }
        }
        c
    }

    fn fence(&mut self, e: u32, f: u32) -> &mut ClientFence {
        let fences = self.entries.entry(e).or_default();
        let f = f as usize;
        if fences.len() <= f {
            fences.resize(f + 1, ClientFence::default());
        }
        &mut fences[f]
    }

    /// Apply ops as section 9.4 says; panics on an op a client could not apply.
    pub fn apply(&mut self, ops: &[UiOp]) {
        for op in ops {
            match op {
                UiOp::Fence { e, f, meta } => self.fence(*e, *f).meta = Some(meta.clone()),
                UiOp::Node { e, f, node } => {
                    let fence = self.fence(*e, *f);
                    assert!(fence.meta.is_some(), "node op before its fence: {op:?}");
                    fence.nodes.insert(node.id.clone(), node.clone());
                }
                UiOp::Text { e, f, id, append } => {
                    let node = self
                        .fence(*e, *f)
                        .nodes
                        .get_mut(id)
                        .unwrap_or_else(|| panic!("text op for unknown node {id}"));
                    node.text
                        .as_mut()
                        .expect("text op for a node with no text")
                        .push_str(append);
                }
                UiOp::Kids { e, f, id, append } => {
                    let fence = self.fence(*e, *f);
                    for k in append {
                        assert!(
                            fence.nodes.contains_key(k),
                            "kids op names {k} before its node op"
                        );
                    }
                    let node = fence
                        .nodes
                        .get_mut(id)
                        .unwrap_or_else(|| panic!("kids op for unknown node {id}"));
                    node.kids
                        .as_mut()
                        .expect("kids op for a node with no kids")
                        .extend(append.iter().cloned());
                }
                UiOp::Del { e, f, ids } => {
                    let fence = self.fence(*e, *f);
                    for id in ids {
                        assert!(fence.nodes.remove(id).is_some(), "del of unknown node {id}");
                    }
                }
                UiOp::Live { e, f, live } => self.fence(*e, *f).live = Some(live.clone()),
                UiOp::Drop { e, from } => {
                    if let Some(fences) = self.entries.get_mut(e) {
                        fences.truncate(*from as usize);
                    }
                }
                UiOp::Cut { from } => {
                    self.entries.retain(|e, _| e < from);
                }
            }
        }
        self.entries.retain(|_, f| !f.is_empty());
    }

    /// Every node a client can reach from the roots: what it draws.
    pub fn check_reachable(&self) {
        for fences in self.entries.values() {
            for fence in fences {
                let Some(meta) = &fence.meta else { continue };
                for r in &meta.roots {
                    assert!(fence.nodes.contains_key(r), "root {r} has no node");
                }
                for n in fence.nodes.values() {
                    for k in n.kids.iter().flatten() {
                        assert!(
                            fence.nodes.contains_key(k),
                            "kid {k} of {} has no node",
                            n.id
                        );
                    }
                }
            }
        }
    }
}

pub fn replay(results: &[UiResult]) -> Client {
    let mut c = Client::default();
    for r in results {
        c.apply(&r.ops);
        c.check_reachable();
    }
    c
}

pub fn snap_json(d: &Docs) -> Value {
    serde_json::to_value(d.snapshot()).unwrap()
}

/// The nodes of fence `f` of entry `e` in the snapshot, by id.
pub fn nodes(d: &Docs, e: u32, f: u32) -> HashMap<String, UiNode> {
    for entry in d.snapshot() {
        if entry.e == e {
            for fence in entry.fences {
                if fence.f == f {
                    return fence.nodes.into_iter().map(|n| (n.id.clone(), n)).collect();
                }
            }
        }
    }
    HashMap::new()
}

pub fn meta(d: &Docs, e: u32, f: u32) -> UiFenceMeta {
    for entry in d.snapshot() {
        if entry.e == e {
            for fence in entry.fences {
                if fence.f == f {
                    return fence.meta;
                }
            }
        }
    }
    panic!("no fence {e}/{f}")
}

pub fn live(d: &Docs, e: u32, f: u32) -> Option<UiLive> {
    for entry in d.snapshot() {
        if entry.e == e {
            for fence in entry.fences {
                if fence.f == f {
                    return fence.live;
                }
            }
        }
    }
    None
}

/// One fence answer: wrap `body` in a ```ui fence.
pub fn ui(body: &str) -> String {
    format!("Intro.\n\n```ui\n{body}\n```\n")
}

/// The nodes of a single-fence answer, settled.
pub fn tree(body: &str) -> (Docs, HashMap<String, UiNode>, UiFenceMeta) {
    let (d, _) = whole(0, &ui(body));
    let n = nodes(&d, 0, 0);
    let m = meta(&d, 0, 0);
    (d, n, m)
}

pub fn node<'a>(nodes: &'a HashMap<String, UiNode>, id: &str) -> &'a UiNode {
    nodes.get(id).unwrap_or_else(|| {
        let mut ids: Vec<&String> = nodes.keys().collect();
        ids.sort();
        panic!("no node {id}; have {ids:?}")
    })
}

pub fn props(n: &UiNode) -> Value {
    Value::Object(n.props.clone())
}

pub fn codes(m: &UiFenceMeta) -> Vec<String> {
    m.errors.iter().map(|e| e.code.clone()).collect()
}

pub fn has_error(m: &UiFenceMeta, code: &str, needle: &str) -> bool {
    m.errors
        .iter()
        .any(|e| e.code == code && e.message.contains(needle))
}
