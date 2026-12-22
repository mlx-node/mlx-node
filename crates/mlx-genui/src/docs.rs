//! `UiDocs` of one conversation: every entry's fences, their trees and state, and the calls of section 7.2.

use std::collections::{BTreeMap, HashMap};
use std::panic::{AssertUnwindSafe, catch_unwind};

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::catalog::fix_value;
use crate::pass::{self, MarkerReq, PassRun};
use crate::reconcile::FenceOps;
use crate::scan::{FenceKind, Scan, strip_bidi};
use crate::state::spec_of;
use crate::tree::TreeDoc;
use crate::value::{normalize, utf16_len, utf16_prefix, utf16_suffix};
use crate::wire::{
    UiEntry, UiError, UiEvent, UiFence, UiFenceMeta, UiInput, UiLive, UiOp, UiPassAsk, UiResult,
    UiSentResult, UiStoredFence, UiStoredFile, UiTextChange,
};

pub const HEAD_UNITS: usize = 32;
pub const CONTEXT_UNITS: usize = 4000;
pub const MAX_CLIENT: usize = 64;

#[derive(Clone, Debug, Default)]
struct StoredRec {
    values: Option<Map<String, Value>>,
    sent: Option<Vec<String>>,
    pass: Option<(String, String)>,
}

/// What every entry call may read or change besides its own entry.
struct Ctx<'a> {
    stored: &'a mut HashMap<String, StoredRec>,
    now: f64,
}

#[derive(Clone, Debug)]
struct Marker {
    req: Option<MarkerReq>,
    error: Option<UiError>,
    status: &'static str,
    run: Option<PassRun>,
    /// The tree of a pass round that runs while clients keep the last tree.
    held: Option<TreeDoc>,
}

#[derive(Clone, Debug)]
struct FenceDoc {
    kind: FenceKind,
    settled: bool,
    key: Option<String>,
    tree: TreeDoc,
    meta_sent: Option<UiFenceMeta>,
    live_sent: Option<UiLive>,
    marker: Option<Marker>,
    /// Settled and synced: no call of the entry text can change it.
    quiet: bool,
    /// Its live state went away; the clients still hold it.
    cleared: bool,
}

/// Where a round of a pass is. No round follows the last one, so it settles with the parts that draw: a view with
/// one broken part is better than none.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Round {
    Open,
    Ended,
    Last,
}

impl FenceDoc {
    fn new(kind: FenceKind) -> Self {
        let marker = (kind == FenceKind::Marker).then(|| Marker {
            req: None,
            error: None,
            status: "waiting",
            run: None,
            held: None,
        });
        Self {
            kind,
            settled: false,
            key: None,
            tree: TreeDoc::new(),
            meta_sent: None,
            live_sent: None,
            marker,
            quiet: false,
            cleared: false,
        }
    }

    fn pass_body(&self) -> &str {
        self.marker
            .as_ref()
            .and_then(|m| m.run.as_ref())
            .map_or("", |r| r.body())
    }

    fn meta(&self, body: &str) -> UiFenceMeta {
        if let (Some(m), Some(last)) = (&self.marker, &self.meta_sent)
            && m.held.is_some()
        {
            return UiFenceMeta {
                status: "streaming".into(),
                ..last.clone()
            };
        }
        let head = utf16_prefix(body, HEAD_UNITS).to_string();
        let roots = self.tree.roots();
        match &self.marker {
            None => {
                let draws = self.tree.sent.iter().flatten().any(|n| n.tag != "Group");
                let status = if !self.settled {
                    "streaming"
                } else if !draws && !body.trim().is_empty() {
                    "broken"
                } else {
                    "settled"
                };
                UiFenceMeta {
                    kind: "inline".into(),
                    status: status.into(),
                    head,
                    roots,
                    errors: self.tree.errors(body),
                    reads: self.tree.reads(),
                    key: self.key.clone(),
                    source: None,
                }
            }
            Some(m) => {
                let mut errors: Vec<UiError> = m.error.iter().cloned().collect();
                errors.extend(self.tree.errors(self.pass_body()));
                let source = m
                    .run
                    .as_ref()
                    .filter(|_| m.status == "failed" || !errors.is_empty())
                    .map(|r| r.text.clone());
                UiFenceMeta {
                    kind: "pass".into(),
                    status: m.status.into(),
                    head,
                    roots,
                    errors,
                    reads: self.tree.reads(),
                    key: self.key.clone(),
                    source,
                }
            }
        }
    }

    /// Add the meta and live ops when they changed.
    fn finish(&mut self, e: u32, f: u32, body: &str, ops: &mut FenceOps) {
        let meta = self.meta(body);
        match &self.meta_sent {
            None => ops.head.push(UiOp::Fence {
                e,
                f,
                meta: meta.clone(),
            }),
            Some(old) if *old != meta => ops.tail.push(UiOp::Fence {
                e,
                f,
                meta: meta.clone(),
            }),
            Some(_) => {}
        }
        self.meta_sent = Some(meta);
        let live = self.tree.live();
        if live != self.live_sent {
            match &live {
                Some(l) => ops.live.push(UiOp::Live {
                    e,
                    f,
                    live: l.clone(),
                }),
                None => self.cleared = true,
            }
            self.live_sent = live;
        }
    }

    fn settle_state(tree: &mut TreeDoc, rec: Option<&StoredRec>) {
        tree.state.settled = true;
        tree.state.stored = rec.and_then(|r| r.values.clone());
        if let Some(sent) = rec.and_then(|r| r.sent.clone()) {
            tree.state.sent = sent;
        }
    }

    fn settle(
        &mut self,
        e: u32,
        o: u32,
        body: &str,
        before: &str,
        ctx: &mut Ctx<'_>,
        asks: &mut Vec<UiPassAsk>,
    ) {
        self.settled = true;
        let key = format!("{e}:{o}:{}", hash16(body));
        self.key = Some(key.clone());
        let rec = ctx.stored.get(&key);
        let Some(m) = &mut self.marker else {
            Self::settle_state(&mut self.tree, rec);
            return;
        };
        match pass::parse_marker(body) {
            Err(err) => {
                m.status = "failed";
                m.error = Some(err);
            }
            Ok(req) => {
                match rec.and_then(|r| r.pass.clone()) {
                    Some((text, status)) => {
                        let mut run = PassRun::new(strip_bidi(&text).into_owned());
                        run.finish();
                        self.tree.feed(run.body(), true);
                        Self::settle_state(&mut self.tree, rec);
                        m.status = if status == "failed" {
                            "failed"
                        } else {
                            "settled"
                        };
                        m.run = Some(run);
                    }
                    None => {
                        m.status = "waiting";
                        asks.push(UiPassAsk {
                            entry: e,
                            ordinal: o,
                            key,
                            intent: req.intent.clone(),
                            data: req.data.clone(),
                            context: utf16_suffix(before, CONTEXT_UNITS).to_string(),
                        });
                    }
                }
                m.req = Some(req);
            }
        }
    }

    /// Feed one pass text to the marker's round; `done`: the round ended. Sets the status a round gives.
    fn pass_text(
        &mut self,
        e: u32,
        o: u32,
        text: String,
        done: Round,
        rec: Option<&StoredRec>,
        ops: &mut FenceOps,
    ) {
        let (done, last) = (done != Round::Open, done == Round::Last);
        let has_roots = !self.tree.roots().is_empty();
        let Some(m) = &mut self.marker else { return };
        let continuing = m
            .run
            .as_ref()
            .is_some_and(|r| !r.done && text.starts_with(r.text.as_str()));
        let mut fresh = false;
        if continuing {
            if let Some(run) = &mut m.run {
                run.extend(text);
            }
        } else {
            m.run = Some(PassRun::new(text));
            m.held = has_roots.then(TreeDoc::new);
            fresh = !has_roots;
        }
        let pass_body = m
            .run
            .as_mut()
            .map(|r| {
                if done {
                    r.finish();
                }
                r.body().to_string()
            })
            .unwrap_or_default();
        match m.held.as_mut() {
            Some(held) => {
                held.feed(&pass_body, done);
                if done {
                    Self::settle_state(held, rec);
                    let mut next = m.held.take().unwrap_or_default();
                    next.rebuild(e, o, &self.tree.sent, ops);
                    self.tree = next;
                }
            }
            None => {
                if fresh {
                    let old = std::mem::take(&mut self.tree.sent);
                    self.tree = TreeDoc::new();
                    self.tree.feed(&pass_body, done);
                    if done {
                        Self::settle_state(&mut self.tree, rec);
                    }
                    self.tree.rebuild(e, o, &old, ops);
                } else {
                    self.tree.feed(&pass_body, done);
                    if done {
                        Self::settle_state(&mut self.tree, rec);
                    }
                    self.tree.refresh(e, o, ops);
                }
            }
        }
        let good = !self.tree.blocks_pass() && !self.tree.roots().is_empty();
        let settled = done && (good || last && self.tree.draws());
        if let Some(m) = &mut self.marker {
            m.status = if settled { "settled" } else { "streaming" };
        }
    }

    fn store_record(&self, now: f64) -> Option<UiStoredFence> {
        let key = self.key.clone()?;
        let has_names = self.tree.state.has_names(&self.tree.parser);
        let values = has_names.then(|| self.tree.state.stored_values(&self.tree.parser));
        let sent = (!self.tree.state.sent.is_empty()).then(|| self.tree.state.sent.clone());
        Some(UiStoredFence {
            key,
            values,
            sent,
            pass: None,
            at: now,
        })
    }
}

fn hash16(body: &str) -> String {
    let digest = Sha256::digest(body.as_bytes());
    let mut out = String::with_capacity(16);
    for b in &digest[..8] {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

#[derive(Clone, Debug)]
struct EntryDoc {
    e: u32,
    scan: Scan,
    fences: Vec<FenceDoc>,
    settled: bool,
}

impl EntryDoc {
    fn new(e: u32) -> Self {
        Self {
            e,
            scan: Scan::new(),
            fences: Vec::new(),
            settled: false,
        }
    }

    fn change(&mut self, ch: &UiTextChange, ctx: &mut Ctx<'_>) -> UiResult {
        #[cfg(test)]
        crate::tests::hooks::maybe_panic(ch);
        let mut res = UiResult::default();
        if let Some(text) = &ch.text {
            let text = strip_bidi(text);
            if !self.settled && text.starts_with(self.scan.text.as_str()) {
                let delta = &text[self.scan.text.len()..];
                self.scan.push(delta);
            } else if *text != self.scan.text {
                self.rebuild(text.into_owned(), ch.done || self.settled, ctx, &mut res);
                self.resend_cleared(&mut res.ops);
                return res;
            }
        } else if let Some(append) = &ch.append {
            let append = strip_bidi(append);
            if self.settled {
                let text = format!("{}{}", self.scan.text, append);
                self.rebuild(text, true, ctx, &mut res);
                self.resend_cleared(&mut res.ops);
                return res;
            }
            self.scan.push(&append);
        }
        if ch.done && !self.settled {
            self.scan.finish();
            self.settled = true;
        }
        self.sync(ctx, &mut res);
        self.resend_cleared(&mut res.ops);
        res
    }

    /// Feed the fence bodies that grew, settle the fences that closed, and add the ops.
    fn sync(&mut self, ctx: &mut Ctx<'_>, res: &mut UiResult) {
        let e = self.e;
        for (o, span) in self.scan.fences.iter().enumerate() {
            if o >= self.fences.len() {
                self.fences.push(FenceDoc::new(span.kind));
            }
            let fd = &mut self.fences[o];
            if fd.quiet {
                continue;
            }
            let o = o as u32;
            if span.kind == FenceKind::Inline {
                fd.tree.feed(&span.body, span.settled);
            }
            if span.settled && !fd.settled {
                fd.settle(
                    e,
                    o,
                    &span.body,
                    &self.scan.text[..span.opener_at],
                    ctx,
                    &mut res.asks,
                );
            }
            let mut ops = FenceOps::default();
            fd.tree.refresh(e, o, &mut ops);
            fd.finish(e, o, &span.body, &mut ops);
            ops.drain_into(&mut res.ops);
            if fd.settled {
                fd.quiet = true;
            }
        }
    }

    /// The whole-text path: rescan, re-parse every fence whose body changed, compare by id.
    fn rebuild(&mut self, text: String, done: bool, ctx: &mut Ctx<'_>, res: &mut UiResult) {
        let e = self.e;
        let mut scan = Scan::new();
        scan.push(&text);
        if done {
            scan.finish();
        }
        let old_bodies: Vec<String> = self.scan.fences.iter().map(|s| s.body.clone()).collect();
        let mut old: Vec<Option<FenceDoc>> = std::mem::take(&mut self.fences)
            .into_iter()
            .map(Some)
            .collect();
        let old_count = old.len();
        let mut fences = Vec::with_capacity(scan.fences.len());
        for (o, span) in scan.fences.iter().enumerate() {
            let prev = old.get_mut(o).and_then(Option::take);
            if let Some(prev) = prev {
                if prev.kind == span.kind
                    && prev.settled
                    && span.settled
                    && old_bodies.get(o) == Some(&span.body)
                {
                    fences.push(prev);
                    continue;
                }
                let mut fd = FenceDoc::new(span.kind);
                let o32 = o as u32;
                if span.kind == FenceKind::Inline {
                    fd.tree.feed(&span.body, span.settled);
                }
                if span.settled {
                    fd.settle(
                        e,
                        o32,
                        &span.body,
                        &scan.text[..span.opener_at],
                        ctx,
                        &mut res.asks,
                    );
                }
                let mut ops = FenceOps::default();
                fd.tree.rebuild(e, o32, &prev.tree.sent, &mut ops);
                fd.meta_sent = prev.meta_sent;
                fd.live_sent = prev.live_sent;
                fd.finish(e, o32, &span.body, &mut ops);
                ops.drain_into(&mut res.ops);
                fd.quiet = fd.settled;
                fences.push(fd);
            } else {
                let mut fd = FenceDoc::new(span.kind);
                let o32 = o as u32;
                if span.kind == FenceKind::Inline {
                    fd.tree.feed(&span.body, span.settled);
                }
                if span.settled {
                    fd.settle(
                        e,
                        o32,
                        &span.body,
                        &scan.text[..span.opener_at],
                        ctx,
                        &mut res.asks,
                    );
                }
                let mut ops = FenceOps::default();
                fd.tree.refresh(e, o32, &mut ops);
                fd.finish(e, o32, &span.body, &mut ops);
                ops.drain_into(&mut res.ops);
                fd.quiet = fd.settled;
                fences.push(fd);
            }
        }
        if fences.len() < old_count {
            res.ops.push(UiOp::Drop {
                e,
                from: fences.len() as u32,
            });
        }
        self.scan = scan;
        self.fences = fences;
        self.settled = done;
    }

    /// No op takes a live state away, and a fence op starts a fence with none only when the clients do not hold
    /// it. So a fence whose live state went away is dropped with the fences after it, and they are sent whole.
    fn resend_cleared(&mut self, ops: &mut Vec<UiOp>) {
        let Some(from) = self.fences.iter().position(|fd| fd.cleared) else {
            return;
        };
        let e = self.e;
        ops.push(UiOp::Drop {
            e,
            from: from as u32,
        });
        for (o, fd) in self.fences.iter_mut().enumerate().skip(from) {
            fd.cleared = false;
            let f = o as u32;
            let Some(meta) = &fd.meta_sent else { continue };
            ops.push(UiOp::Fence {
                e,
                f,
                meta: meta.clone(),
            });
            for node in fd.tree.sent.iter().flatten() {
                ops.push(UiOp::Node {
                    e,
                    f,
                    node: node.clone(),
                });
            }
            if let Some(live) = &fd.live_sent {
                ops.push(UiOp::Live {
                    e,
                    f,
                    live: live.clone(),
                });
            }
        }
    }

    fn body(&self, o: usize) -> &str {
        self.scan.fences.get(o).map_or("", |s| s.body.as_str())
    }

    fn snapshot(&self) -> Option<UiEntry> {
        let fences: Vec<UiFence> = self
            .fences
            .iter()
            .enumerate()
            .filter_map(|(o, fd)| {
                let meta = fd.meta_sent.clone()?;
                Some(UiFence {
                    f: o as u32,
                    meta,
                    nodes: fd.tree.sent.iter().flatten().cloned().collect(),
                    live: fd.live_sent.clone(),
                })
            })
            .collect();
        (!fences.is_empty()).then_some(UiEntry { e: self.e, fences })
    }

    fn broken_metas(&self) -> Vec<UiFenceMeta> {
        self.fences
            .iter()
            .filter_map(|fd| fd.meta_sent.clone())
            .map(|m| UiFenceMeta {
                status: "broken".into(),
                roots: Vec::new(),
                errors: Vec::new(),
                reads: Vec::new(),
                source: None,
                ..m
            })
            .collect()
    }
}

#[derive(Clone, Debug)]
enum Slot {
    Live(Box<EntryDoc>),
    /// An entry whose update panicked: its fences show as broken until the entry is cut.
    Poisoned(Vec<UiFenceMeta>),
}

/// The fence a call names, checked: settled, and with the key the caller saw.
enum Found<'a> {
    Fence(&'a mut EntryDoc, usize),
    Refused(&'static str),
}

#[derive(Clone)]
pub struct Docs {
    entries: BTreeMap<u32, Slot>,
    stored: HashMap<String, StoredRec>,
    pub clock: fn() -> f64,
}

fn system_now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_millis() as f64)
}

fn entry_of_key(key: &str) -> Option<u32> {
    key.split(':').next()?.parse().ok()
}

impl Docs {
    /// `stored`: the conversation's ui-state file body (12.2), or `None`. A record that does not fit is skipped.
    pub fn new(stored: Option<Value>) -> Result<Self, String> {
        let mut docs = Docs {
            entries: BTreeMap::new(),
            stored: HashMap::new(),
            clock: system_now,
        };
        let Some(stored) = stored else {
            return Ok(docs);
        };
        let file: UiStoredFile = serde_json::from_value(stored)
            .map_err(|e| format!("stored is not a UiStoredFile: {e}"))?;
        if file.v != 1 {
            return Err(format!("stored has version {}, not 1", file.v));
        }
        for (key, rec) in file.fences {
            let Ok(rec) = serde_json::from_value::<UiStoredFence>(rec) else {
                continue;
            };
            if rec.key != key {
                continue;
            }
            let pass = rec
                .pass
                .filter(|p| p.status == "settled" || p.status == "failed")
                .map(|p| (p.text, p.status));
            let values = rec
                .values
                .map(|m| m.into_iter().map(|(k, v)| (k, normalize(v))).collect());
            docs.stored.insert(
                key,
                StoredRec {
                    values,
                    sent: rec.sent,
                    pass,
                },
            );
        }
        Ok(docs)
    }

    fn ctx_parts(&mut self) -> (&mut BTreeMap<u32, Slot>, Ctx<'_>) {
        let now = (self.clock)();
        (
            &mut self.entries,
            Ctx {
                stored: &mut self.stored,
                now,
            },
        )
    }

    /// Run `f` on entry `e` with panics caught. A panic drops the entry's docs and returns the ops that show its
    /// fences broken.
    fn guarded<R>(
        &mut self,
        e: u32,
        create: bool,
        f: impl FnOnce(&mut EntryDoc, &mut Ctx<'_>) -> R,
    ) -> Result<Option<R>, UiResult> {
        let (entries, mut ctx) = self.ctx_parts();
        let mut doc = match entries.remove(&e) {
            Some(Slot::Live(doc)) => doc,
            Some(p @ Slot::Poisoned(_)) => {
                entries.insert(e, p);
                return Ok(None);
            }
            None if create => Box::new(EntryDoc::new(e)),
            None => return Ok(None),
        };
        match catch_unwind(AssertUnwindSafe(|| f(&mut doc, &mut ctx))) {
            Ok(r) => {
                entries.insert(e, Slot::Live(doc));
                Ok(Some(r))
            }
            Err(_) => {
                let metas = doc.broken_metas();
                let mut res = UiResult::default();
                res.ops.push(UiOp::Drop { e, from: 0 });
                for (f, meta) in metas.iter().enumerate() {
                    res.ops.push(UiOp::Fence {
                        e,
                        f: f as u32,
                        meta: meta.clone(),
                    });
                }
                entries.insert(e, Slot::Poisoned(metas));
                Err(res)
            }
        }
    }

    /// One call per host flush, with every assistant entry the flush touched.
    pub fn update(&mut self, changes: &[UiTextChange]) -> Result<UiResult, String> {
        let mut out = UiResult::default();
        for ch in changes {
            let known = self.entries.contains_key(&ch.entry);
            if !known && ch.text.is_none() {
                if ch.append.is_some() {
                    return Err(format!(
                        "entry {} has no text yet: send its whole text first",
                        ch.entry
                    ));
                }
                continue;
            }
            match self.guarded(ch.entry, true, |doc, ctx| doc.change(ch, ctx)) {
                Ok(Some(r)) => out.merge(r),
                Ok(None) => {}
                Err(poison) => out.merge(poison),
            }
        }
        Ok(out)
    }

    /// Entries at or after `from` are gone.
    pub fn cut(&mut self, from: u32) -> UiResult {
        self.entries.split_off(&from);
        self.stored
            .retain(|key, _| entry_of_key(key).is_none_or(|e| e < from));
        UiResult {
            ops: vec![UiOp::Cut { from }],
            ..UiResult::default()
        }
    }

    pub fn snapshot(&self) -> Vec<UiEntry> {
        let mut out = Vec::new();
        for (e, slot) in &self.entries {
            match slot {
                Slot::Live(doc) => {
                    if let Ok(Some(entry)) = catch_unwind(AssertUnwindSafe(|| doc.snapshot())) {
                        out.push(entry);
                    }
                }
                Slot::Poisoned(metas) => {
                    if !metas.is_empty() {
                        out.push(UiEntry {
                            e: *e,
                            fences: metas
                                .iter()
                                .enumerate()
                                .map(|(f, meta)| UiFence {
                                    f: f as u32,
                                    meta: meta.clone(),
                                    nodes: Vec::new(),
                                    live: None,
                                })
                                .collect(),
                        });
                    }
                }
            }
        }
        out
    }

    fn find<'a>(doc: &'a mut EntryDoc, ordinal: u32, key: &str) -> Found<'a> {
        let o = ordinal as usize;
        let Some(fd) = doc.fences.get(o) else {
            return Found::Refused("ui-stale");
        };
        if !fd.settled {
            return Found::Refused("ui-not-ready");
        }
        if fd.key.as_deref() != Some(key) {
            return Found::Refused("ui-stale");
        }
        Found::Fence(doc, o)
    }

    /// A client moved a bound control.
    pub fn input(&mut self, input: &UiInput) -> UiResult {
        let r = self.guarded(input.entry, false, |doc, ctx| {
            let (doc, o) = match Self::find(doc, input.ordinal, &input.key) {
                Found::Fence(doc, o) => (doc, o),
                Found::Refused(why) => return UiResult::refused(why),
            };
            let e = doc.e;
            let body = doc.body(o).to_string();
            let fd = &mut doc.fences[o];
            if fd
                .marker
                .as_ref()
                .is_some_and(|m| m.status != "settled" || m.held.is_some())
            {
                return UiResult::refused("ui-not-ready");
            }
            if input.client.is_empty()
                || utf16_len(&input.client) > MAX_CLIENT
                || !input.n.is_finite()
                || input.n < 0.0
            {
                return UiResult::refused("bad-input");
            }
            let tree = &mut fd.tree;
            let Some(b) = tree.parser.names.index(&input.name) else {
                return UiResult::refused("bad-input");
            };
            let Some((spec, _)) = spec_of(&tree.parser, &tree.state.values, b) else {
                return UiResult::refused("bad-input");
            };
            let Some(value) = fix_value(&spec, &normalize(input.value.clone())) else {
                return UiResult::refused("bad-input");
            };
            if tree
                .state
                .last_n(&input.client)
                .is_some_and(|last| input.n <= last)
            {
                return UiResult::default();
            }
            tree.state.inputs.resize(tree.parser.names.list.len(), None);
            tree.state.inputs[b] = Some(value);
            tree.state.note_echo(&input.client, input.n);
            let mut ops = FenceOps::default();
            tree.refresh(e, o as u32, &mut ops);
            fd.finish(e, o as u32, &body, &mut ops);
            let mut res = UiResult::default();
            ops.drain_into(&mut res.ops);
            if let Some(rec) = fd.store_record(ctx.now) {
                remember(ctx, &rec);
                res.store.push(rec);
            }
            res
        });
        match r {
            Ok(Some(res)) => res,
            Ok(None) => UiResult::refused("ui-stale"),
            Err(poison) => poison,
        }
    }

    /// A Button or Option sent, or Fix was pressed. Returns the hidden note text.
    pub fn sent(&mut self, event: &UiEvent) -> UiSentResult {
        let stale = || UiSentResult {
            result: UiResult::default(),
            note: None,
            stale: true,
        };
        let r = self.guarded(event.entry, false, |doc, ctx| {
            let (doc, o) = match Self::find(doc, event.ordinal, &event.key) {
                Found::Fence(doc, o) => (doc, o),
                Found::Refused(_) => return stale(),
            };
            let e = doc.e;
            let body = doc.body(o).to_string();
            let fd = &mut doc.fences[o];
            match event.kind.as_str() {
                "fix" => {
                    if fd.marker.is_some() {
                        return stale();
                    }
                    let errors = fd.tree.errors(&body);
                    UiSentResult {
                        result: UiResult::default(),
                        note: Some(pass::fix_note(o as u32, &errors)),
                        stale: false,
                    }
                }
                "send" => {
                    let Some(node) = fd.tree.node_by_id(&event.node) else {
                        return stale();
                    };
                    let verb = match node.tag.as_str() {
                        "Button" => "pressed",
                        "Option" => "picked",
                        _ => return stale(),
                    };
                    let label = node.text.clone().unwrap_or_default();
                    if !fd.tree.state.sent.contains(&event.node) {
                        fd.tree.state.sent.push(event.node.clone());
                    }
                    let mut ops = FenceOps::default();
                    fd.finish(e, o as u32, &body, &mut ops);
                    let mut result = UiResult::default();
                    ops.drain_into(&mut result.ops);
                    if let Some(rec) = fd.store_record(ctx.now) {
                        remember(ctx, &rec);
                        result.store.push(rec);
                    }
                    let note = fd.tree.state.has_names(&fd.tree.parser).then(|| {
                        pass::send_note(
                            o as u32,
                            verb,
                            &label,
                            &fd.tree.state.named_values(&fd.tree.parser),
                        )
                    });
                    UiSentResult {
                        result,
                        note,
                        stale: false,
                    }
                }
                _ => stale(),
            }
        });
        match r {
            Ok(Some(res)) => res,
            Ok(None) => stale(),
            Err(poison) => UiSentResult {
                result: poison,
                note: None,
                stale: false,
            },
        }
    }

    /// The parse and resolve errors of one fence, for Fix.
    pub fn errors(&mut self, entry: u32, ordinal: u32, key: &str) -> Option<Vec<UiError>> {
        let Some(Slot::Live(doc)) = self.entries.get_mut(&entry) else {
            return None;
        };
        let o = match Self::find(doc, ordinal, key) {
            Found::Fence(_, o) => o,
            Found::Refused(_) => return None,
        };
        let fd = &doc.fences[o];
        Some(fd.meta(doc.body(o)).errors)
    }

    /// The pass ask of a marker fence (to run a pass again after `failed`), or `None`.
    pub fn ask(&mut self, entry: u32, ordinal: u32, key: &str) -> Option<UiPassAsk> {
        let Some(Slot::Live(doc)) = self.entries.get_mut(&entry) else {
            return None;
        };
        let o = match Self::find(doc, ordinal, key) {
            Found::Fence(_, o) => o,
            Found::Refused(_) => return None,
        };
        let span = doc.scan.fences.get(o)?;
        let req = doc.fences[o].marker.as_ref()?.req.as_ref()?;
        Some(UiPassAsk {
            entry,
            ordinal,
            key: key.to_string(),
            intent: req.intent.clone(),
            data: req.data.clone(),
            context: utf16_suffix(&doc.scan.text[..span.opener_at], CONTEXT_UNITS).to_string(),
        })
    }

    /// The pass text so far for a marker fence. `last`: no repair round follows this text.
    pub fn pass(
        &mut self,
        entry: u32,
        ordinal: u32,
        key: &str,
        text: &str,
        done: bool,
        last: bool,
    ) -> UiResult {
        let round = match (done, last) {
            (false, _) => Round::Open,
            (true, false) => Round::Ended,
            (true, true) => Round::Last,
        };
        let r = self.guarded(entry, false, |doc, ctx| {
            let (doc, o) = match Self::find(doc, ordinal, key) {
                Found::Fence(doc, o) => (doc, o),
                Found::Refused(why) => return UiResult::refused(why),
            };
            let e = doc.e;
            let marker_body = doc.body(o).to_string();
            let fd = &mut doc.fences[o];
            if fd.marker.as_ref().is_none_or(|m| m.req.is_none()) {
                return UiResult::refused("ui-stale");
            }
            let mut ops = FenceOps::default();
            let text = strip_bidi(text).into_owned();
            fd.pass_text(e, o as u32, text, round, ctx.stored.get(key), &mut ops);
            if let Some(m) = &fd.marker
                && m.status == "settled"
                && let Some(run) = &m.run
            {
                ctx.stored.entry(key.to_string()).or_default().pass =
                    Some((run.text.clone(), "settled".into()));
            }
            fd.finish(e, o as u32, &marker_body, &mut ops);
            let mut res = UiResult::default();
            ops.drain_into(&mut res.ops);
            doc.resend_cleared(&mut res.ops);
            res
        });
        match r {
            Ok(Some(res)) => res,
            Ok(None) => UiResult::refused("ui-stale"),
            Err(poison) => poison,
        }
    }

    /// The pass failed after its rounds. A round still open ends with the text it has, as a reload reads the stored
    /// text of a failed pass.
    pub fn pass_failed(&mut self, entry: u32, ordinal: u32, key: &str) -> UiResult {
        let r = self.guarded(entry, false, |doc, ctx| {
            let (doc, o) = match Self::find(doc, ordinal, key) {
                Found::Fence(doc, o) => (doc, o),
                Found::Refused(why) => return UiResult::refused(why),
            };
            let e = doc.e;
            let marker_body = doc.body(o).to_string();
            let fd = &mut doc.fences[o];
            let Some(m) = &fd.marker else {
                return UiResult::refused("ui-stale");
            };
            let open = m.run.as_ref().filter(|r| !r.done).map(|r| r.text.clone());
            let mut ops = FenceOps::default();
            if let Some(text) = open {
                fd.pass_text(
                    e,
                    o as u32,
                    text,
                    Round::Ended,
                    ctx.stored.get(key),
                    &mut ops,
                );
            }
            if let Some(m) = &mut fd.marker {
                m.status = "failed";
                m.held = None;
                if let Some(run) = &m.run {
                    ctx.stored.entry(key.to_string()).or_default().pass =
                        Some((run.text.clone(), "failed".into()));
                }
            }
            fd.finish(e, o as u32, &marker_body, &mut ops);
            let mut res = UiResult::default();
            ops.drain_into(&mut res.ops);
            doc.resend_cleared(&mut res.ops);
            res
        });
        match r {
            Ok(Some(res)) => res,
            Ok(None) => UiResult::refused("ui-stale"),
            Err(poison) => poison,
        }
    }
}

fn remember(ctx: &mut Ctx<'_>, rec: &UiStoredFence) {
    let entry = ctx.stored.entry(rec.key.clone()).or_default();
    entry.values = rec.values.clone();
    entry.sent = rec.sent.clone();
}
