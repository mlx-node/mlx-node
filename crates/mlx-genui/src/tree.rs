//! One fence's tree: the parser's node table, each node resolved (props, text, kids) and the nodes the clients
//! have, so a call sends only what changed.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value};

use crate::catalog::{
    self, AttrValue, Content, Context, MAX_TABLE_CELLS, PropError, Resolved, Tag,
};
use crate::expr;
use crate::format::show_num;
use crate::parse::{Attr, AttrVal, MAX_ERRORS, MAX_TEXT, Parser, SNode, Seg, blocks_pass};
use crate::reconcile::{self, FenceOps};
use crate::route::{MAX_STOPS, Visit, before_areas, position};
use crate::state::{FenceState, ValScope};
use crate::value::{cut_to, display_text, truthy};
use crate::wire::{UiError, UiLive, UiNode, UiOp};

static NULL: Value = Value::Null;

#[derive(Clone, Debug, Default)]
pub struct TreeDoc {
    pub parser: Parser,
    /// What the clients have, by node index (`None`: not sent, or a `State`).
    pub sent: Vec<Option<UiNode>>,
    /// Resolve errors, by node index.
    pub errs: Vec<Vec<PropError>>,
    pub state: FenceState,
    /// By node index: for a Table, its column count; for a Row, what its cells give the number columns, for the
    /// column count it was read at. A Table resolves on each refresh that adds a Row; reading every Row's cells
    /// again made a streamed table cost rows × rows evaluations. A Row is marked with its Table, and the Table comes
    /// first, so a Row reads the count its Table just resolved to.
    kinds: Vec<Option<RowKinds>>,
    lines: Vec<usize>,
    lines_upto: usize,
}

/// The column count, and per cell of a Row 0 (null), 1 (a number) or 2 (anything else).
type RowKinds = (usize, Box<[u8]>);

/// Runs of spaces in the text from `from` on, and across its start, become one space, as in HTML: `Total{" "}`
/// before a line break is one space.
fn one_space(out: &mut String, from: usize) {
    let start = from - usize::from(out[..from].ends_with(' '));
    if !out[start..].contains("  ") {
        return;
    }
    let tail = out.split_off(start);
    let mut space = false;
    for c in tail.chars() {
        if c != ' ' || !space {
            out.push(c);
        }
        space = c == ' ';
    }
}

/// `4%`, `+12`, `$1,200`, `-3.5 ms`: a sign, a currency sign, one number, and at most 3 letters or marks.
fn reads_as_number(s: &str) -> bool {
    let t = s.trim().trim_start_matches(['+', '-', '−', '~', '≈']);
    let t = t.trim_start_matches(['$', '£', '¥', '€', '₹', '₩']);
    let end = t
        .find(|c: char| !matches!(c, '0'..='9' | '.' | ','))
        .unwrap_or(t.len());
    let unit = t[end..].trim_start();
    t.starts_with(|c: char| c.is_ascii_digit())
        && unit.chars().count() <= 3
        && !unit.contains(|c: char| c.is_ascii_digit() || matches!(c, '-' | ':' | '/' | ' '))
}

fn row_kinds(cells: &Value, columns: usize) -> RowKinds {
    let kinds = match cells {
        Value::Array(items) => items
            .iter()
            .take(columns)
            .map(|item| match item {
                Value::Number(_) => 1,
                Value::Null => 0,
                Value::String(s) => match catalog::plain(s.clone()) {
                    s if matches!(s.trim(), "" | "-" | "—" | "–") => 0,
                    s if reads_as_number(&s) => 1,
                    _ => 2,
                },
                _ => 2,
            })
            .collect(),
        _ => Box::default(),
    };
    (columns, kinds)
}

fn is_state(n: &SNode) -> bool {
    n.tag == Tag::State && !n.orphan
}

fn attr_value<'a>(a: &'a Attr, owned: &'a Option<Value>) -> &'a Value {
    match (owned, &a.val) {
        (Some(v), _) => v,
        (None, AttrVal::Const(v)) => v,
        (None, AttrVal::Expr(_)) => &NULL,
    }
}

impl TreeDoc {
    pub fn new() -> Self {
        Self {
            lines: vec![0],
            ..Self::default()
        }
    }

    pub fn feed(&mut self, body: &str, eof: bool) {
        self.parser.feed(body, eof);
        if self.lines.is_empty() {
            self.lines.push(0);
        }
        let from = self.lines_upto.min(body.len());
        for i in memchr::memchr_iter(b'\n', &body.as_bytes()[from..]) {
            self.lines.push(from + i + 1);
        }
        self.lines_upto = body.len();
    }

    pub fn line_col(&self, body: &str, at: u32) -> (u32, u32) {
        let mut at = (at as usize).min(body.len());
        while !body.is_char_boundary(at) {
            at -= 1;
        }
        let idx = self.lines.partition_point(|&s| s <= at).max(1) - 1;
        let start = self.lines.get(idx).copied().unwrap_or(0).min(at);
        let col = body[start..at].chars().count() + 1;
        (idx as u32 + 1, col as u32)
    }

    fn eval_attr(
        &self,
        a: &Attr,
        scope: &ValScope<'_>,
        errors: &mut Vec<PropError>,
    ) -> Option<Value> {
        let AttrVal::Expr(e) = &a.val else {
            return None;
        };
        let (v, errs) = expr::eval(e, scope);
        for err in errs {
            errors.push(PropError {
                at: a.at,
                code: err.code,
                message: err.message,
            });
        }
        Some(v)
    }

    fn quiet_attr<'a>(
        &self,
        n: &'a SNode,
        name: &str,
        scope: &ValScope<'_>,
    ) -> Option<Cow<'a, Value>> {
        let a = n.attr(name)?;
        Some(match &a.val {
            AttrVal::Const(v) => Cow::Borrowed(v),
            AttrVal::Expr(e) => Cow::Owned(expr::eval(e, scope).0),
        })
    }

    /// The text of a node. Its `{…}` parts share one step budget, as one prop does: a text of 20,000 reads of a
    /// blank value is otherwise 20,000 full budgets. Leading blanks are dropped as they come and `core` follows the
    /// end of the kept text, so no part makes the text scan itself again.
    fn text_of(&self, n: &SNode, scope: &ValScope<'_>, errors: &mut Vec<PropError>) -> String {
        let ws = |c: char| matches!(c, ' ' | '\t' | '\n' | '\r');
        let mut out = String::new();
        let mut core = 0;
        let mut steps = 0;
        for seg in &n.segs {
            if core > MAX_TEXT || steps > expr::MAX_STEPS {
                break;
            }
            let before = out.len();
            match seg {
                Seg::Lit(s) => out.push_str(s),
                Seg::Expr(e, at) => {
                    let (v, errs) = expr::eval_in(e, scope, &mut steps);
                    for err in errs {
                        errors.push(PropError {
                            at: *at,
                            code: err.code,
                            message: err.message,
                        });
                    }
                    display_text(&v, &mut out);
                }
            }
            if before == 0 {
                let lead = out.len() - out.trim_start_matches(ws).len();
                out.drain(..lead);
            }
            one_space(&mut out, before);
            let kept = out[before..].trim_end_matches(ws).len();
            if kept > 0 {
                core = before + kept;
            }
        }
        out.truncate(core);
        cut_to(&mut out, MAX_TEXT);
        if self.parser.stop_of(n).is_some()
            && let Some(rest) = before_areas(&out)
        {
            out.truncate(rest.trim_end().len());
        }
        out
    }

    fn kid_ids(&self, n: &SNode) -> Vec<String> {
        let nodes = &self.parser.nodes;
        n.holder
            .kids
            .iter()
            .map(|&k| &nodes[k as usize])
            .filter(|k| !is_state(k))
            .map(|k| k.id.clone())
            .collect()
    }

    fn table_columns(&self, table: &SNode, scope: &ValScope<'_>) -> Option<usize> {
        match self.quiet_attr(table, "columns", scope)?.as_ref() {
            Value::Array(items) => Some(items.len()),
            _ => None,
        }
    }

    fn table_numeric(&self, table: &SNode, columns: usize, scope: &ValScope<'_>) -> Vec<bool> {
        let mut numbers = vec![false; columns];
        let mut others = vec![false; columns];
        for &k in &table.holder.kids {
            let read;
            let kinds = match self.kinds.get(k as usize) {
                Some(Some((c, kinds))) if *c == columns => kinds,
                _ => {
                    let row = &self.parser.nodes[k as usize];
                    let Some(cells) = self.quiet_attr(row, "cells", scope) else {
                        continue;
                    };
                    read = row_kinds(&cells, columns).1;
                    &read
                }
            };
            for (c, kind) in kinds.iter().enumerate() {
                match kind {
                    1 => numbers[c] = true,
                    2 => others[c] = true,
                    _ => {}
                }
            }
        }
        (0..columns).map(|c| numbers[c] && !others[c]).collect()
    }

    /// The areas that a model wrote into the stops of a `Route`.
    fn areas_in_stops(&self, route: &SNode, scope: &ValScope<'_>) -> Vec<Value> {
        let kids = route.holder.kids.iter().take(MAX_STOPS);
        let stops = kids.map(|&k| &self.parser.nodes[k as usize]);
        let drawn = stops.filter(|stop| {
            let when = self.quiet_attr(stop, "when", scope);
            when.is_none_or(|when| truthy(&when))
        });
        drawn
            .flat_map(|stop| &stop.attrs)
            .filter(|a| &*a.name == "areas")
            .map(|a| match &a.val {
                AttrVal::Const(v) => v.clone(),
                AttrVal::Expr(e) => expr::eval(e, scope).0,
            })
            .collect()
    }

    /// The stops of a `Route` that draw.
    fn visits(&self, route: &SNode, scope: &ValScope<'_>) -> Vec<Visit> {
        let kids = route.holder.kids.iter().take(MAX_STOPS);
        kids.filter_map(|&k| {
            let stop = &self.parser.nodes[k as usize];
            let read = |name: &str| self.quiet_attr(stop, name, scope);
            if read("when").is_some_and(|when| !truthy(&when)) {
                return None;
            }
            let name = ["name", "title", "label"].iter().find_map(|name| {
                let words = match read(name)?.as_ref() {
                    Value::String(s) => catalog::plain(s.clone()),
                    Value::Number(n) => show_num(n.as_f64().unwrap_or(0.0)),
                    _ => return None,
                };
                (!words.trim().is_empty()).then_some(words)
            })?;
            Some(Visit {
                id: stop.id.clone(),
                name,
                at: read("at").and_then(|at| position(&at)),
            })
        })
        .collect()
    }

    /// The node as clients draw it, the errors found on the way, and for a Row what its cells give the Table.
    fn resolve(&self, i: usize) -> (UiNode, Vec<PropError>, Option<RowKinds>) {
        let p = &self.parser;
        let n = &p.nodes[i];
        let scope = ValScope {
            parser: p,
            values: &self.state.values,
        };
        let mut errors = Vec::new();
        let owned: Vec<Option<Value>> = n
            .attrs
            .iter()
            .map(|a| self.eval_attr(a, &scope, &mut errors))
            .collect();
        let mut hidden = false;
        let mut attrs: Vec<AttrValue<'_>> = Vec::with_capacity(n.attrs.len());
        for (a, o) in n.attrs.iter().zip(&owned) {
            let value = attr_value(a, o);
            match &*a.name {
                "key" => {}
                "when" => hidden = !truthy(value),
                name => attrs.push(AttrValue {
                    name,
                    value,
                    at: a.at,
                }),
            }
        }
        let tag = if n.orphan {
            Tag::Group
        } else if n.implicit {
            Tag::Text
        } else {
            n.tag
        };
        let text = match tag.content() {
            Content::Inline | Content::Story => Some(self.text_of(n, &scope, &mut errors)),
            Content::Raw => Some(n.raw.clone()),
            _ => None,
        };
        let mut ctx = Context::default();
        let mut kinds = None;
        match tag {
            Tag::Row => {
                if let Some(parent) = n.parent {
                    let table = &p.nodes[parent as usize];
                    ctx.columns = match self.kinds.get(parent as usize) {
                        Some(Some((columns, _))) => Some(*columns),
                        _ => None,
                    };
                    if let (Some(columns), Some(cells)) =
                        (ctx.columns, attrs.iter().rev().find(|a| a.name == "cells"))
                    {
                        kinds = Some(row_kinds(cells.value, columns));
                    }
                    if let Some(columns) = ctx.columns.filter(|&c| c > 0) {
                        let row = table.holder.kids.partition_point(|&k| (k as usize) < i);
                        if (row + 1).saturating_mul(columns) > MAX_TABLE_CELLS {
                            if row == MAX_TABLE_CELLS / columns {
                                errors.push(PropError {
                                    at: n.at,
                                    code: "limit",
                                    message: "a Table has more than 10,000 cells; the rows past them are not drawn"
                                        .into(),
                                });
                            }
                            let mut props = Map::new();
                            props.insert("cells".into(), Value::Array(Vec::new()));
                            let node = UiNode {
                                id: n.id.clone(),
                                tag: tag.name().to_string(),
                                props,
                                kids: None,
                                text: None,
                                hidden: true,
                            };
                            return (node, errors, kinds);
                        }
                    }
                }
            }
            Tag::Table => {
                if let Some(columns) = self.table_columns(n, &scope) {
                    ctx.numeric = self.table_numeric(n, columns, &scope);
                    kinds = Some((columns, Box::default()));
                }
            }
            Tag::KeyValue
            | Tag::Steps
            | Tag::Tabs
            | Tag::Choice
            | Tag::Rings
            | Tag::Timeline
            | Tag::Forecast
            | Tag::CodeSteps => ctx.items = n.holder.kids.len(),
            Tag::Route => {
                ctx.items = n.holder.kids.len();
                ctx.visits = self.visits(n, &scope);
                ctx.areas = self.areas_in_stops(n, &scope);
            }
            Tag::CodeStep => {
                ctx.first = n.parent.is_some_and(|parent| {
                    p.nodes[parent as usize].holder.kids.first() == Some(&(i as u32))
                });
            }
            _ => {}
        }
        if let (Some(most), Some(parent)) = (tag.most(), n.parent) {
            let list = &p.nodes[parent as usize];
            let place = list.holder.kids.partition_point(|&k| (k as usize) < i);
            if place >= most {
                if place == most {
                    errors.push(PropError {
                        at: n.at,
                        code: "limit",
                        message: format!(
                            "a {} has more than {most} parts; the rest are not drawn",
                            list.tag.name()
                        ),
                    });
                }
                let node = UiNode {
                    id: n.id.clone(),
                    tag: tag.name().to_string(),
                    props: Map::new(),
                    kids: None,
                    text: text.filter(|_| tag.has_text()).map(|_| String::new()),
                    hidden: true,
                };
                return (node, errors, None);
            }
        }
        ctx.live_text = n.implicit
            || n.segs.iter().any(|seg| matches!(seg, Seg::Expr(..)))
            || ["text", "label"]
                .iter()
                .any(|name| matches!(n.attr(name).map(|a| &a.val), Some(AttrVal::Expr(_))));
        let closed = n.closed && !n.implicit;
        let node = match catalog::resolve(tag, &attrs, text, closed, &ctx, n.at, &mut errors) {
            Resolved::Blank => UiNode {
                id: n.id.clone(),
                tag: tag.name().to_string(),
                props: Map::new(),
                kids: None,
                text: Some(String::new()),
                hidden: true,
            },
            Resolved::Node { props, text } => UiNode {
                id: n.id.clone(),
                tag: tag.name().to_string(),
                props,
                kids: tag
                    .has_kids()
                    .then(|| self.kid_ids(n))
                    .filter(|kids| tag.content() != Content::Story || !kids.is_empty()),
                text,
                hidden,
            },
            Resolved::Broken(reason) => {
                let mut props = Map::new();
                props.insert("reason".into(), Value::String(reason));
                UiNode {
                    id: n.id.clone(),
                    tag: "Broken".into(),
                    props,
                    kids: None,
                    text: None,
                    hidden,
                }
            }
        };
        (node, errors, kinds)
    }

    /// Resolve the nodes that changed and add the ops that bring the clients up to date.
    pub fn refresh(&mut self, e: u32, f: u32, ops: &mut FenceOps) {
        let (dirty, declared, _) = self.parser.take_changes();
        let count = self.parser.nodes.len();
        self.sent.resize(count, None);
        self.errs.resize(count, Vec::new());
        self.kinds.resize(count, None);
        let mut mark = vec![false; count];
        let mut lo = count;
        for &i in &dirty {
            mark[i as usize] = true;
            lo = lo.min(i as usize);
        }
        let changed = if self.parser.names.list.is_empty() {
            0
        } else {
            self.state.recompute(&self.parser) | declared
        };
        if changed != 0 {
            for (i, n) in self.parser.nodes.iter().enumerate() {
                if n.names & changed != 0 {
                    mark[i] = true;
                    lo = lo.min(i);
                }
            }
        }
        let first = lo;
        for i in first..count {
            let n = &self.parser.nodes[i];
            if mark[i]
                && matches!(n.tag, Tag::Row | Tag::Stop)
                && !n.orphan
                && let Some(parent) = n.parent
            {
                mark[parent as usize] = true;
                lo = lo.min(parent as usize);
                self.kinds[i] = None;
            }
        }
        for i in lo..count {
            if !mark[i] || is_state(&self.parser.nodes[i]) {
                continue;
            }
            let (node, errors, kinds) = self.resolve(i);
            self.kinds[i] = kinds;
            if node.tag == "Table" {
                let before = self.sent[i].as_ref().and_then(|s| s.props.get("columns"));
                if before != node.props.get("columns") {
                    for &k in &self.parser.nodes[i].holder.kids {
                        mark[k as usize] = true;
                    }
                }
            }
            reconcile::diff(e, f, self.sent[i].as_ref(), &node, ops);
            self.errs[i] = errors;
            self.sent[i] = Some(node);
        }
    }

    /// Resolve every node and compare by id with what the clients had (`old`): the whole-text path.
    pub fn rebuild(&mut self, e: u32, f: u32, old: &[Option<UiNode>], ops: &mut FenceOps) {
        self.parser.take_changes();
        if !self.parser.names.list.is_empty() {
            self.state.recompute(&self.parser);
        }
        let count = self.parser.nodes.len();
        self.sent = vec![None; count];
        self.errs = vec![Vec::new(); count];
        self.kinds = vec![None; count];
        let before: HashMap<&str, &UiNode> =
            old.iter().flatten().map(|n| (n.id.as_str(), n)).collect();
        let mut now: HashSet<String> = HashSet::with_capacity(count);
        for i in 0..count {
            if is_state(&self.parser.nodes[i]) {
                continue;
            }
            let (node, errors, kinds) = self.resolve(i);
            self.kinds[i] = kinds;
            reconcile::diff(e, f, before.get(node.id.as_str()).copied(), &node, ops);
            now.insert(node.id.clone());
            self.errs[i] = errors;
            self.sent[i] = Some(node);
        }
        let gone: Vec<String> = old
            .iter()
            .flatten()
            .filter(|n| !now.contains(&n.id))
            .map(|n| n.id.clone())
            .collect();
        if !gone.is_empty() {
            ops.dels.push(UiOp::Del { e, f, ids: gone });
        }
    }

    /// The state names that an expression reads, once the text ended.
    pub fn reads(&self) -> Vec<String> {
        let p = &self.parser;
        let names = p.names.list.iter().enumerate();
        names
            .filter(|(i, _)| p.settled && p.reads & (1 << i) != 0)
            .map(|(_, name)| name.clone())
            .collect()
    }

    pub fn roots(&self) -> Vec<String> {
        self.kid_ids_of_root()
    }

    fn kid_ids_of_root(&self) -> Vec<String> {
        let nodes = &self.parser.nodes;
        self.parser
            .root
            .kids
            .iter()
            .map(|&k| &nodes[k as usize])
            .filter(|k| !is_state(k))
            .map(|k| k.id.clone())
            .collect()
    }

    /// The kept errors of the fence (parse and resolve), in body order, at most 20 and a count of the rest.
    pub fn errors(&self, body: &str) -> Vec<UiError> {
        let mut all: Vec<(u32, &str, &str)> = self
            .parser
            .errors
            .iter()
            .map(|r| (r.at, r.code, r.message.as_str()))
            .collect();
        for errs in &self.errs {
            for err in errs {
                all.push((err.at, err.code, err.message.as_str()));
            }
        }
        all.sort_by_key(|(at, _, _)| *at);
        let total = all.len() + self.parser.errors_over as usize;
        let mut out: Vec<UiError> = all
            .iter()
            .take(MAX_ERRORS)
            .map(|(at, code, message)| {
                let (line, col) = self.line_col(body, *at);
                UiError {
                    line,
                    col,
                    code: (*code).to_string(),
                    message: (*message).to_string(),
                }
            })
            .collect();
        if total > MAX_ERRORS {
            let at = all.get(MAX_ERRORS).map_or(0, |(at, _, _)| *at);
            let (line, col) = self.line_col(body, at);
            out.push(UiError {
                line,
                col,
                code: "limit".into(),
                message: format!("{} more errors", total - MAX_ERRORS),
            });
        }
        out
    }

    /// Whether a part other than a group or a broken one is shown.
    pub fn draws(&self) -> bool {
        self.sent
            .iter()
            .flatten()
            .any(|n| !matches!(n.tag.as_str(), "Group" | "Broken"))
    }

    /// Any error of the fence, shown or past the shown twenty, that a pass round must not settle with.
    pub fn blocks_pass(&self) -> bool {
        self.parser.blocking_over
            || self.parser.errors.iter().any(|r| blocks_pass(r.code))
            || self.errs.iter().flatten().any(|r| blocks_pass(r.code))
    }

    pub fn has_senders(&self) -> bool {
        self.sent
            .iter()
            .flatten()
            .any(|n| n.tag == "Button" || n.tag == "Option")
    }

    /// The live state, when the fence has values, or is settled with a control that can send.
    pub fn live(&self) -> Option<UiLive> {
        let names = self.state.has_names(&self.parser);
        if !names && !(self.state.settled && self.has_senders()) {
            return None;
        }
        Some(UiLive {
            values: self.state.named_values(&self.parser),
            sent: self.state.sent.clone(),
            echo: self.state.echo_map(),
        })
    }

    pub fn node_by_id(&self, id: &str) -> Option<&UiNode> {
        self.sent.iter().flatten().find(|n| n.id == id)
    }
}
