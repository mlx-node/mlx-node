//! Phase 3 state of one fence (5.4, 5.5, 12): values, inputs, sent marks and echoes.

use serde_json::{Map, Value};

use crate::catalog::{AttrValue, ControlSpec, control_spec, fix_value};
use crate::expr::{self, Scope};
use crate::parse::{AttrVal, Parser};
use crate::value::{num, strict_eq};

pub const MAX_ECHO: usize = 8;
/// Passes over the values; a chain of controls whose ranges read each other settles in one pass per link.
const MAX_PASSES: usize = 8;

#[derive(Clone, Debug, Default)]
pub struct FenceState {
    /// The fence settled: stored values apply and inputs are taken.
    pub settled: bool,
    /// Values of the stored record of the fence key.
    pub stored: Option<Map<String, Value>>,
    /// Values set by clients, per name bit.
    pub inputs: Vec<Option<Value>>,
    /// The value of each name bit now (`null` for a name that is read but never declared).
    pub values: Vec<Value>,
    /// Node ids of the `Button` and `Option` nodes that sent.
    pub sent: Vec<String>,
    /// Per client id, the `n` of the last applied input (oldest first).
    pub echo: Vec<(String, f64)>,
}

/// The values of a fence, as expressions read them.
pub struct ValScope<'a> {
    pub parser: &'a Parser,
    pub values: &'a [Value],
}

impl Scope for ValScope<'_> {
    fn get(&self, name: &str) -> Option<&Value> {
        let i = self.parser.names.index(name)?;
        if !self.parser.names.declared(i) {
            return None;
        }
        self.values.get(i)
    }
}

/// The spec of the first control that binds bit `b`, and its value when no `State` names it.
pub fn spec_of(parser: &Parser, values: &[Value], b: usize) -> Option<(ControlSpec, Value)> {
    let node = parser.names.binds.get(b).copied().flatten()?;
    let n = &parser.nodes[node as usize];
    let scope = ValScope { parser, values };
    let owned: Vec<Value> = n
        .attrs
        .iter()
        .map(|a| match &a.val {
            AttrVal::Const(v) => v.clone(),
            AttrVal::Expr(e) => expr::eval(e, &scope).0,
        })
        .collect();
    let attrs: Vec<AttrValue<'_>> = n
        .attrs
        .iter()
        .zip(&owned)
        .map(|(a, v)| AttrValue {
            name: &a.name,
            value: v,
            at: a.at,
        })
        .collect();
    control_spec(n.tag, &attrs)
}

impl FenceState {
    /// Recompute every value. Returns the bits whose value changed.
    ///
    /// A control's range may read other names, so the values are found by passes that start from the raw values,
    /// never from the last refresh: the same text and inputs give the same values however the text arrived.
    pub fn recompute(&mut self, parser: &Parser) -> u64 {
        let count = parser.names.list.len();
        self.inputs.resize(count, None);
        let raw: Vec<Option<&Value>> = (0..count).map(|b| self.raw(parser, b)).collect();
        let mut cur: Vec<Value> = raw
            .iter()
            .map(|r| r.cloned().unwrap_or(Value::Null))
            .collect();
        for _ in 0..MAX_PASSES {
            let mut stable = true;
            // In place: of two controls that limit each other the first gives way, and the second reads it.
            for b in 0..count {
                let next = if !parser.names.declared(b) {
                    Value::Null
                } else {
                    match (spec_of(parser, &cur, b), raw[b]) {
                        (Some((spec, default)), Some(raw)) => {
                            fix_value(&spec, raw).unwrap_or(default)
                        }
                        (Some((_, default)), None) => default,
                        (None, Some(raw)) => raw.clone(),
                        (None, None) => Value::Null,
                    }
                };
                stable &= strict_eq(&next, &cur[b]);
                cur[b] = next;
            }
            if stable {
                break;
            }
        }
        let mut changed = 0u64;
        for (b, v) in cur.iter().enumerate() {
            if self
                .values
                .get(b)
                .is_none_or(|old| !strict_eq(old, v) || old.is_null() != v.is_null())
            {
                changed |= 1 << b;
            }
        }
        self.values = cur;
        changed
    }

    /// What bit `b` starts from before its control fixes it: the input, else the stored value, else the declared one.
    fn raw<'a>(&'a self, parser: &'a Parser, b: usize) -> Option<&'a Value> {
        if !parser.names.declared(b) {
            return None;
        }
        let stored = if self.settled {
            self.stored
                .as_ref()
                .and_then(|m| m.get(&parser.names.list[b]))
        } else {
            None
        };
        self.inputs
            .get(b)
            .and_then(Option::as_ref)
            .or(stored)
            .or(parser.names.decl[b].as_ref())
    }

    /// The values a stored record keeps: the ones a reload starts from, so it fixes them as this session does. A
    /// name with no value of its own (a control's default) is left out.
    pub fn stored_values(&self, parser: &Parser) -> Map<String, Value> {
        let mut out = Map::new();
        for (b, name) in parser.names.list.iter().enumerate() {
            if let Some(v) = self.raw(parser, b) {
                out.insert(name.clone(), v.clone());
            }
        }
        out
    }

    /// The declared names and their values, in declaration order.
    pub fn named_values(&self, parser: &Parser) -> Map<String, Value> {
        let mut out = Map::new();
        for (b, name) in parser.names.list.iter().enumerate() {
            if parser.names.declared(b) {
                out.insert(
                    name.clone(),
                    self.values.get(b).cloned().unwrap_or(Value::Null),
                );
            }
        }
        out
    }

    pub fn has_names(&self, parser: &Parser) -> bool {
        (0..parser.names.list.len()).any(|b| parser.names.declared(b))
    }

    pub fn echo_map(&self) -> Option<Map<String, Value>> {
        if self.echo.is_empty() {
            return None;
        }
        Some(
            self.echo
                .iter()
                .map(|(c, n)| (c.clone(), num(*n)))
                .collect(),
        )
    }

    /// The last applied `n` of a client.
    pub fn last_n(&self, client: &str) -> Option<f64> {
        self.echo.iter().find(|(c, _)| c == client).map(|(_, n)| *n)
    }

    pub fn note_echo(&mut self, client: &str, n: f64) {
        self.echo.retain(|(c, _)| c != client);
        self.echo.push((client.to_string(), n));
        if self.echo.len() > MAX_ECHO {
            self.echo.remove(0);
        }
    }
}
