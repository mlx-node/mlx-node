//! Schema-driven tool-argument type coercion.
//!
//! Port of vLLM's `ParserEngine._fix_arg_types` / `coerce_to_schema_type`.
//! Templates that write argument values as bare text (Qwen3.5 `<parameter=…>`,
//! K2 `xml`, Muse-Glimmer `<atem:parameter>`) render `700` and `"700"`
//! identically, so only the request's tool schema can say which one the model
//! meant. Parsers stay schema-blind; this runs once at the NAPI boundary, where
//! `ChatConfig.tools` is still in scope.
//!
//! Deliberate differences from vLLM:
//! - A property with no recognizable type, or an `anyOf` / `oneOf` with an
//!   untyped choice (`$ref`, `{}`), is left exactly as the parser produced
//!   it (vLLM treats it as `string`).
//! - An `object` / `array` candidate must parse to that container kind (vLLM
//!   accepts any JSON there).
//! - A typed `null` stays `null` (vLLM turns it into the string `"null"` under
//!   a string schema, which breaks `Option` fields in strict deserializers).
//! - A typed scalar (JSON / LFM2 / nested JSON) the schema already admits is
//!   kept: `"null"` under `["string","null"]` stays a string (vLLM re-coerces
//!   every string by priority). Priority applies only to bare text and to
//!   typed values the schema does not admit.
//! - `allOf` branches intersect (vLLM unions them); an empty intersection
//!   leaves the value as parsed.
//! - A bare-text string written as a JSON string literal of one token
//!   (` "mlx_web__web_search"`) becomes that token (vLLM keeps the quotes).

use std::sync::Arc;

use serde_json::{Map, Number, Value};

use super::ToolCallResult;
use crate::engine::types::{ChatConfig, ChatStreamChunk};
use crate::tokenizer::ToolDefinition;

/// Each tool's `parameters.properties` schema, keyed by tool name.
#[derive(Debug)]
pub struct ToolArgSchemas {
    by_name: std::collections::HashMap<String, Map<String, Value>>,
}

impl ToolArgSchemas {
    /// `None` when the request carries no tool with a usable `properties`
    /// schema, so schema-less requests skip coercion entirely.
    pub fn from_config(config: &ChatConfig) -> Option<Arc<Self>> {
        Self::from_tools(config.tools.as_deref()?).map(Arc::new)
    }

    fn from_tools(tools: &[ToolDefinition]) -> Option<Self> {
        let mut by_name = std::collections::HashMap::new();
        for tool in tools {
            let function = &tool.function;
            let Some(properties) = function
                .parameters
                .as_ref()
                .and_then(|p| p.properties.as_deref())
            else {
                continue;
            };
            match serde_json::from_str::<Value>(properties) {
                Ok(Value::Object(props)) if !props.is_empty() => {
                    by_name.entry(function.name.clone()).or_insert(props);
                }
                Ok(_) => {}
                Err(e) => tracing::debug!(
                    tool = %function.name,
                    error = %e,
                    "skipping tool-argument coercion: properties is not valid JSON"
                ),
            }
        }
        (!by_name.is_empty()).then_some(Self { by_name })
    }

    /// Coerce the arguments of every successfully parsed call whose tool name
    /// is known. Keys absent from the schema, or absent from a present
    /// `raw_argument_text`, are left untouched.
    pub fn coerce_calls(&self, calls: &mut [ToolCallResult]) {
        for call in calls {
            if call.status != "ok" {
                continue;
            }
            let Some(props) = self.by_name.get(&call.name) else {
                continue;
            };
            let Value::Object(args) = &mut call.arguments else {
                continue;
            };
            let raw_text = call.raw_argument_text.as_ref();
            for (key, value) in args.iter_mut() {
                let Some(prop) = props.get(key).filter(|p| p.is_object()) else {
                    continue;
                };
                match (raw_text.map(|m| m.get(key)), schema_types(prop)) {
                    (Some(None), _) => {}
                    // A valid enum string stays one: `{"enum":["00042",7]}`,
                    // but not where the effective type excludes strings.
                    (Some(Some(raw)), types)
                        if types.is_none_or(|t| t.has(TypeSet::STRING))
                            && enum_has_string(prop, raw) =>
                    {
                        *value = Value::String(raw.clone());
                    }
                    (Some(Some(raw)), Some(types)) => {
                        *value = coerce_str(raw, types);
                        if value.is_object() || value.is_array() {
                            coerce_value(value, prop);
                        }
                    }
                    _ => coerce_value(value, prop),
                }
            }
        }
    }
}

/// [`ToolArgSchemas::coerce_calls`] for an optional schema set.
pub(crate) fn coerce_tool_calls(schemas: Option<&ToolArgSchemas>, calls: &mut [ToolCallResult]) {
    if let Some(schemas) = schemas {
        schemas.coerce_calls(calls);
    }
}

/// Coerce the tool calls of a streamed chunk. Only `Ok` chunks carrying
/// `tool_calls` (the terminal chunk) are touched.
pub fn coerce_chunk(schemas: Option<&ToolArgSchemas>, chunk: &mut napi::Result<ChatStreamChunk>) {
    if let Ok(chunk) = chunk
        && let Some(calls) = chunk.tool_calls.as_mut()
    {
        coerce_tool_calls(schemas, calls);
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn chat_session_call_for_test(
    rx: tokio::sync::oneshot::Receiver<napi::Result<crate::engine::types::ChatResult>>,
    tool_schemas: Option<Arc<ToolArgSchemas>>,
) -> crate::engine::types::ChatSessionCall {
    crate::engine::types::ChatSessionCall {
        cancelled: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        result_rx: std::sync::Mutex::new(Some(rx)),
        tool_schemas,
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct TypeSet(u8);

impl TypeSet {
    const NULL: u8 = 1;
    const INTEGER: u8 = 1 << 1;
    const NUMBER: u8 = 1 << 2;
    const BOOLEAN: u8 = 1 << 3;
    const OBJECT: u8 = 1 << 4;
    const ARRAY: u8 = 1 << 5;
    const STRING: u8 = 1 << 6;

    fn has(self, bit: u8) -> bool {
        self.0 & bit != 0
    }

    fn insert_name(&mut self, name: &str) {
        let name = name.trim().to_lowercase();
        self.0 |= match name.as_str() {
            "null" => Self::NULL,
            "integer" | "int" | "int32" | "int64" | "uint" | "uint32" | "uint64" | "long"
            | "short" | "unsigned" => Self::INTEGER,
            "number" | "float" | "float32" | "float64" | "double" => Self::NUMBER,
            "boolean" | "bool" => Self::BOOLEAN,
            "object" | "dict" => Self::OBJECT,
            "array" | "arr" | "list" | "sequence" => Self::ARRAY,
            "string" | "str" | "text" | "varchar" | "char" | "enum" => Self::STRING,
            _ => 0,
        };
    }

    fn insert_value_kind(&mut self, value: &Value) {
        self.0 |= match value {
            Value::Null => Self::NULL,
            Value::Bool(_) => Self::BOOLEAN,
            Value::Number(n) if n.is_i64() || n.is_u64() => Self::INTEGER,
            Value::Number(_) => Self::NUMBER,
            Value::String(_) => Self::STRING,
            Value::Array(_) => Self::ARRAY,
            Value::Object(_) => Self::OBJECT,
        };
    }

    /// `allOf` semantics; `integer` is a subset of `number`.
    fn intersect(self, other: Self) -> Self {
        let mut bits = self.0 & other.0;
        if (self.has(Self::NUMBER) && other.has(Self::INTEGER))
            || (self.has(Self::INTEGER) && other.has(Self::NUMBER))
        {
            bits |= Self::INTEGER;
        }
        Self(bits)
    }

    fn admits(self, value: &Value) -> bool {
        match value {
            Value::Null => self.has(Self::NULL),
            Value::Bool(_) => self.has(Self::BOOLEAN),
            Value::Number(n) if n.is_i64() || n.is_u64() => {
                self.has(Self::INTEGER) || self.has(Self::NUMBER)
            }
            Value::Number(_) => self.has(Self::NUMBER),
            Value::String(_) => self.has(Self::STRING),
            Value::Array(_) => self.has(Self::ARRAY),
            Value::Object(_) => self.has(Self::OBJECT),
        }
    }
}

/// Types a property schema admits, from `type`, `enum` member kinds and
/// `anyOf` / `oneOf` (union) and `allOf` (intersection). `None` when nothing
/// recognizable is declared (`$ref`-only, untyped, or unknown type names) or
/// the `allOf` intersection is empty.
pub fn schema_types(schema: &Value) -> Option<TypeSet> {
    /// `None` = unconstrained; `Some(TypeSet(0))` = unsatisfiable.
    fn resolve(schema: &Value) -> Option<TypeSet> {
        let schema = schema.as_object()?;
        let mut set = TypeSet::default();
        match schema.get("type") {
            Some(Value::String(t)) => set.insert_name(t),
            Some(Value::Array(ts)) => ts
                .iter()
                .filter_map(Value::as_str)
                .for_each(|t| set.insert_name(t)),
            _ => {}
        }
        let mut resolved = (set.0 != 0).then_some(set);
        if let Some(Value::Array(members)) = schema.get("enum") {
            let mut kinds = TypeSet::default();
            members.iter().for_each(|m| kinds.insert_value_kind(m));
            resolved = Some(resolved.map_or(kinds, |r| r.intersect(kinds)));
        }
        for key in ["anyOf", "oneOf"] {
            if let Some(Value::Array(choices)) = schema.get(key) {
                // An untyped choice (`$ref`, `{}`) admits anything, so the
                // union adds no constraint; dropping it would shrink
                // `Option<Enum>` to null-only and rewrite valid strings.
                let union = choices
                    .iter()
                    .map(resolve)
                    .try_fold(TypeSet::default(), |u, c| c.map(|c| TypeSet(u.0 | c.0)));
                if let Some(union) = union {
                    resolved = Some(resolved.map_or(union, |r| r.intersect(union)));
                }
            }
        }
        if let Some(Value::Array(branches)) = schema.get("allOf") {
            for branch in branches.iter().filter_map(resolve) {
                resolved = Some(resolved.map_or(branch, |r| r.intersect(branch)));
            }
        }
        resolved
    }
    resolve(schema).filter(|set| set.0 != 0)
}

/// `raw` is a string member of an `enum` in the schema or in any of its
/// `anyOf` / `oneOf` / `allOf` branches (the branches `schema_types` reads).
fn enum_has_string(schema: &Value, raw: &str) -> bool {
    if matches!(schema.get("enum"), Some(Value::Array(members))
        if members.iter().any(|m| m.as_str() == Some(raw)))
    {
        return true;
    }
    ["anyOf", "oneOf", "allOf"].iter().any(|key| {
        matches!(schema.get(key), Some(Value::Array(branches))
            if branches.iter().any(|branch| enum_has_string(branch, raw)))
    })
}

/// `Number.MAX_SAFE_INTEGER`. NAPI hands JS a `BigInt` for any integer beyond
/// it, and `JSON.stringify` throws on `BigInt`, failing the finished turn.
const MAX_SAFE_INTEGER: i64 = (1 << 53) - 1;

fn parse_integer(raw: &str) -> Option<Value> {
    raw.trim()
        .parse::<i64>()
        .ok()
        .filter(|n| n.unsigned_abs() <= MAX_SAFE_INTEGER as u64)
        .map(Value::from)
}

fn parse_number(raw: &str) -> Option<Value> {
    if let Some(n) = parse_integer(raw) {
        return Some(n);
    }
    if is_integer_literal(raw) {
        return None;
    }
    let f = raw.trim().parse::<f64>().ok().filter(|f| f.is_finite())?;
    if f.fract() == 0.0 && f.abs() <= MAX_SAFE_INTEGER as f64 {
        return Some(Value::from(f as i64));
    }
    Number::from_f64(f).map(Value::Number)
}

/// Coerce one bare-text value to the first type in the vLLM priority order
/// null > integer > number > boolean > object > array > string that accepts
/// it. If none does, the text is JSON-parsed, else kept verbatim.
pub fn coerce_str(raw: &str, types: TypeSet) -> Value {
    if types.has(TypeSet::NULL) && raw.to_lowercase() == "null" {
        return Value::Null;
    }
    if types.has(TypeSet::INTEGER)
        && let Some(n) = parse_integer(raw)
    {
        return n;
    }
    if types.has(TypeSet::NUMBER)
        && let Some(n) = parse_number(raw)
    {
        return n;
    }
    if types.has(TypeSet::BOOLEAN) {
        match raw.trim().to_lowercase().as_str() {
            "true" | "1" => return Value::Bool(true),
            "false" | "0" => return Value::Bool(false),
            _ => {}
        }
    }
    if types.has(TypeSet::OBJECT)
        && let Some(v @ Value::Object(_)) = parse_js_safe(raw)
    {
        return v;
    }
    if types.has(TypeSet::ARRAY)
        && let Some(v @ Value::Array(_)) = parse_js_safe(raw)
    {
        return v;
    }
    if types.has(TypeSet::STRING) {
        return Value::String(quoted_token(raw).unwrap_or_else(|| raw.to_string()));
    }
    if is_integer_literal(raw) && parse_integer(raw).is_none() {
        return Value::String(raw.to_string());
    }
    parse_js_safe(raw).unwrap_or_else(|| Value::String(raw.to_string()))
}

/// The content of a bare-text string the model wrote as a JSON string literal
/// holding one token, such as ` "mlx_web__web_search"`: these templates write
/// strings without quotes, so the quotes are a slip that would break a name,
/// path or URL. A literal with whitespace inside (`"exact phrase"`) keeps its
/// quotes; vLLM keeps them in every case.
fn quoted_token(raw: &str) -> Option<String> {
    let text = raw.trim();
    if text.len() < 3 || !text.starts_with('"') || !text.ends_with('"') {
        return None;
    }
    let token: String = serde_json::from_str(text).ok()?;
    let plain = |c: char| !c.is_whitespace() && !c.is_control() && c != '"' && c != '\\';
    (!token.is_empty() && token.chars().all(plain)).then_some(token)
}

/// JSON-parse `raw`, refusing any result holding an integer beyond
/// [`MAX_SAFE_INTEGER`] at any depth.
fn parse_js_safe(raw: &str) -> Option<Value> {
    fn safe(v: &Value) -> bool {
        match v {
            Value::Number(n) if !n.is_f64() => n
                .as_i64()
                .is_some_and(|i| i.unsigned_abs() <= MAX_SAFE_INTEGER as u64),
            Value::Array(items) => items.iter().all(safe),
            Value::Object(map) => map.values().all(safe),
            _ => true,
        }
    }
    serde_json::from_str::<Value>(raw).ok().filter(safe)
}

fn is_integer_literal(raw: &str) -> bool {
    let t = raw.trim();
    let digits = t.strip_prefix(['-', '+']).unwrap_or(t);
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

/// Coerce an already-typed value against its property schema, recursing
/// through `properties` and `items`. A scalar the schema already admits is
/// kept as typed.
pub fn coerce_value(value: &mut Value, schema: &Value) {
    if !schema.is_object() {
        return;
    }
    let types = schema_types(schema);
    if !value.is_object() && !value.is_array() && types.is_some_and(|t| t.admits(value)) {
        return;
    }
    match value {
        Value::Null => {}
        Value::String(s) => {
            if let Some(types) = types {
                *value = coerce_str(s, types);
                if value.is_object() || value.is_array() {
                    coerce_value(value, schema);
                }
            }
        }
        Value::Object(map) => {
            let mut nodes = Vec::new();
            container_schemas(schema, TypeSet::OBJECT, &mut nodes);
            for node in nodes {
                if let Some(Value::Object(props)) = node.get("properties") {
                    coerce_map(map, props);
                }
            }
        }
        Value::Array(items) => {
            let mut nodes = Vec::new();
            container_schemas(schema, TypeSet::ARRAY, &mut nodes);
            for node in nodes {
                if let Some(item_schema @ Value::Object(_)) = node.get("items") {
                    for item in items.iter_mut() {
                        coerce_value(item, item_schema);
                    }
                }
            }
        }
        Value::Number(_) | Value::Bool(_) => {
            if let Some(types) = types {
                let coerced = coerce_str(&value.to_string(), types);
                if coerced != *value && (types.has(TypeSet::STRING) || !coerced.is_string()) {
                    *value = coerced;
                }
            }
        }
    }
}

/// The schema nodes whose `properties` / `items` apply to a container of
/// kind `bit`: the node, every `allOf` branch, and the one `anyOf` / `oneOf`
/// choice that can admit that kind (none when several can, untyped ones
/// included, as the match is unknown).
fn container_schemas<'a>(schema: &'a Value, bit: u8, out: &mut Vec<&'a Map<String, Value>>) {
    let Some(obj) = schema.as_object() else {
        return;
    };
    out.push(obj);
    if let Some(Value::Array(branches)) = obj.get("allOf") {
        for branch in branches {
            container_schemas(branch, bit, out);
        }
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(Value::Array(choices)) = obj.get(key) {
            let mut fitting = choices
                .iter()
                .filter(|c| schema_types(c).is_none_or(|t| t.has(bit)));
            if let (Some(only), None) = (fitting.next(), fitting.next()) {
                container_schemas(only, bit, out);
            }
        }
    }
}

fn coerce_map(args: &mut Map<String, Value>, props: &Map<String, Value>) {
    for (key, value) in args.iter_mut() {
        if let Some(prop) = props.get(key).filter(|p| p.is_object()) {
            coerce_value(value, prop);
        }
    }
}
