//! The wire and store types of sections 7.2, 9.3 and 12 (`packages/genui/types.d.ts` holds the same shapes).

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

fn is_false(b: &bool) -> bool {
    !*b
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiNode {
    pub id: String,
    pub tag: String,
    pub props: Map<String, Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kids: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub hidden: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiError {
    pub line: u32,
    pub col: u32,
    pub code: String,
    pub message: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiFenceMeta {
    pub kind: String,
    pub status: String,
    pub head: String,
    pub roots: Vec<String>,
    pub errors: Vec<UiError>,
    /// The state names that an expression reads, once settled: a control of any other name changes nothing else.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reads: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiLive {
    pub values: Map<String, Value>,
    pub sent: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub echo: Option<Map<String, Value>>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "lowercase")]
pub enum UiOp {
    Fence {
        e: u32,
        f: u32,
        meta: UiFenceMeta,
    },
    Node {
        e: u32,
        f: u32,
        node: UiNode,
    },
    Text {
        e: u32,
        f: u32,
        id: String,
        append: String,
    },
    Kids {
        e: u32,
        f: u32,
        id: String,
        append: Vec<String>,
    },
    Del {
        e: u32,
        f: u32,
        ids: Vec<String>,
    },
    Live {
        e: u32,
        f: u32,
        live: UiLive,
    },
    Drop {
        e: u32,
        from: u32,
    },
    Cut {
        from: u32,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiFence {
    pub f: u32,
    pub meta: UiFenceMeta,
    pub nodes: Vec<UiNode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live: Option<UiLive>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiEntry {
    pub e: u32,
    pub fences: Vec<UiFence>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiStoredPass {
    pub text: String,
    pub status: String,
    pub rounds: f64,
    pub model: String,
    pub at: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiStoredFence {
    pub key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub values: Option<Map<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sent: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pass: Option<UiStoredPass>,
    pub at: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiStoredFile {
    pub v: u32,
    pub fences: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiPassAsk {
    pub entry: u32,
    pub ordinal: u32,
    pub key: String,
    pub intent: String,
    pub data: Value,
    pub context: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiTextChange {
    pub entry: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub append: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    pub done: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiInput {
    pub entry: u32,
    pub ordinal: u32,
    pub key: String,
    pub name: String,
    pub value: Value,
    pub client: String,
    pub n: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiEvent {
    pub entry: u32,
    pub ordinal: u32,
    pub key: String,
    pub node: String,
    pub kind: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UiResult {
    pub ops: Vec<UiOp>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub store: Vec<UiStoredFence>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub asks: Vec<UiPassAsk>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refused: Option<String>,
}

impl UiResult {
    pub fn refused(why: &str) -> Self {
        Self {
            refused: Some(why.to_string()),
            ..Self::default()
        }
    }

    pub fn merge(&mut self, other: UiResult) {
        self.ops.extend(other.ops);
        self.store.extend(other.store);
        self.asks.extend(other.asks);
        if other.refused.is_some() {
            self.refused = other.refused;
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiSentResult {
    pub result: UiResult,
    pub note: Option<String>,
    pub stale: bool,
}
