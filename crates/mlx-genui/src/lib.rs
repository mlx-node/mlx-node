#![deny(clippy::all)]

mod catalog;
mod code;
mod date;
mod diff;
pub mod docs;
mod expr;
mod format;
mod lex;
mod parse;
mod pass;
mod reconcile;
mod route;
mod scan;
mod state;
mod tree;
mod value;
pub mod wire;

#[cfg(test)]
mod tests;

use std::panic::{AssertUnwindSafe, catch_unwind};

use napi::bindgen_prelude::*;
use napi_derive::napi;
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::docs::Docs;
use crate::wire::{UiEvent, UiInput, UiResult, UiTextChange};

fn read<'v, T: DeserializeOwned>(env: &Env, value: Unknown<'v>, what: &str) -> Result<T> {
    env.from_js_value(value)
        .map_err(|e| Error::new(Status::InvalidArg, format!("{what}: {e}")))
}

/// napi's serde reader reads an integral JS number as an i64 and saturates past 2^63 (1e20 read as 9.2e18). Values
/// that carry client or stored numbers cross as `JSON.stringify` text instead, where serde_json keeps them f64.
fn read_json<T: DeserializeOwned>(env: &Env, value: Unknown<'_>, what: &str) -> Result<T> {
    let json: napi::JSON<'_> = env.get_global()?.get_named_property_unchecked("JSON")?;
    let text = json.stringify(value)?;
    serde_json::from_str(&text).map_err(|e| Error::new(Status::InvalidArg, format!("{what}: {e}")))
}

/// napi's serde path sets each property with its own call: 2,000 changed nodes cost 4 ms that way. One
/// `JSON.parse` of the serde_json text builds the same plain objects in a quarter of the time.
fn to_js<'env, T: Serialize>(env: &'env Env, value: &T) -> Result<Unknown<'env>> {
    let text = serde_json::to_string(value).map_err(|e| Error::from_reason(e.to_string()))?;
    let json: napi::JSON<'env> = env.get_global()?.get_named_property_unchecked("JSON")?;
    let parse: Function<'env, String, Unknown<'env>> =
        json.get_named_property_unchecked("parse")?;
    parse.call(text)
}

fn caught<T>(f: impl FnOnce() -> T, fallback: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| fallback())
}

/// The generated UI of one conversation (docs/intelligent-ui.md section 7).
#[napi]
pub struct UiDocs {
    inner: Docs,
}

#[napi]
impl UiDocs {
    #[napi(constructor, ts_args_type = "stored: UiStoredFile | null")]
    pub fn new(env: &Env, stored: Option<Unknown<'_>>) -> Result<Self> {
        let stored = match stored {
            Some(v) if !matches!(v.get_type()?, ValueType::Null | ValueType::Undefined) => {
                Some(read_json::<serde_json::Value>(env, v, "stored")?)
            }
            _ => None,
        };
        let inner = Docs::new(stored).map_err(|e| Error::new(Status::InvalidArg, e))?;
        Ok(Self { inner })
    }

    #[napi(ts_args_type = "changes: UiTextChange[]", ts_return_type = "UiResult")]
    pub fn update<'env>(&mut self, env: &'env Env, changes: Unknown<'_>) -> Result<Unknown<'env>> {
        let changes: Vec<UiTextChange> = read(env, changes, "changes")?;
        let result = self
            .inner
            .update(&changes)
            .map_err(|e| Error::new(Status::InvalidArg, e))?;
        to_js(env, &result)
    }

    #[napi(ts_return_type = "UiResult")]
    pub fn cut<'env>(&mut self, env: &'env Env, from: u32) -> Result<Unknown<'env>> {
        to_js(env, &self.inner.cut(from))
    }

    #[napi(ts_return_type = "UiEntry[]")]
    pub fn snapshot<'env>(&self, env: &'env Env) -> Result<Unknown<'env>> {
        to_js(env, &self.inner.snapshot())
    }

    #[napi(ts_args_type = "input: UiInput", ts_return_type = "UiResult")]
    pub fn input<'env>(&mut self, env: &'env Env, input: Unknown<'_>) -> Result<Unknown<'env>> {
        let input: UiInput = match read_json(env, input, "input") {
            Ok(v) => v,
            Err(_) => return to_js(env, &UiResult::refused("bad-input")),
        };
        to_js(env, &self.inner.input(&input))
    }

    #[napi(ts_args_type = "event: UiEvent", ts_return_type = "UiSentResult")]
    pub fn sent<'env>(&mut self, env: &'env Env, event: Unknown<'_>) -> Result<Unknown<'env>> {
        let event: UiEvent = read(env, event, "event")?;
        to_js(env, &self.inner.sent(&event))
    }

    #[napi(ts_return_type = "UiError[] | null")]
    pub fn errors<'env>(
        &mut self,
        env: &'env Env,
        entry: u32,
        ordinal: u32,
        key: String,
    ) -> Result<Unknown<'env>> {
        let errors = caught(|| self.inner.errors(entry, ordinal, &key), || None);
        to_js(env, &errors)
    }

    #[napi(ts_return_type = "UiPassAsk | null")]
    pub fn ask<'env>(
        &mut self,
        env: &'env Env,
        entry: u32,
        ordinal: u32,
        key: String,
    ) -> Result<Unknown<'env>> {
        let ask = caught(|| self.inner.ask(entry, ordinal, &key), || None);
        to_js(env, &ask)
    }

    #[napi(ts_return_type = "UiResult")]
    #[allow(clippy::too_many_arguments)]
    pub fn pass<'env>(
        &mut self,
        env: &'env Env,
        entry: u32,
        ordinal: u32,
        key: String,
        text: String,
        done: bool,
        last: bool,
    ) -> Result<Unknown<'env>> {
        let result = self.inner.pass(entry, ordinal, &key, &text, done, last);
        to_js(env, &result)
    }

    #[napi(ts_return_type = "UiResult")]
    pub fn pass_failed<'env>(
        &mut self,
        env: &'env Env,
        entry: u32,
        ordinal: u32,
        key: String,
        reason: String,
    ) -> Result<Unknown<'env>> {
        let _ = reason;
        to_js(env, &self.inner.pass_failed(entry, ordinal, &key))
    }
}
