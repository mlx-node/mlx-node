//! Strict SIMD-accelerated base64 decoding exported to NAPI (`decodeBase64Strict`).
//!
//! Accepts standard (`+`/`/`) and URL-safe (`-`/`_`) base64, padded or unpadded,
//! with optional ASCII whitespace wrapping (`' '`, `'\t'`, `'\n'`, `'\r'`).
//!
//! Strictness contract:
//! - Rejects empty or whitespace-only input.
//! - Rejects form feed (`\x0c`), vertical tab (`\x0b`), NUL (`\0`), non-ASCII,
//!   and any non-alphabet bytes (only `' '`, `'\t'`, `'\n'`, `'\r'` are stripped).
//! - Rejects mixed standard (`+`/`/`) and URL-safe (`-`/`_`) alphabets.
//! - Rejects malformed, partial, interior, or excess `=` padding and `len % 4 == 1`.
//! - Rejects non-canonical non-zero trailing bits per RFC 4648 §3.5 (e.g.
//!   `"AB=="`, `"AB"`, `"AAB="`, `"AAB"`, `"+/=="`, `"-_=="`), enforced natively
//!   by `base64_simd`'s non-forgiving engines (`STANDARD`, `STANDARD_NO_PAD`,
//!   `URL_SAFE`, `URL_SAFE_NO_PAD`).

use napi::bindgen_prelude::{Error, Result, Status, Uint8Array};
use napi_derive::napi;

const DEFAULT_ERROR_MESSAGE: &str = "Could not process image";

/// Error returned when strict base64 decoding fails.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Base64DecodeError;

impl std::fmt::Display for Base64DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("invalid base64 input")
    }
}

impl std::error::Error for Base64DecodeError {}

#[inline]
fn has_ignorable_whitespace(bytes: &[u8]) -> bool {
    memchr::memchr3(b' ', b'\n', b'\r', bytes).is_some() || memchr::memchr(b'\t', bytes).is_some()
}

#[inline]
fn is_ignorable_whitespace(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

fn decode_clean_slice(clean: &[u8]) -> std::result::Result<Vec<u8>, Base64DecodeError> {
    if clean.is_empty() {
        return Err(Base64DecodeError);
    }

    // If standard (`+`/`/`) and URL-safe (`-`/`_`) alphabets are mixed, selecting
    // the URL-safe engine makes `base64_simd` reject `+` and `/` natively.
    let url_safe = memchr::memchr2(b'-', b'_', clean).is_some();
    let padded = clean.ends_with(b"=");
    let engine = match (url_safe, padded) {
        (false, true) => base64_simd::STANDARD,
        (false, false) => base64_simd::STANDARD_NO_PAD,
        (true, true) => base64_simd::URL_SAFE,
        (true, false) => base64_simd::URL_SAFE_NO_PAD,
    };

    let decoded = engine.decode_to_vec(clean).map_err(|_| Base64DecodeError)?;
    if decoded.is_empty() {
        return Err(Base64DecodeError);
    }
    Ok(decoded)
}

/// Strictly decode a base64 string into raw bytes using SIMD acceleration.
///
/// Accepts ASCII whitespace `' '`/`'\t'`/`'\n'`/`'\r'`, standard or URL-safe
/// alphabets (never mixed), padded or unpadded, and enforces canonical zero
/// trailing bits per RFC 4648 §3.5. Rejects empty input, form feed (`\x0c`),
/// vertical tab (`\x0b`), malformed padding, and invalid characters.
pub fn decode_base64_strict_bytes(
    encoded: &str,
) -> std::result::Result<Vec<u8>, Base64DecodeError> {
    let bytes = encoded.as_bytes();
    if has_ignorable_whitespace(bytes) {
        let mut cleaned = Vec::with_capacity(bytes.len());
        cleaned.extend(
            bytes
                .iter()
                .copied()
                .filter(|&b| !is_ignorable_whitespace(b)),
        );
        decode_clean_slice(&cleaned)
    } else {
        decode_clean_slice(bytes)
    }
}

/// Strictly decode base64 using SIMD acceleration into a plain, tightly sized
/// `Uint8Array` (exported to JS as `decodeBase64Strict`).
///
/// Accepts ASCII whitespace (space, tab, LF, CR), unpadded or properly padded
/// standard base64, and URL-safe base64. Rejects empty input, form feed (0x0c),
/// vertical tab (0x0b), mixed alphabets, malformed padding, invalid characters,
/// and non-canonical trailing bits per RFC 4648 §3.5.
#[napi]
pub fn decode_base64_strict(encoded: String, error_message: Option<String>) -> Result<Uint8Array> {
    let mut buf = encoded.into_bytes();
    if has_ignorable_whitespace(&buf) {
        buf.retain(|&b| !is_ignorable_whitespace(b));
    }
    match decode_clean_slice(&buf) {
        Ok(decoded) => Ok(Uint8Array::new(decoded)),
        Err(Base64DecodeError) => Err(Error::new(
            Status::GenericFailure,
            error_message.as_deref().unwrap_or(DEFAULT_ERROR_MESSAGE),
        )),
    }
}
