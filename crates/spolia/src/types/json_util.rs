//! Shared JSON object alias, internal token guard, UTF-8 boundary slicing, and bounded JSON formatting.
//!
//! Rank-0 utility leaf consumed across registries, media, harness, tools, protocols, and ingress layers.

use serde::Serialize;
use serde_json::Value;

use crate::types::MAX_PRETTY_PRINT_JSON_CHARS;

/// Counts Unicode scalar values in valid UTF-8 `text` via 64-bit SWAR continuation-byte popcount.
#[inline]
#[must_use]
pub fn count_utf8_chars(text: &str) -> usize {
    count_utf8_chars_bytes(text.as_bytes())
}

/// Reads a little-endian `u32` from `bytes[offset..offset + 4]`.
#[inline]
pub(crate) const fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

/// Reads a little-endian `u64` from `bytes[offset..offset + 8]`.
#[inline]
pub(crate) const fn read_u64_le(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ])
}

/// Scans `bytes` in 32-byte SWAR blocks (skipping pure-ASCII blocks in 1 branch), summing `word_fn`
/// over high-bit `u64` words and `byte_pred` over trailing `< 8` bytes.
#[inline]
pub(crate) fn swar_sum_non_ascii_bytes(
    bytes: &[u8],
    word_fn: impl Fn(u64) -> usize,
    byte_pred: impl Fn(u8) -> bool,
) -> usize {
    const HI80: u64 = 0x8080_8080_8080_8080;
    let mut sum = 0usize;
    let (chunks32, rem32) = bytes.as_chunks::<32>();
    for c in chunks32 {
        let w0 = read_u64_le(c, 0);
        let w1 = read_u64_le(c, 8);
        let w2 = read_u64_le(c, 16);
        let w3 = read_u64_le(c, 24);
        if ((w0 | w1 | w2 | w3) & HI80) != 0 {
            sum += word_fn(w0) + word_fn(w1) + word_fn(w2) + word_fn(w3);
        }
    }
    let (chunks8, rem8) = rem32.as_chunks::<8>();
    for c in chunks8 {
        let w = u64::from_le_bytes(*c);
        if (w & HI80) != 0 {
            sum += word_fn(w);
        }
    }
    sum + rem8.iter().filter(|&&b| byte_pred(b)).count()
}

/// Counts UTF-8 non-continuation bytes via 64-bit SWAR popcount.
#[inline]
pub(crate) fn count_utf8_chars_bytes(bytes: &[u8]) -> usize {
    const HI80: u64 = 0x8080_8080_8080_8080;
    const B6_40: u64 = 0x4040_4040_4040_4040;
    let cont_bytes = swar_sum_non_ascii_bytes(
        bytes,
        |w| (((w & HI80) >> 7) & ((!w & B6_40) >> 6)).count_ones() as usize,
        |b| (b & 0xC0) == 0x80,
    );
    bytes.len() - cont_bytes
}

/// Insertion-order-preserving JSON object map (`serde_json::Map` with `preserve_order`).
pub type JsonObject = serde_json::Map<String, Value>;

/// Internal NUL-prefixed sentinel shared by elided media and verbatim text tokens.
pub(crate) const ELIDE_PREFIX: &str = "\0SPOLIA_";

/// Returns true when `raw` begins with the internal NUL-prefixed elision sentinel.
#[inline]
pub(crate) fn is_internal_spolia_token(raw: &str) -> bool {
    raw.starts_with(ELIDE_PREFIX)
}

/// Compiles a static regex literal verified by `spolia::tests::all_56_static_lazylock_regexes_compile`.
#[expect(
    clippy::expect_used,
    reason = "compile-time static regex literal exhaustively verified by unit test"
)]
#[must_use]
pub(crate) fn compile_static_regex(pattern: &'static str) -> regex::Regex {
    regex::Regex::new(pattern).expect("valid static regex literal")
}

/// Rounds `idx` down to the nearest valid UTF-8 character boundary in `text`.
#[must_use]
pub(crate) fn floor_char_boundary(text: &str, idx: usize) -> usize {
    let mut pos = idx.min(text.len());
    while pos > 0 && !text.is_char_boundary(pos) {
        pos -= 1;
    }
    pos
}

/// Safely slices `text` starting at `start` up to at most `max_bytes`, rounding down to a char boundary.
#[must_use]
pub(crate) fn prefix_window(text: &str, start: usize, max_bytes: usize) -> &str {
    if start >= text.len() || !text.is_char_boundary(start) {
        return "";
    }
    let end = floor_char_boundary(text, start.saturating_add(max_bytes));
    if end <= start { "" } else { &text[start..end] }
}

/// Returns the first trimmed non-empty string field found in `obj` following `keys` order.
#[must_use]
pub(crate) fn first_non_empty_str<'a>(obj: &'a JsonObject, keys: &[&str]) -> Option<&'a str> {
    for &key in keys {
        if let Some(val) = obj.get(key).and_then(Value::as_str) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed);
            }
        }
    }
    None
}

#[inline]
pub(crate) fn within_char_limit(text: &str, max_chars: usize) -> bool {
    text.len() <= max_chars
        || (text.len() <= max_chars.saturating_mul(4) && count_utf8_chars(text) <= max_chars)
}

#[inline]
pub(crate) fn is_non_empty_json_container(value: &Value) -> bool {
    match value {
        Value::Object(map) => !map.is_empty(),
        Value::Array(arr) => !arr.is_empty(),
        _ => false,
    }
}

/// Serializes any [`Serialize`] value into `(display, compact)`, skipping pretty indentation beyond `max_chars`.
#[cfg(test)]
#[must_use]
pub(crate) fn dump_bounded_serializable_with_limit<T: Serialize + ?Sized>(
    value: &T,
    is_non_empty_container: bool,
    max_chars: usize,
) -> (String, String) {
    let Ok(compact) = serde_json::to_string(value) else {
        let fallback = "\"[deeply nested schema]\"".to_string();
        return (fallback.clone(), fallback);
    };
    if is_non_empty_container
        && within_char_limit(&compact, max_chars)
        && let Ok(pretty) = serde_json::to_string_pretty(value)
    {
        return (pretty, compact);
    }
    (compact.clone(), compact)
}

/// Serializes any [`Serialize`] value into `(display, optional_distinct_compact)` avoiding fallback clones.
#[must_use]
pub(crate) fn dump_bounded_serializable_split<T: Serialize + ?Sized>(
    value: &T,
    is_non_empty_container: bool,
) -> (String, Option<String>) {
    let Ok(compact) = serde_json::to_string(value) else {
        return ("\"[deeply nested schema]\"".to_string(), None);
    };
    if is_non_empty_container
        && within_char_limit(&compact, MAX_PRETTY_PRINT_JSON_CHARS)
        && let Ok(pretty) = serde_json::to_string_pretty(value)
    {
        return (pretty, Some(compact));
    }
    (compact, None)
}

/// Serializes `value` into `(display, optional_distinct_compact)` avoiding fallback clones.
#[must_use]
pub(crate) fn dump_bounded_json_split(value: &Value) -> (String, Option<String>) {
    dump_bounded_serializable_split(value, is_non_empty_json_container(value))
}

/// Formats any non-empty [`Serialize`] container for display without cloning on fallback.
#[must_use]
pub(crate) fn format_bounded_serializable<T: Serialize + ?Sized>(
    value: &T,
    is_non_empty_container: bool,
) -> String {
    let Ok(compact) = serde_json::to_string(value) else {
        return "\"[deeply nested schema]\"".to_string();
    };
    if is_non_empty_container
        && within_char_limit(&compact, MAX_PRETTY_PRINT_JSON_CHARS)
        && let Ok(pretty) = serde_json::to_string_pretty(value)
    {
        return pretty;
    }
    compact
}

/// Formats `value` for display with the default 256 KiB pretty-print cap, avoiding fallback clones.
#[must_use]
pub(crate) fn format_bounded_json(value: &Value) -> String {
    format_bounded_json_with_limit(value, MAX_PRETTY_PRINT_JSON_CHARS)
}

/// Formats `value` for display, skipping pretty indentation beyond `max_chars` without cloning fallback text.
#[must_use]
pub(crate) fn format_bounded_json_with_limit(value: &Value, max_chars: usize) -> String {
    let Ok(compact) = serde_json::to_string(value) else {
        return "\"[deeply nested schema]\"".to_string();
    };
    if is_non_empty_json_container(value)
        && within_char_limit(&compact, max_chars)
        && let Ok(pretty) = serde_json::to_string_pretty(value)
    {
        return pretty;
    }
    compact
}

/// Serializes `value` into `(display, compact)` with the default 256 KiB pretty-print cap.
#[cfg(test)]
#[must_use]
pub(crate) fn dump_bounded_json(value: &Value) -> (String, String) {
    dump_bounded_json_with_limit(value, MAX_PRETTY_PRINT_JSON_CHARS)
}

/// Serializes `value` into `(display, compact)`, skipping pretty indentation beyond `max_chars`.
#[cfg(test)]
#[must_use]
pub(crate) fn dump_bounded_json_with_limit(value: &Value, max_chars: usize) -> (String, String) {
    dump_bounded_serializable_with_limit(value, is_non_empty_json_container(value), max_chars)
}
