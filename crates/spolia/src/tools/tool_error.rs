//! Bounded plain-text head/tail and structured JSON tool-output error probes.
//!
//! Classifies tool execution failures from native wire fields (`is_error`, `status`, `error`),
//! structured JSON exit codes (`exit_code`, `returncode`), and bounded UTF-8 head/tail regex scans.

use std::sync::LazyLock;

use regex::Regex;
use serde_json::Value;

use crate::types::MAX_PRETTY_PRINT_JSON_CHARS;
use crate::types::json_util::compile_static_regex;

/// Prefix bytes scanned for high-confidence plain-text tool error markers (`2 KiB`).
pub(crate) const ERROR_HEAD_SCAN_BYTES: usize = 2048;
/// Suffix bytes scanned for high-confidence plain-text tool error markers (`512 B`).
pub(crate) const ERROR_TAIL_SCAN_BYTES: usize = 512;

/// High-confidence plain-text tool execution error detector applied to bounded head/tail windows.
pub(crate) static TOOL_ERROR_HINT_RE: LazyLock<Regex> = LazyLock::new(|| {
    compile_static_regex(
        r"(?:Traceback \(most recent call last\):|(?m)^(?:Error|Exception|Fatal)\b|\bpanicked at\b|(?i)\bExit code:\s*[1-9]\d*\b)",
    )
});

#[inline]
fn floor_utf8_prefix(bytes: &[u8]) -> &str {
    let mut end = bytes.len();
    let min_end = end.saturating_sub(3);
    while end > min_end {
        if let Ok(s) = std::str::from_utf8(&bytes[..end]) {
            return s;
        }
        end -= 1;
    }
    std::str::from_utf8(&bytes[..end]).unwrap_or("")
}

#[inline]
fn ceil_utf8_suffix(bytes: &[u8]) -> &str {
    let mut start = 0usize;
    let max_start = bytes.len().min(3);
    while start < max_start && (bytes[start] & 0xC0) == 0x80 {
        start += 1;
    }
    std::str::from_utf8(&bytes[start..]).unwrap_or("")
}

/// Runs [`TOOL_ERROR_HINT_RE`] over bounded head (`<= 2 KiB`) and tail (`<= 512 B`) slices.
#[inline]
pub(crate) fn detect_error_in_head_tail(head: &str, tail: &str) -> bool {
    TOOL_ERROR_HINT_RE.is_match(head) || (!tail.is_empty() && TOOL_ERROR_HINT_RE.is_match(tail))
}

/// Safely trims raw head/tail byte windows to UTF-8 boundaries and runs [`detect_error_in_head_tail`].
#[inline]
pub(crate) fn detect_error_in_byte_windows(
    head_bytes: &[u8],
    tail_bytes: &[u8],
    total_bytes: usize,
) -> bool {
    let head = floor_utf8_prefix(head_bytes);
    let tail = if total_bytes > ERROR_HEAD_SCAN_BYTES && !tail_bytes.is_empty() {
        ceil_utf8_suffix(tail_bytes)
    } else {
        ""
    };
    detect_error_in_head_tail(head, tail)
}

/// Inspects a JSON object for native tool failure markers (`is_error`, `status`, `error`).
pub(crate) fn inspect_json_object_wire_error(map: &serde_json::Map<String, Value>) -> Option<bool> {
    if map.get("is_error").and_then(Value::as_bool) == Some(true) {
        return Some(true);
    }
    if map.get("status").and_then(Value::as_str).is_some_and(|s| {
        matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "failed" | "error" | "incomplete"
        )
    }) {
        return Some(true);
    }
    if let Some(err_val) = map.get("error") {
        let non_empty = match err_val {
            Value::Null | Value::Bool(false) => false,
            Value::String(s) => !s.trim().is_empty(),
            Value::Array(a) => !a.is_empty(),
            Value::Object(o) => !o.is_empty(),
            _ => true,
        };
        if non_empty {
            return Some(true);
        }
    }
    None
}

/// Checks bounded JSON object tool outputs for structured top-level error signals.
///
/// Returns `Some(true)` on explicit error indicators, `Some(false)` when `exit_code == 0` with no
/// error field, or `None` to fall back to [`detect_error_in_head_tail`].
pub(crate) fn detect_structured_json_error(text: &str) -> Option<bool> {
    if text.len() > MAX_PRETTY_PRINT_JSON_CHARS {
        return None;
    }
    let trimmed = text.trim();
    if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return None;
    }
    let Value::Object(map) = serde_json::from_str::<Value>(trimmed).ok()? else {
        return None;
    };
    if let Some(wire) = inspect_json_object_wire_error(&map) {
        return Some(wire);
    }
    if let Some(code_val) = map.get("exit_code").or_else(|| map.get("returncode")) {
        if code_val.as_i64().is_some_and(|n| n != 0) || code_val.as_u64().is_some_and(|n| n != 0) {
            return Some(true);
        }
        if code_val.as_i64() == Some(0) {
            return Some(false);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn structured_json_wire_and_window_error_probes_classify_accurately() {
        assert_eq!(
            detect_structured_json_error(r#"{"exit_code": 0, "stdout": "Error: ignored"}"#),
            Some(false)
        );
        assert_eq!(
            detect_structured_json_error(r#"{"exit_code": 1, "stderr": "boom"}"#),
            Some(true)
        );
        assert_eq!(
            detect_structured_json_error(r#"{"returncode": 2}"#),
            Some(true)
        );
        assert_eq!(
            detect_structured_json_error(r#"{"error": "permission denied"}"#),
            Some(true)
        );
        assert_eq!(
            detect_structured_json_error(r#"{"status": "FAILED"}"#),
            Some(true)
        );
        assert_eq!(
            detect_structured_json_error(r#"{"is_error": true}"#),
            Some(true)
        );
        assert_eq!(
            detect_structured_json_error(&format!(
                "{{\"k\":\"{}\"}}",
                "a".repeat(MAX_PRETTY_PRINT_JSON_CHARS)
            )),
            None
        );

        let head_cut = "Error: failed\n中文".as_bytes();
        assert!(detect_error_in_byte_windows(
            &head_cut[..head_cut.len() - 1],
            b"",
            head_cut.len()
        ));
        let tail_cut = "中文\nExit code: 9\n".as_bytes();
        assert!(detect_error_in_byte_windows(
            b"ok",
            &tail_cut[1..],
            ERROR_HEAD_SCAN_BYTES + tail_cut.len()
        ));
    }
}
