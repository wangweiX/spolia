//! Single-slot strict Base64 decoder for on-demand inline media binary extraction.
//!
//! Tolerates missing trailing padding while rejecting interior `=`, invalid lengths, and non-Base64 bytes.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;

/// Decodes a Base64 slice starting at `offset` inside `carrier`, tolerating missing trailing `=`.
///
/// Rejects empty strings, interior `=` characters, `pad_len > 2`, `core.len() % 4 == 1`, and
/// non-ASCII/non-Base64 bytes.
#[must_use]
pub fn decode_inline_base64_slice(carrier: &str, offset: usize) -> Option<Vec<u8>> {
    let raw_slice = carrier.get(offset..)?;
    let mut compact = Vec::with_capacity(raw_slice.len());
    for &byte in raw_slice.as_bytes() {
        if !matches!(byte, b' ' | b'\t' | b'\r' | b'\n') {
            compact.push(byte);
        }
    }
    if compact.is_empty() {
        return None;
    }

    let mut core_len = compact.len();
    while core_len > 0 && compact[core_len - 1] == b'=' {
        core_len -= 1;
    }
    let pad_len = compact.len() - core_len;
    if core_len == 0
        || compact[..core_len].contains(&b'=')
        || pad_len > 2
        || core_len % 4 == 1
        || (pad_len > 0 && compact.len() % 4 != 0)
    {
        return None;
    }

    if pad_len == 0 {
        let rem = core_len % 4;
        if rem == 2 || rem == 3 {
            compact.resize(core_len + (4 - rem), b'=');
        }
    }

    BASE64_STANDARD.decode(&compact).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_unpadded_and_rejects_corrupted_base64() {
        let raw = b"unpadded-png-sample-bytes!";
        let unpadded = BASE64_STANDARD
            .encode(raw)
            .trim_end_matches('=')
            .to_string();
        assert_eq!(
            decode_inline_base64_slice(&unpadded, 0).as_deref(),
            Some(raw.as_slice())
        );
        assert_eq!(decode_inline_base64_slice("ABCDE", 0), None);
        assert_eq!(decode_inline_base64_slice("AB=D", 0), None);
        assert_eq!(decode_inline_base64_slice("", 0), None);
    }
}
