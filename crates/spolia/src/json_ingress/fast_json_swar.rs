//! Low-level SWAR UTF-8/control-byte validators and RFC 8259 escape boundary primitives.
//!
//! Forms an acyclic leaf layer inside `json_ingress` shared by tiled decoding, parallel escaped
//! stitching, single-pass unescaped sharding, raw media inspection, and the top-level JSON parser.

use super::precomputed::DEFERRED_TEXT_MIN_BYTES;
use crate::types::read_u64_le;

/// L2-resident tile size for fused single-DRAM-pass validation and unescaping.
pub(super) const L2_RAW_TILE_BYTES: usize = 64 * 1024;
const _: () = assert!(L2_RAW_TILE_BYTES == DEFERRED_TEXT_MIN_BYTES);

const SWAR_LO20: u64 = 0x2020_2020_2020_2020;
const SWAR_HI80: u64 = 0x8080_8080_8080_8080;
const SWAR_B6_40: u64 = 0x4040_4040_4040_4040;

#[inline]
const fn word_has_ctrl(w: u64) -> u64 {
    w.wrapping_sub(SWAR_LO20) & !w & SWAR_HI80
}

#[inline]
const fn word_cont_bytes(w: u64) -> usize {
    (((w & SWAR_HI80) >> 7) & ((!w & SWAR_B6_40) >> 6)).count_ones() as usize
}

/// Failure mode returned by the direct-byte RFC 8259 JSON parser and deferred span decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FastJsonError {
    Syntax,
    InvalidUtf8,
    ControlChar,
    InvalidEscape,
    DepthExceeded,
    NodeLimitExceeded,
}

pub(crate) type FastResult<T> = Result<T, FastJsonError>;

/// Policy controlling whether [`validate_unescaped_l2_tiles`] rejects raw backslashes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BackslashPolicy {
    Allow,
    Reject,
}

/// 32-byte unrolled SWAR check testing whether `bytes` contains any unescaped control byte (`0x00..=0x1F`).
#[inline]
pub(crate) fn has_ctrl_byte(bytes: &[u8]) -> bool {
    let (chunks32, rem32) = bytes.as_chunks::<32>();
    if chunks32.iter().any(|c| {
        (word_has_ctrl(read_u64_le(c, 0))
            | word_has_ctrl(read_u64_le(c, 8))
            | word_has_ctrl(read_u64_le(c, 16))
            | word_has_ctrl(read_u64_le(c, 24)))
            != 0
    }) {
        return true;
    }
    let (chunks8, rem8) = rem32.as_chunks::<8>();
    chunks8
        .iter()
        .any(|c| word_has_ctrl(u64::from_le_bytes(*c)) != 0)
        || rem8.iter().any(|&b| b < 0x20)
}

/// 32-byte unrolled SWAR predicate returning `true` iff every byte in `bytes` lies in `0x20..=0x7F`.
#[inline]
pub(crate) fn is_pure_ascii_no_ctrl(bytes: &[u8]) -> bool {
    let (chunks32, rem32) = bytes.as_chunks::<32>();
    for c in chunks32 {
        let ws = [0, 8, 16, 24].map(|o| read_u64_le(c, o));
        if ((ws[0] | ws[1] | ws[2] | ws[3]) & SWAR_HI80) != 0 {
            return false;
        }
        if (ws
            .into_iter()
            .fold(0u64, |acc, w| acc | w.wrapping_sub(SWAR_LO20))
            & SWAR_HI80)
            != 0
        {
            return false;
        }
    }
    let (chunks8, rem8) = rem32.as_chunks::<8>();
    for c in chunks8 {
        let w = u64::from_le_bytes(*c);
        if (w & SWAR_HI80) != 0 || (w.wrapping_sub(SWAR_LO20) & SWAR_HI80) != 0 {
            return false;
        }
    }
    rem8.iter().all(|&b| (0x20..0x80).contains(&b))
}

/// Fused 32-byte unrolled SWAR control-byte rejection (`0x00..=0x1F`) and UTF-8 scalar counter
/// with a zero-popcount fast path for pure-ASCII 32-byte blocks.
#[inline]
pub(crate) fn check_no_ctrl_and_count_utf8_chars(bytes: &[u8]) -> FastResult<usize> {
    let mut cont = 0usize;
    let (chunks32, rem32) = bytes.as_chunks::<32>();
    for c in chunks32 {
        let ws = [0, 8, 16, 24].map(|o| read_u64_le(c, o));
        if ((ws[0] | ws[1] | ws[2] | ws[3]) & SWAR_HI80) == 0 {
            // Pure-ASCII precondition: all high bits are 0, so borrow sets bit 7 iff byte < 0x20.
            if (ws
                .into_iter()
                .fold(0u64, |a, w| a | w.wrapping_sub(SWAR_LO20))
                & SWAR_HI80)
                != 0
            {
                return Err(FastJsonError::ControlChar);
            }
        } else {
            if ws.into_iter().fold(0u64, |a, w| a | word_has_ctrl(w)) != 0 {
                return Err(FastJsonError::ControlChar);
            }
            cont += ws.into_iter().map(word_cont_bytes).sum::<usize>();
        }
    }
    let (chunks8, rem8) = rem32.as_chunks::<8>();
    for c in chunks8 {
        let w = u64::from_le_bytes(*c);
        if word_has_ctrl(w) != 0 {
            return Err(FastJsonError::ControlChar);
        }
        if (w & SWAR_HI80) != 0 {
            cont += word_cont_bytes(w);
        }
    }
    for &b in rem8 {
        if b < 0x20 {
            return Err(FastJsonError::ControlChar);
        }
        cont += usize::from((b & 0xC0) == 0x80);
    }
    Ok(bytes.len() - cont)
}

/// Validates UTF-8 and rejects `< 0x20` control bytes in `64 KiB` L2-resident tiles (1 DRAM pass).
///
/// Under [`BackslashPolicy::Reject`], returns `Ok(None)` as soon as any `b'\\'` is encountered.
pub(crate) fn validate_unescaped_l2_tiles(
    bytes: &[u8],
    backslash: BackslashPolicy,
) -> FastResult<Option<usize>> {
    let mut pos = 0usize;
    let mut total_chars = 0usize;
    while pos < bytes.len() {
        let mut end = (pos + L2_RAW_TILE_BYTES).min(bytes.len());
        if end < bytes.len() {
            let mut steps = 0usize;
            while steps < 3 && end > pos + 1 && (bytes[end] & 0xC0) == 0x80 {
                end -= 1;
                steps += 1;
            }
        }
        let tile = &bytes[pos..end];
        if backslash == BackslashPolicy::Reject && memchr::memchr(b'\\', tile).is_some() {
            return Ok(None);
        }
        total_chars += check_no_ctrl_and_count_utf8_chars(tile)?;
        std::str::from_utf8(tile).map_err(|_| FastJsonError::InvalidUtf8)?;
        pos = end;
    }
    Ok(Some(total_chars))
}

#[inline]
pub(super) fn raw_has_no_escapes(raw: &[u8]) -> bool {
    let head_len = raw.len().min(L2_RAW_TILE_BYTES);
    memchr::memchr(b'\\', &raw[..head_len]).is_none()
        && (head_len == raw.len() || memchr::memchr(b'\\', &raw[head_len..]).is_none())
}

#[inline]
fn parse_hex4(bytes: &[u8], start: usize) -> Option<u16> {
    let mut val = 0u16;
    for &b in bytes.get(start..start + 4)? {
        let d = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => return None,
        };
        val = (val << 4) | u16::from(d);
    }
    Some(val)
}

#[inline]
pub(crate) fn decode_escape_at(bytes: &[u8], esc_pos: usize) -> FastResult<(char, usize)> {
    let &esc = bytes.get(esc_pos).ok_or(FastJsonError::InvalidEscape)?;
    match esc {
        b'"' => Ok(('"', esc_pos + 1)),
        b'\\' => Ok(('\\', esc_pos + 1)),
        b'/' => Ok(('/', esc_pos + 1)),
        b'b' => Ok(('\x08', esc_pos + 1)),
        b'f' => Ok(('\x0C', esc_pos + 1)),
        b'n' => Ok(('\n', esc_pos + 1)),
        b'r' => Ok(('\r', esc_pos + 1)),
        b't' => Ok(('\t', esc_pos + 1)),
        b'u' => {
            let code = parse_hex4(bytes, esc_pos + 1).ok_or(FastJsonError::InvalidEscape)?;
            if (0xDC00..=0xDFFF).contains(&code) {
                return Err(FastJsonError::InvalidEscape);
            }
            if !(0xD800..=0xDBFF).contains(&code) {
                let ch = char::from_u32(u32::from(code)).ok_or(FastJsonError::InvalidEscape)?;
                return Ok((ch, esc_pos + 5));
            }
            if bytes.get(esc_pos + 5..esc_pos + 7) != Some(b"\\u") {
                return Err(FastJsonError::InvalidEscape);
            }
            let lo = parse_hex4(bytes, esc_pos + 7).ok_or(FastJsonError::InvalidEscape)?;
            if !(0xDC00..=0xDFFF).contains(&lo) {
                return Err(FastJsonError::InvalidEscape);
            }
            let scalar = 0x1_0000 + ((u32::from(code - 0xD800) << 10) | u32::from(lo - 0xDC00));
            let ch = char::from_u32(scalar).ok_or(FastJsonError::InvalidEscape)?;
            Ok((ch, esc_pos + 11))
        }
        _ => Err(FastJsonError::InvalidEscape),
    }
}

/// Validates UTF-8, RFC 8259 control bytes, and escape sequences without allocating output memory.
pub(crate) fn validate_only_bytes(raw: &[u8]) -> FastResult<()> {
    if has_ctrl_byte(raw) {
        return Err(FastJsonError::ControlChar);
    }
    if std::str::from_utf8(raw).is_err() {
        return Err(FastJsonError::InvalidUtf8);
    }
    let mut pos = 0usize;
    while let Some(rel) = memchr::memchr(b'\\', &raw[pos..]) {
        let bs = pos + rel;
        let (_, next_pos) = decode_escape_at(raw, bs + 1)?;
        pos = next_pos;
    }
    Ok(())
}

/// Validates UTF-8, RFC 8259 control bytes, and escape sequences while counting decoded scalars
/// in O(1) memory without allocating the decoded string.
pub(crate) fn count_chars_and_validate_only(raw: &[u8]) -> FastResult<usize> {
    if raw_has_no_escapes(raw) {
        return validate_unescaped_l2_tiles(raw, BackslashPolicy::Allow)?
            .ok_or(FastJsonError::Syntax);
    }
    let mut chars = check_no_ctrl_and_count_utf8_chars(raw)?;
    if std::str::from_utf8(raw).is_err() {
        return Err(FastJsonError::InvalidUtf8);
    }
    let mut pos = 0usize;
    while let Some(rel) = memchr::memchr(b'\\', &raw[pos..]) {
        let bs = pos + rel;
        let (_, next_pos) = decode_escape_at(raw, bs + 1)?;
        chars -= (next_pos - bs) - 1;
        pos = next_pos;
    }
    Ok(chars)
}

#[inline]
fn has_odd_preceding_backslashes(raw: &[u8], pos: usize, idx: usize) -> bool {
    let mut bs = 0usize;
    while idx > pos + bs && raw[idx - 1 - bs] == b'\\' {
        bs += 1;
    }
    bs % 2 == 1
}

/// Snaps `target` forward past at most 3 UTF-8 continuation bytes `(b & 0xC0) == 0x80` in O(1).
#[inline]
pub(crate) fn snap_utf8_char_boundary(raw: &[u8], target: usize) -> usize {
    let mut p = target.min(raw.len());
    let mut steps = 0usize;
    while p < raw.len() && steps < 3 && (raw[p] & 0xC0) == 0x80 {
        p += 1;
        steps += 1;
    }
    p
}

/// Snaps `target` forward to the nearest exact escaped-JSON character boundary (`>= target`)
/// given certified boundary `pos` (`< target`), preserving UTF-16 surrogate pairs and UTF-8.
pub(crate) fn find_next_escaped_char_boundary(raw: &[u8], pos: usize, target: usize) -> usize {
    if target >= raw.len() {
        return raw.len();
    }
    let mut p = target;
    if has_odd_preceding_backslashes(raw, pos, p) {
        p = raw.len().min(p + if raw[p] == b'u' { 5 } else { 1 });
    } else {
        let lo = pos.max(p.saturating_sub(5));
        let hi = p.saturating_sub(2);
        for s in lo..=hi {
            if raw[s] == b'\\'
                && raw.get(s + 1) == Some(&b'u')
                && !has_odd_preceding_backslashes(raw, pos, s)
            {
                p = raw.len().min(s + 6);
                break;
            }
        }
    }
    if raw.get(p..p + 2) == Some(b"\\u")
        && let Some(code) = parse_hex4(raw, p + 2)
        && (0xDC00..=0xDFFF).contains(&code)
    {
        p = raw.len().min(p + 6);
    }
    while p < raw.len() && (raw[p] & 0xC0) == 0x80 {
        p += 1;
    }
    p
}

/// Returns `true` iff `raw` (an unquoted JSON string body) is syntactically valid and decodes to
/// whitespace-only text (`decoded.trim().is_empty()`), returning `false` in O(1) on normal text.
pub(crate) fn raw_is_all_json_whitespace(raw: &[u8]) -> bool {
    if raw
        .first()
        .is_some_and(|&b| (0x21..0x80).contains(&b) && b != b'\\')
    {
        return false;
    }
    let mut pos = 0usize;
    while pos < raw.len() {
        let b = raw[pos];
        if b == b' ' {
            pos += 1;
            continue;
        }
        if b < 0x20 {
            return false;
        }
        if b == b'\\' {
            let Ok((ch, next_pos)) = decode_escape_at(raw, pos + 1) else {
                return false;
            };
            if !ch.is_whitespace() {
                return false;
            }
            pos = next_pos;
            continue;
        }
        if b < 0x80 {
            return false;
        }
        let seg_end = raw[pos..]
            .iter()
            .position(|&x| x < 0x80)
            .map_or(raw.len(), |rel| pos + rel);
        let Ok(seg) = std::str::from_utf8(&raw[pos..seg_end]) else {
            return false;
        };
        if !seg.trim().is_empty() {
            return false;
        }
        pos = seg_end;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swar_ctrl_and_pure_ascii_predicates_match_scalar_across_all_256_bytes() {
        for b in 0u8..=255 {
            let expected_ctrl = b < 0x20;
            let expected_ascii = (0x20..0x80).contains(&b);
            for lane in 0..8 {
                let mut arr = [b'a'; 8];
                arr[lane] = b;
                assert_eq!(
                    has_ctrl_byte(&arr),
                    expected_ctrl,
                    "SWAR ctrl mismatch for byte 0x{b:02X} at lane {lane}"
                );
                assert_eq!(
                    is_pure_ascii_no_ctrl(&arr),
                    expected_ascii,
                    "SWAR pure-ASCII mismatch for byte 0x{b:02X} at lane {lane}"
                );
            }
            let mut block32 = [b'z'; 33];
            block32[17] = b;
            assert_eq!(is_pure_ascii_no_ctrl(&block32), expected_ascii);
        }
        assert!(!has_ctrl_byte("上下文校准与前缀缓存归因检查".as_bytes()));
        assert!(!is_pure_ascii_no_ctrl("中文".as_bytes()));
        assert!(is_pure_ascii_no_ctrl(
            b"Hello 0123456789 ~!@#$%^&*()_+-={}[]"
        ));
    }

    #[test]
    fn raw_is_all_json_whitespace_detects_ascii_unicode_and_escaped_ws() {
        assert!(raw_is_all_json_whitespace(b""));
        assert!(raw_is_all_json_whitespace(b"   \\t\\n\\r\\u3000 "));
        assert!(raw_is_all_json_whitespace(
            "  \u{3000}\u{2003}  ".as_bytes()
        ));
        assert!(!raw_is_all_json_whitespace(b"hello"));
        assert!(!raw_is_all_json_whitespace(b"   \\n\\tx"));
        assert!(!raw_is_all_json_whitespace(b"   \\u0041"));
        assert!(!raw_is_all_json_whitespace(&[b' ', 0xFF, 0xFE]));
        assert!(!raw_is_all_json_whitespace(b"  \n  "));
    }
}
