//! Deterministic linear-time `o200k_base` pre-tokenization, byte-dispatched ASCII fast paths, and L1 line memoization.
//!
//! Unifies ASCII fast-path tokenization between `split_pieces` and `count_piece_tokens_memo` while
//! pairing an exact byte-verified L1 line cache with OpenAI's `o200k_base` regex semantics.

use crate::tokenizer::bpe::O200kCore;
use crate::tokenizer::bpe_table::{
    LINE_MEMO_MAX_BYTES, MemoStore, byte_pair_count, count_packed_len3_to_7,
    count_single_piece_memo,
};
use crate::types::read_u64_le;

const CLS_NL: u8 = 0;
const CLS_SPACE: u8 = 1;
const CLS_TAB_VT_FF: u8 = 2;
const CLS_DIGIT: u8 = 3;
const CLS_LOWER: u8 = 4;
const CLS_UPPER: u8 = 5;
const CLS_PUNCT: u8 = 6;
const CLS_OTHER: u8 = 7;

const B0_CLASS: [u8; 256] = {
    let mut table = [CLS_OTHER; 256];
    let mut b = 0u16;
    while b < 0x80 {
        let byte = b as u8;
        table[b as usize] = match byte {
            b'\r' | b'\n' => CLS_NL,
            b' ' => CLS_SPACE,
            b'\t' | 0x0B | 0x0C => CLS_TAB_VT_FF,
            b'0'..=b'9' => CLS_DIGIT,
            b'a'..=b'z' => CLS_LOWER,
            b'A'..=b'Z' => CLS_UPPER,
            _ => CLS_PUNCT,
        };
        b += 1;
    }
    table
};

const LINE_MEMO_MIN_BYTES: usize = 16;
const LINE_MEMO_MISS_BACKOFF_LIMIT: u8 = 16;
const LINE_MEMO_MISS_SKIP_BYTES: usize = 2048;
const LINE_MEMO_NO_NL_SKIP_BYTES: usize = 4096;

/// O(1) 3-word hash for `LineMemoSlot` (`len >= 16`); exact full-slice byte equality is verified on every hit.
#[inline]
fn hash_line_fast(line: &[u8]) -> u64 {
    let n = line.len();
    let w0 = read_u64_le(line, 0);
    let wm = read_u64_le(line, (n >> 1) - 4);
    let w1 = read_u64_le(line, n - 8);
    let h = (w0 ^ wm.rotate_left(21) ^ w1.rotate_left(43) ^ (n as u64))
        .wrapping_mul(0x517c_c1b7_2722_0a95);
    h ^ (h >> 32)
}

#[inline]
const fn is_ascii_regex_ws(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r')
}

#[inline]
const fn match_ascii_contraction(bytes: &[u8], idx: usize) -> usize {
    if idx + 1 >= bytes.len() {
        return idx;
    }
    match bytes[idx + 1] | 0x20 {
        b's' | b't' | b'm' | b'd' => idx + 2,
        b'r' | b'v' => {
            if idx + 2 < bytes.len() && (bytes[idx + 2] | 0x20) == b'e' {
                idx + 3
            } else {
                idx
            }
        }
        b'l' => {
            if idx + 2 < bytes.len() && (bytes[idx + 2] | 0x20) == b'l' {
                idx + 3
            } else {
                idx
            }
        }
        _ => idx,
    }
}

#[inline]
const fn is_cjk_ideograph_at(bytes: &[u8], idx: usize) -> bool {
    if idx + 3 > bytes.len() {
        return false;
    }
    let b0 = bytes[idx];
    let b1 = bytes[idx + 1];
    let b2 = bytes[idx + 2];
    ((b0 == 0xE4 && b1 >= 0xB8) || (b0 >= 0xE5 && b0 <= 0xE9))
        && (b1 & 0xC0) == 0x80
        && (b2 & 0xC0) == 0x80
}

#[inline(never)]
fn match_cjk_or_mixed_word(bytes: &[u8], start: usize) -> Option<usize> {
    let mut i = start;
    let mut last_cjk_end = 0usize;
    loop {
        if bytes.get(i).is_some_and(u8::is_ascii_uppercase) {
            i += 1;
        } else if is_cjk_ideograph_at(bytes, i) {
            i += 3;
            last_cjk_end = i;
        } else {
            break;
        }
    }
    if bytes.get(i).is_some_and(u8::is_ascii_lowercase) {
        i += 1;
        loop {
            if bytes.get(i).is_some_and(u8::is_ascii_lowercase) {
                i += 1;
            } else if is_cjk_ideograph_at(bytes, i) {
                i += 3;
            } else {
                break;
            }
        }
        return bytes
            .get(i)
            .is_none_or(|&b| b < 0x80 && b != b'\'')
            .then_some(i);
    }
    bytes
        .get(i)
        .is_none_or(|&b| b < 0x80 && b != b'\'')
        .then_some(if last_cjk_end > 0 { last_cjk_end } else { i })
}

/// Deterministic `O(|ws|)` equivalent of `\s*[\r\n]+|\s+(?!\S)|\s+` when Branches 1..4 do not match.
fn match_whitespace_token(slice: &str) -> usize {
    let bytes = slice.as_bytes();
    let mut idx = 0usize;
    let mut last_nl: Option<usize> = None;
    while idx < bytes.len() {
        match bytes[idx] {
            b' ' | b'\t' | 0x0B | 0x0C => idx += 1,
            b'\r' | b'\n' => {
                last_nl = Some(idx);
                idx += 1;
            }
            _ => break,
        }
    }
    if idx == bytes.len() || bytes[idx] < 0x80 {
        if idx == 0 {
            return usize::from(!bytes.is_empty());
        }
        if let Some(nl) = last_nl {
            return nl + 1;
        }
        if idx == bytes.len() {
            return idx;
        }
        return if idx > 1 { idx - 1 } else { 1 };
    }

    let mut ws_end = slice.len();
    for (pos, ch) in slice.char_indices() {
        if !ch.is_whitespace() {
            ws_end = pos;
            break;
        }
    }
    if ws_end == 0 {
        return slice.chars().next().map_or(0, char::len_utf8);
    }

    let ws = &slice[..ws_end];
    if let Some(last_line) = ws.rfind(['\r', '\n']) {
        return last_line + 1;
    }
    if ws_end == slice.len() {
        return ws_end;
    }
    if let Some((last_char_start, _)) = ws.char_indices().next_back()
        && last_char_start > 0
    {
        return last_char_start;
    }
    ws_end
}

#[inline]
fn finish_ascii_word(
    bytes: &[u8],
    pos: usize,
    scan_from: usize,
    scan_upper: bool,
) -> Option<usize> {
    let mut i = scan_from;
    if scan_upper {
        while bytes.get(i).is_some_and(u8::is_ascii_uppercase) {
            i += 1;
        }
    }
    while bytes.get(i).is_some_and(u8::is_ascii_lowercase) {
        i += 1;
    }
    let end = match bytes.get(i) {
        None => i,
        Some(&b'\'') => match_ascii_contraction(bytes, i),
        Some(&b) if b < 0x80 => i,
        Some(_) => return None,
    };
    Some(end - pos)
}

#[inline]
fn finish_ascii_punct(bytes: &[u8], pos: usize, scan_from: usize) -> Option<usize> {
    let mut i = scan_from;
    while bytes
        .get(i)
        .is_some_and(|&b| B0_CLASS[b as usize] == CLS_PUNCT)
    {
        i += 1;
    }
    if bytes.get(i).is_some_and(|&b| b >= 0x80) {
        return None;
    }
    while matches!(bytes.get(i), Some(b'\r' | b'\n' | b'/')) {
        i += 1;
    }
    Some(i - pos)
}

/// Unified byte-dispatched ASCII fast path shared by `next_piece_len` and `count_range_fast`.
#[inline]
fn fast_ascii_piece_len(bytes: &[u8], pos: usize) -> Option<usize> {
    let b0 = *bytes.get(pos)?;
    let b1_opt = bytes.get(pos + 1).copied();
    match B0_CLASS[b0 as usize] {
        CLS_LOWER => finish_ascii_word(bytes, pos, pos + 1, false),
        CLS_UPPER => finish_ascii_word(bytes, pos, pos + 1, true),
        CLS_DIGIT => match b1_opt {
            None => Some(1),
            Some(b1) if !b1.is_ascii_digit() => (b1 < 0x80).then_some(1),
            Some(_) => match bytes.get(pos + 2).copied() {
                None => Some(2),
                Some(b2) if b2.is_ascii_digit() => Some(3),
                Some(b2) => (b2 < 0x80).then_some(2),
            },
        },
        CLS_SPACE => match b1_opt {
            None => Some(1),
            Some(b1) => match B0_CLASS[b1 as usize] {
                CLS_LOWER => finish_ascii_word(bytes, pos, pos + 2, false),
                CLS_UPPER => finish_ascii_word(bytes, pos, pos + 2, true),
                CLS_DIGIT => Some(1),
                CLS_PUNCT => finish_ascii_punct(bytes, pos, pos + 2),
                _ => None,
            },
        },
        CLS_PUNCT => match b1_opt {
            None => Some(1),
            Some(b1) => match B0_CLASS[b1 as usize] {
                CLS_LOWER => finish_ascii_word(bytes, pos, pos + 2, false),
                CLS_UPPER => finish_ascii_word(bytes, pos, pos + 2, true),
                _ => finish_ascii_punct(bytes, pos, pos + 1),
            },
        },
        CLS_NL => b1_opt
            .is_none_or(|b1| b1 < 0x80 && !is_ascii_regex_ws(b1))
            .then_some(1),
        CLS_TAB_VT_FF => b1_opt
            .is_none_or(|b1| b1 < 0x80 && !is_ascii_regex_ws(b1) && !b1.is_ascii_alphabetic())
            .then_some(1),
        _ => None,
    }
}

impl O200kCore {
    /// Splits `text` into pre-tokenized `o200k_base` pieces in linear time.
    #[must_use]
    pub(crate) fn split_pieces<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut pieces = Vec::new();
        let mut pos = 0;
        while pos < text.len() {
            let next_len = self.next_piece_len(&text[pos..]);
            let end = pos + next_len;
            pieces.push(&text[pos..end]);
            pos = end;
        }
        pieces
    }

    #[inline]
    pub(super) fn next_piece_len(&self, slice: &str) -> usize {
        let bytes = slice.as_bytes();
        if let Some(len) = fast_ascii_piece_len(bytes, 0) {
            return len;
        }
        self.next_piece_len_slow(slice)
    }

    #[cold]
    #[inline(never)]
    fn next_piece_len_slow(&self, slice: &str) -> usize {
        let bytes = slice.as_bytes();
        let Some(&b0) = bytes.first() else {
            return 0;
        };
        if matches!(b0, b'\r' | b'\n') {
            return match_whitespace_token(slice);
        }
        if matches!(b0, b' ' | b'\t' | 0x0B | 0x0C)
            && bytes.get(1).is_some_and(|&b1| is_ascii_regex_ws(b1))
        {
            return match_whitespace_token(slice);
        }
        let word_start = if b0.is_ascii_alphabetic() {
            Some(0usize)
        } else if b0 < 0x80 && bytes.get(1).is_some_and(u8::is_ascii_alphabetic) {
            Some(1usize)
        } else {
            None
        };
        if let Some(start) = word_start
            && let Some(end) = match_cjk_or_mixed_word(bytes, start)
        {
            return end;
        }
        let cjk_start = if is_cjk_ideograph_at(bytes, 0) {
            Some(0usize)
        } else if b0 < 0x80
            && !matches!(b0, b'\r' | b'\n')
            && !b0.is_ascii_alphanumeric()
            && is_cjk_ideograph_at(bytes, 1)
        {
            Some(1usize)
        } else {
            None
        };
        if let Some(start) = cjk_start
            && let Some(end) = match_cjk_or_mixed_word(bytes, start)
        {
            return end;
        }
        if let Some(mat) = self.non_ws_re.find(slice)
            && mat.end() > 0
        {
            return mat.end();
        }
        match_whitespace_token(slice)
    }

    #[inline]
    fn score_slice_fast<M: MemoStore>(
        &self,
        bytes: &[u8],
        pos: usize,
        len: usize,
        memo: &mut M,
    ) -> u64 {
        match len {
            0 => 0,
            1 => 1,
            2 => self.ranks.count_len2(bytes[pos], bytes[pos + 1]),
            3..=7 if pos + 8 <= bytes.len() => {
                count_packed_len3_to_7(read_u64_le(bytes, pos), len, &self.ranks, memo)
            }
            _ => count_single_piece_memo(&bytes[pos..pos + len], &self.ranks, memo),
        }
    }

    /// Counts `o200k_base` tokens in `piece` starting at `start` until `pos >= limit`, returning `(tokens, landed_pos)`.
    fn count_range_fast<M: MemoStore>(
        &self,
        piece: &str,
        start: usize,
        limit: usize,
        memo: &mut M,
    ) -> (u64, usize) {
        let bytes = piece.as_bytes();
        let mut total = 0u64;
        let mut pos = start;
        while pos < limit {
            let next_len = fast_ascii_piece_len(bytes, pos)
                .unwrap_or_else(|| self.next_piece_len_slow(&piece[pos..]));
            total += self.score_slice_fast(bytes, pos, next_len, memo);
            pos += next_len;
        }
        (total, pos)
    }

    pub(crate) fn count_piece_tokens(&self, piece: &str) -> u64 {
        let mut total = 0u64;
        let mut pos = 0;
        while pos < piece.len() {
            let next_len = self.next_piece_len(&piece[pos..]);
            let end = pos + next_len;
            total += byte_pair_count(&piece.as_bytes()[pos..end], &self.ranks);
            pos = end;
        }
        total
    }

    pub(crate) fn count_piece_tokens_memo<M: MemoStore>(&self, piece: &str, memo: &mut M) -> u64 {
        let bytes = piece.as_bytes();
        let len = bytes.len();
        if !M::HAS_LINE_MEMO || len < 1024 {
            return self.count_range_fast(piece, 0, len, memo).0;
        }

        let mut total = 0u64;
        let mut pos = 0usize;
        let mut skip_until = 0usize;
        let mut consecutive_misses = 0u8;
        let mut last_line_hash: Option<u64> = None;

        while pos < len {
            if let Some(lh) = last_line_hash
                && let Some(slot) = memo.line_slot_mut(lh)
            {
                let ll = usize::from(slot.len);
                if ll >= LINE_MEMO_MIN_BYTES
                    && pos + ll < len
                    && bytes[pos + ll - 1] == b'\n'
                    && slot.hash == lh
                {
                    let b_after = bytes[pos + ll];
                    if b_after > b' '
                        && b_after < 0x80
                        && b_after != b'/'
                        && bytes[pos..pos + ll] == slot.bytes[..ll]
                    {
                        total += u64::from(slot.tokens);
                        pos += ll;
                        consecutive_misses = 0;
                        continue;
                    }
                }
                last_line_hash = None;
            }
            if pos >= skip_until && pos + LINE_MEMO_MIN_BYTES < len {
                let probe_end = (pos + LINE_MEMO_MAX_BYTES).min(len - 1);
                if let Some(rel_nl) = memchr::memchr(b'\n', &bytes[pos..probe_end]) {
                    let line_len = rel_nl + 1;
                    let line_end = pos + line_len;
                    let b_after = bytes[line_end];
                    // Exact o200k_base line-boundary synchronization: `b_after` printable ASCII != '/'.
                    if line_len >= LINE_MEMO_MIN_BYTES
                        && b_after > b' '
                        && b_after < 0x80
                        && b_after != b'/'
                    {
                        let line_bytes = &bytes[pos..line_end];
                        let h = hash_line_fast(line_bytes);
                        if let Some(slot) = memo.line_slot_mut(h)
                            && usize::from(slot.len) == line_len
                            && slot.hash == h
                            && &slot.bytes[..line_len] == line_bytes
                        {
                            total += u64::from(slot.tokens);
                            pos = line_end;
                            consecutive_misses = 0;
                            last_line_hash = Some(h);
                            continue;
                        }
                        let (line_tokens, landed_pos) =
                            self.count_range_fast(piece, pos, line_end, memo);
                        total += line_tokens;
                        if landed_pos == line_end
                            && let Ok(tok_u16) = u16::try_from(line_tokens)
                            && let Some(slot) = memo.line_slot_mut(h)
                        {
                            slot.hash = h;
                            slot.tokens = tok_u16;
                            slot.len = line_len as u16;
                            slot.bytes[..line_len].copy_from_slice(line_bytes);
                            last_line_hash = Some(h);
                        }
                        pos = landed_pos;
                        consecutive_misses = consecutive_misses.saturating_add(1);
                        if consecutive_misses >= LINE_MEMO_MISS_BACKOFF_LIMIT {
                            skip_until = pos.saturating_add(LINE_MEMO_MISS_SKIP_BYTES);
                            consecutive_misses = 0;
                            last_line_hash = None;
                        }
                        continue;
                    }
                    let (seg_tokens, landed_pos) =
                        self.count_range_fast(piece, pos, line_end, memo);
                    total += seg_tokens;
                    pos = landed_pos;
                    continue;
                }
                skip_until = pos.saturating_add(LINE_MEMO_NO_NL_SKIP_BYTES);
            }

            let step_limit = if pos < skip_until {
                skip_until.min(len)
            } else {
                len
            };
            let (seg_tokens, landed_pos) = self.count_range_fast(piece, pos, step_limit, memo);
            total += seg_tokens;
            pos = landed_pos;
        }

        total
    }
}
