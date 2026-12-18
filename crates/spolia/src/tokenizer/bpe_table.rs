//! Register-packed BPE rank lookup table, stack L1 piece memo cache, and `O(M log M)` byte-pair merging.
//!
//! Eliminates per-token heap pointer chases for `<= 15`-byte vocabulary tokens while pairing
//! a stack-allocated 512-slot memo cache with stack/heap BPE merge counters.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use rustc_hash::FxHashMap;

use crate::types::{read_u32_le, read_u64_le};

pub(crate) const MEMO_MIN_TEXT_BYTES: usize = 2048;
pub(crate) const FULL_MEMO_MIN_TEXT_BYTES: usize = 48 * 1024;
pub(crate) const STACK_BPE_MAX_BYTES: usize = 64;

const TINY_MEMO_SLOTS: usize = 2048;
const TINY_MEMO_MAX_BYTES: usize = 7;

const SMALL_TINY_MEMO_SLOTS: usize = 256;
const SMALL_MID_MEMO_SLOTS: usize = 64;
const SMALL_MID_MEMO_MASK: usize = SMALL_MID_MEMO_SLOTS - 1;

const MID_MEMO_SLOTS: usize = 512;
const MID_MEMO_MASK: usize = MID_MEMO_SLOTS - 1;
const MID_MEMO_MAX_BYTES: usize = 16;

const LARGE_MEMO_SLOTS: usize = 64;
const LARGE_MEMO_MASK: usize = LARGE_MEMO_SLOTS - 1;

pub(crate) const LINE_MEMO_MAX_BYTES: usize = 256;
const LINE_MEMO_SLOTS: usize = 8;
const LINE_MEMO_MASK: usize = LINE_MEMO_SLOTS - 1;

#[inline]
fn pack_len3_to_7(slice: &[u8]) -> u64 {
    let n = slice.len();
    if n == 3 {
        u64::from(slice[0])
            | (u64::from(slice[1]) << 8)
            | (u64::from(slice[2]) << 16)
            | (3u64 << 56)
    } else {
        let lo = u64::from(read_u32_le(slice, 0));
        let hi = u64::from(read_u32_le(slice, n - 4));
        lo | (hi << ((n - 4) * 8)) | ((n as u64) << 56)
    }
}

/// 8-byte-aligned key for `9..=15`-byte BPE tokens (`24 B` map entry vs `32 B` for `(u128, u32)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PackedBytes16([u64; 2]);

#[inline]
fn pack_bytes9_to_15(slice: &[u8]) -> PackedBytes16 {
    let n = slice.len();
    let lo = read_u64_le(slice, 0);
    let hi = (read_u64_le(slice, n - 8) >> ((16 - n) * 8)) | ((n as u64) << 56);
    PackedBytes16([lo, hi])
}

/// Register-packed BPE rank table eliminating per-token heap pointer chases for `<= 15`-byte tokens,
/// pairing an 8 KiB 2-byte L1 bitset with a flat heap-allocated 256 KiB 2-byte rank table.
#[derive(Debug)]
pub(crate) struct BpeRankTable {
    len1: [u32; 256],
    len2_bitset: Box<[u64; 1024]>,
    len2_ranks: Box<[u32]>,
    len3_to_7: FxHashMap<u64, u32>,
    len8: FxHashMap<u64, u32>,
    len9_to_15: FxHashMap<PackedBytes16, u32>,
    long: FxHashMap<Box<[u8]>, u32>,
}

impl BpeRankTable {
    pub(crate) fn with_capacity(vocab_hint: usize) -> Self {
        Self {
            len1: [u32::MAX; 256],
            len2_bitset: Box::new([0u64; 1024]),
            len2_ranks: vec![u32::MAX; 65_536].into_boxed_slice(),
            len3_to_7: FxHashMap::with_capacity_and_hasher(vocab_hint, Default::default()),
            len8: FxHashMap::with_capacity_and_hasher(vocab_hint / 8, Default::default()),
            len9_to_15: FxHashMap::with_capacity_and_hasher(vocab_hint / 4, Default::default()),
            long: FxHashMap::default(),
        }
    }

    pub(crate) fn insert_token(&mut self, token: &[u8], rank: u32) {
        match token.len() {
            0 => {}
            1 => self.len1[token[0] as usize] = rank,
            2 => {
                if rank != u32::MAX {
                    let idx = ((usize::from(token[0])) << 2) | (usize::from(token[1]) >> 6);
                    self.len2_bitset[idx] |= 1u64 << (token[1] & 63);
                }
                self.len2_ranks[(usize::from(token[0]) << 8) | usize::from(token[1])] = rank;
            }
            3..=7 => {
                self.len3_to_7.insert(pack_len3_to_7(token), rank);
            }
            8 => {
                self.len8.insert(read_u64_le(token, 0), rank);
            }
            9..=15 => {
                self.len9_to_15.insert(pack_bytes9_to_15(token), rank);
            }
            _ => {
                self.long.insert(token.into(), rank);
            }
        }
    }

    pub(crate) fn shrink_to_fit(&mut self) {
        self.len3_to_7.shrink_to_fit();
        self.len8.shrink_to_fit();
        self.len9_to_15.shrink_to_fit();
        self.long.shrink_to_fit();
    }

    pub(crate) fn from_map(map: FxHashMap<Vec<u8>, u32>) -> Self {
        let mut table = Self::with_capacity(map.len());
        for (token, rank) in map {
            table.insert_token(&token, rank);
        }
        table.shrink_to_fit();
        table
    }

    #[inline]
    pub(crate) fn count_len2(&self, b0: u8, b1: u8) -> u64 {
        let idx = ((usize::from(b0)) << 2) | (usize::from(b1) >> 6);
        let merged = (self.len2_bitset[idx] >> (b1 & 63)) & 1;
        2 - merged
    }

    #[inline]
    pub(crate) fn get_len2_rank(&self, b0: u8, b1: u8) -> u32 {
        self.len2_ranks[(usize::from(b0) << 8) | usize::from(b1)]
    }

    #[inline]
    pub(crate) fn contains_packed_3_to_7(&self, packed: u64) -> bool {
        self.len3_to_7.contains_key(&packed)
    }

    #[inline]
    pub(crate) fn get(&self, slice: &[u8]) -> Option<u32> {
        match slice.len() {
            0 => None,
            1 => {
                let rank = self.len1[slice[0] as usize];
                (rank != u32::MAX).then_some(rank)
            }
            2 => {
                let rank = self.get_len2_rank(slice[0], slice[1]);
                (rank != u32::MAX).then_some(rank)
            }
            3..=7 => self.len3_to_7.get(&pack_len3_to_7(slice)).copied(),
            8 => self.len8.get(&read_u64_le(slice, 0)).copied(),
            9..=15 => self.len9_to_15.get(&pack_bytes9_to_15(slice)).copied(),
            _ => self.long.get(slice).copied(),
        }
    }
}

/// 8-byte bit-packed tiny piece memo slot: bits `0..59` hold the packed `(len, bytes)` key,
/// bits `59..64` hold the token count (`1..=7`).
#[derive(Clone, Copy)]
pub(crate) struct TinyMemoSlot(u64);

impl TinyMemoSlot {
    const EMPTY: Self = Self(0);
    const KEY_MASK: u64 = (1u64 << 59) - 1;
}

const _: () = {
    assert!(std::mem::align_of::<PackedBytes16>() == 8);
    assert!(std::mem::size_of::<(PackedBytes16, u32)>() == 24);
    assert!(std::mem::size_of::<TinyMemoSlot>() == 8);
    assert!(TINY_MEMO_MAX_BYTES == 7);
    assert!(((TINY_MEMO_MAX_BYTES as u64) << 56) <= TinyMemoSlot::KEY_MASK);
    assert!((TINY_MEMO_MAX_BYTES as u64) < (1u64 << (64 - 59)));
    assert!(SMALL_TINY_MEMO_SLOTS == (1 << (64 - 56)));
    assert!(TINY_MEMO_SLOTS == (1 << (64 - 53)));
    assert!(SMALL_MID_MEMO_SLOTS.is_power_of_two());
    assert!(MID_MEMO_SLOTS.is_power_of_two());
    assert!(LARGE_MEMO_SLOTS.is_power_of_two());
    assert!(LINE_MEMO_SLOTS.is_power_of_two());
};

#[derive(Clone, Copy)]
pub(crate) struct MidMemoSlot {
    lo: u64,
    hi: u64,
    tokens: u32,
    len: u8,
}

impl MidMemoSlot {
    const EMPTY: Self = Self {
        lo: 0,
        hi: 0,
        tokens: 0,
        len: 0,
    };
}

#[derive(Clone, Copy)]
pub(crate) struct LargeMemoSlot {
    hash: u64,
    tokens: u16,
    len: u8,
    bytes: [u8; STACK_BPE_MAX_BYTES],
}

impl LargeMemoSlot {
    const EMPTY: Self = Self {
        hash: 0,
        tokens: 0,
        len: 0,
        bytes: [0; STACK_BPE_MAX_BYTES],
    };
}

#[derive(Clone, Copy)]
pub(crate) struct LineMemoSlot {
    pub(crate) hash: u64,
    pub(crate) tokens: u16,
    pub(crate) len: u16,
    pub(crate) bytes: [u8; LINE_MEMO_MAX_BYTES],
}

impl LineMemoSlot {
    const EMPTY: Self = Self {
        hash: 0,
        tokens: 0,
        len: 0,
        bytes: [0; LINE_MEMO_MAX_BYTES],
    };
}

/// Zero-overhead monomorphized interface over full (`35 KiB`) and small (`3.5 KiB`) L1 memo caches.
pub(crate) trait MemoStore {
    const HAS_LINE_MEMO: bool = false;
    fn tiny_slot_mut(&mut self, hash: u64) -> &mut TinyMemoSlot;
    fn mid_slot_mut(&mut self, hash: u64) -> &mut MidMemoSlot;
    fn large_slot_mut(&mut self, hash: u64) -> Option<&mut LargeMemoSlot>;
    fn line_slot_mut(&mut self, _hash: u64) -> Option<&mut LineMemoSlot> {
        None
    }
}

/// Compact two-tier stack L1 memo cache (`3.5 KiB`) for medium (`2..48 KiB`) inputs.
pub(crate) struct SmallPieceMemoCache {
    tiny: [TinyMemoSlot; SMALL_TINY_MEMO_SLOTS],
    mid: [MidMemoSlot; SMALL_MID_MEMO_SLOTS],
}

impl SmallPieceMemoCache {
    pub(crate) const fn new() -> Self {
        Self {
            tiny: [TinyMemoSlot::EMPTY; SMALL_TINY_MEMO_SLOTS],
            mid: [MidMemoSlot::EMPTY; SMALL_MID_MEMO_SLOTS],
        }
    }
}

impl MemoStore for SmallPieceMemoCache {
    #[inline]
    fn tiny_slot_mut(&mut self, hash: u64) -> &mut TinyMemoSlot {
        &mut self.tiny[(hash >> 56) as usize]
    }

    #[inline]
    fn mid_slot_mut(&mut self, hash: u64) -> &mut MidMemoSlot {
        &mut self.mid[((hash ^ (hash >> 32)) as usize) & SMALL_MID_MEMO_MASK]
    }

    #[inline]
    fn large_slot_mut(&mut self, _hash: u64) -> Option<&mut LargeMemoSlot> {
        None
    }
}

/// Four-tier register-packed stack L1 piece & line memo cache (`35 KiB`) for large (`>= 48 KiB`) inputs.
pub(crate) struct PieceMemoCache {
    tiny: [TinyMemoSlot; TINY_MEMO_SLOTS],
    mid: [MidMemoSlot; MID_MEMO_SLOTS],
    large: [LargeMemoSlot; LARGE_MEMO_SLOTS],
    lines: [LineMemoSlot; LINE_MEMO_SLOTS],
}

impl PieceMemoCache {
    pub(crate) const fn new() -> Self {
        Self {
            tiny: [TinyMemoSlot::EMPTY; TINY_MEMO_SLOTS],
            mid: [MidMemoSlot::EMPTY; MID_MEMO_SLOTS],
            large: [LargeMemoSlot::EMPTY; LARGE_MEMO_SLOTS],
            lines: [LineMemoSlot::EMPTY; LINE_MEMO_SLOTS],
        }
    }
}

impl MemoStore for PieceMemoCache {
    const HAS_LINE_MEMO: bool = true;

    #[inline]
    fn tiny_slot_mut(&mut self, hash: u64) -> &mut TinyMemoSlot {
        &mut self.tiny[(hash >> 53) as usize]
    }

    #[inline]
    fn mid_slot_mut(&mut self, hash: u64) -> &mut MidMemoSlot {
        &mut self.mid[((hash ^ (hash >> 32)) as usize) & MID_MEMO_MASK]
    }

    #[inline]
    fn large_slot_mut(&mut self, hash: u64) -> Option<&mut LargeMemoSlot> {
        Some(&mut self.large[(hash as usize) & LARGE_MEMO_MASK])
    }

    #[inline]
    fn line_slot_mut(&mut self, hash: u64) -> Option<&mut LineMemoSlot> {
        Some(&mut self.lines[(hash as usize) & LINE_MEMO_MASK])
    }
}

#[inline]
pub(crate) fn hash_piece_bytes(piece: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64 ^ (piece.len() as u64);
    let (chunks, rem) = piece.as_chunks::<8>();
    for c in chunks {
        let word = u64::from_le_bytes(*c);
        h = (h ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= u64::from(b) << (i * 8);
        }
        h = (h ^ tail).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    h ^ (h >> 32)
}

#[inline]
fn byte_pair_count_multi(piece: &[u8], ranks: &BpeRankTable) -> u64 {
    if piece.len() <= STACK_BPE_MAX_BYTES {
        byte_pair_count_stack(piece, ranks)
    } else {
        byte_pair_count_heap(piece, ranks)
    }
}

/// Counts tokens produced by `o200k_base` byte-pair merging over `piece`.
#[inline]
pub(crate) fn byte_pair_count(piece: &[u8], ranks: &BpeRankTable) -> u64 {
    let n = piece.len();
    if n == 0 {
        return 0;
    }
    if n == 1 {
        return 1;
    }
    if n == 2 {
        return ranks.count_len2(piece[0], piece[1]);
    }
    if ranks.get(piece).is_some() {
        return 1;
    }
    byte_pair_count_multi(piece, ranks)
}

#[inline]
fn pack_len3_to_7_word(word_le: u64, len: usize) -> u64 {
    (word_le & ((1u64 << (len * 8)) - 1)) | ((len as u64) << 56)
}

/// Counts tokens for a `3..=7`-byte piece packed directly from a single little-endian `u64` load.
#[inline]
pub(crate) fn count_packed_len3_to_7<M: MemoStore>(
    word_le: u64,
    len: usize,
    ranks: &BpeRankTable,
    memo: &mut M,
) -> u64 {
    let key = pack_len3_to_7_word(word_le, len);
    let hash = (key ^ (key >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
    let slot = memo.tiny_slot_mut(hash);
    if (slot.0 & TinyMemoSlot::KEY_MASK) == key {
        return slot.0 >> 59;
    }
    let tok = if ranks.contains_packed_3_to_7(key) {
        1
    } else {
        let bytes = word_le.to_le_bytes();
        byte_pair_count_stack(&bytes[..len], ranks)
    };
    slot.0 = key | (tok << 59);
    tok
}

/// Counts tokens for `piece` using the L1 2-byte bitset and register-packed memo cache.
#[inline]
pub(crate) fn count_single_piece_memo<M: MemoStore>(
    piece: &[u8],
    ranks: &BpeRankTable,
    memo: &mut M,
) -> u64 {
    let n = piece.len();
    if n == 0 {
        return 0;
    }
    if n == 1 {
        return 1;
    }
    if n == 2 {
        return ranks.count_len2(piece[0], piece[1]);
    }
    if n <= TINY_MEMO_MAX_BYTES {
        let key = pack_len3_to_7(piece);
        let hash = (key ^ (key >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
        let slot = memo.tiny_slot_mut(hash);
        if (slot.0 & TinyMemoSlot::KEY_MASK) == key {
            return slot.0 >> 59;
        }
        let tok = if ranks.contains_packed_3_to_7(key) {
            1
        } else {
            byte_pair_count_stack(piece, ranks)
        };
        slot.0 = key | (tok << 59);
        return tok;
    }
    if n <= MID_MEMO_MAX_BYTES {
        let lo = read_u64_le(piece, 0);
        let hi = read_u64_le(piece, n - 8);
        let h = (lo ^ hi.rotate_left(29) ^ (n as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
        let slot = memo.mid_slot_mut(h);
        if usize::from(slot.len) == n && slot.lo == lo && slot.hi == hi {
            return u64::from(slot.tokens);
        }
        let tok = if ranks.get(piece).is_some() {
            1
        } else {
            byte_pair_count_stack(piece, ranks)
        };
        slot.lo = lo;
        slot.hi = hi;
        slot.tokens = tok as u32;
        slot.len = n as u8;
        return tok;
    }
    if n <= STACK_BPE_MAX_BYTES {
        let h = hash_piece_bytes(piece);
        if let Some(slot) = memo.large_slot_mut(h) {
            if usize::from(slot.len) == n && slot.hash == h && &slot.bytes[..n] == piece {
                return u64::from(slot.tokens);
            }
            let tok = if ranks.get(piece).is_some() {
                1
            } else {
                byte_pair_count_stack(piece, ranks)
            };
            slot.hash = h;
            slot.tokens = tok as u16;
            slot.len = n as u8;
            slot.bytes[..n].copy_from_slice(piece);
            return tok;
        }
        return if ranks.get(piece).is_some() {
            1
        } else {
            byte_pair_count_stack(piece, ranks)
        };
    }
    if ranks.get(piece).is_some() {
        return 1;
    }
    byte_pair_count_heap(piece, ranks)
}

pub(crate) fn byte_pair_count_stack(piece: &[u8], ranks: &BpeRankTable) -> u64 {
    let n = piece.len();
    let mut parts = [(0u16, u32::MAX); STACK_BPE_MAX_BYTES + 1];
    let mut len = n + 1;
    for (idx, slot) in parts.iter_mut().take(len).enumerate() {
        slot.0 = idx as u16;
    }

    let rank_at = |parts: &[(u16, u32)], len: usize, idx: usize| -> u32 {
        if idx + 2 < len {
            let start = usize::from(parts[idx].0);
            let end = usize::from(parts[idx + 2].0);
            ranks.get(&piece[start..end]).unwrap_or(u32::MAX)
        } else {
            u32::MAX
        }
    };

    for idx in 0..n.saturating_sub(1) {
        parts[idx].1 = ranks.get_len2_rank(piece[idx], piece[idx + 1]);
    }

    while len > 2 {
        let mut min_rank = u32::MAX;
        let mut min_idx = 0usize;
        for (idx, &(_, rank)) in parts[..len - 2].iter().enumerate() {
            if rank < min_rank {
                min_rank = rank;
                min_idx = idx;
            }
        }
        if min_rank == u32::MAX {
            break;
        }
        parts.copy_within((min_idx + 2)..len, min_idx + 1);
        len -= 1;
        parts[min_idx].1 = rank_at(&parts, len, min_idx);
        if min_idx > 0 {
            parts[min_idx - 1].1 = rank_at(&parts, len, min_idx - 1);
        }
    }

    (len - 1) as u64
}

pub(crate) fn byte_pair_count_heap(piece: &[u8], ranks: &BpeRankTable) -> u64 {
    const NONE: u32 = u32::MAX;
    let n = piece.len();
    let mut prev: Vec<u32> = Vec::with_capacity(n);
    let mut next: Vec<u32> = Vec::with_capacity(n);
    let mut end: Vec<u32> = Vec::with_capacity(n);
    let mut pair_ver: Vec<u32> = vec![0; n];

    for idx in 0..n {
        prev.push(if idx == 0 { NONE } else { (idx - 1) as u32 });
        next.push(if idx + 1 < n { (idx + 1) as u32 } else { NONE });
        end.push((idx + 1) as u32);
    }

    let mut heap: BinaryHeap<Reverse<(u32, u32, u32)>> = BinaryHeap::with_capacity(n);
    for idx in 0..n.saturating_sub(1) {
        let rank = ranks.get_len2_rank(piece[idx], piece[idx + 1]);
        if rank != u32::MAX {
            heap.push(Reverse((rank, idx as u32, 0)));
        }
    }

    let mut remaining = n;
    while let Some(Reverse((_, left_u32, ver))) = heap.pop() {
        let left = left_u32 as usize;
        if pair_ver[left] != ver {
            continue;
        }
        let right_u32 = next[left];
        if right_u32 == NONE {
            continue;
        }
        let right = right_u32 as usize;

        remaining -= 1;
        pair_ver[right] = NONE;

        let new_next = next[right];
        next[left] = new_next;
        end[left] = end[right];
        if new_next != NONE {
            prev[new_next as usize] = left_u32;
        }

        pair_ver[left] = pair_ver[left].wrapping_add(1);
        if new_next != NONE {
            let next_end = end[new_next as usize] as usize;
            if let Some(rank) = ranks.get(&piece[left..next_end]) {
                heap.push(Reverse((rank, left_u32, pair_ver[left])));
            }
        }

        let prev_u32 = prev[left];
        if prev_u32 != NONE {
            let prev_idx = prev_u32 as usize;
            pair_ver[prev_idx] = pair_ver[prev_idx].wrapping_add(1);
            let merged_end = end[left] as usize;
            if let Some(rank) = ranks.get(&piece[prev_idx..merged_end]) {
                heap.push(Reverse((rank, prev_u32, pair_ver[prev_idx])));
            }
        }
    }

    remaining as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_len3_to_7_word_matches_slice_packer_for_all_lengths() {
        let sample = *b"calib_7x";
        let word = read_u64_le(&sample, 0);
        for len in 3..=7 {
            assert_eq!(
                pack_len3_to_7_word(word, len),
                pack_len3_to_7(&sample[..len])
            );
        }
    }

    #[test]
    fn pack_bytes9_to_15_is_injective_across_lengths_and_positions() {
        let mut seen = FxHashMap::default();
        let base = *b"0123456789abcde";
        for len in 9..=15 {
            let k = pack_bytes9_to_15(&base[..len]);
            assert!(seen.insert(k, len).is_none());
            for pos in 0..len {
                let mut mutated = base;
                mutated[pos] ^= 0x01;
                assert_ne!(pack_bytes9_to_15(&mutated[..len]), k, "len={len} pos={pos}");
            }
        }
    }
}
