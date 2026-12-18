//! `.tiktoken.gz` SHA-256 asset parsing and process-wide `o200k_base` singleton backing store.
//!
//! Gated behind the default `embedded-o200k` Cargo feature so downstream consumers using
//! `default-features = false` drop both `flate2` and the embedded vocabulary asset.

#[cfg(feature = "embedded-o200k")]
use std::io::Read;
#[cfg(feature = "embedded-o200k")]
use std::sync::OnceLock;

#[cfg(feature = "embedded-o200k")]
use base64::Engine as _;
#[cfg(feature = "embedded-o200k")]
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
#[cfg(feature = "embedded-o200k")]
use flate2::read::GzDecoder;
#[cfg(feature = "embedded-o200k")]
use rustc_hash::FxHashMap;
#[cfg(feature = "embedded-o200k")]
use sha2::{Digest, Sha256};

#[cfg(feature = "embedded-o200k")]
use crate::error::SpoliaError;
use crate::tokenizer::bpe::O200kTokenizer;
#[cfg(feature = "embedded-o200k")]
use crate::tokenizer::bpe::{O200K_BASE_EXPECTED_SHA256, O200kCore};
#[cfg(feature = "embedded-o200k")]
use crate::tokenizer::bpe_table::BpeRankTable;
#[cfg(feature = "embedded-o200k")]
use crate::tokenizer::token_cache::EMBEDDED_O200K_CACHE_ID;

#[cfg(feature = "embedded-o200k")]
static EMBEDDED_O200K_GZ: &[u8] = include_bytes!("../../assets/o200k_base.tiktoken.gz");

#[cfg(feature = "embedded-o200k")]
static GLOBAL_O200K_CORE: OnceLock<Result<O200kCore, String>> = OnceLock::new();

#[cfg(feature = "embedded-o200k")]
static GLOBAL_O200K_HANDLE: O200kTokenizer = O200kTokenizer::global();

/// Default maximum decompressed byte budget (`32 MiB`) enforced by [`verify_and_parse_bpe_gz`].
#[cfg(feature = "embedded-o200k")]
pub const MAX_BPE_VOCAB_DECOMPRESSED_BYTES: usize = 32 * 1024 * 1024;

/// Decompresses, SHA-256 verifies, and parses a `.tiktoken.gz` vocabulary into a BPE rank map
/// under the default [`MAX_BPE_VOCAB_DECOMPRESSED_BYTES`] (`32 MiB`) expansion cap.
///
/// # Errors
/// Returns [`SpoliaError::TokenizerAsset`] if the archive is empty, corrupt, exceeds
/// [`MAX_BPE_VOCAB_DECOMPRESSED_BYTES`], fails SHA-256 verification, or contains malformed
/// `<base64_token> <rank>` lines.
#[cfg(feature = "embedded-o200k")]
pub fn verify_and_parse_bpe_gz(
    compressed: &[u8],
    expected_sha256: &str,
) -> Result<FxHashMap<Vec<u8>, u32>, SpoliaError> {
    verify_and_parse_bpe_gz_with_limit(
        compressed,
        expected_sha256,
        MAX_BPE_VOCAB_DECOMPRESSED_BYTES,
    )
}

#[cfg(feature = "embedded-o200k")]
fn decompress_and_verify_bpe_gz_with_limit(
    compressed: &[u8],
    expected_sha256: &str,
    max_decompressed_bytes: usize,
) -> Result<Vec<u8>, SpoliaError> {
    if compressed.is_empty() {
        return Err(SpoliaError::TokenizerAsset(
            "compressed vocabulary payload is empty".to_string(),
        ));
    }

    let mut decoder = GzDecoder::new(compressed);
    let mut hasher = Sha256::new();
    let initial_cap = compressed
        .len()
        .saturating_mul(3)
        .min(max_decompressed_bytes)
        .min(8 * 1024 * 1024);
    let mut raw = Vec::with_capacity(initial_cap);
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = decoder.read(&mut buf).map_err(|err| {
            SpoliaError::TokenizerAsset(format!("gzip decompression failed: {err}"))
        })?;
        if n == 0 {
            break;
        }
        if n > max_decompressed_bytes.saturating_sub(raw.len()) {
            return Err(SpoliaError::TokenizerAsset(format!(
                "decompressed vocabulary exceeds {max_decompressed_bytes}-byte limit"
            )));
        }
        hasher.update(&buf[..n]);
        raw.extend_from_slice(&buf[..n]);
    }

    if raw.is_empty() {
        return Err(SpoliaError::TokenizerAsset(
            "decompressed vocabulary payload is empty".to_string(),
        ));
    }

    let digest = hasher.finalize();
    let actual_hex = encode_lower_hex(&digest);
    if actual_hex != expected_sha256 {
        return Err(SpoliaError::TokenizerAsset(format!(
            "SHA-256 mismatch: expected={expected_sha256}, actual={actual_hex}"
        )));
    }
    Ok(raw)
}

#[cfg(feature = "embedded-o200k")]
fn parse_verified_tiktoken_lines(
    raw: &[u8],
    mut on_token: impl FnMut(&[u8], u32),
) -> Result<usize, SpoliaError> {
    let text = std::str::from_utf8(raw).map_err(|err| {
        SpoliaError::TokenizerAsset(format!("vocabulary is not valid UTF-8: {err}"))
    })?;
    let mut scratch = Vec::with_capacity(256);
    let mut count = 0usize;
    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let (Some(token_b64), Some(rank_str), None) = (parts.next(), parts.next(), parts.next())
        else {
            return Err(SpoliaError::TokenizerAsset(
                "invalid vocabulary line format (expected '<base64_token> <rank>')".to_string(),
            ));
        };
        scratch.clear();
        BASE64_STANDARD
            .decode_vec(token_b64, &mut scratch)
            .map_err(|err| {
                SpoliaError::TokenizerAsset(format!("failed to decode base64 token: {err}"))
            })?;
        let rank: u32 = rank_str.parse().map_err(|err| {
            SpoliaError::TokenizerAsset(format!("failed to parse rank integer: {err}"))
        })?;
        on_token(&scratch, rank);
        count += 1;
    }
    if count == 0 {
        return Err(SpoliaError::TokenizerAsset(
            "vocabulary contained zero BPE rank entries".to_string(),
        ));
    }
    Ok(count)
}

/// Decompresses, SHA-256 verifies, and parses a `.tiktoken.gz` vocabulary into a BPE rank map
/// while aborting immediately if decompressed output exceeds `max_decompressed_bytes`.
///
/// # Errors
/// Returns [`SpoliaError::TokenizerAsset`] if the archive is empty, corrupt, exceeds
/// `max_decompressed_bytes`, fails SHA-256 verification, or contains malformed
/// `<base64_token> <rank>` lines.
#[cfg(feature = "embedded-o200k")]
pub fn verify_and_parse_bpe_gz_with_limit(
    compressed: &[u8],
    expected_sha256: &str,
    max_decompressed_bytes: usize,
) -> Result<FxHashMap<Vec<u8>, u32>, SpoliaError> {
    let raw = decompress_and_verify_bpe_gz_with_limit(
        compressed,
        expected_sha256,
        max_decompressed_bytes,
    )?;
    let mut ranks = FxHashMap::with_capacity_and_hasher(200_000, Default::default());
    parse_verified_tiktoken_lines(&raw, |token, rank| {
        ranks.insert(token.to_vec(), rank);
    })?;
    Ok(ranks)
}

#[cfg(feature = "embedded-o200k")]
fn encode_lower_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

#[cfg(feature = "embedded-o200k")]
pub(crate) fn load_embedded_o200k_core() -> Result<O200kCore, SpoliaError> {
    let raw = decompress_and_verify_bpe_gz_with_limit(
        EMBEDDED_O200K_GZ,
        O200K_BASE_EXPECTED_SHA256,
        MAX_BPE_VOCAB_DECOMPRESSED_BYTES,
    )?;
    let mut table = BpeRankTable::with_capacity(200_000);
    parse_verified_tiktoken_lines(&raw, |token, rank| {
        table.insert_token(token, rank);
    })?;
    drop(raw);
    table.shrink_to_fit();
    O200kCore::from_table(table, EMBEDDED_O200K_CACHE_ID)
}

#[cfg(feature = "embedded-o200k")]
pub(crate) fn ensure_global_o200k_core() -> Result<&'static O200kCore, SpoliaError> {
    GLOBAL_O200K_CORE
        .get_or_init(|| load_embedded_o200k_core().map_err(|err| err.to_string()))
        .as_ref()
        .map_err(|msg| SpoliaError::TokenizerAsset(msg.clone()))
}

#[cfg(feature = "embedded-o200k")]
pub(crate) fn global_o200k_core() -> Option<&'static O200kCore> {
    ensure_global_o200k_core().ok()
}

#[cfg(feature = "embedded-o200k")]
pub(crate) fn global_o200k_handle() -> Option<&'static O200kTokenizer> {
    global_o200k_core().map(|_| &GLOBAL_O200K_HANDLE)
}

#[cfg(not(feature = "embedded-o200k"))]
pub(crate) const fn global_o200k_handle() -> Option<&'static O200kTokenizer> {
    None
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "embedded-o200k")]
    mod embedded {
        use super::super::*;

        #[test]
        fn verify_and_parse_bpe_gz_rejects_corrupt_and_oversized_inputs() {
            use std::io::Write;

            use flate2::Compression;
            use flate2::write::GzEncoder;

            assert!(verify_and_parse_bpe_gz(b"", O200K_BASE_EXPECTED_SHA256).is_err());
            assert!(verify_and_parse_bpe_gz(b"not-gzip", O200K_BASE_EXPECTED_SHA256).is_err());

            let mut encoder = GzEncoder::new(Vec::new(), Compression::best());
            encoder
                .write_all(&vec![b'0'; 64 * 1024])
                .expect("write bomb");
            let bomb = encoder.finish().expect("finish gzip");
            assert!(bomb.len() < 1024);

            let err = verify_and_parse_bpe_gz_with_limit(&bomb, O200K_BASE_EXPECTED_SHA256, 4096)
                .expect_err("oversized gzip bomb must be rejected before full decompression");
            assert!(
                err.to_string().contains("exceeds 4096-byte limit"),
                "unexpected error: {err}"
            );
        }
    }
}
