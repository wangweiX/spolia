//! Direct-byte RFC 8259 JSON ingress, deferred parallel media/BPE resolution, and text fingerprinting.
//!
//! Isolates high-throughput byte-level JSON parsing, span deferral, precomputed BPE/SHA-256 caching,
//! and raw media inspection above `protocols` and strictly below `pipeline`.

pub(crate) mod fast_json;
mod fast_json_bpe;
mod fast_json_bpe_par;
mod fast_json_bpe_stitch;
pub(crate) mod fast_json_decode;
mod fast_json_media;
mod fast_json_media_targets;
mod fast_json_spans;
pub(crate) mod fast_json_swar;
mod fast_json_targets;
mod fast_json_unescaped_par;
pub(crate) mod precomputed;
pub(crate) mod text_fingerprint;
