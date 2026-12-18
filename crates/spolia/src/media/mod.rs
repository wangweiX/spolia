//! Zero-copy multimodal source validation, header-only image dimensions, modality weights, and binary decoding.
//!
//! Unified entry point for inline image, audio, video, and document attachment handling.

pub(crate) mod binary;
mod dimensions;
pub(crate) mod elide_dom;
pub(crate) mod part_resolvers;
pub(crate) mod part_resolvers_av;
pub(crate) mod slot;
pub(crate) mod source;
pub(crate) mod stream_objects;
pub(crate) mod stream_parts;
pub(crate) mod stream_scalars;
pub(crate) mod weights;
pub(crate) mod weights_parts;

pub use crate::types::ValidatedMediaSource;
pub use dimensions::parse_inline_image_dimensions;
pub use source::{
    has_data_uri_prefix, is_allowed_inline_mime, is_allowed_media_mime, sanitize_media_source,
    validate_and_measure_base64,
};
