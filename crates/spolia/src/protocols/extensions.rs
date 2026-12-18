//! Protocol extension descriptors and reusable protocol helper re-exports.
//!
//! Exposes extension metadata for external native wire protocols (DeepSeek, Qwen) and shared
//! message chunk and media validation builders for custom `WireProtocol` adapters.

pub use crate::media::{
    ValidatedMediaSource, has_data_uri_prefix, is_allowed_inline_mime, is_allowed_media_mime,
    parse_inline_image_dimensions, sanitize_media_source, validate_and_measure_base64,
};
pub use crate::protocols::chat_chunks::{
    SystemMessageExtractOptions, extract_system_message_chunks, resolve_effective_model_name,
};
pub use crate::protocols::detect::{is_non_dialog_endpoint, normalize_endpoint_path};
pub use crate::tools::preextract::PreExtractedMessage;
pub use crate::types::{ChunkBody, WireRole};

/// Well-known wire protocol families recognized on [`crate::registry::protocol::ProtocolRegistry`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProtocolFamily {
    /// Anthropic Claude Messages API (`/v1/messages`).
    AnthropicMessages,
    /// Google Gemini `generateContent` API (`/v1beta/models/*:generateContent`).
    GeminiGenerateContent,
    /// DeepSeek native wire protocol extensions.
    DeepSeekNative,
    /// Qwen / DashScope native wire protocol extensions.
    QwenNative,
}

/// Static descriptor documenting the endpoint, capability, and priority conventions for an extension protocol.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProtocolExtensionDescriptor {
    /// Target protocol family.
    pub family: ProtocolFamily,
    /// Canonical protocol registry identifier.
    pub protocol_id: &'static str,
    /// Recommended registration priority relative to built-in Anthropic (`150`), Gemini (`140`), OpenAI Chat (`100`), and Responses (`90`).
    pub recommended_priority: i32,
    /// Typical endpoint path hints.
    pub endpoint_hints: &'static [&'static str],
    /// Typical capability tokens accepted by `WireProtocol::supports_capability`.
    pub capability_hints: &'static [&'static str],
}

/// Pre-wired descriptors for external native protocol adapters not bundled in [`crate::ProtocolRegistry::default_builtin`].
pub const PROTOCOL_EXTENSION_DESCRIPTORS: [ProtocolExtensionDescriptor; 2] = [
    ProtocolExtensionDescriptor {
        family: ProtocolFamily::DeepSeekNative,
        protocol_id: "deepseek_native",
        recommended_priority: 180,
        endpoint_hints: &["/chat/completions", "/beta/chat/completions"],
        capability_hints: &["chat", "deepseek_native"],
    },
    ProtocolExtensionDescriptor {
        family: ProtocolFamily::QwenNative,
        protocol_id: "qwen_native",
        recommended_priority: 170,
        endpoint_hints: &["/api/v1/services/aigc/text-generation/generation"],
        capability_hints: &["chat", "qwen_native"],
    },
];
