//! Built-in wire-protocol adapters (`AnthropicMessagesProtocol`, `GeminiGenerateContentProtocol`, `OpenAiChatProtocol`, `OpenAiResponsesProtocol`) and extension seams.
//!
//! Assembles the default `ProtocolRegistry` and re-exports reusable building blocks for external protocol adapters.

use std::sync::Arc;

use crate::registry::protocol::ProtocolRegistry;

mod anthropic_blocks;
mod anthropic_media;
mod anthropic_media_extract;
pub(crate) mod anthropic_messages;
mod anthropic_msg_preextract;
pub(crate) mod chat_chunks;
pub(crate) mod chat_chunks_user;
pub(crate) mod detect;
pub mod extensions;
pub(crate) mod gemini_generate_content;
mod gemini_media;
mod gemini_parts;
mod gemini_turn_preextract;
pub(crate) mod openai_chat;
pub(crate) mod openai_responses;
pub(crate) mod request_config;
pub(crate) mod responses_emitters;
pub(crate) mod responses_hosted;
pub(crate) mod responses_items;
mod responses_preextract;
mod responses_preextract_item;
pub(crate) mod stream_media;
mod stream_media_anthropic;
mod stream_media_anthropic_blocks;
mod stream_media_gemini;
mod stream_media_responses;
mod turn_sink;

pub use anthropic_messages::AnthropicMessagesProtocol;
pub use detect::{
    detect_anthropic_messages, detect_gemini_generate_content, detect_openai_chat,
    detect_openai_responses, is_non_dialog_endpoint, normalize_endpoint_path,
};
pub use extensions::{PROTOCOL_EXTENSION_DESCRIPTORS, ProtocolExtensionDescriptor, ProtocolFamily};
pub use gemini_generate_content::GeminiGenerateContentProtocol;
pub use openai_chat::OpenAiChatProtocol;
pub use openai_responses::OpenAiResponsesProtocol;
pub use responses_items::resolve_responses_held_history_ref;

impl ProtocolRegistry {
    /// Builds the default registry pre-loaded with [`AnthropicMessagesProtocol`], [`GeminiGenerateContentProtocol`], [`OpenAiChatProtocol`], and [`OpenAiResponsesProtocol`].
    #[must_use]
    pub fn default_builtin() -> Self {
        let mut reg = Self::new()
            .with_protocol(Arc::new(AnthropicMessagesProtocol))
            .with_protocol(Arc::new(GeminiGenerateContentProtocol))
            .with_protocol(Arc::new(OpenAiChatProtocol))
            .with_protocol(Arc::new(OpenAiResponsesProtocol));
        reg.mark_builtin_only();
        reg
    }
}
