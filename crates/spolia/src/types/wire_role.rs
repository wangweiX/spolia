//! Strongly typed wire-protocol message role parsed once at protocol ingestion boundaries.
//!
//! Eliminates repeated heap-allocating `.to_ascii_lowercase()` role normalization across
//! detection, pre-extraction, turn sinks, and zero-DOM streaming visitors.

use std::fmt;

use serde_json::Value;

use crate::types::OriginRole;

/// Normalized wire-protocol message role parsed once from raw JSON payloads.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub enum WireRole {
    /// Missing, null, non-scalar, or whitespace-only role field.
    #[default]
    Empty,
    /// `system` instruction role.
    System,
    /// `developer` instruction role.
    Developer,
    /// `user` turn role.
    User,
    /// `assistant` turn role.
    Assistant,
    /// `model` turn role (Gemini).
    Model,
    /// `tool` output role.
    Tool,
    /// `function` output role.
    Function,
    /// Unrecognized custom wire role normalized to lowercase ASCII once at parse time.
    Custom(Box<str>),
}

impl WireRole {
    /// Parses a raw wire role string into a [`WireRole`] without heap allocation for standard roles.
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Self::Empty;
        }
        if trimmed.eq_ignore_ascii_case("user") {
            Self::User
        } else if trimmed.eq_ignore_ascii_case("assistant") {
            Self::Assistant
        } else if trimmed.eq_ignore_ascii_case("tool") {
            Self::Tool
        } else if trimmed.eq_ignore_ascii_case("system") {
            Self::System
        } else if trimmed.eq_ignore_ascii_case("developer") {
            Self::Developer
        } else if trimmed.eq_ignore_ascii_case("model") {
            Self::Model
        } else if trimmed.eq_ignore_ascii_case("function") {
            Self::Function
        } else {
            Self::Custom(trimmed.to_ascii_lowercase().into_boxed_str())
        }
    }

    /// Parses a JSON `"role"` field value into a [`WireRole`], avoiding allocation on standard strings.
    #[must_use]
    pub(crate) fn from_json(val: Option<&Value>) -> Self {
        match val {
            None | Some(Value::Null | Value::Object(_) | Value::Array(_)) => Self::Empty,
            Some(Value::String(s)) => Self::parse(s),
            Some(Value::Bool(b)) => {
                if *b {
                    Self::Custom("true".into())
                } else {
                    Self::Empty
                }
            }
            Some(Value::Number(n)) => {
                if n.as_f64().is_some_and(|v| v == 0.0) {
                    Self::Empty
                } else {
                    Self::parse(&n.to_string())
                }
            }
        }
    }

    /// Returns the canonical lowercase role string (`""` for [`Self::Empty`]).
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Empty => "",
            Self::System => "system",
            Self::Developer => "developer",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Model => "model",
            Self::Tool => "tool",
            Self::Function => "function",
            Self::Custom(s) => s,
        }
    }

    /// Returns the canonical lowercase label for fallback chunks (`"unknown"` when [`Self::Empty`]).
    #[must_use]
    pub fn fallback_label(&self) -> &str {
        match self {
            Self::Empty => "unknown",
            _ => self.as_str(),
        }
    }

    /// Maps this wire role to its normalized [`OriginRole`], if recognized.
    #[must_use]
    pub const fn origin_role(&self) -> Option<OriginRole> {
        match self {
            Self::System => Some(OriginRole::System),
            Self::Developer => Some(OriginRole::Developer),
            Self::User => Some(OriginRole::User),
            Self::Assistant | Self::Model => Some(OriginRole::Assistant),
            Self::Tool | Self::Function => Some(OriginRole::Tool),
            Self::Empty | Self::Custom(_) => None,
        }
    }

    /// Returns true for `system` or `developer` roles.
    #[inline]
    #[must_use]
    pub const fn is_system_or_developer(&self) -> bool {
        matches!(self, Self::System | Self::Developer)
    }

    /// Returns true for `tool` or `function` roles.
    #[inline]
    #[must_use]
    pub const fn is_tool_or_function(&self) -> bool {
        matches!(self, Self::Tool | Self::Function)
    }

    /// Returns true for `assistant` or `model` roles.
    #[inline]
    #[must_use]
    pub const fn is_assistant_or_model(&self) -> bool {
        matches!(self, Self::Assistant | Self::Model)
    }

    /// Returns true for `user` or missing/empty roles.
    #[inline]
    #[must_use]
    pub const fn is_user_or_empty(&self) -> bool {
        matches!(self, Self::User | Self::Empty)
    }

    /// Returns true for roles exclusive to OpenAI Chat Completions (`system`, `developer`, `tool`, `function`).
    #[inline]
    #[must_use]
    pub const fn is_openai_chat_exclusive(&self) -> bool {
        matches!(
            self,
            Self::System | Self::Developer | Self::Tool | Self::Function
        )
    }
}

impl From<&str> for WireRole {
    fn from(raw: &str) -> Self {
        Self::parse(raw)
    }
}

impl From<String> for WireRole {
    fn from(raw: String) -> Self {
        Self::parse(&raw)
    }
}

impl fmt::Display for WireRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
