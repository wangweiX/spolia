//! Node- and byte-bounded JSON DOM deserialization helpers guarding against AST heap bombs.
//!
//! Enforces strict value-node budgets across slow-path custom-protocol ingress and embedded tool
//! argument / XML `<tool_call>` / `<tools>` JSON decoding without relying on thread-locals.

use std::fmt;

use serde::de::{self, Deserialize, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value};

/// Maximum UTF-8 byte length eligible for embedded tool-argument / XML JSON DOM unpacking (8 MiB).
pub(crate) const MAX_EMBEDDED_TOOL_JSON_BYTES: usize = 8 * 1024 * 1024;

/// Maximum JSON AST value nodes allowed while unpacking one embedded tool-argument or XML JSON value.
pub(crate) const MAX_EMBEDDED_TOOL_DOM_NODES: usize = 65_536;

/// Root JSON object keys read by built-in protocol detectors, `RequestConfig`, tool schemas, and extractors.
pub(crate) const KNOWN_BUILTIN_ROOT_KEYS: &[&str] = &[
    "messages",
    "input",
    "instructions",
    "system",
    "contents",
    "generateContentRequest",
    "generate_content_request",
    "systemInstruction",
    "system_instruction",
    "tools",
    "additional_tools",
    "functions",
    "mcp_servers",
    "tool_choice",
    "toolConfig",
    "tool_config",
    "parallel_tool_calls",
    "response_format",
    "output_format",
    "output_config",
    "text",
    "model",
    "stream",
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "max_output_tokens",
    "generationConfig",
    "generation_config",
    "reasoning",
    "reasoning_effort",
    "thinking",
    "cache_control",
    "prompt_cache_key",
    "prompt_cache_retention",
    "cachedContent",
    "cached_content",
    "previous_response_id",
    "conversation",
    "truncation",
    "context_management",
    "service_tier",
    "anthropic_version",
    "anthropic_beta",
    "safetySettings",
    "safety_settings",
    "include",
    "background",
    "encoding_format",
    "dimensions",
    "voice",
];

/// Returns true when `key` is consumed by any built-in protocol detector or extractor at JSON root.
#[inline]
pub(crate) fn is_known_builtin_root_key(key: &str) -> bool {
    KNOWN_BUILTIN_ROOT_KEYS.contains(&key)
}

/// Failure category returned by [`deserialize_json_str_bounded`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BoundedDomError {
    NodeLimitExceeded,
    Syntax,
}

struct BoundedValueSeed<'a> {
    remaining_nodes: &'a mut usize,
    exceeded: &'a mut bool,
}

impl<'de> DeserializeSeed<'de> for BoundedValueSeed<'_> {
    type Value = Value;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        if *self.remaining_nodes == 0 {
            *self.exceeded = true;
            return Err(de::Error::custom("DOM node limit exceeded"));
        }
        *self.remaining_nodes -= 1;
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for BoundedValueSeed<'_> {
    type Value = Value;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("any valid JSON value")
    }

    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
        Ok(Value::Bool(v))
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
        Ok(Value::Number(v.into()))
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
        Ok(Value::Number(v.into()))
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
        Ok(Number::from_f64(v).map_or(Value::Null, Value::Number))
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        Ok(Value::String(v.to_owned()))
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
        Ok(Value::String(v))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(Value::Null)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut out = Vec::new();
        while let Some(elem) = seq.next_element_seed(BoundedValueSeed {
            remaining_nodes: self.remaining_nodes,
            exceeded: self.exceeded,
        })? {
            out.push(elem);
        }
        Ok(Value::Array(out))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut out = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            let val = map.next_value_seed(BoundedValueSeed {
                remaining_nodes: self.remaining_nodes,
                exceeded: self.exceeded,
            })?;
            out.insert(key, val);
        }
        Ok(Value::Object(out))
    }
}

/// Deserializes a complete UTF-8 JSON document while enforcing a strict `max_nodes` value cap.
pub(crate) fn deserialize_json_str_bounded(
    raw: &str,
    max_nodes: usize,
) -> Result<Value, BoundedDomError> {
    let mut remaining = max_nodes;
    let mut exceeded = false;
    let mut de = serde_json::Deserializer::from_str(raw);
    let val = BoundedValueSeed {
        remaining_nodes: &mut remaining,
        exceeded: &mut exceeded,
    }
    .deserialize(&mut de)
    .map_err(|_| {
        if exceeded {
            BoundedDomError::NodeLimitExceeded
        } else {
            BoundedDomError::Syntax
        }
    })?;
    de.end().map_err(|_| BoundedDomError::Syntax)?;
    Ok(val)
}

/// Parses an embedded JSON string (tool arguments / XML parameter / single-line result) under byte and node caps.
#[must_use]
pub(crate) fn parse_embedded_json_bounded(raw: &str) -> Option<Value> {
    if raw.len() > MAX_EMBEDDED_TOOL_JSON_BYTES {
        return None;
    }
    deserialize_json_str_bounded(raw, MAX_EMBEDDED_TOOL_DOM_NODES).ok()
}

struct BoundedEmbeddedValue(Value);

impl<'de> Deserialize<'de> for BoundedEmbeddedValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut remaining = MAX_EMBEDDED_TOOL_DOM_NODES;
        let mut exceeded = false;
        BoundedValueSeed {
            remaining_nodes: &mut remaining,
            exceeded: &mut exceeded,
        }
        .deserialize(deserializer)
        .map(Self)
    }
}

fn floor_utf8_char_boundary(s: &str, max_bytes: usize) -> usize {
    if max_bytes >= s.len() {
        return s.len();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    end
}

/// Decodes one JSON value starting at UTF-8 byte offset `pos` under strict embedded byte and DOM node caps.
pub(crate) fn stream_decode_one_json_bounded(
    text: &str,
    pos: usize,
) -> Result<(Value, usize), String> {
    let slice = text
        .get(pos..)
        .ok_or_else(|| "invalid byte offset".to_string())?;
    let capped = &slice[..floor_utf8_char_boundary(slice, MAX_EMBEDDED_TOOL_JSON_BYTES)];
    let mut stream = serde_json::Deserializer::from_str(capped).into_iter::<BoundedEmbeddedValue>();
    let val = match stream.next() {
        Some(Ok(BoundedEmbeddedValue(v))) => v,
        Some(Err(err)) => return Err(err.to_string()),
        None => return Err("unexpected end of input".to_string()),
    };
    Ok((val, pos + stream.byte_offset()))
}
