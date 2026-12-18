//! Borrowed/owned JSON value and object slots enabling single-path zero-copy extraction.
//!
//! Eliminates duplicate `Borrowed` vs `Owned` tree walks across multimodal extractors and
//! wire-protocol pre-extractors while preserving O(1) string moves on owned DOM payloads.

use serde_json::Value;

use crate::media::elide_dom::{
    DeferPreview, MediaFieldLoc, PreviewMode, materialize_deferred_preview,
};
use crate::types::JsonObject;

/// Unified borrowed or owned JSON [`Value`] slot.
pub(crate) enum ValueSlot<'a> {
    Borrowed(&'a Value),
    Owned(&'a mut Value),
}

impl<'a> ValueSlot<'a> {
    #[inline]
    pub(crate) fn as_value(&self) -> &Value {
        match self {
            Self::Borrowed(v) => v,
            Self::Owned(v) => v,
        }
    }

    #[inline]
    pub(crate) fn as_object(&self) -> Option<&JsonObject> {
        self.as_value().as_object()
    }

    #[inline]
    pub(crate) const fn preview_mode(&self) -> PreviewMode {
        match self {
            Self::Borrowed(_) => PreviewMode::Allocate,
            Self::Owned(_) => PreviewMode::DeferTake,
        }
    }

    #[inline]
    pub(crate) fn into_object(self) -> Result<ObjectSlot<'a>, Self> {
        match self {
            Self::Borrowed(Value::Object(obj)) => Ok(ObjectSlot::Borrowed(obj)),
            Self::Owned(Value::Object(obj)) => Ok(ObjectSlot::Owned(obj)),
            other => Err(other),
        }
    }

    #[inline]
    pub(crate) fn into_array_items(self) -> Option<Vec<ValueSlot<'a>>> {
        match self {
            Self::Borrowed(Value::Array(arr)) => Some(arr.iter().map(Self::Borrowed).collect()),
            Self::Owned(Value::Array(arr)) => Some(arr.iter_mut().map(Self::Owned).collect()),
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn get_field_slot_mut(&mut self, key: &str) -> Option<ValueSlot<'_>> {
        match self {
            Self::Borrowed(v) => v.as_object()?.get(key).map(ValueSlot::Borrowed),
            Self::Owned(v) => v.as_object_mut()?.get_mut(key).map(ValueSlot::Owned),
        }
    }

    pub(crate) fn materialize_string_preview(
        self,
        preview_url: Option<String>,
        defer: Option<DeferPreview>,
        mime: Option<&str>,
    ) -> Option<String> {
        if preview_url.is_some() {
            return preview_url;
        }
        if let (Self::Owned(Value::String(s)), Some(kind)) = (self, defer) {
            return materialize_deferred_preview(Some(s), kind, mime);
        }
        None
    }
}

/// Unified borrowed or owned JSON object slot.
pub(crate) enum ObjectSlot<'a> {
    Borrowed(&'a JsonObject),
    Owned(&'a mut JsonObject),
}

impl<'a> ObjectSlot<'a> {
    #[inline]
    pub(crate) fn as_ref(&self) -> &JsonObject {
        match self {
            Self::Borrowed(o) => o,
            Self::Owned(o) => o,
        }
    }

    #[inline]
    pub(crate) const fn preview_mode(&self) -> PreviewMode {
        match self {
            Self::Borrowed(_) => PreviewMode::Allocate,
            Self::Owned(_) => PreviewMode::DeferTake,
        }
    }

    #[inline]
    pub(crate) fn get_field_slot_mut(&mut self, key: &str) -> Option<ValueSlot<'_>> {
        match self {
            Self::Borrowed(o) => o.get(key).map(ValueSlot::Borrowed),
            Self::Owned(o) => o.get_mut(key).map(ValueSlot::Owned),
        }
    }

    #[inline]
    pub(crate) fn get_camel_or_snake_field_slot_mut(
        &mut self,
        camel: &str,
        snake: &str,
    ) -> Option<ValueSlot<'_>> {
        let key = if self.as_ref().contains_key(camel) {
            camel
        } else {
            snake
        };
        self.get_field_slot_mut(key)
    }

    #[inline]
    pub(crate) fn get_slot(self, key: &str) -> Option<ValueSlot<'a>> {
        match self {
            Self::Borrowed(o) => o.get(key).map(ValueSlot::Borrowed),
            Self::Owned(o) => o.get_mut(key).map(ValueSlot::Owned),
        }
    }

    #[inline]
    pub(crate) fn get_camel_or_snake_object_slot(
        self,
        camel: &str,
        snake: &str,
    ) -> Option<ObjectSlot<'a>> {
        let key = if self.as_ref().contains_key(camel) {
            camel
        } else {
            snake
        };
        match self {
            Self::Borrowed(o) => o.get(key)?.as_object().map(ObjectSlot::Borrowed),
            Self::Owned(o) => o.get_mut(key)?.as_object_mut().map(ObjectSlot::Owned),
        }
    }

    #[inline]
    pub(crate) fn get_array_slots(self, key: &str) -> Vec<ValueSlot<'a>> {
        self.get_slot(key)
            .and_then(ValueSlot::into_array_items)
            .unwrap_or_default()
    }

    #[inline]
    pub(crate) fn get_nested_slot(self, parent: &str, child: &str) -> Option<ValueSlot<'a>> {
        match self {
            Self::Borrowed(o) => o
                .get(parent)?
                .as_object()?
                .get(child)
                .map(ValueSlot::Borrowed),
            Self::Owned(o) => o
                .get_mut(parent)?
                .as_object_mut()?
                .get_mut(child)
                .map(ValueSlot::Owned),
        }
    }

    pub(crate) fn take_nested_str(&mut self, parent: &str, key: &str) -> Option<String> {
        match self {
            Self::Borrowed(o) => o
                .get(parent)?
                .as_object()?
                .get(key)?
                .as_str()
                .map(str::to_string),
            Self::Owned(o) => match o.get_mut(parent)?.as_object_mut()?.get_mut(key)? {
                Value::String(s) => Some(std::mem::take(s)),
                _ => None,
            },
        }
    }

    pub(crate) fn take_non_empty_str(&mut self, keys: &[&str]) -> Option<String> {
        let matched_key = keys.iter().copied().find(|&k| {
            self.as_ref()
                .get(k)
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty())
        })?;
        match self {
            Self::Borrowed(o) => o.get(matched_key)?.as_str().map(str::to_string),
            Self::Owned(o) => match o.get_mut(matched_key)? {
                Value::String(s) => Some(std::mem::take(s)),
                _ => None,
            },
        }
    }

    pub(crate) fn materialize_preview(
        self,
        preview_url: Option<String>,
        deferred: Option<(MediaFieldLoc, DeferPreview)>,
        mime: Option<&str>,
    ) -> Option<String> {
        if preview_url.is_some() {
            return preview_url;
        }
        if let (Self::Owned(obj_mut), Some((loc, kind))) = (self, deferred) {
            return materialize_deferred_preview(loc.get_mut_string(obj_mut), kind, mime);
        }
        None
    }
}
