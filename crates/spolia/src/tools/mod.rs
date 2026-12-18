//! Read-only shell analysis, JSON repair, tool definitions, tool error classification, XML calls/responses, and causal linkage.
//!
//! Shared tool parsing, shell inspection, JSON repair, tool error classification, XML dialect extraction, and causal linkage utilities.

pub(crate) mod definitions;
pub(crate) mod json_dom_cap;
pub(crate) mod json_repair;
pub(crate) mod linkage;
pub(crate) mod linkage_emit;
pub(crate) mod preextract;
pub(crate) mod schemas;
pub(crate) mod shell;
pub(crate) mod tool_error;
#[cfg(test)]
mod whitebox_tests;
pub(crate) mod xml_cache;
pub(crate) mod xml_calls;
pub(crate) mod xml_defs;
pub(crate) mod xml_invoke;
pub(crate) mod xml_responses;
