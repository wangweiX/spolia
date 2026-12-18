//! Generic fence-aware text span tracker, template-driven section splitter, and built-in harness packs.
//!
//! Separates the framework-agnostic text splitting engine from declarative built-in rule packs.

mod builtin_packs;
pub(crate) mod fence_scanner;
pub(crate) mod paths;
mod rule_exec;
mod rule_exec_xml;
pub(crate) mod span_tracker;
pub(crate) mod splitter;
#[cfg(test)]
mod whitebox_tests;

pub(crate) use builtin_packs::builtin_harness_registry;
pub(crate) use splitter::SplitTextRequest;

impl crate::registry::harness::HarnessRegistry {
    /// Returns the cached compiled built-in 18-rule [`crate::registry::harness::HarnessRegistry`] localized for `locale`.
    #[must_use]
    pub fn default_builtin(locale: crate::locale::Locale) -> Self {
        builtin_packs::builtin_harness_registry(locale)
    }
}
