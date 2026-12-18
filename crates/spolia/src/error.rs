//! Library error types for `spolia`.
//!
//! Returned by fallible offline tokenizer verification, rule compilation, and builder APIs.

use thiserror::Error;

/// Unified error type returned by fallible `spolia` operations.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum SpoliaError {
    /// Offline BPE tokenizer asset is missing, corrupted, malformed, or failed SHA-256 verification.
    #[error("offline tokenizer asset error: {0}")]
    TokenizerAsset(String),

    /// Declarative harness rule pack JSON failed deserialization or serialization.
    #[error("invalid harness pack JSON: {0}")]
    InvalidHarnessJson(#[from] serde_json::Error),

    /// A regular expression pattern inside a harness rule failed linear-time compilation.
    #[error("invalid regex in harness rule '{rule_name}' (pattern `{pattern}`): {source}")]
    InvalidHarnessRegex {
        /// Name of the harness rule containing the invalid pattern.
        rule_name: String,
        /// Raw regex pattern string.
        pattern: String,
        /// Underlying regex compilation error.
        #[source]
        source: regex::Error,
    },

    /// Invalid configuration or input parameter supplied to an internal or public API.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
}
