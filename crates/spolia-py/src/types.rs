//! PyO3 value objects, shared resource handles, and zero-copy payload extractors for `spolia-py`.
//!
//! Exposes frozen Python classes (`TokenCache`, `TokenCacheStats`, `BoundedParallelExecutor`,
//! `HotSummary`, `DualAnalysis`, `MediaOutcome`) with zero `unsafe` code.

use std::collections::BTreeMap;
use std::ops::Deref;
use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pybacked::{PyBackedBytes, PyBackedStr};
use pyo3::types::{PyByteArray, PyBytes, PyString};
use spolia::types::CATEGORY_ORDER;
use spolia::{
    BoundedParallelExecutor as CoreExecutor, DEFAULT_TOKEN_CACHE_CAPACITY, MediaBinaryOutcome,
    ReportHotSummary, SpoliaError, TokenCache as CoreTokenCache,
    TokenCacheStats as CoreTokenCacheStats,
};

/// Shared cross-request content-fingerprint token cache reusable across multiple [`crate::Engine`]s.
#[pyclass(frozen, module = "spolia")]
#[derive(Debug, Clone)]
pub struct TokenCache {
    pub(crate) inner: Arc<CoreTokenCache>,
}

#[pymethods]
impl TokenCache {
    /// Creates a bounded cross-request token cache (`max_entries = 0` disables caching).
    #[new]
    #[pyo3(signature = (max_entries = DEFAULT_TOKEN_CACHE_CAPACITY))]
    #[must_use]
    pub fn new(max_entries: usize) -> Self {
        Self {
            inner: CoreTokenCache::shared(max_entries),
        }
    }

    /// Returns a point-in-time [`TokenCacheStats`] snapshot.
    #[must_use]
    pub fn stats(&self) -> TokenCacheStats {
        TokenCacheStats::from(self.inner.stats())
    }

    /// Evicts all entries currently stored in the cache.
    pub fn clear(&self) {
        self.inner.clear();
    }

    /// Returns the configured maximum entry capacity.
    #[getter]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    /// Returns the current number of cached entries.
    #[getter]
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns `True` when the cache holds zero entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }
}

/// Telemetry counters captured from [`TokenCache::stats`].
#[pyclass(frozen, get_all, module = "spolia")]
#[derive(Debug, Clone)]
pub struct TokenCacheStats {
    /// Total cache hits.
    pub hits: u64,
    /// Total cache misses computed and inserted.
    pub misses: u64,
    /// Total short strings bypassed below minimum byte threshold.
    pub bypassed: u64,
    /// Total entries evicted by the clock hand.
    pub evictions: u64,
    /// Current number of occupied entries.
    pub entries: usize,
    /// Configured maximum entry capacity.
    pub capacity: usize,
    /// Hit ratio in `[0.0, 1.0]`.
    pub hit_rate: f64,
}

impl From<CoreTokenCacheStats> for TokenCacheStats {
    fn from(stats: CoreTokenCacheStats) -> Self {
        Self {
            hits: stats.hits,
            misses: stats.misses,
            bypassed: stats.bypassed,
            evictions: stats.evictions,
            entries: stats.entries,
            capacity: stats.capacity,
            hit_rate: stats.hit_rate(),
        }
    }
}

/// Process-wide concurrency limiter capping helper worker threads across concurrent requests.
#[pyclass(frozen, module = "spolia")]
#[derive(Debug, Clone)]
pub struct BoundedParallelExecutor {
    pub(crate) inner: Arc<CoreExecutor>,
}

#[pymethods]
impl BoundedParallelExecutor {
    /// Creates a shared bounded parallel executor capping concurrent helper workers.
    #[new]
    #[must_use]
    pub fn new(max_concurrent_workers: usize) -> Self {
        Self {
            inner: CoreExecutor::shared(max_concurrent_workers),
        }
    }

    /// Returns the configured maximum concurrent helper worker cap.
    #[getter]
    #[must_use]
    pub fn max_concurrent_workers(&self) -> usize {
        self.inner.max_concurrent_workers()
    }

    /// Returns the number of currently active helper workers.
    #[getter]
    #[must_use]
    pub fn active_workers(&self) -> usize {
        self.inner.active_workers()
    }
}

/// Zero-JSON-parse hot-path telemetry summary projected directly from `spolia::ReportHotSummary`.
#[pyclass(frozen, get_all, module = "spolia")]
#[derive(Debug, Clone)]
pub struct HotSummary {
    /// Report JSON contract schema version (`1`).
    pub schema_version: u32,
    /// `True` when the request capability and wire format are supported.
    pub supported: bool,
    /// Explanation when `supported` is `False`.
    pub unsupported_reason: Option<String>,
    /// Canonical snake_case counting mode (`"calibrated"`, `"estimated"`, etc.).
    pub counting_mode: String,
    /// Detected wire protocol identifier, if any.
    pub protocol: Option<String>,
    /// Active tokenizer identifier.
    pub tokenizer: String,
    /// Detected high-confidence agent harness identifiers in prompt order.
    pub detected_harnesses: Vec<String>,
    /// Calibration ratio when calibrated.
    pub calibration_factor: Option<f64>,
    /// Sanitized model context window, if provided.
    pub context_window: Option<u64>,
    /// Total effective prompt tokens.
    pub prompt_tokens: u64,
    /// Completion/output tokens, if reported.
    pub completion_tokens: Option<u64>,
    /// Remaining context window capacity, if `context_window` is set.
    pub remaining_tokens: Option<u64>,
    /// Context window utilization percentage rounded to 2 decimals.
    pub window_usage_rate: Option<f64>,
    /// Health tier (`"healthy"`, `"warning"`, `"critical"`), if available.
    pub health_status: Option<String>,
    /// Prefix-cache read tokens.
    pub cache_read_tokens: u64,
    /// Prefix-cache write tokens.
    pub cache_write_tokens: u64,
    /// Exclusive uncached new input tokens.
    pub new_input_tokens: u64,
    /// Prefix-cache hit rate percentage rounded to 2 decimals.
    pub cache_hit_rate: Option<f64>,
    /// Output reasoning/thinking tokens, if reported.
    pub reasoning_tokens: Option<u64>,
    /// Per-category token totals `[system, tool, skill, file, tool_call, tool_result, message]`.
    pub category_tokens: [u64; 7],
    /// Number of aggregated context items.
    pub item_count: usize,
    /// Total number of extracted media descriptors.
    pub media_count: usize,
}

#[pymethods]
impl HotSummary {
    /// Returns per-category token totals keyed by canonical category name.
    #[must_use]
    pub fn category_map(&self) -> BTreeMap<&'static str, u64> {
        CATEGORY_ORDER
            .iter()
            .zip(self.category_tokens)
            .map(|(cat, tokens)| (cat.as_str(), tokens))
            .collect()
    }
}

impl From<ReportHotSummary> for HotSummary {
    fn from(src: ReportHotSummary) -> Self {
        Self {
            schema_version: src.schema_version,
            supported: src.supported,
            unsupported_reason: src.unsupported_reason,
            counting_mode: src.counting_mode.as_str().to_string(),
            protocol: src.protocol,
            tokenizer: src.tokenizer,
            detected_harnesses: src.detected_harnesses,
            calibration_factor: src.calibration_factor,
            context_window: src.context_window,
            prompt_tokens: src.prompt_tokens,
            completion_tokens: src.completion_tokens,
            remaining_tokens: src.remaining_tokens,
            window_usage_rate: src.window_usage_rate,
            health_status: src.health_status.map(|h| h.as_str().to_string()),
            cache_read_tokens: src.cache_read_tokens,
            cache_write_tokens: src.cache_write_tokens,
            new_input_tokens: src.new_input_tokens,
            cache_hit_rate: src.cache_hit_rate,
            reasoning_tokens: src.reasoning_tokens,
            category_tokens: src.category_tokens,
            item_count: src.item_count,
            media_count: src.media_count,
        }
    }
}

/// Dual-track analysis result combining zero-double-serialization JSON bytes with [`HotSummary`].
#[pyclass(frozen, module = "spolia")]
#[derive(Debug)]
pub struct DualAnalysis {
    pub(crate) json_bytes: Py<PyBytes>,
    pub(crate) summary: Py<HotSummary>,
}

#[pymethods]
impl DualAnalysis {
    /// Returns the canonical `schema_version=1` UTF-8 JSON report bytes.
    #[getter]
    pub fn json_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.json_bytes.bind(py).clone()
    }

    /// Returns the zero-parse [`HotSummary`] extracted in the same analysis pass.
    #[getter]
    pub fn summary<'py>(&self, py: Python<'py>) -> Bound<'py, HotSummary> {
        self.summary.bind(py).clone()
    }

    /// Decodes [`Self::json_bytes`] as a UTF-8 Python `str`.
    ///
    /// # Errors
    /// Returns `ValueError` if bytes are not valid UTF-8.
    pub fn json_str(&self, py: Python<'_>) -> PyResult<String> {
        let raw = self.json_bytes.bind(py).as_bytes();
        std::str::from_utf8(raw)
            .map(str::to_owned)
            .map_err(|err| PyValueError::new_err(err.to_string()))
    }
}

/// Result of extracting and Base64-decoding a single inline media attachment slot.
#[pyclass(frozen, module = "spolia")]
#[derive(Debug)]
pub struct MediaOutcome {
    status: &'static str,
    slot: Option<usize>,
    media_type: Option<&'static str>,
    mime_type: Option<String>,
    data: Option<Py<PyBytes>>,
}

impl MediaOutcome {
    pub(crate) fn from_core(py: Python<'_>, outcome: MediaBinaryOutcome) -> Self {
        let status = outcome.status.as_str();
        match outcome.media {
            Some(media) => Self {
                status,
                slot: Some(media.slot),
                media_type: Some(media.media_type.as_str()),
                mime_type: Some(media.mime_type),
                data: Some(PyBytes::new(py, &media.data).unbind()),
            },
            None => Self {
                status,
                slot: None,
                media_type: None,
                mime_type: None,
                data: None,
            },
        }
    }
}

#[pymethods]
impl MediaOutcome {
    /// Resolution status (`"ok"`, `"not_found"`, `"payload_missing"`, etc.).
    #[getter]
    #[must_use]
    pub const fn status(&self) -> &'static str {
        self.status
    }

    /// Zero-based media slot index when `status == "ok"`.
    #[getter]
    #[must_use]
    pub const fn slot(&self) -> Option<usize> {
        self.slot
    }

    /// Canonical media kind (`"image"`, `"audio"`, `"video"`, `"document"`).
    #[getter]
    #[must_use]
    pub const fn media_type(&self) -> Option<&'static str> {
        self.media_type
    }

    /// Validated whitelisted MIME type.
    #[getter]
    #[must_use]
    pub fn mime_type(&self) -> Option<&str> {
        self.mime_type.as_deref()
    }

    /// Decoded raw attachment bytes when `status == "ok"`.
    #[getter]
    pub fn data<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        self.data.as_ref().map(|b| b.bind(py).clone())
    }
}

/// Zero-copy-capable input buffer extracted from Python `bytes`, `str`, or `bytearray`.
pub(crate) enum PyPayload {
    Bytes(PyBackedBytes),
    Str(PyBackedStr),
    Owned(Vec<u8>),
}

impl Deref for PyPayload {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Bytes(b) => b.as_ref(),
            Self::Str(s) => s.as_bytes(),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

impl AsRef<[u8]> for PyPayload {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

pub(crate) fn extract_optional_payload(
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<PyPayload>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if val.is_instance_of::<PyBytes>() {
        return Ok(Some(PyPayload::Bytes(val.extract::<PyBackedBytes>()?)));
    }
    if val.is_instance_of::<PyString>() {
        return Ok(Some(PyPayload::Str(val.extract::<PyBackedStr>()?)));
    }
    if let Ok(ba) = val.cast::<PyByteArray>() {
        return Ok(Some(PyPayload::Owned(ba.to_vec())));
    }
    Err(PyTypeError::new_err(
        "expected bytes, bytearray, str, or None",
    ))
}

pub(crate) fn spolia_err_to_py(err: SpoliaError) -> PyErr {
    PyValueError::new_err(err.to_string())
}
