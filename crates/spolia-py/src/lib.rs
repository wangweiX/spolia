//! PyO3 `abi3-py310` native Python extension for [`spolia`].
//!
//! Enforces `#![forbid(unsafe_code)]`, accepts zero-copy `bytes`/`str` buffers, releases the
//! Python GIL via `Python::detach` across every CPU-bound analysis call, and supports shared
//! cross-request [`TokenCache`] and [`BoundedParallelExecutor`] handles across multiple engines.

#![forbid(unsafe_code)]

mod async_stream;
mod types;
mod writer;

use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use spolia::{
    AnalysisDetail, AnalysisInput, CompressionOptions, DEFAULT_COMPRESSION_LEVEL,
    Engine as CoreEngine, EngineConfig, ParallelExecutor, SCHEMA_VERSION, StreamCompression,
};

pub use types::{
    BoundedParallelExecutor, DualAnalysis, HotSummary, MediaOutcome, TokenCache, TokenCacheStats,
};

use async_stream::{_shutdown_async_streams, NativeAsyncStream, spawn_native_async_stream};
use types::{PyPayload, extract_optional_payload, spolia_err_to_py};
use writer::{PyBinaryWriter, StreamCallError, finish_stream_result};

/// Thread-safe, zero-I/O LLM context analysis engine releasing the Python GIL during analysis.
#[pyclass(frozen, subclass, module = "spolia")]
#[derive(Debug)]
pub struct Engine {
    inner: Arc<CoreEngine>,
    async_executor: Option<Py<PyAny>>,
}

fn resolve_detail_override(summary_only: Option<bool>) -> Option<AnalysisDetail> {
    summary_only.map(|flag| {
        if flag {
            AnalysisDetail::SummaryOnly
        } else {
            AnalysisDetail::Full
        }
    })
}

fn resolve_compression(
    compression: Option<&str>,
    compression_level: Option<i64>,
) -> PyResult<CompressionOptions> {
    let codec = match compression {
        None => StreamCompression::None,
        Some(raw) => StreamCompression::parse_ascii(raw).ok_or_else(|| {
            PyValueError::new_err(format!(
                "invalid compression '{raw}'; expected 'none', 'gzip', 'zlib', or 'deflate'"
            ))
        })?,
    };
    let level = match compression_level {
        None => DEFAULT_COMPRESSION_LEVEL,
        Some(raw) => u32::try_from(raw)
            .map_err(|_| PyValueError::new_err("compression_level must be between 0 and 9"))?,
    };
    CompressionOptions::with_level(codec, level).map_err(spolia_err_to_py)
}

pub(crate) struct PreparedPyAnalyze {
    pub(crate) body: Option<PyPayload>,
    pub(crate) envelope: Option<PyPayload>,
    pub(crate) detail: Option<AnalysisDetail>,
    pub(crate) compression: CompressionOptions,
}

fn validate_async_executor(executor: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Py<PyAny>>> {
    let Some(val) = executor else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    let submit = val.getattr("submit").map_err(|_| {
        PyTypeError::new_err(
            "async_executor must be a concurrent.futures.Executor with a callable .submit() or None",
        )
    })?;
    if !submit.is_callable() {
        return Err(PyTypeError::new_err(
            "async_executor.submit attribute must be callable",
        ));
    }
    Ok(Some(val.clone().unbind()))
}

fn prepare_py_analyze(
    body: Option<&Bound<'_, PyAny>>,
    envelope_json: Option<&Bound<'_, PyAny>>,
    summary_only: Option<bool>,
    compression: Option<&str>,
    compression_level: Option<i64>,
) -> PyResult<PreparedPyAnalyze> {
    Ok(PreparedPyAnalyze {
        body: extract_optional_payload(body)?,
        envelope: extract_optional_payload(envelope_json)?,
        detail: resolve_detail_override(summary_only),
        compression: resolve_compression(compression, compression_level)?,
    })
}

#[pymethods]
impl Engine {
    /// Constructs an [`Engine`] from optional `EngineConfig` JSON, shared resources, and optional
    /// default `concurrent.futures.Executor` for `*_async` methods.
    ///
    /// # Errors
    /// Raises `TypeError` for invalid argument types or `ValueError` if `config_json` or harness
    /// compilation is invalid.
    #[new]
    #[pyo3(signature = (config_json = None, *, token_cache = None, parallel_executor = None, async_executor = None))]
    pub fn py_new(
        config_json: Option<&Bound<'_, PyAny>>,
        token_cache: Option<&TokenCache>,
        parallel_executor: Option<&BoundedParallelExecutor>,
        async_executor: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let async_exec = validate_async_executor(async_executor)?;
        let cfg_payload = extract_optional_payload(config_json)?;
        let config = match cfg_payload {
            Some(ref bytes) => {
                EngineConfig::from_json_bytes(bytes.as_ref()).map_err(spolia_err_to_py)?
            }
            None => EngineConfig::new(),
        };
        let cache_arc = token_cache.map(|c| Arc::clone(&c.inner));
        let exec_arc: Option<Arc<dyn ParallelExecutor>> = parallel_executor.map(|e| {
            let cloned: Arc<spolia::BoundedParallelExecutor> = Arc::clone(&e.inner);
            cloned as Arc<dyn ParallelExecutor>
        });
        let engine = config
            .build_with_resources(cache_arc, exec_arc)
            .map_err(spolia_err_to_py)?;
        Ok(Self {
            inner: Arc::new(engine),
            async_executor: async_exec,
        })
    }

    /// Returns the configured default `concurrent.futures.Executor` for `*_async` calls, if any.
    #[getter]
    #[must_use]
    pub fn async_executor<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyAny>> {
        self.async_executor
            .as_ref()
            .map(|exec| exec.bind(py).clone())
    }

    /// Returns `True` when this engine has an attached cross-request [`TokenCache`].
    #[must_use]
    pub fn has_token_cache(&self) -> bool {
        self.inner.token_cache().is_some()
    }

    /// Returns registered protocol identifiers in priority evaluation order.
    #[must_use]
    pub fn protocol_ids(&self) -> Vec<&'static str> {
        self.inner.protocol_ids()
    }

    /// Analyzes raw request bytes in a single GIL-detached pass, returning both optionally
    /// compressed Schema v1 JSON bytes and a zero-parse [`HotSummary`].
    ///
    /// # Errors
    /// Raises `TypeError` for non-bytes/str arguments or `ValueError` for invalid envelope JSON
    /// or compression options.
    #[expect(clippy::too_many_arguments)]
    #[pyo3(signature = (body = None, envelope_json = None, *, summary_only = None, compact = true, compression = None, compression_level = None))]
    pub fn analyze_dual(
        &self,
        py: Python<'_>,
        body: Option<&Bound<'_, PyAny>>,
        envelope_json: Option<&Bound<'_, PyAny>>,
        summary_only: Option<bool>,
        compact: bool,
        compression: Option<&str>,
        compression_level: Option<i64>,
    ) -> PyResult<DualAnalysis> {
        let prepared = prepare_py_analyze(
            body,
            envelope_json,
            summary_only,
            compression,
            compression_level,
        )?;
        let engine = Arc::clone(&self.inner);

        let dual = py.detach(|| -> Result<spolia::DualTrackOutput, spolia::SpoliaError> {
            let input = AnalysisInput::from_envelope_json_bytes(prepared.envelope.as_deref())?;
            engine.analyze_dual_compressed_bytes(
                &input,
                prepared.body.as_deref(),
                prepared.detail,
                compact,
                prepared.compression,
            )
        });
        let dual = dual.map_err(spolia_err_to_py)?;
        let json_bytes = PyBytes::new(py, &dual.json).unbind();
        let summary = Py::new(py, HotSummary::from(dual.summary))?;
        Ok(DualAnalysis {
            json_bytes,
            summary,
        })
    }

    /// Analyzes raw request bytes in a GIL-detached pass and returns optionally compressed
    /// canonical Schema v1 JSON `bytes`.
    ///
    /// # Errors
    /// Raises `TypeError` for invalid payload types or `ValueError` for invalid envelope JSON
    /// or compression options.
    #[expect(clippy::too_many_arguments)]
    #[pyo3(signature = (body = None, envelope_json = None, *, summary_only = None, compact = true, compression = None, compression_level = None))]
    pub fn analyze_json_bytes<'py>(
        &self,
        py: Python<'py>,
        body: Option<&Bound<'_, PyAny>>,
        envelope_json: Option<&Bound<'_, PyAny>>,
        summary_only: Option<bool>,
        compact: bool,
        compression: Option<&str>,
        compression_level: Option<i64>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let prepared = prepare_py_analyze(
            body,
            envelope_json,
            summary_only,
            compression,
            compression_level,
        )?;
        let json = self.analyze_json_vec(py, prepared, compact)?;
        Ok(PyBytes::new(py, &json))
    }

    /// Analyzes raw request bytes in a GIL-detached pass and returns canonical UTF-8 JSON `str`.
    ///
    /// # Errors
    /// Raises `TypeError` for invalid payload types or `ValueError` for invalid envelope JSON.
    #[pyo3(signature = (body = None, envelope_json = None, *, summary_only = None, compact = true))]
    pub fn analyze_json(
        &self,
        py: Python<'_>,
        body: Option<&Bound<'_, PyAny>>,
        envelope_json: Option<&Bound<'_, PyAny>>,
        summary_only: Option<bool>,
        compact: bool,
    ) -> PyResult<String> {
        let prepared = prepare_py_analyze(body, envelope_json, summary_only, None, None)?;
        let json = self.analyze_json_vec(py, prepared, compact)?;
        String::from_utf8(json).map_err(|err| PyValueError::new_err(err.to_string()))
    }

    /// Analyzes raw request bytes directly into a [`HotSummary`], skipping item body allocation,
    /// Stage-6 insights, and JSON report serialization while releasing the GIL.
    ///
    /// # Errors
    /// Raises `TypeError` for invalid payload types or `ValueError` for invalid envelope JSON.
    #[pyo3(signature = (body = None, envelope_json = None))]
    pub fn analyze_hot_summary(
        &self,
        py: Python<'_>,
        body: Option<&Bound<'_, PyAny>>,
        envelope_json: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<HotSummary> {
        let body_payload = extract_optional_payload(body)?;
        let env_payload = extract_optional_payload(envelope_json)?;
        let engine = Arc::clone(&self.inner);

        let hot = py
            .detach(
                || -> Result<spolia::ReportHotSummary, spolia::SpoliaError> {
                    let input = AnalysisInput::from_envelope_json_bytes(env_payload.as_deref())?;
                    Ok(engine.analyze_hot_summary_bytes(&input, body_payload.as_deref()))
                },
            )
            .map_err(spolia_err_to_py)?;
        Ok(HotSummary::from(hot))
    }

    /// Analyzes raw request bytes while releasing the GIL and streams optionally compressed
    /// canonical Schema v1 JSON directly into `writer` (binary file-like `.write(bytes)` object
    /// or `callable(bytes)`), returning total emitted bytes written.
    ///
    /// # Errors
    /// Raises `TypeError` for invalid writer/payload types, `ValueError` for invalid envelope JSON
    /// or compression options, or re-raises any exception thrown by `writer`.
    #[expect(clippy::too_many_arguments)]
    #[pyo3(signature = (writer, body = None, envelope_json = None, *, summary_only = None, compact = true, compression = None, compression_level = None))]
    pub fn analyze_to_writer(
        &self,
        py: Python<'_>,
        writer: &Bound<'_, PyAny>,
        body: Option<&Bound<'_, PyAny>>,
        envelope_json: Option<&Bound<'_, PyAny>>,
        summary_only: Option<bool>,
        compact: bool,
        compression: Option<&str>,
        compression_level: Option<i64>,
    ) -> PyResult<usize> {
        let mut sink = PyBinaryWriter::from_bound(writer)?;
        let prepared = prepare_py_analyze(
            body,
            envelope_json,
            summary_only,
            compression,
            compression_level,
        )?;
        let engine = Arc::clone(&self.inner);

        let res = py.detach(|| -> Result<usize, StreamCallError> {
            let input = AnalysisInput::from_envelope_json_bytes(prepared.envelope.as_deref())
                .map_err(StreamCallError::Spolia)?;
            engine
                .analyze_to_compressed_writer(
                    &mut sink,
                    &input,
                    prepared.body.as_deref(),
                    prepared.detail,
                    compact,
                    prepared.compression,
                )
                .map_err(StreamCallError::Io)?;
            Ok(sink.bytes_written())
        });
        finish_stream_result(res, sink.take_py_err())
    }

    /// Analyzes raw request bytes in a single GIL-detached pass, streaming optionally compressed
    /// canonical Schema v1 JSON directly into `writer` and returning a zero-parse [`HotSummary`].
    ///
    /// # Errors
    /// Raises `TypeError` for invalid writer/payload types, `ValueError` for invalid envelope JSON
    /// or compression options, or re-raises any exception thrown by `writer`.
    #[expect(clippy::too_many_arguments)]
    #[pyo3(signature = (writer, body = None, envelope_json = None, *, summary_only = None, compact = true, compression = None, compression_level = None))]
    pub fn analyze_dual_to_writer(
        &self,
        py: Python<'_>,
        writer: &Bound<'_, PyAny>,
        body: Option<&Bound<'_, PyAny>>,
        envelope_json: Option<&Bound<'_, PyAny>>,
        summary_only: Option<bool>,
        compact: bool,
        compression: Option<&str>,
        compression_level: Option<i64>,
    ) -> PyResult<HotSummary> {
        let mut sink = PyBinaryWriter::from_bound(writer)?;
        let prepared = prepare_py_analyze(
            body,
            envelope_json,
            summary_only,
            compression,
            compression_level,
        )?;
        let engine = Arc::clone(&self.inner);

        let res = py.detach(|| -> Result<spolia::ReportHotSummary, StreamCallError> {
            let input = AnalysisInput::from_envelope_json_bytes(prepared.envelope.as_deref())
                .map_err(StreamCallError::Spolia)?;
            engine
                .analyze_dual_to_compressed_writer(
                    &mut sink,
                    &input,
                    prepared.body.as_deref(),
                    prepared.detail,
                    compact,
                    prepared.compression,
                )
                .map_err(StreamCallError::Io)
        });
        finish_stream_result(res, sink.take_py_err()).map(HotSummary::from)
    }

    /// Extracts and Base64-decodes the inline media attachment at 0-based `slot` while releasing
    /// the Python GIL.
    ///
    /// # Errors
    /// Raises `TypeError` for invalid payload types.
    #[pyo3(signature = (body = None, slot = 0, endpoint = None))]
    pub fn extract_media_binary(
        &self,
        py: Python<'_>,
        body: Option<&Bound<'_, PyAny>>,
        slot: i64,
        endpoint: Option<String>,
    ) -> PyResult<MediaOutcome> {
        let body_payload = extract_optional_payload(body)?;
        let engine = Arc::clone(&self.inner);

        let outcome = py.detach(|| {
            engine.extract_media_binary_bytes(body_payload.as_deref(), slot, endpoint.as_deref())
        });
        Ok(MediaOutcome::from_core(py, outcome))
    }

    /// Starts a bounded-backpressure Rust streaming producer feeding `spolia.AnalyzeAsyncStream`.
    ///
    /// # Errors
    /// Raises `TypeError` for invalid callbacks/payloads, `ValueError` for invalid compression
    /// options, or `OSError` if the producer OS thread fails to spawn.
    #[expect(clippy::too_many_arguments)]
    #[pyo3(signature = (call_soon_threadsafe, wake_fn, body = None, envelope_json = None, *, summary_only = None, compact = true, compression = None, compression_level = None))]
    pub fn _open_async_stream(
        &self,
        call_soon_threadsafe: &Bound<'_, PyAny>,
        wake_fn: &Bound<'_, PyAny>,
        body: Option<&Bound<'_, PyAny>>,
        envelope_json: Option<&Bound<'_, PyAny>>,
        summary_only: Option<bool>,
        compact: bool,
        compression: Option<&str>,
        compression_level: Option<i64>,
    ) -> PyResult<NativeAsyncStream> {
        let prepared = prepare_py_analyze(
            body,
            envelope_json,
            summary_only,
            compression,
            compression_level,
        )?;
        spawn_native_async_stream(
            Arc::clone(&self.inner),
            prepared,
            compact,
            call_soon_threadsafe,
            wake_fn,
        )
    }
}

impl Engine {
    /// Rust convenience constructor matching the 3-argument embedded test signature.
    ///
    /// # Errors
    /// Raises `TypeError` or `ValueError` if configuration inputs are invalid.
    pub fn new(
        config_json: Option<&Bound<'_, PyAny>>,
        token_cache: Option<&TokenCache>,
        parallel_executor: Option<&BoundedParallelExecutor>,
    ) -> PyResult<Self> {
        Self::py_new(config_json, token_cache, parallel_executor, None)
    }

    fn analyze_json_vec(
        &self,
        py: Python<'_>,
        prepared: PreparedPyAnalyze,
        compact: bool,
    ) -> PyResult<Vec<u8>> {
        let engine = Arc::clone(&self.inner);

        py.detach(|| -> Result<Vec<u8>, spolia::SpoliaError> {
            let input = AnalysisInput::from_envelope_json_bytes(prepared.envelope.as_deref())?;
            engine.analyze_compressed_json_bytes(
                &input,
                prepared.body.as_deref(),
                prepared.detail,
                compact,
                prepared.compression,
            )
        })
        .map_err(spolia_err_to_py)
    }
}

#[pyfunction]
#[pyo3(signature = (compression = None, compression_level = None))]
fn _validate_compression(
    compression: Option<&str>,
    compression_level: Option<i64>,
) -> PyResult<()> {
    resolve_compression(compression, compression_level).map(|_| ())
}

/// Native Python extension module `spolia_py`.
#[pymodule]
fn spolia_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("SCHEMA_VERSION", SCHEMA_VERSION)?;
    m.add_class::<TokenCache>()?;
    m.add_class::<TokenCacheStats>()?;
    m.add_class::<BoundedParallelExecutor>()?;
    m.add_class::<HotSummary>()?;
    m.add_class::<DualAnalysis>()?;
    m.add_class::<MediaOutcome>()?;
    m.add_class::<NativeAsyncStream>()?;
    m.add_class::<Engine>()?;
    m.add_function(wrap_pyfunction!(_validate_compression, m)?)?;
    m.add_function(wrap_pyfunction!(_shutdown_async_streams, m)?)?;
    Ok(())
}
