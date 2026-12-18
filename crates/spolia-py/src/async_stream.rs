//! Safe `#![forbid(unsafe_code)]` bounded-backpressure async stream producer for `spolia-py`.
//!
//! Executes `spolia::Engine::analyze_dual_to_compressed_writer` on a dedicated OS producer thread
//! (`spolia-py-stream`) behind a 4-slot `1 MiB` coalescing queue (`<= 4 MiB` cap), waking Python
//! `asyncio` consumers via `loop.call_soon_threadsafe` without blocking the event loop or starving
//! `asyncio`'s default `ThreadPoolExecutor`.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::io::{self, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};

use pyo3::exceptions::{PyOSError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use spolia::{AnalysisInput, Engine as CoreEngine, ReportHotSummary, SpoliaError};

use crate::PreparedPyAnalyze;
use crate::types::{HotSummary, spolia_err_to_py};

const PY_ASYNC_CHUNK_CAP: usize = 1024 * 1024;
const PY_ASYNC_QUEUE_CAP: usize = 4;

const TAG_PENDING: u8 = 0;
const TAG_CHUNK: u8 = 1;
const TAG_DONE: u8 = 2;
const TAG_CLOSED: u8 = 3;

type LiveStreamEntry = (Arc<StreamQueue>, JoinHandle<()>);
type LiveStreamMap = BTreeMap<u64, LiveStreamEntry>;

static NEXT_STREAM_SEQ: AtomicU64 = AtomicU64::new(1);
static LIVE_STREAMS: Mutex<LiveStreamMap> = Mutex::new(BTreeMap::new());

enum StreamTerminal {
    Summary(Box<ReportHotSummary>),
    Spolia(SpoliaError),
    Io(String),
}

struct StreamQueueInner {
    chunks: VecDeque<Vec<u8>>,
    terminal: Option<StreamTerminal>,
    cancelled: bool,
    finished: bool,
    consumer_armed: bool,
    emitted_bytes: usize,
}

struct StreamQueue {
    mu: Mutex<StreamQueueInner>,
    slot_cv: Condvar,
}

impl StreamQueue {
    fn new() -> Self {
        Self {
            mu: Mutex::new(StreamQueueInner {
                chunks: VecDeque::with_capacity(PY_ASYNC_QUEUE_CAP),
                terminal: None,
                cancelled: false,
                finished: false,
                consumer_armed: false,
                emitted_bytes: 0,
            }),
            slot_cv: Condvar::new(),
        }
    }

    fn lock_inner(&self) -> MutexGuard<'_, StreamQueueInner> {
        self.mu.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn cancel(&self) {
        let mut inner = self.lock_inner();
        inner.cancelled = true;
        inner.finished = true;
        inner.consumer_armed = false;
        inner.chunks.clear();
        drop(inner);
        self.slot_cv.notify_all();
    }

    fn enqueue_chunk(&self, block: Vec<u8>, wake: &PyWakeHandle) -> io::Result<()> {
        let notify = {
            let mut inner = self.lock_inner();
            while !inner.cancelled && inner.chunks.len() >= PY_ASYNC_QUEUE_CAP {
                inner = self
                    .slot_cv
                    .wait(inner)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            if inner.cancelled {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "python async stream closed",
                ));
            }
            inner.chunks.push_back(block);
            std::mem::replace(&mut inner.consumer_armed, false)
        };
        if notify && !wake.schedule() {
            self.cancel();
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "asyncio event loop closed during async stream",
            ));
        }
        Ok(())
    }

    fn complete(&self, term: StreamTerminal, wake: &PyWakeHandle) {
        let notify = {
            let mut inner = self.lock_inner();
            if inner.cancelled {
                return;
            }
            inner.terminal = Some(term);
            std::mem::replace(&mut inner.consumer_armed, false)
        };
        if notify && !wake.schedule() {
            self.cancel();
        }
    }
}

struct PyWakeHandle {
    call_soon: Py<PyAny>,
    wake_cb: Py<PyAny>,
}

impl PyWakeHandle {
    fn schedule(&self) -> bool {
        Python::attach(|py| self.call_soon.call1(py, (&self.wake_cb,)).is_ok())
    }
}

struct PyChunkCoalescer<'a> {
    queue: &'a StreamQueue,
    wake: &'a PyWakeHandle,
    staging: Vec<u8>,
}

impl<'a> PyChunkCoalescer<'a> {
    fn new(queue: &'a StreamQueue, wake: &'a PyWakeHandle) -> Self {
        Self {
            queue,
            wake,
            staging: Vec::with_capacity(PY_ASYNC_CHUNK_CAP),
        }
    }

    fn flush_staged(&mut self) -> io::Result<()> {
        if !self.staging.is_empty() {
            let block =
                std::mem::replace(&mut self.staging, Vec::with_capacity(PY_ASYNC_CHUNK_CAP));
            self.queue.enqueue_chunk(block, self.wake)?;
        }
        Ok(())
    }
}

impl Write for PyChunkCoalescer<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut remaining = buf;
        while !remaining.is_empty() {
            if self.staging.is_empty() && remaining.len() >= PY_ASYNC_CHUNK_CAP {
                let (block, tail) = remaining.split_at(PY_ASYNC_CHUNK_CAP);
                self.queue.enqueue_chunk(block.to_vec(), self.wake)?;
                remaining = tail;
                continue;
            }
            let room = PY_ASYNC_CHUNK_CAP.saturating_sub(self.staging.len());
            let copy_len = remaining.len().min(room);
            self.staging.extend_from_slice(&remaining[..copy_len]);
            remaining = &remaining[copy_len..];
            if self.staging.len() >= PY_ASYNC_CHUNK_CAP {
                self.flush_staged()?;
            }
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn lock_live_streams() -> MutexGuard<'static, LiveStreamMap> {
    LIVE_STREAMS.lock().unwrap_or_else(PoisonError::into_inner)
}

fn reap_finished_locked(map: &mut LiveStreamMap) {
    let done_keys: Vec<u64> = map
        .iter()
        .filter_map(|(&seq, (_, handle))| handle.is_finished().then_some(seq))
        .collect();
    for seq in done_keys {
        if let Some((_, handle)) = map.remove(&seq) {
            let _ = handle.join();
        }
    }
}

fn reap_seq_if_finished(seq: u64) -> bool {
    let finished_handle = {
        let mut map = lock_live_streams();
        match map.get(&seq) {
            None => return true,
            Some((_, handle)) if handle.is_finished() => map.remove(&seq).map(|(_, h)| h),
            Some(_) => return false,
        }
    };
    if let Some(handle) = finished_handle {
        let _ = handle.join();
    }
    true
}

/// Internal native bounded-backpressure async stream session consumed by `spolia.AnalyzeAsyncStream`.
#[pyclass(frozen, name = "_NativeAsyncStream", module = "spolia.spolia_py")]
pub struct NativeAsyncStream {
    seq: u64,
    queue: Arc<StreamQueue>,
}

impl fmt::Debug for NativeAsyncStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativeAsyncStream")
            .field("seq", &self.seq)
            .finish_non_exhaustive()
    }
}

impl Drop for NativeAsyncStream {
    fn drop(&mut self) {
        self.queue.cancel();
        let _ = reap_seq_if_finished(self.seq);
    }
}

#[pymethods]
impl NativeAsyncStream {
    /// Atomically pops the next `<= 1 MiB` chunk, delivers terminal `HotSummary`/error, or arms
    /// the event-driven `call_soon_threadsafe` wakeup when the producer is still running.
    ///
    /// # Errors
    /// Raises `ValueError` for invalid envelope JSON or `OSError` for producer I/O errors.
    pub fn poll_or_arm(&self, py: Python<'_>) -> PyResult<(u8, Py<PyAny>)> {
        let mut inner = self.queue.lock_inner();
        if let Some(chunk) = inner.chunks.pop_front() {
            inner.emitted_bytes = inner.emitted_bytes.saturating_add(chunk.len());
            inner.consumer_armed = false;
            drop(inner);
            self.queue.slot_cv.notify_one();
            return Ok((TAG_CHUNK, PyBytes::new(py, &chunk).into_any().unbind()));
        }
        if let Some(term) = inner.terminal.take() {
            inner.finished = true;
            inner.consumer_armed = false;
            drop(inner);
            let _ = reap_seq_if_finished(self.seq);
            return match term {
                StreamTerminal::Summary(hot) => {
                    let obj = Py::new(py, HotSummary::from(*hot))?;
                    Ok((TAG_DONE, obj.into_any()))
                }
                StreamTerminal::Spolia(err) => Err(spolia_err_to_py(err)),
                StreamTerminal::Io(msg) => Err(PyOSError::new_err(msg)),
            };
        }
        if inner.cancelled || inner.finished {
            inner.consumer_armed = false;
            return Ok((TAG_CLOSED, py.None()));
        }
        inner.consumer_armed = true;
        Ok((TAG_PENDING, py.None()))
    }

    /// Signals immediate producer cancellation and wakes any backpressure-blocked write.
    pub fn abort(&self) {
        self.queue.cancel();
        let _ = reap_seq_if_finished(self.seq);
    }

    /// Returns `True` once the dedicated producer thread has exited and been reaped.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        reap_seq_if_finished(self.seq)
    }

    /// Cancels the stream and joins the producer thread while releasing the Python GIL.
    pub fn join_detached(&self, py: Python<'_>) {
        self.queue.cancel();
        let handle = lock_live_streams().remove(&self.seq).map(|(_, h)| h);
        if let Some(join_handle) = handle {
            py.detach(|| {
                let _ = join_handle.join();
            });
        }
    }

    /// Returns total streamed bytes popped by the Python async consumer so far.
    #[getter]
    #[must_use]
    pub fn bytes_written(&self) -> usize {
        self.queue.lock_inner().emitted_bytes
    }
}

/// Aborts and joins all live async stream producer threads prior to `Py_FinalizeEx` shutdown.
#[pyfunction]
pub fn _shutdown_async_streams(py: Python<'_>) {
    let entries: Vec<LiveStreamEntry> = {
        let mut map = lock_live_streams();
        std::mem::take(&mut *map).into_values().collect()
    };
    for (queue, _) in &entries {
        queue.cancel();
    }
    py.detach(|| {
        for (_, handle) in entries {
            let _ = handle.join();
        }
    });
}

fn run_stream_producer(
    engine: Arc<CoreEngine>,
    prepared: PreparedPyAnalyze,
    compact: bool,
    queue: Arc<StreamQueue>,
    wake: PyWakeHandle,
) {
    let result = catch_unwind(AssertUnwindSafe(|| -> StreamTerminal {
        let input = match AnalysisInput::from_envelope_json_bytes(prepared.envelope.as_deref()) {
            Ok(parsed) => parsed,
            Err(err) => return StreamTerminal::Spolia(err),
        };
        let mut coalescer = PyChunkCoalescer::new(&queue, &wake);
        let summary = match engine.analyze_dual_to_compressed_writer(
            &mut coalescer,
            &input,
            prepared.body.as_deref(),
            prepared.detail,
            compact,
            prepared.compression,
        ) {
            Ok(hot) => hot,
            Err(err) => return StreamTerminal::Io(err.to_string()),
        };
        if let Err(err) = coalescer.flush_staged() {
            return StreamTerminal::Io(err.to_string());
        }
        StreamTerminal::Summary(Box::new(summary))
    }));
    let terminal = match result {
        Ok(term) => term,
        Err(_) => StreamTerminal::Io("internal panic on spolia async stream thread".into()),
    };
    queue.complete(terminal, &wake);
    Python::attach(|_| {
        drop(prepared);
        drop(wake);
    });
}

pub(crate) fn spawn_native_async_stream(
    engine: Arc<CoreEngine>,
    prepared: PreparedPyAnalyze,
    compact: bool,
    call_soon: &Bound<'_, PyAny>,
    wake_cb: &Bound<'_, PyAny>,
) -> PyResult<NativeAsyncStream> {
    if !call_soon.is_callable() {
        return Err(PyTypeError::new_err(
            "call_soon_threadsafe must be callable",
        ));
    }
    if !wake_cb.is_callable() {
        return Err(PyTypeError::new_err("wake_fn must be callable"));
    }
    let wake = PyWakeHandle {
        call_soon: call_soon.clone().unbind(),
        wake_cb: wake_cb.clone().unbind(),
    };
    let queue = Arc::new(StreamQueue::new());
    let worker_queue = Arc::clone(&queue);
    let seq = NEXT_STREAM_SEQ.fetch_add(1, Ordering::Relaxed);

    let handle = thread::Builder::new()
        .name("spolia-py-stream".into())
        .spawn(move || run_stream_producer(engine, prepared, compact, worker_queue, wake))
        .map_err(|err| PyOSError::new_err(format!("failed to spawn stream producer: {err}")))?;

    {
        let mut map = lock_live_streams();
        reap_finished_locked(&mut map);
        map.insert(seq, (Arc::clone(&queue), handle));
    }

    Ok(NativeAsyncStream { seq, queue })
}
