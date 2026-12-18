//! Thread-safe bounded ring queue and `1 MiB` coalescing writer for `spolia-node` async streams.
//!
//! Runs `spolia::Engine` streaming analysis on a dedicated OS producer thread (preventing
//! `UV_THREADPOOL_SIZE = 4` deadlocks against `fs.WriteStream`) behind a 4-chunk (`<= 4 MiB`)
//! backpressure queue signaled via Node-API v8 `napi_threadsafe_function`.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::io::{self, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use spolia::{AnalysisInput, Engine, ReportHotSummary};

use crate::convert::ParsedAnalyzeOptions;
use crate::napi_sys::{
    NAPI_OK, NAPI_TSFN_BLOCKING, NAPI_TSFN_RELEASE, NapiApi, NapiThreadsafeFunction,
};
use crate::stream_writer::NODE_STREAM_CHUNK_BYTES;

/// Maximum queued `<= 1 MiB` chunks between producer thread and JS consumer (`<= 4 MiB` cap).
pub(crate) const MAX_BUFFERED_CHUNKS: usize = 4;

pub(crate) enum StreamCompletion {
    BytesWritten(usize),
    Summary(Box<ReportHotSummary>),
}

pub(crate) struct QueueState {
    pub(crate) queue: VecDeque<Vec<u8>>,
    pub(crate) producer_done: Option<Result<StreamCompletion, String>>,
    pub(crate) aborted: bool,
    pub(crate) js_pumping: bool,
}

pub(crate) struct StreamShared {
    mu: Mutex<QueueState>,
    pub(crate) space_cv: Condvar,
    pub(crate) tsfn: AtomicPtr<c_void>,
    pub(crate) env_hook_ptr: AtomicPtr<StreamShared>,
}

impl StreamShared {
    pub(crate) fn new() -> Self {
        Self {
            mu: Mutex::new(QueueState {
                queue: VecDeque::with_capacity(MAX_BUFFERED_CHUNKS),
                producer_done: None,
                aborted: false,
                js_pumping: false,
            }),
            space_cv: Condvar::new(),
            tsfn: AtomicPtr::new(ptr::null_mut()),
            env_hook_ptr: AtomicPtr::new(ptr::null_mut()),
        }
    }

    pub(crate) fn lock_state(&self) -> MutexGuard<'_, QueueState> {
        self.mu.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn abort_producer(&self) {
        let mut st = self.lock_state();
        st.aborted = true;
        st.queue.clear();
        st.js_pumping = false;
        drop(st);
        self.space_cv.notify_all();
    }

    #[expect(unsafe_code)]
    fn wake_js(&self, api: &NapiApi) -> bool {
        let tsfn: NapiThreadsafeFunction = self.tsfn.load(Ordering::Acquire);
        if tsfn.is_null() {
            return false;
        }
        // SAFETY: `tsfn` stays alive until both producer and JS release their thread counts.
        let status =
            unsafe { (api.call_threadsafe_function)(tsfn, ptr::null_mut(), NAPI_TSFN_BLOCKING) };
        status == NAPI_OK
    }

    pub(crate) fn push_chunk(&self, api: &NapiApi, chunk: Vec<u8>) -> io::Result<()> {
        let need_wakeup = {
            let mut st = self.lock_state();
            while !st.aborted && st.queue.len() >= MAX_BUFFERED_CHUNKS {
                st = self
                    .space_cv
                    .wait(st)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            if st.aborted {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "JS async stream consumer aborted",
                ));
            }
            st.queue.push_back(chunk);
            let wake = !st.js_pumping;
            if wake {
                st.js_pumping = true;
            }
            wake
        };
        if need_wakeup && !self.wake_js(api) {
            self.abort_producer();
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "Node-API runtime closing during async stream",
            ));
        }
        Ok(())
    }

    pub(crate) fn finish_producer(&self, api: &NapiApi, outcome: Result<StreamCompletion, String>) {
        let need_wakeup = {
            let mut st = self.lock_state();
            if st.aborted {
                return;
            }
            st.producer_done = Some(outcome);
            let wake = !st.js_pumping;
            if wake {
                st.js_pumping = true;
            }
            wake
        };
        if need_wakeup && !self.wake_js(api) {
            self.abort_producer();
        }
    }
}

struct AsyncCoalescingWriter {
    api: &'static NapiApi,
    shared: Arc<StreamShared>,
    buf: Vec<u8>,
    total_written: usize,
}

impl AsyncCoalescingWriter {
    fn new(api: &'static NapiApi, shared: Arc<StreamShared>) -> Self {
        Self {
            api,
            shared,
            buf: Vec::with_capacity(NODE_STREAM_CHUNK_BYTES),
            total_written: 0,
        }
    }

    fn flush_chunk(&mut self) -> io::Result<()> {
        if !self.buf.is_empty() {
            let chunk =
                std::mem::replace(&mut self.buf, Vec::with_capacity(NODE_STREAM_CHUNK_BYTES));
            let n = chunk.len();
            self.shared.push_chunk(self.api, chunk)?;
            self.total_written = self.total_written.saturating_add(n);
        }
        Ok(())
    }
}

impl Write for AsyncCoalescingWriter {
    fn write(&mut self, mut src: &[u8]) -> io::Result<usize> {
        let total = src.len();
        while !src.is_empty() {
            if self.buf.is_empty() && src.len() >= NODE_STREAM_CHUNK_BYTES {
                let (head, rest) = src.split_at(NODE_STREAM_CHUNK_BYTES);
                self.shared.push_chunk(self.api, head.to_vec())?;
                self.total_written = self.total_written.saturating_add(NODE_STREAM_CHUNK_BYTES);
                src = rest;
            } else {
                let take = (NODE_STREAM_CHUNK_BYTES - self.buf.len()).min(src.len());
                self.buf.extend_from_slice(&src[..take]);
                src = &src[take..];
                if self.buf.len() == NODE_STREAM_CHUNK_BYTES {
                    self.flush_chunk()?;
                }
            }
        }
        Ok(total)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub(crate) struct ProducerJob {
    pub(crate) api: &'static NapiApi,
    pub(crate) shared: Arc<StreamShared>,
    pub(crate) engine: Arc<Engine>,
    pub(crate) body: Option<Vec<u8>>,
    pub(crate) envelope: Option<Vec<u8>>,
    pub(crate) opts: ParsedAnalyzeOptions,
    pub(crate) want_summary: bool,
}

#[expect(unsafe_code)]
pub(crate) fn run_producer_thread(job: ProducerJob) {
    let outcome = catch_unwind(AssertUnwindSafe(|| -> Result<StreamCompletion, String> {
        let input = AnalysisInput::from_envelope_json_bytes(job.envelope.as_deref())
            .map_err(|e| e.to_string())?;
        let mut writer = AsyncCoalescingWriter::new(job.api, Arc::clone(&job.shared));
        if job.want_summary {
            let summary = job
                .engine
                .analyze_dual_to_compressed_writer(
                    &mut writer,
                    &input,
                    job.body.as_deref(),
                    job.opts.detail,
                    job.opts.compact,
                    job.opts.compression,
                )
                .map_err(|e| e.to_string())?;
            writer.flush_chunk().map_err(|e| e.to_string())?;
            Ok(StreamCompletion::Summary(Box::new(summary)))
        } else {
            job.engine
                .analyze_to_compressed_writer(
                    &mut writer,
                    &input,
                    job.body.as_deref(),
                    job.opts.detail,
                    job.opts.compact,
                    job.opts.compression,
                )
                .map_err(|e| e.to_string())?;
            writer.flush_chunk().map_err(|e| e.to_string())?;
            Ok(StreamCompletion::BytesWritten(writer.total_written))
        }
    }));
    let final_res = match outcome {
        Ok(res) => res,
        Err(_) => Err("internal panic caught on async stream worker thread".into()),
    };
    job.shared.finish_producer(job.api, final_res);
    let tsfn = job.shared.tsfn.load(Ordering::Acquire);
    if !tsfn.is_null() {
        // SAFETY: Releases producer's dedicated thread count on TSFN before OS thread exits.
        let _ = unsafe { (job.api.release_threadsafe_function)(tsfn, NAPI_TSFN_RELEASE) };
    }
}

#[expect(unsafe_code)]
pub(crate) unsafe extern "C" fn on_env_cleanup(arg: *mut c_void) {
    if arg.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Registered with `Arc::into_raw`; swap guarantees single reclamation.
        let shared_ref = unsafe { &*arg.cast::<StreamShared>() };
        shared_ref.abort_producer();
        let claimed = shared_ref
            .env_hook_ptr
            .swap(ptr::null_mut(), Ordering::AcqRel);
        if !claimed.is_null() {
            drop(unsafe { Arc::from_raw(claimed) });
        }
    }));
}
