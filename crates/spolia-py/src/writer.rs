//! Safe `#![forbid(unsafe_code)]` Python binary writer adapter for GIL-detached streaming.
//!
//! Bridges `spolia::Engine::analyze_to_writer` / `analyze_dual_to_writer` directly to any Python
//! binary file-like object (`.write(bytes)`) or `Callable[[bytes], object]` in bounded `1 MiB`
//! chunks while keeping Stage-0..Stage-6 CPU work completely GIL-free.

use std::io::{self, Write};

use pyo3::exceptions::{PyOSError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use spolia::SpoliaError;

use crate::types::spolia_err_to_py;

const PY_STREAM_CHUNK_BYTES: usize = 1024 * 1024;

pub(crate) enum StreamCallError {
    Spolia(SpoliaError),
    Io(io::Error),
}

/// Safe `std::io::Write` sink targeting a Python `.write(bytes)` method or `callable(bytes)`.
pub(crate) struct PyBinaryWriter {
    write_fn: Py<PyAny>,
    is_method: bool,
    bytes_written: usize,
    py_err: Option<PyErr>,
}

impl PyBinaryWriter {
    /// Resolves and validates a Python writer object or callable while holding the GIL.
    pub(crate) fn from_bound(writer: &Bound<'_, PyAny>) -> PyResult<Self> {
        if writer.is_none() {
            return Err(PyTypeError::new_err(
                "writer must be a binary file-like object with .write(bytes) or a callable(bytes)",
            ));
        }
        if let Ok(meth) = writer.getattr("write") {
            if !meth.is_callable() {
                return Err(PyTypeError::new_err(
                    "writer.write attribute must be callable",
                ));
            }
            return Ok(Self {
                write_fn: meth.unbind(),
                is_method: true,
                bytes_written: 0,
                py_err: None,
            });
        }
        if writer.is_callable() {
            return Ok(Self {
                write_fn: writer.clone().unbind(),
                is_method: false,
                bytes_written: 0,
                py_err: None,
            });
        }
        Err(PyTypeError::new_err(
            "writer must be a binary file-like object with .write(bytes) or a callable(bytes)",
        ))
    }

    #[inline]
    pub(crate) const fn bytes_written(&self) -> usize {
        self.bytes_written
    }

    #[inline]
    pub(crate) fn take_py_err(&mut self) -> Option<PyErr> {
        self.py_err.take()
    }
}

impl Write for PyBinaryWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        for part in buf.chunks(PY_STREAM_CHUNK_BYTES) {
            Python::attach(|py| -> io::Result<()> {
                let mut offset = 0usize;
                while offset < part.len() {
                    let rem = &part[offset..];
                    let py_bytes = PyBytes::new(py, rem);
                    let ret = match self.write_fn.call1(py, (py_bytes,)) {
                        Ok(val) => val,
                        Err(err) => {
                            self.py_err = Some(err);
                            return Err(io::Error::other("python writer raised an exception"));
                        }
                    };
                    let bound = ret.bind(py);
                    if self.is_method && !bound.is_none() {
                        let written: usize = match bound.extract() {
                            Ok(n) => n,
                            Err(err) => {
                                self.py_err = Some(err);
                                return Err(io::Error::other(
                                    "python writer.write() must return int or None",
                                ));
                            }
                        };
                        if written == 0 {
                            return Err(io::Error::new(
                                io::ErrorKind::WriteZero,
                                "python writer.write() returned 0 bytes written",
                            ));
                        }
                        offset += written.min(rem.len());
                    } else {
                        offset = part.len();
                    }
                }
                Ok(())
            })?;
        }
        self.bytes_written = self.bytes_written.saturating_add(buf.len());
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Converts a detached streaming result back into a Python result, prioritizing exact `PyErr`.
pub(crate) fn finish_stream_result<T>(
    res: Result<T, StreamCallError>,
    py_err: Option<PyErr>,
) -> PyResult<T> {
    if let Some(err) = py_err {
        return Err(err);
    }
    match res {
        Ok(val) => Ok(val),
        Err(StreamCallError::Spolia(err)) => Err(spolia_err_to_py(err)),
        Err(StreamCallError::Io(err)) => Err(PyOSError::new_err(err.to_string())),
    }
}
