"""Native asyncio support and bounded-backpressure async streaming for spolia."""

from __future__ import annotations

import asyncio
import atexit
import inspect
import io
from collections.abc import Callable, Coroutine
from concurrent.futures import Executor
from functools import partial
from types import TracebackType
from typing import Any, Literal, TypeVar

from .spolia_py import (
    DualAnalysis,
    Engine as _NativeEngine,
    HotSummary,
    MediaOutcome,
    _NativeAsyncStream,
    _shutdown_async_streams,
    _validate_compression,
)

Payload = bytes | bytearray | str
CompressionFormat = Literal["none", "gzip", "zlib", "deflate"]
_T = TypeVar("_T")

_TAG_PENDING = 0
_TAG_CHUNK = 1
_TAG_DONE = 2
_TAG_CLOSED = 3

atexit.register(_shutdown_async_streams)


def _prepare_async_payload(payload: object) -> bytes | str | None:
    if payload is None or isinstance(payload, (bytes, str)):
        return payload
    if isinstance(payload, bytearray):
        return bytes(payload)
    raise TypeError("expected bytes, bytearray, str, or None")


def _resolve_executor(
    engine_default: Executor | None,
    override: Executor | None,
) -> Executor | None:
    chosen = engine_default if override is None else override
    if chosen is not None and not callable(getattr(chosen, "submit", None)):
        raise TypeError(
            "executor must be a concurrent.futures.Executor with a callable .submit() or None"
        )
    return chosen


def _resolve_async_writer(
    writer: object,
) -> tuple[Callable[[bytes], object], bool, Callable[[], object] | None]:
    if writer is None or isinstance(writer, io.TextIOBase):
        raise TypeError(
            "writer must be a binary writable object with .write(bytes) or a callable(bytes)"
        )
    write_attr = getattr(writer, "write", None)
    if write_attr is not None:
        if not callable(write_attr):
            raise TypeError("writer.write attribute must be callable")
        drain_attr = getattr(writer, "drain", None)
        drain_fn = drain_attr if callable(drain_attr) else None
        return write_attr, True, drain_fn
    if callable(writer):
        return writer, False, None
    raise TypeError(
        "writer must be a binary writable object with .write(bytes) or a callable(bytes)"
    )


async def _dispatch_to_executor(
    executor: Executor | None,
    fn: Callable[[], _T],
) -> _T:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(executor, fn)


class AnalyzeAsyncStream:
    """Bounded-backpressure async byte stream (`<= 4 MiB` buffer) over canonical Schema v1 JSON."""

    __module__ = "spolia"

    def __init__(
        self,
        engine: _NativeEngine,
        body: Payload | None = None,
        envelope_json: Payload | None = None,
        *,
        summary_only: bool | None = None,
        compact: bool = True,
        compression: CompressionFormat | None = None,
        compression_level: int | None = None,
    ) -> None:
        if not isinstance(engine, _NativeEngine):
            raise TypeError("engine must be a spolia.Engine instance")
        if summary_only is not None and not isinstance(summary_only, bool):
            raise TypeError("summary_only must be a bool or None")
        if not isinstance(compact, bool):
            raise TypeError("compact must be a bool")
        self._snap_body: bytes | str | None = _prepare_async_payload(body)
        self._snap_env: bytes | str | None = _prepare_async_payload(envelope_json)
        _validate_compression(compression, compression_level)

        self._engine = engine
        self._summary_only = summary_only
        self._compact = compact
        self._compression = compression
        self._compression_level = compression_level

        self._loop: asyncio.AbstractEventLoop | None = None
        self._native: _NativeAsyncStream | None = None
        self._waiter: asyncio.Future[None] | None = None
        self._summary: HotSummary | None = None
        self._terminal_err: BaseException | None = None
        self._summary_waiters: list[asyncio.Future[HotSummary]] = []
        self._done = False
        self._closed = False
        self._anext_active = False
        self._bytes_written = 0

    def _on_producer_wake(self) -> None:
        waiter = self._waiter
        if waiter is not None and not waiter.done():
            self._waiter = None
            waiter.set_result(None)

    def _ensure_started(self) -> tuple[asyncio.AbstractEventLoop, _NativeAsyncStream]:
        loop = asyncio.get_running_loop()
        if self._native is not None:
            if self._loop is not loop:
                raise RuntimeError(
                    "AnalyzeAsyncStream cannot be awaited across different event loops"
                )
            return loop, self._native
        native = self._engine._open_async_stream(
            loop.call_soon_threadsafe,
            self._on_producer_wake,
            self._snap_body,
            self._snap_env,
            summary_only=self._summary_only,
            compact=self._compact,
            compression=self._compression,
            compression_level=self._compression_level,
        )
        self._loop = loop
        self._native = native
        self._snap_body = None
        self._snap_env = None
        return loop, native

    def _resolve_summary_waiters(self, summary: HotSummary) -> None:
        waiters = self._summary_waiters
        self._summary_waiters = []
        for fut in waiters:
            if not fut.done():
                fut.set_result(summary)

    def _reject_summary_waiters(self, exc: BaseException) -> None:
        waiters = self._summary_waiters
        self._summary_waiters = []
        for fut in waiters:
            if not fut.done():
                fut.set_exception(exc)

    def __aiter__(self) -> AnalyzeAsyncStream:
        return self

    async def __anext__(self) -> bytes:
        if self._done or self._closed:
            raise StopAsyncIteration
        if self._anext_active:
            raise RuntimeError(
                "concurrent __anext__ calls on AnalyzeAsyncStream are not supported"
            )
        loop, native = self._ensure_started()
        self._anext_active = True
        try:
            while True:
                waiter = loop.create_future()
                self._waiter = waiter
                try:
                    tag, payload = native.poll_or_arm()
                except BaseException as exc:
                    self._waiter = None
                    self._done = True
                    self._closed = True
                    self._bytes_written = native.bytes_written
                    self._terminal_err = exc
                    self._reject_summary_waiters(exc)
                    raise
                if tag == _TAG_CHUNK:
                    self._waiter = None
                    self._bytes_written = native.bytes_written
                    return payload
                if tag == _TAG_DONE:
                    self._waiter = None
                    self._done = True
                    self._closed = True
                    self._bytes_written = native.bytes_written
                    self._summary = payload
                    self._resolve_summary_waiters(payload)
                    raise StopAsyncIteration
                if tag == _TAG_CLOSED:
                    self._waiter = None
                    self._done = True
                    self._closed = True
                    self._bytes_written = native.bytes_written
                    raise StopAsyncIteration
                try:
                    await waiter
                except BaseException:
                    self.close()
                    raise
        finally:
            self._waiter = None
            self._anext_active = False

    @property
    def summary(self) -> HotSummary | None:
        """Zero-parse HotSummary populated once the stream finishes naturally."""
        return self._summary

    @property
    def bytes_written(self) -> int:
        """Total bytes yielded from the stream so far."""
        if self._native is not None:
            return self._native.bytes_written
        return self._bytes_written

    @property
    def closed(self) -> bool:
        """True once the stream has completed, failed, or been closed."""
        return self._closed

    async def wait_summary(self) -> HotSummary:
        """Awaits stream completion and returns the zero-parse HotSummary."""
        if self._summary is not None:
            return self._summary
        if self._terminal_err is not None:
            raise self._terminal_err
        if self._closed:
            raise RuntimeError("AnalyzeAsyncStream closed before completion")
        loop, _ = self._ensure_started()
        fut: asyncio.Future[HotSummary] = loop.create_future()
        self._summary_waiters.append(fut)
        return await fut

    def close(self) -> None:
        """Immediately aborts the producer thread and marks the stream closed."""
        was_closed = self._closed
        self._closed = True
        self._snap_body = None
        self._snap_env = None
        native = self._native
        if native is not None:
            native.abort()
            self._bytes_written = native.bytes_written
        waiter = self._waiter
        self._waiter = None
        if waiter is not None and not waiter.done():
            waiter.cancel()
        if not was_closed and self._summary is None and self._terminal_err is None:
            self._reject_summary_waiters(
                RuntimeError("AnalyzeAsyncStream closed before completion")
            )

    async def aclose(self) -> None:
        """Aborts the producer thread and awaits detached thread teardown without blocking the loop."""
        self.close()
        native = self._native
        if native is not None and not native.is_finished():
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, native.join_detached)

    async def __aenter__(self) -> AnalyzeAsyncStream:
        if not self._closed and not self._done:
            self._ensure_started()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()


async def _drive_async_writer(
    stream: AnalyzeAsyncStream,
    write_fn: Callable[[bytes], object],
    is_method: bool,
    drain_fn: Callable[[], object] | None,
    want_summary: bool,
) -> Any:
    async with stream:
        async for chunk in stream:
            if not chunk:
                continue
            if is_method:
                offset = 0
                total = len(chunk)
                while offset < total:
                    part = chunk if offset == 0 else chunk[offset:]
                    ret = write_fn(part)
                    if inspect.isawaitable(ret):
                        ret = await ret
                    if ret is None:
                        offset = total
                    else:
                        if isinstance(ret, bool) or not isinstance(ret, int):
                            raise TypeError("python writer.write() must return int or None")
                        if ret <= 0:
                            raise OSError("python writer.write() returned 0 bytes written")
                        offset += min(ret, total - offset)
                    if drain_fn is not None:
                        drain_res = drain_fn()
                        if inspect.isawaitable(drain_res):
                            await drain_res
            else:
                ret = write_fn(chunk)
                if inspect.isawaitable(ret):
                    await ret
        if want_summary:
            return await stream.wait_summary()
        return stream.bytes_written


class Engine(_NativeEngine):
    """Thread-safe, zero-I/O LLM context analysis engine supporting sync and asyncio APIs."""

    __slots__ = ()
    __module__ = "spolia"

    def analyze_dual_async(
        self,
        body: Payload | None = None,
        envelope_json: Payload | None = None,
        *,
        summary_only: bool | None = None,
        compact: bool = True,
        compression: CompressionFormat | None = None,
        compression_level: int | None = None,
        executor: Executor | None = None,
    ) -> Coroutine[Any, Any, DualAnalysis]:
        snap_body = _prepare_async_payload(body)
        snap_env = _prepare_async_payload(envelope_json)
        chosen = _resolve_executor(self.async_executor, executor)
        return _dispatch_to_executor(
            chosen,
            partial(
                self.analyze_dual,
                snap_body,
                snap_env,
                summary_only=summary_only,
                compact=compact,
                compression=compression,
                compression_level=compression_level,
            ),
        )

    def analyze_json_bytes_async(
        self,
        body: Payload | None = None,
        envelope_json: Payload | None = None,
        *,
        summary_only: bool | None = None,
        compact: bool = True,
        compression: CompressionFormat | None = None,
        compression_level: int | None = None,
        executor: Executor | None = None,
    ) -> Coroutine[Any, Any, bytes]:
        snap_body = _prepare_async_payload(body)
        snap_env = _prepare_async_payload(envelope_json)
        chosen = _resolve_executor(self.async_executor, executor)
        return _dispatch_to_executor(
            chosen,
            partial(
                self.analyze_json_bytes,
                snap_body,
                snap_env,
                summary_only=summary_only,
                compact=compact,
                compression=compression,
                compression_level=compression_level,
            ),
        )

    def analyze_json_async(
        self,
        body: Payload | None = None,
        envelope_json: Payload | None = None,
        *,
        summary_only: bool | None = None,
        compact: bool = True,
        executor: Executor | None = None,
    ) -> Coroutine[Any, Any, str]:
        snap_body = _prepare_async_payload(body)
        snap_env = _prepare_async_payload(envelope_json)
        chosen = _resolve_executor(self.async_executor, executor)
        return _dispatch_to_executor(
            chosen,
            partial(
                self.analyze_json,
                snap_body,
                snap_env,
                summary_only=summary_only,
                compact=compact,
            ),
        )

    def analyze_hot_summary_async(
        self,
        body: Payload | None = None,
        envelope_json: Payload | None = None,
        *,
        executor: Executor | None = None,
    ) -> Coroutine[Any, Any, HotSummary]:
        snap_body = _prepare_async_payload(body)
        snap_env = _prepare_async_payload(envelope_json)
        chosen = _resolve_executor(self.async_executor, executor)
        return _dispatch_to_executor(
            chosen,
            partial(self.analyze_hot_summary, snap_body, snap_env),
        )

    def extract_media_binary_async(
        self,
        body: Payload | None = None,
        slot: int = 0,
        endpoint: str | None = None,
        *,
        executor: Executor | None = None,
    ) -> Coroutine[Any, Any, MediaOutcome]:
        snap_body = _prepare_async_payload(body)
        chosen = _resolve_executor(self.async_executor, executor)
        return _dispatch_to_executor(
            chosen,
            partial(self.extract_media_binary, snap_body, slot, endpoint),
        )

    def analyze_stream_async(
        self,
        body: Payload | None = None,
        envelope_json: Payload | None = None,
        *,
        summary_only: bool | None = None,
        compact: bool = True,
        compression: CompressionFormat | None = None,
        compression_level: int | None = None,
    ) -> AnalyzeAsyncStream:
        return AnalyzeAsyncStream(
            self,
            body,
            envelope_json,
            summary_only=summary_only,
            compact=compact,
            compression=compression,
            compression_level=compression_level,
        )

    def analyze_to_writer_async(
        self,
        writer: object,
        body: Payload | None = None,
        envelope_json: Payload | None = None,
        *,
        summary_only: bool | None = None,
        compact: bool = True,
        compression: CompressionFormat | None = None,
        compression_level: int | None = None,
    ) -> Coroutine[Any, Any, int]:
        write_fn, is_method, drain_fn = _resolve_async_writer(writer)
        stream = self.analyze_stream_async(
            body,
            envelope_json,
            summary_only=summary_only,
            compact=compact,
            compression=compression,
            compression_level=compression_level,
        )
        return _drive_async_writer(stream, write_fn, is_method, drain_fn, False)

    def analyze_dual_to_writer_async(
        self,
        writer: object,
        body: Payload | None = None,
        envelope_json: Payload | None = None,
        *,
        summary_only: bool | None = None,
        compact: bool = True,
        compression: CompressionFormat | None = None,
        compression_level: int | None = None,
    ) -> Coroutine[Any, Any, HotSummary]:
        write_fn, is_method, drain_fn = _resolve_async_writer(writer)
        stream = self.analyze_stream_async(
            body,
            envelope_json,
            summary_only=summary_only,
            compact=compact,
            compression=compression,
            compression_level=compression_level,
        )
        return _drive_async_writer(stream, write_fn, is_method, drain_fn, True)
