from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import Executor
from types import TracebackType
from typing import Literal, Optional, Protocol, Union

Payload = Union[bytes, bytearray, str]
CompressionFormat = Literal["none", "gzip", "zlib", "deflate"]

class SupportsWriteBytes(Protocol):
    def write(self, data: bytes, /) -> object: ...

class SupportsAsyncWriteBytes(Protocol):
    def write(self, data: bytes, /) -> Union[object, Awaitable[object]]: ...

class SupportsDrainableWriteBytes(Protocol):
    def write(self, data: bytes, /) -> Union[object, Awaitable[object]]: ...
    def drain(self) -> Union[object, Awaitable[object]]: ...

ChunkWriter = Union[SupportsWriteBytes, Callable[[bytes], object]]
AsyncChunkWriter = Union[
    SupportsWriteBytes,
    SupportsAsyncWriteBytes,
    SupportsDrainableWriteBytes,
    Callable[[bytes], Union[object, Awaitable[object]]],
]

SCHEMA_VERSION: int

class TokenCacheStats:
    @property
    def hits(self) -> int: ...
    @property
    def misses(self) -> int: ...
    @property
    def bypassed(self) -> int: ...
    @property
    def evictions(self) -> int: ...
    @property
    def entries(self) -> int: ...
    @property
    def capacity(self) -> int: ...
    @property
    def hit_rate(self) -> float: ...

class TokenCache:
    def __init__(self, max_entries: int = 16384) -> None: ...
    def stats(self) -> TokenCacheStats: ...
    def clear(self) -> None: ...
    @property
    def capacity(self) -> int: ...
    @property
    def len(self) -> int: ...
    def is_empty(self) -> bool: ...
    def __len__(self) -> int: ...

class BoundedParallelExecutor:
    def __init__(self, max_concurrent_workers: int) -> None: ...
    @property
    def max_concurrent_workers(self) -> int: ...
    @property
    def active_workers(self) -> int: ...

class HotSummary:
    @property
    def schema_version(self) -> int: ...
    @property
    def supported(self) -> bool: ...
    @property
    def unsupported_reason(self) -> Optional[str]: ...
    @property
    def counting_mode(self) -> str: ...
    @property
    def protocol(self) -> Optional[str]: ...
    @property
    def tokenizer(self) -> str: ...
    @property
    def detected_harnesses(self) -> list[str]: ...
    @property
    def calibration_factor(self) -> Optional[float]: ...
    @property
    def context_window(self) -> Optional[int]: ...
    @property
    def prompt_tokens(self) -> int: ...
    @property
    def completion_tokens(self) -> Optional[int]: ...
    @property
    def remaining_tokens(self) -> Optional[int]: ...
    @property
    def window_usage_rate(self) -> Optional[float]: ...
    @property
    def health_status(self) -> Optional[str]: ...
    @property
    def cache_read_tokens(self) -> int: ...
    @property
    def cache_write_tokens(self) -> int: ...
    @property
    def new_input_tokens(self) -> int: ...
    @property
    def cache_hit_rate(self) -> Optional[float]: ...
    @property
    def reasoning_tokens(self) -> Optional[int]: ...
    @property
    def category_tokens(self) -> list[int]: ...
    @property
    def item_count(self) -> int: ...
    @property
    def media_count(self) -> int: ...
    def category_map(self) -> dict[str, int]: ...

class DualAnalysis:
    @property
    def json_bytes(self) -> bytes: ...
    @property
    def summary(self) -> HotSummary: ...
    def json_str(self) -> str: ...

class MediaOutcome:
    @property
    def status(self) -> str: ...
    @property
    def slot(self) -> Optional[int]: ...
    @property
    def media_type(self) -> Optional[str]: ...
    @property
    def mime_type(self) -> Optional[str]: ...
    @property
    def data(self) -> Optional[bytes]: ...

class AnalyzeAsyncStream(AsyncIterator[bytes]):
    def __aiter__(self) -> AnalyzeAsyncStream: ...
    async def __anext__(self) -> bytes: ...
    async def __aenter__(self) -> AnalyzeAsyncStream: ...
    async def __aexit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> None: ...
    @property
    def summary(self) -> Optional[HotSummary]: ...
    @property
    def bytes_written(self) -> int: ...
    @property
    def closed(self) -> bool: ...
    async def wait_summary(self) -> HotSummary: ...
    def close(self) -> None: ...
    async def aclose(self) -> None: ...

class Engine:
    def __init__(
        self,
        config_json: Optional[Payload] = None,
        *,
        token_cache: Optional[TokenCache] = None,
        parallel_executor: Optional[BoundedParallelExecutor] = None,
        async_executor: Optional[Executor] = None,
    ) -> None: ...
    @property
    def async_executor(self) -> Optional[Executor]: ...
    def has_token_cache(self) -> bool: ...
    def protocol_ids(self) -> list[str]: ...
    def analyze_dual(
        self,
        body: Optional[Payload] = None,
        envelope_json: Optional[Payload] = None,
        *,
        summary_only: Optional[bool] = None,
        compact: bool = True,
        compression: Optional[CompressionFormat] = None,
        compression_level: Optional[int] = None,
    ) -> DualAnalysis: ...
    async def analyze_dual_async(
        self,
        body: Optional[Payload] = None,
        envelope_json: Optional[Payload] = None,
        *,
        summary_only: Optional[bool] = None,
        compact: bool = True,
        compression: Optional[CompressionFormat] = None,
        compression_level: Optional[int] = None,
        executor: Optional[Executor] = None,
    ) -> DualAnalysis: ...
    def analyze_json_bytes(
        self,
        body: Optional[Payload] = None,
        envelope_json: Optional[Payload] = None,
        *,
        summary_only: Optional[bool] = None,
        compact: bool = True,
        compression: Optional[CompressionFormat] = None,
        compression_level: Optional[int] = None,
    ) -> bytes: ...
    async def analyze_json_bytes_async(
        self,
        body: Optional[Payload] = None,
        envelope_json: Optional[Payload] = None,
        *,
        summary_only: Optional[bool] = None,
        compact: bool = True,
        compression: Optional[CompressionFormat] = None,
        compression_level: Optional[int] = None,
        executor: Optional[Executor] = None,
    ) -> bytes: ...
    def analyze_json(
        self,
        body: Optional[Payload] = None,
        envelope_json: Optional[Payload] = None,
        *,
        summary_only: Optional[bool] = None,
        compact: bool = True,
    ) -> str: ...
    async def analyze_json_async(
        self,
        body: Optional[Payload] = None,
        envelope_json: Optional[Payload] = None,
        *,
        summary_only: Optional[bool] = None,
        compact: bool = True,
        executor: Optional[Executor] = None,
    ) -> str: ...
    def analyze_hot_summary(
        self,
        body: Optional[Payload] = None,
        envelope_json: Optional[Payload] = None,
    ) -> HotSummary: ...
    async def analyze_hot_summary_async(
        self,
        body: Optional[Payload] = None,
        envelope_json: Optional[Payload] = None,
        *,
        executor: Optional[Executor] = None,
    ) -> HotSummary: ...
    def analyze_to_writer(
        self,
        writer: ChunkWriter,
        body: Optional[Payload] = None,
        envelope_json: Optional[Payload] = None,
        *,
        summary_only: Optional[bool] = None,
        compact: bool = True,
        compression: Optional[CompressionFormat] = None,
        compression_level: Optional[int] = None,
    ) -> int: ...
    async def analyze_to_writer_async(
        self,
        writer: AsyncChunkWriter,
        body: Optional[Payload] = None,
        envelope_json: Optional[Payload] = None,
        *,
        summary_only: Optional[bool] = None,
        compact: bool = True,
        compression: Optional[CompressionFormat] = None,
        compression_level: Optional[int] = None,
    ) -> int: ...
    def analyze_dual_to_writer(
        self,
        writer: ChunkWriter,
        body: Optional[Payload] = None,
        envelope_json: Optional[Payload] = None,
        *,
        summary_only: Optional[bool] = None,
        compact: bool = True,
        compression: Optional[CompressionFormat] = None,
        compression_level: Optional[int] = None,
    ) -> HotSummary: ...
    async def analyze_dual_to_writer_async(
        self,
        writer: AsyncChunkWriter,
        body: Optional[Payload] = None,
        envelope_json: Optional[Payload] = None,
        *,
        summary_only: Optional[bool] = None,
        compact: bool = True,
        compression: Optional[CompressionFormat] = None,
        compression_level: Optional[int] = None,
    ) -> HotSummary: ...
    def analyze_stream_async(
        self,
        body: Optional[Payload] = None,
        envelope_json: Optional[Payload] = None,
        *,
        summary_only: Optional[bool] = None,
        compact: bool = True,
        compression: Optional[CompressionFormat] = None,
        compression_level: Optional[int] = None,
    ) -> AnalyzeAsyncStream: ...
    def extract_media_binary(
        self,
        body: Optional[Payload] = None,
        slot: int = 0,
        endpoint: Optional[str] = None,
    ) -> MediaOutcome: ...
    async def extract_media_binary_async(
        self,
        body: Optional[Payload] = None,
        slot: int = 0,
        endpoint: Optional[str] = None,
        *,
        executor: Optional[Executor] = None,
    ) -> MediaOutcome: ...
