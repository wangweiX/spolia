//! C-ABI POD structs, status codes, buffer ownership, and panic-guard helpers for `spolia-ffi`.
//!
//! Keeps raw pointer validation, zero-length null-safe slicing, and owned buffer reclamation
//! isolated from the exported C entry points in `lib.rs`.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use spolia::{
    CountingMode, HealthStatus, MediaBinaryOutcome, MediaBinaryStatus, MediaType, ReportHotSummary,
    SpoliaError, TokenCacheStats,
};

/// Return status code for all fallible `spolia-ffi` C-ABI functions.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpoliaStatus {
    /// Operation succeeded.
    Ok = 0,
    /// A required pointer argument was null or slice length exceeded `isize::MAX`.
    NullPtr = 1,
    /// A UTF-8 string argument (such as an endpoint path) contained invalid UTF-8.
    InvalidUtf8 = 2,
    /// Engine configuration JSON, envelope JSON, detail mode, or tokenizer setup was invalid.
    InvalidConfig = 3,
    /// JSON report serialization failed.
    Serialize = 4,
    /// An unexpected internal panic was caught at the FFI boundary.
    Panic = 5,
    /// Caller-supplied streaming writer callback returned a non-zero error code.
    Io = 6,
}

/// Owned byte buffer allocated by Rust and released via `spolia_byte_buf_free`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SpoliaByteBuf {
    /// Pointer to heap-allocated byte storage, or null when empty.
    pub ptr: *mut u8,
    /// Number of valid payload bytes starting at `ptr`.
    pub len: usize,
    /// Total allocated capacity in bytes.
    pub cap: usize,
}

impl SpoliaByteBuf {
    /// Returns an empty, null-backed buffer.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            ptr: ptr::null_mut(),
            len: 0,
            cap: 0,
        }
    }

    /// Converts an owned `Vec<u8>` into a C-ABI owned buffer.
    #[must_use]
    pub fn from_vec(mut vec: Vec<u8>) -> Self {
        if vec.capacity() == 0 {
            return Self::empty();
        }
        let ptr = vec.as_mut_ptr();
        let len = vec.len();
        let cap = vec.capacity();
        std::mem::forget(vec);
        Self { ptr, len, cap }
    }

    /// Reclaims buffer memory and resets fields to empty (idempotent on null/empty buffers).
    ///
    /// # Safety
    /// `self` must either be empty (`ptr == null` or `cap == 0`) or originate from [`Self::from_vec`].
    #[expect(unsafe_code)]
    pub unsafe fn free_in_place(&mut self) {
        if !self.ptr.is_null() && self.cap > 0 {
            // SAFETY: `(ptr, len, cap)` originated from `Vec<u8>` via `SpoliaByteBuf::from_vec`.
            let _ = unsafe { Vec::from_raw_parts(self.ptr, self.len, self.cap) };
        }
        *self = Self::empty();
    }
}

/// Point-in-time telemetry snapshot of a [`crate::SpoliaTokenCache`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SpoliaTokenCacheStats {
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
    /// Cache hit ratio in `[0.0, 1.0]`.
    pub hit_rate: f64,
}

impl From<TokenCacheStats> for SpoliaTokenCacheStats {
    fn from(stats: TokenCacheStats) -> Self {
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

/// Zero-heap-allocation POD hot-path telemetry summary matching `spolia::ReportHotSummary`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SpoliaHotSummary {
    /// Report schema version (`1`).
    pub schema_version: u32,
    /// `1` when request capability and wire payload are supported, `0` otherwise.
    pub supported: u8,
    /// Encoded `CountingMode` (`0`=calibrated, `1`=estimated, `2`=payload_missing,
    /// `3`=truncated, `4`=oversized, `5`=unsupported).
    pub counting_mode: u8,
    /// Encoded `HealthStatus` (`0`=none, `1`=healthy, `2`=warning, `3`=critical).
    pub health_status: u8,
    /// `1` when `completion_tokens` is present.
    pub has_completion_tokens: u8,
    /// `1` when `remaining_tokens` is present.
    pub has_remaining_tokens: u8,
    /// `1` when `window_usage_rate` is present.
    pub has_window_usage_rate: u8,
    /// `1` when `cache_hit_rate` is present.
    pub has_cache_hit_rate: u8,
    /// `1` when `reasoning_tokens` is present.
    pub has_reasoning_tokens: u8,
    /// `1` when `calibration_factor` is present.
    pub has_calibration_factor: u8,
    /// `1` when `context_window` is present.
    pub has_context_window: u8,
    /// Reserved alignment padding bytes (always zeroed).
    pub reserved: [u8; 2],
    /// Sanitized model context window when `has_context_window == 1`.
    pub context_window: u64,
    /// Total effective prompt tokens.
    pub prompt_tokens: u64,
    /// Completion/output tokens when `has_completion_tokens == 1`.
    pub completion_tokens: u64,
    /// Remaining context window tokens when `has_remaining_tokens == 1`.
    pub remaining_tokens: u64,
    /// Prefix-cache read tokens.
    pub cache_read_tokens: u64,
    /// Prefix-cache write tokens.
    pub cache_write_tokens: u64,
    /// Exclusive uncached new input tokens.
    pub new_input_tokens: u64,
    /// Output reasoning/thinking tokens when `has_reasoning_tokens == 1`.
    pub reasoning_tokens: u64,
    /// Context window utilization percentage when `has_window_usage_rate == 1`.
    pub window_usage_rate: f64,
    /// Prefix-cache hit rate percentage when `has_cache_hit_rate == 1`.
    pub cache_hit_rate: f64,
    /// Calibration factor when `has_calibration_factor == 1`.
    pub calibration_factor: f64,
    /// Per-category token totals `[system, tool, skill, file, tool_call, tool_result, message]`.
    pub category_tokens: [u64; 7],
    /// Number of aggregated context items.
    pub item_count: usize,
    /// Total number of extracted media descriptors.
    pub media_count: usize,
    /// NUL-terminated ASCII protocol identifier (empty string when degraded/unsupported).
    pub protocol: [u8; 32],
    /// NUL-terminated ASCII tokenizer identifier.
    pub tokenizer: [u8; 32],
}

impl SpoliaHotSummary {
    /// Projects a [`ReportHotSummary`] into a zero-heap C-ABI POD struct.
    #[must_use]
    pub fn from_hot_summary(src: &ReportHotSummary) -> Self {
        let mut protocol = [0u8; 32];
        if let Some(proto) = src.protocol.as_deref() {
            copy_nul_terminated(&mut protocol, proto.as_bytes());
        }
        let mut tokenizer = [0u8; 32];
        copy_nul_terminated(&mut tokenizer, src.tokenizer.as_bytes());

        Self {
            schema_version: src.schema_version,
            supported: u8::from(src.supported),
            counting_mode: encode_counting_mode(src.counting_mode),
            health_status: encode_health_status(src.health_status),
            has_completion_tokens: u8::from(src.completion_tokens.is_some()),
            has_remaining_tokens: u8::from(src.remaining_tokens.is_some()),
            has_window_usage_rate: u8::from(src.window_usage_rate.is_some()),
            has_cache_hit_rate: u8::from(src.cache_hit_rate.is_some()),
            has_reasoning_tokens: u8::from(src.reasoning_tokens.is_some()),
            has_calibration_factor: u8::from(src.calibration_factor.is_some()),
            has_context_window: u8::from(src.context_window.is_some()),
            reserved: [0u8; 2],
            context_window: src.context_window.unwrap_or(0),
            prompt_tokens: src.prompt_tokens,
            completion_tokens: src.completion_tokens.unwrap_or(0),
            remaining_tokens: src.remaining_tokens.unwrap_or(0),
            cache_read_tokens: src.cache_read_tokens,
            cache_write_tokens: src.cache_write_tokens,
            new_input_tokens: src.new_input_tokens,
            reasoning_tokens: src.reasoning_tokens.unwrap_or(0),
            window_usage_rate: src.window_usage_rate.unwrap_or(0.0),
            cache_hit_rate: src.cache_hit_rate.unwrap_or(0.0),
            calibration_factor: src.calibration_factor.unwrap_or(0.0),
            category_tokens: src.category_tokens,
            item_count: src.item_count,
            media_count: src.media_count,
            protocol,
            tokenizer,
        }
    }
}

/// C-ABI result struct for `spolia_engine_extract_media_bytes`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SpoliaMediaOutcome {
    /// Encoded `MediaBinaryStatus` (`0`=ok, `1`=not_found, `2`=payload_missing,
    /// `3`=truncated, `4`=oversized, `5`=unsupported, `6`=corrupted).
    pub status: u8,
    /// `1` when `media` payload is present (`status == 0`), `0` otherwise.
    pub has_media: u8,
    /// Encoded `MediaType` (`0`=image, `1`=audio, `2`=video, `3`=document).
    pub media_type: u8,
    /// Reserved alignment padding byte.
    pub reserved: u8,
    /// Zero-based inline media slot index.
    pub slot: usize,
    /// NUL-terminated validated MIME type string.
    pub mime_type: [u8; 64],
    /// Raw decoded attachment bytes (released via `spolia_media_outcome_free`).
    pub data: SpoliaByteBuf,
}

impl SpoliaMediaOutcome {
    /// Converts a [`MediaBinaryOutcome`] into its C-ABI representation.
    #[must_use]
    pub fn from_outcome(outcome: MediaBinaryOutcome) -> Self {
        let status = encode_media_status(outcome.status);
        let Some(media) = outcome.media else {
            return Self {
                status,
                has_media: 0,
                media_type: 0,
                reserved: 0,
                slot: 0,
                mime_type: [0u8; 64],
                data: SpoliaByteBuf::empty(),
            };
        };
        let mut mime_type = [0u8; 64];
        copy_nul_terminated(&mut mime_type, media.mime_type.as_bytes());
        Self {
            status,
            has_media: 1,
            media_type: encode_media_type(media.media_type),
            reserved: 0,
            slot: media.slot,
            mime_type,
            data: SpoliaByteBuf::from_vec(media.data),
        }
    }
}

pub(crate) fn copy_nul_terminated<const N: usize>(dst: &mut [u8; N], src: &[u8]) {
    dst.fill(0);
    let max_copy = N.saturating_sub(1).min(src.len());
    dst[..max_copy].copy_from_slice(&src[..max_copy]);
}

const fn encode_counting_mode(mode: CountingMode) -> u8 {
    match mode {
        CountingMode::Calibrated => 0,
        CountingMode::Estimated => 1,
        CountingMode::PayloadMissing => 2,
        CountingMode::Truncated => 3,
        CountingMode::Oversized => 4,
        CountingMode::Unsupported => 5,
        _ => 5,
    }
}

const fn encode_health_status(status: Option<HealthStatus>) -> u8 {
    match status {
        None => 0,
        Some(HealthStatus::Healthy) => 1,
        Some(HealthStatus::Warning) => 2,
        Some(HealthStatus::Critical) => 3,
        Some(_) => 0,
    }
}

const fn encode_media_status(status: MediaBinaryStatus) -> u8 {
    match status {
        MediaBinaryStatus::Ok => 0,
        MediaBinaryStatus::NotFound => 1,
        MediaBinaryStatus::PayloadMissing => 2,
        MediaBinaryStatus::Truncated => 3,
        MediaBinaryStatus::Oversized => 4,
        MediaBinaryStatus::Unsupported => 5,
        MediaBinaryStatus::Corrupted => 6,
        _ => 5,
    }
}

const fn encode_media_type(kind: MediaType) -> u8 {
    match kind {
        MediaType::Image => 0,
        MediaType::Audio => 1,
        MediaType::Video => 2,
        MediaType::Document => 3,
        _ => 3,
    }
}

/// Safely borrows a caller-owned byte buffer where `(NULL, 0)` maps to `&[]`.
///
/// # Safety
/// When `len > 0`, `ptr` must be valid for reads of `len` bytes for lifetime `'a`.
#[expect(unsafe_code)]
pub(crate) unsafe fn slice_from_ffi<'a>(
    ptr: *const u8,
    len: usize,
) -> Result<&'a [u8], SpoliaStatus> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() || len > isize::MAX as usize {
        return Err(SpoliaStatus::NullPtr);
    }
    // SAFETY: Caller guarantees `ptr` is readable for `len` bytes and non-null check passed.
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

/// Writes an error message into optional `out_error` without leaking prior uninitialized memory.
///
/// # Safety
/// When non-null, `out_error` must be valid for writes.
#[expect(unsafe_code)]
pub(crate) unsafe fn write_error(out_error: *mut SpoliaByteBuf, msg: impl Into<String>) {
    if !out_error.is_null() {
        let buf = SpoliaByteBuf::from_vec(msg.into().into_bytes());
        // SAFETY: Caller guarantees `out_error` is a valid writable pointer when non-null.
        unsafe { out_error.write(buf) };
    }
}

/// Clears optional `out_error` to an empty buffer before executing an FFI entry point.
///
/// # Safety
/// When non-null, `out_error` must be valid for writes.
#[expect(unsafe_code)]
pub(crate) unsafe fn clear_error(out_error: *mut SpoliaByteBuf) {
    if !out_error.is_null() {
        // SAFETY: Caller guarantees `out_error` is valid for writes when non-null.
        unsafe { out_error.write(SpoliaByteBuf::empty()) };
    }
}

/// Maps a [`SpoliaError`] into a `(SpoliaStatus, String)` pair.
pub(crate) fn map_spolia_error(err: SpoliaError) -> (SpoliaStatus, String) {
    let msg = err.to_string();
    let status = if msg.starts_with("failed to serialize report") {
        SpoliaStatus::Serialize
    } else {
        SpoliaStatus::InvalidConfig
    };
    (status, msg)
}

/// Executes an FFI closure inside `catch_unwind`, converting panics into [`SpoliaStatus::Panic`].
///
/// # Safety
/// When non-null, `out_error` must be valid for writes.
#[expect(unsafe_code)]
pub(crate) unsafe fn ffi_guard<F>(out_error: *mut SpoliaByteBuf, body: F) -> SpoliaStatus
where
    F: FnOnce() -> Result<(), (SpoliaStatus, String)>,
{
    // SAFETY: Caller guarantees `out_error` is valid for writes when non-null.
    unsafe { clear_error(out_error) };
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(())) => SpoliaStatus::Ok,
        Ok(Err((status, msg))) => {
            // SAFETY: Caller guarantees `out_error` is valid for writes when non-null.
            unsafe { write_error(out_error, msg) };
            status
        }
        Err(_) => {
            // SAFETY: Caller guarantees `out_error` is valid for writes when non-null.
            unsafe { write_error(out_error, "internal panic caught at spolia-ffi boundary") };
            SpoliaStatus::Panic
        }
    }
}
