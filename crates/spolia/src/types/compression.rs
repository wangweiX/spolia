//! Streaming output compression codecs and validated compression level options.
//!
//! Pure domain value types shared across the zero-I/O streaming JSON pipeline, CLI, and bindings.

use std::path::Path;

use serde::{Deserialize, Deserializer, Serialize};

/// Default DEFLATE/gzip/zlib compression level (`6`, balanced throughput and compression ratio).
pub const DEFAULT_COMPRESSION_LEVEL: u32 = 6;

/// Maximum supported DEFLATE/gzip/zlib compression level (`9`).
pub const MAX_COMPRESSION_LEVEL: u32 = 9;

/// Supported pure-Rust zero-copy streaming compression codecs for emitted Schema v1 JSON reports.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamCompression {
    /// Emit raw uncompressed UTF-8 JSON (default).
    #[default]
    None,
    /// Wrap streamed UTF-8 JSON in RFC 1952 `gzip` framing (CRC32 + ISIZE trailer).
    Gzip,
    /// Wrap streamed UTF-8 JSON in RFC 1950 `zlib` framing (Adler-32 trailer).
    Zlib,
    /// Wrap streamed UTF-8 JSON in raw RFC 1951 `deflate` framing.
    Deflate,
}

impl StreamCompression {
    /// Returns the canonical lowercase codec identifier (`"none"`, `"gzip"`, `"zlib"`, `"deflate"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Gzip => "gzip",
            Self::Zlib => "zlib",
            Self::Deflate => "deflate",
        }
    }

    /// Returns `true` when this codec applies stream compression (`Gzip`, `Zlib`, or `Deflate`).
    #[must_use]
    pub const fn is_compressed(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Returns the corresponding HTTP `Content-Encoding` header value, if compressed.
    #[must_use]
    pub const fn content_encoding(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::Gzip => Some("gzip"),
            Self::Zlib | Self::Deflate => Some("deflate"),
        }
    }

    /// Parses a case-insensitive ASCII codec name (`none`, `identity`, `gzip`, `gz`, `zlib`, `zz`, `deflate`).
    #[must_use]
    pub fn parse_ascii(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("identity") {
            Some(Self::None)
        } else if trimmed.eq_ignore_ascii_case("gzip") || trimmed.eq_ignore_ascii_case("gz") {
            Some(Self::Gzip)
        } else if trimmed.eq_ignore_ascii_case("zlib") || trimmed.eq_ignore_ascii_case("zz") {
            Some(Self::Zlib)
        } else if trimmed.eq_ignore_ascii_case("deflate") {
            Some(Self::Deflate)
        } else {
            None
        }
    }

    /// Infers a streaming compression codec purely from a path's file extension without I/O.
    #[must_use]
    pub fn from_path_extension(path: &Path) -> Self {
        let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
            return Self::None;
        };
        if ext.eq_ignore_ascii_case("gz") || ext.eq_ignore_ascii_case("gzip") {
            Self::Gzip
        } else if ext.eq_ignore_ascii_case("zz") || ext.eq_ignore_ascii_case("zlib") {
            Self::Zlib
        } else if ext.eq_ignore_ascii_case("deflate") {
            Self::Deflate
        } else {
            Self::None
        }
    }
}

/// Validated streaming compression codec and effort level (`0..=9`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub struct CompressionOptions {
    codec: StreamCompression,
    level: u32,
}

impl Default for CompressionOptions {
    fn default() -> Self {
        Self::none()
    }
}

impl CompressionOptions {
    /// Creates [`CompressionOptions`] for `codec` at [`DEFAULT_COMPRESSION_LEVEL`] (`6`).
    #[must_use]
    pub const fn new(codec: StreamCompression) -> Self {
        Self {
            codec,
            level: DEFAULT_COMPRESSION_LEVEL,
        }
    }

    /// Uncompressed UTF-8 JSON streaming options.
    #[must_use]
    pub const fn none() -> Self {
        Self::new(StreamCompression::None)
    }

    /// RFC 1952 `gzip` streaming options at the default level (`6`).
    #[must_use]
    pub const fn gzip() -> Self {
        Self::new(StreamCompression::Gzip)
    }

    /// RFC 1950 `zlib` streaming options at the default level (`6`).
    #[must_use]
    pub const fn zlib() -> Self {
        Self::new(StreamCompression::Zlib)
    }

    /// Raw RFC 1951 `deflate` streaming options at the default level (`6`).
    #[must_use]
    pub const fn deflate() -> Self {
        Self::new(StreamCompression::Deflate)
    }

    /// Creates fast compression options (`level = 1`) for `codec`.
    #[must_use]
    pub const fn fast(codec: StreamCompression) -> Self {
        Self { codec, level: 1 }
    }

    /// Creates maximum-ratio compression options (`level = 9`) for `codec`.
    #[must_use]
    pub const fn best(codec: StreamCompression) -> Self {
        Self {
            codec,
            level: MAX_COMPRESSION_LEVEL,
        }
    }

    /// Constructs validated [`CompressionOptions`] if `level <= MAX_COMPRESSION_LEVEL` (`9`).
    #[must_use]
    pub const fn try_with_level(codec: StreamCompression, level: u32) -> Option<Self> {
        if level <= MAX_COMPRESSION_LEVEL {
            Some(Self { codec, level })
        } else {
            None
        }
    }

    /// Returns the selected [`StreamCompression`] codec.
    #[must_use]
    pub const fn codec(self) -> StreamCompression {
        self.codec
    }

    /// Returns the validated compression level (`0..=9`).
    #[must_use]
    pub const fn level(self) -> u32 {
        self.level
    }
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawCompressionOptions {
    codec: StreamCompression,
    level: u32,
}

impl Default for RawCompressionOptions {
    fn default() -> Self {
        Self {
            codec: StreamCompression::None,
            level: DEFAULT_COMPRESSION_LEVEL,
        }
    }
}

impl<'de> Deserialize<'de> for CompressionOptions {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = RawCompressionOptions::deserialize(deserializer)?;
        Self::try_with_level(raw.codec, raw.level).ok_or_else(|| {
            serde::de::Error::custom(format!(
                "compression level {} exceeds maximum {}",
                raw.level, MAX_COMPRESSION_LEVEL
            ))
        })
    }
}
