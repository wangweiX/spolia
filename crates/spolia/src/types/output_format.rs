//! Output serialization formats for emitted `spolia` analysis reports.
//!
//! Pure zero-I/O format enumeration and path-extension inference shared across the streaming
//! JSON/HTML pipeline, `Engine` facade, and CLI.

use std::path::Path;

use serde::{Deserialize, Serialize};

use super::compression::StreamCompression;

/// Output serialization format for emitted [`crate::AnalysisReport`] payloads.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputFormat {
    /// Canonical Schema v1 UTF-8 JSON report (default).
    #[default]
    Json,
    /// Self-contained offline interactive HTML block-heatmap report embedding Schema v1 JSON.
    Html,
}

impl OutputFormat {
    /// Returns the canonical lowercase format identifier (`"json"` or `"html"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Json => "json",
            Self::Html => "html",
        }
    }

    /// Returns the canonical HTTP `Content-Type` header value for this output format.
    #[must_use]
    pub const fn media_type(self) -> &'static str {
        match self {
            Self::Json => "application/json; charset=utf-8",
            Self::Html => "text/html; charset=utf-8",
        }
    }

    /// Parses a case-insensitive ASCII format name (`"json"`, `"html"`, or `"htm"`).
    #[must_use]
    pub fn parse_ascii(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("json") {
            Some(Self::Json)
        } else if trimmed.eq_ignore_ascii_case("html") || trimmed.eq_ignore_ascii_case("htm") {
            Some(Self::Html)
        } else {
            None
        }
    }

    /// Infers an [`OutputFormat`] purely from a path's extension without filesystem I/O.
    ///
    /// Recognizes `.html` and `.htm` directly as well as compressed suffixes such as `.html.gz`,
    /// `.htm.zlib`, and `.html.deflate`; all other paths default to [`Self::Json`].
    #[must_use]
    pub fn from_path_extension(path: &Path) -> Self {
        if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
            if is_html_ext(ext) {
                return Self::Html;
            }
            if StreamCompression::from_path_extension(path).is_compressed()
                && let Some(inner_ext) = path
                    .file_stem()
                    .and_then(|stem| Path::new(stem).extension())
                    .and_then(|s| s.to_str())
                && is_html_ext(inner_ext)
            {
                return Self::Html;
            }
        }
        Self::Json
    }
}

#[inline]
fn is_html_ext(ext: &str) -> bool {
    ext.eq_ignore_ascii_case("html") || ext.eq_ignore_ascii_case("htm")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_infers_output_format_without_io() {
        assert_eq!(OutputFormat::default(), OutputFormat::Json);
        assert_eq!(OutputFormat::Json.as_str(), "json");
        assert_eq!(OutputFormat::Html.as_str(), "html");
        assert_eq!(
            OutputFormat::Json.media_type(),
            "application/json; charset=utf-8"
        );
        assert_eq!(OutputFormat::Html.media_type(), "text/html; charset=utf-8");

        assert_eq!(
            OutputFormat::parse_ascii(" json "),
            Some(OutputFormat::Json)
        );
        assert_eq!(OutputFormat::parse_ascii("HTML"), Some(OutputFormat::Html));
        assert_eq!(OutputFormat::parse_ascii("htm"), Some(OutputFormat::Html));
        assert_eq!(OutputFormat::parse_ascii("yaml"), None);

        assert_eq!(
            OutputFormat::from_path_extension(Path::new("report.html")),
            OutputFormat::Html
        );
        assert_eq!(
            OutputFormat::from_path_extension(Path::new("report.HTM")),
            OutputFormat::Html
        );
        assert_eq!(
            OutputFormat::from_path_extension(Path::new("report.html.gz")),
            OutputFormat::Html
        );
        assert_eq!(
            OutputFormat::from_path_extension(Path::new("report.htm.zlib")),
            OutputFormat::Html
        );
        assert_eq!(
            OutputFormat::from_path_extension(Path::new("report.html.deflate")),
            OutputFormat::Html
        );
        assert_eq!(
            OutputFormat::from_path_extension(Path::new("report.json")),
            OutputFormat::Json
        );
        assert_eq!(
            OutputFormat::from_path_extension(Path::new("report.json.gz")),
            OutputFormat::Json
        );
        assert_eq!(
            OutputFormat::from_path_extension(Path::new("report")),
            OutputFormat::Json
        );
    }
}
