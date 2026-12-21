//! Usage normalization, Hamilton token calibration, prefix-cache attribution, and report aggregation.
//!
//! Connects protocol-extracted chunks to normalized usage, token calibration, prefix caching, and report assembly.

pub(crate) mod aggregation;
pub(crate) mod analyze;
pub(crate) mod calibration;
pub(crate) mod compressed_stream;
pub(crate) mod html_stream;
pub(crate) mod ingress;
pub(crate) mod insights;
pub(crate) mod json_stream;
pub(crate) mod report_helpers;
pub(crate) mod stream_plan;
pub(crate) mod telemetry;
pub(crate) mod usage;

pub use calibration::calibrate_tokens;
