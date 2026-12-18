//! Pluggable registries for wire protocols, declarative harness rules, usage dialects, and vision pricing.
//!
//! Exposes extension seams for wire protocols, declarative harness rules, usage dialects, and vision pricing.

pub mod harness;
mod harness_compile;
pub mod harness_templates;
pub mod protocol;
pub mod usage;
pub mod vision;
pub(crate) mod vision_builtin;

pub use harness::{CompiledDynamicBoundary, CompiledHarnessRule, HarnessRegistry};
pub use harness_templates::{
    DynamicBoundaryTemplate, HarnessPack, HarnessRuleTemplate, HeadingFileContainerTemplate,
    LeadParagraphBlockTemplate, MarkdownSectionBlockTemplate, PathExtractMode,
    PreambleBeforeMarkerTemplate, PrefixAnchorTemplate, PrefixHeaderFilesTemplate,
    RecursiveContainerXmlTemplate, RuleScope, ScopeSet, XmlPathBlockTemplate,
    XmlSectionBlockTemplate,
};
pub use protocol::{
    DetectContext, ExtractContext, ExtractedProtocolPayload, JsonObject, ProtocolDetection,
    ProtocolRegistry, ProtocolResolution, WireProtocol,
};
pub use usage::{NormalizedUsage, UsageDialect, UsageRegistry};
pub use vision::{VisionEstimate, VisionEstimateRequest, VisionPricingPolicy, VisionRegistry};
