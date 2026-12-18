//! Pluggable vision token pricing registry seam and fallback estimation helpers.
//!
//! Defines [`VisionPricingPolicy`] and [`VisionRegistry`] while delegating concrete provider pricing
//! rules to internal built-in adapters.

use std::sync::Arc;

use crate::registry::vision_builtin::{
    is_deepseek_text_only_slug, register_builtin_vision_policies,
};
use crate::types::MAX_IMAGE_DIM;

/// Clamps optional pixel dimensions to the valid `1..=MAX_IMAGE_DIM` range, discarding zeros or extremes.
#[must_use]
pub(crate) fn sanitize_image_dimensions(dimensions: Option<(u32, u32)>) -> Option<(u32, u32)> {
    dimensions
        .filter(|&(w, h)| (1..=MAX_IMAGE_DIM).contains(&w) && (1..=MAX_IMAGE_DIM).contains(&h))
}

/// Input parameters passed to [`VisionPricingPolicy::estimate_tokens`].
#[derive(Debug, Clone, Copy)]
pub struct VisionEstimateRequest<'a> {
    /// Original model name.
    pub model_name: &'a str,
    /// Lowercased model slug after the final `/`.
    pub normalized_slug: &'a str,
    /// Normalized lowercase detail string (`"low"`, `"high"`, `"auto"`, `"original"`, or `""`).
    pub detail: &'a str,
    /// Decoded pixel dimensions `(width, height)`, or `None` for external URLs / unreadable headers.
    pub dimensions: Option<(u32, u32)>,
    /// Optional model-specific `min_pixels` override.
    pub min_pixels: Option<u64>,
    /// Optional model-specific `max_pixels` override.
    pub max_pixels: Option<u64>,
}

/// Vision token estimation result indicating whether real pixel dimensions were measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionEstimate {
    /// Estimated image token cost.
    pub tokens: u64,
    /// True when the estimate used verified dimensions or deterministic text-only rules.
    pub is_measured: bool,
}

/// Pluggable model-family vision token pricing seam.
pub trait VisionPricingPolicy: Send + Sync {
    /// Stable policy identifier.
    fn id(&self) -> &'static str;

    /// Evaluation priority; higher values match before lower values.
    fn priority(&self) -> i32 {
        0
    }

    /// Returns true if this policy handles `normalized_slug`.
    fn matches_model(&self, normalized_slug: &str) -> bool;

    /// Returns true if this policy can price images without decoded pixel dimensions.
    fn handles_unmeasured(&self) -> bool {
        false
    }

    /// Estimates vision tokens for `req`.
    fn estimate_tokens(&self, req: &VisionEstimateRequest<'_>) -> VisionEstimate;
}

/// Priority-ordered registry of [`VisionPricingPolicy`] implementations.
#[derive(Clone)]
pub struct VisionRegistry {
    policies: Vec<Arc<dyn VisionPricingPolicy>>,
}

impl std::fmt::Debug for VisionRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ids: Vec<&'static str> = self.policies.iter().map(|p| p.id()).collect();
        f.debug_struct("VisionRegistry")
            .field("policies", &ids)
            .finish()
    }
}

impl Default for VisionRegistry {
    fn default() -> Self {
        Self::default_builtin()
    }
}

impl VisionRegistry {
    /// Creates an empty vision registry.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            policies: Vec::new(),
        }
    }

    /// Creates a registry loaded with all built-in OpenAI, Claude, Gemini, Qwen-VL, and DeepSeek policies.
    #[must_use]
    pub fn default_builtin() -> Self {
        let mut registry = Self::new();
        register_builtin_vision_policies(&mut registry);
        registry
    }

    /// Registers a [`VisionPricingPolicy`] in descending priority order.
    pub fn register(&mut self, policy: Arc<dyn VisionPricingPolicy>) -> &mut Self {
        self.policies.push(policy);
        self.policies
            .sort_by_key(|p| std::cmp::Reverse(p.priority()));
        self
    }

    /// Consuming builder helper that registers a [`VisionPricingPolicy`].
    #[must_use]
    pub fn with_policy(mut self, policy: Arc<dyn VisionPricingPolicy>) -> Self {
        self.register(policy);
        self
    }

    /// Normalizes a provider/Bedrock/OpenRouter/Vertex-prefixed model string to its lowercase family slug.
    #[must_use]
    pub fn normalize_model_slug(model_name: &str) -> String {
        const BEDROCK_REGIONS: [&str; 6] = ["us.", "eu.", "apac.", "global.", "ca.", "jp."];
        const BEDROCK_VENDORS: [&str; 8] = [
            "anthropic.",
            "amazon.",
            "meta.",
            "mistral.",
            "deepseek.",
            "qwen.",
            "google.",
            "openai.",
        ];

        let trimmed = model_name.trim().to_ascii_lowercase();
        let after_slash = trimmed
            .rsplit_once('/')
            .map_or(trimmed.as_str(), |(_, tail)| tail);

        let after_region = BEDROCK_REGIONS
            .iter()
            .find_map(|reg| {
                let rest = after_slash.strip_prefix(reg)?;
                BEDROCK_VENDORS
                    .iter()
                    .any(|vendor| rest.starts_with(vendor))
                    .then_some(rest)
            })
            .unwrap_or(after_slash);

        let owned_vendor: String;
        let after_vendor: &str = if let Some(rest) = after_region.strip_prefix("deepseek.") {
            if rest.starts_with("deepseek") {
                rest
            } else {
                owned_vendor = format!("deepseek-{rest}");
                &owned_vendor
            }
        } else if let Some(rest) = after_region.strip_prefix("qwen.") {
            if rest.starts_with("qwen") {
                rest
            } else {
                owned_vendor = format!("qwen-{rest}");
                &owned_vendor
            }
        } else {
            BEDROCK_VENDORS
                .iter()
                .find_map(|vendor| after_region.strip_prefix(vendor))
                .unwrap_or(after_region)
        };

        let slug = if let Some((before_colon, after_colon)) = after_vendor.split_once(':') {
            let numeric_rev = after_colon
                .split(':')
                .next()
                .is_some_and(|seg| !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_digit()));
            if numeric_rev
                && let Some((stem, ver)) = before_colon.rsplit_once("-v")
                && !stem.is_empty()
                && !ver.is_empty()
                && ver.bytes().all(|b| b.is_ascii_digit())
            {
                stem
            } else if !before_colon.is_empty() {
                before_colon
            } else {
                after_vendor
            }
        } else {
            after_vendor
        };
        slug.to_string()
    }

    /// Estimates image tokens using registered policies or `fallback_for_detail` when dimensions are absent.
    #[must_use]
    pub fn estimate(
        &self,
        model_name: &str,
        detail: Option<&str>,
        dimensions: Option<(u32, u32)>,
        min_pixels: Option<u64>,
        max_pixels: Option<u64>,
    ) -> VisionEstimate {
        let slug = Self::normalize_model_slug(model_name);
        let norm_detail = detail.unwrap_or("").trim().to_ascii_lowercase();
        let dimensions = sanitize_image_dimensions(dimensions);
        let req = VisionEstimateRequest {
            model_name,
            normalized_slug: &slug,
            detail: &norm_detail,
            dimensions,
            min_pixels,
            max_pixels,
        };

        for policy in &self.policies {
            if !policy.matches_model(&slug) {
                continue;
            }
            if dimensions.is_some() || policy.handles_unmeasured() {
                return policy.estimate_tokens(&req);
            }
            return VisionEstimate {
                tokens: fallback_tokens_for_detail(&norm_detail),
                is_measured: false,
            };
        }

        VisionEstimate {
            tokens: fallback_tokens_for_detail(&norm_detail),
            is_measured: false,
        }
    }
}

/// Returns default fallback vision tokens when pixel dimensions are unavailable.
#[must_use]
pub fn fallback_tokens_for_detail(norm_detail: &str) -> u64 {
    match norm_detail {
        "low" => 85,
        "high" => 512,
        _ => 256,
    }
}

/// Returns true if `model_name` identifies a text-only DeepSeek model without a vision encoder.
#[must_use]
pub fn is_deepseek_text_only_model(model_name: &str) -> bool {
    let slug = VisionRegistry::normalize_model_slug(model_name);
    is_deepseek_text_only_slug(&slug)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct PriorityOverridePolicy;

    impl VisionPricingPolicy for PriorityOverridePolicy {
        fn id(&self) -> &'static str {
            "custom_override"
        }

        fn priority(&self) -> i32 {
            100
        }

        fn matches_model(&self, normalized_slug: &str) -> bool {
            normalized_slug == "gpt-4o"
        }

        fn handles_unmeasured(&self) -> bool {
            true
        }

        fn estimate_tokens(&self, _req: &VisionEstimateRequest<'_>) -> VisionEstimate {
            VisionEstimate {
                tokens: 777,
                is_measured: true,
            }
        }
    }

    #[test]
    fn registry_normalizes_slugs_honors_priority_and_falls_back_when_unmeasured() {
        assert_eq!(
            VisionRegistry::normalize_model_slug("  OpenAI/GPT-4o-Mini "),
            "gpt-4o-mini"
        );
        assert!(is_deepseek_text_only_model("provider/deepseek-chat"));
        assert!(!is_deepseek_text_only_model("provider/deepseek-vl2"));

        let base = VisionRegistry::default_builtin();
        assert_eq!(
            base.estimate("gpt-4o", Some("low"), None, None, None),
            VisionEstimate {
                tokens: 85,
                is_measured: false
            }
        );
        assert_eq!(
            base.estimate("gpt-4o", Some("high"), None, None, None),
            VisionEstimate {
                tokens: 512,
                is_measured: false
            }
        );
        assert_eq!(
            base.estimate("gpt-4o", None, None, None, None),
            VisionEstimate {
                tokens: 256,
                is_measured: false
            }
        );

        let overridden = base.with_policy(Arc::new(PriorityOverridePolicy));
        assert_eq!(
            overridden.estimate("openai/gpt-4o", None, None, None, None),
            VisionEstimate {
                tokens: 777,
                is_measured: true
            }
        );
    }

    #[test]
    fn estimate_and_builtin_policies_reject_zero_and_extreme_dimensions_without_overflow() {
        let base = VisionRegistry::default_builtin();
        let invalid_dims = [
            (0, 0),
            (0, 1024),
            (1024, 0),
            (MAX_IMAGE_DIM + 1, 1024),
            (1024, MAX_IMAGE_DIM + 1),
            (u32::MAX, u32::MAX),
            (u32::MAX, 1),
            (1, u32::MAX),
        ];
        let vision_models = [
            "claude-opus-4-7",
            "claude-sonnet-4-5",
            "gpt-4o",
            "gpt-5.4",
            "gemini-2.5-pro",
            "qwen3-vl-plus",
        ];

        for model in vision_models {
            for dims in invalid_dims {
                let est = base.estimate(model, Some("high"), Some(dims), None, None);
                assert_eq!(
                    est,
                    VisionEstimate {
                        tokens: 512,
                        is_measured: false,
                    },
                    "{model} with invalid dims {dims:?} should fall back cleanly"
                );
            }
            let max_valid = base.estimate(
                model,
                Some("high"),
                Some((MAX_IMAGE_DIM, MAX_IMAGE_DIM)),
                None,
                None,
            );
            assert!(
                max_valid.is_measured && max_valid.tokens > 0,
                "{model} at MAX_IMAGE_DIM should remain measured"
            );
        }

        for dims in invalid_dims {
            let ds = base.estimate("deepseek-reasoner", Some("high"), Some(dims), None, None);
            assert_eq!(
                ds,
                VisionEstimate {
                    tokens: 4,
                    is_measured: true,
                }
            );
        }

        for policy in &base.policies {
            for dims in [(0, 0), (u32::MAX, u32::MAX), (u32::MAX, 1), (1, u32::MAX)] {
                let req = VisionEstimateRequest {
                    model_name: "claude-opus-4-7",
                    normalized_slug: "claude-opus-4-7",
                    detail: "high",
                    dimensions: Some(dims),
                    min_pixels: None,
                    max_pixels: None,
                };
                let est = policy.estimate_tokens(&req);
                assert!(
                    est.tokens > 0,
                    "policy {} returned zero tokens",
                    policy.id()
                );
                if policy.id() != "deepseek_text_only" {
                    assert!(
                        !est.is_measured,
                        "policy {} must reject {dims:?}",
                        policy.id()
                    );
                }
            }
        }
    }
}
