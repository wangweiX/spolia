//! Built-in model-family vision token pricing adapters for OpenAI, Claude, Gemini, Qwen-VL, and DeepSeek.
//!
//! Concrete [`VisionPricingPolicy`] implementations registered by `VisionRegistry::default_builtin`.

use std::sync::{Arc, LazyLock};

use regex::Regex;

use crate::registry::vision::{
    VisionEstimate, VisionEstimateRequest, VisionPricingPolicy, VisionRegistry,
    fallback_tokens_for_detail, sanitize_image_dimensions,
};
use crate::types::json_util::compile_static_regex;

const OPENAI_TILE_MAX_SIDE: u32 = 2048;
const OPENAI_TILE_SHORT_SIDE: u32 = 768;
const OPENAI_TILE_SIZE: u32 = 512;
const OPENAI_PATCH_SIZE: u32 = 32;
const OPENAI_DEFAULT_MULTIPLIER: f64 = 1.2;

const QWEN_PATCH_SIZE: u32 = 28;
const QWEN_PATCH_AREA: u64 = (QWEN_PATCH_SIZE as u64) * (QWEN_PATCH_SIZE as u64);
const QWEN_LOW_MAX_PATCHES: u64 = 1280;
const QWEN_DEFAULT_MAX_PATCHES: u64 = 16384;
const QWEN_MIN_TOKENS: u64 = 4;

const DEEPSEEK_UNSUPPORTED_IMAGE_TOKENS: u64 = 4;
const DEEPSEEK_VISION_MARKERS: [&str; 6] = ["vl", "vision", "flash", "janus", "ocr", "omni"];

const OPENAI_FAMILY_PREFIXES: [&str; 8] = [
    "gpt-4",
    "gpt-5",
    "gpt-6",
    "chatgpt-4o",
    "o1",
    "o3",
    "o4",
    "computer-use",
];
const CLAUDE_MAX_SIDE: u32 = 1568;
const CLAUDE_PIXELS_PER_TOKEN: u64 = 750;
const CLAUDE_HIGH_RES_EDGE: u32 = 2576;
const CLAUDE_HIGH_RES_MAX_PATCHES: u64 = 4784;
const CLAUDE_PATCH_SIZE: u32 = 28;
const GEMINI_SMALL_MAX_SIDE: u32 = 384;
const GEMINI_TILE_SIZE: u32 = 768;
const GEMINI_TOKENS_PER_TILE: u64 = 258;

pub(crate) static CLAUDE_FAMILY_VERSION_RE: LazyLock<Regex> = LazyLock::new(|| {
    compile_static_regex(
        r"\A(?:^claude-(?:(?:opus|sonnet|haiku)-)?(\d{1,2})(?:$|[^0-9.-]|[.-](\d{1,2})(?:$|[^0-9])|[.-]\d{3,}))",
    )
});

/// Returns true if `normalized_slug` identifies a text-only DeepSeek model without a vision encoder.
#[must_use]
pub(crate) fn is_deepseek_text_only_slug(normalized_slug: &str) -> bool {
    normalized_slug.starts_with("deepseek")
        && !DEEPSEEK_VISION_MARKERS
            .iter()
            .any(|marker| normalized_slug.contains(marker))
}

/// Registers all five built-in provider vision policies on `registry`.
pub(crate) fn register_builtin_vision_policies(registry: &mut VisionRegistry) {
    registry.register(Arc::new(DeepSeekTextOnlyVisionPolicy));
    registry.register(Arc::new(OpenAiVisionPolicy));
    registry.register(Arc::new(ClaudeVisionPolicy));
    registry.register(Arc::new(GeminiVisionPolicy));
    registry.register(Arc::new(QwenPatchVisionPolicy));
}

struct DeepSeekTextOnlyVisionPolicy;

impl VisionPricingPolicy for DeepSeekTextOnlyVisionPolicy {
    fn id(&self) -> &'static str {
        "deepseek_text_only"
    }

    fn priority(&self) -> i32 {
        50
    }

    fn matches_model(&self, normalized_slug: &str) -> bool {
        is_deepseek_text_only_slug(normalized_slug)
    }

    fn handles_unmeasured(&self) -> bool {
        true
    }

    fn estimate_tokens(&self, _req: &VisionEstimateRequest<'_>) -> VisionEstimate {
        VisionEstimate {
            tokens: DEEPSEEK_UNSUPPORTED_IMAGE_TOKENS,
            is_measured: true,
        }
    }
}

struct OpenAiTileSpec {
    base_tokens: u64,
    tile_tokens: u64,
    exact: &'static [&'static str],
    prefixes: &'static [&'static str],
    excluded_prefixes: &'static [&'static str],
}

impl OpenAiTileSpec {
    fn matches(&self, slug: &str) -> bool {
        if self.exact.contains(&slug) {
            return true;
        }
        if self
            .excluded_prefixes
            .iter()
            .any(|prefix| slug.starts_with(prefix))
        {
            return false;
        }
        self.prefixes.iter().any(|prefix| slug.starts_with(prefix))
    }
}

struct OpenAiPatchLimitSpec {
    prefixes: &'static [&'static str],
    low: (u32, u64),
    high: (u32, u64),
    original: (u32, u64),
    default: (u32, u64),
}

impl OpenAiPatchLimitSpec {
    fn resolve(&self, detail: &str) -> (u32, u64) {
        match detail {
            "low" => self.low,
            "high" => self.high,
            "original" => self.original,
            _ => self.default,
        }
    }
}

const OPENAI_TILE_SPECS: [OpenAiTileSpec; 5] = [
    OpenAiTileSpec {
        base_tokens: 2833,
        tile_tokens: 5667,
        exact: &[],
        prefixes: &["gpt-4o-mini"],
        excluded_prefixes: &[],
    },
    OpenAiTileSpec {
        base_tokens: 85,
        tile_tokens: 170,
        exact: &["gpt-4.1"],
        prefixes: &[
            "gpt-4o",
            "chatgpt-4o",
            "gpt-4.1-20",
            "gpt-4-turbo",
            "gpt-4-vision",
        ],
        excluded_prefixes: &[],
    },
    OpenAiTileSpec {
        base_tokens: 75,
        tile_tokens: 150,
        exact: &["o1", "o3"],
        prefixes: &["o1-", "o3-pro", "o3-20"],
        excluded_prefixes: &[],
    },
    OpenAiTileSpec {
        base_tokens: 70,
        tile_tokens: 140,
        exact: &["gpt-5"],
        prefixes: &["gpt-5.1", "gpt-5-20", "gpt-5-chat"],
        excluded_prefixes: &[],
    },
    OpenAiTileSpec {
        base_tokens: 70,
        tile_tokens: 140,
        exact: &[],
        prefixes: &["gpt-5"],
        excluded_prefixes: &["gpt-5.", "gpt-5-mini", "gpt-5-nano"],
    },
];

const OPENAI_PATCH_MULTIPLIERS: [(&str, f64); 4] = [
    ("gpt-5-nano", 1.5),
    ("gpt-4.1-mini", 1.62),
    ("gpt-4.1-nano", 2.46),
    ("o4-mini", 1.72),
];

const OPENAI_PATCH_LIMIT_SPECS: [OpenAiPatchLimitSpec; 3] = [
    OpenAiPatchLimitSpec {
        prefixes: &["gpt-5.2", "gpt-4.1-", "gpt-5-mini", "gpt-5-nano", "o4-mini"],
        low: (2048, 6144),
        high: (2048, 6144),
        original: (2048, 6144),
        default: (2048, 6144),
    },
    OpenAiPatchLimitSpec {
        prefixes: &["gpt-5.4", "gpt-5.3"],
        low: (2048, 6144),
        high: (2048, 2500),
        original: (6000, 10000),
        default: (2048, 2500),
    },
    OpenAiPatchLimitSpec {
        prefixes: &["gpt-5.5"],
        low: (512, 0),
        high: (2048, 2500),
        original: (6000, 10000),
        default: (6000, 10000),
    },
];

const OPENAI_DEFAULT_PATCH_LIMITS: OpenAiPatchLimitSpec = OpenAiPatchLimitSpec {
    prefixes: &[],
    low: (512, 0),
    high: (2048, 2500),
    original: (65535, 0),
    default: (2048, 2500),
};

struct OpenAiVisionPolicy;

impl VisionPricingPolicy for OpenAiVisionPolicy {
    fn id(&self) -> &'static str {
        "openai_vision"
    }

    fn priority(&self) -> i32 {
        40
    }

    fn matches_model(&self, normalized_slug: &str) -> bool {
        OPENAI_FAMILY_PREFIXES
            .iter()
            .any(|prefix| normalized_slug.starts_with(prefix))
    }

    fn estimate_tokens(&self, req: &VisionEstimateRequest<'_>) -> VisionEstimate {
        let Some((width, height)) = sanitize_image_dimensions(req.dimensions) else {
            return VisionEstimate {
                tokens: fallback_tokens_for_detail(req.detail),
                is_measured: false,
            };
        };
        VisionEstimate {
            tokens: openai_image_tokens(width, height, req.detail, req.normalized_slug),
            is_measured: true,
        }
    }
}

fn fit_side(width: u32, height: u32, max_side: u32) -> (u32, u32) {
    if max_side == 0 || (width <= max_side && height <= max_side) {
        return (width, height);
    }
    let ratio = f64::from(max_side) / f64::from(width.max(height));
    let w = (f64::from(width) * ratio).round_ties_even().max(1.0) as u32;
    let h = (f64::from(height) * ratio).round_ties_even().max(1.0) as u32;
    (w, h)
}

fn openai_image_tokens(width: u32, height: u32, detail: &str, slug: &str) -> u64 {
    if let Some(tile_spec) = OPENAI_TILE_SPECS.iter().find(|spec| spec.matches(slug)) {
        if detail == "low" {
            return tile_spec.base_tokens;
        }
        let (mut fw, mut fh) = fit_side(width, height, OPENAI_TILE_MAX_SIDE);
        if fw.min(fh) > OPENAI_TILE_SHORT_SIDE {
            if fw <= fh {
                fh = (f64::from(fh) * (f64::from(OPENAI_TILE_SHORT_SIDE) / f64::from(fw)))
                    .round_ties_even()
                    .max(1.0) as u32;
                fw = OPENAI_TILE_SHORT_SIDE;
            } else {
                fw = (f64::from(fw) * (f64::from(OPENAI_TILE_SHORT_SIDE) / f64::from(fh)))
                    .round_ties_even()
                    .max(1.0) as u32;
                fh = OPENAI_TILE_SHORT_SIDE;
            }
        }
        let tiles_x = u64::from(fw.div_ceil(OPENAI_TILE_SIZE));
        let tiles_y = u64::from(fh.div_ceil(OPENAI_TILE_SIZE));
        return tile_spec.base_tokens + tile_spec.tile_tokens * tiles_x * tiles_y;
    }

    let multiplier = OPENAI_PATCH_MULTIPLIERS
        .iter()
        .find(|(prefix, _)| slug.starts_with(prefix))
        .map_or(OPENAI_DEFAULT_MULTIPLIER, |(_, mult)| *mult);
    let (side, budget) = OPENAI_PATCH_LIMIT_SPECS
        .iter()
        .find(|spec| spec.prefixes.iter().any(|prefix| slug.starts_with(prefix)))
        .map_or_else(
            || OPENAI_DEFAULT_PATCH_LIMITS.resolve(detail),
            |spec| spec.resolve(detail),
        );

    let (mut pw, mut ph) = fit_side(width, height, side);
    let mut patches =
        u64::from(pw.div_ceil(OPENAI_PATCH_SIZE)) * u64::from(ph.div_ceil(OPENAI_PATCH_SIZE));
    if budget > 0 && budget < patches {
        let mut scale =
            ((f64::from(OPENAI_PATCH_SIZE) * f64::from(OPENAI_PATCH_SIZE) * (budget as f64))
                / (f64::from(pw) * f64::from(ph)))
            .sqrt();
        let raw_w_patches = f64::from(pw) * scale / f64::from(OPENAI_PATCH_SIZE);
        let raw_h_patches = f64::from(ph) * scale / f64::from(OPENAI_PATCH_SIZE);
        let adj_w = if raw_w_patches > 1.0 {
            raw_w_patches.floor().max(1.0) / raw_w_patches
        } else {
            1.0
        };
        let adj_h = if raw_h_patches > 1.0 {
            raw_h_patches.floor().max(1.0) / raw_h_patches
        } else {
            1.0
        };
        scale *= adj_w.min(adj_h);
        pw = ((f64::from(pw) * scale) as u32).max(1);
        ph = ((f64::from(ph) * scale) as u32).max(1);
        patches =
            u64::from(pw.div_ceil(OPENAI_PATCH_SIZE)) * u64::from(ph.div_ceil(OPENAI_PATCH_SIZE));
    }
    ((patches as f64) * multiplier).ceil().max(1.0) as u64
}

struct ClaudeVisionPolicy;

impl VisionPricingPolicy for ClaudeVisionPolicy {
    fn id(&self) -> &'static str {
        "claude_vision"
    }

    fn priority(&self) -> i32 {
        30
    }

    fn matches_model(&self, normalized_slug: &str) -> bool {
        normalized_slug.starts_with("claude-")
    }

    fn estimate_tokens(&self, req: &VisionEstimateRequest<'_>) -> VisionEstimate {
        let Some((width, height)) = sanitize_image_dimensions(req.dimensions) else {
            return VisionEstimate {
                tokens: fallback_tokens_for_detail(req.detail),
                is_measured: false,
            };
        };
        VisionEstimate {
            tokens: claude_image_tokens(width, height, req.normalized_slug),
            is_measured: true,
        }
    }
}

fn is_claude_high_res_tier(slug: &str) -> bool {
    if !slug.starts_with("claude-") {
        return false;
    }
    let Some(caps) = CLAUDE_FAMILY_VERSION_RE.captures(slug) else {
        return false;
    };
    let major: u32 = caps
        .get(1)
        .and_then(|m| m.as_str().parse().ok())
        .unwrap_or(0);
    let minor: u32 = caps
        .get(2)
        .and_then(|m| m.as_str().parse().ok())
        .unwrap_or(0);
    major > 4 || (major == 4 && minor >= 7)
}

const fn claude_patches(width: u32, height: u32) -> u64 {
    (width.div_ceil(CLAUDE_PATCH_SIZE) as u64) * (height.div_ceil(CLAUDE_PATCH_SIZE) as u64)
}

fn claude_resized(width: u32, height: u32, edge: u32, max_patches: u64) -> (u32, u32) {
    if width == 0 || height == 0 {
        return (width, height);
    }
    let fits = |w: u32, h: u32| -> bool {
        let padded_w = u64::from(w.div_ceil(CLAUDE_PATCH_SIZE)) * u64::from(CLAUDE_PATCH_SIZE);
        let padded_h = u64::from(h.div_ceil(CLAUDE_PATCH_SIZE)) * u64::from(CLAUDE_PATCH_SIZE);
        padded_w <= u64::from(edge)
            && padded_h <= u64::from(edge)
            && claude_patches(w, h) <= max_patches
    };
    if fits(width, height) {
        return (width, height);
    }
    if height > width {
        let (rh, rw) = claude_resized(height, width, edge, max_patches);
        return (rw, rh);
    }
    let ratio = f64::from(width) / f64::from(height);
    let mut lo = 1u32;
    let mut hi = width;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        let mid_h = (f64::from(mid) / ratio).round_ties_even().max(1.0) as u32;
        if fits(mid, mid_h) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let final_h = (f64::from(lo) / ratio).round_ties_even().max(1.0) as u32;
    (lo, final_h)
}

fn claude_image_tokens(width: u32, height: u32, slug: &str) -> u64 {
    if is_claude_high_res_tier(slug) {
        let (rw, rh) = claude_resized(
            width,
            height,
            CLAUDE_HIGH_RES_EDGE,
            CLAUDE_HIGH_RES_MAX_PATCHES,
        );
        return claude_patches(rw, rh).max(1);
    }
    let (fw, fh) = fit_side(width, height, CLAUDE_MAX_SIDE);
    (u64::from(fw) * u64::from(fh))
        .div_ceil(CLAUDE_PIXELS_PER_TOKEN)
        .max(1)
}

struct GeminiVisionPolicy;

impl VisionPricingPolicy for GeminiVisionPolicy {
    fn id(&self) -> &'static str {
        "gemini_vision"
    }

    fn priority(&self) -> i32 {
        20
    }

    fn matches_model(&self, normalized_slug: &str) -> bool {
        normalized_slug.starts_with("gemini-")
    }

    fn estimate_tokens(&self, req: &VisionEstimateRequest<'_>) -> VisionEstimate {
        let Some((width, height)) = sanitize_image_dimensions(req.dimensions) else {
            return VisionEstimate {
                tokens: fallback_tokens_for_detail(req.detail),
                is_measured: false,
            };
        };
        let tokens = if width <= GEMINI_SMALL_MAX_SIDE && height <= GEMINI_SMALL_MAX_SIDE {
            GEMINI_TOKENS_PER_TILE
        } else {
            let tiles_x = u64::from(width.div_ceil(GEMINI_TILE_SIZE));
            let tiles_y = u64::from(height.div_ceil(GEMINI_TILE_SIZE));
            GEMINI_TOKENS_PER_TILE * tiles_x * tiles_y
        };
        VisionEstimate {
            tokens,
            is_measured: true,
        }
    }
}

struct QwenPatchVisionPolicy;

impl VisionPricingPolicy for QwenPatchVisionPolicy {
    fn id(&self) -> &'static str {
        "qwen_patch_vision"
    }

    fn priority(&self) -> i32 {
        10
    }

    fn matches_model(&self, _normalized_slug: &str) -> bool {
        true
    }

    fn estimate_tokens(&self, req: &VisionEstimateRequest<'_>) -> VisionEstimate {
        let Some((width, height)) = sanitize_image_dimensions(req.dimensions) else {
            return VisionEstimate {
                tokens: fallback_tokens_for_detail(req.detail),
                is_measured: false,
            };
        };
        let default_max_patches = if req.detail == "low" {
            QWEN_LOW_MAX_PATCHES
        } else {
            QWEN_DEFAULT_MAX_PATCHES
        };
        let effective_max_patches = match req.max_pixels {
            Some(px) if px > 0 => (px / QWEN_PATCH_AREA).max(1),
            _ => default_max_patches,
        };
        let mut effective_min_patches = match req.min_pixels {
            Some(px) if px > 0 => px.div_ceil(QWEN_PATCH_AREA).max(1),
            _ => QWEN_MIN_TOKENS,
        };
        if effective_min_patches > effective_max_patches {
            effective_min_patches = effective_max_patches;
        }

        let patches_w = u64::from(width.div_ceil(QWEN_PATCH_SIZE));
        let patches_h = u64::from(height.div_ceil(QWEN_PATCH_SIZE));
        let mut patches = patches_w * patches_h;
        if patches > effective_max_patches {
            let beta = ((f64::from(width) * f64::from(height))
                / ((effective_max_patches as f64) * (QWEN_PATCH_AREA as f64)))
                .sqrt();
            let sw = ((f64::from(width) / beta / f64::from(QWEN_PATCH_SIZE)).floor() as u64
                * u64::from(QWEN_PATCH_SIZE))
            .max(u64::from(QWEN_PATCH_SIZE));
            let sh = ((f64::from(height) / beta / f64::from(QWEN_PATCH_SIZE)).floor() as u64
                * u64::from(QWEN_PATCH_SIZE))
            .max(u64::from(QWEN_PATCH_SIZE));
            patches = effective_max_patches
                .min((sw / u64::from(QWEN_PATCH_SIZE)) * (sh / u64::from(QWEN_PATCH_SIZE)));
        }
        let is_qwen_family = req.normalized_slug.contains("qwen")
            || req.normalized_slug.starts_with("qvq")
            || req.normalized_slug.starts_with("qwq");
        VisionEstimate {
            tokens: patches.max(effective_min_patches),
            is_measured: is_qwen_family,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn claude_version_regex_and_builtin_vision_policies_match_expected_tokens() {
        assert!(!CLAUDE_FAMILY_VERSION_RE.as_str().is_empty());
        let reg = VisionRegistry::default_builtin();
        let measured = [
            ("claude-sonnet-4-5", None, (2000, 2000), None, 3279),
            ("claude-opus-4-7", None, (2000, 2000), None, 4761),
            ("claude-opus-4-7@20260401", None, (2000, 2000), None, 4761),
            ("claude-opus-4-2025-08-01", None, (2000, 2000), None, 3279),
            ("gpt-4-turbo", Some("auto"), (2000, 2000), None, 765),
            ("gpt-6.1-terra", Some("auto"), (800, 500), None, 480),
            ("deepseek-reasoner", Some("high"), (1920, 1080), None, 4),
            ("gemini-2.5-pro", Some("auto"), (300, 300), None, 258),
            ("gemini-2.5-pro", Some("auto"), (1500, 1000), None, 1032),
            (
                "qwen3-vl-plus",
                Some("auto"),
                (100, 100),
                Some(256 * 784),
                256,
            ),
        ];
        for (model, detail, dims, min_px, expected) in measured {
            let est = reg.estimate(model, detail, Some(dims), min_px, None);
            assert!(est.is_measured, "{model} should be measured");
            assert_eq!(est.tokens, expected, "token mismatch for {model}");
        }
        let fallback = reg.estimate(
            "deepseek-flash",
            Some("auto"),
            Some((1400, 840)),
            None,
            None,
        );
        assert!(!fallback.is_measured);
        assert_eq!(fallback.tokens, 1500);
    }
}
