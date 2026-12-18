//! Golden parity regression tests against `fixtures/golden_vectors.json`.
//!
//! Verifies 100% field-level parity across all 8 tokenizer, 24 analysis, and 7 media binary golden vectors.

#![forbid(unsafe_code)]

use base64::Engine as _;
use serde::Deserialize;
use serde_json::Value;
use spolia::{
    AnalysisInput, Engine, FallbackTokenizer, Locale, MediaBinaryRequest, MediaBinaryStatus,
    MediaType, O200kTokenizer, SCHEMA_VERSION, TokenCounter,
};

const GOLDEN_JSON: &str = include_str!("fixtures/golden_vectors.json");

#[derive(Debug, Deserialize)]
struct GoldenFixture {
    schema_version: u32,
    o200k_base_sha256: String,
    tokenizer_cases: Vec<TokenizerCase>,
    analysis_cases: Vec<AnalysisCase>,
    media_binary_cases: Vec<MediaBinaryCase>,
}

#[derive(Debug, Deserialize)]
struct TokenizerCase {
    name: String,
    text: String,
    o200k_tokens: u64,
    fallback_tokens: u64,
    char_count: usize,
}

#[derive(Debug, Deserialize)]
struct AnalysisCase {
    name: String,
    input: AnalysisInput,
    expected: Value,
}

#[derive(Debug, Deserialize)]
struct ExpectedMediaBinary {
    slot: usize,
    #[serde(rename = "type")]
    media_type: MediaType,
    mime_type: String,
    data_b64: String,
    size_bytes: usize,
}

#[derive(Debug, Deserialize)]
struct MediaBinaryCase {
    name: String,
    slot: i64,
    request_endpoint: Option<String>,
    request_body: Option<String>,
    expected_status: MediaBinaryStatus,
    expected_media: Option<ExpectedMediaBinary>,
}

fn load_fixture() -> Result<GoldenFixture, serde_json::Error> {
    serde_json::from_str(GOLDEN_JSON)
}

fn assert_json_eq_path(case_name: &str, path: &str, actual: &Value, expected: &Value) {
    match (actual, expected) {
        (Value::Object(a), Value::Object(e)) => {
            let mut a_keys: Vec<&String> = a.keys().collect();
            let mut e_keys: Vec<&String> = e.keys().collect();
            a_keys.sort();
            e_keys.sort();
            assert_eq!(
                a_keys, e_keys,
                "[{case_name}] object keys mismatch at {path}"
            );
            for key in e.keys() {
                let child = format!("{path}.{key}");
                assert_json_eq_path(case_name, &child, &a[key], &e[key]);
            }
        }
        (Value::Array(a), Value::Array(e)) => {
            assert_eq!(
                a.len(),
                e.len(),
                "[{case_name}] array length mismatch at {path}:\nactual={a:#?}\nexpected={e:#?}"
            );
            for (idx, (av, ev)) in a.iter().zip(e.iter()).enumerate() {
                let child = format!("{path}[{idx}]");
                assert_json_eq_path(case_name, &child, av, ev);
            }
        }
        (Value::Number(a), Value::Number(e)) => {
            if a != e {
                let af = a.as_f64();
                let ef = e.as_f64();
                assert_eq!(
                    af, ef,
                    "[{case_name}] number mismatch at {path}: actual={a}, expected={e}"
                );
            }
        }
        _ => {
            assert_eq!(actual, expected, "[{case_name}] value mismatch at {path}");
        }
    }
}

#[test]
fn golden_tokenizer_parity_all_8_cases() {
    let fixture = load_fixture().expect("golden_vectors.json must deserialize cleanly");
    assert_eq!(
        fixture.o200k_base_sha256,
        spolia::tokenizer::O200K_BASE_EXPECTED_SHA256
    );
    assert_eq!(fixture.tokenizer_cases.len(), 8);

    let o200k = O200kTokenizer::global();
    let fallback = FallbackTokenizer;

    for case in &fixture.tokenizer_cases {
        assert_eq!(
            case.text.chars().count(),
            case.char_count,
            "[{}] char_count mismatch",
            case.name
        );
        assert_eq!(
            o200k.count_tokens(&case.text),
            case.o200k_tokens,
            "[{}] o200k_tokens mismatch",
            case.name
        );
        assert_eq!(
            fallback.count_tokens(&case.text),
            case.fallback_tokens,
            "[{}] fallback_tokens mismatch",
            case.name
        );
    }
}

#[test]
fn golden_analysis_parity_all_24_cases() {
    let fixture = load_fixture().expect("golden_vectors.json must deserialize cleanly");
    assert_eq!(SCHEMA_VERSION, 1);
    assert_eq!(fixture.schema_version, SCHEMA_VERSION);
    assert_eq!(fixture.analysis_cases.len(), 24);

    let engine = Engine::with_locale(Locale::ZhCn).expect("zh-CN engine compiles");

    for case in &fixture.analysis_cases {
        let report = engine.analyze(&case.input);
        assert_eq!(
            report.schema_version, SCHEMA_VERSION,
            "[{}] schema_version must be 1",
            case.name
        );
        let actual = serde_json::to_value(&report).expect("report must serialize to JSON");
        assert_json_eq_path(&case.name, "$", &actual, &case.expected);
    }
}

#[test]
fn golden_media_binary_parity_all_7_cases() {
    let fixture = load_fixture().expect("golden_vectors.json must deserialize cleanly");
    assert_eq!(fixture.media_binary_cases.len(), 7);

    let engine = Engine::with_locale(Locale::ZhCn).expect("zh-CN engine compiles");

    for case in &fixture.media_binary_cases {
        let outcome = engine.extract_media_binary(MediaBinaryRequest {
            request_body: case.request_body.as_deref(),
            slot: case.slot,
            request_endpoint: case.request_endpoint.as_deref(),
        });
        assert_eq!(
            outcome.status, case.expected_status,
            "[{}] status mismatch",
            case.name
        );
        match (&outcome.media, &case.expected_media) {
            (None, None) => {}
            (Some(actual), Some(expected)) => {
                assert_eq!(actual.slot, expected.slot, "[{}] slot mismatch", case.name);
                assert_eq!(
                    actual.media_type, expected.media_type,
                    "[{}] media_type mismatch",
                    case.name
                );
                assert_eq!(
                    actual.mime_type, expected.mime_type,
                    "[{}] mime_type mismatch",
                    case.name
                );
                assert_eq!(
                    actual.data.len(),
                    expected.size_bytes,
                    "[{}] decoded byte len mismatch",
                    case.name
                );
                let expected_bytes = base64::engine::general_purpose::STANDARD
                    .decode(&expected.data_b64)
                    .expect("expected data_b64 must decode");
                assert_eq!(
                    actual.data, expected_bytes,
                    "[{}] decoded bytes mismatch",
                    case.name
                );
            }
            (actual, expected) => {
                panic!(
                    "[{}] media presence mismatch: actual={actual:?}, expected={expected:?}",
                    case.name
                );
            }
        }
    }
}
