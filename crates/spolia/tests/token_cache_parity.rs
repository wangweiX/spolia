//! End-to-end parity, cross-stage digest sharing, vocabulary isolation, and concurrency tests
//! for the opt-in sharded cross-request [`TokenCache`] and [`CachedTokenizer`].

#![forbid(unsafe_code)]

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use common::normalize_full_to_summary;
use rustc_hash::FxHashMap;
use serde_json::json;
use spolia::{
    AnalysisInput, AnalysisReport, BoundedParallelExecutor, CachedTokenizer, Engine,
    FallbackTokenizer, Locale, O200kTokenizer, TokenCache, TokenCounter,
};

fn input_for(id: &str, model: &str, endpoint: &str) -> AnalysisInput {
    AnalysisInput {
        request_id: id.into(),
        model_name: model.into(),
        request_endpoint: Some(endpoint.into()),
        ..AnalysisInput::default()
    }
}

fn assert_summary_matches_full(summary: &AnalysisReport, full: &AnalysisReport, label: &str) {
    assert_eq!(
        *summary,
        normalize_full_to_summary(full.clone()),
        "{label}: SummaryOnly report must match normalized Full report bit-for-bit"
    );
}

fn push_json_elem(root: &mut serde_json::Value, key: &str, item: serde_json::Value) {
    if let Some(arr) = root.get_mut(key).and_then(serde_json::Value::as_array_mut) {
        arr.push(item);
    }
}

type ProtocolTurnCase = (&'static str, &'static str, &'static str, String, String);

fn build_four_protocol_turns() -> Result<Vec<ProtocolTurnCase>, serde_json::Error> {
    let sys_prompt = concat!(
        "You are a systems architect auditing multi-turn LLM gateways.\n\n",
        "# Project Context\n\n## CLAUDE.md\nPreserve strict linear bounds and zero unsafe code.\n\n",
        "<available_skills><skill name=\"audit\">Verify token conservation invariants across turns.</skill></available_skills>\n"
    );
    let escaped_big =
        "fn cache_probe(idx: usize) -> u64 { idx as u64 + 1 } // \"quoted\" 中文\n".repeat(7_000);
    let unescaped_big =
        "UNESCAPED_LOG_STREAM_TOKEN_CACHE_PARITY_0123456789_ABCDEFGHIJKLMNOPQRSTUVWXYZ "
            .repeat(6_000);
    assert!(escaped_big.len() > 420 * 1024);
    assert!(unescaped_big.len() > 420 * 1024);

    let chat_t1 = json!({
        "model": "gpt-4o",
        "tools": [{
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Reads a repository file cleanly.",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
            }
        }],
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "Inspect the main module and summarize findings in detail."},
            {
                "role": "assistant",
                "content": "Reading the requested workspace files now for inspection.",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{\"path\":\"/repo/src/lib.rs\"}"}
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "name": "read_file", "content": escaped_big}
        ]
    });
    let mut chat_t2 = chat_t1.clone();
    push_json_elem(
        &mut chat_t2,
        "messages",
        json!({"role": "user", "content": "Now inspect the second plain unescaped trace buffer as well."}),
    );
    push_json_elem(
        &mut chat_t2,
        "messages",
        json!({"role": "assistant", "content": unescaped_big}),
    );

    let resp_t1 = json!({
        "model": "gpt-5",
        "instructions": sys_prompt,
        "tools": [{"type": "function", "name": "read_file", "parameters": {"type": "object"}}],
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Audit responses turn one context cleanly."}]},
            {"type": "function_call", "call_id": "fc_1", "name": "read_file", "arguments": "{\"path\":\"/repo/src/main.rs\"}"},
            {"type": "function_call_output", "call_id": "fc_1", "output": escaped_big}
        ]
    });
    let mut resp_t2 = resp_t1.clone();
    push_json_elem(
        &mut resp_t2,
        "input",
        json!({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": unescaped_big}]}),
    );

    let anth_t1 = json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": 1024,
        "system": sys_prompt,
        "tools": [{
            "name": "read_file",
            "description": "Reads a repository file cleanly.",
            "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}
        }],
        "messages": [
            {"role": "user", "content": "Inspect the Anthropic multi-turn trace buffer carefully."},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Invoking read_file to inspect source."},
                    {"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {"path": "/repo/src/lib.rs"}}
                ]
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": escaped_big}
                ]
            }
        ]
    });
    let mut anth_t2 = anth_t1.clone();
    push_json_elem(
        &mut anth_t2,
        "messages",
        json!({"role": "assistant", "content": unescaped_big}),
    );

    let gem_t1 = json!({
        "systemInstruction": {"parts": [{"text": sys_prompt}]},
        "tools": [{
            "functionDeclarations": [{
                "name": "read_file",
                "description": "Reads a repository file cleanly.",
                "parameters": {"type": "OBJECT", "properties": {"path": {"type": "STRING"}}}
            }]
        }],
        "contents": [
            {"role": "user", "parts": [{"text": "Inspect the Gemini multi-turn trace buffer carefully."}]},
            {"role": "model", "parts": [{"functionCall": {"name": "read_file", "args": {"path": "/repo/src/lib.rs"}}}]},
            {"role": "user", "parts": [{"functionResponse": {"name": "read_file", "response": {"output": escaped_big}}}]}
        ]
    });
    let mut gem_t2 = gem_t1.clone();
    push_json_elem(
        &mut gem_t2,
        "contents",
        json!({"role": "model", "parts": [{"text": unescaped_big}]}),
    );

    Ok(vec![
        (
            "chat",
            "gpt-4o",
            "/v1/chat/completions",
            serde_json::to_string(&chat_t1)?,
            serde_json::to_string(&chat_t2)?,
        ),
        (
            "responses",
            "gpt-5",
            "/v1/responses",
            serde_json::to_string(&resp_t1)?,
            serde_json::to_string(&resp_t2)?,
        ),
        (
            "anthropic",
            "claude-sonnet-4-5",
            "/v1/messages",
            serde_json::to_string(&anth_t1)?,
            serde_json::to_string(&anth_t2)?,
        ),
        (
            "gemini",
            "gemini-2.5-pro",
            "/v1beta/models/gemini-2.5-pro:generateContent",
            serde_json::to_string(&gem_t1)?,
            serde_json::to_string(&gem_t2)?,
        ),
    ])
}

#[test]
fn default_engine_is_stateless_and_opt_in_builder_helpers_work() {
    let default_engine = Engine::new().expect("default engine");
    assert!(default_engine.token_cache().is_none());

    let cached_engine = Engine::builder()
        .with_token_cache_capacity(128)
        .build()
        .expect("cached engine");
    let cache = cached_engine.token_cache().expect("opt-in cache present");
    assert_eq!(cache.capacity(), 128);
    assert!(cache.is_empty());
}

#[test]
fn multi_turn_four_protocol_parity_across_detail_ingress_threads_and_locales() {
    let cases = build_four_protocol_turns().expect("serialize protocol turns");
    let cache = TokenCache::shared(4_096);

    for (name, model, endpoint, turn1, turn2) in &cases {
        cache.clear();
        let meta1 = input_for(&format!("{name}-t1"), model, endpoint);
        let meta2 = input_for(&format!("{name}-t2"), model, endpoint);

        for locale in [Locale::En, Locale::ZhCn] {
            let uncached_ref = Engine::builder()
                .locale(locale)
                .bpe_max_threads(1)
                .build()
                .expect("uncached ref");
            let ref_t1 = uncached_ref.analyze_bytes(&meta1, Some(turn1.as_bytes()));
            let ref_t2 = uncached_ref.analyze_bytes(&meta2, Some(turn2.as_bytes()));

            for (fast, threads) in [(true, 1usize), (true, 4), (false, 4)] {
                let engine = Engine::builder()
                    .locale(locale)
                    .fast_json_ingress(fast)
                    .bpe_max_threads(threads)
                    .token_cache(Arc::clone(&cache))
                    .build()
                    .expect("cached engine");

                let got_t1 = engine.analyze_bytes(&meta1, Some(turn1.as_bytes()));
                assert_eq!(
                    got_t1, ref_t1,
                    "{name} t1 full mismatch locale={locale:?} fast={fast} threads={threads}"
                );
                let got_t2 = engine.analyze_bytes(&meta2, Some(turn2.as_bytes()));
                assert_eq!(
                    got_t2, ref_t2,
                    "{name} t2 full mismatch locale={locale:?} fast={fast} threads={threads}"
                );
                let sum_t2 = engine.analyze_summary_bytes(&meta2, Some(turn2.as_bytes()));
                assert_summary_matches_full(
                    &sum_t2,
                    &ref_t2,
                    &format!("{name} t2 summary locale={locale:?} fast={fast} threads={threads}"),
                );
            }
        }
        let stats = cache.stats();
        assert!(
            stats.hits > 0 && stats.misses > 0,
            "{name} expected cache hits & misses, got {stats:?}"
        );
    }
}

#[test]
fn cross_stage_and_cross_encoding_share_canonical_digest_with_zero_misses() {
    let cache = TokenCache::shared(512);
    let escaped_text = "fn shared_digest_line(v: u64) -> u64 { v * 3 } // 中文\n".repeat(8_000);
    let plain_text = "UNESCAPED_CANONICAL_DIGEST_ENTRY_0123456789_ABCDEF ".repeat(9_000);
    assert!(escaped_text.len() > 420 * 1024);
    assert!(plain_text.len() > 420 * 1024);

    let body_std = serde_json::to_string(&json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "tool", "name": "cat_escaped", "content": escaped_text},
            {"role": "tool", "name": "cat_plain", "content": plain_text}
        ]
    }))
    .expect("body_std");
    // Alternate JSON encoding replacing `\n` with `\u000a` decodes to the identical UTF-8 bytes.
    let body_unicode_escape = body_std.replace(r"\n", r"\u000a");
    assert_ne!(body_std, body_unicode_escape);

    let meta = input_for("cross-stage", "gpt-4o", "/v1/chat/completions");
    let baseline = Engine::builder()
        .bpe_max_threads(1)
        .build()
        .expect("baseline")
        .analyze_bytes(&meta, Some(body_std.as_bytes()));

    // Warm via Stage-1 slow DOM path (`fast_json_ingress(false)`).
    let slow_engine = Engine::builder()
        .fast_json_ingress(false)
        .bpe_max_threads(4)
        .token_cache(Arc::clone(&cache))
        .build()
        .expect("slow cached");
    assert_eq!(
        slow_engine.analyze_bytes(&meta, Some(body_std.as_bytes())),
        baseline
    );
    assert!(cache.stats().misses >= 2);
    cache.reset_stats();

    // Verify Stage-0 fast ingress (1T & 4T, Full & SummaryOnly, `\n` & `\u000a`) gets 100% hits!
    for threads in [1usize, 4] {
        let fast_engine = Engine::builder()
            .fast_json_ingress(true)
            .bpe_max_threads(threads)
            .token_cache(Arc::clone(&cache))
            .build()
            .expect("fast cached");
        for (enc_label, raw) in [("std", &body_std), ("u000a", &body_unicode_escape)] {
            cache.reset_stats();
            let full = fast_engine.analyze_bytes(&meta, Some(raw.as_bytes()));
            assert_eq!(
                full, baseline,
                "full mismatch {enc_label} threads={threads}"
            );
            let st_full = cache.stats();
            assert_eq!(
                st_full.misses, 0,
                "expected zero Stage-0 misses on warm cache ({enc_label} {threads}T full): {st_full:?}"
            );
            assert!(st_full.hits >= 2, "expected Stage-0 hits: {st_full:?}");

            cache.reset_stats();
            let sum = fast_engine.analyze_summary_bytes(&meta, Some(raw.as_bytes()));
            assert_summary_matches_full(
                &sum,
                &baseline,
                &format!("summary {enc_label} {threads}T"),
            );
            let st_sum = cache.stats();
            assert_eq!(
                st_sum.misses, 0,
                "expected zero Stage-0 misses on warm cache ({enc_label} {threads}T summary): {st_sum:?}"
            );
            assert!(
                st_sum.hits >= 2,
                "expected Stage-0 summary hits: {st_sum:?}"
            );
        }
    }
}

struct SpyCustomCounter {
    factor: u64,
    ns: Option<&'static str>,
    single_calls: AtomicUsize,
    batch_calls: AtomicUsize,
}

impl SpyCustomCounter {
    fn new(factor: u64, ns: Option<&'static str>) -> Self {
        Self {
            factor,
            ns,
            single_calls: AtomicUsize::new(0),
            batch_calls: AtomicUsize::new(0),
        }
    }

    fn counts(&self) -> (usize, usize) {
        (
            self.single_calls.load(Ordering::SeqCst),
            self.batch_calls.load(Ordering::SeqCst),
        )
    }
}

impl TokenCounter for SpyCustomCounter {
    fn name(&self) -> &'static str {
        "o200k_base"
    }

    fn cache_namespace(&self) -> Option<&str> {
        self.ns
    }

    fn count_tokens(&self, text: &str) -> u64 {
        self.single_calls.fetch_add(1, Ordering::SeqCst);
        (text.len() as u64) * self.factor
    }

    fn count_tokens_batch(&self, texts: &[&str]) -> Vec<u64> {
        self.batch_calls.fetch_add(1, Ordering::SeqCst);
        texts
            .iter()
            .map(|s| (s.len() as u64) * self.factor)
            .collect()
    }
}

fn build_byte_ranks(merges: &[(&[u8], u32)]) -> FxHashMap<Vec<u8>, u32> {
    let mut ranks = FxHashMap::default();
    for b in 0u8..=255 {
        ranks.insert(vec![b], u32::from(b));
    }
    for &(tok, rank) in merges {
        ranks.insert(tok.to_vec(), rank);
    }
    ranks
}

fn build_with_tok(
    tok: Arc<dyn TokenCounter>,
    cache: &Arc<TokenCache>,
) -> Result<Engine, spolia::SpoliaError> {
    Engine::builder()
        .tokenizer(tok)
        .token_cache(Arc::clone(cache))
        .build()
}

#[test]
fn vocabulary_and_custom_counter_isolation_eliminates_repeat_calls_without_poisoning() {
    let cache = TokenCache::shared(1_024);
    let text = "abcd".repeat(64); // 256 bytes
    let body = serde_json::to_string(&json!({
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": text}]
    }))
    .expect("body");
    let meta = input_for("iso", "gpt-4o", "/v1/chat/completions");

    let tok_a = Arc::new(
        O200kTokenizer::from_ranks(build_byte_ranks(&[
            (b"ab", 256),
            (b"cd", 257),
            (b"abcd", 258),
        ]))
        .expect("ranks a"),
    );
    let tok_b = Arc::new(O200kTokenizer::from_ranks(build_byte_ranks(&[])).expect("ranks b"));
    let spy_a = Arc::new(SpyCustomCounter::new(2, None));
    let spy_b = Arc::new(SpyCustomCounter::new(5, None));
    let shared_ns_1 = Arc::new(SpyCustomCounter::new(3, Some("shared-v1")));
    let shared_ns_2 = Arc::new(SpyCustomCounter::new(3, Some("shared-v1")));

    let eng_global = Engine::builder()
        .token_cache(Arc::clone(&cache))
        .build()
        .expect("global");
    let eng_a = build_with_tok(tok_a, &cache).expect("eng_a");
    let eng_b = build_with_tok(tok_b, &cache).expect("eng_b");
    let eng_fb = build_with_tok(Arc::new(FallbackTokenizer), &cache).expect("eng_fb");
    let eng_spy_a =
        build_with_tok(Arc::clone(&spy_a) as Arc<dyn TokenCounter>, &cache).expect("spy_a");
    let eng_spy_b =
        build_with_tok(Arc::clone(&spy_b) as Arc<dyn TokenCounter>, &cache).expect("spy_b");
    let eng_ns1 =
        build_with_tok(Arc::clone(&shared_ns_1) as Arc<dyn TokenCounter>, &cache).expect("ns1");
    let eng_ns2 =
        build_with_tok(Arc::clone(&shared_ns_2) as Arc<dyn TokenCounter>, &cache).expect("ns2");

    let r_global = eng_global.analyze_bytes(&meta, Some(body.as_bytes()));
    let r_a = eng_a.analyze_bytes(&meta, Some(body.as_bytes()));
    let r_b = eng_b.analyze_bytes(&meta, Some(body.as_bytes()));
    let r_fb = eng_fb.analyze_bytes(&meta, Some(body.as_bytes()));
    let r_sa = eng_spy_a.analyze_bytes(&meta, Some(body.as_bytes()));
    let r_sb = eng_spy_b.analyze_bytes(&meta, Some(body.as_bytes()));
    let r_n1 = eng_ns1.analyze_bytes(&meta, Some(body.as_bytes()));
    let r_n2 = eng_ns2.analyze_bytes(&meta, Some(body.as_bytes()));

    assert_eq!(r_a.summary.prompt_tokens, 64 + 4);
    assert_eq!(r_b.summary.prompt_tokens, 256 + 4);
    assert_eq!(r_fb.summary.prompt_tokens, 64 + 4);
    assert_ne!(r_global.summary.prompt_tokens, r_b.summary.prompt_tokens);
    assert_eq!(r_sa.summary.prompt_tokens, 512 + 4);
    assert_eq!(r_sb.summary.prompt_tokens, 1280 + 4);
    assert_eq!(r_n1.summary.prompt_tokens, 768 + 4);
    assert_eq!(r_n2.summary.prompt_tokens, 768 + 4);
    assert_eq!(spy_a.counts(), (0, 1));
    assert_eq!(shared_ns_1.counts(), (0, 1));
    assert_eq!(shared_ns_2.counts(), (0, 0));

    let r_sa_repeat = eng_spy_a.analyze_bytes(&meta, Some(body.as_bytes()));
    assert_eq!(r_sa_repeat, r_sa);
    assert_eq!(spy_a.counts(), (0, 1));

    let standalone = CachedTokenizer::new(Arc::new(O200kTokenizer::global()), Arc::clone(&cache));
    cache.reset_stats();
    assert_eq!(
        standalone.count_tokens(&text),
        O200kTokenizer::global().count_tokens(&text)
    );
    assert_eq!((cache.stats().hits, cache.stats().misses), (1, 0));
}

#[test]
fn concurrent_multithreaded_gateway_stress_preserves_determinism_and_capacity_bound() {
    let cache = TokenCache::shared(48);
    let budget = BoundedParallelExecutor::shared(4);
    let engine = Arc::new(
        Engine::builder()
            .bpe_max_threads(4)
            .parallel_executor(budget)
            .token_cache(Arc::clone(&cache))
            .build()
            .expect("gateway engine"),
    );
    let baseline_engine = Engine::builder()
        .bpe_max_threads(1)
        .build()
        .expect("baseline engine");

    let payloads: Vec<String> = (0..16usize)
        .map(|i| {
            let shared_sys =
                "Shared multi-tenant gateway system prompt block with deterministic caching rules.\n"
                    .repeat(4);
            let big = if i % 4 == 0 {
                format!("span_{i}_log_entry_0123456789\n").repeat(16_000)
            } else {
                format!("unique_turn_payload_index_{i}_content_body_for_eviction_check ").repeat(8)
            };
            serde_json::to_string(&json!({
                "model": "gpt-4o",
                "messages": [
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": format!("Turn query number {i} asking for a detailed summary of the workspace.")},
                    {"role": "tool", "name": "read_file", "content": big}
                ]
            }))
            .expect("serialize payload")
        })
        .collect();

    let expected: Vec<AnalysisReport> = payloads
        .iter()
        .enumerate()
        .map(|(i, body)| {
            let meta = input_for(&format!("stress-{i}"), "gpt-4o", "/v1/chat/completions");
            baseline_engine.analyze_bytes(&meta, Some(body.as_bytes()))
        })
        .collect();

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(8);
        for worker in 0..8usize {
            let eng = Arc::clone(&engine);
            let payloads_ref = &payloads;
            let expected_ref = &expected;
            handles.push(scope.spawn(move || {
                for round in 0..3usize {
                    for idx in 0..payloads_ref.len() {
                        let i = (idx + worker + round) % payloads_ref.len();
                        let meta =
                            input_for(&format!("stress-{i}"), "gpt-4o", "/v1/chat/completions");
                        let got = eng.analyze_bytes(&meta, Some(payloads_ref[i].as_bytes()));
                        assert_eq!(
                            got, expected_ref[i],
                            "worker={worker} round={round} idx={i}"
                        );
                    }
                }
            }));
        }
        for h in handles {
            h.join().expect("worker must not panic");
        }
    });

    let stats = cache.stats();
    assert!(
        stats.entries <= 48,
        "cache exceeded capacity bound 48: {stats:?}"
    );
    assert!(
        stats.evictions > 0,
        "expected evictions under 48 cap: {stats:?}"
    );
    assert!(stats.hits > 0, "expected concurrent hits: {stats:?}");
}
