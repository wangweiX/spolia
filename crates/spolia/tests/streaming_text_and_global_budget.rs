//! Integration test shackles for single-batch tokenization, process-wide concurrency budgets,
//! deadlock-free two-stage custom executors, and SWAR UTF-8 / register-packed BPE memo parity.

#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::json;
use spolia::types::count_utf8_chars;
use spolia::{
    AnalysisInput, BoundedParallelExecutor, Engine, O200kTokenizer, ParallelExecutor, TokenCounter,
};

#[derive(Debug)]
struct SpyTokenCounter {
    inner: O200kTokenizer,
    single_calls: AtomicUsize,
    batch_calls: AtomicUsize,
}

impl SpyTokenCounter {
    fn new(max_threads: usize) -> Self {
        Self {
            inner: O200kTokenizer::global().with_max_threads(max_threads),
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

    fn reset(&self) {
        self.single_calls.store(0, Ordering::SeqCst);
        self.batch_calls.store(0, Ordering::SeqCst);
    }
}

impl TokenCounter for SpyTokenCounter {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn count_tokens(&self, text: &str) -> u64 {
        self.single_calls.fetch_add(1, Ordering::SeqCst);
        self.inner.count_tokens(text)
    }

    fn count_tokens_batch(&self, texts: &[&str]) -> Vec<u64> {
        self.batch_calls.fetch_add(1, Ordering::SeqCst);
        self.inner.count_tokens_batch(texts)
    }
}

fn chat_input(id: &str) -> AnalysisInput {
    AnalysisInput {
        request_id: id.into(),
        model_name: "gpt-4o".into(),
        capability: Some("chat".into()),
        request_endpoint: Some("/v1/chat/completions".into()),
        ..AnalysisInput::default()
    }
}

fn responses_input(id: &str) -> AnalysisInput {
    AnalysisInput {
        request_id: id.into(),
        model_name: "gpt-5".into(),
        capability: Some("responses".into()),
        request_endpoint: Some("/v1/responses".into()),
        ..AnalysisInput::default()
    }
}

fn build_comprehensive_chat_payload() -> Result<String, serde_json::Error> {
    let sys_prompt = concat!(
        "You are a systems engineer auditing a workspace.\n\n",
        "# Project Context\n\n## AGENTS.md\nKeep O(N) guarantees.\n\n",
        "<available_skills><skill name=\"audit\">Check invariants.</skill></available_skills>\n\n",
        "<system-reminder>Verify token conservation.</system-reminder>\n"
    );
    let large_file_body =
        "fn audit_line(x: u64) -> u64 { x + 1 } // 上下文校准检查\n".repeat(1_500);
    let payload = json!({
        "model": "gpt-4o",
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "audit_result",
                "schema": {
                    "type": "object",
                    "properties": { "ok": { "type": "boolean" } },
                    "required": ["ok"]
                }
            }
        },
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "mcp__repo__inspect",
                    "description": "Inspect repository files.",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "Run read-only shell commands.",
                    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}
                }
            }
        ],
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "Inspect alpha.rs and beta.rs then run status."},
            {
                "role": "assistant",
                "content": "<think>Plan multi-file read and JSON tool check.</think>Calling tools now.",
                "tool_calls": [
                    {
                        "id": "call_multi_1",
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "arguments": "{\"command\":\"cat /repo/src/alpha.rs /repo/src/beta.rs\"}"
                        }
                    },
                    {
                        "id": "call_json_2",
                        "type": "function",
                        "function": {
                            "name": "mcp__repo__inspect",
                            "arguments": "{\"path\":\"/repo/Cargo.toml\"}"
                        }
                    }
                ]
            },
            {
                "role": "tool",
                "tool_call_id": "call_multi_1",
                "name": "bash",
                "content": large_file_body
            },
            {
                "role": "tool",
                "tool_call_id": "call_json_2",
                "name": "mcp__repo__inspect",
                "content": "{\"status\":\"ok\",\"files\":[\"alpha.rs\",\"beta.rs\"]}"
            },
            {
                "role": "assistant",
                "content": "Checking XML call path.\n<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"/repo/README.md\"}}</tool_call>"
            },
            {
                "role": "user",
                "content": "<tool_response name=\"read_file\">README content line 1\nREADME line 2</tool_response>\nNow summarize."
            },
            {
                "role": "observer",
                "content": "Custom fallback role audit note."
            }
        ]
    });
    serde_json::to_string(&payload)
}

fn build_comprehensive_responses_payload() -> Result<String, serde_json::Error> {
    let long_output = "fn responses_trace() -> bool { true } // 响应链路检查\n".repeat(1_400);
    let payload = json!({
        "model": "gpt-5",
        "instructions": "Follow deterministic auditing guidelines.\n\n<system-reminder>Keep outputs concise.</system-reminder>",
        "text": {
            "format": {
                "type": "json_schema",
                "name": "resp_summary",
                "schema": {"type": "object", "properties": {"score": {"type": "integer"}}}
            }
        },
        "tools": [
            {"type": "function", "name": "read_file", "parameters": {"type": "object"}},
            {"type": "web_search_preview"}
        ],
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Audit responses items."}]
            },
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "Checking files and web refs."}],
                "encrypted_content": "QUJDRA==".repeat(16)
            },
            {
                "type": "function_call",
                "call_id": "fc_1",
                "name": "read_file",
                "arguments": "{\"path\":\"/repo/src/lib.rs\"}"
            },
            {
                "type": "function_call_output",
                "call_id": "fc_1",
                "output": long_output
            },
            {
                "type": "custom_tool_call",
                "call_id": "ct_1",
                "name": "apply_patch",
                "input": "*** Begin Patch\n*** End Patch"
            },
            {
                "type": "custom_tool_call_output",
                "call_id": "ct_1",
                "output": "{\"applied\":true}"
            },
            {
                "type": "code_interpreter_call",
                "id": "ci_1",
                "code": "print(sum(range(10)))",
                "outputs": [{"type": "logs", "logs": "45\n"}]
            },
            {
                "type": "mcp_call",
                "id": "mcp_1",
                "server_label": "repo",
                "name": "search",
                "arguments": "{\"q\":\"spolia\"}",
                "output": long_output
            },
            {
                "type": "web_search_call",
                "id": "ws_1",
                "action": {"type": "search", "query": "rust bpe tokenizer"}
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Audit complete."}]
            }
        ]
    });
    serde_json::to_string(&payload)
}

#[test]
fn c1_single_batch_tokenization_shackle_for_chat_and_responses() {
    let spy = Arc::new(SpyTokenCounter::new(4));
    let spy_engine = Engine::builder()
        .tokenizer(Arc::clone(&spy) as Arc<dyn TokenCounter>)
        .build()
        .expect("build spy engine");
    let default_engine = Engine::new().expect("build default engine");

    let chat_body = build_comprehensive_chat_payload().expect("serialize chat payload");
    let chat_meta = chat_input("c1-chat");
    let spy_chat = spy_engine.analyze_bytes(&chat_meta, Some(chat_body.as_bytes()));
    assert_eq!(
        spy.counts(),
        (0, 1),
        "Chat extraction must execute zero single calls and exactly one batch tokenization call"
    );
    let default_chat = default_engine.analyze_bytes(&chat_meta, Some(chat_body.as_bytes()));
    assert_eq!(
        spy_chat, default_chat,
        "Spy single-batch Chat report must match default fused Engine bit-for-bit"
    );

    spy.reset();
    let resp_body = build_comprehensive_responses_payload().expect("serialize responses payload");
    let resp_meta = responses_input("c1-responses");
    let spy_resp = spy_engine.analyze_bytes(&resp_meta, Some(resp_body.as_bytes()));
    assert_eq!(
        spy.counts(),
        (0, 1),
        "Responses extraction must execute zero single calls and exactly one batch tokenization call"
    );
    let default_resp = default_engine.analyze_bytes(&resp_meta, Some(resp_body.as_bytes()));
    assert_eq!(
        spy_resp, default_resp,
        "Spy single-batch Responses report must match default fused Engine bit-for-bit"
    );
}

#[derive(Debug)]
struct BudgetSpyExecutor {
    budget: Arc<BoundedParallelExecutor>,
    peak_active: AtomicUsize,
    stage_runs: AtomicUsize,
}

impl ParallelExecutor for BudgetSpyExecutor {
    fn execute_stages(&self, max_workers: usize, stages: &[&(dyn Fn() + Sync)]) {
        let wrapped: Vec<Box<dyn Fn() + Sync + '_>> = stages
            .iter()
            .map(|&stage| -> Box<dyn Fn() + Sync + '_> {
                Box::new(move || {
                    self.stage_runs.fetch_add(1, Ordering::Relaxed);
                    let active = self.budget.active_workers();
                    self.peak_active.fetch_max(active, Ordering::AcqRel);
                    stage();
                })
            })
            .collect();
        let refs: Vec<&(dyn Fn() + Sync)> = wrapped.iter().map(|b| b.as_ref()).collect();
        self.budget.execute_stages(max_workers, &refs);
    }
}

#[test]
fn global_concurrency_budget_caps_active_workers_across_8_concurrent_engines() {
    let budget = BoundedParallelExecutor::shared(3);
    assert_eq!(budget.max_concurrent_workers(), 3);
    assert_eq!(budget.available_workers(), 3);
    assert_eq!(budget.active_workers(), 0);

    let spy_exec = Arc::new(BudgetSpyExecutor {
        budget: Arc::clone(&budget),
        peak_active: AtomicUsize::new(0),
        stage_runs: AtomicUsize::new(0),
    });

    let msg_text =
        "2026-12-19 INFO 并发预算硬隔离测试 fn budget_check() { let x = 1; }\n".repeat(1_800);
    let body = serde_json::to_string(&json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": msg_text},
            {"role": "assistant", "content": msg_text},
            {"role": "user", "content": msg_text},
            {"role": "assistant", "content": msg_text},
            {"role": "user", "content": msg_text},
            {"role": "assistant", "content": msg_text},
            {"role": "user", "content": msg_text},
            {"role": "assistant", "content": msg_text}
        ]
    }))
    .expect("serialize budget body");
    let meta = chat_input("budget-test");
    let expected = Engine::builder()
        .bpe_max_threads(1)
        .build()
        .expect("1T")
        .analyze_bytes(&meta, Some(body.as_bytes()));

    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..8 {
            let exec: Arc<dyn ParallelExecutor> =
                Arc::clone(&spy_exec) as Arc<dyn ParallelExecutor>;
            let body_ref = body.as_bytes();
            let meta_ref = &meta;
            let expected_ref = &expected;
            handles.push(scope.spawn(move || {
                let engine = Engine::builder()
                    .bpe_max_threads(8)
                    .parallel_executor(exec)
                    .build()
                    .expect("build bounded engine");
                let report = engine.analyze_bytes(meta_ref, Some(body_ref));
                assert_eq!(&report, expected_ref);
            }));
        }
        for handle in handles {
            handle.join().expect("worker thread must not panic");
        }
    });

    assert!(spy_exec.stage_runs.load(Ordering::Relaxed) > 0);
    assert!(
        spy_exec.peak_active.load(Ordering::Acquire) <= 3,
        "global budget exceeded: peak_active={}",
        spy_exec.peak_active.load(Ordering::Acquire)
    );
    assert_eq!(budget.active_workers(), 0, "all permits must be released");
    assert_eq!(budget.available_workers(), 3);
}

#[derive(Debug)]
struct SequentialExecutor {
    calls: AtomicUsize,
}

impl ParallelExecutor for SequentialExecutor {
    fn execute_stages(&self, _max_workers: usize, stages: &[&(dyn Fn() + Sync)]) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        for stage in stages {
            stage();
        }
    }
}

#[test]
fn sequential_custom_executor_never_deadlocks_on_two_stage_batch_and_matches_exact_tokens() {
    let seq_exec = Arc::new(SequentialExecutor {
        calls: AtomicUsize::new(0),
    });
    let big_cjk = "测试顺序执行器无死锁验证 fn stage_safe() -> usize { 42 }\n".repeat(4_500);
    let big_ascii = "pub fn deterministic_split(v: usize) -> usize { v * 2 }\n".repeat(4_500);

    let global_tok = O200kTokenizer::global();
    let batch = [big_cjk.as_str(), big_ascii.as_str(), big_cjk.as_str()];
    let seq_counts = global_tok.count_tokens_batch_with_executor(&batch, 8, seq_exec.as_ref());
    let ref_counts = global_tok.count_tokens_batch_with_max_threads(&batch, 1);
    assert_eq!(seq_counts, ref_counts);
    assert!(seq_exec.calls.load(Ordering::Relaxed) >= 1);

    let engine = Engine::builder()
        .bpe_max_threads(8)
        .parallel_executor(Arc::clone(&seq_exec) as Arc<dyn ParallelExecutor>)
        .build()
        .expect("build seq engine");
    let body = serde_json::to_string(&json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": big_cjk},
            {"role": "assistant", "content": big_ascii}
        ]
    }))
    .expect("serialize");
    let meta = chat_input("seq-exec");
    let rep_seq = engine.analyze_bytes(&meta, Some(body.as_bytes()));
    let rep_ref = Engine::builder()
        .bpe_max_threads(1)
        .build()
        .expect("1T")
        .analyze_bytes(&meta, Some(body.as_bytes()));
    assert_eq!(rep_seq, rep_ref);
}

#[test]
fn swar_utf8_char_count_and_register_packed_memo_parity() {
    let sample = "0123456789abcdef£éαβγ上下文校准🚀🧪🦀a\nb\tc";
    let repeated = sample.repeat(257);
    for offset in 0..16 {
        let start = repeated
            .char_indices()
            .find(|&(idx, _)| idx >= offset)
            .map_or(repeated.len(), |(idx, _)| idx);
        let slice = &repeated[start..];
        assert_eq!(
            count_utf8_chars(slice),
            slice.chars().count(),
            "SWAR char count mismatch at offset {offset}"
        );
    }

    // Exercise 1..=80-byte ASCII & CJK pieces across Tiny (3..=7), Mid (8..=16), Large (17..=64), and >64B tiers
    let mut mixed = String::new();
    for len in 1..=80 {
        let token = "x".repeat(len);
        mixed.push_str(&token);
        mixed.push(' ');
        mixed.push_str(&token);
        mixed.push('\n');
    }
    let cjk_units = [
        "中",
        "中文",
        "上下文",
        "前缀缓存归因",
        "超长多字节分词测试片段验证🚀",
    ];
    for u in cjk_units {
        for _ in 0..8 {
            mixed.push_str(u);
            mixed.push(' ');
        }
        mixed.push('\n');
    }
    let big_mixed = mixed.repeat(60);
    let tok = O200kTokenizer::from_embedded().expect("o200k");
    let expected = tok.count_tokens_with_max_threads(&big_mixed, 1);
    for threads in [1, 2, 4, 8] {
        assert_eq!(
            tok.count_tokens_with_max_threads(&big_mixed, threads),
            expected,
            "memoized BPE mismatch at threads={threads}"
        );
    }
}

#[test]
fn multi_span_l2_tiled_full_and_summary_match_across_thread_budgets_and_sequential_executor() {
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;

    // Build a > 17 MiB multi-span payload exercising QuoteCursor (`>= 4 MiB`), direct L2-tiled
    // escaped/unescaped decoding, prevalidated PNG, corrupted Data-URI, spoofed token, and dup key.
    let esc_unit = "2026-12-19 INFO \"quoted\" \\\\ path/mod.rs 上下文校准🚀\n";
    let esc_2m = esc_unit.repeat(36_000);
    let plain_1m = "UNESCAPED_LOG_ENTRY_0123456789_ABCDEFGHIJKLMNOPQRSTUVWXYZ ".repeat(18_500);
    let mut png = vec![
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x80, 0x08, 0x06, 0x00, 0x00, 0x00,
    ];
    png.resize(96 * 1024, 0x3C);
    let png_uri = format!("data:image/png;base64,{}", BASE64_STANDARD.encode(&png));
    let corrupt_uri = format!("data:image/png;base64,{}!@#", "QUFB".repeat(32_000));
    let spoof_uri = format!("\u{0000}SPOLIA_DU\u{0000}{}", "A".repeat(128 * 1024));
    let dead_dup = serde_json::to_string(&"dead_duplicate_key_span ".repeat(4_000)).expect("dup");

    let mut msgs = Vec::with_capacity(11);
    for i in 0..8 {
        msgs.push(
            json!({"role": "tool", "name": format!("t{i}"), "content": format!("s{i}:{esc_2m}")}),
        );
    }
    msgs.push(json!({"role": "tool", "name": "plain0", "content": plain_1m}));
    msgs.push(json!({"role": "tool", "name": "plain1", "content": plain_1m}));
    msgs.push(json!({
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": png_uri}},
            {"type": "image_url", "image_url": {"url": corrupt_uri}},
            {"type": "image_url", "image_url": {"url": spoof_uri}}
        ]
    }));
    let msgs_json = serde_json::to_string(&msgs).expect("msgs");
    let raw_body = format!(
        r#"{{"model":"gpt-4o","messages":[{{"role":"user","content":{dead_dup}}}],"messages":{msgs_json}}}"#
    );
    assert!(raw_body.len() > 17 * 1024 * 1024);

    let meta = chat_input("multi-span-ring-parity");
    let baseline = Engine::builder()
        .bpe_max_threads(1)
        .build()
        .expect("1T")
        .analyze_bytes(&meta, Some(raw_body.as_bytes()));
    assert!(baseline.supported);

    for budget in [1usize, 2, 4, 8] {
        let eng = Engine::builder()
            .bpe_max_threads(8)
            .parallel_executor(BoundedParallelExecutor::shared(budget))
            .build()
            .expect("bounded");
        let rep = eng.analyze_bytes(&meta, Some(raw_body.as_bytes()));
        assert_eq!(rep, baseline, "ring parity mismatch at budget={budget}");
        let sum = eng.analyze_summary_bytes(&meta, Some(raw_body.as_bytes()));
        assert_eq!(sum.summary, baseline.summary);
        assert_eq!(sum.categories, baseline.categories);
    }

    let seq_exec = Arc::new(SequentialExecutor {
        calls: AtomicUsize::new(0),
    });
    let seq_eng = Engine::builder()
        .bpe_max_threads(8)
        .parallel_executor(seq_exec)
        .build()
        .expect("seq");
    assert_eq!(
        seq_eng.analyze_bytes(&meta, Some(raw_body.as_bytes())),
        baseline
    );
}
