//! Synthetic workload payload generators for `bench_throughput`.
//!
//! Keeps core benchmark fixture synthesis isolated from timing loops while re-exporting 256 MiB
//! edge-media builders and isolated RSS probes from [`edge_and_rss`].

mod edge_and_rss;

use base64::Engine as _;
use serde_json::{Value, json};
use spolia::MAX_ANALYZE_BODY_BYTES;

pub use edge_and_rss::{
    build_256mb_corrupted_data_uri_payload, build_256mb_responses_image_gen_payload,
    chat_256m_input, format_payload_size, responses_256m_input, run_256mb_memory_comparison,
    run_256mb_streaming_json_benchmarks, run_isolated_rss_case,
};

pub fn sample_png_raw_base64(width: u32, height: u32, payload_bytes: usize) -> String {
    let mut raw = Vec::with_capacity(32 + payload_bytes);
    raw.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    raw.extend_from_slice(&13u32.to_be_bytes());
    raw.extend_from_slice(b"IHDR");
    raw.extend_from_slice(&width.to_be_bytes());
    raw.extend_from_slice(&height.to_be_bytes());
    raw.extend_from_slice(&[8, 2, 0, 0, 0, 0, 0, 0, 0]);
    raw.resize(raw.len() + payload_bytes, 0x5A);
    base64::engine::general_purpose::STANDARD.encode(raw)
}

pub fn sample_png_data_uri(width: u32, height: u32, payload_bytes: usize) -> String {
    format!(
        "data:image/png;base64,{}",
        sample_png_raw_base64(width, height, payload_bytes)
    )
}

pub fn sample_wav_base64(payload_bytes: usize) -> String {
    let mut raw = Vec::with_capacity(16 + payload_bytes);
    raw.extend_from_slice(b"RIFF\x24\x00\x00\x00WAVEfmt ");
    raw.resize(raw.len() + payload_bytes, 0x33);
    base64::engine::general_purpose::STANDARD.encode(raw)
}

pub fn build_chat_harness_payload() -> Result<String, serde_json::Error> {
    let system_prompt = format!(
        concat!(
            "You are a senior systems engineer working inside a repository.\n\n",
            "# Project Context\n\n## AGENTS.md\n{}\n\n## SOUL.md\n{}\n\n",
            "<available_skills><skill name=\"rust-review\">Check invariants.</skill></available_skills>\n\n",
            "<system-reminder>Always verify token conservation and zero allocations.</system-reminder>\n"
        ),
        "Follow workspace lints, keep modules deep, and enforce O(N) parsing guarantees.\n"
            .repeat(120),
        "Prioritize deterministic outputs, clean interfaces, and concise error handling.\n"
            .repeat(80),
    );
    let mut messages: Vec<Value> = vec![json!({"role": "system", "content": system_prompt})];
    for turn in 0..16 {
        let call_id = format!("call_{turn}");
        messages.push(json!({
            "role": "user",
            "content": format!(
                "Inspect module #{turn} and summarize hotspots and invariants.\n{}",
                "context line for realistic prompt size.\n".repeat(12)
            )
        }));
        messages.push(json!({
            "role": "assistant",
            "content": format!("<think>Check src/mod_{turn}.rs for clone smells.</think>Reading module #{turn}."),
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {"name": "read_file", "arguments": format!("{{\"path\":\"/repo/src/mod_{turn}.rs\"}}")}
            }]
        }));
        messages.push(json!({
            "role": "tool",
            "tool_call_id": call_id,
            "name": "read_file",
            "content": format!("pub fn handle_{turn}(input: &str) -> usize {{ input.len() }}\n").repeat(20)
        }));
    }
    let tools: Vec<Value> = (0..12)
        .map(|i| {
            json!({
                "type": "function",
                "function": {
                    "name": format!("mcp__repo__tool_{i}"),
                    "description": "Inspect workspace files and run diagnostics.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "limit": {"type": "integer"}
                        },
                        "required": ["path"]
                    }
                }
            })
        })
        .collect();
    serde_json::to_string(&json!({
        "model": "gpt-4o",
        "tools": tools,
        "messages": messages
    }))
}

pub fn build_responses_payload() -> Result<String, serde_json::Error> {
    let mut input_items: Vec<Value> = Vec::new();
    for turn in 0..14 {
        let cid = format!("fc_{turn}");
        input_items.push(json!({
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": format!("Analyze Responses turn {turn}.\n{}", "Detailed technical discussion across files and caches.\n".repeat(14))}]
        }));
        input_items.push(json!({
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": format!("Coalesced reasoning trace #{turn} checking token calibration and cache prefixes.")}],
            "encrypted_content": "E".repeat(512)
        }));
        input_items.push(json!({
            "type": "function_call",
            "call_id": cid,
            "name": "exec_command",
            "arguments": format!("{{\"cmd\":\"cat /repo/src/part_{turn}.rs\"}}")
        }));
        input_items.push(json!({
            "type": "function_call_output",
            "call_id": cid,
            "output": format!("fn part_{turn}() -> u64 {{ {turn} }}\n").repeat(28)
        }));
    }
    serde_json::to_string(&json!({
        "model": "gpt-5",
        "instructions": "You are a deterministic code reviewer.\n".repeat(40),
        "input": input_items
    }))
}

pub fn build_multi_image_payload() -> Result<String, serde_json::Error> {
    let slot0_png = sample_png_data_uri(1280, 720, 4096);
    let big_trailing_png = sample_png_data_uri(1920, 1080, 384 * 1024);
    let mut parts = vec![
        json!({"type": "text", "text": "Extract slot 0 quickly without touching trailing images."}),
        json!({"type": "image_url", "image_url": {"url": slot0_png}}),
    ];
    for _ in 0..4 {
        parts.push(json!({"type": "image_url", "image_url": {"url": big_trailing_png}}));
    }
    serde_json::to_string(&json!({
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": parts}]
    }))
}

pub fn build_extreme_12mb_media_payload() -> Result<String, serde_json::Error> {
    let tools: Vec<Value> = (0..20)
        .map(|i| {
            json!({
                "type": "function",
                "function": {
                    "name": format!("mcp__workspace__inspect_{i}"),
                    "description": "Inspect code, logs, diffs, and build artifacts across repositories.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "pattern": {"type": "string"},
                            "max_bytes": {"type": "integer"}
                        },
                        "required": ["path"]
                    }
                }
            })
        })
        .collect();
    let mut messages: Vec<Value> = Vec::new();
    for turn in 0..16 {
        messages.push(json!({
            "role": "user",
            "content": format!(
                "Turn #{turn}: review \"quoted\" escape sequences and\nmultiline logs:\n{}",
                "line with \"quotes\" and \\backslashes\\ for realistic escaping.\n".repeat(12)
            )
        }));
        messages.push(json!({
            "role": "assistant",
            "content": format!("Checked turn #{turn}; continuing multi-image inspection.\n")
        }));
    }
    let slot0_png = sample_png_data_uri(1280, 720, 4096);
    let huge_trailing_png = sample_png_data_uri(1920, 1080, 1_150 * 1024);
    let mut media_parts = vec![
        json!({"type": "text", "text": "Inspect slot 0 screenshot while skipping 12+ MiB trailing attachments."}),
        json!({"type": "image_url", "image_url": {"url": slot0_png}}),
    ];
    for _ in 0..8 {
        media_parts.push(json!({"type": "image_url", "image_url": {"url": huge_trailing_png}}));
    }
    messages.push(json!({"role": "user", "content": media_parts}));
    serde_json::to_string(&json!({
        "model": "gpt-4o",
        "tools": tools,
        "messages": messages
    }))
}

pub fn build_256mb_multimodal_payload() -> Result<String, Box<dyn std::error::Error>> {
    let tools: Vec<Value> = (0..20)
        .map(|i| {
            json!({
                "type": "function",
                "function": {
                    "name": format!("mcp__workspace__inspect_{i}"),
                    "description": "Inspect code, logs, diffs, and build artifacts across repositories.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "pattern": {"type": "string"},
                            "max_bytes": {"type": "integer"}
                        },
                        "required": ["path"]
                    }
                }
            })
        })
        .collect();
    let tools_json = serde_json::to_string(&tools)?;

    let mut out = String::with_capacity(MAX_ANALYZE_BODY_BYTES);
    out.push_str(r#"{"model":"gpt-4o","tools":"#);
    out.push_str(&tools_json);
    out.push_str(r#","messages":["#);

    for turn in 0..16 {
        let user_msg = json!({
            "role": "user",
            "content": format!(
                "Turn #{turn}: review \"quoted\" escape sequences and\nmultiline logs:\n{}",
                "line with \"quotes\" and \\backslashes\\ for realistic escaping.\n".repeat(16)
            )
        });
        let asst_msg = json!({
            "role": "assistant",
            "content": format!("Checked turn #{turn}; continuing 256MB multimodal inspection.\n")
        });
        out.push_str(&serde_json::to_string(&user_msg)?);
        out.push(',');
        out.push_str(&serde_json::to_string(&asst_msg)?);
        out.push(',');
    }

    // 64 inline media slots totaling ~255.5 MiB: slot 0 = small PNG, slots 1..=62 = ~4.12 MiB Base64 PNGs, slot 63 = WAV.
    let slot0_png = sample_png_data_uri(1280, 720, 4096);
    let mid_png = sample_png_data_uri(1920, 1080, 3_240_000);
    let tail_wav = sample_wav_base64(8192);

    out.push_str(r#"{"role":"user","content":[{"type":"text","text":"Inspect 256MB 64-slot multimodal batch."},{"type":"image_url","image_url":{"url":""#);
    out.push_str(&slot0_png);
    out.push_str(r#""}}"#);
    for _ in 0..62 {
        out.push_str(r#",{"type":"image_url","image_url":{"url":""#);
        out.push_str(&mid_png);
        out.push_str(r#""}}"#);
    }
    out.push_str(r#",{"type":"input_audio","input_audio":{"data":""#);
    out.push_str(&tail_wav);
    out.push_str(r#"","format":"wav"}}]}]}"#);

    if out.len() < 255 * 1024 * 1024 || out.len() > MAX_ANALYZE_BODY_BYTES {
        return Err(format!(
            "unexpected 256MB multimodal payload size: {} bytes (expected 255..=256 MiB)",
            out.len()
        )
        .into());
    }
    Ok(out)
}

/// Builds a ~255.4 MiB multimodal batch where every attachment is `<= 2 MiB` decoded (`~1.44 MiB` each x 134 PNGs),
/// exercising full inline preview retention vs zero-copy SummaryOnly media elision.
pub fn build_256mb_sub2m_media_payload() -> Result<String, Box<dyn std::error::Error>> {
    let sub2m_png = sample_png_data_uri(1280, 720, 1_500_000);
    let mut out = String::with_capacity(MAX_ANALYZE_BODY_BYTES);
    out.push_str(r#"{"model":"gpt-4o","messages":[{"role":"user","content":[{"type":"text","text":"Inspect 256MB sub-2MiB preview batch."}"#);
    for _ in 0..134 {
        out.push_str(r#",{"type":"image_url","image_url":{"url":""#);
        out.push_str(&sub2m_png);
        out.push_str(r#""}}"#);
    }
    out.push_str("]}]}");

    if out.len() < 255 * 1024 * 1024 || out.len() > MAX_ANALYZE_BODY_BYTES {
        return Err(format!(
            "unexpected 256MB sub-2MB media payload size: {} bytes (expected 255..=256 MiB)",
            out.len()
        )
        .into());
    }
    Ok(out)
}

pub fn build_256mb_agent_logs_payload() -> Result<String, Box<dyn std::error::Error>> {
    let system_prompt = format!(
        concat!(
            "You are a senior systems engineer auditing a large monorepo.\n\n",
            "# Project Context\n\n## AGENTS.md\n{}\n\n## SOUL.md\n{}\n\n",
            "<available_skills><skill name=\"rust-review\">Check invariants.</skill></available_skills>\n\n",
            "<system-reminder>Always verify token conservation and O(N) guarantees.</system-reminder>\n"
        ),
        "Follow workspace lints, keep modules deep, and enforce O(N) parsing guarantees.\n"
            .repeat(60),
        "Prioritize deterministic outputs, clean interfaces, and concise error handling.\n"
            .repeat(40),
    );
    let tools: Vec<Value> = (0..20)
        .map(|i| {
            json!({
                "type": "function",
                "function": {
                    "name": format!("mcp__repo__tool_{i}"),
                    "description": "Inspect workspace files, diffs, and logs.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "limit": {"type": "integer"}
                        },
                        "required": ["path"]
                    }
                }
            })
        })
        .collect();

    let mut out = String::with_capacity(MAX_ANALYZE_BODY_BYTES);
    out.push_str(r#"{"model":"gpt-4o","tools":"#);
    out.push_str(&serde_json::to_string(&tools)?);
    out.push_str(r#","messages":["#);
    out.push_str(&serde_json::to_string(&json!({
        "role": "system",
        "content": system_prompt
    }))?);

    // 64 turns x ~3.99 MiB realistic Rust/JSON/CJK tool output = ~255.2 MiB pure text.
    let log_unit = concat!(
        "2026-12-19T12:00:00Z INFO spolia::pipeline::calibration ",
        "fn calibrate_chunk(tokens: u64, weight: usize) -> usize { tokens as usize + weight } ",
        "// 上下文校准与前缀缓存归因检查 status=ok latency_us=412\\n"
    );
    let mut chunk_4m = String::with_capacity(4_200_000);
    while chunk_4m.len() < 4_180_000 {
        chunk_4m.push_str(log_unit);
    }

    for turn in 0..64 {
        let call_id = format!("call_big_{turn}");
        let user_msg = json!({
            "role": "user",
            "content": format!("Audit module #{turn} logs and summarize allocation hotspots.")
        });
        let asst_msg = json!({
            "role": "assistant",
            "content": format!("Reading logs for module #{turn}."),
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": format!("{{\"path\":\"/repo/logs/module_{turn}.log\"}}")
                }
            }]
        });
        out.push(',');
        out.push_str(&serde_json::to_string(&user_msg)?);
        out.push(',');
        out.push_str(&serde_json::to_string(&asst_msg)?);
        out.push_str(r#",{"role":"tool","tool_call_id":""#);
        out.push_str(&call_id);
        out.push_str(r#"","name":"read_file","content":""#);
        out.push_str(&chunk_4m);
        out.push_str(r#""}"#);
    }
    out.push_str("]}");

    if out.len() < 255 * 1024 * 1024 || out.len() > MAX_ANALYZE_BODY_BYTES {
        return Err(format!(
            "unexpected 256MB agent-logs payload size: {} bytes (expected 255..=256 MiB)",
            out.len()
        )
        .into());
    }
    Ok(out)
}

/// Builds a ~255.2 MiB payload containing ONE single giant escaped `role: "tool"` log string,
/// exercising C2 single-span parallel zero-allocation sliding-window BPE vs Full double-buffered decode.
pub fn build_256mb_single_span_logs_payload() -> Result<String, Box<dyn std::error::Error>> {
    let log_unit = concat!(
        "2026-12-19T12:00:00Z INFO spolia::media::fast_json_bpe ",
        "fn stream_chunk(n: usize) -> \\\"ok\\\" { n + 1 } ",
        "// 单跨度含转义零分配流式BPE基准 status=ok latency_us=412\\n"
    );
    let mut chunk_4m = String::with_capacity(4_200_000);
    while chunk_4m.len() < 4_180_000 {
        chunk_4m.push_str(log_unit);
    }
    let mut out = String::with_capacity(MAX_ANALYZE_BODY_BYTES);
    out.push_str(r#"{"model":"gpt-4o","messages":[{"role":"assistant","tool_calls":[{"id":"call_single","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"/repo/logs/monolith.log\"}"}}]},{"role":"tool","tool_call_id":"call_single","name":"read_file","content":""#);
    for _ in 0..64 {
        out.push_str(&chunk_4m);
    }
    out.push_str(r#""}]}"#);
    if out.len() < 255 * 1024 * 1024 || out.len() > MAX_ANALYZE_BODY_BYTES {
        return Err(format!("unexpected 256MB single-span payload size: {}", out.len()).into());
    }
    Ok(out)
}
