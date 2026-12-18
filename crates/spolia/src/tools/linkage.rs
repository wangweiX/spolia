//! Causal 1:1 FIFO tool call registry and tool-call read-file/shell resolver.
//!
//! Pairs assistant tool calls to tool outputs in causal 1:1 FIFO order and re-exports file/skill
//! promotion emitters from [`crate::tools::linkage_emit`].

use std::collections::VecDeque;
use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::Value;

use crate::tools::json_repair::ParsedToolArguments;
use crate::tools::shell::{extract_codex_js_call, files_of_command, shlex_join};
use crate::tools::xml_calls::ParsedXmlToolCall;
use crate::types::json_util::{JsonObject, first_non_empty_str};

const FILE_READ_TOOL_NAMES: [&str; 11] = [
    "read",
    "read_file",
    "readfile",
    "view",
    "view_file",
    "view_text_file",
    "read_text_file",
    "get_file",
    "open_file",
    "notebookread",
    "cat",
];

const NAMESPACED_FILE_READ_SUFFIXES: [&str; 8] = [
    "read_file",
    "readfile",
    "read_text_file",
    "view_file",
    "view_text_file",
    "get_file",
    "open_file",
    "notebookread",
];

const FILE_PATH_ARG_KEYS: [&str; 10] = [
    "path",
    "file_path",
    "filePath",
    "file_name",
    "filepath",
    "target_file",
    "filename",
    "notebook_path",
    "file",
    "uri",
];

const CMD_ARG_KEYS: [&str; 2] = ["command", "cmd"];
const WORKDIR_ARG_KEYS: [&str; 3] = ["workdir", "cwd", "working_directory"];

/// Monotonic causal ordering coordinate separating turn/event causality from raw 0-based wire array indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub(crate) struct CausalStep(pub(crate) usize);

impl CausalStep {
    /// Wraps a raw step index into a [`CausalStep`].
    #[must_use]
    pub(crate) const fn new(step: usize) -> Self {
        Self(step)
    }

    #[inline]
    pub(crate) fn next(&mut self) -> Self {
        self.0 += 1;
        *self
    }
}

/// Registered tool call reference carrying resolved read files, linkage ID, and causal order.
#[derive(Debug, Clone)]
pub(crate) struct ToolCallRef {
    /// Effective tool name (after optional JS exec unwrapping).
    pub(crate) name: String,
    /// Read-only files resolved from direct read tools or pure read shell commands.
    pub(crate) files: Vec<String>,
    /// Stable linkage identifier connecting call and result chunks.
    pub(crate) link_id: Option<String>,
    /// Explicit call identifier when supplied by the protocol.
    pub(crate) call_id: Option<String>,
    /// Monotonic causal step where the call originated.
    pub(crate) causal_step: CausalStep,
    /// Monotonic global sequence number ensuring strict 1:1 FIFO consumption.
    pub(crate) seq: usize,
}

/// Assistant tool call entry ready for rendering and billing.
#[derive(Debug, Clone)]
pub(crate) struct AssistantCallEntry {
    /// Optional protocol call ID.
    pub(crate) call_id: Option<String>,
    /// Display tool name (`"unknown_tool"` fallback).
    pub(crate) name: String,
    /// Single-pass parsed arguments.
    pub(crate) parsed_args: ParsedToolArguments,
    /// Stable linkage ID.
    pub(crate) link_id: Option<String>,
    /// Optional raw XML slice overriding compact billing text for XML-originated calls.
    pub(crate) raw_token_text: Option<String>,
}

/// Arguments for registering a tool call in [`ToolCallRegistry::register_call`].
#[derive(Debug, Clone)]
pub(crate) struct RegisterToolCall<'a> {
    /// Raw tool name from protocol payload.
    pub(crate) raw_name: &'a str,
    /// Single-pass parsed arguments.
    pub(crate) parsed_args: &'a ParsedToolArguments,
    /// Stable linkage ID.
    pub(crate) link_id: String,
    /// Explicit call ID if present.
    pub(crate) call_id: Option<String>,
    /// Monotonic causal step where the call originated.
    pub(crate) causal_step: CausalStep,
    /// True when parsed from assistant XML prose.
    pub(crate) is_xml: bool,
    /// True to run file-read / shell-read resolution.
    pub(crate) resolve_files: bool,
}

/// Aggregated orphan and called-tool audit lists emitted when finalizing [`ToolCallRegistry`].
#[derive(Debug, Default)]
pub(crate) struct ToolLinkageSummary {
    pub(crate) orphan_call_ids: Vec<String>,
    pub(crate) orphan_result_call_ids: Vec<String>,
    pub(crate) called_tool_names: Vec<String>,
}

/// Causal 1:1 FIFO registry pairing assistant tool calls with subsequent tool results.
#[derive(Debug, Default)]
pub(crate) struct ToolCallRegistry {
    by_id: FxHashMap<String, VecDeque<Arc<ToolCallRef>>>,
    legacy_queues: FxHashMap<String, VecDeque<Arc<ToolCallRef>>>,
    assistant_steps: Vec<CausalStep>,
    xml_calls_by_step: FxHashMap<CausalStep, VecDeque<Arc<ToolCallRef>>>,
    assistant_calls: FxHashMap<usize, Vec<AssistantCallEntry>>,
    known_tool_names: FxHashSet<String>,
    all_calls: Vec<Arc<ToolCallRef>>,
    called_tool_names: Vec<String>,
    orphan_result_call_ids: Vec<String>,
    consumed_seqs: FxHashSet<usize>,
    next_seq: usize,
}

impl ToolCallRegistry {
    /// Records an assistant turn step while preserving sorted order for binary-search lookups.
    pub(crate) fn record_assistant_step(&mut self, step: CausalStep) {
        if self.assistant_steps.last().is_none_or(|&last| last <= step) {
            self.assistant_steps.push(step);
        } else {
            let idx = self.assistant_steps.partition_point(|&s| s <= step);
            self.assistant_steps.insert(idx, step);
        }
    }

    /// Stores pre-built display entries for an assistant message when non-empty.
    pub(crate) fn set_assistant_calls(&mut self, msg_idx: usize, entries: Vec<AssistantCallEntry>) {
        if !entries.is_empty() {
            self.assistant_calls.insert(msg_idx, entries);
        }
    }

    /// Returns the display call entries previously registered for `msg_idx`.
    #[must_use]
    pub(crate) fn assistant_calls_at(&self, msg_idx: usize) -> &[AssistantCallEntry] {
        self.assistant_calls
            .get(&msg_idx)
            .map_or(&[], Vec::as_slice)
    }

    /// Returns all explicit call IDs registered across assistant turns.
    #[must_use]
    pub(crate) fn known_call_ids(&self) -> FxHashSet<String> {
        self.by_id.keys().cloned().collect()
    }

    /// Clones the set of distinct tool names observed across registered calls.
    #[must_use]
    pub(crate) fn clone_known_tool_names(&self) -> FxHashSet<String> {
        self.known_tool_names.clone()
    }

    /// Returns call identifiers (preferring `call_id`, else `link_id`) for every registered call
    /// never consumed by a subsequent tool result.
    #[must_use]
    pub(crate) fn unconsumed_call_ids(&self) -> Vec<String> {
        self.all_calls
            .iter()
            .filter(|call| !self.consumed_seqs.contains(&call.seq))
            .filter_map(|call| call.call_id.clone().or_else(|| call.link_id.clone()))
            .collect()
    }

    /// Consumes the registry into finalized orphan and called-tool audit lists.
    #[must_use]
    pub(crate) fn into_summary(self) -> ToolLinkageSummary {
        let orphan_call_ids = self.unconsumed_call_ids();
        ToolLinkageSummary {
            orphan_call_ids,
            orphan_result_call_ids: self.orphan_result_call_ids,
            called_tool_names: self.called_tool_names,
        }
    }

    /// Registers an XML-parsed assistant tool call and returns its [`AssistantCallEntry`].
    pub(crate) fn register_xml_call_entry(
        &mut self,
        xcall: ParsedXmlToolCall,
        fallback_link_id: String,
        causal_step: CausalStep,
    ) -> AssistantCallEntry {
        let call_name = if xcall.name.is_empty() {
            "unknown_tool".to_string()
        } else {
            xcall.name.clone()
        };
        let link_id = xcall.call_id.clone().unwrap_or(fallback_link_id);
        self.register_call(RegisterToolCall {
            raw_name: &xcall.name,
            parsed_args: &xcall.parsed_args,
            link_id: link_id.clone(),
            call_id: xcall.call_id.clone(),
            causal_step,
            is_xml: true,
            resolve_files: true,
        });
        AssistantCallEntry {
            call_id: xcall.call_id,
            name: call_name,
            parsed_args: xcall.parsed_args,
            link_id: Some(link_id),
            raw_token_text: Some(xcall.raw_xml),
        }
    }

    /// Registers a tool call in chronological order.
    pub(crate) fn register_call(&mut self, req: RegisterToolCall<'_>) {
        let seq = self.next_seq;
        self.next_seq += 1;
        let call_ref = Arc::new(if req.resolve_files {
            resolve_tool_call_ref(
                req.raw_name,
                req.parsed_args,
                Some(req.link_id),
                req.call_id.clone(),
                req.causal_step,
                seq,
            )
        } else {
            ToolCallRef {
                name: req.raw_name.to_string(),
                files: Vec::new(),
                link_id: Some(req.link_id),
                call_id: req.call_id.clone(),
                causal_step: req.causal_step,
                seq,
            }
        });

        self.all_calls.push(Arc::clone(&call_ref));
        if !req.raw_name.is_empty() {
            self.called_tool_names.push(req.raw_name.to_string());
        } else if !call_ref.name.is_empty() {
            self.called_tool_names.push(call_ref.name.clone());
        }
        if let Some(cid) = req.call_id {
            self.by_id
                .entry(cid)
                .or_default()
                .push_back(Arc::clone(&call_ref));
        }
        if !req.raw_name.is_empty() {
            self.legacy_queues
                .entry(req.raw_name.to_string())
                .or_default()
                .push_back(Arc::clone(&call_ref));
            self.known_tool_names.insert(req.raw_name.to_string());
        }
        if !call_ref.name.is_empty() {
            self.known_tool_names.insert(call_ref.name.clone());
        }
        if req.is_xml {
            self.xml_calls_by_step
                .entry(req.causal_step)
                .or_default()
                .push_back(call_ref);
        }
    }

    fn preceding_assistant_step(&self, result_step: CausalStep) -> Option<CausalStep> {
        let pos = self
            .assistant_steps
            .partition_point(|&step| step < result_step);
        if pos > 0 {
            Some(self.assistant_steps[pos - 1])
        } else {
            None
        }
    }

    fn pop_by_id(&mut self, call_id: &str, result_step: CausalStep) -> Option<Arc<ToolCallRef>> {
        let queue = self.by_id.get_mut(call_id)?;
        while let Some(front) = queue.front() {
            if self.consumed_seqs.contains(&front.seq) {
                queue.pop_front();
            } else {
                break;
            }
        }
        if queue
            .front()
            .is_some_and(|front| front.causal_step < result_step)
            && let Some(matched) = queue.pop_front()
        {
            self.consumed_seqs.insert(matched.seq);
            return Some(matched);
        }
        None
    }

    fn pop_turn_scoped_from_queue(
        queue: &mut VecDeque<Arc<ToolCallRef>>,
        consumed_seqs: &mut FxHashSet<usize>,
        target_asst_step: CausalStep,
        require_idless: bool,
    ) -> Option<Arc<ToolCallRef>> {
        while let Some(front) = queue.front() {
            if consumed_seqs.contains(&front.seq) || front.causal_step < target_asst_step {
                queue.pop_front();
            } else {
                break;
            }
        }
        if !require_idless {
            if queue
                .front()
                .is_some_and(|front| front.causal_step == target_asst_step)
                && let Some(matched) = queue.pop_front()
            {
                consumed_seqs.insert(matched.seq);
                return Some(matched);
            }
            return None;
        }
        for candidate in queue.iter() {
            if candidate.causal_step > target_asst_step {
                break;
            }
            if candidate.causal_step == target_asst_step
                && !consumed_seqs.contains(&candidate.seq)
                && candidate.call_id.is_none()
            {
                consumed_seqs.insert(candidate.seq);
                return Some(Arc::clone(candidate));
            }
        }
        None
    }

    /// Consumes and returns the causally preceding matching [`ToolCallRef`], enforcing 1:1 FIFO semantics.
    pub(crate) fn lookup(
        &mut self,
        call_id: Option<&str>,
        legacy_name: Option<&str>,
        result_step: CausalStep,
        allow_positional_xml: bool,
    ) -> Option<Arc<ToolCallRef>> {
        let norm_id = call_id.map(str::trim).filter(|s| !s.is_empty());
        if let Some(cid) = norm_id {
            let matched = self.pop_by_id(cid, result_step);
            if matched.is_some() {
                return matched;
            }
            if !allow_positional_xml {
                self.orphan_result_call_ids.push(cid.to_string());
                return None;
            }
        }
        let Some(target_asst_step) = self.preceding_assistant_step(result_step) else {
            if let Some(cid) = norm_id {
                self.orphan_result_call_ids.push(cid.to_string());
            }
            return None;
        };
        let require_idless = norm_id.is_some();
        if let Some(name) = legacy_name.map(str::trim).filter(|s| !s.is_empty())
            && let Some(queue) = self.legacy_queues.get_mut(name)
            && let Some(matched) = Self::pop_turn_scoped_from_queue(
                queue,
                &mut self.consumed_seqs,
                target_asst_step,
                require_idless,
            )
        {
            return Some(matched);
        }
        if allow_positional_xml
            && let Some(queue) = self.xml_calls_by_step.get_mut(&target_asst_step)
            && let Some(matched) = Self::pop_turn_scoped_from_queue(
                queue,
                &mut self.consumed_seqs,
                target_asst_step,
                require_idless,
            )
        {
            return Some(matched);
        }
        if let Some(cid) = norm_id {
            self.orphan_result_call_ids.push(cid.to_string());
        }
        None
    }
}

pub(super) fn is_file_read_tool(tool_name: &str) -> bool {
    let normalized = tool_name.trim().to_ascii_lowercase();
    if FILE_READ_TOOL_NAMES.contains(&normalized.as_str()) {
        return true;
    }
    let tail = normalized
        .rsplit_once("__")
        .or_else(|| normalized.rsplit_once('/'))
        .or_else(|| normalized.rsplit_once('.'))
        .map(|(_, suffix)| suffix);
    if tail.is_some_and(|s| NAMESPACED_FILE_READ_SUFFIXES.contains(&s)) {
        return true;
    }
    normalized.ends_with("_read_file")
        || normalized.ends_with("_read_text_file")
        || normalized.ends_with("_view_file")
        || normalized.ends_with("_view_text_file")
}

fn extract_command_from_args(args: &JsonObject) -> Option<String> {
    for key in CMD_ARG_KEYS {
        if let Some(val) = args.get(key) {
            if let Some(s) = val.as_str() {
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            } else if let Some(arr) = val.as_array()
                && !arr.is_empty()
                && arr.iter().all(Value::is_string)
            {
                let parts: Vec<&str> = arr.iter().filter_map(Value::as_str).collect();
                return Some(shlex_join(&parts));
            }
        }
    }
    if let Some(commands) = args.get("commands").and_then(Value::as_array) {
        let non_empty: Vec<&str> = commands
            .iter()
            .filter_map(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if non_empty.len() == 1 {
            return Some(non_empty[0].to_string());
        }
    }
    None
}

fn resolve_tool_call_ref(
    name: &str,
    parsed: &ParsedToolArguments,
    link_id: Option<String>,
    call_id: Option<String>,
    causal_step: CausalStep,
    seq: usize,
) -> ToolCallRef {
    let mut effective_name = name.to_string();
    let mut files = Vec::new();

    let args_dict = parsed.as_dict();
    if !name.is_empty() && is_file_read_tool(name) {
        if let Some(file_path) = args_dict.and_then(|d| first_non_empty_str(d, &FILE_PATH_ARG_KEYS))
        {
            files.push(file_path.to_string());
        }
    } else {
        let cmd = args_dict.and_then(extract_command_from_args);
        let workdir = args_dict.and_then(|d| first_non_empty_str(d, &WORKDIR_ARG_KEYS));
        if cmd
            .as_deref()
            .is_some_and(|c| c.eq_ignore_ascii_case("view"))
            && let Some(file_path) =
                args_dict.and_then(|d| first_non_empty_str(d, &FILE_PATH_ARG_KEYS))
        {
            files.push(file_path.to_string());
        } else if let Some(command) = cmd {
            files = files_of_command(&command, workdir);
        } else if args_dict.is_none_or(JsonObject::is_empty)
            && let Some(raw_str) = parsed.unpacked.as_str()
            && !raw_str.trim().is_empty()
        {
            let (js_tool, js_cmd) = extract_codex_js_call(raw_str);
            if let Some(t) = js_tool {
                effective_name = t;
            }
            if let Some(c) = js_cmd {
                files = files_of_command(&c, workdir);
            }
        }
    }

    ToolCallRef {
        name: effective_name,
        files,
        link_id,
        call_id,
        causal_step,
        seq,
    }
}
