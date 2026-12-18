//! Canonical chunk and item badge string constants for `spolia`.
//!
//! Centralizes wire-protocol, harness, tool, and calibration badge tokens so producers and
//! downstream consumers share a single drift-free vocabulary.

/// Default badge for workspace context files extracted by harness rules.
pub const CONTEXT: &str = "context";
/// Default badge for `<system-reminder>` wrapper remainder chunks.
pub const REMINDER: &str = "reminder";
/// Default badge for agent-harness metadata and runtime notices.
pub const HARNESS: &str = "harness";
/// Badge for skill catalogs, invoked skills, and `SKILL.md` reads.
pub const SKILLS: &str = "skills";
/// Default badge for XML-injected file path blocks.
pub const FILE: &str = "file";
/// Badge for dynamic runtime context boundary blocks.
pub const DYNAMIC: &str = "dynamic";
/// Badge for user dialog message turns.
pub const USER: &str = "user";
/// Badge for assistant dialog message turns.
pub const ASSISTANT: &str = "assistant";
/// Badge for Gemini `model` dialog turns.
pub const MODEL: &str = "model";
/// Badge for explicit thinking/reasoning trace turns.
pub const THINKING: &str = "thinking";
/// Badge for encrypted or standalone reasoning blocks.
pub const REASONING: &str = "reasoning";
/// Badge for conversation compaction summary blocks.
pub const COMPACTED: &str = "compacted";
/// Badge for standalone tool declarations.
pub const TOOL: &str = "tool";
/// Badge for model-issued tool call invocations.
pub const TOOL_CALL: &str = "tool_call";
/// Badge for tool execution output results.
pub const RESULT: &str = "result";
/// Badge for MCP toolsets and server declarations.
pub const MCP: &str = "mcp";
/// Badge for grouped tool namespaces.
pub const NAMESPACE: &str = "namespace";
/// Badge for structured JSON output schemas.
pub const SCHEMA: &str = "schema";
/// Badge for files promoted from direct file-read tools.
pub const READ: &str = "read";
/// Badge for files promoted from read-only shell commands.
pub const SHELL: &str = "shell";
/// Badge for synthetic upstream/gateway injection chunks.
pub const UPSTREAM: &str = "upstream";
/// Badge for synthetic server-held history and item-reference chunks.
pub const HELD: &str = "held";
