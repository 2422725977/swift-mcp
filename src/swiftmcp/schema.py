"""Constrained RouterDecision JSON contract, prompt builders, and resilient output parser."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from swiftmcp.tool_normalizer import CanonicalTool, normalize_tool_list, render_tools_manifest

SYSTEM_PROMPT = """You are SwiftMCP, a zero-hallucination tool router for MCP and AI agents.
Given Available Tools and Conversation (or a Guardrail Error to repair), return ONLY valid JSON matching:
{"plan": str, "action": "tool_call"|"clarify"|"direct_reply", "tool_calls": [{"name": str, "arguments": object}], "target_tool": str, "missing_params": [str], "response": str}
Rules:
1. Use ONLY tool names, parameter names, types, and enums defined in Available Tools. Never invent tools, extra keys, or placeholder values (e.g. "12345", "example.com", "TODO", "*").
2. Keep "plan" empty ("") for single-tool calls; use <=60 chars only for multi-tool calls, repairs, clarify, or direct_reply.
3. Omit optional parameters when unspecified unless needed; never ask about optional/defaulted parameters.
4. If a matching tool lacks required parameters not in context, set "action": "clarify", "tool_calls": [], set "target_tool", list exact "missing_params", and ask concisely in "response" (matching user language).
5. If no tool matches, or prior Tool Results already satisfy the request, set "action": "direct_reply", "tool_calls": [], "missing_params": [], and answer concisely in "response". Never repeat an executed tool call."""

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


class ToolCallItem(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)

    @field_validator("arguments", mode="before")
    @classmethod
    def _coerce_arguments_dict(cls, v: Any) -> dict[str, Any]:
        if v is None or v == "":
            return {}
        if isinstance(v, str):
            parsed = json.loads(v)
            if isinstance(parsed, dict):
                return parsed
            raise ValueError("ToolCallItem.arguments JSON string must decode to an object")
        if isinstance(v, dict):
            return v
        raise ValueError(f"ToolCallItem.arguments must be dict, got {type(v).__name__}")


class RouterDecision(BaseModel):
    plan: str = ""
    action: Literal["tool_call", "clarify", "direct_reply"]
    tool_calls: list[ToolCallItem] = Field(default_factory=list)
    target_tool: str = ""
    missing_params: list[str] = Field(default_factory=list)
    response: str = ""


def export_router_json_schema() -> dict[str, Any]:
    return RouterDecision.model_json_schema()


def _extract_balanced_json_object(text: str) -> str:
    start = text.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found in router output: {text[:160]!r}")
    depth = 0
    in_str = False
    esc = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : idx + 1]
    return text[start:]


def _sanitize_control_chars_in_strings(json_str: str) -> str:
    out: list[str] = []
    in_str = False
    esc = False
    for ch in json_str:
        if in_str:
            if esc:
                out.append(ch)
                esc = False
            elif ch == "\\":
                out.append(ch)
                esc = True
            elif ch == '"':
                out.append(ch)
                in_str = False
            elif ord(ch) < 0x20:
                if ch == "\n":
                    out.append("\\n")
                elif ch == "\r":
                    out.append("\\r")
                elif ch == "\t":
                    out.append("\\t")
            else:
                out.append(ch)
        else:
            if ch == '"':
                in_str = True
            out.append(ch)
    return "".join(out)


def parse_router_output(raw: str) -> RouterDecision:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Empty router output")
    cleaned = _THINK_RE.sub("", raw)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1]
    cleaned = cleaned.strip()
    cleaned = _FENCE_RE.sub("", cleaned).strip()
    candidate = _extract_balanced_json_object(cleaned)
    candidate = _sanitize_control_chars_in_strings(candidate)
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        candidate_no_trailing = _TRAILING_COMMA_RE.sub(r"\1", candidate)
        data = json.loads(candidate_no_trailing)
    return RouterDecision.model_validate(data)


def truncate_tool_observation(text: str, max_chars: int = 1024) -> str:
    if len(text) <= max_chars:
        return text
    marker = "...[truncated]..."
    budget = max(0, max_chars - len(marker))
    head = budget // 2
    tail = budget - head
    return text[:head] + marker + (text[-tail:] if tail > 0 else "")


def coerce_content_text(raw_content: Any) -> str:
    if raw_content is None:
        return ""
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    return str(raw_content)


def _serialize_conversation(messages: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for m in messages:
        role = str(m.get("role", "user")).lower()
        txt = coerce_content_text(m.get("content")).strip()
        if role == "system":
            if txt and txt != SYSTEM_PROMPT:
                lines.append(f"[Context]: {truncate_tool_observation(txt, 512)}")
            continue
        if role == "user":
            lines.append(f"User: {txt}")
        elif role == "assistant":
            tcs = m.get("tool_calls")
            if isinstance(tcs, list) and tcs:
                norm_calls = []
                for tc in tcs:
                    fn = tc.get("function", tc) if isinstance(tc, dict) else {}
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            args = {"_raw": args}
                    norm_calls.append({"name": fn.get("name", ""), "arguments": args})
                lines.append(f"Assistant [ToolCall]: {json.dumps(norm_calls, ensure_ascii=False, separators=(',', ':'))}")
            else:
                lines.append(f"Assistant: {txt}")
        elif role in ("tool", "function"):
            obs = truncate_tool_observation(coerce_content_text(m.get("content")), max_chars=1024)
            t_name = m.get("name") or m.get("tool_call_id") or "tool"
            lines.append(f"ToolResult ({t_name}): {obs}")
    return "\n".join(lines)


def _ensure_canonical_tools(tools: list[CanonicalTool] | list[dict[str, Any]] | str | None) -> list[CanonicalTool]:
    if not tools:
        return []
    if isinstance(tools, list) and tools and isinstance(tools[0], CanonicalTool):
        return tools  # type: ignore[return-value]
    return normalize_tool_list(tools)  # type: ignore[arg-type]


def build_router_messages(
    tools: list[CanonicalTool] | list[dict[str, Any]] | str | None,
    messages: list[dict[str, Any]],
) -> list[dict[str, str]]:
    canon_tools = _ensure_canonical_tools(tools)
    manifest = render_tools_manifest(canon_tools)
    transcript = _serialize_conversation(messages)
    user_payload = f"Available Tools (JSON):\n{manifest}\n\nConversation:\n{transcript}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_payload},
    ]


def build_repair_messages(
    tools: list[CanonicalTool] | list[dict[str, Any]] | str | None,
    messages: list[dict[str, Any]],
    failed_output: str,
    error_feedback: str,
) -> list[dict[str, str]]:
    base = build_router_messages(tools, messages)
    repair_suffix = (
        f"\n\nPrevious Invalid Output:\n{failed_output.strip()}\n"
        f"Guardrail Validation Error:\n{error_feedback.strip()}\n"
        "Fix the output in 1 shot and return ONLY valid RouterDecision JSON."
    )
    base[1]["content"] = base[1]["content"] + repair_suffix
    return base
