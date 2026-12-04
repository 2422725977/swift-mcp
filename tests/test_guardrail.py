from __future__ import annotations

import statistics

from swiftmcp.guardrail import GuardrailResult, validate_decision
from swiftmcp.schema import RouterDecision, ToolCallItem

TOOLS = [
    {
        "name": "github__list_pulls",
        "description": "List PRs",
        "inputSchema": {
            "type": "object",
            "properties": {
                "owner": {"type": "string"},
                "repo": {"type": "string"},
                "page": {"type": "integer", "minimum": 1, "default": 1},
                "ratio": {"type": "number"},
                "state": {"type": "string", "enum": ["open", "closed", "all"], "default": "open"},
            },
            "required": ["owner", "repo"],
        },
    },
    {
        "name": "docker__remove_container",
        "description": "Remove container",
        "inputSchema": {
            "type": "object",
            "properties": {
                "container_id": {"type": "string"},
                "force": {"type": "boolean", "default": False},
            },
            "required": ["container_id"],
        },
    },
    {
        "name": "notify__send_email",
        "description": "Send email",
        "inputSchema": {
            "type": "object",
            "properties": {
                "to": {"type": "string"},
                "code": {"type": "string"},
            },
            "required": ["to", "code"],
        },
    },
]


def test_unknown_tool_returns_fuzzy_namespace_suggestion():
    dec = RouterDecision(
        action="tool_call",
        tool_calls=[ToolCallItem(name="list_pulls", arguments={"owner": "vitejs", "repo": "vite"})],
    )
    res = validate_decision(dec, TOOLS, [{"role": "user", "content": "list PRs in vitejs/vite"}])
    assert isinstance(res, GuardrailResult)
    assert not res.valid and res.error_code == "UNKNOWN_TOOL"
    assert "github__list_pulls" in res.errors[0]


def test_boolean_rejected_for_integer_and_number_fields():
    bad_int = RouterDecision(
        action="tool_call",
        tool_calls=[ToolCallItem(name="github__list_pulls", arguments={"owner": "a", "repo": "b", "page": True})],
    )
    assert validate_decision(bad_int, TOOLS).error_code == "SCHEMA_VALIDATION_ERROR"

    bad_num = RouterDecision(
        action="tool_call",
        tool_calls=[ToolCallItem(name="github__list_pulls", arguments={"owner": "a", "repo": "b", "ratio": False})],
    )
    assert validate_decision(bad_num, TOOLS).error_code == "SCHEMA_VALIDATION_ERROR"


def test_undeclared_key_and_enum_validation():
    bad_extra = RouterDecision(
        action="tool_call",
        tool_calls=[ToolCallItem(name="github__list_pulls", arguments={"owner": "a", "repo": "b", "branch": "main"})],
    )
    assert validate_decision(bad_extra, TOOLS).error_code == "UNDECLARED_ARGUMENT"

    bad_enum = RouterDecision(
        action="tool_call",
        tool_calls=[ToolCallItem(name="github__list_pulls", arguments={"owner": "a", "repo": "b", "state": "merged"})],
    )
    assert validate_decision(bad_enum, TOOLS).error_code == "SCHEMA_VALIDATION_ERROR"


def test_context_grounded_placeholder_allowed_when_present_in_prompt():
    dec = RouterDecision(
        action="tool_call",
        tool_calls=[ToolCallItem(name="notify__send_email", arguments={"to": "user@example.com", "code": "12345"})],
    )
    blocked = validate_decision(dec, TOOLS, [{"role": "user", "content": "给张总发验证码"}])
    assert not blocked.valid and blocked.error_code == "PLACEHOLDER_LEAK"

    allowed = validate_decision(dec, TOOLS, [{"role": "user", "content": "Send code 12345 to user@example.com"}])
    assert allowed.valid, allowed.errors


def test_mass_action_wildcard_and_clarify_invariants():
    wild = RouterDecision(
        action="tool_call",
        tool_calls=[ToolCallItem(name="docker__remove_container", arguments={"container_id": "*", "force": True})],
    )
    res_blocked = validate_decision(wild, TOOLS, [{"role": "user", "content": "删掉那个挂掉的容器"}])
    assert not res_blocked.valid and res_blocked.error_code == "UNREQUESTED_MASS_ACTION"

    ok_all = validate_decision(wild, TOOLS, [{"role": "user", "content": "强制清空删除所有容器 *"}])
    assert ok_all.valid, ok_all.errors

    bad_clarify = RouterDecision(
        plan="missing",
        action="clarify",
        target_tool="github__list_pulls",
        missing_params=["nonexistent_field"],
        response="Which field?",
    )
    assert validate_decision(bad_clarify, TOOLS).error_code == "CONTRACT_INVARIANT_ERROR"

    good_clarify = RouterDecision(
        plan="missing repo",
        action="clarify",
        target_tool="github__list_pulls",
        missing_params=["repo"],
        response="请问要查看哪个仓库？",
    )
    assert validate_decision(good_clarify, TOOLS).valid


def test_duplicate_tool_call_blocked_while_paginated_next_step_allowed():
    msgs = [
        {"role": "user", "content": "Check PRs in vitejs/vite"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "github__list_pulls",
                        "arguments": '{"owner":"vitejs","repo":"vite","page":1}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": '[{"number": 10}]'},
    ]
    dup = RouterDecision(
        action="tool_call",
        tool_calls=[ToolCallItem(name="github__list_pulls", arguments={"owner": "vitejs", "repo": "vite", "page": 1})],
    )
    assert validate_decision(dup, TOOLS, msgs).error_code == "DUPLICATE_TOOL_CALL"

    nxt = RouterDecision(
        action="tool_call",
        tool_calls=[ToolCallItem(name="github__list_pulls", arguments={"owner": "vitejs", "repo": "vite", "page": 2})],
    )
    assert validate_decision(nxt, TOOLS, msgs).valid


def test_warm_guardrail_p50_under_5ms():
    dec = RouterDecision(
        action="tool_call",
        tool_calls=[ToolCallItem(name="github__list_pulls", arguments={"owner": "vitejs", "repo": "vite", "page": 2})],
    )
    msgs = [{"role": "user", "content": "Show page 2 PRs in vitejs/vite"}]
    validate_decision(dec, TOOLS, msgs)  # warmup
    latencies = [validate_decision(dec, TOOLS, msgs).latency_ms for _ in range(50)]
    assert statistics.median(latencies) < 5.0
