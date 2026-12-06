"""Regression tests (RED -> GREEN) for Senior Code Review findings."""

from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient
import pytest

from serve.api_gateway import app
from swiftmcp.eval_metrics import score_live_mcp_case
from swiftmcp.guardrail import validate_decision
from swiftmcp.mock_mcp_servers import LiveMCPBenchCase
from swiftmcp.schema import RouterDecision, ToolCallItem, build_router_messages
from swiftmcp.tool_normalizer import normalize_tool


def test_duplicate_call_resets_across_new_user_turn() -> None:
    tools = [
        {
            "name": "k8s__pod_status",
            "description": "Check pod status",
            "parameters": {
                "type": "object",
                "properties": {"pod": {"type": "string"}},
                "required": ["pod"],
            },
        }
    ]
    messages = [
        {"role": "user", "content": "Check pod api-0"},
        {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "k8s__pod_status", "arguments": {"pod": "api-0"}}}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"phase":"Pending"}'},
        {"role": "assistant", "content": "Pod api-0 is Pending."},
        {"role": "user", "content": "Check pod api-0 again now"},
    ]
    dec = RouterDecision(action="tool_call", tool_calls=[ToolCallItem(name="k8s__pod_status", arguments={"pod": "api-0"})])
    res = validate_decision(dec, tools, messages)
    assert res.valid is True, f"Expected valid on new user turn, got {res.error_code}: {res.errors}"


def test_flat_xlam_with_title_description_type_param_names() -> None:
    raw_tool = {
        "name": "jira__create_issue",
        "description": "Create Jira ticket",
        "parameters": {
            "title": {"type": "str", "description": "Ticket title"},
            "description": {"type": "str", "description": "Ticket body", "default": ""},
            "type": {"type": "str", "description": "Issue type", "default": "bug"},
        },
    }
    ctool = normalize_tool(raw_tool)
    assert set(ctool.parameters["properties"].keys()) == {"title", "description", "type"}
    assert ctool.required == ["title"]


def test_bare_example_domain_embedded_template_and_plan_budget_on_non_tool_actions() -> None:
    tools = [
        {
            "name": "webhook__post",
            "description": "Send webhook",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        }
    ]
    r1 = validate_decision(
        RouterDecision(action="tool_call", tool_calls=[ToolCallItem(name="webhook__post", arguments={"url": "https://example.com/hook"})]),
        tools,
        [{"role": "user", "content": "Register my production webhook"}],
    )
    assert not r1.valid and r1.error_code == "PLACEHOLDER_LEAK"

    r2 = validate_decision(
        RouterDecision(action="tool_call", tool_calls=[ToolCallItem(name="webhook__post", arguments={"url": "https://api.acme.io/{{org_id}}/hook"})]),
        tools,
        [{"role": "user", "content": "Register my acme webhook"}],
    )
    assert not r2.valid and r2.error_code == "PLACEHOLDER_LEAK"

    r3 = validate_decision(
        RouterDecision(plan="x" * 85, action="direct_reply", response="Hello!"),
        tools,
        [{"role": "user", "content": "Hi"}],
    )
    assert not r3.valid and r3.error_code == "CONTRACT_INVARIANT_ERROR"


def test_validate_endpoint_returns_422_and_multipart_content_serialized_cleanly() -> None:
    client = TestClient(app)
    resp = client.post("/v1/validate", json={"tools": [], "decision": {"action": "invalid_action"}, "messages": []})
    assert resp.status_code == 422

    rendered = build_router_messages(
        [],
        [{"role": "user", "content": [{"type": "text", "text": "Hello"}, {"type": "text", "text": "SwiftMCP"}]}],
    )
    assert "User: Hello\nSwiftMCP" in rendered[1]["content"]


def test_clarify_unknown_target_tool_hint_mentions_direct_reply_and_strict_json_parse_gate() -> None:
    tools = [{"name": "git__status", "description": "Git status", "parameters": {"type": "object", "properties": {}}}]
    res = validate_decision(
        RouterDecision(action="clarify", target_tool="docker__ps", missing_params=["all"], response="Which container?"),
        tools,
        [{"role": "user", "content": "List containers"}],
    )
    assert not res.valid
    assert "direct_reply" in res.errors[0]

    case = LiveMCPBenchCase(
        case_id="t1",
        domain="git",
        lang="en",
        category="irrelevance",
        tools=tools,
        messages=[{"role": "user", "content": "Write a poem"}],
        gold_decision=RouterDecision(action="direct_reply", response="Roses are red."),
    )
    scored = score_live_mcp_case(
        case,
        RouterDecision(action="direct_reply", response="unparsed raw text"),
        track="strict_json",
        parse_ok=False,
    )
    assert scored["overall_correct"] is False


def test_dataset_hygiene_skips_cleanly_when_gitignored_manifest_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import tests.test_dataset_hygiene as tdh

    monkeypatch.setattr(tdh, "MANIFEST_PATH", tmp_path / "nonexistent" / "manifest.json")
    monkeypatch.delenv("SWIFTMCP_REQUIRE_DATASET", raising=False)
    with pytest.raises(pytest.skip.Exception):
        tdh._require_or_skip_manifest()


def test_kaggle_launcher_cleans_staging_and_readme_lists_only_evaluated_competitors() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    launcher_src = (repo_root / "scripts" / "kaggle_launch.py").read_text(encoding="utf-8")
    assert "shutil.rmtree(staging, ignore_errors=True)" in launcher_src
    assert '"dual_1_7b_4b"' in launcher_src and '"single_8b"' in launcher_src

    readme_en = (repo_root / "README.md").read_text(encoding="utf-8")
    readme_zh = (repo_root / "README_zh.md").read_text(encoding="utf-8")
    assert "Arch-Function" not in readme_en and "ToolACE-2" not in readme_en
    assert "Arch-Function" not in readme_zh and "ToolACE-2" not in readme_zh

