from __future__ import annotations

import json

from fastapi.testclient import TestClient

from swiftmcp.cli import main as cli_main
from swiftmcp.engine import SwiftMCPEngine

SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "github__list_pulls",
            "description": "List pull requests",
            "parameters": {
                "type": "object",
                "properties": {
                    "owner": {"type": "string"},
                    "repo": {"type": "string"},
                },
                "required": ["owner", "repo"],
            },
        },
    }
]


def test_gateway_transparent_one_shot_repair_and_openai_tool_calls_wire_format(monkeypatch):
    calls_seen: list[list[dict[str, str]]] = []

    def fake_completion(messages: list[dict[str, str]]) -> str:
        calls_seen.append(messages)
        if len(calls_seen) == 1:
            return '{"plan":"","action":"tool_call","tool_calls":[{"name":"list_pulls","arguments":{"owner":"vitejs","repo":"vite"}}],"target_tool":"","missing_params":[],"response":""}'
        assert "UNKNOWN_TOOL" in messages[-1]["content"] or "github__list_pulls" in messages[-1]["content"]
        return '{"plan":"fix tool namespace","action":"tool_call","tool_calls":[{"name":"github__list_pulls","arguments":{"owner":"vitejs","repo":"vite"}}],"target_tool":"","missing_params":[],"response":""}'

    from serve import api_gateway

    engine = SwiftMCPEngine(completion_fn=fake_completion)
    monkeypatch.setattr(api_gateway, "get_engine", lambda: engine)
    monkeypatch.delenv("SWIFTMCP_API_KEY", raising=False)

    client = TestClient(api_gateway.app)
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "swiftmcp-4b",
            "messages": [{"role": "user", "content": "List open PRs in vitejs/vite"}],
            "tools": SAMPLE_TOOLS,
            "stream": False,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["choices"][0]["finish_reason"] == "tool_calls"
    tc = body["choices"][0]["message"]["tool_calls"][0]
    assert tc["function"]["name"] == "github__list_pulls"
    assert json.loads(tc["function"]["arguments"]) == {"owner": "vitejs", "repo": "vite"}
    assert body["x_swiftmcp"]["repaired"] is True
    assert body["x_swiftmcp"]["guardrail_valid"] is True
    assert len(calls_seen) == 2


def test_openai_gateway_streaming_sse_tool_calls_and_clarify(monkeypatch):
    from serve import api_gateway

    # 1. Stream tool_calls
    eng_call = SwiftMCPEngine(
        completion_fn=lambda _: '{"plan":"","action":"tool_call","tool_calls":[{"name":"github__list_pulls","arguments":{"owner":"vitejs","repo":"vite"}}],"target_tool":"","missing_params":[],"response":""}'
    )
    monkeypatch.setattr(api_gateway, "get_engine", lambda: eng_call)
    client = TestClient(api_gateway.app)
    r_call = client.post(
        "/v1/chat/completions",
        json={
            "model": "swiftmcp-1.7b",
            "messages": [{"role": "user", "content": "List PRs in vitejs/vite"}],
            "tools": SAMPLE_TOOLS,
            "stream": True,
        },
    )
    assert r_call.status_code == 200
    assert "text/event-stream" in r_call.headers["content-type"]
    lines = [ln for ln in r_call.text.splitlines() if ln.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(ln[6:]) for ln in lines[:-1]]
    tool_deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"][0]["delta"].get("tool_calls")]
    assert len(tool_deltas) >= 1
    assert tool_deltas[0]["tool_calls"][0]["index"] == 0
    assert tool_deltas[0]["tool_calls"][0]["function"]["name"] == "github__list_pulls"

    # 2. Stream clarify
    eng_clar = SwiftMCPEngine(
        completion_fn=lambda _: '{"plan":"missing repo","action":"clarify","tool_calls":[],"target_tool":"github__list_pulls","missing_params":["repo"],"response":"请问要查看哪个仓库？"}'
    )
    monkeypatch.setattr(api_gateway, "get_engine", lambda: eng_clar)
    r_clar = client.post(
        "/v1/chat/completions",
        json={
            "model": "swiftmcp-1.7b",
            "messages": [{"role": "user", "content": "查一下 vitejs 的 PR"}],
            "tools": SAMPLE_TOOLS,
            "stream": True,
        },
    )
    assert r_clar.status_code == 200
    clar_lines = [ln for ln in r_clar.text.splitlines() if ln.startswith("data: ")]
    assert clar_lines[-1] == "data: [DONE]"
    clar_chunks = [json.loads(ln[6:]) for ln in clar_lines[:-1]]
    combined = "".join(c["choices"][0]["delta"].get("content") or "" for c in clar_chunks)
    assert "哪个仓库" in combined


def test_gateway_auth_and_validate_endpoint_and_cli_check(monkeypatch, tmp_path):
    from serve import api_gateway

    monkeypatch.setenv("SWIFTMCP_API_KEY", "secret-token-123")
    client = TestClient(api_gateway.app)

    assert client.post("/v1/validate", json={"tools": SAMPLE_TOOLS, "decision": {"action": "direct_reply", "response": "hi"}}).status_code == 401
    ok_v = client.post(
        "/v1/validate",
        headers={"Authorization": "Bearer secret-token-123"},
        json={
            "tools": SAMPLE_TOOLS,
            "decision": {
                "action": "tool_call",
                "tool_calls": [{"name": "github__list_pulls", "arguments": {"owner": "a", "repo": "b"}}],
            },
        },
    )
    assert ok_v.status_code == 200 and ok_v.json()["valid"] is True

    tools_file = tmp_path / "tools.json"
    tools_file.write_text(json.dumps(SAMPLE_TOOLS), encoding="utf-8")
    good_dec = '{"action":"tool_call","tool_calls":[{"name":"github__list_pulls","arguments":{"owner":"a","repo":"b"}}]}'
    bad_dec = '{"action":"tool_call","tool_calls":[{"name":"unknown_fn","arguments":{}}]}'
    assert cli_main(["--check", "--tools-file", str(tools_file), "--decision", good_dec]) == 0
    assert cli_main(["--check", "--tools-file", str(tools_file), "--decision", bad_dec]) == 1
