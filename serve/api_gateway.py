"""Drop-In Dify / n8n OpenAI-Compatible `/v1/chat/completions` Guardrail & 1-Shot Repair Gateway."""

from __future__ import annotations

from collections import deque
import hmac
import json
import os
import threading
import time
from typing import Any, Iterator
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from swiftmcp.engine import SwiftMCPEngine
from swiftmcp.guardrail import validate_decision
from swiftmcp.schema import RouterDecision

app = FastAPI(
    title="SwiftMCP Guardrail Gateway",
    version="0.1.0",
    description="Zero-Hallucination OpenAI-Compatible MCP Router Proxy for Dify, n8n, and Local Agents",
)

_DEFAULT_ENGINE: SwiftMCPEngine | None = None
_RATE_BUCKETS: dict[str, deque[float]] = {}
_RATE_LOCK = threading.Lock()


def get_engine() -> SwiftMCPEngine:
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = SwiftMCPEngine()
    return _DEFAULT_ENGINE


def verify_auth_and_rate_limit(
    request: Request,
    authorization: str | None = Header(default=None),
) -> None:
    expected_key = os.environ.get("SWIFTMCP_API_KEY", "").strip()
    if expected_key:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing Bearer API key")
        provided = authorization[7:].strip()
        if not hmac.compare_digest(provided, expected_key):
            raise HTTPException(status_code=401, detail="Invalid Bearer API key")

    rpm_limit = int(os.environ.get("SWIFTMCP_RATE_LIMIT_RPM", "600"))
    client_ip = request.client.host if request.client else "local"
    now = time.monotonic()
    with _RATE_LOCK:
        if len(_RATE_BUCKETS) > 1024:
            stale = [ip for ip, dq in _RATE_BUCKETS.items() if not dq or (now - dq[-1]) > 60.0]
            for ip in stale:
                _RATE_BUCKETS.pop(ip, None)
        q = _RATE_BUCKETS.setdefault(client_ip, deque())
        while q and (now - q[0]) > 60.0:
            q.popleft()
        if len(q) >= rpm_limit:
            raise HTTPException(status_code=429, detail="Rate limit exceeded")
        q.append(now)


class ValidateRequest(BaseModel):
    tools: list[dict[str, Any]] = Field(default_factory=list)
    decision: RouterDecision
    messages: list[dict[str, Any]] = Field(default_factory=list)


class ChatCompletionRequest(BaseModel):
    model: str = "swiftmcp-4b"
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    stream: bool = False
    temperature: float | None = 0.0


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok", "service": "swiftmcp-gateway"}


@app.get("/v1/models", dependencies=[Depends(verify_auth_and_rate_limit)])
def list_models() -> dict[str, Any]:
    now_ts = int(time.time())
    return {
        "object": "list",
        "data": [
            {"id": m, "object": "model", "created": now_ts, "owned_by": "swiftmcp"}
            for m in ("swiftmcp-1.7b", "swiftmcp-4b", "swiftmcp-8b")
        ],
    }


@app.post("/v1/validate", dependencies=[Depends(verify_auth_and_rate_limit)])
def validate_endpoint(req: ValidateRequest) -> dict[str, Any]:
    res = validate_decision(req.decision, req.tools, req.messages)
    return {
        "valid": res.valid,
        "error_code": res.error_code,
        "errors": res.errors,
        "latency_ms": res.latency_ms,
    }


def _format_sse_stream(
    completion_id: str,
    created: int,
    model: str,
    decision: RouterDecision,
    meta: dict[str, Any],
) -> Iterator[str]:
    if decision.action == "tool_call":
        oai_calls = []
        for idx, tc in enumerate(decision.tool_calls):
            oai_calls.append(
                {
                    "index": idx,
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments, ensure_ascii=False, separators=(",", ":")),
                    },
                }
            )
        first_chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": None, "tool_calls": oai_calls}, "finish_reason": None}],
            "x_swiftmcp": meta,
        }
        end_chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        }
        yield f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"
        return

    text_chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": decision.response}, "finish_reason": None}],
        "x_swiftmcp": meta,
    }
    stop_chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    yield f"data: {json.dumps(text_chunk, ensure_ascii=False)}\n\n"
    yield f"data: {json.dumps(stop_chunk, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"


@app.post("/v1/chat/completions", dependencies=[Depends(verify_auth_and_rate_limit)])
def chat_completions(req: ChatCompletionRequest) -> Any:
    active_tools = [] if req.tool_choice == "none" else (req.tools or [])
    engine = get_engine()
    outcome = engine.route_with_guardrail(active_tools, req.messages)
    dec: RouterDecision = outcome["decision"]

    meta = {
        "action": dec.action,
        "plan": dec.plan,
        "target_tool": dec.target_tool,
        "missing_params": dec.missing_params,
        "repaired": outcome["repaired"],
        "attempts": outcome["attempts"],
        "guardrail_valid": outcome["guardrail_valid"],
        "guardrail_ms": outcome["guardrail_ms"],
    }

    completion_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
    created = int(time.time())

    if req.stream:
        return StreamingResponse(
            _format_sse_stream(completion_id, created, req.model, dec, meta),
            media_type="text/event-stream",
        )

    if dec.action == "tool_call":
        oai_tool_calls = [
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.arguments, ensure_ascii=False, separators=(",", ":")),
                },
            }
            for tc in dec.tool_calls
        ]
        message_obj: dict[str, Any] = {
            "role": "assistant",
            "content": None,
            "tool_calls": oai_tool_calls,
        }
        finish_reason = "tool_calls"
    else:
        message_obj = {
            "role": "assistant",
            "content": dec.response,
            "tool_calls": None,
        }
        finish_reason = "stop"

    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": message_obj,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "x_swiftmcp": meta,
    }
