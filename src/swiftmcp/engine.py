"""SwiftMCP 1-Shot Self-Repair Engine with Ollama & OpenAI-Compatible Constrained Decoding."""

from __future__ import annotations

import os
from typing import Any, Callable

import httpx

from swiftmcp.guardrail import GuardrailResult, validate_decision
from swiftmcp.schema import (
    RouterDecision,
    build_repair_messages,
    build_router_messages,
    export_router_json_schema,
    parse_router_output,
)
from swiftmcp.tool_normalizer import normalize_tool_list


class SwiftMCPEngine:
    def __init__(
        self,
        *,
        backend_url: str | None = None,
        model_name: str | None = None,
        backend_kind: str | None = None,
        final_llm_url: str | None = None,
        final_llm_model: str | None = None,
        timeout_sec: float = 60.0,
        completion_fn: Callable[[list[dict[str, str]]], str] | None = None,
    ) -> None:
        self.backend_url = (backend_url or os.environ.get("SWIFTMCP_BACKEND_URL") or "http://127.0.0.1:11434").rstrip("/")
        self.model_name = model_name or os.environ.get("SWIFTMCP_MODEL") or "swiftmcp-4b"
        self.backend_kind = (backend_kind or os.environ.get("SWIFTMCP_BACKEND_KIND") or "ollama").lower()
        self.final_llm_url = (final_llm_url or os.environ.get("SWIFTMCP_FINAL_LLM_URL") or "").rstrip("/")
        self.final_llm_model = final_llm_model or os.environ.get("SWIFTMCP_FINAL_LLM_MODEL") or ""
        self.timeout_sec = timeout_sec
        self._completion_fn = completion_fn
        self._schema = export_router_json_schema()

    def _call_backend(self, prompt_messages: list[dict[str, str]]) -> str:
        if self._completion_fn is not None:
            return self._completion_fn(prompt_messages)

        with httpx.Client(timeout=self.timeout_sec) as client:
            if self.backend_kind == "ollama":
                resp = client.post(
                    f"{self.backend_url}/api/chat",
                    json={
                        "model": self.model_name,
                        "messages": prompt_messages,
                        "stream": False,
                        "format": self._schema,
                        "options": {"temperature": 0.0},
                    },
                )
                resp.raise_for_status()
                return str(resp.json().get("message", {}).get("content", ""))

            resp = client.post(
                f"{self.backend_url}/v1/chat/completions",
                json={
                    "model": self.model_name,
                    "messages": prompt_messages,
                    "temperature": 0.0,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "RouterDecision",
                            "strict": True,
                            "schema": self._schema,
                        },
                    },
                },
            )
            resp.raise_for_status()
            return str(resp.json()["choices"][0]["message"]["content"])

    def _delegate_final_prose(self, messages: list[dict[str, Any]], fallback_text: str) -> str:
        if not self.final_llm_url:
            return fallback_text
        try:
            with httpx.Client(timeout=self.timeout_sec) as client:
                resp = client.post(
                    f"{self.final_llm_url}/v1/chat/completions",
                    json={
                        "model": self.final_llm_model or "default",
                        "messages": messages,
                        "temperature": 0.2,
                    },
                )
                resp.raise_for_status()
                return str(resp.json()["choices"][0]["message"]["content"] or fallback_text)
        except Exception:
            return fallback_text

    def route_with_guardrail(
        self,
        tools: list[dict[str, Any]] | None,
        messages: list[dict[str, Any]],
        *,
        max_repairs: int = 1,
    ) -> dict[str, Any]:
        canon_tools = normalize_tool_list(tools or [])
        prompt_msgs = build_router_messages(canon_tools, messages)

        raw_out = self._call_backend(prompt_msgs)
        repaired = False
        total_guardrail_ms = 0.0

        try:
            decision = parse_router_output(raw_out)
            g_res = validate_decision(decision, canon_tools, messages)
            total_guardrail_ms += g_res.latency_ms
        except Exception as exc:
            decision = None
            g_res = GuardrailResult(valid=False, error_code="JSON_PARSE_ERROR", errors=[str(exc)], latency_ms=0.05)

        attempts = 1
        while (decision is None or not g_res.valid) and attempts <= max_repairs:
            repaired = True
            attempts += 1
            err_feedback = f"{g_res.error_code}: {'; '.join(g_res.errors)}"
            repair_msgs = build_repair_messages(canon_tools, messages, raw_out, err_feedback)
            raw_out = self._call_backend(repair_msgs)
            try:
                decision = parse_router_output(raw_out)
                g_res = validate_decision(decision, canon_tools, messages)
                total_guardrail_ms += g_res.latency_ms
            except Exception as exc:
                decision = None
                g_res = GuardrailResult(valid=False, error_code="JSON_PARSE_ERROR", errors=[str(exc)], latency_ms=0.05)

        if decision is None or not g_res.valid:
            # Fail-closed safety: never forward an unverified tool_call downstream
            safe_msg = (
                f"Blocked unsafe or invalid tool invocation ({g_res.error_code}): {'; '.join(g_res.errors)}"
            )
            decision = RouterDecision(plan="guardrail fallback", action="direct_reply", response=safe_msg)
            guardrail_valid = False
        else:
            guardrail_valid = True

        if (
            guardrail_valid
            and decision.action == "direct_reply"
            and messages
            and str(messages[-1].get("role", "")).lower() in ("tool", "function")
            and self.final_llm_url
        ):
            decision.response = self._delegate_final_prose(messages, decision.response)

        return {
            "decision": decision,
            "repaired": repaired,
            "attempts": attempts,
            "guardrail_valid": guardrail_valid,
            "error_code": g_res.error_code,
            "errors": g_res.errors,
            "guardrail_ms": round(total_guardrail_ms, 4),
        }
