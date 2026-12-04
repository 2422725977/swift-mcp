"""Command-line interface for SwiftMCP (`swiftmcp --check` zero-LLM guardrail + live router)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from swiftmcp.engine import SwiftMCPEngine
from swiftmcp.guardrail import validate_decision
from swiftmcp.schema import parse_router_output


def _load_json_arg(val: str) -> Any:
    p = Path(val)
    if p.exists() and p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return json.loads(val)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="swiftmcp", description="SwiftMCP Router & <5ms Deterministic Guardrail CLI")
    parser.add_argument("--check", action="store_true", help="Run zero-LLM deterministic 4-layer guardrail check")
    parser.add_argument("--tools-file", required=True, help="Path to JSON file or inline JSON of available tools")
    parser.add_argument("--decision", help="RouterDecision JSON string or file path (for --check)")
    parser.add_argument("--messages", help="Optional conversation messages JSON string or file path")
    parser.add_argument("--prompt", help="Single user prompt for live routing")
    parser.add_argument("--backend-url", default=None, help="Ollama or OpenAI-compatible backend URL")
    parser.add_argument("--model", default=None, help="Model name")
    args = parser.parse_args(argv)

    tools = _load_json_arg(args.tools_file)
    messages = _load_json_arg(args.messages) if args.messages else ([] if not args.prompt else [{"role": "user", "content": args.prompt}])

    if args.check:
        if not args.decision:
            print(json.dumps({"valid": False, "error": "--decision is required with --check"}), file=sys.stderr)
            return 2
        raw_dec = Path(args.decision).read_text(encoding="utf-8") if Path(args.decision).is_file() else args.decision
        try:
            dec = parse_router_output(raw_dec)
        except Exception as exc:
            print(json.dumps({"valid": False, "error_code": "JSON_PARSE_ERROR", "errors": [str(exc)]}, ensure_ascii=False))
            return 1
        res = validate_decision(dec, tools, messages)
        print(
            json.dumps(
                {
                    "valid": res.valid,
                    "error_code": res.error_code,
                    "errors": res.errors,
                    "latency_ms": res.latency_ms,
                },
                ensure_ascii=False,
            )
        )
        return 0 if res.valid else 1

    if not messages:
        print(json.dumps({"error": "Provide --prompt or --messages for live routing"}), file=sys.stderr)
        return 2

    engine = SwiftMCPEngine(backend_url=args.backend_url, model_name=args.model)
    out = engine.route_with_guardrail(tools, messages)
    dec_dict = out["decision"].model_dump()
    print(json.dumps({**out, "decision": dec_dict}, ensure_ascii=False, indent=2))
    return 0 if out["guardrail_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
