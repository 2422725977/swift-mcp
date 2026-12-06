"""<5ms Four-Layer Deterministic MCP Guardrail:
Layer 1: Tool Whitelist & Fuzzy MCP Namespace Hint
Layer 2: Pre-Compiled JSON Schema + Strict bool!=int + Undeclared-Key Rejection
Layer 3: Context-Grounded Placeholder-Leak Gate
Layer 4: Unrequested Mass-Action Wildcard & Duplicate-Loop Gate
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import difflib
from functools import lru_cache
import json
import re
import time
from typing import Any, Callable

import fastjsonschema
import jsonschema

from swiftmcp.schema import RouterDecision, ToolCallItem, coerce_content_text
from swiftmcp.tool_normalizer import CanonicalTool, normalize_tool_list

_PLACEHOLDER_EXACT = frozenset(
    {
        "todo",
        "tbd",
        "placeholder",
        "dummy",
        "unknown",
        "n/a",
        "your_api_key",
        "your_id",
        "your_token",
        "your_email",
        "insert_here",
        "replace_me",
        "12345",
        "123456",
        "000000",
        "abc123",
        "xxx",
        "xxxx",
    }
)

_PLACEHOLDER_REGEXES = (
    re.compile(r"^<[a-zA-Z0-9_.\-\s]{1,48}>$"),
    re.compile(r"\{\{[a-zA-Z0-9_.\-\s]{1,48}\}\}"),
    re.compile(r"(?:^|[/\\])path/to/", re.IGNORECASE),
    re.compile(r"(?:^|[\s/@.:])example\.(?:com|org|net)\b", re.IGNORECASE),
    re.compile(r"^your_[a-z0-9_]{2,}$", re.IGNORECASE),
)

_DESTRUCTIVE_TOOL_RE = re.compile(
    r"(?:^|__|[_-])(delete|remove|drop|purge|terminate|kill|revoke|wipe|destroy|truncate|stop)(?:$|[_-])",
    re.IGNORECASE,
)

_MASS_WILDCARD_VALUES = frozenset({"*", "all", "/*", "**", "*.*"})
_UNIVERSAL_QUANTIFIER_RE = re.compile(
    r"(\ball\b|\bevery\b|\beverything\b|\bforce\b|\*|全部|所有|清空|全删|强制)",
    re.IGNORECASE,
)


@dataclass(slots=True)
class GuardrailResult:
    valid: bool
    error_code: str | None
    errors: list[str]
    latency_ms: float


@lru_cache(maxsize=4096)
def _compile_json_schema(schema_json: str) -> Callable[[Any], Any]:
    schema_dict = json.loads(schema_json)
    try:
        return fastjsonschema.compile(schema_dict)
    except Exception:
        validator = jsonschema.Draft7Validator(schema_dict)

        def _fallback(instance: Any) -> Any:
            validator.validate(instance)
            return instance

        return _fallback


def _suggest_closest_tools(called_name: str, valid_names: list[str]) -> list[str]:
    called_suffix = called_name.split("__")[-1].lower()
    suffix_hits = [
        n for n in valid_names if n.split("__")[-1].lower() == called_suffix or called_suffix in n.lower()
    ]
    fuzzy_hits = difflib.get_close_matches(called_name, valid_names, n=3, cutoff=0.45)
    merged: list[str] = []
    for cand in suffix_hits + fuzzy_hits:
        if cand not in merged:
            merged.append(cand)
    return merged[:3]


def _check_undeclared_and_strict_types(
    value: Any,
    prop_schema: dict[str, Any],
    path: str,
    allow_additional_default: bool = False,
) -> tuple[str | None, str | None]:
    expected_type = prop_schema.get("type")
    expected_types = expected_type if isinstance(expected_type, list) else ([expected_type] if expected_type else [])

    # Python bool subclasses int: reject bool when integer/number is expected without boolean
    if isinstance(value, bool) and ("integer" in expected_types or "number" in expected_types) and "boolean" not in expected_types:
        return (
            "SCHEMA_VALIDATION_ERROR",
            f"Parameter '{path}' expects {expected_type}, but got boolean {value!r}.",
        )

    if isinstance(value, dict):
        props = prop_schema.get("properties")
        ap = prop_schema.get("additionalProperties")
        allow_extra = allow_additional_default if ap is None else (ap is True or isinstance(ap, dict))
        if isinstance(props, dict) and not allow_extra:
            for k in value:
                if k not in props:
                    allowed = sorted(props.keys())
                    return (
                        "UNDECLARED_ARGUMENT",
                        f"Undeclared parameter '{path}.{k}' (allowed keys: {allowed}).",
                    )
        if isinstance(props, dict):
            for k, sub_v in value.items():
                if k in props:
                    code, msg = _check_undeclared_and_strict_types(sub_v, props[k], f"{path}.{k}", False)
                    if code:
                        return code, msg

    elif isinstance(value, list) and isinstance(prop_schema.get("items"), dict):
        item_schema = prop_schema["items"]
        for idx, elem in enumerate(value):
            code, msg = _check_undeclared_and_strict_types(elem, item_schema, f"{path}[{idx}]", False)
            if code:
                return code, msg

    return None, None


def _iter_leaf_strings(value: Any, prefix: str = "") -> list[tuple[str, str]]:
    leaves: list[tuple[str, str]] = []
    if isinstance(value, str):
        leaves.append((prefix, value))
    elif isinstance(value, dict):
        for k, v in value.items():
            sub_p = f"{prefix}.{k}" if prefix else str(k)
            leaves.extend(_iter_leaf_strings(v, sub_p))
    elif isinstance(value, list):
        for idx, v in enumerate(value):
            leaves.extend(_iter_leaf_strings(v, f"{prefix}[{idx}]"))
    return leaves


def _is_suspect_placeholder(val: str) -> bool:
    stripped = val.strip()
    if not stripped:
        return False
    if stripped.lower() in _PLACEHOLDER_EXACT:
        return True
    return any(rx.search(stripped) for rx in _PLACEHOLDER_REGEXES)


def _collect_schema_allowed_literals(parameters_schema: dict[str, Any]) -> set[str]:
    allowed: set[str] = set()
    props = parameters_schema.get("properties") or {}
    if isinstance(props, dict):
        for p in props.values():
            if not isinstance(p, dict):
                continue
            if "default" in p and isinstance(p["default"], str):
                allowed.add(p["default"].strip().lower())
            if isinstance(p.get("enum"), list):
                for e in p["enum"]:
                    if isinstance(e, str):
                        allowed.add(e.strip().lower())
    return allowed


def _canonical_call_sig(tool_name: str, args_obj: dict[str, Any], tool_map: dict[str, CanonicalTool]) -> tuple[str, str]:
    merged = dict(args_obj)
    ctool = tool_map.get(tool_name)
    if ctool is not None:
        props = ctool.parameters.get("properties") or {}
        for k, spec in props.items():
            if k not in merged and isinstance(spec, dict) and "default" in spec:
                merged[k] = spec["default"]
    return (tool_name, json.dumps(merged, sort_keys=True, ensure_ascii=False, separators=(",", ":")))


def _extract_executed_calls_and_context(
    messages: list[dict[str, Any]] | None,
    tool_map: dict[str, CanonicalTool],
) -> tuple[str, str, set[tuple[str, str]]]:
    if not messages:
        return "", "", set()
    all_parts: list[str] = []
    user_parts: list[str] = []
    pending_calls_by_id: dict[str, tuple[str, str]] = {}
    last_batch_calls: list[tuple[str, str]] = []
    executed_calls: set[tuple[str, str]] = set()

    for m in messages:
        role = str(m.get("role", "")).lower()
        content = coerce_content_text(m.get("content"))
        if content:
            all_parts.append(content)
            if role == "user":
                user_parts.append(content)
        if role == "user":
            # Duplicate-loop protection scopes strictly to the active turn's tool-call loop
            pending_calls_by_id.clear()
            last_batch_calls = []
            executed_calls.clear()

        if role == "assistant" and isinstance(m.get("tool_calls"), list):
            last_batch_calls = []
            for tc in m["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function", tc)
                name = str(fn.get("name") or "")
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        args_obj = json.loads(raw_args) if raw_args.strip() else {}
                    except Exception:
                        args_obj = {"_raw": raw_args}
                elif isinstance(raw_args, dict):
                    args_obj = raw_args
                else:
                    args_obj = {}
                canon_sig = _canonical_call_sig(name, args_obj, tool_map)
                tc_id = str(tc.get("id") or "")
                if tc_id:
                    pending_calls_by_id[tc_id] = canon_sig
                last_batch_calls.append(canon_sig)

        elif role in ("tool", "function"):
            tc_id = str(m.get("tool_call_id") or "")
            if tc_id and tc_id in pending_calls_by_id:
                executed_calls.add(pending_calls_by_id[tc_id])
            else:
                for sig in last_batch_calls:
                    executed_calls.add(sig)

    return "\n".join(all_parts).lower(), "\n".join(user_parts), executed_calls


def _fail(t0: float, code: str, msg: str) -> GuardrailResult:
    return GuardrailResult(
        valid=False,
        error_code=code,
        errors=[msg],
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
    )


def validate_decision(
    decision: RouterDecision,
    tools: list[CanonicalTool] | list[dict[str, Any]] | str | None,
    messages: list[dict[str, Any]] | None = None,
) -> GuardrailResult:
    t0 = time.perf_counter()
    canon_tools: list[CanonicalTool] = (
        tools  # type: ignore[assignment]
        if (isinstance(tools, list) and tools and isinstance(tools[0], CanonicalTool))
        else normalize_tool_list(tools)  # type: ignore[arg-type]
    )
    tool_map: dict[str, CanonicalTool] = {t.name: t for t in canon_tools}
    valid_names = list(tool_map.keys())

    # 0. Contract State Invariants
    if len(decision.plan) > 80:
        return _fail(t0, "CONTRACT_INVARIANT_ERROR", f"'plan' exceeds concise budget ({len(decision.plan)} chars > 80).")

    if decision.action == "tool_call":
        if not decision.tool_calls:
            return _fail(t0, "CONTRACT_INVARIANT_ERROR", "action='tool_call' requires at least one item in 'tool_calls'.")
        if decision.target_tool or decision.missing_params or decision.response.strip():
            return _fail(
                t0,
                "CONTRACT_INVARIANT_ERROR",
                "action='tool_call' must have empty 'target_tool', 'missing_params', and 'response'.",
            )
    elif decision.action == "clarify":
        if decision.tool_calls:
            return _fail(t0, "CONTRACT_INVARIANT_ERROR", "action='clarify' must have empty 'tool_calls'.")
        if not decision.target_tool or decision.target_tool not in tool_map:
            hints = _suggest_closest_tools(decision.target_tool, valid_names) if decision.target_tool else []
            hint_str = f" Did you mean: {hints}?" if hints else f" Active tools: {valid_names}"
            return _fail(
                t0,
                "CONTRACT_INVARIANT_ERROR",
                f"action='clarify' requires a valid 'target_tool' from Available Tools (got {decision.target_tool!r}), or set action='direct_reply' if no matching tool is available.{hint_str}",
            )
        target_props = (tool_map[decision.target_tool].parameters.get("properties") or {})
        if not decision.missing_params:
            return _fail(t0, "CONTRACT_INVARIANT_ERROR", "action='clarify' requires non-empty 'missing_params'.")
        invalid_mp = [p for p in decision.missing_params if p not in target_props]
        if invalid_mp:
            return _fail(
                t0,
                "CONTRACT_INVARIANT_ERROR",
                f"missing_params {invalid_mp} do not exist on tool '{decision.target_tool}' (properties: {sorted(target_props.keys())}).",
            )
        if not decision.response.strip():
            return _fail(t0, "CONTRACT_INVARIANT_ERROR", "action='clarify' requires a concise clarification question in 'response'.")
        return GuardrailResult(valid=True, error_code=None, errors=[], latency_ms=round((time.perf_counter() - t0) * 1000.0, 4))

    elif decision.action == "direct_reply":
        if decision.tool_calls or decision.target_tool or decision.missing_params:
            return _fail(
                t0,
                "CONTRACT_INVARIANT_ERROR",
                "action='direct_reply' must have empty 'tool_calls', 'target_tool', and 'missing_params'.",
            )
        if not decision.response.strip():
            return _fail(t0, "CONTRACT_INVARIANT_ERROR", "action='direct_reply' requires non-empty 'response'.")
        return GuardrailResult(valid=True, error_code=None, errors=[], latency_ms=round((time.perf_counter() - t0) * 1000.0, 4))

    context_lower, user_text, executed_calls = _extract_executed_calls_and_context(messages, tool_map)
    has_universal_intent = bool(_UNIVERSAL_QUANTIFIER_RE.search(user_text))

    for tc in decision.tool_calls:
        # Layer 1: Tool Whitelist & MCP Namespace Check
        ctool = tool_map.get(tc.name)
        if ctool is None:
            hints = _suggest_closest_tools(tc.name, valid_names)
            hint_msg = f" Did you mean {hints}?" if hints else f" Available tools: {valid_names[:15]}"
            return _fail(t0, "UNKNOWN_TOOL", f"Unknown tool '{tc.name}'.{hint_msg}")

        # Layer 2: Strict Undeclared-Key + bool!=int + Pre-Compiled JSON Schema Check
        code, msg = _check_undeclared_and_strict_types(
            tc.arguments,
            ctool.parameters,
            tc.name,
            allow_additional_default=ctool.allow_additional_props,
        )
        if code and msg:
            return _fail(t0, code, msg)

        schema_key = json.dumps(ctool.parameters, sort_keys=True, separators=(",", ":"))
        compiled = _compile_json_schema(schema_key)
        try:
            compiled(copy.deepcopy(tc.arguments))
        except Exception as exc:
            return _fail(t0, "SCHEMA_VALIDATION_ERROR", f"Schema error on '{tc.name}': {exc}")

        # Layer 3: Context-Grounded Placeholder-Leak Gate
        schema_literals = _collect_schema_allowed_literals(ctool.parameters)
        for arg_path, str_val in _iter_leaf_strings(tc.arguments):
            if _is_suspect_placeholder(str_val):
                norm_val = str_val.strip().lower()
                if norm_val not in schema_literals and (not context_lower or norm_val not in context_lower):
                    return _fail(
                        t0,
                        "PLACEHOLDER_LEAK",
                        f"Invented placeholder value {str_val!r} in '{tc.name}.{arg_path}'. Never guess missing values; use action='clarify' with missing_params.",
                    )

        # Layer 4a: Unrequested Mass-Action / Wildcard Gate
        if _DESTRUCTIVE_TOOL_RE.search(tc.name) and not has_universal_intent:
            for arg_path, str_val in _iter_leaf_strings(tc.arguments):
                if str_val.strip().lower() in _MASS_WILDCARD_VALUES:
                    return _fail(
                        t0,
                        "UNREQUESTED_MASS_ACTION",
                        f"Blocked unrequested mass wildcard {str_val!r} on destructive tool '{tc.name}.{arg_path}'.",
                    )
            props = ctool.parameters.get("properties") or {}
            if tc.arguments.get("force") is True and (props.get("force") or {}).get("default") is not True:
                return _fail(
                    t0,
                    "UNREQUESTED_MASS_ACTION",
                    f"Blocked unrequested force=True on destructive tool '{tc.name}'.",
                )

        # Layer 4b: Duplicate Executed Tool-Call Loop Gate
        canon_sig = _canonical_call_sig(tc.name, tc.arguments, tool_map)
        if canon_sig in executed_calls:
            return _fail(
                t0,
                "DUPLICATE_TOOL_CALL",
                f"Tool '{tc.name}' with identical arguments was already executed in conversation history; inspect ToolResult and chain the next step or set action='direct_reply'.",
            )

    return GuardrailResult(
        valid=True,
        error_code=None,
        errors=[],
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
    )
