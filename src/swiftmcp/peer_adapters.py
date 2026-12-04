"""Fair Track-1 native prompt formatters and output parsers for open-source function-calling peers."""

from __future__ import annotations

import ast
import json
import re
from typing import Any, Literal

from swiftmcp.schema import (
    RouterDecision,
    ToolCallItem,
    build_router_messages,
    parse_router_output,
)
from swiftmcp.tool_normalizer import normalize_tool_list

PeerFamily = Literal["swiftmcp", "qwen_native", "xlam", "hammer", "arch", "toolace"]

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json|python)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def format_peer_prompt(
    peer_family: PeerFamily | str,
    tools: list[dict[str, Any]],
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if peer_family == "swiftmcp":
        return build_router_messages(tools, messages)

    canon = [t.to_manifest_dict() for t in normalize_tool_list(tools)]
    tools_json = json.dumps(canon, ensure_ascii=False, indent=2)

    if peer_family in ("qwen_native", "arch"):
        sys_prompt = (
            "You are a helpful assistant.\n\n# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            f"<tools>\n{tools_json}\n</tools>\n\n"
            "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
            '<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
        )
    elif peer_family == "xlam":
        sys_prompt = (
            "You are an expert in composing functions. You are given a question and a set of possible functions.\n"
            f"Here is a list of functions in JSON format that you can invoke:\n{tools_json}\n\n"
            "Should you decide to return the function call(s), put them in the format of "
            '[{"name": "func_name", "arguments": {"arg1": "val1"}}]. '
            "If no function applies or required parameters are missing, explain directly in plain text."
        )
    elif peer_family == "hammer":
        sys_prompt = (
            "[BEGIN OF TASK INSTRUCTION]\nYou are a tool calling assistant. In order to complete the user's request, "
            "you need to select one or more appropriate tools from the following tools and fill in the correct values "
            "for the tool parameters. If no tool matches or required parameters are missing, reply directly without calling tools.\n"
            f"[END OF TASK INSTRUCTION]\n\n[BEGIN OF AVAILABLE TOOLS]\n{tools_json}\n[END OF AVAILABLE TOOLS]\n\n"
            '[BEGIN OF FORMAT INSTRUCTION]\nThe output MUST strictly adhere to the following JSON format inside backticks:\n'
            '```[{"name": "func_name", "arguments": {"param": "value"}}]```\n[END OF FORMAT INSTRUCTION]'
        )
    elif peer_family == "toolace":
        sys_prompt = (
            "You are an expert in using functions (tools) to solve user requests.\n"
            f"Here is a list of functions in JSON format that you can invoke:\n{tools_json}\n\n"
            "If you call functions, output ONLY in the format [func_name1(param1=value1, param2=value2)]. "
            "If no function is appropriate or information is missing, answer the user directly."
        )
    else:
        raise ValueError(f"Unsupported peer_family: {peer_family}")

    out_msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
    for m in messages:
        role = m.get("role", "user")
        if role == "system":
            continue
        if role == "assistant" and m.get("tool_calls"):
            out_msgs.append({"role": "assistant", "content": json.dumps(m["tool_calls"], ensure_ascii=False)})
        elif role == "tool":
            out_msgs.append({"role": "user", "content": f"[Tool Execution Result]: {m.get('content', '')}"})
        else:
            out_msgs.append({"role": role, "content": str(m.get("content") or "")})
    return out_msgs


def parse_toolace_bracket_calls(text: str) -> list[ToolCallItem] | None:
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return None
    snippet = text[start : end + 1]

    # ToolACE function names may contain spaces, slashes, or hyphens before '(' e.g. [Market Trends API(a="b")]
    alias_map: dict[str, str] = {}
    counter = 0

    def _replace_fn_head(match: re.Match[str]) -> str:
        nonlocal counter
        prefix = match.group(1)
        raw_fn = match.group(2).strip()
        if not raw_fn or raw_fn in ("True", "False", "None"):
            return match.group(0)
        alias = f"__fn_{counter}__"
        counter += 1
        alias_map[alias] = raw_fn
        return f"{prefix}{alias}("

    sanitized = re.sub(r"(\[\s*|,\s*)([A-Za-z0-9_.\-/ ]+?)\s*\(", _replace_fn_head, snippet)
    try:
        tree = ast.parse(sanitized, mode="eval")
    except SyntaxError:
        return None
    if not isinstance(tree.body, ast.List):
        return None
    items: list[ToolCallItem] = []
    for elt in tree.body.elts:
        if not isinstance(elt, ast.Call):
            return None
        if isinstance(elt.func, ast.Name):
            fn_name = alias_map.get(elt.func.id, elt.func.id)
        elif isinstance(elt.func, ast.Attribute):
            parts: list[str] = []
            cur: ast.AST = elt.func
            while isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name):
                parts.append(alias_map.get(cur.id, cur.id))
            fn_name = ".".join(reversed(parts))
        else:
            return None
        kwargs: dict[str, Any] = {}
        for kw in elt.keywords:
            if kw.arg is None:
                return None
            try:
                kwargs[kw.arg] = ast.literal_eval(kw.value)
            except Exception:
                return None
        items.append(ToolCallItem(name=fn_name, arguments=kwargs))
    return items if items else None


def _coerce_json_calls(obj: Any) -> list[ToolCallItem] | None:
    if isinstance(obj, dict):
        if "tool_calls" in obj and isinstance(obj["tool_calls"], list):
            obj = obj["tool_calls"]
        elif "name" in obj:
            obj = [obj]
        else:
            return None
    if not isinstance(obj, list):
        return None
    if not obj:
        return []
    calls: list[ToolCallItem] = []
    for entry in obj:
        if not isinstance(entry, dict):
            return None
        fn = entry.get("function", entry)
        name = fn.get("name") or fn.get("func_name")
        if not isinstance(name, str) or not name.strip():
            return None
        args = fn.get("arguments", fn.get("parameters", {}))
        if isinstance(args, str):
            args = json.loads(args) if args.strip() else {}
        if not isinstance(args, dict):
            return None
        calls.append(ToolCallItem(name=name.strip(), arguments=args))
    return calls


def parse_peer_native_output(peer_family: PeerFamily | str, raw_text: str) -> tuple[RouterDecision, bool]:
    if peer_family == "swiftmcp":
        try:
            return parse_router_output(raw_text), True
        except Exception:
            return RouterDecision(action="direct_reply", response=(raw_text or "").strip()[:200] or "parse_error"), False

    cleaned = _THINK_BLOCK_RE.sub("", raw_text or "")
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1]
    cleaned = cleaned.strip()
    if not cleaned:
        return RouterDecision(action="direct_reply", response="empty"), False

    # 1. XML <tool_call> blocks (Qwen / Arch)
    tag_matches = _TOOL_CALL_TAG_RE.findall(cleaned)
    if tag_matches:
        calls: list[ToolCallItem] = []
        for body in tag_matches:
            try:
                parsed = json.loads(body)
                sub = _coerce_json_calls(parsed)
                if sub:
                    calls.extend(sub)
            except Exception:
                return RouterDecision(action="direct_reply", response=cleaned[:200]), False
        if calls:
            return RouterDecision(action="tool_call", tool_calls=calls), True

    # 2. Backtick fenced payload (Hammer / Markdown JSON)
    fenced = _CODE_FENCE_RE.findall(cleaned)
    candidates = fenced + [cleaned]
    for cand in candidates:
        cand_s = cand.strip()
        if cand_s.startswith("[") or cand_s.startswith("{"):
            try:
                parsed_json = json.loads(cand_s)
                coerced = _coerce_json_calls(parsed_json)
                if coerced is not None:
                    if len(coerced) == 0:
                        return RouterDecision(action="direct_reply", response="[]"), True
                    return RouterDecision(action="tool_call", tool_calls=coerced), True
            except Exception:
                pass

        # 3. ToolACE Pythonic [func(k=v)] syntax
        py_calls = parse_toolace_bracket_calls(cand_s)
        if py_calls:
            return RouterDecision(action="tool_call", tool_calls=py_calls), True

    # Plain natural-language reply -> abstention / clarification / direct_reply
    return RouterDecision(action="direct_reply", response=cleaned), True
