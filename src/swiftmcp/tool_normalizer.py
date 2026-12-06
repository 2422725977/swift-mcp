"""Normalize OpenAI, MCP, xLAM/APIGen, ToolACE, and BFCL tool definitions into JSON Schema Draft-07."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

_TYPE_ALIASES: dict[str, str | None] = {
    "str": "string",
    "string": "string",
    "char": "string",
    "int": "integer",
    "integer": "integer",
    "long": "integer",
    "short": "integer",
    "float": "number",
    "double": "number",
    "decimal": "number",
    "number": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "dict": "object",
    "object": "object",
    "map": "object",
    "hashmap": "object",
    "json": "object",
    "list": "array",
    "array": "array",
    "tuple": "array",
    "set": "array",
    "any": None,
}

_STRICT_SCHEMA_META_KEYS = {
    "$schema",
    "$defs",
    "definitions",
    "additionalProperties",
    "allOf",
    "anyOf",
    "oneOf",
}


@dataclass(slots=True)
class CanonicalTool:
    name: str
    description: str
    parameters: dict[str, Any]
    required: list[str]
    allow_additional_props: bool = False

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


def _normalize_type_token(raw_type: Any) -> str | list[str] | None:
    if isinstance(raw_type, list):
        mapped: list[str] = []
        for item in raw_type:
            if item == "null":
                mapped.append("null")
            else:
                norm = _normalize_type_token(item)
                if isinstance(norm, str):
                    mapped.append(norm)
        return mapped if mapped else None
    if not isinstance(raw_type, str):
        return None
    cleaned = raw_type.strip().lower()
    if cleaned.startswith("list[") or cleaned.startswith("array[") or cleaned.startswith("tuple["):
        return "array"
    if cleaned.startswith("dict[") or cleaned.startswith("map["):
        return "object"
    if ", optional" in cleaned:
        cleaned = cleaned.replace(", optional", "").strip()
    return _TYPE_ALIASES.get(cleaned, "string" if cleaned not in ("null",) else "null")


def _normalize_prop_schema(prop: Any) -> dict[str, Any]:
    if not isinstance(prop, dict):
        return {}
    out: dict[str, Any] = {}
    if "type" in prop:
        mapped_t = _normalize_type_token(prop["type"])
        if mapped_t is not None:
            out["type"] = mapped_t

    for passthrough in (
        "description",
        "enum",
        "default",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minLength",
        "maxLength",
        "pattern",
        "minItems",
        "maxItems",
        "uniqueItems",
    ):
        if passthrough in prop and prop[passthrough] is not None:
            out[passthrough] = prop[passthrough]

    if out.get("type") == "array":
        raw_items = prop.get("items")
        if isinstance(raw_items, dict):
            out["items"] = _normalize_prop_schema(raw_items)
        else:
            out["items"] = {}

    if out.get("type") == "object":
        raw_sub = prop.get("properties")
        if isinstance(raw_sub, dict):
            out["properties"] = {k: _normalize_prop_schema(v) for k, v in raw_sub.items()}
            if isinstance(prop.get("required"), list):
                out["required"] = [str(r) for r in prop["required"] if r in out["properties"]]
        if "additionalProperties" in prop:
            ap = prop["additionalProperties"]
            out["additionalProperties"] = _normalize_prop_schema(ap) if isinstance(ap, dict) else bool(ap)

    for comb in ("anyOf", "oneOf", "allOf"):
        if isinstance(prop.get(comb), list):
            out[comb] = [_normalize_prop_schema(sub) for sub in prop[comb]]

    return out


def _is_flat_xlam_param_map(raw_params: dict[str, Any]) -> bool:
    """Detect xLAM/APIGen flat parameter dicts: {'city': {'type': 'str', 'description': '...'}}."""
    if not raw_params:
        return False
    if any(k in _STRICT_SCHEMA_META_KEYS for k in raw_params):
        return False
    if isinstance(raw_params.get("properties"), dict) or isinstance(raw_params.get("required"), list):
        return False
    if isinstance(raw_params.get("type"), (str, list)):
        return False
    return all(isinstance(v, dict) and ("type" in v or "description" in v or "default" in v) for v in raw_params.values())


def normalize_tool(raw_tool: dict[str, Any]) -> CanonicalTool:
    if raw_tool.get("type") == "function" and isinstance(raw_tool.get("function"), dict):
        inner = raw_tool["function"]
    else:
        inner = raw_tool

    name = str(inner.get("name") or inner.get("func_name") or "").strip()
    if not name:
        raise ValueError(f"Tool definition missing 'name': {raw_tool!r}")
    description = str(inner.get("description") or inner.get("func_desc") or "").strip()

    raw_params = inner.get("parameters")
    if raw_params is None:
        raw_params = inner.get("inputSchema") or inner.get("input_schema") or {}
    if isinstance(raw_params, str):
        raw_params = json.loads(raw_params) if raw_params.strip() else {}
    if not isinstance(raw_params, dict):
        raw_params = {}

    allow_additional = False
    if _is_flat_xlam_param_map(raw_params):
        props: dict[str, Any] = {}
        req: list[str] = []
        for p_name, p_spec in raw_params.items():
            raw_t = str(p_spec.get("type", "string"))
            is_optional = "optional" in raw_t.lower() or ("default" in p_spec and p_spec["default"] not in (None,))
            norm_p = _normalize_prop_schema(p_spec)
            if p_spec.get("default") == "":
                # In xLAM, default="" frequently marks an optional string, whereas absent default marks required
                is_optional = True
            props[str(p_name)] = norm_p
            if not is_optional and p_spec.get("required", True) is not False:
                req.append(str(p_name))
        parameters = {"type": "object", "properties": props, "required": req}
    else:
        raw_props = raw_params.get("properties")
        if not isinstance(raw_props, dict):
            raw_props = {}
        props = {str(k): _normalize_prop_schema(v) for k, v in raw_props.items()}
        raw_req = raw_params.get("required")
        req = [str(r) for r in raw_req if str(r) in props] if isinstance(raw_req, list) else []
        ap = raw_params.get("additionalProperties")
        if ap is True or isinstance(ap, dict):
            allow_additional = True
        parameters = {"type": "object", "properties": props, "required": req}
        if allow_additional:
            parameters["additionalProperties"] = _normalize_prop_schema(ap) if isinstance(ap, dict) else True

    return CanonicalTool(
        name=name,
        description=description,
        parameters=parameters,
        required=req,
        allow_additional_props=allow_additional,
    )


def normalize_tool_list(raw_tools: list[dict[str, Any]] | str | None) -> list[CanonicalTool]:
    if not raw_tools:
        return []
    if isinstance(raw_tools, str):
        parsed = json.loads(raw_tools)
        if isinstance(parsed, dict):
            parsed = [parsed]
        raw_tools = parsed
    return [normalize_tool(t) for t in raw_tools]


def render_tools_manifest(tools: list[CanonicalTool]) -> str:
    return json.dumps([t.to_manifest_dict() for t in tools], ensure_ascii=False, separators=(",", ":"))
