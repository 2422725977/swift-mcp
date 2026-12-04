from __future__ import annotations

import json

from swiftmcp.schema import (
    SYSTEM_PROMPT,
    RouterDecision,
    ToolCallItem,
    build_repair_messages,
    build_router_messages,
    export_router_json_schema,
    parse_router_output,
    truncate_tool_observation,
)
from swiftmcp.tool_normalizer import (
    CanonicalTool,
    normalize_tool,
    normalize_tool_list,
    render_tools_manifest,
)


def test_system_prompt_budget_and_router_output_recovery():
    assert len(SYSTEM_PROMPT.split()) <= 175
    raw = (
        "<think>\n\n</think>\n```json\n"
        '{"plan":"","action":"tool_call","tool_calls":[{"name":"git__status","arguments":{}},],'
        '"target_tool":"","missing_params":[],"response":""}\n```'
    )
    dec = parse_router_output(raw)
    assert dec.action == "tool_call"
    assert dec.tool_calls[0].name == "git__status"
    assert dec.tool_calls[0].arguments == {}


def test_export_router_json_schema_has_required_contract_fields():
    schema = export_router_json_schema()
    props = schema["properties"]
    for key in ("plan", "action", "tool_calls", "target_tool", "missing_params", "response"):
        assert key in props


def test_normalize_heterogeneous_mcp_and_zero_arg_tool_schemas():
    mcp_tool = {"name": "fs__pwd", "description": "Print cwd", "inputSchema": {"type": "object"}}
    oai_tool = {
        "type": "function",
        "function": {
            "name": "math__calc",
            "description": "Calc",
            "parameters": {
                "type": "dict",
                "properties": {
                    "x": {"type": "float"},
                    "items": {"type": "tuple", "items": {"type": "int"}},
                },
                "required": ["x"],
            },
        },
    }
    norm = normalize_tool_list([mcp_tool, oai_tool])
    assert isinstance(norm[0], CanonicalTool)
    assert norm[0].name == "fs__pwd"
    assert norm[0].parameters["properties"] == {}
    assert norm[0].required == []
    assert norm[0].allow_additional_props is False

    assert norm[1].parameters["type"] == "object"
    assert norm[1].parameters["properties"]["x"]["type"] == "number"
    assert norm[1].parameters["properties"]["items"]["type"] == "array"
    assert norm[1].parameters["properties"]["items"]["items"]["type"] == "integer"

    manifest = json.loads(render_tools_manifest(norm))
    assert [t["name"] for t in manifest] == ["fs__pwd", "math__calc"]


def test_tool_observation_truncation_and_message_serialization():
    huge = "A" * 800 + "MIDDLE" * 500 + "Z" * 800
    trunc = truncate_tool_observation(huge, max_chars=1024)
    assert len(trunc) <= 1024
    assert trunc.startswith("A" * 100)
    assert trunc.endswith("Z" * 100)

    tools = [{"name": "github__get_pr", "description": "Get PR", "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}}]
    convo = [
        {"role": "user", "content": "Check PR 7"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "github__get_pr", "arguments": '{"id": 7}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": huge},
    ]
    msgs = build_router_messages(tools, convo)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system" and msgs[0]["content"] == SYSTEM_PROMPT
    assert "github__get_pr" in msgs[1]["content"]
    assert '"id": 7' in msgs[1]["content"] or '"id":7' in msgs[1]["content"]

    rep = build_repair_messages(tools, convo[:1], '{"action":"tool_call"}', "CONTRACT_INVARIANT_ERROR: empty tool_calls")
    assert len(rep) == 2
    assert "CONTRACT_INVARIANT_ERROR" in rep[1]["content"]


def test_xlam_flat_parameter_map_and_string_arguments_coercion():
    xlam_tool = {
        "name": "weather__current",
        "description": "Get weather",
        "parameters": {
            "city": {"type": "str", "description": "City name"},
            "units": {"type": "str, optional", "default": "metric"},
        },
    }
    canon = normalize_tool(xlam_tool)
    assert canon.required == ["city"]
    assert canon.parameters["properties"]["city"]["type"] == "string"
    assert canon.parameters["properties"]["units"]["type"] == "string"

    item = ToolCallItem(name="weather__current", arguments='{"city": "Shanghai"}')
    assert item.arguments == {"city": "Shanghai"}

