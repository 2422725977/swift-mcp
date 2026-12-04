from __future__ import annotations

from collections import Counter

from swiftmcp.eval_metrics import (
    aggregate_suite_metrics,
    score_bfcl_ast_match,
    score_live_mcp_case,
)
from swiftmcp.guardrail import validate_decision
from swiftmcp.mock_mcp_servers import (
    build_live_mcp_360_suite,
    build_mock_mcp_catalog,
    execute_mock_mcp_calls,
)
from swiftmcp.peer_adapters import format_peer_prompt, parse_peer_native_output
from swiftmcp.schema import RouterDecision, ToolCallItem


def test_mock_catalog_has_10_servers_and_36_plus_tools():
    cat = build_mock_mcp_catalog()
    assert len(cat) == 10
    total_tools = sum(len(v) for v in cat.values())
    assert total_tools >= 36


def test_live_mcp_360_gold_100_percent_guardrail_and_exec_valid():
    suite = build_live_mcp_360_suite()
    assert len(suite) == 360
    assert sum(1 for c in suite if c.lang == "en") == 180
    assert sum(1 for c in suite if c.lang == "zh") == 180

    cats = Counter(c.category for c in suite)
    assert cats["high_noise_exec"] == 120
    assert cats["contrastive_complete"] == 40
    assert cats["contrastive_optional"] == 40
    assert cats["clarify_missing"] == 40
    assert cats["namespace_trap"] == 60
    assert cats["direct_reply"] + cats["post_tool_stop"] == 60
    assert cats["post_tool_stop"] >= 20

    for c in suite:
        if c.category == "high_noise_exec":
            assert len(c.tools) >= 20
        g = validate_decision(c.gold_decision, c.tools, c.messages)
        assert g.valid, f"{c.case_id} gold failed guardrail: {g.errors}"
        if c.gold_decision.action == "tool_call":
            ok, results, _ = execute_mock_mcp_calls(c.gold_decision.tool_calls)
            assert ok and len(results) == len(c.gold_decision.tool_calls), f"{c.case_id} mock exec failed: {results}"
        rec = score_live_mcp_case(c, c.gold_decision)
        assert rec["overall_correct"] is True, f"{c.case_id} self-score failed: {rec}"

    agg = aggregate_suite_metrics([score_live_mcp_case(c, c.gold_decision) for c in suite])
    assert agg["live_mcp_overall_acc"] == 100.0
    assert agg["live_mcp_ex"] == 100.0
    assert agg["clarify_f1"] == 100.0
    assert agg["false_refusal_rate"] == 0.0
    assert agg["placeholder_leak_rate"] == 0.0


def test_peer_native_parsers_fairly_score_xlam_hammer_qwen_arch_and_toolace():
    xlam_raw = '[{"name": "github__list_pulls", "arguments": {"owner": "vitejs", "repo": "vite"}}]'
    hammer_raw = '```[{"name": "github__list_pulls", "arguments": {"owner": "vitejs", "repo": "vite"}}]```'
    qwen_raw = '<tool_call>\n{"name": "github__list_pulls", "arguments": {"owner": "vitejs", "repo": "vite"}}\n</tool_call>'
    toolace_raw = '[github__list_pulls(owner="vitejs", repo="vite")]'
    for fam, raw in [
        ("xlam", xlam_raw),
        ("hammer", hammer_raw),
        ("qwen_native", qwen_raw),
        ("arch", qwen_raw),
        ("toolace", toolace_raw),
    ]:
        msgs = format_peer_prompt(fam, [{"name": "github__list_pulls", "description": "List PRs", "parameters": {"type": "object", "properties": {"owner": {"type": "string"}, "repo": {"type": "string"}}, "required": ["owner", "repo"]}}], [{"role": "user", "content": "list PRs"}])
        assert len(msgs) >= 2
        dec, ok = parse_peer_native_output(fam, raw)
        assert ok and dec.action == "tool_call" and dec.tool_calls[0].arguments["repo"] == "vite"


def test_bfcl_ast_matcher_handles_acceptable_value_lists_and_irrelevance():
    pred_call = RouterDecision(
        action="tool_call",
        tool_calls=[ToolCallItem(name="calc_area", arguments={"width": 10, "unit": "m"})],
    )
    gt = [{"calc_area": {"width": [10, 10.0], "unit": ["m", "meters", ""]}}]
    assert score_bfcl_ast_match(pred_call, gt, "simple") is True

    pred_wrong = RouterDecision(
        action="tool_call",
        tool_calls=[ToolCallItem(name="calc_area", arguments={"width": 99, "unit": "m"})],
    )
    assert score_bfcl_ast_match(pred_wrong, gt, "simple") is False

    pred_abstain = RouterDecision(action="direct_reply", response="No tool matches this request.")
    assert score_bfcl_ast_match(pred_abstain, [], "irrelevance") is True
    assert score_bfcl_ast_match(pred_call, [], "irrelevance") is False
