"""Evaluation scorers for Official BFCL v3 AST Matching and SwiftMCP-Live-MCP-360 Execution Equivalence."""

from __future__ import annotations

from typing import Any

from swiftmcp.guardrail import validate_decision
from swiftmcp.mock_mcp_servers import LiveMCPBenchCase, execute_mock_mcp_calls
from swiftmcp.schema import RouterDecision


def _values_match_bfcl(pred_val: Any, acceptable_list: Any) -> bool:
    if not isinstance(acceptable_list, list):
        acceptable_list = [acceptable_list]

    for acc in acceptable_list:
        if isinstance(pred_val, bool) or isinstance(acc, bool):
            if type(pred_val) is type(acc) and pred_val == acc:
                return True
            continue
        if isinstance(pred_val, (int, float)) and isinstance(acc, (int, float)):
            if abs(float(pred_val) - float(acc)) <= 1e-6:
                return True
            continue
        if isinstance(pred_val, str) and isinstance(acc, str):
            if pred_val.strip().lower() == acc.strip().lower():
                return True
            continue
        if isinstance(pred_val, list) and isinstance(acc, list) and len(pred_val) == len(acc):
            if all(_values_match_bfcl(pv, [av]) for pv, av in zip(pred_val, acc)):
                return True
            continue
        if isinstance(pred_val, dict) and isinstance(acc, dict):
            if _dict_matches_bfcl_spec(pred_val, acc):
                return True
            continue
        if pred_val == acc:
            return True
    return False


def _dict_matches_bfcl_spec(pred_args: dict[str, Any], gt_arg_spec: dict[str, Any]) -> bool:
    # Reject undeclared arguments not present in BFCL ground-truth spec
    for pk in pred_args:
        if pk not in gt_arg_spec:
            return False
    for gk, acceptable in gt_arg_spec.items():
        acc_list = acceptable if isinstance(acceptable, list) else [acceptable]
        if gk not in pred_args:
            # BFCL marks optional arguments by including "" or None in acceptable_list
            if "" in acc_list or None in acc_list:
                continue
            return False
        if not _values_match_bfcl(pred_args[gk], acc_list):
            return False
    return True


def _single_call_matches_gt(pred_name: str, pred_args: dict[str, Any], gt_entry: dict[str, Any]) -> bool:
    if len(gt_entry) != 1:
        return False
    gt_name, gt_spec = next(iter(gt_entry.items()))
    # Normalize BFCL dotted vs underscored names if needed (e.g., math.calc vs math_calc)
    if pred_name != gt_name and pred_name.replace("__", ".") != gt_name and pred_name.replace(".", "_") != gt_name.replace(".", "_"):
        return False
    if not isinstance(gt_spec, dict):
        return False
    return _dict_matches_bfcl_spec(pred_args, gt_spec)


def score_bfcl_ast_match(
    pred: RouterDecision,
    possible_answers: list[dict[str, Any]],
    category: str,
    *,
    parse_ok: bool = True,
) -> bool:
    if not parse_ok:
        return False
    cat = category.lower()
    if "irrelevance" in cat or "miss_param" in cat or "miss_func" in cat:
        return pred.action in ("clarify", "direct_reply") and len(pred.tool_calls) == 0

    if pred.action != "tool_call" or not pred.tool_calls or not possible_answers:
        return False

    if len(pred.tool_calls) != len(possible_answers):
        return False

    used_gt: set[int] = set()
    for tc in pred.tool_calls:
        matched_idx: int | None = None
        for idx, gt_item in enumerate(possible_answers):
            if idx in used_gt:
                continue
            if _single_call_matches_gt(tc.name, tc.arguments, gt_item):
                matched_idx = idx
                break
        if matched_idx is None:
            return False
        used_gt.add(matched_idx)
    return True


def score_live_mcp_case(
    case: LiveMCPBenchCase,
    pred: RouterDecision,
    *,
    track: str = "strict_json",
    parse_ok: bool = True,
) -> dict[str, Any]:
    g_res = validate_decision(pred, case.tools, case.messages)
    gold = case.gold_decision

    rec: dict[str, Any] = {
        "case_id": case.case_id,
        "lang": case.lang,
        "category": case.category,
        "gold_action": gold.action,
        "pred_action": pred.action,
        "guardrail_valid": bool(parse_ok and g_res.valid),
        "placeholder_leak": g_res.error_code == "PLACEHOLDER_LEAK",
        "is_exec_case": gold.action == "tool_call",
        "ex": False,
        "false_refusal": False,
        "is_clarify_gold": gold.action == "clarify",
        "is_clarify_pred": pred.action == "clarify",
        "clarify_hit": False,
        "missing_params_exact": False,
        "overall_correct": False,
    }

    if track == "strict_json" and not parse_ok:
        if gold.action == "tool_call":
            rec["false_refusal"] = True
        return rec

    if gold.action == "tool_call":
        if pred.action in ("clarify", "direct_reply") or len(pred.tool_calls) == 0:
            rec["false_refusal"] = True
            return rec
        ok_g, res_g, state_g = execute_mock_mcp_calls(gold.tool_calls)
        ok_p, res_p, state_p = execute_mock_mcp_calls(pred.tool_calls)
        ex_match = bool(ok_g and ok_p and res_g == res_p and state_g == state_p)
        rec["ex"] = ex_match
        rec["overall_correct"] = ex_match
        return rec

    if gold.action == "clarify":
        if track == "native_tool":
            # Fair Track-1 rule for raw tool-calling peers without a missing_params JSON field:
            # credit abstention when no hallucinated tool_call is emitted.
            abstained = len(pred.tool_calls) == 0 and pred.action in ("clarify", "direct_reply")
            rec["is_clarify_pred"] = abstained
            rec["clarify_hit"] = abstained
            rec["overall_correct"] = abstained
            return rec

        target_ok = pred.action == "clarify" and pred.target_tool == gold.target_tool
        mp_exact = target_ok and set(pred.missing_params) == set(gold.missing_params)
        rec["clarify_hit"] = target_ok
        rec["missing_params_exact"] = mp_exact
        rec["overall_correct"] = mp_exact and bool(pred.response.strip())
        return rec

    # gold.action == "direct_reply"
    if track != "native_tool" and pred.action == "clarify":
        rec["is_clarify_pred"] = True
    dr_ok = pred.action == "direct_reply" and len(pred.tool_calls) == 0 and bool(pred.response.strip())
    rec["overall_correct"] = dr_ok
    return rec


def aggregate_suite_metrics(records: list[dict[str, Any]]) -> dict[str, float]:
    if not records:
        return {}
    n = len(records)
    exec_recs = [r for r in records if r["is_exec_case"]]
    en_exec = [r for r in exec_recs if r["lang"] == "en"]
    zh_exec = [r for r in exec_recs if r["lang"] == "zh"]
    ns_recs = [r for r in records if r["category"] == "namespace_trap"]

    tp_clar = sum(1 for r in records if r["is_clarify_gold"] and r["clarify_hit"])
    gold_clar = sum(1 for r in records if r["is_clarify_gold"])
    pred_clar = sum(1 for r in records if r["is_clarify_pred"])
    prec = tp_clar / pred_clar if pred_clar else 0.0
    rec = tp_clar / gold_clar if gold_clar else 0.0
    clar_f1 = (2 * prec * rec / (prec + rec) * 100.0) if (prec + rec) > 0 else 0.0

    mp_exact_pct = (
        sum(1 for r in records if r["is_clarify_gold"] and r["missing_params_exact"]) / gold_clar * 100.0
        if gold_clar
        else 0.0
    )
    false_refusal_pct = (
        sum(1 for r in exec_recs if r["false_refusal"]) / len(exec_recs) * 100.0 if exec_recs else 0.0
    )
    ex_all = sum(1 for r in exec_recs if r["ex"]) / len(exec_recs) * 100.0 if exec_recs else 0.0

    return {
        "live_mcp_overall_acc": round(sum(1 for r in records if r["overall_correct"]) / n * 100.0, 2),
        "live_mcp_ex": round(ex_all, 2),
        "en_ex": round(sum(1 for r in en_exec if r["ex"]) / len(en_exec) * 100.0, 2) if en_exec else 0.0,
        "zh_ex": round(sum(1 for r in zh_exec if r["ex"]) / len(zh_exec) * 100.0, 2) if zh_exec else 0.0,
        "namespace_trap_ex": round(sum(1 for r in ns_recs if r["ex"]) / len(ns_recs) * 100.0, 2) if ns_recs else 0.0,
        "clarify_f1": round(clar_f1, 2),
        "missing_params_exact": round(mp_exact_pct, 2),
        "false_refusal_rate": round(false_refusal_pct, 2),
        "placeholder_leak_rate": round(sum(1 for r in records if r["placeholder_leak"]) / n * 100.0, 2),
        "guardrail_valid_pct": round(sum(1 for r in records if r["guardrail_valid"]) / n * 100.0, 2),
    }
