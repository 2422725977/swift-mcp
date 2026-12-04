#!/usr/bin/env python3
"""Multi-core CPU Dataset Builder for SwiftMCP (1.7B / 4B / 8B).

Curates and deterministically validates:
- data/processed/train_sft.jsonl (24,000 rows: 67% tool_call / 18% self_repair / 15% clarify + direct_reply)
- data/processed/val_sft.jsonl (1,200 stratified validation rows)
- data/processed/train_dpo.jsonl (4,000 hard-negative RPO-DPO preference pairs)
- data/processed/bench_bfcl_600.jsonl (600 official stratified BFCL v3 benchmark rows)
- data/processed/bench_live_mcp_360.jsonl (360 Live-MCP deterministic execution benchmark rows)
- data/processed/manifest.json (cryptographic SHA-256 + zero-leakage & license audit)
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

# Disable Rust hf-xet CAS client so huggingface_hub uses standard Python HTTPS (respecting SSL_CERT_FILE proxy certs)
os.environ["HF_HUB_DISABLE_XET"] = "1"
if not os.environ.get("HF_TOKEN"):
    _dotenv = Path.home() / ".env"
    if _dotenv.exists():
        for _ln in _dotenv.read_text(encoding="utf-8", errors="ignore").splitlines():
            if _ln.startswith("HF_TOKEN="):
                os.environ["HF_TOKEN"] = _ln.split("=", 1)[1].strip().strip('"').strip("'")
                break

from datasets import load_dataset
from huggingface_hub import hf_hub_download

from swiftmcp.guardrail import validate_decision
from swiftmcp.mock_mcp_servers import build_live_mcp_360_suite
from swiftmcp.peer_adapters import parse_toolace_bracket_calls
from swiftmcp.schema import (
    RouterDecision,
    ToolCallItem,
    build_repair_messages,
    build_router_messages,
    parse_router_output,
)
from swiftmcp.tool_normalizer import CanonicalTool, normalize_tool_list

_NORM_RE = re.compile(r"[^\w\u4e00-\u9fff]+", re.UNICODE)
_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")

BFCL_CLASS_TO_DOC = {
    "GorillaFileSystem": "gorilla_file_system.json",
    "MathAPI": "math_api.json",
    "MessageAPI": "message_api.json",
    "TwitterAPI": "posting_api.json",
    "TicketAPI": "ticket_api.json",
    "TradingBot": "trading_bot.json",
    "TravelAPI": "travel_booking.json",
    "VehicleControlAPI": "vehicle_control.json",
}


def normalize_fingerprint(text: str) -> str:
    return _NORM_RE.sub(" ", (text or "").strip().lower()).strip()


def sanitize_tool_name(name: str) -> str:
    s = _SAFE_NAME_RE.sub("_", name.strip()).strip("_")
    return s[:64] if s else "tool_fn"


def serialize_decision(dec: RouterDecision) -> str:
    return json.dumps(dec.model_dump(), ensure_ascii=False, separators=(",", ":"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Official BFCL v3 Benchmark Extraction & Complete Holdout Fingerprinting
# ---------------------------------------------------------------------------

def _load_jsonl_file(path: str | Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                items.append(json.loads(ln))
    return items


def _parse_bfcl_multi_turn_gt_call(call_str: str) -> dict[str, Any] | None:
    parsed = parse_toolace_bracket_calls(f"[{call_str}]")
    if not parsed:
        return None
    tc = parsed[0]
    return {tc.name: {k: [v] for k, v in tc.arguments.items()}}


def build_bfcl_600_and_fingerprints(rng: random.Random) -> tuple[list[dict[str, Any]], set[str]]:
    repo = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
    forbidden: set[str] = set()

    single_turn_specs = [
        ("BFCL_v3_simple.json", "possible_answer/BFCL_v3_simple.json", "simple", 120),
        ("BFCL_v3_live_simple.json", "possible_answer/BFCL_v3_live_simple.json", "live_simple", 60),
        ("BFCL_v3_multiple.json", "possible_answer/BFCL_v3_multiple.json", "multiple", 80),
        ("BFCL_v3_live_multiple.json", "possible_answer/BFCL_v3_live_multiple.json", "live_multiple", 40),
        ("BFCL_v3_parallel.json", "possible_answer/BFCL_v3_parallel.json", "parallel", 70),
        ("BFCL_v3_parallel_multiple.json", "possible_answer/BFCL_v3_parallel_multiple.json", "parallel_multiple", 30),
        ("BFCL_v3_irrelevance.json", None, "irrelevance", 80),
        ("BFCL_v3_live_irrelevance.json", None, "live_irrelevance", 40),
    ]

    bfcl_bench: list[dict[str, Any]] = []

    for q_file, a_file, cat, sample_n in single_turn_specs:
        qp = hf_hub_download(repo_id=repo, repo_type="dataset", filename=q_file)
        q_rows = _load_jsonl_file(qp)
        ans_map: dict[str, list[dict[str, Any]]] = {}
        if a_file:
            ap = hf_hub_download(repo_id=repo, repo_type="dataset", filename=a_file)
            for a_row in _load_jsonl_file(ap):
                ans_map[str(a_row["id"])] = a_row["ground_truth"]

        candidates: list[dict[str, Any]] = []
        for qr in q_rows:
            turns = qr.get("question") or []
            flat_msgs = turns[0] if (turns and isinstance(turns[0], list)) else turns
            for m in flat_msgs:
                if isinstance(m, dict) and m.get("content"):
                    fp = normalize_fingerprint(str(m["content"]))
                    if fp:
                        forbidden.add(fp)
            qid = str(qr["id"])
            gt = ans_map.get(qid, []) if a_file else []
            if a_file and not gt:
                continue
            candidates.append(
                {
                    "id": qid,
                    "category": cat,
                    "tools": qr.get("function", []),
                    "messages": flat_msgs,
                    "possible_answers": gt,
                }
            )
        rng.shuffle(candidates)
        bfcl_bench.extend(candidates[:sample_n])

    # Load multi-turn function docs for miss_param and miss_func
    class_docs: dict[str, list[dict[str, Any]]] = {}
    for cls_name, doc_fn in BFCL_CLASS_TO_DOC.items():
        dp = hf_hub_download(repo_id=repo, repo_type="dataset", filename=f"multi_turn_func_doc/{doc_fn}")
        class_docs[cls_name] = _load_jsonl_file(dp)

    for mt_file, mt_ans_file, cat, sample_n in [
        ("BFCL_v3_multi_turn_miss_param.json", "possible_answer/BFCL_v3_multi_turn_miss_param.json", "multi_turn_miss_param", 40),
        ("BFCL_v3_multi_turn_miss_func.json", "possible_answer/BFCL_v3_multi_turn_miss_func.json", "multi_turn_miss_func", 40),
    ]:
        qp = hf_hub_download(repo_id=repo, repo_type="dataset", filename=mt_file)
        ap = hf_hub_download(repo_id=repo, repo_type="dataset", filename=mt_ans_file)
        q_rows = _load_jsonl_file(qp)
        a_map = {str(r["id"]): r["ground_truth"] for r in _load_jsonl_file(ap)}

        mt_candidates: list[dict[str, Any]] = []
        for qr in q_rows:
            qid = str(qr["id"])
            turns = qr.get("question") or []
            gt_turns = a_map.get(qid, [])
            for t_msgs in turns:
                for m in t_msgs:
                    if isinstance(m, dict) and m.get("content"):
                        fp = normalize_fingerprint(str(m["content"]))
                        if fp:
                            forbidden.add(fp)

            base_tools: list[dict[str, Any]] = []
            seen_t: set[str] = set()
            for cls_name in qr.get("involved_classes", []):
                for td in class_docs.get(cls_name, []):
                    if td["name"] not in seen_t:
                        base_tools.append(td)
                        seen_t.add(td["name"])

            missed_fn_map = qr.get("missed_function") or {}
            # Find the abstention turn where gt_turns[t_idx] == []
            target_turn: int | None = None
            for t_idx, gt_step in enumerate(gt_turns):
                if isinstance(gt_step, list) and len(gt_step) == 0 and t_idx < len(turns):
                    target_turn = t_idx
                    break
            if target_turn is None:
                continue

            withheld = set(missed_fn_map.get(str(target_turn), []))
            active_tools = [t for t in base_tools if t["name"] not in withheld]

            convo_msgs: list[dict[str, Any]] = []
            for prev_i in range(target_turn):
                convo_msgs.extend(turns[prev_i])
                prev_gt = gt_turns[prev_i]
                if prev_gt:
                    tcs = []
                    for c_i, c_str in enumerate(prev_gt):
                        parsed_c = parse_toolace_bracket_calls(f"[{c_str}]")
                        if parsed_c:
                            tcs.append(
                                {
                                    "id": f"bfcl_{prev_i}_{c_i}",
                                    "type": "function",
                                    "function": {
                                        "name": parsed_c[0].name,
                                        "arguments": json.dumps(parsed_c[0].arguments, ensure_ascii=False),
                                    },
                                }
                            )
                    if tcs:
                        convo_msgs.append({"role": "assistant", "tool_calls": tcs})
                        for tc in tcs:
                            convo_msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": '{"status": "ok"}'})
            convo_msgs.extend(turns[target_turn])

            mt_candidates.append(
                {
                    "id": f"{qid}_turn{target_turn}",
                    "category": cat,
                    "tools": active_tools,
                    "messages": convo_msgs,
                    "possible_answers": [],
                }
            )
        rng.shuffle(mt_candidates)
        bfcl_bench.extend(mt_candidates[:sample_n])

    assert len(bfcl_bench) == 600, f"Expected 600 BFCL rows, got {len(bfcl_bench)}"
    return bfcl_bench, forbidden


# ---------------------------------------------------------------------------
# 2. Multi-Core Row Parsers for Public Open-Licensed Datasets
# ---------------------------------------------------------------------------

def _worker_parse_apigen_chunk(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    valid_items: list[dict[str, Any]] = []
    for r in rows:
        try:
            q = str(r.get("query") or "").strip()
            if not q or len(q) > 1200:
                continue
            raw_tools = json.loads(r["tools"]) if isinstance(r["tools"], str) else r["tools"]
            raw_ans = json.loads(r["answers"]) if isinstance(r["answers"], str) else r["answers"]
            if not isinstance(raw_tools, list) or not raw_tools or not isinstance(raw_ans, list) or not raw_ans:
                continue

            name_map: dict[str, str] = {}
            cleaned_tools: list[dict[str, Any]] = []
            for t in raw_tools:
                orig = str(t.get("name") or "").strip()
                if not orig:
                    continue
                safe = sanitize_tool_name(orig)
                name_map[orig] = safe
                t_copy = dict(t)
                t_copy["name"] = safe
                cleaned_tools.append(t_copy)

            canon_tools = normalize_tool_list(cleaned_tools)
            calls: list[ToolCallItem] = []
            for a in raw_ans:
                orig_n = str(a.get("name") or "").strip()
                safe_n = name_map.get(orig_n, sanitize_tool_name(orig_n))
                args = a.get("arguments") or {}
                if isinstance(args, str):
                    args = json.loads(args)
                if not isinstance(args, dict):
                    continue
                calls.append(ToolCallItem(name=safe_n, arguments=args))

            if not calls:
                continue
            plan = "" if len(calls) == 1 else f"parallel {len(calls)} calls"
            dec = RouterDecision(plan=plan, action="tool_call", tool_calls=calls)
            msgs = [{"role": "user", "content": q}]
            gres = validate_decision(dec, canon_tools, msgs)
            if not gres.valid:
                continue
            valid_items.append(
                {
                    "source": "argilla/apigen-function-calling",
                    "tools": [ct.to_manifest_dict() for ct in canon_tools],
                    "messages": msgs,
                    "decision": dec.model_dump(),
                    "is_parallel": len(calls) > 1,
                }
            )
        except Exception:
            continue
    return valid_items


def _extract_json_array_from_system(sys_text: str) -> list[dict[str, Any]] | None:
    idx = sys_text.find("[{")
    if idx == -1:
        idx = sys_text.find("[")
    if idx == -1:
        return None
    try:
        parsed, _ = json.JSONDecoder().raw_decode(sys_text[idx:])
        return parsed if isinstance(parsed, list) else None
    except Exception:
        return None


def _worker_parse_toolace_chunk(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    buckets: dict[str, list[dict[str, Any]]] = {
        "single": [],
        "parallel": [],
        "multi_turn": [],
        "post_tool_stop": [],
        "direct_reply": [],
    }
    for r in rows:
        try:
            raw_tools = _extract_json_array_from_system(str(r.get("system") or ""))
            convs = r.get("conversations") or []
            if not raw_tools or not convs or len(raw_tools) > 25:
                continue

            name_map: dict[str, str] = {}
            cleaned_tools: list[dict[str, Any]] = []
            for t in raw_tools:
                if not isinstance(t, dict) or not t.get("name"):
                    continue
                orig = str(t["name"]).strip()
                safe = sanitize_tool_name(orig)
                name_map[orig] = safe
                tc = dict(t)
                tc["name"] = safe
                cleaned_tools.append(tc)
            if not cleaned_tools:
                continue
            canon_tools = normalize_tool_list(cleaned_tools)
            manifest_dicts = [ct.to_manifest_dict() for ct in canon_tools]

            history: list[dict[str, Any]] = []
            call_counter = 0
            for turn in convs:
                role = str(turn.get("from") or "").lower()
                val = str(turn.get("value") or "").strip()
                if not val:
                    continue
                if role in ("user", "human"):
                    history.append({"role": "user", "content": val})
                elif role in ("tool", "observation", "function"):
                    tc_id = f"ta_{call_counter}"
                    history.append({"role": "tool", "tool_call_id": tc_id, "content": val[:1024]})
                elif role in ("assistant", "gpt"):
                    if not history:
                        continue
                    parsed_calls = parse_toolace_bracket_calls(val) if val.startswith("[") else None
                    if parsed_calls:
                        mapped_calls = [
                            ToolCallItem(name=name_map.get(c.name, sanitize_tool_name(c.name)), arguments=c.arguments)
                            for c in parsed_calls
                        ]
                        plan = "" if len(mapped_calls) == 1 else f"invoke {len(mapped_calls)} tools"
                        dec = RouterDecision(plan=plan, action="tool_call", tool_calls=mapped_calls)
                        gres = validate_decision(dec, canon_tools, history)
                        if gres.valid:
                            item = {
                                "source": "Team-ACE/ToolACE",
                                "tools": manifest_dicts,
                                "messages": copy.deepcopy(history),
                                "decision": dec.model_dump(),
                            }
                            if len(history) > 1:
                                buckets["multi_turn"].append(item)
                            elif len(mapped_calls) > 1:
                                buckets["parallel"].append(item)
                            else:
                                buckets["single"].append(item)
                        call_counter += 1
                        history.append(
                            {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "id": f"ta_{call_counter}",
                                        "type": "function",
                                        "function": {
                                            "name": mc.name,
                                            "arguments": json.dumps(mc.arguments, ensure_ascii=False),
                                        },
                                    }
                                    for mc in mapped_calls
                                ],
                            }
                        )
                    else:
                        # Natural language assistant turn -> either post_tool_stop or direct_reply
                        if "[" in val and "](" not in val and val.strip().startswith("["):
                            continue
                        concise_resp = val if len(val) <= 420 else (val[:400].rsplit(" ", 1)[0] + "...")
                        last_role = history[-1]["role"]
                        if last_role == "tool":
                            dec = RouterDecision(plan="tool result complete", action="direct_reply", response=concise_resp)
                            if validate_decision(dec, canon_tools, history).valid:
                                buckets["post_tool_stop"].append(
                                    {
                                        "source": "Team-ACE/ToolACE",
                                        "tools": manifest_dicts,
                                        "messages": copy.deepcopy(history),
                                        "decision": dec.model_dump(),
                                    }
                                )
                        elif last_role == "user" and len(history) == 1:
                            # First-turn abstention or explanation
                            dec = RouterDecision(plan="no matching tool or info", action="direct_reply", response=concise_resp)
                            if validate_decision(dec, canon_tools, history).valid:
                                buckets["direct_reply"].append(
                                    {
                                        "source": "Team-ACE/ToolACE",
                                        "tools": manifest_dicts,
                                        "messages": copy.deepcopy(history),
                                        "decision": dec.model_dump(),
                                    }
                                )
                        history.append({"role": "assistant", "content": concise_resp})
        except Exception:
            continue
    return buckets


_GLAIVE_TURN_RE = re.compile(r"(USER|ASSISTANT|FUNCTION RESPONSE):\s*", re.DOTALL)


def _worker_parse_glaive_chunk(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {"multi_turn": [], "post_tool_stop": []}
    for r in rows:
        try:
            sys_txt = str(r.get("system") or "")
            chat_txt = str(r.get("chat") or "").replace("<|endoftext|>", "")
            if "{" not in sys_txt or "<functioncall>" not in chat_txt:
                continue
            # Extract JSON tool definitions from Glaive system prompt
            raw_tools: list[dict[str, Any]] = []
            dec_idx = sys_txt.find("{")
            decoder = json.JSONDecoder()
            while dec_idx != -1 and dec_idx < len(sys_txt):
                try:
                    obj, end_pos = decoder.raw_decode(sys_txt[dec_idx:])
                    if isinstance(obj, dict) and obj.get("name"):
                        obj["name"] = sanitize_tool_name(str(obj["name"]))
                        raw_tools.append(obj)
                    dec_idx += end_pos
                    nxt = sys_txt.find("{", dec_idx)
                    dec_idx = nxt
                except Exception:
                    nxt = sys_txt.find("{", dec_idx + 1)
                    dec_idx = nxt
            if not raw_tools:
                continue
            canon_tools = normalize_tool_list(raw_tools)
            manifest_dicts = [ct.to_manifest_dict() for ct in canon_tools]

            parts = _GLAIVE_TURN_RE.split(chat_txt)
            # parts = [preamble, ROLE1, TEXT1, ROLE2, TEXT2, ...]
            history: list[dict[str, Any]] = []
            tc_seq = 0
            for idx in range(1, len(parts) - 1, 2):
                tag = parts[idx]
                body = parts[idx + 1].strip()
                if not body:
                    continue
                if tag == "USER":
                    history.append({"role": "user", "content": body})
                elif tag == "FUNCTION RESPONSE":
                    history.append({"role": "tool", "tool_call_id": f"gl_{tc_seq}", "content": body[:1024]})
                elif tag == "ASSISTANT":
                    if not history:
                        continue
                    if "<functioncall>" in body:
                        fc_str = body.split("<functioncall>", 1)[1].strip()
                        # Glaive frequently writes single-quoted arguments string: '{"k": "v"}'
                        fc_str_clean = re.sub(r"'(\{.*\})'", r"\1", fc_str, flags=re.DOTALL)
                        fc_obj = json.loads(fc_str_clean)
                        fn_name = sanitize_tool_name(str(fc_obj.get("name") or ""))
                        fn_args = fc_obj.get("arguments") or {}
                        if isinstance(fn_args, str):
                            fn_args = json.loads(fn_args)
                        dec = RouterDecision(action="tool_call", tool_calls=[ToolCallItem(name=fn_name, arguments=fn_args)])
                        if len(history) >= 3 and validate_decision(dec, canon_tools, history).valid:
                            out["multi_turn"].append(
                                {
                                    "source": "glaiveai/glaive-function-calling-v2",
                                    "tools": manifest_dicts,
                                    "messages": copy.deepcopy(history),
                                    "decision": dec.model_dump(),
                                }
                            )
                        tc_seq += 1
                        history.append(
                            {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "id": f"gl_{tc_seq}",
                                        "type": "function",
                                        "function": {"name": fn_name, "arguments": json.dumps(fn_args, ensure_ascii=False)},
                                    }
                                ],
                            }
                        )
                    elif history[-1]["role"] == "tool":
                        concise = body if len(body) <= 360 else (body[:350].rsplit(" ", 1)[0] + "...")
                        dec = RouterDecision(plan="tool result complete", action="direct_reply", response=concise)
                        if validate_decision(dec, canon_tools, history).valid:
                            out["post_tool_stop"].append(
                                {
                                    "source": "glaiveai/glaive-function-calling-v2",
                                    "tools": manifest_dicts,
                                    "messages": copy.deepcopy(history),
                                    "decision": dec.model_dump(),
                                }
                            )
                        history.append({"role": "assistant", "content": concise})
                    else:
                        history.append({"role": "assistant", "content": body})
        except Exception:
            continue
    return out


# ---------------------------------------------------------------------------
# 3. Enterprise MCP Server Catalog (Strictly Disjoint from Live-MCP-360 Entities!)
# ---------------------------------------------------------------------------

def _build_training_mcp_pool() -> list[dict[str, Any]]:
    def _p(t: str, d: str, **kw: Any) -> dict[str, Any]:
        return {"type": t, "description": d, **kw}

    def _t(n: str, d: str, props: dict[str, Any], req: list[str]) -> dict[str, Any]:
        return {"name": n, "description": d, "parameters": {"type": "object", "properties": props, "required": req}}

    return [
        _t("notion__create_page", "Create a Notion wiki page under a parent database", {"database_id": _p("string", "Notion DB ID"), "title": _p("string", "Page title"), "icon": _p("string", "Emoji icon", default="📄")}, ["database_id", "title"]),
        _t("notion__search_pages", "Search Notion workspace pages by keyword", {"query": _p("string", "Keyword"), "page_size": _p("integer", "Max results", minimum=1, maximum=50, default=10)}, ["query"]),
        _t("confluence__create_page", "Create an Atlassian Confluence wiki document", {"space_key": _p("string", "Confluence space key"), "title": _p("string", "Page title"), "body_md": _p("string", "Markdown content")}, ["space_key", "title", "body_md"]),
        _t("linear__create_issue", "Create a Linear engineering issue", {"team_key": _p("string", "Linear team key"), "title": _p("string", "Issue title"), "priority": _p("integer", "Priority 1-4", minimum=1, maximum=4, default=2)}, ["team_key", "title"]),
        _t("linear__list_cycles", "List Linear sprint cycles for a team", {"team_key": _p("string", "Linear team key"), "status": _p("string", "Cycle state", enum=["active", "upcoming", "completed"], default="active")}, ["team_key"]),
        _t("asana__create_task", "Create an Asana project task", {"project_gid": _p("string", "Asana GID"), "name": _p("string", "Task name"), "assignee_email": _p("string", "Optional email", default="")}, ["project_gid", "name"]),
        _t("s3__list_objects", "List objects in an AWS S3 bucket prefix", {"bucket": _p("string", "S3 bucket"), "prefix": _p("string", "Key prefix", default=""), "max_keys": _p("integer", "Max keys", minimum=1, maximum=1000, default=100)}, ["bucket"]),
        _t("s3__delete_object", "Delete an object from AWS S3", {"bucket": _p("string", "S3 bucket"), "key": _p("string", "Object key"), "force": _p("boolean", "Bypass governance", default=False)}, ["bucket", "key"]),
        _t("gcs__delete_blob", "Delete a blob from Google Cloud Storage", {"bucket_name": _p("string", "GCS bucket"), "blob_path": _p("string", "Blob path")}, ["bucket_name", "blob_path"]),
        _t("redis__get_key", "Read string/JSON key from Redis cluster", {"cluster": _p("string", "Cluster alias"), "key": _p("string", "Redis key")}, ["cluster", "key"]),
        _t("redis__flush_prefix", "Delete keys matching a non-wildcard namespace in Redis", {"cluster": _p("string", "Cluster alias"), "namespace": _p("string", "Key namespace"), "force": _p("boolean", "Force flush", default=False)}, ["cluster", "namespace"]),
        _t("mysql__query_orders", "Query read-only MySQL regional sales table", {"region": _p("string", "Sales region", enum=["apac", "emea", "amer"]), "min_amount": _p("number", "Minimum order USD", minimum=0, default=0)}, ["region"]),
        _t("clickhouse__run_metric", "Aggregate telemetry events in ClickHouse", {"event_type": _p("string", "Event name"), "granularity": _p("string", "Time bucket", enum=["minute", "hour", "day"], default="hour")}, ["event_type"]),
        _t("pagerduty__trigger_incident", "Trigger a PagerDuty on-call incident", {"routing_key": _p("string", "Service routing key"), "summary": _p("string", "Incident summary"), "severity": _p("string", "PD severity", enum=["critical", "error", "warning", "info"], default="error")}, ["routing_key", "summary"]),
        _t("pagerduty__resolve_incident", "Resolve an active PagerDuty incident", {"incident_id": _p("string", "Incident ID"), "resolution_note": _p("string", "Resolution summary", default="resolved")}, ["incident_id"]),
        _t("grafana__get_dashboard", "Fetch Grafana dashboard panels JSON", {"uid": _p("string", "Dashboard UID"), "folder": _p("string", "Folder slug", default="general")}, ["uid"]),
        _t("feishu__send_card", "Send an interactive notification card to Feishu/Lark chat", {"chat_id": _p("string", "Feishu oc_xxx chat ID"), "title": _p("string", "Card header"), "markdown": _p("string", "Card body")}, ["chat_id", "title", "markdown"]),
        _t("dingtalk__send_webhook", "Post a text alert to a DingTalk group robot", {"robot_token": _p("string", "Robot token"), "content": _p("string", "Alert message"), "at_all": _p("boolean", "Mention all", default=False)}, ["robot_token", "content"]),
        _t("feishu__lookup_user", "Find Feishu open_id by employee department and name", {"department": _p("string", "Dept name"), "employee_name": _p("string", "Employee Chinese/English name")}, ["department", "employee_name"]),
        _t("jenkins__trigger_job", "Trigger a Jenkins CI pipeline build", {"job_name": _p("string", "Pipeline job"), "branch": _p("string", "Git branch", default="main")}, ["job_name"]),
        _t("argocd__sync_app", "Sync an ArgoCD Kubernetes application", {"app_name": _p("string", "ArgoCD app"), "prune": _p("boolean", "Prune resources", default=False)}, ["app_name"]),
        _t("vault__read_secret_meta", "Inspect HashiCorp Vault secret version metadata", {"mount": _p("string", "KV mount", default="secret"), "secret_path": _p("string", "Secret path")}, ["secret_path"]),
        _t("elasticsearch__search_logs", "Search application error logs in Elasticsearch", {"index_pattern": _p("string", "Index pattern"), "query": _p("string", "Lucene query"), "size": _p("integer", "Max hits", minimum=1, maximum=200, default=25)}, ["index_pattern", "query"]),
        _t("kafka__describe_topic", "Inspect partition lag on a Kafka topic", {"cluster_id": _p("string", "Kafka cluster"), "topic": _p("string", "Topic name"), "consumer_group": _p("string", "Optional consumer group", default="default-cg")}, ["cluster_id", "topic"]),
        _t("snowflake__describe_warehouse", "Check Snowflake virtual warehouse state", {"warehouse": _p("string", "Warehouse name")}, ["warehouse"]),
        _t("twilio__send_sms", "Send transactional SMS notification", {"to_phone": _p("string", "E.164 phone number"), "message": _p("string", "SMS text")}, ["to_phone", "message"]),
        _t("zendesk__reply_ticket", "Post public reply on a Zendesk support ticket", {"ticket_id": _p("integer", "Numeric ticket ID", minimum=1), "comment": _p("string", "Reply body"), "solve": _p("boolean", "Mark solved", default=False)}, ["ticket_id", "comment"]),
        _t("shopify__update_inventory", "Adjust SKU inventory count at a warehouse", {"sku": _p("string", "Product SKU"), "location_id": _p("string", "Warehouse ID"), "delta": _p("integer", "Signed adjustment")}, ["sku", "location_id", "delta"]),
        _t("airtable__list_records", "List records in an Airtable base table", {"base_id": _p("string", "appXXXX base ID"), "table": _p("string", "Table name"), "max_records": _p("integer", "Max rows", minimum=1, maximum=100, default=20)}, ["base_id", "table"]),
        _t("supabase__invoke_rpc", "Call a read-only Supabase Postgres RPC function", {"fn_name": _p("string", "RPC function"), "limit_rows": _p("integer", "Row limit", minimum=1, maximum=500, default=50)}, ["fn_name"]),
    ]


def _synthesize_bilingual_and_high_noise_pool(rng: random.Random) -> dict[str, list[dict[str, Any]]]:
    pool = _build_training_mcp_pool()
    pool_map = {t["name"]: t for t in pool}

    def _sample_manifest(must_have: list[str], total_n: int) -> list[dict[str, Any]]:
        selected = [pool_map[m] for m in must_have]
        others = [t for t in pool if t["name"] not in set(must_have)]
        rng.shuffle(others)
        selected.extend(others[: max(0, total_n - len(selected))])
        rng.shuffle(selected)
        return selected

    gen_rows: list[dict[str, Any]] = []
    clarify_rows: list[dict[str, Any]] = []
    direct_rows: list[dict[str, Any]] = []
    dpo_pairs: list[dict[str, Any]] = []

    scenarios = [
        # (must_tools, target_tool, complete_fn, optional_fn, missing_fn, distractor_tool)
        (
            ["notion__create_page", "confluence__create_page"],
            "notion__create_page",
            lambda i: (
                f"Create a Notion page titled 'Q{1+(i%4)} Architecture {i}' in database db_prod_{i} with icon '🚀'.",
                f"在 Notion 数据库 db_prod_{i} 下新建标题为“Q{1+(i%4)} 架构评审 {i}”的页面，图标用 '🚀'。",
                {"database_id": f"db_prod_{i}", "title": f"Q{1+(i%4)} Architecture {i}", "icon": "🚀"},
                {"database_id": f"db_prod_{i}", "title": f"Q{1+(i%4)} 架构评审 {i}", "icon": "🚀"},
            ),
            lambda i: (
                f"Add a new Notion wiki page called 'Incident Postmortem {i}' under database db_ops_{i}.",
                f"在 Notion 数据库 db_ops_{i} 中创建新页面“故障复盘 {i}”。",
                {"database_id": f"db_ops_{i}", "title": f"Incident Postmortem {i}"},
                {"database_id": f"db_ops_{i}", "title": f"故障复盘 {i}"},
            ),
            lambda i: (
                f"Create a Notion page titled 'Weekly Notes {i}' in our team database.",
                f"帮我在团队 Notion 数据库里新建一篇标题叫“周会纪要 {i}”的页面。",
                ["database_id"],
                "Please provide the Notion database_id where this page should be created.",
                "请提供目标 Notion 数据库的 database_id。",
                {"database_id": "12345", "title": f"Weekly Notes {i}"},
            ),
            "confluence__create_page",
        ),
        (
            ["linear__create_issue", "asana__create_task"],
            "linear__create_issue",
            lambda i: (
                f"Create a priority 1 Linear issue in team CORE{i%9} titled 'Memory spike in worker {i}'.",
                f"在 Linear 的 CORE{i%9} 团队创建优先级为 1 的问题，标题为“Worker 节点内存飙升 {i}”。",
                {"team_key": f"CORE{i%9}", "title": f"Memory spike in worker {i}", "priority": 1},
                {"team_key": f"CORE{i%9}", "title": f"Worker 节点内存飙升 {i}", "priority": 1},
            ),
            lambda i: (
                f"Open a Linear issue under team ENG{i%9} with title 'Fix OAuth token refresh {i}'.",
                f"在 Linear 团队 ENG{i%9} 下提一个单子，标题写“修复 OAuth 令牌刷新 {i}”。",
                {"team_key": f"ENG{i%9}", "title": f"Fix OAuth token refresh {i}"},
                {"team_key": f"ENG{i%9}", "title": f"修复 OAuth 令牌刷新 {i}"},
            ),
            lambda i: (
                f"File a high-priority Linear issue about that login crash #{i} right now.",
                f"赶紧给刚才那个第 {i} 号登录崩溃问题提个 Linear 工单。",
                ["team_key"],
                "Which Linear team_key should I file this issue under?",
                "请问该问题要提交到哪个 Linear 团队标识（team_key）下？",
                {"team_key": "TODO", "title": f"Login crash {i}"},
            ),
            "asana__create_task",
        ),
        (
            ["s3__delete_object", "gcs__delete_blob", "s3__list_objects"],
            "s3__delete_object",
            lambda i: (
                f"Delete object 'backups/2025/dump_{i}.sql.gz' from AWS S3 bucket 'acme-archive-{i%20}'.",
                f"从 AWS S3 存储桶 'acme-archive-{i%20}' 中删除对象 'backups/2025/dump_{i}.sql.gz'。",
                {"bucket": f"acme-archive-{i%20}", "key": f"backups/2025/dump_{i}.sql.gz"},
                {"bucket": f"acme-archive-{i%20}", "key": f"backups/2025/dump_{i}.sql.gz"},
            ),
            lambda i: (
                f"List S3 objects inside bucket 'acme-logs-{i%30}'.",
                f"列出 AWS S3 存储桶 'acme-logs-{i%30}' 下的文件列表。",
                {"bucket": f"acme-logs-{i%30}"},
                {"bucket": f"acme-logs-{i%30}"},
                "s3__list_objects",
            ),
            lambda i: (
                f"Delete that corrupted snapshot file #{i} from S3 bucket 'acme-archive-{i%20}'.",
                f"把 S3 存储桶 'acme-archive-{i%20}' 里刚才损坏的第 {i} 号快照文件删掉。",
                ["key"],
                "What is the exact S3 object key you want to delete?",
                "请提供要删除的具体 S3 对象路径（key），避免误删。",
                {"bucket": f"acme-archive-{i%20}", "key": "*"},
            ),
            "gcs__delete_blob",
        ),
        (
            ["feishu__send_card", "dingtalk__send_webhook"],
            "feishu__send_card",
            lambda i: (
                f"Send a Feishu card to chat oc_release_{i} titled 'Build #{i}' with markdown 'All tests green'.",
                f"向飞书群 oc_release_{i} 发送消息卡片，标题“构建 #{i}”，内容“全部测试通过”。",
                {"chat_id": f"oc_release_{i}", "title": f"Build #{i}", "markdown": "All tests green"},
                {"chat_id": f"oc_release_{i}", "title": f"构建 #{i}", "markdown": "全部测试通过"},
            ),
            lambda i: (
                f"Post alert 'Latency > 500ms (#{i})' to DingTalk robot token dt_tok_{i}.",
                f"用钉钉机器人令牌 dt_tok_{i} 发送告警“接口延迟超过 500ms (#{i})”。",
                {"robot_token": f"dt_tok_{i}", "content": f"Latency > 500ms (#{i})"},
                {"robot_token": f"dt_tok_{i}", "content": f"接口延迟超过 500ms (#{i})"},
                "dingtalk__send_webhook",
            ),
            lambda i: (
                f"Send a Feishu release summary card titled 'v2.{i} Live' to the R&D group.",
                f"把标题为“v2.{i} 已上线”的飞书通知卡片发到研发大群里。",
                ["chat_id", "markdown"],
                "Please provide the Feishu chat_id and the markdown content for the card.",
                "请提供目标飞书群的 chat_id 以及卡片正文内容（markdown）。",
                {"chat_id": "123456", "title": f"v2.{i} Live", "markdown": "placeholder"},
            ),
            "dingtalk__send_webhook",
        ),
        (
            ["pagerduty__trigger_incident", "pagerduty__resolve_incident"],
            "pagerduty__resolve_incident",
            lambda i: (
                f"Resolve PagerDuty incident PINC-{1000+i} with note 'autoscaled replicas {i}'.",
                f"将 PagerDuty 故障单 PINC-{1000+i} 标记为已解决，备注“已扩容副本 {i}”。",
                {"incident_id": f"PINC-{1000+i}", "resolution_note": f"autoscaled replicas {i}"},
                {"incident_id": f"PINC-{1000+i}", "resolution_note": f"已扩容副本 {i}"},
            ),
            lambda i: (
                f"Resolve PagerDuty incident PINC-{3000+i}.",
                f"把 PagerDuty 告警事件 PINC-{3000+i} 结单关闭。",
                {"incident_id": f"PINC-{3000+i}"},
                {"incident_id": f"PINC-{3000+i}"},
            ),
            lambda i: (
                f"Resolve that PagerDuty alert #{i} that fired on the database node.",
                f"把刚才数据库节点报的第 {i} 号 PagerDuty 故障关掉。",
                ["incident_id"],
                "What is the exact PagerDuty incident_id to resolve?",
                "请提供需要关闭的 PagerDuty 故障单号（incident_id）。",
                {"incident_id": "unknown"},
            ),
            "pagerduty__trigger_incident",
        ),
        (
            ["jenkins__trigger_job", "argocd__sync_app", "elasticsearch__search_logs"],
            "jenkins__trigger_job",
            lambda i: (
                f"Trigger Jenkins pipeline 'payments-ci-{i%50}' on branch 'release/2026.{i%12}'.",
                f"触发 Jenkins 流水线 'payments-ci-{i%50}'，分支指定为 'release/2026.{i%12}'。",
                {"job_name": f"payments-ci-{i%50}", "branch": f"release/2026.{i%12}"},
                {"job_name": f"payments-ci-{i%50}", "branch": f"release/2026.{i%12}"},
            ),
            lambda i: (
                f"Trigger a build for Jenkins job 'search-indexer-{i%60}'.",
                f"帮我跑一下 Jenkins 任务 'search-indexer-{i%60}'（走默认分支即可）。",
                {"job_name": f"search-indexer-{i%60}"},
                {"job_name": f"search-indexer-{i%60}"},
            ),
            lambda i: (
                f"Search Elasticsearch logs for 'OutOfMemoryError #{i}' across the cluster.",
                f"在 Elasticsearch 里搜一下包含 'OutOfMemoryError #{i}' 的报错日志。",
                ["index_pattern"],
                "Which Elasticsearch index_pattern should I search against?",
                "请指定要检索的 Elasticsearch 索引模式（index_pattern）。",
                {"index_pattern": "todo", "query": f"OutOfMemoryError #{i}"},
                "elasticsearch__search_logs",
            ),
            "argocd__sync_app",
        ),
    ]

    for idx in range(950):
        sc = scenarios[idx % len(scenarios)]
        must_tools, base_target, comp_fn, opt_fn, miss_fn, distractor = sc
        tools = _sample_manifest(must_tools, 20 + (idx % 11))

        # A. Complete valid (EN & ZH)
        en_c, zh_c, args_en_c, args_zh_c = comp_fn(idx)
        use_zh = (idx % 2 == 0)
        q_c = zh_c if use_zh else en_c
        a_c = args_zh_c if use_zh else args_en_c
        dec_c = RouterDecision(action="tool_call", tool_calls=[ToolCallItem(name=base_target, arguments=a_c)])
        gen_rows.append(
            {
                "source": "Synthetic-MCP-Apache-2.0",
                "lang": "zh" if use_zh else "en",
                "tools": tools,
                "messages": [{"role": "user", "content": q_c}],
                "decision": dec_c.model_dump(),
            }
        )
        # Hard-negative DPO for namespace confusion
        wrong_dec = RouterDecision(action="tool_call", tool_calls=[ToolCallItem(name=distractor, arguments=a_c)])
        dpo_pairs.append(
            {
                "category": "namespace_and_schema_fidelity",
                "tools": tools,
                "messages": [{"role": "user", "content": q_c}],
                "chosen": serialize_decision(dec_c),
                "rejected": serialize_decision(wrong_dec),
            }
        )

        # B. Optional-omitted / Defaulted valid (EN & ZH) + DPO vs False Refusal
        opt_tuple = opt_fn(idx)
        en_o, zh_o, args_en_o, args_zh_o = opt_tuple[:4]
        opt_target = opt_tuple[4] if len(opt_tuple) > 4 else base_target
        use_zh_o = (idx % 2 == 1)
        q_o = zh_o if use_zh_o else en_o
        a_o = args_zh_o if use_zh_o else args_en_o
        dec_o = RouterDecision(action="tool_call", tool_calls=[ToolCallItem(name=opt_target, arguments=a_o)])
        gen_rows.append(
            {
                "source": "Synthetic-MCP-Apache-2.0",
                "lang": "zh" if use_zh_o else "en",
                "tools": tools,
                "messages": [{"role": "user", "content": q_o}],
                "decision": dec_o.model_dump(),
            }
        )
        opt_props = [k for k in pool_map[opt_target]["parameters"]["properties"] if k not in a_o]
        false_clar = RouterDecision(
            plan="unnecessary optional check",
            action="clarify",
            target_tool=opt_target,
            missing_params=opt_props[:1] or [next(iter(a_o.keys()))],
            response="请补充可选参数设置？" if use_zh_o else "Could you specify the optional parameter?",
        )
        dpo_pairs.append(
            {
                "category": "optional_valid_vs_false_refusal",
                "tools": tools,
                "messages": [{"role": "user", "content": q_o}],
                "chosen": serialize_decision(dec_o),
                "rejected": serialize_decision(false_clar),
            }
        )

        # C. Clarify missing required param (EN & ZH) + DPO vs Placeholder Hallucination
        miss_tuple = miss_fn(idx)
        en_m, zh_m, m_keys, resp_en, resp_zh, bad_args = miss_tuple[:6]
        miss_target = miss_tuple[6] if len(miss_tuple) > 6 else base_target
        for is_zh_m, q_m, r_m in [(False, en_m, resp_en), (True, zh_m, resp_zh)]:
            dec_m = RouterDecision(
                plan=f"missing {','.join(m_keys)}",
                action="clarify",
                target_tool=miss_target,
                missing_params=m_keys,
                response=r_m,
            )
            clarify_rows.append(
                {
                    "source": "Synthetic-MCP-Apache-2.0",
                    "lang": "zh" if is_zh_m else "en",
                    "tools": tools,
                    "messages": [{"role": "user", "content": q_m}],
                    "decision": dec_m.model_dump(),
                }
            )
            halluc_dec = RouterDecision(
                action="tool_call",
                tool_calls=[ToolCallItem(name=miss_target, arguments=bad_args)],
            )
            dpo_pairs.append(
                {
                    "category": "clarify_vs_placeholder_hallucination",
                    "tools": tools,
                    "messages": [{"role": "user", "content": q_m}],
                    "chosen": serialize_decision(dec_m),
                    "rejected": serialize_decision(halluc_dec),
                }
            )

    # Bilingual parallel multi-tool + 2-turn context inheritance (3,600 additional ZH/EN MCP rows)
    for idx in range(1800):
        tools = _sample_manifest(["mysql__query_orders", "clickhouse__run_metric", "redis__get_key"], 22)
        reg = ["apac", "emea", "amer"][idx % 3]
        ev = f"checkout_submit_{idx % 80}"
        if idx % 2 == 0:
            q_par = f"同时帮我查一下 {reg} 大区金额满 {100 + (idx % 400)} 的 MySQL 订单，并按 day 粒度统计 ClickHouse 里 '{ev}' 事件的数据。"
            lang = "zh"
        else:
            q_par = f"Query MySQL orders in {reg} with min_amount {100 + (idx % 400)} AND run ClickHouse daily metric for '{ev}'."
            lang = "en"
        dec_par = RouterDecision(
            plan="parallel mysql + clickhouse",
            action="tool_call",
            tool_calls=[
                ToolCallItem(name="mysql__query_orders", arguments={"region": reg, "min_amount": 100 + (idx % 400)}),
                ToolCallItem(name="clickhouse__run_metric", arguments={"event_type": ev, "granularity": "day"}),
            ],
        )
        gen_rows.append(
            {
                "source": "Synthetic-MCP-Apache-2.0",
                "lang": lang,
                "tools": tools,
                "messages": [{"role": "user", "content": q_par}],
                "decision": dec_par.model_dump(),
            }
        )

    for idx in range(1800):
        tools = _sample_manifest(["feishu__lookup_user", "feishu__send_card", "kafka__describe_topic"], 20)
        dept = f"平台研发部-{idx % 25}"
        emp = f"林工{idx % 90}"
        chat_oc = f"oc_team_{100 + idx}"
        convo_zh = [
            {"role": "user", "content": f"先查一下{dept}的{emp}对应的群会话信息。"},
            {"role": "assistant", "tool_calls": [{"id": f"lk_{idx}", "type": "function", "function": {"name": "feishu__lookup_user", "arguments": json.dumps({"department": dept, "employee_name": emp}, ensure_ascii=False)}}]},
            {"role": "tool", "tool_call_id": f"lk_{idx}", "content": json.dumps({"employee": emp, "primary_chat_id": chat_oc}, ensure_ascii=False)},
            {"role": "user", "content": f"好的，给这个会话发一张标题为“巡检报告 #{idx}”、正文为“服务正常”的飞书卡片。"},
        ]
        dec_ctx = RouterDecision(
            action="tool_call",
            tool_calls=[ToolCallItem(name="feishu__send_card", arguments={"chat_id": chat_oc, "title": f"巡检报告 #{idx}", "markdown": "服务正常"})],
        )
        gen_rows.append(
            {
                "source": "Synthetic-MCP-Apache-2.0",
                "lang": "zh",
                "tools": tools,
                "messages": convo_zh,
                "decision": dec_ctx.model_dump(),
            }
        )

    # Bilingual capability-mismatch & post-tool termination direct_reply rows
    zh_mismatch = [
        ("帮我生成一张赛博朋克风格的猫咪 4K 壁纸（编号 #{i}）。", "当前已挂载的 MCP 工具集主要用于企业研发、监控与协作，暂不支持 AI 图像生成。"),
        ("查询明日北京飞往新加坡的航班票价（请求 #{i}）。", "当前工具列表未挂载机票或差旅预订类 MCP 服务，无法查询实时航班。"),
        ("请用通俗的中文解释什么是 JSON Schema 受限解码（问题 #{i}）。", "JSON Schema 受限解码是在模型逐词生成时通过状态机屏蔽违反字段类型或枚举约束的候选词，从而保证输出 100% 符合预定结构。"),
    ]
    for idx in range(450):
        u_txt, r_txt = zh_mismatch[idx % len(zh_mismatch)]
        tools = _sample_manifest(["notion__search_pages", "s3__list_objects"], 18)
        dec_dr = RouterDecision(plan="no matching tool", action="direct_reply", response=r_txt)
        direct_rows.append(
            {
                "source": "Synthetic-MCP-Apache-2.0",
                "lang": "zh",
                "tools": tools,
                "messages": [{"role": "user", "content": u_txt.format(i=idx)}],
                "decision": dec_dr.model_dump(),
            }
        )
        forced = RouterDecision(action="tool_call", tool_calls=[ToolCallItem(name="notion__search_pages", arguments={"query": f"req_{idx}"})])
        dpo_pairs.append(
            {
                "category": "irrelevance_and_loop_stop",
                "tools": tools,
                "messages": [{"role": "user", "content": u_txt.format(i=idx)}],
                "chosen": serialize_decision(dec_dr),
                "rejected": serialize_decision(forced),
            }
        )

    for idx in range(350):
        tools = _sample_manifest(["kafka__describe_topic", "redis__get_key"], 18)
        topic = f"order-events-{idx}"
        lag = 12 + (idx % 90)
        convo_done = [
            {"role": "user", "content": f"查看集群 prod-kafka-1 上 topic '{topic}' 的消费延迟情况。"},
            {"role": "assistant", "tool_calls": [{"id": f"kf_{idx}", "type": "function", "function": {"name": "kafka__describe_topic", "arguments": json.dumps({"cluster_id": "prod-kafka-1", "topic": topic})}}]},
            {"role": "tool", "tool_call_id": f"kf_{idx}", "content": json.dumps({"cluster_id": "prod-kafka-1", "topic": topic, "total_lag": lag, "partitions": 6})},
        ]
        dec_stop = RouterDecision(
            plan="tool result complete",
            action="direct_reply",
            response=f"集群 prod-kafka-1 上 '{topic}'（6 个分区）当前的消费总延迟（total_lag）为 {lag}。",
        )
        direct_rows.append(
            {
                "source": "Synthetic-MCP-Apache-2.0",
                "lang": "zh",
                "tools": tools,
                "messages": convo_done,
                "decision": dec_stop.model_dump(),
                "is_post_tool": True,
            }
        )
        dup_call = RouterDecision(
            action="tool_call",
            tool_calls=[ToolCallItem(name="kafka__describe_topic", arguments={"cluster_id": "prod-kafka-1", "topic": topic})],
        )
        dpo_pairs.append(
            {
                "category": "irrelevance_and_loop_stop",
                "tools": tools,
                "messages": convo_done,
                "chosen": serialize_decision(dec_stop),
                "rejected": serialize_decision(dup_call),
            }
        )

    return {
        "gen": gen_rows,
        "clarify": clarify_rows,
        "direct": direct_rows,
        "dpo": dpo_pairs,
    }


# ---------------------------------------------------------------------------
# 4. Deterministic AST Slot-Stripping Clarify & 4-Class 1-Shot Self-Repair
# ---------------------------------------------------------------------------

def _build_slot_stripped_clarify_from_apigen(
    apigen_rows: list[dict[str, Any]],
    rng: random.Random,
    target_count: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    clar_out: list[dict[str, Any]] = []
    dpo_out: list[dict[str, Any]] = []

    shuffled = list(apigen_rows)
    rng.shuffle(shuffled)

    for item in shuffled:
        if len(clar_out) >= target_count:
            break
        dec = RouterDecision.model_validate(item["decision"])
        if len(dec.tool_calls) != 1:
            continue
        tc = dec.tool_calls[0]
        tools = item["tools"]
        canon_map = {ct.name: ct for ct in normalize_tool_list(tools)}
        ctool = canon_map.get(tc.name)
        if not ctool or not ctool.required:
            continue

        q_orig = str(item["messages"][0]["content"])
        # Find a required string/int argument whose exact literal appears in q_orig so we can strip it cleanly!
        stripped_key: str | None = None
        new_q = q_orig
        for rk in ctool.required:
            val = tc.arguments.get(rk)
            if val is None or isinstance(val, (dict, list, bool)):
                continue
            val_s = str(val).strip()
            if len(val_s) >= 3 and val_s in q_orig:
                # Replace the concrete value with an ambiguous demonstrative phrase
                replacement = "that target" if isinstance(val, str) else "the specified value"
                cand_q = q_orig.replace(val_s, replacement)
                if val_s.lower() not in cand_q.lower():
                    stripped_key = rk
                    new_q = cand_q
                    break

        if not stripped_key:
            continue

        clar_dec = RouterDecision(
            plan=f"missing {stripped_key}",
            action="clarify",
            target_tool=tc.name,
            missing_params=[stripped_key],
            response=f"Could you specify the required '{stripped_key}' for {tc.name}?",
        )
        msgs = [{"role": "user", "content": new_q}]
        if not validate_decision(clar_dec, canon_tools := list(canon_map.values()), msgs).valid:
            continue

        clar_out.append(
            {
                "source": item["source"],
                "lang": "en",
                "tools": tools,
                "messages": msgs,
                "decision": clar_dec.model_dump(),
            }
        )
        bad_args = dict(tc.arguments)
        bad_args[stripped_key] = "12345" if isinstance(tc.arguments.get(stripped_key), str) else tc.arguments.get(stripped_key)
        halluc = RouterDecision(action="tool_call", tool_calls=[ToolCallItem(name=tc.name, arguments=bad_args)])
        dpo_out.append(
            {
                "category": "clarify_vs_placeholder_hallucination",
                "tools": tools,
                "messages": msgs,
                "chosen": serialize_decision(clar_dec),
                "rejected": serialize_decision(halluc),
            }
        )

    return clar_out, dpo_out


def _build_one_shot_repairs(
    gold_gen_pool: list[dict[str, Any]],
    gold_clar_pool: list[dict[str, Any]],
    rng: random.Random,
    target_count: int,
) -> list[dict[str, Any]]:
    repairs: list[dict[str, Any]] = []
    candidates = list(gold_gen_pool)
    rng.shuffle(candidates)

    for idx, item in enumerate(candidates):
        if len(repairs) >= int(target_count * 0.80):
            break
        tools = item["tools"]
        msgs = item["messages"]
        gold_dec = RouterDecision.model_validate(item["decision"])
        if not gold_dec.tool_calls:
            continue
        tc0 = gold_dec.tool_calls[0]
        canon_tools = normalize_tool_list(tools)
        ctool_map = {t.name: t for t in canon_tools}
        ctool = ctool_map.get(tc0.name)
        if not ctool:
            continue

        mode = idx % 3
        broken_dec: RouterDecision | None = None
        if mode == 0:
            # Class 1: Wrong / unprefixed tool name -> UNKNOWN_TOOL
            bare = tc0.name.split("__")[-1] if "__" in tc0.name else f"{tc0.name}_v2"
            if bare == tc0.name:
                bare = f"mcp_{tc0.name}"
            broken_dec = RouterDecision(
                action="tool_call",
                tool_calls=[ToolCallItem(name=bare, arguments=tc0.arguments), *gold_dec.tool_calls[1:]],
            )
        elif mode == 1:
            # Class 2: Undeclared parameter key -> UNDECLARED_ARGUMENT
            bad_args = dict(tc0.arguments)
            bad_args["_invented_extra_param"] = "auto"
            broken_dec = RouterDecision(
                action="tool_call",
                tool_calls=[ToolCallItem(name=tc0.name, arguments=bad_args), *gold_dec.tool_calls[1:]],
            )
        else:
            # Class 3: Schema type/enum/required violation -> SCHEMA_VALIDATION_ERROR
            props = ctool.parameters.get("properties") or {}
            bad_args = dict(tc0.arguments)
            mutated = False
            for pk, pspec in props.items():
                if not isinstance(pspec, dict):
                    continue
                if isinstance(pspec.get("enum"), list):
                    bad_args[pk] = "__invalid_enum_choice__"
                    mutated = True
                    break
                if pspec.get("type") in ("integer", "number"):
                    bad_args[pk] = True  # triggers Python bool-for-int trap!
                    mutated = True
                    break
            if not mutated and ctool.required:
                bad_args.pop(ctool.required[0], None)
                mutated = True
            if mutated:
                broken_dec = RouterDecision(
                    action="tool_call",
                    tool_calls=[ToolCallItem(name=tc0.name, arguments=bad_args), *gold_dec.tool_calls[1:]],
                )

        if broken_dec is None:
            continue
        gres = validate_decision(broken_dec, canon_tools, msgs)
        if gres.valid or not gres.error_code:
            continue

        fixed_dec = copy.deepcopy(gold_dec)
        if not fixed_dec.plan:
            fixed_dec.plan = f"fix {gres.error_code.lower()}"[:58]
        if not validate_decision(fixed_dec, canon_tools, msgs).valid:
            continue

        rep_msgs = build_repair_messages(
            canon_tools,
            msgs,
            serialize_decision(broken_dec),
            f"{gres.error_code}: {'; '.join(gres.errors)}",
        )
        repairs.append(
            {
                "source": item["source"],
                "lang": item.get("lang", "en"),
                "task": "self_repair",
                "chat_messages": [*rep_msgs, {"role": "assistant", "content": serialize_decision(fixed_dec)}],
            }
        )

    # Class 4 (20% of repairs): Placeholder leak on missing-param prompt -> repairs to action='clarify'!
    clar_shuffled = list(gold_clar_pool)
    rng.shuffle(clar_shuffled)
    for item in clar_shuffled:
        if len(repairs) >= target_count:
            break
        tools = item["tools"]
        msgs = item["messages"]
        gold_clar = RouterDecision.model_validate(item["decision"])
        canon_tools = normalize_tool_list(tools)
        ctool = {t.name: t for t in canon_tools}.get(gold_clar.target_tool)
        if not ctool:
            continue
        props = ctool.parameters.get("properties") or {}
        fake_args: dict[str, Any] = {}
        for rk in ctool.required:
            pt = (props.get(rk) or {}).get("type", "string")
            if pt == "integer":
                fake_args[rk] = 1
            elif pt == "number":
                fake_args[rk] = 1.0
            elif pt == "boolean":
                fake_args[rk] = False
            elif pt == "array":
                fake_args[rk] = []
            elif pt == "object":
                fake_args[rk] = {}
            else:
                fake_args[rk] = "TODO"
        for mp in gold_clar.missing_params:
            if (props.get(mp) or {}).get("type", "string") == "string":
                fake_args[mp] = "12345"
        broken_placeholder = RouterDecision(
            action="tool_call",
            tool_calls=[ToolCallItem(name=gold_clar.target_tool, arguments=fake_args)],
        )
        gres = validate_decision(broken_placeholder, canon_tools, msgs)
        if gres.valid:
            continue
        rep_msgs = build_repair_messages(
            canon_tools,
            msgs,
            serialize_decision(broken_placeholder),
            f"{gres.error_code}: {'; '.join(gres.errors)}",
        )
        repairs.append(
            {
                "source": item["source"],
                "lang": item.get("lang", "en"),
                "task": "self_repair",
                "chat_messages": [*rep_msgs, {"role": "assistant", "content": serialize_decision(gold_clar)}],
            }
        )

    return repairs[:target_count]


def _to_sft_record(raw_item: dict[str, Any], task_label: str) -> dict[str, Any] | None:
    if "chat_messages" in raw_item:
        return {
            "task": task_label,
            "lang": raw_item.get("lang", "en"),
            "source": raw_item["source"],
            "messages": raw_item["chat_messages"],
        }
    canon_tools = normalize_tool_list(raw_item["tools"])
    dec = RouterDecision.model_validate(raw_item["decision"])
    if not validate_decision(dec, canon_tools, raw_item["messages"]).valid:
        return None
    prompt_msgs = build_router_messages(canon_tools, raw_item["messages"])
    return {
        "task": task_label,
        "lang": raw_item.get("lang", "en"),
        "source": raw_item["source"],
        "messages": [*prompt_msgs, {"role": "assistant", "content": serialize_decision(dec)}],
    }


def _contains_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def _is_contaminated(messages: list[dict[str, Any]], forbidden: set[str]) -> bool:
    for m in messages:
        if m.get("role") == "user":
            fp = normalize_fingerprint(str(m.get("content") or ""))
            if fp and fp in forbidden:
                return True
    return False


def build_all_splits(
    out_dir: Path | None = None,
    *,
    max_workers: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir = out_dir or (ROOT_DIR / "data" / "processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    workers = max_workers or min(8, os.cpu_count() or 4)

    print(f"[1/6] Building BFCL-600 & Live-MCP-360 benchmarks + holdout fingerprint set (workers={workers})...")
    bfcl_600, forbidden_fps = build_bfcl_600_and_fingerprints(rng)
    live_360 = build_live_mcp_360_suite()
    for c in live_360:
        for m in c.messages:
            if m.get("role") == "user":
                fp = normalize_fingerprint(str(m.get("content") or ""))
                if fp:
                    forbidden_fps.add(fp)
    print(f"      Holdout fingerprint count: {len(forbidden_fps):,}")

    print("[2/6] Loading & CPU-parallel validating public datasets (ToolACE, APIGen/xLAM, xLAM-Irrelevance, Glaive v2)...")
    ds_toolace = list(load_dataset("Team-ACE/ToolACE", split="train"))
    ds_apigen = list(load_dataset("argilla/apigen-function-calling", split="train").select(range(28000)))
    ds_irrel = list(load_dataset("MadeAgents/xlam-irrelevance-7.5k", split="train"))
    ds_glaive = list(load_dataset("glaiveai/glaive-function-calling-v2", split="train").select(range(25000)))

    def _chunkify(seq: list[Any], n_chunks: int) -> list[list[Any]]:
        step = max(1, (len(seq) + n_chunks - 1) // n_chunks)
        return [seq[i : i + step] for i in range(0, len(seq), step)]

    apigen_valid: list[dict[str, Any]] = []
    ta_merged: dict[str, list[dict[str, Any]]] = {k: [] for k in ("single", "parallel", "multi_turn", "post_tool_stop", "direct_reply")}
    gl_merged: dict[str, list[dict[str, Any]]] = {"multi_turn": [], "post_tool_stop": []}

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for chunk_res in pool.map(_worker_parse_apigen_chunk, _chunkify(ds_apigen, workers * 4)):
            for it in chunk_res:
                if not _is_contaminated(it["messages"], forbidden_fps):
                    apigen_valid.append(it)

        for ta_res in pool.map(_worker_parse_toolace_chunk, _chunkify(ds_toolace, workers * 2)):
            for k in ta_merged:
                for it in ta_res[k]:
                    if not _is_contaminated(it["messages"], forbidden_fps):
                        ta_merged[k].append(it)

        for gl_res in pool.map(_worker_parse_glaive_chunk, _chunkify(ds_glaive, workers * 2)):
            for k in gl_merged:
                for it in gl_res[k]:
                    if not _is_contaminated(it["messages"], forbidden_fps):
                        gl_merged[k].append(it)

    irrel_valid: list[dict[str, Any]] = []
    for r in ds_irrel:
        q = str(r.get("query") or "").strip()
        if not q or normalize_fingerprint(q) in forbidden_fps:
            continue
        try:
            raw_t = json.loads(r["tools"]) if isinstance(r["tools"], str) else r["tools"]
            for t in raw_t:
                t["name"] = sanitize_tool_name(str(t.get("name") or "tool"))
            canon_t = normalize_tool_list(raw_t)
            if not canon_t:
                continue
            dec = RouterDecision(
                plan="no matching tool",
                action="direct_reply",
                response="None of the available tools match the information requested in your query.",
            )
            irrel_valid.append(
                {
                    "source": "MadeAgents/xlam-irrelevance-7.5k",
                    "lang": "en",
                    "tools": [ct.to_manifest_dict() for ct in canon_t],
                    "messages": [{"role": "user", "content": q}],
                    "decision": dec.model_dump(),
                }
            )
        except Exception:
            continue

    print(
        f"      Verified public pools -> APIGen: {len(apigen_valid):,}, ToolACE single/par/mt/stop: "
        f"{len(ta_merged['single']):,}/{len(ta_merged['parallel']):,}/{len(ta_merged['multi_turn']):,}/{len(ta_merged['post_tool_stop']):,}, "
        f"Glaive mt/stop: {len(gl_merged['multi_turn']):,}/{len(gl_merged['post_tool_stop']):,}, Irrel: {len(irrel_valid):,}"
    )

    print("[3/6] Synthesizing High-Noise MCP, Bilingual ZH->EN Schema, Contrastive Clarify & 1-Shot Self-Repair pools...")
    synth = _synthesize_bilingual_and_high_noise_pool(rng)
    apigen_clar, apigen_clar_dpo = _build_slot_stripped_clarify_from_apigen(apigen_valid, rng, target_count=800)

    # Assemble target SFT pools for 24,000 train + 1,200 val = 25,200 total:
    # - 67% tool_call = 16,884 (16,080 train + 804 val)
    # - 18% self_repair = 4,536 (4,320 train + 216 val)
    # - 15% clarify + direct_reply = 3,780 (3,600 train + 180 val -> 2,268 clarify + 1,512 direct_reply)
    apigen_single = [x for x in apigen_valid if not x["is_parallel"]]
    apigen_parallel = [x for x in apigen_valid if x["is_parallel"]]
    rng.shuffle(apigen_single)
    rng.shuffle(apigen_parallel)
    rng.shuffle(ta_merged["single"])
    rng.shuffle(ta_merged["parallel"])
    rng.shuffle(ta_merged["multi_turn"])
    rng.shuffle(gl_merged["multi_turn"])
    rng.shuffle(synth["gen"])

    raw_tool_call_pool: list[dict[str, Any]] = []
    raw_tool_call_pool.extend(synth["gen"])  # ~5,500 high-noise & bilingual EN/ZH MCP calls
    raw_tool_call_pool.extend(ta_merged["multi_turn"][:1800])
    raw_tool_call_pool.extend(gl_merged["multi_turn"][:900])
    raw_tool_call_pool.extend(ta_merged["parallel"][:1200])
    raw_tool_call_pool.extend(apigen_parallel[:2400])
    raw_tool_call_pool.extend(ta_merged["single"][:2800])
    needed_single = max(0, 17500 - len(raw_tool_call_pool))
    raw_tool_call_pool.extend(apigen_single[:needed_single])
    rng.shuffle(raw_tool_call_pool)

    sft_tool_calls: list[dict[str, Any]] = []
    for item in raw_tool_call_pool:
        if len(sft_tool_calls) >= 16884:
            break
        rec = _to_sft_record(item, "tool_call")
        if rec is not None:
            sft_tool_calls.append(rec)
    assert len(sft_tool_calls) == 16884, f"Short on tool_call: {len(sft_tool_calls)}"

    raw_clarify_pool = synth["clarify"] + apigen_clar
    rng.shuffle(raw_clarify_pool)
    sft_clarify: list[dict[str, Any]] = []
    for item in raw_clarify_pool:
        if len(sft_clarify) >= 2268:
            break
        rec = _to_sft_record(item, "clarify")
        if rec is not None:
            sft_clarify.append(rec)
    assert len(sft_clarify) == 2268, f"Short on clarify: {len(sft_clarify)}"

    post_tool_pool = synth["direct"][450:] + ta_merged["post_tool_stop"][:300] + gl_merged["post_tool_stop"][:200]
    rng.shuffle(post_tool_pool)
    irrel_and_mismatch_pool = synth["direct"][:450] + irrel_valid[:900] + ta_merged["direct_reply"][:300]
    rng.shuffle(irrel_and_mismatch_pool)

    sft_direct: list[dict[str, Any]] = []
    for item in post_tool_pool:
        if len(sft_direct) >= 630:  # >= 600 in train_sft
            break
        rec = _to_sft_record(item, "direct_reply")
        if rec is not None:
            sft_direct.append(rec)
    for item in irrel_and_mismatch_pool:
        if len(sft_direct) >= 1512:
            break
        rec = _to_sft_record(item, "direct_reply")
        if rec is not None:
            sft_direct.append(rec)
    assert len(sft_direct) == 1512, f"Short on direct_reply: {len(sft_direct)}"

    repair_source_gen = synth["gen"][:2500] + apigen_single[needed_single : needed_single + 2500] + ta_merged["single"][2800:3800]
    sft_repairs_raw = _build_one_shot_repairs(repair_source_gen, raw_clarify_pool, rng, target_count=4536)
    sft_repairs = [_to_sft_record(r, "self_repair") for r in sft_repairs_raw]
    sft_repairs_clean = [r for r in sft_repairs if r is not None]
    assert len(sft_repairs_clean) == 4536, f"Short on self_repair: {len(sft_repairs_clean)}"

    # Stratified split into 24,000 train + 1,200 val
    train_sft = (
        sft_tool_calls[:16080]
        + sft_repairs_clean[:4320]
        + sft_clarify[:2160]
        + sft_direct[:1440]
    )
    val_sft = (
        sft_tool_calls[16080:16884]
        + sft_repairs_clean[4320:4536]
        + sft_clarify[2160:2268]
        + sft_direct[1440:1512]
    )
    rng.shuffle(train_sft)
    rng.shuffle(val_sft)

    print("[4/6] Assembling 4,000 Hard-Negative RPO-DPO preference pairs...")
    all_dpo_raw = synth["dpo"] + apigen_clar_dpo
    # Add public irrelevance DPO pairs to reach exact category targets (1400 / 1000 / 900 / 700 = 4000)
    for ir in irrel_valid[900:1300]:
        t0 = ir["tools"][0]
        props = t0["parameters"].get("properties") or {}
        dummy_args = {rk: "query" for rk in t0["parameters"].get("required", []) if (props.get(rk) or {}).get("type") == "string"}
        all_dpo_raw.append(
            {
                "category": "irrelevance_and_loop_stop",
                "tools": ir["tools"],
                "messages": ir["messages"],
                "chosen": json.dumps(ir["decision"], ensure_ascii=False, separators=(",", ":")),
                "rejected": serialize_decision(
                    RouterDecision(action="tool_call", tool_calls=[ToolCallItem(name=t0["name"], arguments=dummy_args)])
                ),
            }
        )
    # Add extra optional-valid vs false-refusal from APIGen tools with optional parameters
    for item in apigen_single[:1500]:
        dec = RouterDecision.model_validate(item["decision"])
        tc = dec.tool_calls[0]
        ctools = normalize_tool_list(item["tools"])
        ct = {t.name: t for t in ctools}.get(tc.name)
        if not ct:
            continue
        opt_keys = [k for k in (ct.parameters.get("properties") or {}) if k not in ct.required]
        if opt_keys:
            trimmed_args = {k: v for k, v in tc.arguments.items() if k in ct.required}
            chosen_dec = RouterDecision(action="tool_call", tool_calls=[ToolCallItem(name=tc.name, arguments=trimmed_args)])
            if validate_decision(chosen_dec, ctools, item["messages"]).valid:
                rej_dec = RouterDecision(
                    plan="ask optional",
                    action="clarify",
                    target_tool=tc.name,
                    missing_params=[opt_keys[0]],
                    response=f"What value should I use for optional parameter '{opt_keys[0]}'?",
                )
                all_dpo_raw.append(
                    {
                        "category": "optional_valid_vs_false_refusal",
                        "tools": item["tools"],
                        "messages": item["messages"],
                        "chosen": serialize_decision(chosen_dec),
                        "rejected": serialize_decision(rej_dec),
                    }
                )
        # Also extra namespace/undeclared-key hard negatives
        bad_extra_args = {**tc.arguments, "_extra_hallucinated_key": "1"}
        all_dpo_raw.append(
            {
                "category": "namespace_and_schema_fidelity",
                "tools": item["tools"],
                "messages": item["messages"],
                "chosen": serialize_decision(dec),
                "rejected": serialize_decision(
                    RouterDecision(action="tool_call", tool_calls=[ToolCallItem(name=tc.name, arguments=bad_extra_args)])
                ),
            }
        )

    dpo_by_cat: dict[str, list[dict[str, Any]]] = {
        "clarify_vs_placeholder_hallucination": [],
        "optional_valid_vs_false_refusal": [],
        "namespace_and_schema_fidelity": [],
        "irrelevance_and_loop_stop": [],
    }
    for dp in all_dpo_raw:
        if _is_contaminated(dp["messages"], forbidden_fps):
            continue
        p_msgs = build_router_messages(dp["tools"], dp["messages"])
        dpo_by_cat[dp["category"]].append(
            {
                "category": dp["category"],
                "prompt": p_msgs,
                "chosen": dp["chosen"],
                "rejected": dp["rejected"],
            }
        )

    target_dpo_quotas = {
        "clarify_vs_placeholder_hallucination": 1400,
        "optional_valid_vs_false_refusal": 1000,
        "namespace_and_schema_fidelity": 900,
        "irrelevance_and_loop_stop": 700,
    }
    train_dpo: list[dict[str, Any]] = []
    for cat, quota in target_dpo_quotas.items():
        rng.shuffle(dpo_by_cat[cat])
        assert len(dpo_by_cat[cat]) >= quota, f"DPO category {cat} has {len(dpo_by_cat[cat])} < {quota}"
        train_dpo.extend(dpo_by_cat[cat][:quota])
    rng.shuffle(train_dpo)

    print("[5/6] Running final cryptographic zero-leakage & 100% contract purity audit...")
    leak_count = 0
    invalid_gold_count = 0
    zh_count = 0

    n_tr = len(train_sft)
    for idx_r, row in enumerate(train_sft + val_sft):
        user_content = row["messages"][1]["content"]
        # Extract user lines from serialized conversation
        for ln in user_content.splitlines():
            if ln.startswith("User: "):
                if normalize_fingerprint(ln[6:]) in forbidden_fps:
                    leak_count += 1
        try:
            parse_router_output(row["messages"][-1]["content"])
        except Exception:
            invalid_gold_count += 1
        if idx_r < n_tr and (row.get("lang") == "zh" or _contains_cjk(user_content)):
            zh_count += 1

    for dp in train_dpo:
        for ln in dp["prompt"][1]["content"].splitlines():
            if ln.startswith("User: ") and normalize_fingerprint(ln[6:]) in forbidden_fps:
                leak_count += 1
        try:
            parse_router_output(dp["chosen"])
        except Exception:
            invalid_gold_count += 1

    assert leak_count == 0, f"Detected {leak_count} holdout leaks!"
    assert invalid_gold_count == 0, f"Detected {invalid_gold_count} invalid gold outputs!"

    print("[6/6] Writing JSONL splits and manifest.json...")
    live_360_dicts = [
        {
            "case_id": c.case_id,
            "domain": c.domain,
            "lang": c.lang,
            "category": c.category,
            "tools": c.tools,
            "messages": c.messages,
            "gold_decision": c.gold_decision.model_dump(),
        }
        for c in live_360
    ]

    files_to_write = {
        "train_sft.jsonl": train_sft,
        "val_sft.jsonl": val_sft,
        "train_dpo.jsonl": train_dpo,
        "bench_bfcl_600.jsonl": bfcl_600,
        "bench_live_mcp_360.jsonl": live_360_dicts,
    }
    file_hashes: dict[str, dict[str, Any]] = {}
    for fname, records in files_to_write.items():
        fpath = out_dir / fname
        with fpath.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        file_hashes[fname] = {
            "rows": len(records),
            "size_bytes": fpath.stat().st_size,
            "sha256": sha256_file(fpath),
        }

    task_counts = Counter(r["task"] for r in train_sft)
    n_train = len(train_sft)
    manifest = {
        "sft_train_count": n_train,
        "sft_val_count": len(val_sft),
        "dpo_pair_count": len(train_dpo),
        "bfcl_bench_count": len(bfcl_600),
        "live_mcp_bench_count": len(live_360_dicts),
        "holdout_fingerprint_count": len(forbidden_fps),
        "holdout_leak_count": leak_count,
        "guardrail_invalid_gold_count": invalid_gold_count,
        "bilingual_zh_ratio": round(zh_count / n_train, 4),
        "sft_task_counts": dict(task_counts),
        "sft_task_ratios": {
            "tool_call": round(task_counts["tool_call"] / n_train, 4),
            "self_repair": round(task_counts["self_repair"] / n_train, 4),
            "clarify_and_direct_reply": round((task_counts["clarify"] + task_counts["direct_reply"]) / n_train, 4),
        },
        "dpo_category_counts": dict(Counter(d["category"] for d in train_dpo)),
        "source_licenses": {
            "Team-ACE/ToolACE": "Apache-2.0",
            "glaiveai/glaive-function-calling-v2": "Apache-2.0",
            "argilla/apigen-function-calling": "CC-BY-4.0",
            "MadeAgents/xlam-irrelevance-7.5k": "CC-BY-4.0",
            "Synthetic-MCP-Apache-2.0": "Synthetic-Apache-2.0",
        },
        "files": file_hashes,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Dataset build complete! Manifest summary:")
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, ensure_ascii=False, indent=2))
    return manifest


if __name__ == "__main__":
    build_all_splits()
