from __future__ import annotations

import json
import os
from pathlib import Path
import pytest

MANIFEST_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "manifest.json"


def _require_or_skip_manifest() -> Path:
    if not MANIFEST_PATH.exists():
        if os.environ.get("SWIFTMCP_REQUIRE_DATASET") == "1":
            raise AssertionError(f"Missing {MANIFEST_PATH} — run scripts/build_dataset.py first")
        pytest.skip(f"Processed dataset not present at {MANIFEST_PATH} (gitignored in fresh clone)")
    return MANIFEST_PATH


@pytest.fixture(scope="module")
def manifest() -> dict:
    p = _require_or_skip_manifest()
    return json.loads(p.read_text(encoding="utf-8"))


def test_dataset_manifest_zero_leakage_and_contract_purity(manifest):
    assert manifest["holdout_leak_count"] == 0
    assert manifest["guardrail_invalid_gold_count"] == 0
    assert manifest["sft_train_count"] == 24000
    assert manifest["sft_val_count"] == 1200
    assert manifest["dpo_pair_count"] == 4000
    assert manifest["bfcl_bench_count"] == 600
    assert manifest["live_mcp_bench_count"] == 360

    r = manifest["sft_task_ratios"]
    assert 0.65 <= r["tool_call"] <= 0.69
    assert 0.17 <= r["self_repair"] <= 0.19
    assert 0.14 <= r["clarify_and_direct_reply"] <= 0.16
    assert manifest["bilingual_zh_ratio"] >= 0.24
    assert set(manifest["source_licenses"].values()) <= {"Apache-2.0", "CC-BY-4.0", "Synthetic-Apache-2.0"}


def test_sampled_processed_jsonl_rows_parse_and_validate():
    from swiftmcp.schema import parse_router_output

    base = _require_or_skip_manifest().parent
    for fname in ("train_sft.jsonl", "val_sft.jsonl"):
        p = base / fname
        assert p.exists()
        with p.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx >= 100:
                    break
                row = json.loads(line)
                msgs = row["messages"]
                assert msgs[0]["role"] == "system"
                assert msgs[-1]["role"] == "assistant"
                dec = parse_router_output(msgs[-1]["content"])
                assert dec.action in ("tool_call", "clarify", "direct_reply")
