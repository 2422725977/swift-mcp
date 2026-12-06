"""Integrity tests for tri-size Pareto, Two-Track benchmark, and 6-GGUF SHA-256 reports."""

from __future__ import annotations

import json
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "outputs"


def test_pareto_benchmark_and_checksum_reports() -> None:
    pareto = json.loads((OUT_DIR / "pareto_selection_report.json").read_text(encoding="utf-8"))
    bench = json.loads((OUT_DIR / "benchmark_report.json").read_text(encoding="utf-8"))
    checksums = json.loads((OUT_DIR / "checksums.json").read_text(encoding="utf-8"))

    for sz in ("1.7b", "4b", "8b"):
        assert sz in pareto["models"]
        assert sz in bench["swiftmcp"]
        assert pareto["models"][sz]["selected_winner"] in ("sft", "dpo", "warp", "warp80")
        for v in ("sft", "dpo", "warp", "warp80"):
            assert v in pareto["models"][sz]["variants"]
        sys_m = bench["swiftmcp"][sz]["system_guardrail_1shot"]
        assert sys_m["live_mcp_360"]["live_mcp_ex"] >= 95.0
        assert sys_m["live_mcp_360"]["false_refusal_rate"] <= 3.0

    assert len(bench["competitors"]) >= 6

    expected_ggufs = {
        f"SwiftMCP-{tier}-{quant}.gguf"
        for tier in ("1.7B", "4B", "8B")
        for quant in ("Q8_0", "Q4_K_M")
    }
    assert set(checksums.keys()) == expected_ggufs
    for fname, meta in checksums.items():
        assert meta["size_bytes"] > 500_000_000, f"Unexpectedly small GGUF {fname}"
        assert re.fullmatch(r"[0-9a-f]{64}", meta["sha256"]), f"Invalid SHA-256 for {fname}"
