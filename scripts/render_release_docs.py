#!/usr/bin/env python3
"""Render bilingual README.md, README_zh.md, and variant-tailored Hugging Face Model Cards from verified JSON reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

BASE_MAP = {
    "1.7b": (
        "Qwen/Qwen3-1.7B",
        "Qwen3--1.7B",
        "SwiftMCP-1.7B",
        "qwen3_1_7b_base",
        "~1.03 GB Resident Sidecar Tier",
        "WARP80 (0.80 SFT + 0.20 RPO-DPO)",
        64,
        128,
    ),
    "4b": (
        "Qwen/Qwen3-4B-Instruct-2507",
        "Qwen3--4B--Instruct--2507",
        "SwiftMCP-4B",
        "qwen3_4b_2507_base",
        "256K Context Sweet-Spot Workhorse Tier",
        "RPO-DPO (rpo_alpha=0.50)",
        64,
        128,
    ),
    "8b": (
        "Qwen/Qwen3-8B",
        "Qwen3--8B",
        "SwiftMCP-8B",
        "qwen3_8b_base",
        "#1 Flagship Multi-Server Orchestrator Tier",
        "RPO-DPO (rpo_alpha=0.50)",
        48,
        96,
    ),
}


def _fmt_delta(new_val: float, base_val: float, *, lower_is_better: bool = False) -> str:
    diff = new_val - base_val
    if abs(diff) < 1e-6:
        return "`0.00%`"
    good = (diff < 0) if lower_is_better else (diff > 0)
    sign = "+" if diff > 0 else ""
    txt = f"{sign}{diff:.2f}%"
    return f"**`{txt}`**" if good else f"`{txt}`"


def _build_leaderboard_md(bench: dict[str, Any], zh: bool = False) -> str:
    rows: list[tuple[float, str]] = []

    for sz in ("8b", "4b", "1.7b"):
        if sz not in bench["swiftmcp"]:
            continue
        m = bench["swiftmcp"][sz]
        label = BASE_MAP[sz][2]
        sys_b = m["system_guardrail_1shot"]["bfcl_600"]
        sys_l = m["system_guardrail_1shot"]["live_mcp_360"]
        std_b = m["standalone"]["bfcl_600"]
        std_l = m["standalone"]["live_mcp_360"]
        lat = m["latency_bs1_20"]["p50_ms"]
        gpu_tag = "T4" if "T4" in m["latency_bs1_20"].get("eval_gpu", "T4") else "GPU"

        score_sys = 0.5 * sys_b["bfcl_overall_acc"] + 0.5 * sys_l["live_mcp_overall_acc"]
        rows.append(
            (
                score_sys,
                f"| **{label} (+Guardrail+1Shot)** | Track 2 (`System`) | **{sys_b['bfcl_overall_acc']:.2f}%** | "
                f"**{sys_l['live_mcp_overall_acc']:.2f}%** | **{sys_l['live_mcp_ex']:.2f}%** | **{sys_l['zh_ex']:.2f}%** | "
                f"**{sys_l['clarify_f1']:.2f}%** | {sys_l['false_refusal_rate']:.2f}% | {sys_l['strict_json_pct']:.2f}% | {lat:.0f} ms ({gpu_tag}) |",
            )
        )
        score_std = 0.5 * std_b["bfcl_overall_acc"] + 0.5 * std_l["live_mcp_overall_acc"]
        rows.append(
            (
                score_std,
                f"| **{label} (Standalone)** | Track 2 (`JSON`) | {std_b['bfcl_overall_acc']:.2f}% | "
                f"{std_l['live_mcp_overall_acc']:.2f}% | {std_l['live_mcp_ex']:.2f}% | {std_l['zh_ex']:.2f}% | "
                f"{std_l['clarify_f1']:.2f}% | {std_l['false_refusal_rate']:.2f}% | {std_l['strict_json_pct']:.2f}% | {lat:.0f} ms ({gpu_tag}) |",
            )
        )

    for comp in bench.get("competitors", {}).values():
        t1_b = comp["track1_native_tool"]["bfcl_600"]
        t1_l = comp["track1_native_tool"]["live_mcp_360"]
        t2_l = comp["track2_strict_json"]["live_mcp_360"]
        lat = comp["latency_bs1_20"]["p50_ms"]
        sc = 0.5 * t1_b["bfcl_overall_acc"] + 0.5 * t1_l["live_mcp_overall_acc"]
        rows.append(
            (
                sc,
                f"| `{comp['display_name']}` | Track 1 (`NativeTool`) | {t1_b['bfcl_overall_acc']:.2f}% | "
                f"{t1_l['live_mcp_overall_acc']:.2f}% | {t1_l['live_mcp_ex']:.2f}% | {t1_l['zh_ex']:.2f}% | "
                f"{t1_l['clarify_f1']:.2f}% *(T2: {t2_l['clarify_f1']:.1f}%)* | {t1_l['false_refusal_rate']:.2f}% | "
                f"{t2_l['strict_json_pct']:.2f}% *(T2)* | {lat:.0f} ms (A100) |",
            )
        )

    rows.sort(key=lambda x: x[0], reverse=True)
    if zh:
        header = (
            "| 排名 | 模型 / 系统 | 评测轨道 | BFCL-600 总分 | Live-MCP-360 总分 | Live-MCP `EX` | 中文 `ZH EX` | 缺参追问 `F1` | 误拒率 | 严格契约率 | 单并发 `p50` |\n"
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
        )
    else:
        header = (
            "| Rank | Model / System | Eval Track | BFCL-600 Overall | Live-MCP-360 Overall | Live-MCP `EX` | Chinese `ZH EX` | Clarify `F1` | False Refusal | Strict JSON % | `bs=1` `p50` |\n"
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
        )

    body = []
    for idx, (_, line) in enumerate(rows, 1):
        medal = "🥇 #1" if idx == 1 else ("🥈 #2" if idx == 2 else ("🥉 #3" if idx == 3 else f"#{idx}"))
        body.append(f"| {medal} {line}")
    return header + "\n" + "\n".join(body)


def _build_model_scorecard(sz: str, bench: dict[str, Any]) -> str:
    base_id, _, label, base_slug, _, _, _, _ = BASE_MAP[sz]
    m = bench["swiftmcp"][sz]
    sys_b = m["system_guardrail_1shot"]["bfcl_600"]
    sys_l = m["system_guardrail_1shot"]["live_mcp_360"]
    std_b = m["standalone"]["bfcl_600"]
    std_l = m["standalone"]["live_mcp_360"]

    base_comp = bench["competitors"][base_slug]["track1_native_tool"]
    bb = base_comp["bfcl_600"]
    bl = base_comp["live_mcp_360"]

    metrics = [
        ("Live-MCP-360 Overall Accuracy", sys_l["live_mcp_overall_acc"], std_l["live_mcp_overall_acc"], bl["live_mcp_overall_acc"], False),
        ("Live-MCP Execution Equivalence (`EX`)", sys_l["live_mcp_ex"], std_l["live_mcp_ex"], bl["live_mcp_ex"], False),
        ("English MCP Execution (`EN EX`)", sys_l["en_ex"], std_l["en_ex"], bl["en_ex"], False),
        ("Chinese Cross-Lingual MCP (`ZH EX`)", sys_l["zh_ex"], std_l["zh_ex"], bl["zh_ex"], False),
        ("Same-Domain Namespace Trap `EX`", sys_l["namespace_trap_ex"], std_l["namespace_trap_ex"], bl["namespace_trap_ex"], False),
        ("Missing-Parameter Clarification `F1`", sys_l["clarify_f1"], std_l["clarify_f1"], bl["clarify_f1"], False),
        ("Exact `missing_params` Key Match", sys_l["missing_params_exact"], std_l["missing_params_exact"], bl["missing_params_exact"], False),
        ("BFCL-600 Official Stratified Overall", sys_b["bfcl_overall_acc"], std_b["bfcl_overall_acc"], bb["bfcl_overall_acc"], False),
        ("BFCL Irrelevance Abstention Accuracy", sys_b["bfcl_irrelevance_acc"], std_b["bfcl_irrelevance_acc"], bb["bfcl_irrelevance_acc"], False),
        ("False Refusal Rate *(lower is better)*", sys_l["false_refusal_rate"], std_l["false_refusal_rate"], bl["false_refusal_rate"], True),
        ("Placeholder Leak Rate *(lower is better)*", sys_l["placeholder_leak_rate"], std_l["placeholder_leak_rate"], bl["placeholder_leak_rate"], True),
        ("4-Layer Guardrail Pass Rate", sys_l["guardrail_valid_pct"], std_l["guardrail_valid_pct"], bl["guardrail_valid_pct"], False),
    ]

    lines = [
        f"| Benchmark Metric | **{label} (+Guardrail+1Shot)** | {label} (Standalone) | `{base_id}` (Track 1 Native) | Δ vs. Upstream Base |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for name, v_sys, v_std, v_base, lower_better in metrics:
        lines.append(
            f"| {name} | **{v_sys:.2f}%** | {v_std:.2f}% | {v_base:.2f}% | {_fmt_delta(v_sys, v_base, lower_is_better=lower_better)} |"
        )
    return "\n".join(lines)


def _build_pareto_table(pareto: dict[str, Any]) -> str:
    lines = [
        "| Size | Variant | Pareto Score | BFCL-600 (Standalone) | Live-MCP `EX` | Clarify `F1` | Namespace Trap `EX` | False Refusal | Selected |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sz in ("1.7b", "4b", "8b"):
        m_entry = pareto["models"].get(sz)
        if not m_entry:
            continue
        win = m_entry["selected_winner"]
        for v_name, v in m_entry["variants"].items():
            sb = v["standalone"]["bfcl_600"]
            sl = v["standalone"]["live_mcp_360"]
            mark = "✅ **Winner**" if v_name == win else ""
            lines.append(
                f"| `{BASE_MAP[sz][2]}` | `{v_name.upper()}` | `{v['composite_pareto_score']:.2f}` | "
                f"{sb['bfcl_overall_acc']:.2f}% | {sl['live_mcp_ex']:.2f}% | {sl['clarify_f1']:.2f}% | "
                f"{sl['namespace_trap_ex']:.2f}% | {sl['false_refusal_rate']:.2f}% | {mark} |"
            )
    return "\n".join(lines)


def _build_checksum_matrix(checksums: dict[str, Any], filter_label: str | None = None) -> str:
    hw_map = {
        "SwiftMCP-1.7B-Q4_K_M.gguf": ("Q4_K_M", "8GB Laptop / Resident Sidecar (<1.2 GB RAM)"),
        "SwiftMCP-1.7B-Q8_0.gguf": ("Q8_0", "8GB–16GB Desktop / Near-Lossless Sidecar"),
        "SwiftMCP-4B-Q4_K_M.gguf": ("Q4_K_M", "8GB–16GB Mac / Consumer GPU Sweet-Spot"),
        "SwiftMCP-4B-Q8_0.gguf": ("Q8_0", "16GB Apple Silicon / 8GB+ VRAM GPU"),
        "SwiftMCP-8B-Q4_K_M.gguf": ("Q4_K_M", "16GB+ Workstation / Heavy 30-Tool MCP Flows"),
        "SwiftMCP-8B-Q8_0.gguf": ("Q8_0", "24GB+ Apple Silicon / 12GB+ VRAM Server"),
    }
    rows = []
    for fname, meta in sorted(checksums.items()):
        if filter_label and not fname.startswith(filter_label):
            continue
        q_name, hw = hw_map.get(fname, ("GGUF", "Local CPU / GPU"))
        rows.append(f"| `{fname}` | `{q_name}` | `{meta['size_gb']:.2f} GB` | {hw} | `{meta['sha256']}` |")
    return "\n".join(rows)


def _build_gguf_quickstart_block(sz: str, label: str, checksum_rows: str) -> str:
    return f"""## 📦 GGUF Quantizations, Hardware Matrix & SHA-256 Checksums

> Need the raw PEFT LoRA adapter for Python fine-tuning or custom vLLM merging? See the sibling repository **[`xiain/{label}-LoRA`](https://huggingface.co/xiain/{label}-LoRA)**.

| File | Quantization | Size | Recommended Hardware | Verified SHA-256 |
| :--- | :---: | :---: | :--- | :--- |
{checksum_rows}

---

## 🚀 Quickstart (Ollama · Dify · n8n · `llama.cpp` · CLI)

### 1. Run in One Command with Ollama
```bash
# Recommended balanced 4-bit quantization:
ollama run hf.co/xiain/{label}-GGUF:Q4_K_M

# Near-lossless 8-bit quantization:
ollama run hf.co/xiain/{label}-GGUF:Q8_0
```

### 2. Drop-In OpenAI Guardrail Proxy for Dify & n8n (`stream=True` SSE + 1-Shot Repair)
```bash
git clone https://github.com/2422725977/swift-mcp.git && cd swift-mcp
uv sync
SWIFTMCP_BACKEND_URL="http://127.0.0.1:11434" \\
SWIFTMCP_MODEL="hf.co/xiain/{label}-GGUF:Q4_K_M" \\
  uv run uvicorn serve.api_gateway:app --host 0.0.0.0 --port 8080
```
In **Dify** (`Settings -> Model Providers -> OpenAI-API-Compatible`) or **n8n** (`OpenAI Chat Model` attached to `AI Agent`), set Base URL to `http://localhost:8080/v1` and model name to `swiftmcp-{sz}`.

### 3. `llama.cpp` (`llama-server` Native Inference)
```bash
llama-server -hf xiain/{label}-GGUF:Q4_K_M --port 8081 -c 32768 --temp 0
```

### 4. Zero-LLM `<5ms` Deterministic CLI Validator (`swiftmcp --check`)
```bash
uv run swiftmcp --check --tools-file tools.json \\
  --decision '{{"action":"tool_call","tool_calls":[{{"name":"github__list_pulls","arguments":{{"owner":"vitejs","repo":"vite"}}}}]}}'
```"""


def _build_lora_quickstart_block(
    sz: str,
    base_id: str,
    label: str,
    winner_recipe: str,
    lora_r: int,
    lora_alpha: int,
) -> str:
    return f"""## 🧩 PEFT LoRA Adapter Specifications

> Looking for ready-to-run `Q4_K_M` & `Q8_0` GGUF weights for **Ollama** or **`llama.cpp`**? Use the sibling repository **[`xiain/{label}-GGUF`](https://huggingface.co/xiain/{label}-GGUF)**.

| Property | Value |
| :--- | :--- |
| **Upstream Base Model** | [`{base_id}`](https://huggingface.co/{base_id}) (`Apache-2.0`) |
| **Adapter Format** | Hugging Face `peft` (`adapter_model.safetensors` + bundled ChatML tokenizer) |
| **Selected Pareto Winner** | `{winner_recipe}` |
| **LoRA Rank / Alpha / Dropout** | `r = {lora_r}`, `lora_alpha = {lora_alpha}`, `lora_dropout = 0.0` |
| **Target Modules** | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| **Chat Template** | Pure ChatML (`<think>` disabled for zero routing latency) |
| **Max Training Context** | `3,072` tokens (`16–32` concurrent MCP tool schemas + multi-turn observations) |

---

## 🚀 Quickstart (`transformers` + `peft` & Dify / n8n Gateway)

### 1. Python Inference (`transformers` + `peft`)
```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from swiftmcp.schema import build_router_messages, parse_router_output

base = AutoModelForCausalLM.from_pretrained(
    "{base_id}",
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
model = PeftModel.from_pretrained(base, "xiain/{label}-LoRA")
model.eval()
tok = AutoTokenizer.from_pretrained("xiain/{label}-LoRA")

tools = [
    {{
        "name": "orders__refund_order",
        "description": "Issue an order refund",
        "parameters": {{
            "type": "object",
            "properties": {{
                "order_id": {{"type": "string"}},
                "reason": {{"type": "string", "enum": ["damaged", "late_delivery"]}},
            }},
            "required": ["order_id", "reason"],
        }},
    }}
]
msgs = build_router_messages(tools, [{{"role": "user", "content": "帮我给商城订单 ORD-9001 办个退款"}}])
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
inputs = tok(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=192, do_sample=False)

raw_json = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
decision = parse_router_output(raw_json)
print(decision.model_dump_json(indent=2))
# -> action="clarify", target_tool="orders__refund_order", missing_params=["reason"]
```

### 2. Merge Adapter to Standalone `fp16` / `bf16` Checkpoint (for vLLM / SGLang)
```python
merged = model.merge_and_unload()
merged.save_pretrained("./{label}-merged")
tok.save_pretrained("./{label}-merged")
```"""


def render_all() -> None:
    out_dir = REPO_ROOT / "outputs"
    pareto = json.loads((out_dir / "pareto_selection_report.json").read_text(encoding="utf-8"))
    bench = json.loads((out_dir / "benchmark_report.json").read_text(encoding="utf-8"))
    checksums = json.loads((out_dir / "checksums.json").read_text(encoding="utf-8"))
    card_tmpl = (REPO_ROOT / "templates" / "HF_MODEL_CARD.md").read_text(encoding="utf-8")

    lb_en = _build_leaderboard_md(bench, zh=False)
    lb_zh = _build_leaderboard_md(bench, zh=True)
    pareto_md = _build_pareto_table(pareto)
    full_sha_md = _build_checksum_matrix(checksums)

    # 1. Per-size Variant-Tailored HF Model Cards (GGUF & PEFT LoRA)
    for sz, (base_id, base_badge, label, base_slug, tier_sub, winner_recipe, lora_r, lora_alpha) in BASE_MAP.items():
        m = bench["swiftmcp"][sz]
        sys_b = m["system_guardrail_1shot"]["bfcl_600"]
        sys_l = m["system_guardrail_1shot"]["live_mcp_360"]
        std_b = m["standalone"]["bfcl_600"]
        base_clarify = bench["competitors"][base_slug]["track1_native_tool"]["live_mcp_360"]["clarify_f1"]
        delta_clarify = f"+{sys_l['clarify_f1'] - base_clarify:.2f}%"

        scorecard_md = _build_model_scorecard(sz, bench)
        checksum_rows = _build_checksum_matrix(checksums, filter_label=label)

        common_card = (
            card_tmpl.replace("__BASE_MODEL__", base_id)
            .replace("__BASE_BADGE__", base_badge)
            .replace("__MODEL_LABEL__", label)
            .replace("__TIER_SUBTITLE__", tier_sub)
            .replace("__WINNER_RECIPE__", winner_recipe)
            .replace("__PARETO_SCORE__", f"{m['composite_pareto_score']:.2f}")
            .replace("__BFCL_SYS_ACC__", f"{sys_b['bfcl_overall_acc']:.2f}")
            .replace("__BFCL_STD_ACC__", f"{std_b['bfcl_overall_acc']:.2f}")
            .replace("__BFCL_AST_ACC__", f"{sys_b['bfcl_ast_call_acc']:.2f}")
            .replace("__BFCL_IRREL_ACC__", f"{sys_b['bfcl_irrelevance_acc']:.2f}")
            .replace("__LIVE_OVERALL_ACC__", f"{sys_l['live_mcp_overall_acc']:.2f}")
            .replace("__LIVE_SYS_EX__", f"{sys_l['live_mcp_ex']:.2f}")
            .replace("__LIVE_ZH_EX__", f"{sys_l['zh_ex']:.2f}")
            .replace("__NAMESPACE_EX__", f"{sys_l['namespace_trap_ex']:.2f}")
            .replace("__CLARIFY_F1__", f"{sys_l['clarify_f1']:.2f}")
            .replace("__DELTA_CLARIFY__", delta_clarify)
            .replace("__FALSE_REFUSAL__", f"{sys_l['false_refusal_rate']:.2f}")
            .replace("__PLACEHOLDER_LEAK__", f"{sys_l['placeholder_leak_rate']:.2f}")
            .replace("__STRICT_JSON__", f"{sys_l['strict_json_pct']:.2f}")
            .replace("__SCORECARD_TABLE__", scorecard_md)
            .replace("__LEADERBOARD_TABLE__", lb_en)
            .replace("__PARETO_TABLE__", pareto_md)
        )

        gguf_card = (
            common_card.replace("__REPO_TITLE__", f"{label}-GGUF")
            .replace("__EXTRA_YAML_LINES__", "quantized_by: xiain\n")
            .replace("__FORMAT_TAGS__", "- gguf\n- llama-cpp\n- ollama\n")
            .replace("__SIBLING_BADGE_LABEL__", "PEFT%20LoRA")
            .replace("__SIBLING_BADGE_VALUE__", f"{label.replace('-', '--')}--LoRA")
            .replace("__SIBLING_REPO__", f"{label}-LoRA")
            .replace("__ARTIFACT_AND_QUICKSTART_BLOCK__", _build_gguf_quickstart_block(sz, label, checksum_rows))
        )

        lora_card = (
            common_card.replace("__REPO_TITLE__", f"{label}-LoRA")
            .replace("__EXTRA_YAML_LINES__", "library_name: peft\nbase_model_relation: adapter\n")
            .replace("__FORMAT_TAGS__", "- peft\n- lora\n- transformers\n")
            .replace("__SIBLING_BADGE_LABEL__", "GGUF%20Weights")
            .replace("__SIBLING_BADGE_VALUE__", f"{label.replace('-', '--')}--GGUF")
            .replace("__SIBLING_REPO__", f"{label}-GGUF")
            .replace(
                "__ARTIFACT_AND_QUICKSTART_BLOCK__",
                _build_lora_quickstart_block(sz, base_id, label, winner_recipe, lora_r, lora_alpha),
            )
        )

        (out_dir / f"HF_MODEL_CARD_{sz}.md").write_text(gguf_card, encoding="utf-8")
        (out_dir / f"HF_MODEL_CARD_{sz}_gguf.md").write_text(gguf_card, encoding="utf-8")
        (out_dir / f"HF_MODEL_CARD_{sz}_lora.md").write_text(lora_card, encoding="utf-8")

    m4 = bench["swiftmcp"]["4b"]["system_guardrail_1shot"]
    m8 = bench["swiftmcp"]["8b"]["system_guardrail_1shot"]
    m1 = bench["swiftmcp"]["1.7b"]["system_guardrail_1shot"]

    # 2. English Flagship README.md
    readme_en = f"""<div align="center">

# ⚡ SwiftMCP (1.7B · 4B · 8B)

**Zero-Hallucination Bilingual Local MCP & Agent Tool Router (`Apache-2.0`) + `<5ms` 4-Layer Guardrail Gateway**  
*Starts at ~1.03 GB · Drop-In OpenAI `/v1/chat/completions` Proxy for Dify, n8n, Ollama & llama.cpp*

[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![1.7B GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20GGUF-SwiftMCP--1.7B-yellow)](https://huggingface.co/xiain/SwiftMCP-1.7B-GGUF)
[![4B GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20GGUF-SwiftMCP--4B-orange)](https://huggingface.co/xiain/SwiftMCP-4B-GGUF)
[![8B GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20GGUF-SwiftMCP--8B-red)](https://huggingface.co/xiain/SwiftMCP-8B-GGUF)
[![Guardrail Latency](https://img.shields.io/badge/4--Layer%20Guardrail-%3C0.1ms%20p50-brightgreen)](#architecture)

**English** · [**简体中文**](README_zh.md)

[Why SwiftMCP](#why-swiftmcp) · [Architecture](#architecture) · [Benchmarks](#benchmarks) · [Downloads](#downloads) · [Quickstart](#quickstart) · [Contract](#contract) · [Limitations](#limitations)

</div>

---

<a id="why-swiftmcp"></a>
## 🏆 Why SwiftMCP?

Running small local models (`1.5B–8B`) inside **Dify**, **n8n**, or local **MCP** clients fails in production not because of broken JSON brackets, but because of **semantic tool hallucinations**: inventing dummy parameters (`"order_id": "12345"`, `"email": "user@example.com"`, `"*"`) when users omit required inputs, confusing same-domain tools across 25+ mounted MCP schemas, and dropping arguments when Chinese instructions target English MCP JSON Schemas. Meanwhile, leading open-weight specialists (`xLAM-2`, `Hammer2.1`, `Qwen2.5-3B`) carry non-commercial licenses.

**SwiftMCP** solves all four gaps in a **100% `Apache-2.0` pure `Qwen3` tri-size family** (`1.7B` resident sidecar, `4B` 256K sweet-spot, `8B` heavy orchestrator) with zero `<think>` latency bloat:

| Production Pain Point | Raw 3B–8B Local Tool Models | **SwiftMCP + `<5ms` 4-Layer Guardrail** |
| :--- | :--- | :--- |
| **1. Missing Required Argument** (*"Restart that crashed container"*) | Invents `"container_id": "12345"` or `"*"` → destructive runtime failure | **Explicit `clarify` state**: lists exact `target_tool` + `missing_params` & asks user (`{m4['live_mcp_360']['clarify_f1']:.2f}%` Clarify F1 on 4B, `{m8['live_mcp_360']['clarify_f1']:.2f}%` on 8B) |
| **2. Optional / Defaulted Arguments** (`state="open"` has default) | Over-refuses or asks unnecessary follow-ups | **Three-way contrastive training**: `{m4['live_mcp_360']['false_refusal_rate']:.2f}%` false refusal on 4B |
| **3. 20–32 Concurrent MCP Tools & Namespace Collisions** (`github__` vs `gitlab__` vs `jira__`) | Confuses sibling functions or invents extra keys | **High-noise MCP curriculum + fuzzy hint 1-shot repair** (`{m8['live_mcp_360']['live_mcp_ex']:.2f}%` 8B / `{m4['live_mcp_360']['live_mcp_ex']:.2f}%` 4B / `{m1['live_mcp_360']['live_mcp_ex']:.2f}%` 1.7B Live-MCP `EX`) |
| **4. Post-Tool Agent Loop (`role: "tool"`) in Dify / n8n** | Re-emits identical `tool_call` in an infinite loop | **Trained loop termination + Layer-4 duplicate-call gate** (`0%` duplicate re-execution) |

---

<a id="architecture"></a>
## 🛡️ Four-Layer `<5ms` Deterministic Guardrail & Gateway Architecture

```mermaid
flowchart LR
    U["Dify / n8n / MCP Client (/v1/chat/completions)"] --> GW["SwiftMCP Gateway (Schema Constrained)"]
    GW --> ACT{{"action?"}}
    ACT -- "clarify / direct_reply" --> STOP["OpenAI finish_reason='stop' + x_swiftmcp.missing_params"]
    ACT -- "tool_call" --> L1["L1: Tool Whitelist + Fuzzy Namespace Check"]
    L1 --> L2["L2: fastjsonschema + Strict bool!=int + No Undeclared Keys"]
    L2 --> L3["L3: Context-Grounded Placeholder-Leak Gate"]
    L3 --> L4["L4: Mass-Wildcard ('*') & Duplicate-Call Loop Gate"]
    L4 -- "Pass (<0.1ms warm p50)" --> OK["OpenAI finish_reason='tool_calls'"]
    L1 & L2 & L3 & L4 -- "Fail (Attempt 1)" --> REP["Inject Exact Guardrail Error -> Transparent 1-Shot Self-Repair"]
    REP --> GW
```

---

<a id="benchmarks"></a>
## 📊 Two-Track Fair Competitor Leaderboard (`1.7B` – `8B`)

Evaluated across **`960` held-out test cases** (`0` training prompt overlap cryptographically verified in `data/processed/manifest.json`; SwiftMCP `1.7B`/`4B`/`8B` evaluated in lossless `fp16` on Kaggle Dual-T4 `T4×2`, external baselines evaluated in `bf16` on Modal A100-80GB):
1. **Suite A — `BFCL-600` Official Stratified (`gorilla-llm/Berkeley-Function-Calling-Leaderboard`)**: `simple`, `live_simple`, `multiple`, `live_multiple`, `parallel`, `parallel_multiple`, `irrelevance`, `live_irrelevance`, `multi_turn_miss_param`, and `multi_turn_miss_func`.
2. **Suite B — `SwiftMCP-Live-MCP-360` (`180 EN + 180 ZH`)**: 10 deterministic in-memory MCP servers (`40` tools) testing 20–32-tool high-noise execution equivalence (`EX`), 3-way contrastive missing-param clarification, namespace collisions, and post-tool loop termination.

> **Two-Track Fairness Protocol**: External specialists (`xLAM-2`, `Hammer2.1`, and base `Qwen3` across `1.7B`–`8B`) are scored in **Track 1 (`NativeTool`)** using each model's own documented tool prompt and native output parser (`<tool_call>`, JSON array, or backtick JSON), never penalizing them as `0%` for not emitting SwiftMCP's JSON envelope; Track 2 strict contract compliance is reported alongside.

{lb_en}

<details>
<summary><b>🔬 Post-Training Pareto Ablation (SFT vs. RPO-DPO vs. WARP) & Metric Glossary</b></summary>

{pareto_md}

- **`BFCL-600 Overall`**: Official BFCL v3 AST argument match across call splits + abstention accuracy on `irrelevance` and `multi_turn_miss_param`/`miss_func`.
- **`Live-MCP EX`**: Exact result & sandbox state equivalence after executing predicted calls against the 10 seeded Mock MCP servers.
- **`Clarify F1`**: Harmonic mean of precision and recall on missing-required-parameter queries requiring `action="clarify"` with exact `target_tool` and `missing_params` (Track 1 credits native models whenever they abstain from hallucinating a tool call).
- **Reproducible Reports**: [`outputs/pareto_selection_report.json`](outputs/pareto_selection_report.json) · [`outputs/benchmark_report.json`](outputs/benchmark_report.json) · [`outputs/checksums.json`](outputs/checksums.json).

</details>

---

<a id="downloads"></a>
## 📦 Hardware Matrix, Downloads & Verified SHA-256 Checksums

| Tier | Hugging Face GGUF | Hugging Face PEFT LoRA | Base Model (`Apache-2.0`) |
| :--- | :--- | :--- | :--- |
| **1.7B Sidecar** | [`xiain/SwiftMCP-1.7B-GGUF`](https://huggingface.co/xiain/SwiftMCP-1.7B-GGUF) | [`xiain/SwiftMCP-1.7B-LoRA`](https://huggingface.co/xiain/SwiftMCP-1.7B-LoRA) | `Qwen/Qwen3-1.7B` |
| **4B Sweet-Spot** | [`xiain/SwiftMCP-4B-GGUF`](https://huggingface.co/xiain/SwiftMCP-4B-GGUF) | [`xiain/SwiftMCP-4B-LoRA`](https://huggingface.co/xiain/SwiftMCP-4B-LoRA) | `Qwen/Qwen3-4B-Instruct-2507` |
| **8B Flagship** | [`xiain/SwiftMCP-8B-GGUF`](https://huggingface.co/xiain/SwiftMCP-8B-GGUF) | [`xiain/SwiftMCP-8B-LoRA`](https://huggingface.co/xiain/SwiftMCP-8B-LoRA) | `Qwen/Qwen3-8B` |

<details>
<summary><b>🔐 Click to expand full GGUF sizes, hardware recommendations & SHA-256 checksums</b></summary>

| File | Quantization | Size | Recommended Hardware | SHA-256 |
| :--- | :---: | :---: | :--- | :--- |
{full_sha_md}

</details>

---

<a id="quickstart"></a>
## 🚀 Quickstart Across 5 Ecosystems

### 1. Ollama (One Command)
```bash
ollama run hf.co/xiain/SwiftMCP-4B-GGUF:Q4_K_M
# Resident 1GB sidecar or 8B workstation flagship:
ollama run hf.co/xiain/SwiftMCP-1.7B-GGUF:Q4_K_M
ollama run hf.co/xiain/SwiftMCP-8B-GGUF:Q4_K_M
```

### 2. Dify & n8n Drop-In OpenAI Guardrail Gateway (`stream` + `1-shot repair`)
```bash
uv sync
SWIFTMCP_BACKEND_URL="http://127.0.0.1:11434" SWIFTMCP_MODEL="hf.co/xiain/SwiftMCP-4B-GGUF:Q4_K_M" \\
  uv run uvicorn serve.api_gateway:app --host 0.0.0.0 --port 8080

# Test via curl (standard OpenAI tools payload):
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{{
  "model": "swiftmcp-4b",
  "messages": [{{"role": "user", "content": "帮我给商城订单 ORD-9001 办个退款"}}],
  "tools": [{{"type": "function", "function": {{"name": "orders__refund_order", "parameters": {{"type": "object", "properties": {{"order_id": {{"type": "string"}}, "reason": {{"type": "string", "enum": ["damaged", "late_delivery"]}}}}, "required": ["order_id", "reason"]}}}}}}]
}}'
```
In **Dify** (`Settings -> Model Providers -> OpenAI-API-Compatible`) or **n8n** (`OpenAI Chat Model` attached to `AI Agent`), set Base URL to `http://localhost:8080/v1` and model to `swiftmcp-4b`.

### 3. Zero-LLM `<5ms` Deterministic CLI Validator (`--check`)
```bash
uv run swiftmcp --check --tools-file tools.json \\
  --decision '{{"action":"tool_call","tool_calls":[{{"name":"github__list_pulls","arguments":{{"owner":"vitejs","repo":"vite"}}}}]}}'
```

### 4. `llama.cpp` (`llama-server` with JSON Schema Constrained Decoding)
```bash
llama-server -hf xiain/SwiftMCP-4B-GGUF:Q4_K_M --port 8081 -c 32768 --temp 0
```

### 5. Python `transformers` + `peft`
```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from swiftmcp.schema import build_router_messages

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B-Instruct-2507", torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, "xiain/SwiftMCP-4B-LoRA")
tok = AutoTokenizer.from_pretrained("xiain/SwiftMCP-4B-LoRA")
msgs = build_router_messages([
    {{"name": "github__list_pulls", "description": "List PRs", "parameters": {{"type": "object", "properties": {{"owner": {{"type": "string"}}, "repo": {{"type": "string"}}}}, "required": ["owner", "repo"]}}}}
], [{{"role": "user", "content": "List open PRs in vitejs/vite"}}])
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=192, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

---

<a id="contract"></a>
## 📐 Structured `RouterDecision` JSON Contract

| Field | Type | Invariant |
| :--- | :---: | :--- |
| `plan` | `string` | `""` on routine single-tool calls; `<= 60` chars on multi-tool, repair, `clarify`, or `direct_reply` |
| `action` | `"tool_call" \\| "clarify" \\| "direct_reply"` | Mutually exclusive routing state |
| `tool_calls` | `[{{"name": str, "arguments": object}}]` | Non-empty iff `action == "tool_call"` |
| `target_tool` | `string` | Valid whitelisted tool name iff `action == "clarify"`, else `""` |
| `missing_params` | `list[str]` | Exact missing required schema keys iff `action == "clarify"`, else `[]` |
| `response` | `string` | User-language clarification or reply iff `action != "tool_call"`, else `""` |

---

<a id="limitations"></a>
## ⚖️ Honest Trade-Offs, Project Structure & Citation

1. **Router vs. Long-Form Writer**: SwiftMCP suppresses `<think>` tokens and optimizes for fast routing, strict parameter extraction, and concise loop termination. For long analytical reports after tool execution, configure `SWIFTMCP_FINAL_LLM_URL` on the gateway so final prose synthesis hands off to a larger chat LLM.
2. **Very Large Tool Catalogs (`>40` simultaneous tools)**: Trained at `max_seq_length=3072` (`16–32` concurrent MCP schemas). When attaching dozens of MCP servers (`100+` tools), group tools per sub-agent or pre-retrieve top-30 schemas.
3. **Standalone vs. Gateway Mode**: Standalone GGUF weights emit the `RouterDecision` JSON contract directly; connecting Dify/n8n through `serve/api_gateway.py` unlocks `<5ms` four-layer deterministic verification, transparent 1-shot self-repair, and native OpenAI `tool_calls` SSE translation.

```text
swift-mcp/
├── src/swiftmcp/          # Contract, multi-format tool normalizer, <5ms 4-layer guardrail, Mock-MCP-360, engine, CLI
├── serve/api_gateway.py   # Drop-in Dify/n8n OpenAI-compatible /v1/chat/completions proxy (stream & non-stream)
├── scripts/               # Dataset builder, Kaggle Dual-T4 & Modal pipelines, HF publisher/verifier, doc renderer
├── templates/             # Hugging Face Model Card template
├── outputs/               # Reproducible Pareto, Two-Track benchmark & SHA-256 JSON reports
└── tests/                 # Offline pytest suite (contract, 4-layer guardrail, 360 mock execs, gateway SSE, zero-leakage)
```

```bibtex
@misc{{swiftmcp2026,
  title  = {{SwiftMCP: Zero-Hallucination Bilingual Local MCP and Agent Tool Routers with Deterministic Guardrail Self-Repair}},
  author = {{xiain}},
  year   = {{2026}},
  url    = {{https://github.com/2422725977/swift-mcp}}
}}
```
"""

    # 3. Simplified Chinese Flagship README_zh.md
    readme_zh = f"""<div align="center">

# ⚡ SwiftMCP (1.7B · 4B · 8B)

**零幻觉中英双语本地 MCP 与 Agent 工具路由模型家族（100% `Apache-2.0` 可商用）+ `<5ms` 四层确定性守护网关**  
*最低仅 ~1.03 GB 内存常驻 · 原生兼容 Dify / n8n / Ollama / llama.cpp OpenAI `tools` 流式与非流式接口*

[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![1.7B GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20GGUF-SwiftMCP--1.7B-yellow)](https://huggingface.co/xiain/SwiftMCP-1.7B-GGUF)
[![4B GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20GGUF-SwiftMCP--4B-orange)](https://huggingface.co/xiain/SwiftMCP-4B-GGUF)
[![8B GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20GGUF-SwiftMCP--8B-red)](https://huggingface.co/xiain/SwiftMCP-8B-GGUF)
[![Guardrail Latency](https://img.shields.io/badge/四层确定性门禁-%3C0.1ms%20p50-brightgreen)](#architecture)

[**English**](README.md) · **简体中文**

[核心痛点与亮点](#why-swiftmcp) · [四层护栏架构](#architecture) · [双轨评测榜单](#benchmarks) · [模型下载与校验](#downloads) · [五种生态快速上手](#quickstart) · [输出契约](#contract) · [局限性说明](#limitations)

</div>

---

<a id="why-swiftmcp"></a>
## 🏆 核心痛点与为什么选择 SwiftMCP？

在 **Dify**、**n8n** 或本地 **MCP Agent** 中部署 1.5B–8B 本地模型时，真正卡脖子的不是“不会输出 JSON 括号”，而是**语义级乱调**：用户没给必填参数就瞎填 `"12345"` / `"example.com"` / `"*"`、同时挂载 25+ 个 MCP 工具时串调近义函数、中文指令对英文 Schema 掉参，以及主流垂类竞品（`xLAM-2`、`Hammer2.1`、`Qwen2.5-3B`）受限于非商用许可证。

**SwiftMCP** 基于纯血同代 `Qwen3` 打造 **100% `Apache-2.0` 可商用三尺寸矩阵**（`1.7B` 1GB 旁路极速常驻、`4B` 256K 甜点主力、`8B` 重度多服务旗舰），剔除 `<think>` 延迟开销：

| 生产环境真实痛点 | 传统 3B–8B 本地工具调用模型 | **SwiftMCP + `<5ms` 四层确定性守护系统** |
| :--- | :--- | :--- |
| **1. 缺失必填参数**（*“帮我把刚才挂掉的容器重启一下”*） | 强行编造 `"container_id": "12345"` 或 `"*"` → 线上误操作报错 | **显式进入 `clarify` 追问态**：精准输出 `target_tool` + `missing_params` 并用中文追问（4B `{m4['live_mcp_360']['clarify_f1']:.2f}%` / 8B `{m8['live_mcp_360']['clarify_f1']:.2f}%` F1） |
| **2. 可选参数 / 默认值未提及**（如 `state="open"` 已有默认值） | 过度敏感、连可选参数也停下来瞎追问 | **三向对比边界对齐**：4B 正常请求误拒率仅 **`{m4['live_mcp_360']['false_refusal_rate']:.2f}%`** |
| **3. 20–32 个 MCP 工具同屏与近义冲突**（`github__` vs `gitlab__` vs `jira__`） | 串调同名工具或编造 Schema 之外的野生字段 | **高噪 MCP 工具池训练 + 模糊命名空间提示 1-Shot 自修**（Live-MCP 真实执行率 8B `{m8['live_mcp_360']['live_mcp_ex']:.2f}%` / 4B `{m4['live_mcp_360']['live_mcp_ex']:.2f}%` / 1.7B `{m1['live_mcp_360']['live_mcp_ex']:.2f}%`） |
| **4. Dify / n8n 工具执行后回跳（`role: "tool"`）** | 收到工具结果后反复重复发起同参调用陷入死循环 | **原生收敛终止训练 + 第 4 层同参重复调用门禁拦截**（`0%` 死循环） |

---

<a id="architecture"></a>
## 🛡️ `<5ms` 四层确定性门禁与守护网关架构

```mermaid
flowchart LR
    U["Dify / n8n / MCP 客户端 (/v1/chat/completions)"] --> GW["SwiftMCP 守护网关 (JSON Schema 受限解码)"]
    GW --> ACT{{"判定动作 action?"}}
    ACT -- "clarify / direct_reply" --> STOP["返回标准 finish_reason='stop' + x_swiftmcp.missing_params"]
    ACT -- "tool_call" --> L1["第1层：工具白名单 + MCP 命名空间近义纠偏提示"]
    L1 --> L2["第2层：fastjsonschema 预编译 + 严拒 bool 冒充 int + 严禁野生字段"]
    L2 --> L3["第3层：上下文输入溯源占位符防泄漏门禁"]
    L3 --> L4["第4层：未授权 '*' 全量危险操作与重复死循环拦截"]
    L4 -- "通过 (<0.1ms 热态 p50)" --> OK["转译为标准 OpenAI tool_calls 返回"]
    L1 & L2 & L3 & L4 -- "首次拦截" --> REP["注入精确报错信息 -> 网关内无感 1-Shot 自修复"]
    REP --> GW
```

---

<a id="benchmarks"></a>
## 📊 双轨公平竞品排行榜（横跨 `1.7B` – `8B`）

针对 **`960` 道盲测题**（已通过哈希校验与训练集 `0` 提示词泄漏；SwiftMCP 三尺寸在 Kaggle `T4×2` 无损 `fp16` 下评测，外部对比模型在 Modal `A100-80GB` `bf16` 下评测）完成双轨打分：
1. **Suite A — `BFCL-600` 官方分层集**：覆盖 `simple`、`live_simple`、`multiple`、`live_multiple`、`parallel`、`parallel_multiple`、`irrelevance`、`live_irrelevance`、`multi_turn_miss_param` 与 `multi_turn_miss_func`。
2. **Suite B — `SwiftMCP-Live-MCP-360`（`180 英文 + 180 中文`）**：内置 10 个确定性内存模拟 MCP 服务（40 个工具），直接运行模型预测调用比对真实状态快照（`Live-MCP EX`）。

> **双轨公平准则**：所有外部垂类模型（`xLAM-2`、`Hammer2.1`）及原始 `Qwen3` 三尺寸基座均在 **Track 1 (`NativeTool`)** 下使用各自官方原生提示词与解析器打分，绝不因未输出自定义 JSON 信封而判 0 分；同时并列披露 Track 2 严格契约指标。

{lb_zh}

<details>
<summary><b>🔬 点击展开后训练帕累托消融实验（SFT vs. RPO-DPO vs. WARP）与指标说明</b></summary>

{pareto_md}

- 复现实验原始报告：[`outputs/pareto_selection_report.json`](outputs/pareto_selection_report.json) · [`outputs/benchmark_report.json`](outputs/benchmark_report.json) · [`outputs/checksums.json`](outputs/checksums.json)。

</details>

---

<a id="downloads"></a>
## 📦 三尺寸下载矩阵、硬件选型与 SHA-256 校验

| 型号档位 | Hugging Face GGUF 仓库 | Hugging Face LoRA 仓库 | 上游底座（`Apache-2.0`） |
| :--- | :--- | :--- | :--- |
| **1.7B 极速旁路版** | [`xiain/SwiftMCP-1.7B-GGUF`](https://huggingface.co/xiain/SwiftMCP-1.7B-GGUF) | [`xiain/SwiftMCP-1.7B-LoRA`](https://huggingface.co/xiain/SwiftMCP-1.7B-LoRA) | `Qwen/Qwen3-1.7B` |
| **4B 甜点主力版** | [`xiain/SwiftMCP-4B-GGUF`](https://huggingface.co/xiain/SwiftMCP-4B-GGUF) | [`xiain/SwiftMCP-4B-LoRA`](https://huggingface.co/xiain/SwiftMCP-4B-LoRA) | `Qwen/Qwen3-4B-Instruct-2507` |
| **8B 重度编排旗舰** | [`xiain/SwiftMCP-8B-GGUF`](https://huggingface.co/xiain/SwiftMCP-8B-GGUF) | [`xiain/SwiftMCP-8B-LoRA`](https://huggingface.co/xiain/SwiftMCP-8B-LoRA) | `Qwen/Qwen3-8B` |

<details>
<summary><b>🔐 点击展开全部 6 个 GGUF 文件体积、推荐硬件与完整 SHA-256 哈希值</b></summary>

| 文件名 | 量化精度 | 文件大小 | 推荐运行硬件 | SHA-256 |
| :--- | :---: | :---: | :--- | :--- |
{full_sha_md}

</details>

---

<a id="quickstart"></a>
## 🚀 五大生态一行接入指南

### 1. Ollama 本地直接运行
```bash
ollama run hf.co/xiain/SwiftMCP-4B-GGUF:Q4_K_M
ollama run hf.co/xiain/SwiftMCP-1.7B-GGUF:Q4_K_M
ollama run hf.co/xiain/SwiftMCP-8B-GGUF:Q4_K_M
```

### 2. Dify / n8n 零改造 OpenAI 兼容守护网关（含流式 SSE 与无感 1-Shot 自修）
```bash
uv sync
SWIFTMCP_BACKEND_URL="http://127.0.0.1:11434" SWIFTMCP_MODEL="hf.co/xiain/SwiftMCP-4B-GGUF:Q4_K_M" \\
  uv run uvicorn serve.api_gateway:app --host 0.0.0.0 --port 8080
```
在 **Dify**（`模型供应商 -> OpenAI-API-Compatible`）或 **n8n**（`AI Agent` 挂载 `OpenAI Chat Model`）中将 API Base URL 填为 `http://localhost:8080/v1`，模型名填 `swiftmcp-4b` 即可获得 `<5ms` 四层门禁与报错自动重修能力。

### 3. 零模型 `<5ms` 命令行静态门禁（`swiftmcp --check`）
```bash
uv run swiftmcp --check --tools-file tools.json \\
  --decision '{{"action":"tool_call","tool_calls":[{{"name":"github__list_pulls","arguments":{{"owner":"vitejs","repo":"vite"}}}}]}}'
```

### 4. `llama.cpp`（`llama-server` 原生服务）
```bash
llama-server -hf xiain/SwiftMCP-4B-GGUF:Q4_K_M --port 8081 -c 32768 --temp 0
```

### 5. Python `transformers` + `peft` 加载 LoRA
```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from swiftmcp.schema import build_router_messages

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B-Instruct-2507", torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, "xiain/SwiftMCP-4B-LoRA")
tok = AutoTokenizer.from_pretrained("xiain/SwiftMCP-4B-LoRA")
msgs = build_router_messages([
    {{"name": "github__list_pulls", "description": "List PRs", "parameters": {{"type": "object", "properties": {{"owner": {{"type": "string"}}, "repo": {{"type": "string"}}}}, "required": ["owner", "repo"]}}}}
], [{{"role": "user", "content": "帮我列出 vitejs/vite 仓库的 PR"}}])
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=192, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

---

<a id="contract"></a>
## 📐 `RouterDecision` 结构化 JSON 输出契约

| 字段 | 类型 | 状态约束说明 |
| :--- | :---: | :--- |
| `plan` | `string` | 单工具常规调用固定为 `""`；多工具并行、报错自修、追问或拒答时 `<= 60` 字符 |
| `action` | `"tool_call" \\| "clarify" \\| "direct_reply"` | 三态互斥路由决策 |
| `tool_calls` | `[{{"name": str, "arguments": object}}]` | 仅当 `action == "tool_call"` 时非空 |
| `target_tool` | `string` | 仅当 `action == "clarify"` 时填写命中的白名单工具名，其余为 `""` |
| `missing_params` | `list[str]` | 仅当 `action == "clarify"` 时列出精确缺失的必填参数名列表，其余为 `[]` |
| `response` | `string` | `clarify` 时为对应语种追问话术，`direct_reply` 时为直接回复，`tool_call` 时固定为 `""` |

---

<a id="limitations"></a>
## ⚖️ 客观局限性说明与引用

1. **专精路由而非长文创作**：SwiftMCP 关闭了 `<think>` 推理块以换取毫秒级工具路由与零幻觉参数提取；若需在工具执行后撰写万字长文报告，可在网关配置 `SWIFTMCP_FINAL_LLM_URL` 自动将总结阶段交由主对话大模型生成。
2. **超大工具池边界（单轮 `>40` 个工具）**：训练序列长度为 `3,072`（重点覆盖单轮 `16–32` 个并发 MCP 工具）；当挂载上百个工具时建议按业务域拆分 Agent 或前置 Top-30 工具检索。
3. **单权重直出 vs. 守护网关模式**：直接通过 Ollama 加载 GGUF 即可输出完整 `RouterDecision` JSON 契约；接入 `serve/api_gateway.py` 后可进一步解锁 `<5ms` 四层静态门禁、1-Shot 自动纠偏与原生 OpenAI `tool_calls` 流式 SSE 转换。

```bibtex
@misc{{swiftmcp2026,
  title  = {{SwiftMCP: Zero-Hallucination Bilingual Local MCP and Agent Tool Routers with Deterministic Guardrail Self-Repair}},
  author = {{xiain}},
  year   = {{2026}},
  url    = {{https://github.com/2422725977/swift-mcp}}
}}
```
"""

    (REPO_ROOT / "README.md").write_text(readme_en, encoding="utf-8")
    (REPO_ROOT / "README_zh.md").write_text(readme_zh, encoding="utf-8")
    print("[DOCS] Rendered README.md, README_zh.md, and outputs/HF_MODEL_CARD_{1.7b,4b,8b}_{gguf,lora}.md successfully!")


if __name__ == "__main__":
    render_all()
