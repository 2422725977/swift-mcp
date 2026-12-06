<div align="center">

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
| **1. Missing Required Argument** (*"Restart that crashed container"*) | Invents `"container_id": "12345"` or `"*"` → destructive runtime failure | **Explicit `clarify` state**: lists exact `target_tool` + `missing_params` & asks user (`86.08%` Clarify F1 on 4B, `88.31%` on 8B) |
| **2. Optional / Defaulted Arguments** (`state="open"` has default) | Over-refuses or asks unnecessary follow-ups | **Three-way contrastive training**: `1.92%` false refusal on 4B |
| **3. 20–32 Concurrent MCP Tools & Namespace Collisions** (`github__` vs `gitlab__` vs `jira__`) | Confuses sibling functions or invents extra keys | **High-noise MCP curriculum + fuzzy hint 1-shot repair** (`100.00%` 8B / `98.08%` 4B / `98.85%` 1.7B Live-MCP `EX`) |
| **4. Post-Tool Agent Loop (`role: "tool"`) in Dify / n8n** | Re-emits identical `tool_call` in an infinite loop | **Trained loop termination + Layer-4 duplicate-call gate** (`0%` duplicate re-execution) |

---

<a id="architecture"></a>
## 🛡️ Four-Layer `<5ms` Deterministic Guardrail & Gateway Architecture

```mermaid
flowchart LR
    U["Dify / n8n / MCP Client (/v1/chat/completions)"] --> GW["SwiftMCP Gateway (Schema Constrained)"]
    GW --> ACT{"action?"}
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

| Rank | Model / System | Eval Track | BFCL-600 Overall | Live-MCP-360 Overall | Live-MCP `EX` | Chinese `ZH EX` | Clarify `F1` | False Refusal | Strict JSON % | `bs=1` `p50` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 #1 | **SwiftMCP-8B (+Guardrail+1Shot)** | Track 2 (`System`) | **81.17%** | **97.50%** | **100.00%** | **100.00%** | **88.31%** | 0.00% | 100.00% | 9117 ms (T4) |
| 🥈 #2 | **SwiftMCP-8B (Standalone)** | Track 2 (`JSON`) | 80.67% | 97.50% | 100.00% | 100.00% | 88.31% | 0.00% | 100.00% | 9117 ms (T4) |
| 🥉 #3 | **SwiftMCP-4B (Standalone)** | Track 2 (`JSON`) | 80.67% | 96.94% | 98.08% | 96.15% | 86.08% | 1.92% | 100.00% | 7162 ms (T4) |
| #4 | **SwiftMCP-4B (+Guardrail+1Shot)** | Track 2 (`System`) | **79.83%** | **96.94%** | **98.08%** | **96.15%** | **86.08%** | 1.92% | 100.00% | 7162 ms (T4) |
| #5 | **SwiftMCP-1.7B (+Guardrail+1Shot)** | Track 2 (`System`) | **71.67%** | **92.78%** | **98.85%** | **99.23%** | **62.07%** | 0.77% | 99.72% | 3486 ms (T4) |
| #6 | **SwiftMCP-1.7B (Standalone)** | Track 2 (`JSON`) | 71.33% | 93.06% | 98.85% | 99.23% | 62.07% | 0.77% | 99.44% | 3486 ms (T4) |
| #7 | `MadeAgents Hammer2.1-3B` | Track 1 (`NativeTool`) | 77.33% | 80.83% | 80.38% | 79.23% | 70.97% *(T2: 0.0%)* | 15.00% | 86.94% *(T2)* | 1161 ms (A100) |
| #8 | `Salesforce Llama-xLAM-2-8B-fc-r` | Track 1 (`NativeTool`) | 80.00% | 76.67% | 82.69% | 83.08% | 13.95% *(T2: 0.0%)* | 0.38% | 61.67% *(T2)* | 946 ms (A100) |
| #9 | `Qwen3-8B (Base)` | Track 1 (`NativeTool`) | 78.67% | 76.94% | 83.46% | 83.08% | 0.00% *(T2: 20.8%)* | 0.00% | 100.00% *(T2)* | 1566 ms (A100) |
| #10 | `Qwen3-4B-Instruct-2507 (Base)` | Track 1 (`NativeTool`) | 80.17% | 75.28% | 80.38% | 80.00% | 9.52% *(T2: 40.0%)* | 2.31% | 100.00% *(T2)* | 1407 ms (A100) |
| #11 | `Qwen3-1.7B (Base)` | Track 1 (`NativeTool`) | 76.67% | 77.50% | 83.46% | 82.31% | 9.52% *(T2: 0.0%)* | 3.46% | 97.22% *(T2)* | 1029 ms (A100) |
| #12 | `Salesforce xLAM-2-3B-fc-r` | Track 1 (`NativeTool`) | 72.00% | 75.56% | 78.85% | 76.15% | 29.79% *(T2: 22.9%)* | 11.15% | 11.67% *(T2)* | 1145 ms (A100) |

<details>
<summary><b>🔬 Post-Training Pareto Ablation (SFT vs. RPO-DPO vs. WARP) & Metric Glossary</b></summary>

| Size | Variant | Pareto Score | BFCL-600 (Standalone) | Live-MCP `EX` | Clarify `F1` | Namespace Trap `EX` | False Refusal | Selected |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SwiftMCP-1.7B` | `SFT` | `81.61` | 70.83% | 99.62% | 59.65% | 100.00% | 0.00% |  |
| `SwiftMCP-1.7B` | `DPO` | `67.23` | 70.17% | 90.77% | 56.79% | 100.00% | 8.46% |  |
| `SwiftMCP-1.7B` | `WARP` | `78.23` | 71.83% | 95.38% | 59.70% | 100.00% | 4.23% |  |
| `SwiftMCP-1.7B` | `WARP80` | `82.03` | 71.33% | 98.85% | 62.07% | 100.00% | 0.77% | ✅ **Winner** |
| `SwiftMCP-4B` | `SFT` | `89.09` | 77.00% | 100.00% | 85.71% | 100.00% | 0.00% |  |
| `SwiftMCP-4B` | `DPO` | `89.87` | 80.67% | 98.08% | 86.08% | 100.00% | 1.92% | ✅ **Winner** |
| `SwiftMCP-4B` | `WARP` | `88.63` | 78.67% | 98.85% | 82.19% | 100.00% | 1.15% |  |
| `SwiftMCP-4B` | `WARP80` | `88.85` | 77.33% | 99.62% | 84.51% | 100.00% | 0.38% |  |
| `SwiftMCP-8B` | `SFT` | `86.97` | 75.83% | 100.00% | 77.14% | 100.00% | 0.00% |  |
| `SwiftMCP-8B` | `DPO` | `90.90` | 80.67% | 100.00% | 88.31% | 100.00% | 0.00% | ✅ **Winner** |
| `SwiftMCP-8B` | `WARP` | `88.74` | 78.00% | 100.00% | 82.19% | 100.00% | 0.00% |  |
| `SwiftMCP-8B` | `WARP80` | `88.21` | 76.50% | 100.00% | 82.19% | 100.00% | 0.00% |  |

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
| `SwiftMCP-1.7B-Q4_K_M.gguf` | `Q4_K_M` | `1.03 GB` | 8GB Laptop / Resident Sidecar (<1.2 GB RAM) | `b85fda5933f6012c88865589237d56503650463190d130fcd3abc4910b0f22f9` |
| `SwiftMCP-1.7B-Q8_0.gguf` | `Q8_0` | `1.71 GB` | 8GB–16GB Desktop / Near-Lossless Sidecar | `9aae9f3e08461b2460358be66255592855075ba3a9539c5fa52f90231db43824` |
| `SwiftMCP-4B-Q4_K_M.gguf` | `Q4_K_M` | `2.33 GB` | 8GB–16GB Mac / Consumer GPU Sweet-Spot | `5bdde40c28cba5ee76215ff9ee9c94c8b7cdb739ca62add4d4f873c40359ff1c` |
| `SwiftMCP-4B-Q8_0.gguf` | `Q8_0` | `3.99 GB` | 16GB Apple Silicon / 8GB+ VRAM GPU | `489b2aa517bbccab64e67de14c209d4a5229678a6d26df4063592d5a2f39bd0f` |
| `SwiftMCP-8B-Q4_K_M.gguf` | `Q4_K_M` | `4.68 GB` | 16GB+ Workstation / Heavy 30-Tool MCP Flows | `549228047eb4c3c0581c6c74e52227886817c047e7f05e355b7d8cdad07f8146` |
| `SwiftMCP-8B-Q8_0.gguf` | `Q8_0` | `8.11 GB` | 24GB+ Apple Silicon / 12GB+ VRAM Server | `53496f90115dcee5ccde8eac1fcbb2f2a8e1679b6e74c2f8b0179f5ee3acea13` |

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
SWIFTMCP_BACKEND_URL="http://127.0.0.1:11434" SWIFTMCP_MODEL="hf.co/xiain/SwiftMCP-4B-GGUF:Q4_K_M" \
  uv run uvicorn serve.api_gateway:app --host 0.0.0.0 --port 8080

# Test via curl (standard OpenAI tools payload):
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "swiftmcp-4b",
  "messages": [{"role": "user", "content": "帮我给商城订单 ORD-9001 办个退款"}],
  "tools": [{"type": "function", "function": {"name": "orders__refund_order", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}, "reason": {"type": "string", "enum": ["damaged", "late_delivery"]}}, "required": ["order_id", "reason"]}}}]
}'
```
In **Dify** (`Settings -> Model Providers -> OpenAI-API-Compatible`) or **n8n** (`OpenAI Chat Model` attached to `AI Agent`), set Base URL to `http://localhost:8080/v1` and model to `swiftmcp-4b`.

### 3. Zero-LLM `<5ms` Deterministic CLI Validator (`--check`)
```bash
uv run swiftmcp --check --tools-file tools.json \
  --decision '{"action":"tool_call","tool_calls":[{"name":"github__list_pulls","arguments":{"owner":"vitejs","repo":"vite"}}]}'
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
    {"name": "github__list_pulls", "description": "List PRs", "parameters": {"type": "object", "properties": {"owner": {"type": "string"}, "repo": {"type": "string"}}, "required": ["owner", "repo"]}}
], [{"role": "user", "content": "List open PRs in vitejs/vite"}])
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
| `action` | `"tool_call" \| "clarify" \| "direct_reply"` | Mutually exclusive routing state |
| `tool_calls` | `[{"name": str, "arguments": object}]` | Non-empty iff `action == "tool_call"` |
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
@misc{swiftmcp2026,
  title  = {SwiftMCP: Zero-Hallucination Bilingual Local MCP and Agent Tool Routers with Deterministic Guardrail Self-Repair},
  author = {xiain},
  year   = {2026},
  url    = {https://github.com/2422725977/swift-mcp}
}
```
