---
license: apache-2.0
language:
- en
- zh
base_model:
- Qwen/Qwen3-4B-Instruct-2507
pipeline_tag: text-generation
library_name: peft
base_model_relation: adapter
datasets:
- Team-ACE/ToolACE
- argilla/apigen-function-calling
- MadeAgents/xlam-irrelevance-7.5k
- glaiveai/glaive-function-calling-v2
tags:
- mcp
- model-context-protocol
- function-calling
- tool-calling
- agent
- router
- guardrail
- dify
- n8n
- qwen3
- peft
- lora
- transformers
model-index:
- name: SwiftMCP-4B-LoRA
  results:
  - task:
      type: text-generation
      name: Function Calling & Tool Routing (BFCL v3 Stratified)
    dataset:
      name: Berkeley-Function-Calling-Leaderboard (BFCL-600)
      type: gorilla-llm/Berkeley-Function-Calling-Leaderboard
      split: test
    metrics:
    - name: BFCL-600 Overall Accuracy (System + 1-Shot Guardrail)
      type: accuracy
      value: 79.83
    - name: BFCL-600 Overall Accuracy (Standalone JSON)
      type: accuracy
      value: 80.67
    - name: BFCL AST Function-Call Accuracy
      type: accuracy
      value: 83.50
    - name: BFCL Irrelevance Abstention Accuracy
      type: accuracy
      value: 87.50
  - task:
      type: text-generation
      name: Live MCP Multi-Server Execution & Missing-Parameter Clarification
    dataset:
      name: SwiftMCP-Live-MCP-360 (180 EN + 180 ZH, 10 Mock MCP Servers)
      type: swiftmcp/live-mcp-360
      split: test
    metrics:
    - name: Live-MCP-360 Overall Accuracy
      type: accuracy
      value: 96.94
    - name: Live MCP Execution Equivalence (EX)
      type: accuracy
      value: 98.08
    - name: Chinese Cross-Lingual MCP Execution (ZH EX)
      type: accuracy
      value: 96.15
    - name: Same-Domain Namespace Collision Trap EX
      type: accuracy
      value: 100.00
    - name: Missing-Parameter Clarification F1
      type: f1
      value: 86.08
    - name: Strict JSON Contract Compliance
      type: accuracy
      value: 100.00
---

<div align="center">

# ⚡ SwiftMCP-4B-LoRA

**Zero-Hallucination Bilingual (EN/ZH) Local MCP & Agent Tool Router (`Apache-2.0`)**  
*256K Context Sweet-Spot Workhorse Tier · `<5ms` 4-Layer Deterministic Guardrail · 1-Shot Self-Repair · Missing-Parameter Clarification*

[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](https://opensource.org/licenses/Apache-2.0)
[![GitHub Repo](https://img.shields.io/badge/GitHub-2422725977/swift--mcp-181717?logo=github)](https://github.com/2422725977/swift-mcp)
[![Base Model](https://img.shields.io/badge/Base-Qwen3--4B--Instruct--2507-7c3aed)](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
[![Sibling Repo](https://img.shields.io/badge/GGUF%20Weights-SwiftMCP--4B--GGUF-2563eb)](https://huggingface.co/xiain/SwiftMCP-4B-GGUF)
[![Guardrail](https://img.shields.io/badge/4--Layer%20Guardrail-%3C0.1ms%20p50-10b981)](#guardrail-architecture)

**Family Matrix:** [`1.7B-GGUF`](https://huggingface.co/xiain/SwiftMCP-1.7B-GGUF) · [`1.7B-LoRA`](https://huggingface.co/xiain/SwiftMCP-1.7B-LoRA) · [`4B-GGUF`](https://huggingface.co/xiain/SwiftMCP-4B-GGUF) · [`4B-LoRA`](https://huggingface.co/xiain/SwiftMCP-4B-LoRA) · [`8B-GGUF`](https://huggingface.co/xiain/SwiftMCP-8B-GGUF) · [`8B-LoRA`](https://huggingface.co/xiain/SwiftMCP-8B-LoRA)

[Scorecard](#scorecard) · [中文概览](#zh-overview) · [Leaderboard](#leaderboard) · [Guardrail Architecture](#guardrail-architecture) · [Downloads & Quickstart](#quickstart) · [JSON Contract](#contract) · [Limitations](#limitations)

</div>

---

**SwiftMCP-4B-LoRA** (`RPO-DPO (rpo_alpha=0.50)`, Pareto Composite **`89.87`**) is part of the **SwiftMCP (`1.7B` · `4B` · `8B`)** pure `Qwen3` tool-routing model family fine-tuned from [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) (`100% Apache-2.0`, pure ChatML with zero `<think>` latency bloat).

Built specifically for **Dify**, **n8n**, **Ollama**, **`llama.cpp`**, and local **Model Context Protocol (MCP)** agents, SwiftMCP eliminates the four failure modes that break small local tool-calling models in production:
1. **Missing-Parameter Hallucinations**: Instead of inventing `"order_id": "12345"`, `"user@example.com"`, or destructive `"*"`, SwiftMCP transitions into `action="clarify"`, enumerates exact `missing_params`, and asks a concise follow-up in the user's language (**`86.08%` Clarify F1**, **`0.00%` placeholder leak**).
2. **Optional-Parameter Over-Refusal**: Trained on three-way contrastive boundary triplets so optional/defaulted fields never trigger unnecessary follow-up questions (**`1.92%` false refusal**).
3. **20–32 Concurrent MCP Schemas & Namespace Collisions**: Disambiguates overlapping tools across sibling servers (`github__` vs `gitlab__` vs `jira__`, `docker__` vs `k8s__`) with **`100.00%` namespace collision accuracy** and **`98.08%` Live-MCP execution accuracy (`EX`)**.
4. **Infinite Post-Tool Re-Execution Loops**: Natively terminates `role: "tool"` observation turns via `action="direct_reply"` while Layer 4 deterministically blocks duplicate `(tool, canonical_args)` calls.

---

<a id="scorecard"></a>
## 🎯 SwiftMCP-4B Scorecard vs. Upstream Base (`Qwen/Qwen3-4B-Instruct-2507`)

Evaluated across **`960` zero-leakage held-out test cases** (`600` official stratified **BFCL v3** prompts + `360` bilingual **SwiftMCP-Live-MCP-360** execution cases across 10 stateful mock MCP servers). Upstream base is evaluated fairly in **Track 1 (`NativeTool`)** using its native Qwen3 `<tool_call>` template:

| Benchmark Metric | **SwiftMCP-4B (+Guardrail+1Shot)** | SwiftMCP-4B (Standalone) | `Qwen/Qwen3-4B-Instruct-2507` (Track 1 Native) | Δ vs. Upstream Base |
| :--- | :---: | :---: | :---: | :---: |
| Live-MCP-360 Overall Accuracy | **96.94%** | 96.94% | 75.28% | **`+21.66%`** |
| Live-MCP Execution Equivalence (`EX`) | **98.08%** | 98.08% | 80.38% | **`+17.70%`** |
| English MCP Execution (`EN EX`) | **100.00%** | 100.00% | 80.77% | **`+19.23%`** |
| Chinese Cross-Lingual MCP (`ZH EX`) | **96.15%** | 96.15% | 80.00% | **`+16.15%`** |
| Same-Domain Namespace Trap `EX` | **100.00%** | 100.00% | 100.00% | `0.00%` |
| Missing-Parameter Clarification `F1` | **86.08%** | 86.08% | 9.52% | **`+76.56%`** |
| Exact `missing_params` Key Match | **85.00%** | 85.00% | 0.00% | **`+85.00%`** |
| BFCL-600 Official Stratified Overall | **79.83%** | 80.67% | 80.17% | `-0.34%` |
| BFCL Irrelevance Abstention Accuracy | **87.50%** | 89.17% | 86.67% | **`+0.83%`** |
| False Refusal Rate *(lower is better)* | **1.92%** | 1.92% | 2.31% | **`-0.39%`** |
| Placeholder Leak Rate *(lower is better)* | **0.00%** | 0.00% | 0.00% | `0.00%` |
| 4-Layer Guardrail Pass Rate | **100.00%** | 100.00% | 90.83% | **`+9.17%`** |

---

<a id="zh-overview"></a>
## 🇨🇳 简体中文核心概览与提分战报

**SwiftMCP-4B-LoRA** 基于 100% `Apache-2.0` 可商用的 [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) 微调并采用 **`RPO-DPO (rpo_alpha=0.50)`** 后训练对齐策略（综合帕累托得分 **`89.87`**），专为 **Dify**、**n8n**、**Ollama**、**`llama.cpp`** 与本地 **MCP 多服务智能体**打造（剥离 `<think>` 推理延迟，纯正 JSON 受限输出）：

- **Live-MCP-360 真实状态执行率 (`EX`)**：**`98.08%`**（中文指令跨语种映射英文 Schema 执行率 **`96.15%`**，同域命名空间冲突防串调 **`100.00%`**）
- **BFCL-600 官方分层基准**：系统级 **`79.83%`** / 单模型直出 **`80.67%`**（AST 函数调用准确率 **`83.50%`**，无关工具拒答率 **`87.50%`**）
- **缺必填参数主动追问 (`Clarify F1`)**：**`86.08%`**（相比原始底座暴涨 **`+76.56%`**，正常请求误拒率仅 **`1.92%`**，野生占位符泄漏率 **`0.00%`**）
- **配套开源网关与校验器**：搭配仓库内的 OpenAI `/v1/chat/completions` 守护网关（支持 `stream=True` SSE 流式 `tool_calls` 与 `<0.1ms` 四层确定性门禁无感 1-Shot 自修复），一行接入 Dify / n8n。完整源码见 **[GitHub: 2422725977/swift-mcp](https://github.com/2422725977/swift-mcp)**。

---

<a id="leaderboard"></a>
## 📊 Two-Track Fair Competitor Leaderboard (`1.7B` – `8B`)

> **Two-Track Fairness Protocol**: External specialists (`xLAM-2`, `Hammer2.1`) and upstream `Qwen3` bases are scored in **Track 1 (`NativeTool`)** using each model's official tool prompt and native output parser (`<tool_call>`, JSON array, or backtick JSON), never penalizing them as `0%` for not emitting SwiftMCP's JSON envelope.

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
<summary><b>🔬 Click to expand Post-Training Pareto Ablation (SFT vs. RPO-DPO vs. WARP vs. WARP80)</b></summary>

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

- **Why `WARP80` wins on `1.7B` while `RPO-DPO` wins on `4B` & `8B`**: On compact `1.7B` capacity, full DPO increases false refusal (`8.46%`), whereas spherical/linear weight-space interpolation **`WARP80` (`0.80 SFT + 0.20 DPO`)** preserves `98.85%` Live-MCP `EX` and `0.77%` false refusal while lifting `Clarify F1` to `62.07%`. On `4B` and `8B`, **`RPO-DPO` (`rpo_alpha=0.50`)** holds false refusal at `1.92%` / `0.00%` while boosting `BFCL-600` by `+3.50%` / `+4.84%` and `Clarify F1` to `86.08%` / `88.31%`.

</details>

---

<a id="guardrail-architecture"></a>
## 🛡️ `<5ms` 4-Layer Guardrail & Transparent 1-Shot Self-Repair

```mermaid
flowchart LR
    U["Dify / n8n / MCP Client (/v1/chat/completions)"] --> GW["SwiftMCP Router (Schema Constrained)"]
    GW --> ACT{{"action?"}}
    ACT -- "clarify / direct_reply" --> STOP["OpenAI finish_reason='stop' + x_swiftmcp.missing_params"]
    ACT -- "tool_call" --> L1["L1: Tool Whitelist + Fuzzy MCP Namespace Hint"]
    L1 --> L2["L2: fastjsonschema + Strict bool!=int + No Undeclared Keys"]
    L2 --> L3["L3: Context-Grounded Placeholder-Leak Gate"]
    L3 --> L4["L4: Mass-Wildcard ('*') & Turn-Scoped Duplicate Loop Gate"]
    L4 -- "Pass (<0.1ms warm p50)" --> OK["OpenAI finish_reason='tool_calls' (JSON / SSE)"]
    L1 & L2 & L3 & L4 -- "Fail (Attempt 1)" --> REP["Inject Exact Guardrail Error -> Transparent 1-Shot Repair"]
    REP --> GW
```

---

<a id="quickstart"></a>
## 🧩 PEFT LoRA Adapter Specifications

> Looking for ready-to-run `Q4_K_M` & `Q8_0` GGUF weights for **Ollama** or **`llama.cpp`**? Use the sibling repository **[`xiain/SwiftMCP-4B-GGUF`](https://huggingface.co/xiain/SwiftMCP-4B-GGUF)**.

| Property | Value |
| :--- | :--- |
| **Upstream Base Model** | [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) (`Apache-2.0`) |
| **Adapter Format** | Hugging Face `peft` (`adapter_model.safetensors` + bundled ChatML tokenizer) |
| **Selected Pareto Winner** | `RPO-DPO (rpo_alpha=0.50)` |
| **LoRA Rank / Alpha / Dropout** | `r = 64`, `lora_alpha = 128`, `lora_dropout = 0.0` |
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
    "Qwen/Qwen3-4B-Instruct-2507",
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
model = PeftModel.from_pretrained(base, "xiain/SwiftMCP-4B-LoRA")
model.eval()
tok = AutoTokenizer.from_pretrained("xiain/SwiftMCP-4B-LoRA")

tools = [
    {
        "name": "orders__refund_order",
        "description": "Issue an order refund",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "reason": {"type": "string", "enum": ["damaged", "late_delivery"]},
            },
            "required": ["order_id", "reason"],
        },
    }
]
msgs = build_router_messages(tools, [{"role": "user", "content": "帮我给商城订单 ORD-9001 办个退款"}])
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
merged.save_pretrained("./SwiftMCP-4B-merged")
tok.save_pretrained("./SwiftMCP-4B-merged")
```

---

<a id="contract"></a>
## 📐 Structured `RouterDecision` JSON Contract

Every SwiftMCP generation returns a single deterministic JSON object with zero `<think>` wrapper overhead:

```json
// 1. Valid Tool Call (single or parallel)
{
  "plan": "",
  "action": "tool_call",
  "tool_calls": [
    {"name": "github__list_pulls", "arguments": {"owner": "vitejs", "repo": "vite"}}
  ],
  "target_tool": "",
  "missing_params": [],
  "response": ""
}

// 2. Missing Required Parameter -> Explicit Clarification (EN / ZH)
{
  "plan": "Need required reason enum before refunding",
  "action": "clarify",
  "tool_calls": [],
  "target_tool": "orders__refund_order",
  "missing_params": ["reason"],
  "response": "请问订单 ORD-9001 的退款原因是什么？（可选：damaged / late_delivery）"
}
```

---

<a id="limitations"></a>
## ⚖️ Honest Trade-Offs, Limitations & Citation

- **Tool Router vs. Long-Form Essay Writer**: Optimized for fast deterministic routing, strict argument extraction, missing-parameter clarification, and loop termination rather than long-form creative prose. Configure `SWIFTMCP_FINAL_LLM_URL` in `serve/api_gateway.py` to hand off final post-tool prose synthesis to a larger chat model if needed.
- **Concurrent Schema Window**: Trained up to `3,072` tokens (~`30–35` simultaneous MCP tool definitions per turn). When attaching `100+` tools across many MCP servers, pre-filter candidate tools per domain or sub-agent.

```bibtex
@misc{swiftmcp2026,
  title  = {SwiftMCP: Zero-Hallucination Bilingual Local MCP and Agent Tool Routers with Deterministic Guardrail Self-Repair},
  author = {xiain},
  year   = {2026},
  url    = {https://github.com/2422725977/swift-mcp}
}
```
