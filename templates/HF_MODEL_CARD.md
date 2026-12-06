---
license: apache-2.0
language:
- en
- zh
base_model:
- __BASE_MODEL__
pipeline_tag: text-generation
__EXTRA_YAML_LINES__datasets:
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
__FORMAT_TAGS__model-index:
- name: __REPO_TITLE__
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
      value: __BFCL_SYS_ACC__
    - name: BFCL-600 Overall Accuracy (Standalone JSON)
      type: accuracy
      value: __BFCL_STD_ACC__
    - name: BFCL AST Function-Call Accuracy
      type: accuracy
      value: __BFCL_AST_ACC__
    - name: BFCL Irrelevance Abstention Accuracy
      type: accuracy
      value: __BFCL_IRREL_ACC__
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
      value: __LIVE_OVERALL_ACC__
    - name: Live MCP Execution Equivalence (EX)
      type: accuracy
      value: __LIVE_SYS_EX__
    - name: Chinese Cross-Lingual MCP Execution (ZH EX)
      type: accuracy
      value: __LIVE_ZH_EX__
    - name: Same-Domain Namespace Collision Trap EX
      type: accuracy
      value: __NAMESPACE_EX__
    - name: Missing-Parameter Clarification F1
      type: f1
      value: __CLARIFY_F1__
    - name: Strict JSON Contract Compliance
      type: accuracy
      value: __STRICT_JSON__
---

<div align="center">

# ⚡ __REPO_TITLE__

**Zero-Hallucination Bilingual (EN/ZH) Local MCP & Agent Tool Router (`Apache-2.0`)**  
*__TIER_SUBTITLE__ · `<5ms` 4-Layer Deterministic Guardrail · 1-Shot Self-Repair · Missing-Parameter Clarification*

[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](https://opensource.org/licenses/Apache-2.0)
[![GitHub Repo](https://img.shields.io/badge/GitHub-2422725977/swift--mcp-181717?logo=github)](https://github.com/2422725977/swift-mcp)
[![Base Model](https://img.shields.io/badge/Base-__BASE_BADGE__-7c3aed)](https://huggingface.co/__BASE_MODEL__)
[![Sibling Repo](https://img.shields.io/badge/__SIBLING_BADGE_LABEL__-__SIBLING_BADGE_VALUE__-2563eb)](https://huggingface.co/xiain/__SIBLING_REPO__)
[![Guardrail](https://img.shields.io/badge/4--Layer%20Guardrail-%3C0.1ms%20p50-10b981)](#guardrail-architecture)

**Family Matrix:** [`1.7B-GGUF`](https://huggingface.co/xiain/SwiftMCP-1.7B-GGUF) · [`1.7B-LoRA`](https://huggingface.co/xiain/SwiftMCP-1.7B-LoRA) · [`4B-GGUF`](https://huggingface.co/xiain/SwiftMCP-4B-GGUF) · [`4B-LoRA`](https://huggingface.co/xiain/SwiftMCP-4B-LoRA) · [`8B-GGUF`](https://huggingface.co/xiain/SwiftMCP-8B-GGUF) · [`8B-LoRA`](https://huggingface.co/xiain/SwiftMCP-8B-LoRA)

[Scorecard](#scorecard) · [中文概览](#zh-overview) · [Leaderboard](#leaderboard) · [Guardrail Architecture](#guardrail-architecture) · [Downloads & Quickstart](#quickstart) · [JSON Contract](#contract) · [Limitations](#limitations)

</div>

---

**__REPO_TITLE__** (`__WINNER_RECIPE__`, Pareto Composite **`__PARETO_SCORE__`**) is part of the **SwiftMCP (`1.7B` · `4B` · `8B`)** pure `Qwen3` tool-routing model family fine-tuned from [`__BASE_MODEL__`](https://huggingface.co/__BASE_MODEL__) (`100% Apache-2.0`, pure ChatML with zero `<think>` latency bloat).

Built specifically for **Dify**, **n8n**, **Ollama**, **`llama.cpp`**, and local **Model Context Protocol (MCP)** agents, SwiftMCP eliminates the four failure modes that break small local tool-calling models in production:
1. **Missing-Parameter Hallucinations**: Instead of inventing `"order_id": "12345"`, `"user@example.com"`, or destructive `"*"`, SwiftMCP transitions into `action="clarify"`, enumerates exact `missing_params`, and asks a concise follow-up in the user's language (**`__CLARIFY_F1__%` Clarify F1**, **`0.00%` placeholder leak**).
2. **Optional-Parameter Over-Refusal**: Trained on three-way contrastive boundary triplets so optional/defaulted fields never trigger unnecessary follow-up questions (**`__FALSE_REFUSAL__%` false refusal**).
3. **20–32 Concurrent MCP Schemas & Namespace Collisions**: Disambiguates overlapping tools across sibling servers (`github__` vs `gitlab__` vs `jira__`, `docker__` vs `k8s__`) with **`__NAMESPACE_EX__%` namespace collision accuracy** and **`__LIVE_SYS_EX__%` Live-MCP execution accuracy (`EX`)**.
4. **Infinite Post-Tool Re-Execution Loops**: Natively terminates `role: "tool"` observation turns via `action="direct_reply"` while Layer 4 deterministically blocks duplicate `(tool, canonical_args)` calls.

---

<a id="scorecard"></a>
## 🎯 __MODEL_LABEL__ Scorecard vs. Upstream Base (`__BASE_MODEL__`)

Evaluated across **`960` zero-leakage held-out test cases** (`600` official stratified **BFCL v3** prompts + `360` bilingual **SwiftMCP-Live-MCP-360** execution cases across 10 stateful mock MCP servers). Upstream base is evaluated fairly in **Track 1 (`NativeTool`)** using its native Qwen3 `<tool_call>` template:

__SCORECARD_TABLE__

---

<a id="zh-overview"></a>
## 🇨🇳 简体中文核心概览与提分战报

**__REPO_TITLE__** 基于 100% `Apache-2.0` 可商用的 [`__BASE_MODEL__`](https://huggingface.co/__BASE_MODEL__) 微调并采用 **`__WINNER_RECIPE__`** 后训练对齐策略（综合帕累托得分 **`__PARETO_SCORE__`**），专为 **Dify**、**n8n**、**Ollama**、**`llama.cpp`** 与本地 **MCP 多服务智能体**打造（剥离 `<think>` 推理延迟，纯正 JSON 受限输出）：

- **Live-MCP-360 真实状态执行率 (`EX`)**：**`__LIVE_SYS_EX__%`**（中文指令跨语种映射英文 Schema 执行率 **`__LIVE_ZH_EX__%`**，同域命名空间冲突防串调 **`__NAMESPACE_EX__%`**）
- **BFCL-600 官方分层基准**：系统级 **`__BFCL_SYS_ACC__%`** / 单模型直出 **`__BFCL_STD_ACC__%`**（AST 函数调用准确率 **`__BFCL_AST_ACC__%`**，无关工具拒答率 **`__BFCL_IRREL_ACC__%`**）
- **缺必填参数主动追问 (`Clarify F1`)**：**`__CLARIFY_F1__%`**（相比原始底座暴涨 **`__DELTA_CLARIFY__`**，正常请求误拒率仅 **`__FALSE_REFUSAL__%`**，野生占位符泄漏率 **`0.00%`**）
- **配套开源网关与校验器**：搭配仓库内的 OpenAI `/v1/chat/completions` 守护网关（支持 `stream=True` SSE 流式 `tool_calls` 与 `<0.1ms` 四层确定性门禁无感 1-Shot 自修复），一行接入 Dify / n8n。完整源码见 **[GitHub: 2422725977/swift-mcp](https://github.com/2422725977/swift-mcp)**。

---

<a id="leaderboard"></a>
## 📊 Two-Track Fair Competitor Leaderboard (`1.7B` – `8B`)

> **Two-Track Fairness Protocol**: External specialists (`xLAM-2`, `Hammer2.1`) and upstream `Qwen3` bases are scored in **Track 1 (`NativeTool`)** using each model's official tool prompt and native output parser (`<tool_call>`, JSON array, or backtick JSON), never penalizing them as `0%` for not emitting SwiftMCP's JSON envelope.

__LEADERBOARD_TABLE__

<details>
<summary><b>🔬 Click to expand Post-Training Pareto Ablation (SFT vs. RPO-DPO vs. WARP vs. WARP80)</b></summary>

__PARETO_TABLE__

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
__ARTIFACT_AND_QUICKSTART_BLOCK__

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
