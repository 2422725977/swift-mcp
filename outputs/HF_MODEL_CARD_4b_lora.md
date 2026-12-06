---
license: apache-2.0
language:
- en
- zh
base_model:
- Qwen/Qwen3-4B-Instruct-2507
pipeline_tag: text-generation
library_name: peft
datasets:
- Team-ACE/ToolACE
- argilla/apigen-function-calling
- MadeAgents/xlam-irrelevance-7.5k
- glaiveai/glaive-function-calling-v2
tags:
- mcp
- function-calling
- tool-calling
- agent
- router
- dify
- n8n
- qwen3
- peft
- lora
- llama-cpp
- ollama
model-index:
- name: SwiftMCP-4B
  results:
  - task:
      type: text-generation
      name: Function Calling & Tool Routing (BFCL v3 Stratified)
    dataset:
      name: Berkeley-Function-Calling-Leaderboard (BFCL-600)
      type: gorilla-llm/Berkeley-Function-Calling-Leaderboard
      split: test
    metrics:
    - name: BFCL Overall Accuracy (System + 1-Shot Guardrail)
      type: accuracy
      value: 79.83
    - name: BFCL AST Call Accuracy
      type: accuracy
      value: 83.50
    - name: BFCL Irrelevance Abstention Accuracy
      type: accuracy
      value: 87.50
  - task:
      type: text-generation
      name: Live MCP Multi-Server Execution & Missing-Parameter Clarification
    dataset:
      name: SwiftMCP-Live-MCP-360 (EN + ZH)
      type: swiftmcp/live-mcp-360
      split: test
    metrics:
    - name: Live MCP Execution Accuracy (System + 1-Shot Guardrail)
      type: accuracy
      value: 98.08
    - name: Chinese Cross-Lingual MCP Execution Accuracy
      type: accuracy
      value: 96.15
    - name: Missing-Parameter Clarification F1
      type: f1
      value: 86.08
    - name: Strict JSON Contract Compliance
      type: accuracy
      value: 100.00
---

<div align="center">

# ⚡ SwiftMCP-4B

**Zero-Hallucination Bilingual Local MCP & Agent Tool Router (`Apache-2.0`) with `<5ms` 4-Layer Deterministic Guardrail, 1-Shot Self-Repair & Missing-Parameter Clarification**

[![GitHub Repo](https://img.shields.io/badge/GitHub-2422725977/swift--mcp-181717?logo=github)](https://github.com/2422725977/swift-mcp)
[![1.7B GGUF](https://img.shields.io/badge/%F0%9F%A4%97%201.7B-SwiftMCP--1.7B--GGUF-yellow)](https://huggingface.co/xiain/SwiftMCP-1.7B-GGUF)
[![4B GGUF](https://img.shields.io/badge/%F0%9F%A4%97%204B-SwiftMCP--4B--GGUF-orange)](https://huggingface.co/xiain/SwiftMCP-4B-GGUF)
[![8B GGUF](https://img.shields.io/badge/%F0%9F%A4%97%208B-SwiftMCP--8B--GGUF-red)](https://huggingface.co/xiain/SwiftMCP-8B-GGUF)
[![Base Model](https://img.shields.io/badge/Base-Qwen3--4B--Instruct--2507-purple)](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)

</div>

**SwiftMCP-4B** is part of the **SwiftMCP (1.7B / 4B / 8B)** pure `Qwen3` router family fine-tuned from [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) (`Apache-2.0`, pure ChatML with zero `<think>` latency overhead) for **Dify**, **n8n**, and local **MCP (Model Context Protocol)** agents. It unifies **67% accurate single/parallel/multi-turn tool routing**, **18% 1-shot deterministic error self-repair**, and **15% missing-parameter clarification (`missing_params`) & tool-irrelevance abstention** inside one compact weight set.

<details>
<summary><b>🇨🇳 点击展开简体中文说明与性能概览 (Simplified Chinese Overview)</b></summary>

### 为什么选择 SwiftMCP-4B？
在 **Dify / n8n / 本地 MCP Agent** 中运行小参数模型时，最致命的问题不是 JSON 语法错误，而是**缺必填参数时瞎编 `"12345"` / `"example.com"`、挂载 20+ 个 MCP 工具时串调近义函数、以及中文口语指令映射英文 Schema 掉参**。

**SwiftMCP-4B** 基于 100% `Apache-2.0` 可商用的 [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) 打造（剥离 `<think>` 冗余延迟），配合 **`<5ms` 四层确定性门禁 + OpenAI `/v1/chat/completions` 兼容守护网关**，开箱即用解决幻觉调用问题：

- **BFCL-600 官方分层基准总准确率**：**79.83%**（AST 调用准确率 **83.50%**，无关工具拒答 **87.50%**）
- **Live-MCP-360 真实状态执行准确率 (`EX`)**：**98.08%**（中文跨语种 `ZH EX` **96.15%**）
- **缺参追问 `Clarify F1`**：**86.08%**（误拒率仅 **1.92%**，占位符泄漏率 **0.00%**）

```bash
ollama run hf.co/xiain/SwiftMCP-4B-GGUF:Q4_K_M
ollama run hf.co/xiain/SwiftMCP-4B-GGUF:Q8_0
```

完整 Dify / n8n 守护网关、`swiftmcp --check` 零模型校验器与训练评测代码详见 GitHub：**[https://github.com/2422725977/swift-mcp](https://github.com/2422725977/swift-mcp)**。

</details>

---

## 📊 Tri-Size & Two-Track Competitor Summary

| Rank | Model / System | Eval Track | BFCL-600 Overall | Live-MCP-360 Overall | Live-MCP `EX` | Chinese `ZH EX` | Clarify `F1` | False Refusal | Strict JSON % | `bs=1` `p50` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 #1  **SwiftMCP-8B (+Guardrail+1Shot)** | Track 2 (`System`) | **81.17%** | **97.50%** | **100.00%** | **100.00%** | **88.31%** | 0.00% | 100.00% | 9117 ms (T4) |
| 🥈 #2  **SwiftMCP-8B (Standalone)** | Track 2 (`JSON`) | 80.67% | 97.50% | 100.00% | 100.00% | 88.31% | 0.00% | 100.00% | 9117 ms (T4) |
| 🥉 #3  **SwiftMCP-4B (Standalone)** | Track 2 (`JSON`) | 80.67% | 96.94% | 98.08% | 96.15% | 86.08% | 1.92% | 100.00% | 7162 ms (T4) |
| #4  **SwiftMCP-4B (+Guardrail+1Shot)** | Track 2 (`System`) | **79.83%** | **96.94%** | **98.08%** | **96.15%** | **86.08%** | 1.92% | 100.00% | 7162 ms (T4) |
| #5  **SwiftMCP-1.7B (+Guardrail+1Shot)** | Track 2 (`System`) | **71.67%** | **92.78%** | **98.85%** | **99.23%** | **62.07%** | 0.77% | 99.72% | 3486 ms (T4) |
| #6  **SwiftMCP-1.7B (Standalone)** | Track 2 (`JSON`) | 71.33% | 93.06% | 98.85% | 99.23% | 62.07% | 0.77% | 99.44% | 3486 ms (T4) |
| #7  `MadeAgents Hammer2.1-3B` | Track 1 (`NativeTool`) | 77.33% | 80.83% | 80.38% | 79.23% | 70.97% *(T2: 0.0%)* | 15.00% | 86.94% *(T2)* | 1161 ms (A100) |
| #8  `Salesforce Llama-xLAM-2-8B-fc-r` | Track 1 (`NativeTool`) | 80.00% | 76.67% | 82.69% | 83.08% | 13.95% *(T2: 0.0%)* | 0.38% | 61.67% *(T2)* | 946 ms (A100) |
| #9  `Qwen3-8B (Base)` | Track 1 (`NativeTool`) | 78.67% | 76.94% | 83.46% | 83.08% | 0.00% *(T2: 20.8%)* | 0.00% | 100.00% *(T2)* | 1566 ms (A100) |
| #10  `Qwen3-4B-Instruct-2507 (Base)` | Track 1 (`NativeTool`) | 80.17% | 75.28% | 80.38% | 80.00% | 9.52% *(T2: 40.0%)* | 2.31% | 100.00% *(T2)* | 1407 ms (A100) |
| #11  `Qwen3-1.7B (Base)` | Track 1 (`NativeTool`) | 76.67% | 77.50% | 83.46% | 82.31% | 9.52% *(T2: 0.0%)* | 3.46% | 97.22% *(T2)* | 1029 ms (A100) |
| #12  `Salesforce xLAM-2-3B-fc-r` | Track 1 (`NativeTool`) | 72.00% | 75.56% | 78.85% | 76.15% | 29.79% *(T2: 22.9%)* | 11.15% | 11.67% *(T2)* | 1145 ms (A100) |

---

## 📦 GGUF Quantizations & Verified SHA-256 Checksums

| File | Quantization | Size (GB) | Recommended Hardware | SHA-256 |
| :--- | :---: | :---: | :--- | :--- |
| `SwiftMCP-4B-Q4_K_M.gguf` | `Q4_K_M` | `2.33 GB` | 8GB–16GB Mac / Consumer GPU Sweet-Spot | `5bdde40c28cba5ee76215ff9ee9c94c8b7cdb739ca62add4d4f873c40359ff1c` |
| `SwiftMCP-4B-Q8_0.gguf` | `Q8_0` | `3.99 GB` | 16GB Apple Silicon / 8GB+ VRAM GPU | `489b2aa517bbccab64e67de14c209d4a5229678a6d26df4063592d5a2f39bd0f` |

---

## 🚀 Quickstart (Ollama & Dify / n8n Gateway)

```bash
# 1. Run directly with Ollama
ollama run hf.co/xiain/SwiftMCP-4B-GGUF:Q4_K_M

# 2. Launch Drop-In OpenAI-Compatible Guardrail Proxy for Dify / n8n
git clone https://github.com/2422725977/swift-mcp.git && cd swift-mcp
uv sync
SWIFTMCP_MODEL="hf.co/xiain/SwiftMCP-4B-GGUF:Q4_K_M" uv run uvicorn serve.api_gateway:app --port 8080
```

Point Dify (`OpenAI-API-Compatible`) or n8n (`OpenAI Chat Model` + `AI Agent`) to `http://localhost:8080/v1` — the gateway enforces `<5ms` four-layer schema/whitelist/placeholder checks and executes transparent 1-shot self-repair automatically.

---

## ⚖️ Honest Trade-Offs & Limitations

- **Routing & Parameter Extraction Specialist**: Optimized for deterministic MCP tool routing, missing-argument clarification, and concise post-tool loop termination rather than long-form creative writing or multi-page essay generation (use `SWIFTMCP_FINAL_LLM_URL` in sidecar mode to hand off long prose synthesis to a larger chat model).
- **Schema Context Budget**: Trained up to `3,072` tokens (~30–35 concurrent MCP tools per turn); when mounting 100+ tools, pre-filter candidate MCP servers by domain or use `SwiftMCP-4B` / `SwiftMCP-8B`.
