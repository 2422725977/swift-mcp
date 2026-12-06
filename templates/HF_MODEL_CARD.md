---
license: apache-2.0
language:
- en
- zh
base_model:
- __BASE_MODEL__
pipeline_tag: text-generation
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
- gguf
- llama-cpp
- ollama
model-index:
- name: __MODEL_LABEL__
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
      value: __BFCL_SYS_ACC__
    - name: BFCL AST Call Accuracy
      type: accuracy
      value: __BFCL_AST_ACC__
    - name: BFCL Irrelevance Abstention Accuracy
      type: accuracy
      value: __BFCL_IRREL_ACC__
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
      value: __LIVE_SYS_EX__
    - name: Chinese Cross-Lingual MCP Execution Accuracy
      type: accuracy
      value: __LIVE_ZH_EX__
    - name: Missing-Parameter Clarification F1
      type: f1
      value: __CLARIFY_F1__
    - name: Strict JSON Contract Compliance
      type: accuracy
      value: __STRICT_JSON__
---

<div align="center">

# ⚡ __MODEL_LABEL__

**Zero-Hallucination Bilingual Local MCP & Agent Tool Router (`Apache-2.0`) with `<5ms` 4-Layer Deterministic Guardrail, 1-Shot Self-Repair & Missing-Parameter Clarification**

[![GitHub Repo](https://img.shields.io/badge/GitHub-2422725977/swift--mcp-181717?logo=github)](https://github.com/2422725977/swift-mcp)
[![1.7B GGUF](https://img.shields.io/badge/%F0%9F%A4%97%201.7B-SwiftMCP--1.7B--GGUF-yellow)](https://huggingface.co/xiain/SwiftMCP-1.7B-GGUF)
[![4B GGUF](https://img.shields.io/badge/%F0%9F%A4%97%204B-SwiftMCP--4B--GGUF-orange)](https://huggingface.co/xiain/SwiftMCP-4B-GGUF)
[![8B GGUF](https://img.shields.io/badge/%F0%9F%A4%97%208B-SwiftMCP--8B--GGUF-red)](https://huggingface.co/xiain/SwiftMCP-8B-GGUF)
[![Base Model](https://img.shields.io/badge/Base-__BASE_BADGE__-purple)](https://huggingface.co/__BASE_MODEL__)

</div>

**__MODEL_LABEL__** is part of the **SwiftMCP (1.7B / 4B / 8B)** pure `Qwen3` router family fine-tuned from [`__BASE_MODEL__`](https://huggingface.co/__BASE_MODEL__) (`Apache-2.0`, pure ChatML with zero `<think>` latency overhead) for **Dify**, **n8n**, and local **MCP (Model Context Protocol)** agents. It unifies **67% accurate single/parallel/multi-turn tool routing**, **18% 1-shot deterministic error self-repair**, and **15% missing-parameter clarification (`missing_params`) & tool-irrelevance abstention** inside one compact weight set.

<details>
<summary><b>🇨🇳 点击展开简体中文说明与性能概览 (Simplified Chinese Overview)</b></summary>

### 为什么选择 __MODEL_LABEL__？
在 **Dify / n8n / 本地 MCP Agent** 中运行小参数模型时，最致命的问题不是 JSON 语法错误，而是**缺必填参数时瞎编 `"12345"` / `"example.com"`、挂载 20+ 个 MCP 工具时串调近义函数、以及中文口语指令映射英文 Schema 掉参**。

**__MODEL_LABEL__** 基于 100% `Apache-2.0` 可商用的 [`__BASE_MODEL__`](https://huggingface.co/__BASE_MODEL__) 打造（剥离 `<think>` 冗余延迟），配合 **`<5ms` 四层确定性门禁 + OpenAI `/v1/chat/completions` 兼容守护网关**，开箱即用解决幻觉调用问题：

- **BFCL-600 官方分层基准总准确率**：**__BFCL_SYS_ACC__%**（AST 调用准确率 **__BFCL_AST_ACC__%**，无关工具拒答 **__BFCL_IRREL_ACC__%**）
- **Live-MCP-360 真实状态执行准确率 (`EX`)**：**__LIVE_SYS_EX__%**（中文跨语种 `ZH EX` **__LIVE_ZH_EX__%**）
- **缺参追问 `Clarify F1`**：**__CLARIFY_F1__%**（误拒率仅 **__FALSE_REFUSAL__%**，占位符泄漏率 **__PLACEHOLDER_LEAK__%**）

```bash
ollama run hf.co/xiain/__MODEL_LABEL__-GGUF:Q4_K_M
ollama run hf.co/xiain/__MODEL_LABEL__-GGUF:Q8_0
```

完整 Dify / n8n 守护网关、`swiftmcp --check` 零模型校验器与训练评测代码详见 GitHub：**[https://github.com/2422725977/swift-mcp](https://github.com/2422725977/swift-mcp)**。

</details>

---

## 📊 Tri-Size & Two-Track Competitor Summary

__LEADERBOARD_TABLE__

---

## 📦 GGUF Quantizations & Verified SHA-256 Checksums

| File | Quantization | Size (GB) | Recommended Hardware | SHA-256 |
| :--- | :---: | :---: | :--- | :--- |
__CHECKSUM_ROWS__

---

## 🚀 Quickstart (Ollama & Dify / n8n Gateway)

```bash
# 1. Run directly with Ollama
ollama run hf.co/xiain/__MODEL_LABEL__-GGUF:Q4_K_M

# 2. Launch Drop-In OpenAI-Compatible Guardrail Proxy for Dify / n8n
git clone https://github.com/2422725977/swift-mcp.git && cd swift-mcp
uv sync
SWIFTMCP_MODEL="hf.co/xiain/__MODEL_LABEL__-GGUF:Q4_K_M" uv run uvicorn serve.api_gateway:app --port 8080
```

Point Dify (`OpenAI-API-Compatible`) or n8n (`OpenAI Chat Model` + `AI Agent`) to `http://localhost:8080/v1` — the gateway enforces `<5ms` four-layer schema/whitelist/placeholder checks and executes transparent 1-shot self-repair automatically.

---

## ⚖️ Honest Trade-Offs & Limitations

- **Routing & Parameter Extraction Specialist**: Optimized for deterministic MCP tool routing, missing-argument clarification, and concise post-tool loop termination rather than long-form creative writing or multi-page essay generation (use `SWIFTMCP_FINAL_LLM_URL` in sidecar mode to hand off long prose synthesis to a larger chat model).
- **Schema Context Budget**: Trained up to `3,072` tokens (~30–35 concurrent MCP tools per turn); when mounting 100+ tools, pre-filter candidate MCP servers by domain or use `SwiftMCP-4B` / `SwiftMCP-8B`.
