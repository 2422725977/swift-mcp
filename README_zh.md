<div align="center">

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
| **1. 缺失必填参数**（*“帮我把刚才挂掉的容器重启一下”*） | 强行编造 `"container_id": "12345"` 或 `"*"` → 线上误操作报错 | **显式进入 `clarify` 追问态**：精准输出 `target_tool` + `missing_params` 并用中文追问（4B `86.08%` / 8B `88.31%` F1） |
| **2. 可选参数 / 默认值未提及**（如 `state="open"` 已有默认值） | 过度敏感、连可选参数也停下来瞎追问 | **三向对比边界对齐**：4B 正常请求误拒率仅 **`1.92%`** |
| **3. 20–32 个 MCP 工具同屏与近义冲突**（`github__` vs `gitlab__` vs `jira__`） | 串调同名工具或编造 Schema 之外的野生字段 | **高噪 MCP 工具池训练 + 模糊命名空间提示 1-Shot 自修**（Live-MCP 真实执行率 8B `100.00%` / 4B `98.08%` / 1.7B `98.85%`） |
| **4. Dify / n8n 工具执行后回跳（`role: "tool"`）** | 收到工具结果后反复重复发起同参调用陷入死循环 | **原生收敛终止训练 + 第 4 层同参重复调用门禁拦截**（`0%` 死循环） |

---

<a id="architecture"></a>
## 🛡️ `<5ms` 四层确定性门禁与守护网关架构

```mermaid
flowchart LR
    U["Dify / n8n / MCP 客户端 (/v1/chat/completions)"] --> GW["SwiftMCP 守护网关 (JSON Schema 受限解码)"]
    GW --> ACT{"判定动作 action?"}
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

| 排名 | 模型 / 系统 | 评测轨道 | BFCL-600 总分 | Live-MCP-360 总分 | Live-MCP `EX` | 中文 `ZH EX` | 缺参追问 `F1` | 误拒率 | 严格契约率 | 单并发 `p50` |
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
<summary><b>🔬 点击展开后训练帕累托消融实验（SFT vs. RPO-DPO vs. WARP）与指标说明</b></summary>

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
| `SwiftMCP-1.7B-Q4_K_M.gguf` | `Q4_K_M` | `1.03 GB` | 8GB Laptop / Resident Sidecar (<1.2 GB RAM) | `b85fda5933f6012c88865589237d56503650463190d130fcd3abc4910b0f22f9` |
| `SwiftMCP-1.7B-Q8_0.gguf` | `Q8_0` | `1.71 GB` | 8GB–16GB Desktop / Near-Lossless Sidecar | `9aae9f3e08461b2460358be66255592855075ba3a9539c5fa52f90231db43824` |
| `SwiftMCP-4B-Q4_K_M.gguf` | `Q4_K_M` | `2.33 GB` | 8GB–16GB Mac / Consumer GPU Sweet-Spot | `5bdde40c28cba5ee76215ff9ee9c94c8b7cdb739ca62add4d4f873c40359ff1c` |
| `SwiftMCP-4B-Q8_0.gguf` | `Q8_0` | `3.99 GB` | 16GB Apple Silicon / 8GB+ VRAM GPU | `489b2aa517bbccab64e67de14c209d4a5229678a6d26df4063592d5a2f39bd0f` |
| `SwiftMCP-8B-Q4_K_M.gguf` | `Q4_K_M` | `4.68 GB` | 16GB+ Workstation / Heavy 30-Tool MCP Flows | `549228047eb4c3c0581c6c74e52227886817c047e7f05e355b7d8cdad07f8146` |
| `SwiftMCP-8B-Q8_0.gguf` | `Q8_0` | `8.11 GB` | 24GB+ Apple Silicon / 12GB+ VRAM Server | `53496f90115dcee5ccde8eac1fcbb2f2a8e1679b6e74c2f8b0179f5ee3acea13` |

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
SWIFTMCP_BACKEND_URL="http://127.0.0.1:11434" SWIFTMCP_MODEL="hf.co/xiain/SwiftMCP-4B-GGUF:Q4_K_M" \
  uv run uvicorn serve.api_gateway:app --host 0.0.0.0 --port 8080
```
在 **Dify**（`模型供应商 -> OpenAI-API-Compatible`）或 **n8n**（`AI Agent` 挂载 `OpenAI Chat Model`）中将 API Base URL 填为 `http://localhost:8080/v1`，模型名填 `swiftmcp-4b` 即可获得 `<5ms` 四层门禁与报错自动重修能力。

### 3. 零模型 `<5ms` 命令行静态门禁（`swiftmcp --check`）
```bash
uv run swiftmcp --check --tools-file tools.json \
  --decision '{"action":"tool_call","tool_calls":[{"name":"github__list_pulls","arguments":{"owner":"vitejs","repo":"vite"}}]}'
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
    {"name": "github__list_pulls", "description": "List PRs", "parameters": {"type": "object", "properties": {"owner": {"type": "string"}, "repo": {"type": "string"}}, "required": ["owner", "repo"]}}
], [{"role": "user", "content": "帮我列出 vitejs/vite 仓库的 PR"}])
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
| `action` | `"tool_call" \| "clarify" \| "direct_reply"` | 三态互斥路由决策 |
| `tool_calls` | `[{"name": str, "arguments": object}]` | 仅当 `action == "tool_call"` 时非空 |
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
@misc{swiftmcp2026,
  title  = {SwiftMCP: Zero-Hallucination Bilingual Local MCP and Agent Tool Routers with Deterministic Guardrail Self-Repair},
  author = {xiain},
  year   = {2026},
  url    = {https://github.com/2422725977/swift-mcp}
}
```
