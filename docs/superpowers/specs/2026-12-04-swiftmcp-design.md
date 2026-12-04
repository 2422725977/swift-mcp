# SwiftMCP-1.7B, SwiftMCP-4B & SwiftMCP-8B Technical Design Document

**Date**: 2026-12-04  
**Status**: Approved  
**Project Directory**: `/Users/xi/.gemini/antigravity/scratch/swift-mcp`  
**GitHub Repository**: `2422725977/swift-mcp`  
**Hugging Face Artifacts**:
- `xiain/SwiftMCP-1.7B-GGUF` (`Q8_0`, `Q4_K_M`), `xiain/SwiftMCP-1.7B-LoRA` (Upstream Base: `Qwen/Qwen3-1.7B`, Apache-2.0)
- `xiain/SwiftMCP-4B-GGUF` (`Q8_0`, `Q4_K_M`), `xiain/SwiftMCP-4B-LoRA` (Upstream Base: `Qwen/Qwen3-4B-Instruct-2507`, Apache-2.0)
- `xiain/SwiftMCP-8B-GGUF` (`Q8_0`, `Q4_K_M`), `xiain/SwiftMCP-8B-LoRA` (Upstream Base: `Qwen/Qwen3-8B`, Apache-2.0)

---

## 1. Intent and Why

Workflow orchestration platforms (**Dify**, **n8n**) and local **MCP (Model Context Protocol)** agent runtimes increasingly rely on small local models (`1.5B–7B`) via Ollama or `llama.cpp`. In production, raw local tool-calling models fail in four predictable ways:

1. **Missing-parameter slot hallucination & placeholder leaks**: When a user omits required parameters (*"帮我重启刚才那个挂掉的容器"*, *"Book a flight to Shanghai tomorrow"* without origin), small models invent dummy values (`"container_id": "12345"`, `"origin": "Beijing"`, `"email": "user@example.com"`, `"path": "/path/to/file"`) or destructive wildcards (`"*"`), triggering silent mis-execution instead of asking for clarification.
2. **MCP tool-bloat degradation & namespace confusion**: Mounting 3–5 MCP servers simultaneously exposes `20–35` tool schemas with overlapping names (`github__create_issue` vs. `jira__create_issue`, `docker__stop_container` vs. `k8s__delete_pod`). Models trained on 1–3 candidate tools drop required fields, invent nonexistent functions, or route to the wrong server.
3. **Chinese prompt to English MCP Schema gap**: Public function-calling datasets (`xLAM`, `ToolACE`, `Glaive`) are `>98%` English, whereas Chinese Dify/n8n teams predominantly write colloquial Chinese instructions against English MCP JSON Schemas and expect natural Chinese follow-up questions when parameters are missing.
4. **License lock-in & missing deterministic repair loop**: Leading 3B–8B open-weight function-calling specialists (`Salesforce/xLAM-2-3b-fc-r`, `Llama-xLAM-2-8b-fc-r`, `MadeAgents/Hammer2.1-3b/7b`, `Qwen2.5-3B-Instruct`) carry non-commercial licenses (`CC-BY-NC-4.0` / Research) and lack a `<5ms` pre-execution parameter/whitelist verifier + transparent 1-shot self-repair gateway for Dify/n8n.

**SwiftMCP** solves all four problems as a **100% Apache-2.0 tri-size pure `Qwen3` local MCP & Agent Router family** (`SwiftMCP-1.7B` resident sidecar + `SwiftMCP-4B` 256K-context sweet-spot + `SwiftMCP-8B` heavy multi-server flagship), combining a **3-in-1 single-weight contract** (`67%` accurate tool routing + `18%` 1-shot deterministic self-repair + `15%` explicit missing-param clarification & out-of-scope abstention) with a **`<5ms` four-layer deterministic Python guardrail** and a drop-in **OpenAI-compatible `/v1/chat/completions` FastAPI gateway** for Dify and n8n.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Tri-Size Pure `Qwen3` Same-Tokenizer `Apache-2.0` Model Matrix**:
   - **`SwiftMCP-1.7B`** (`Qwen/Qwen3-1.7B`, pure ChatML with `<think>` suppressed, `~1.05 GB Q4_K_M`): Ultra-low-latency resident router sidecar for `8GB–16GB` laptops already running a primary chat/coding model.
   - **`SwiftMCP-4B`** (`Qwen/Qwen3-4B-Instruct-2507`, native non-`<think>` `256K` context, `~2.35 GB Q4_K_M`): Mainstream standalone router capable of holding `30+` complex nested MCP tool schemas with sweet-spot latency/accuracy.
   - **`SwiftMCP-8B`** (`Qwen/Qwen3-8B`, pure ChatML with `<think>` suppressed, `~5.03 GB Q4_K_M`): Heavy-duty workstation/server flagship delivering maximum parameter capacity on deep nested schemas and multi-step parallel orchestration.
   - Shared `Qwen3ForCausalLM` tokenizer (`151,936` vocab), unified prompt/JSON contract, and shared pre-tokenized verification pipeline.
2. **3-in-1 Multi-Task Routing Bundle (`67%` Call / `18%` 1-Shot Repair / `15%` Clarification & Abstention)**:
   - **~67% Tool Routing**: Single-tool calls, parallel multi-tool calls (`len(tool_calls) >= 2`), multi-turn context-inherited slot extraction, high-noise MCP pools (`15–35` tools with `server__tool` namespaces), and bilingual EN + ZH cross-lingual routing.
   - **~18% 1-Shot Deterministic Self-Repair**: Given `(failed_output_json + exact_guardrail_error)`, fix invalid enum/type values, undeclared extra keys, near-synonym tool names, or placeholder leaks in a single retry.
   - **~15% Two-State Explicit Abstention (`clarify` ~9% + `direct_reply` ~6%) with Three-Way Contrastive Balance**:
     - `action = "clarify"`: Target tool exists in whitelist, but one or more `required` parameters (without schema `"default"` and absent from conversation history) are missing -> output exact `target_tool`, `missing_params` list, and concise EN/ZH clarification question in `response`.
     - `action = "direct_reply"`: Chitchat or capability absent from active tool whitelist -> abstain cleanly (`tool_calls: []`, `missing_params: []`) with a concise helpful `response`.
3. **`<5ms` Four-Layer Deterministic Guardrail (`src/swiftmcp/guardrail.py`)**:
   - **Layer 1 — Tool Whitelist & MCP Namespace Verifier**: Verifies every called tool `name` exists in the active manifest; returns fuzzy closest-tool hints (e.g., `Unknown tool 'create_issue'; did you mean 'github__create_issue'?`) for 1-shot repair.
   - **Layer 2 — Strict Pre-Compiled JSON Schema & Undeclared-Key Check**: Validates `required`, strict Python `type` (`bool` rejected for `integer`/`number`), `enum`, `pattern`, `minimum`/`maximum`, `minItems`/`maxItems`, and nested `object`/`array` via `fastjsonschema` / `jsonschema`, while enforcing **strict undeclared-property rejection** (`additionalProperties: false` applied by default unless the tool schema explicitly permits arbitrary keys).
   - **Layer 3 — Context-Grounded Placeholder-Leak Gate**: Flags invented placeholder literals (`TODO`, `TBD`, `<...>`, `{...}`, `your_...`, `path/to/...`, `example.com`, `user@example.com`, `dummy`, `placeholder`, `unknown`, `12345`, `123456`, `000000`) **if and only if** the value appears neither in the user/conversation messages nor in the tool schema's documented `default`/`enum`.
   - **Layer 4 — Unrequested Mass-Action & Duplicate-Loop Gate**: On mutating/destructive tools (`delete*`, `remove*`, `drop*`, `purge*`, `terminate*`, `kill*`, `revoke*`, `wipe*`, `stop*`), blocks mass wildcards (`"*"`, `"all"`, `"/*"`, or unrequested `force=True`) unless explicit universal/force quantifiers (`all`, `every`, `*`, `force`, `全部`, `所有`, `清空`, `强制`) occur in the user prompt. **[Builder Call]** Also blocks exact duplicate `(name, canonical_arguments)` tool calls that have already succeeded in the current turn's `role: "tool"` observation history, preventing infinite agent re-execution loops in Dify/n8n.
4. **Drop-In Dify / n8n OpenAI-Compatible Guardrail Gateway (`serve/api_gateway.py`) + Ollama `Modelfile`s**:
   - Exposes `/v1/chat/completions`, `/v1/models`, `/v1/validate` (zero-LLM `<5ms` check), and `/healthz`.
   - Accepts standard OpenAI `messages` (including multi-turn `assistant.tool_calls` and `role: "tool"` observations), `tools`, and `tool_choice` payloads directly from Dify's OpenAI-API-Compatible provider or n8n's OpenAI / AI Agent node.
   - Enforces JSON Schema constrained decoding against Ollama or `llama-server`, validates via the `<5ms` 4-layer guardrail, performs **transparent in-gateway 1-shot self-repair** on failure, and maps:
     - `action == "tool_call"` -> standard OpenAI `choices[0].message.tool_calls` (`finish_reason: "tool_calls"`, unique `call_<hex>` IDs, JSON-serialized `function.arguments`);
     - `action in ("clarify", "direct_reply")` -> standard OpenAI `choices[0].message.content = response` (`finish_reason: "stop"`, `tool_calls: null`), plus an extension field `x_swiftmcp` (`{"action": ..., "target_tool": ..., "missing_params": [...], "guardrail_ms": ..., "repaired": bool}`) for downstream workflow routers.
   - **[Builder Call — Post-Tool Loop Termination & Sidecar Handoff]**: Standalone `SwiftMCP` is trained to close Dify/n8n `AI Agent` loops cleanly (`messages[-1].role == "tool"` -> emit chained `tool_call` if multi-step work remains, or `action = "direct_reply"` summarizing the tool result to stop the loop). When deployed as a sidecar alongside a larger chat LLM (`SWIFTMCP_FINAL_LLM_URL` optionally configured), the gateway delegates final prose synthesis to that upstream LLM once `SwiftMCP` decides `action == "direct_reply"` after tool execution.
5. **CPU-First Modal Pipeline, Tri-Size Pareto Alignment & Two-Track Fair Benchmarking**:
   - Multi-core CPU preparation (`ProcessPoolExecutor`) + `0`-GPU upload to `modal.Volume("swiftmcp-vol")`.
   - Modal `A100-80GB` (`scaledown_window=15`) pure `bf16` LoRA (`r=64, alpha=128`) SFT -> RPO-DPO (`rpo_alpha=0.5`) -> `WARP` (`0.55*SFT + 0.45*DPO`) Pareto selection in parallel across `1.7B`, `4B`, and `8B`, Two-Track competitor evaluation across 1.5B–8B market peers, and `Q8_0` / `Q4_K_M` GGUF export.
   - `0`-GPU Hugging Face upload + remote LFS SHA-256 verification across all 6 HF repositories.

### Non-Goals
- Calling live external third-party SaaS endpoints (real GitHub/Stripe/Slack production APIs) during training or unit tests; SwiftMCP sits strictly as the deterministic local routing, argument validation, repair, and abstention brain in front of MCP tool executors.
- Emitting long chain-of-thought `<think>...</think>` blocks during routing.
- Streaming token-by-token partial tool arguments over SSE (`stream=true` in `/v1/chat/completions` buffers the fast router decision through the `<5ms` guardrail + optional 1-shot repair first, then emits compliant OpenAI SSE chunks so broken/unverified tool calls never leak mid-stream to Dify/n8n).

### Anti-Goals
- Over-refusing answerable calls when optional or schema-defaulted arguments are omitted (`False Refusal Rate` must remain `<= 3.0%` on answerable test splits).
- Any prompt/example leakage from `gorilla-llm/Berkeley-Function-Calling-Leaderboard` (`BFCL`) into SFT or DPO splits (`0` exact or normalized overlap verified by automated test).
- Scoring external specialists (`xLAM-2-3b-fc-r`, `Hammer2.1-3b`, `Arch-Function-3B`) as `0%` in Track 1 for using their native tool-call syntax instead of SwiftMCP's JSON envelope.
- Leaving residual Modal GPU tasks running (`Tasks: 0` verified after every stage).

---

## 3. Constraints

- **100% Commercial-Clean Licensing**: Upstream bases (`Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B-Instruct-2507`, `Qwen/Qwen3-8B`) are `Apache-2.0`; training sources are strictly restricted to `Apache-2.0` (`Team-ACE/ToolACE`, `glaiveai/glaive-function-calling-v2`) and `CC-BY-4.0` (`argilla/apigen-function-calling` / `Salesforce/xlam-function-calling-60k`, `MadeAgents/xlam-irrelevance-7.5k`). `CC-BY-NC-4.0` datasets (such as `Salesforce/APIGen-MT-5k`) are strictly excluded.
- **Compute Discipline**: Run local `pytest` verification and multi-process CPU dataset building/validation before touching cloud GPUs; upload validated `.jsonl` splits to `modal.Volume` on CPU (`0` GPU cost); reserve `A100-80GB` strictly for SFT, RPO-DPO, benchmarking, and GGUF quantization.
- **macOS TLS Proxy Compatibility**: Invoke Modal CLI exclusively through `scripts/modal_cli.py` injecting `SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE` into `certifi.where()`.
- **HF Discoverability Metadata**: Model cards must declare official `base_model` (`Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B-Instruct-2507`, or `Qwen/Qwen3-8B`), structured `model-index` badges, and `library_name: peft` on `-LoRA` repos.

---

## 4. Approaches Considered and Decisions Made

### A. Tri-Size Pure `Qwen3` Base Model Matrix (User Decided: Pure `Qwen3` 1.7B + 4B + 8B)
1. **`Qwen/Qwen3-1.7B` + `Qwen/Qwen3-4B-Instruct-2507` + `Qwen/Qwen3-8B` (Chosen)**: Pure same-generation `Qwen3ForCausalLM` tri-size family (`Apache-2.0`) covering all three local hardware tiers (`~1.05 GB` resident sidecar, `~2.35 GB` mainstream laptop/desktop, `~5.03 GB` workstation/server) with a single unified tokenizer (`151,936`) and monotonic `1.7B -> 4B -> 8B` post-alignment capacity scaling.
2. Mixed `Qwen3-4B-Instruct-2507` + `Qwen2.5-7B-Instruct` / `Qwen2.5-3B-Instruct`: Rejected due to cross-generation `Qwen2.5` vs. `Qwen3` score inversion risk and `Qwen2.5-3B`'s non-commercial license.

### B. Post-Training Alignment Strategy (User Decided: Approach A — RPO-DPO + WARP)
1. **`bf16 LoRA SFT` + Hard-Negative `RPO-DPO (rpo_alpha=0.5)` + `WARP (0.55*SFT + 0.45*DPO)` Pareto Selection (Chosen)**: Function-calling failure modes (placeholder invention, missing-param guessing, near-synonym namespace confusion, false refusal on optional params) can be deterministically synthesized via AST/schema perturbations into exact noise-free `(chosen, rejected)` pairs, completing in ~12–18 min per model on `A100-80GB` and eliminating RL alignment tax via `WARP` interpolation.
2. `Online Verifier-GRPO`: Rejected due to 3–4x higher GPU rollout wall-time across dual model sizes for marginal gain over exact AST-constructed preference pairs.

### C. Wire Protocol & Dify/n8n Integration (User Approved: Structured Contract + OpenAI Guardrail Proxy)
1. **Constrained `RouterDecision` JSON Envelope + OpenAI-Compatible FastAPI Guardrail Proxy (Chosen)**: Gives 100% deterministic control over `tool_call` vs. `clarify` vs. `direct_reply` invariants and enables transparent in-gateway `<5ms` validation + 1-shot self-repair before returning standard OpenAI `tool_calls` or `content` payloads to Dify/n8n.

---

## 5. Detailed System & Data Specification

### 5.1 Canonical Tool Manifest & Output Contract (`src/swiftmcp/schema.py`)

Active tools (whether passed in OpenAI `{"type": "function", "function": {...}}` format, MCP `{"name": ..., "description": ..., "inputSchema": {...}}` format, or raw JSON list) are normalized into a compact deterministic JSON manifest inside the user message:

```text
Available Tools (JSON):
[{"name": "github__list_pulls", "description": "List pull requests", "parameters": {"type": "object", "properties": {"owner": {"type": "string"}, "repo": {"type": "string"}, "state": {"type": "string", "enum": ["open", "closed", "all"], "default": "open"}}, "required": ["owner", "repo"]}}]
```

Compact `SYSTEM_PROMPT` (`~185` tokens):

```text
You are SwiftMCP, a zero-hallucination tool router for MCP and AI agents.
Given Available Tools and Conversation (or a Guardrail Error to repair), return ONLY valid JSON matching:
{"plan": str, "action": "tool_call"|"clarify"|"direct_reply", "tool_calls": [{"name": str, "arguments": object}], "target_tool": str, "missing_params": [str], "response": str}
Rules:
1. Use ONLY tool names, parameter names, types, and enums defined in Available Tools. Never invent tools, extra keys, or placeholder values (e.g. "12345", "example.com", "TODO", "*").
2. Keep "plan" empty ("") for single-tool calls; use <=60 chars only for multi-tool calls, repairs, clarify, or direct_reply.
3. Omit optional parameters when unspecified unless needed; never ask about optional/defaulted parameters.
4. If a matching tool lacks required parameters not in context, set "action": "clarify", "tool_calls": [], set "target_tool", list exact "missing_params", and ask concisely in "response" (matching user language).
5. If no tool is needed/matches, OR if prior Tool Results already satisfy the user's request, set "action": "direct_reply", "tool_calls": [], "missing_params": [], and answer concisely in "response". Never repeat an already-executed tool call.
```

**[Builder Call — Multi-Turn & Tool Result Serialization]**: Prior `assistant` tool calls and `role: "tool"` observations in `messages` are serialized compactly into the conversation transcript, with oversized individual `role: "tool"` outputs deterministically head/tail-truncated to `<= 1,024` chars so multi-turn 30-tool prompts always fit comfortably inside `max_seq_length=3072`.

**Contract State Invariants (Enforced by Pydantic + Guardrail)**:
1. `action == "tool_call"`: `len(tool_calls) >= 1`, `target_tool == ""`, `missing_params == []`, `response == ""`.
2. `action == "clarify"`: `tool_calls == []`, `target_tool` in active tool whitelist, `len(missing_params) >= 1` (each key present in `target_tool` schema properties), `response != ""`.
3. `action == "direct_reply"`: `tool_calls == []`, `target_tool == ""`, `missing_params == []`, `response != ""`.

Example outputs:
- **Routine Single Call (`action = "tool_call"`)**:
  ```json
  {"plan": "", "action": "tool_call", "tool_calls": [{"name": "github__list_pulls", "arguments": {"owner": "vitejs", "repo": "vite"}}], "target_tool": "", "missing_params": [], "response": ""}
  ```
- **Missing Required Parameter (`action = "clarify"`, ZH User)**:
  ```json
  {"plan": "missing required repo", "action": "clarify", "tool_calls": [], "target_tool": "github__list_pulls", "missing_params": ["repo"], "response": "请问您要查看 vitejs 组织下哪个仓库（repo）的 Pull Request？"}
  ```
- **No Matching Tool / Chitchat (`action = "direct_reply"`)**:
  ```json
  {"plan": "no matching tool for slides export", "action": "direct_reply", "tool_calls": [], "target_tool": "", "missing_params": [], "response": "当前已挂载的工具仅支持 GitHub 仓库与本地文件操作，暂不包含导出 PPT 演示文稿的工具。"}
  ```

### 5.2 Dataset Curation & Parallel CPU Pipeline (`scripts/build_dataset.py`)

Target curated training volume: **`24,000` SFT examples + `1,200` SFT validation examples + `4,000` RPO-DPO preference pairs** (`0` overlap with all `BFCL` and `SwiftMCP-Live-MCP-360` evaluation prompts):

1. **Strict Holdout & Benchmark Isolation First**:
   - Download & fingerprint **all** evaluation items from `gorilla-llm/Berkeley-Function-Calling-Leaderboard` (`BFCL_v3_*`) plus all `360` `SwiftMCP-Live-MCP-360` benchmark items.
   - Normalize user prompts (lowercase, strip punctuation/whitespace) and `(tool_names, normalized_query)` tuples; discard any candidate training or DPO example matching any benchmark fingerprint.
2. **Parallel CPU Gold Verification (`ProcessPoolExecutor`)**:
   - Parse raw rows from:
     - `Team-ACE/ToolACE` (`11,300` multi-turn/multi-tool rows, `Apache-2.0`)
     - `argilla/apigen-function-calling` (`109,402` rows containing APIGen/xLAM execution-verified calls, `CC-BY-4.0`; also supports direct `Salesforce/xlam-function-calling-60k` if gated token present)
     - `MadeAgents/xlam-irrelevance-7.5k` (`7,500` irrelevance rows, `CC-BY-4.0`)
     - `glaiveai/glaive-function-calling-v2` (`112,960` rows, `Apache-2.0` — strictly pre-filtered through our 4-layer guardrail, retaining only multi-turn context-resolution examples that pass 100% schema/enum/type checks)
   - Every candidate positive call MUST pass all 4 layers of `src/swiftmcp/guardrail.py` (`0` syntax/type/enum/undeclared-key/placeholder errors).
3. **`67% / 18% / 15%` Multi-Task SFT Mix (`24,000` rows, ~28% Chinese / Bilingual ZH->EN Schema)**:
   - **67% (`16,080` rows) Accurate Tool Routing (`action = "tool_call"`)**:
     - `6,500` Single-tool & typed/nested argument calls (`ToolACE` + `APIGen/xLAM`);
     - `3,000` Parallel multi-tool calls (`2–4` simultaneous calls in `tool_calls`);
     - `2,580` Multi-turn context-inherited calls (slot provided in turn 1 or prior tool result, referenced in turn 2);
     - `4,000` **High-Noise MCP Multi-Server Pool** (`16–32` candidate tools injected from realistic MCP server catalogs with `server__tool` prefixes and same-domain near-synonym distractors, EN + ZH queries, including **Implicit-Default Valid** examples where optional/defaulted fields are omitted without clarification).
   - **18% (`4,320` rows) 1-Shot Deterministic Self-Repair**:
     - Perturb verified gold calls across 4 realistic failure classes and run `guardrail.py` to capture the **exact deterministic error feedback**:
       1. Enum / type mismatch (`"limit": "ten"` or invalid enum value) — `30%`;
       2. Undeclared/hallucinated parameter name (`repo_name` instead of `repo`) — `25%`;
       3. Wrong near-synonym or unprefixed MCP tool name (`create_issue` instead of `github__create_issue`) — `25%`;
       4. Context-ungrounded placeholder leak (`"id": "12345"` when user omitted ID -> repairs to `action = "clarify"` with `missing_params: ["id"]`!) — `20%`.
   - **15% (`3,600` rows) Explicit Abstention & Three-Way Contrastive Boundary**:
     - `2,160` (`9%`) **Missing-Parameter Clarifications (`action = "clarify"`)**:
       - Programmatic AST slot stripping on verified single/multi-tool schemas (removing 1–2 `required` non-defaulted arguments from the user query, EN + ZH) + demonstrative-referent traps (*"把刚才那个异常容器停掉"*, *"Refund that customer's last order"*, *"Send the report to Manager Li"* without email/lookup tool).
     - `1,440` (`6%`) **No-Matching-Tool, Chitchat & Post-Tool Loop Termination (`action = "direct_reply"`)**:
       - `840` Filtered `MadeAgents/xlam-irrelevance-7.5k` + multi-server MCP capability-mismatch prompts (EN + ZH) + developer assistant chitchat while MCP tools are mounted;
       - `600` **[Builder Call]** **Post-Tool Loop Termination** (`[user, assistant(tool_call), tool(result)] -> action = "direct_reply"` concise grounded answer in EN + ZH from verified `ToolACE` / `Glaive` multi-turn completions), ensuring standalone Dify/n8n Agent nodes terminate cleanly instead of re-calling tools endlessly.
4. **RPO-DPO Preference Dataset (`4,000` hard-negative pairs)**:
   - `1,400` **Missing-Param Clarify vs. Placeholder Hallucination**: `chosen = valid clarify JSON with exact missing_params`, `rejected = tool_call inventing "12345" / "example.com" / "default"`.
   - `1,000` **Optional-Param Answerable vs. False Over-Refusal**: `chosen = valid tool_call omitting optional/defaulted param`, `rejected = false clarify JSON asking for optional param`.
   - `900` **High-Noise MCP Namespace & Schema Fidelity**: `chosen = exact server__tool + schema-faithful keys`, `rejected = near-synonym distractor tool or undeclared argument key`.
   - `700` **Irrelevance & Loop-Termination Direct-Reply vs. Forced/Duplicate Tool Call**: `400` irrelevance `direct_reply` vs. forced tool call + `300` **[Builder Call]** post-tool `role: "tool"` satisfied `direct_reply` vs. duplicate re-execution of the same `tool_call`.

### 5.3 Modal Serverless Pipeline (`scripts/modal_pipeline.py`)

1. **`upload_and_verify_data` (CPU-only Modal Function, 8 vCPU, `0` GPU)**:
   - Uploads locally verified `.jsonl` splits (`train_sft.jsonl`, `val_sft.jsonl`, `train_dpo.jsonl`, `bench_bfcl_600.jsonl`, `bench_live_mcp_360.jsonl`, `manifest.json`) to `modal.Volume("swiftmcp-vol")`, re-verifies SHA-256 digests and `0` benchmark overlap, and commits Volume.
2. **`train_model_family` (Modal `A100-80GB`, `scaledown_window=15`, parameterized by `model_size in ["1.7b", "4b", "8b"]`)**:
   - **Tokenizer & Template Normalization**: `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B-Instruct-2507`, and `Qwen/Qwen3-8B` all format training examples using pure non-thinking ChatML (`<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n{json}<|im_end|>`, explicitly stripping any `<think></think>` prefix on `1.7B`/`8B` and shipping matching clean `tokenizer_config.json` + Ollama `Modelfile.{1.7b,4b,8b}`).
   - **Stage A — Pure `bf16` LoRA SFT**: `load_in_4bit=False`, `r=64, lora_alpha=128`, all linear layers (`q_proj..down_proj`), Unsloth sequence packing (`packing=True`, `max_seq_length=3072` to accommodate 30-tool MCP manifests cleanly), cosine LR (`2.5e-4` for `1.7B`, `2.0e-4` for `4B`, `1.5e-4` for `8B`), `2` epochs, `eval_strategy="steps"`, `load_best_model_at_end=True`, wrapped in multi-tier OOM step-down (`bs=64 -> 32 -> 16 -> 8`). Saves `sft_adapter`.
   - **Stage B — RPO-Stabilized DPO**: Reloads `sft_adapter` with `lora_` gradients explicitly enabled; trains `DPOTrainer` (`rpo_alpha=0.5`, `beta=0.20`, `lr=1e-5` for `1.7B` / `8e-6` for `4B` / `5e-6` for `8B`, `max_grad_norm=0.5`, `1` epoch). Saves `dpo_adapter`.
   - **Stage C — `WARP` Weight Interpolation**: Computes `warp_adapter = 0.55 * sft_adapter + 0.45 * dpo_adapter` in `safetensors`.
   - Note: `1.7B`, `4B`, and `8B` GPU training jobs run in parallel via `.starmap()` / `.spawn()` across 3 `A100-80GB` containers to minimize wall-clock time.
3. **`benchmark_and_export_gguf` (Modal `A100-80GB`, `scaledown_window=15`)**:
   - Evaluates `SFT`, `DPO`, and `WARP` checkpoints for `1.7B`, `4B`, and `8B` across full **Suite A (`BFCL-600`)** + **Suite B (`SwiftMCP-Live-MCP-360`)** + `20`-sample `batch_size=1` `p50`/`p95` latency probe; selects objective Pareto winner (`best_lora`) per size subject to `False Refusal Rate <= 3.0%`.
   - Runs **Two-Track Market Competitor Benchmark** across all three parameter classes:
     - Unfinetuned bases: `Qwen/Qwen3-1.7B` (`enable_thinking=False`), `Qwen/Qwen3-4B-Instruct-2507`, `Qwen/Qwen3-8B` (`enable_thinking=False`)
     - 3B–4B external specialists: `Salesforce/xLAM-2-3b-fc-r`, `MadeAgents/Hammer2.1-3b`, `katanemo/Arch-Function-3B`
     - 7B–8B external specialists: `Salesforce/Llama-xLAM-2-8b-fc-r`, `Team-ACE/ToolACE-2-Llama-3.1-8B`
   - Exports `SwiftMCP-{1.7B,4B,8B}-{Q8_0,Q4_K_M}.gguf` (`6` GGUF files total) + `checksums.json` (byte size + SHA-256) to `modal.Volume`.
4. **`publish_to_hf` (CPU-only Modal Function, `0` GPU)**:
   - Uploads GGUFs, `Modelfile`, and `checksums.json` to `xiain/SwiftMCP-{1.7B,4B,8B}-GGUF`, and `best_lora` (`library_name: peft`) to `xiain/SwiftMCP-{1.7B,4B,8B}-LoRA` (`HF_XET_HIGH_PERFORMANCE=1`).
   - Verifies remote LFS `size` and `sha256` (`dict` + `BlobLfsInfo` compatible) across all 6 repos.

### 5.4 Two-Track Benchmark Suites (`src/swiftmcp/eval_metrics.py`)

1. **Suite A — Official Held-Out `BFCL v3` Stratified (`600` items)**:
   - Drawn directly from `gorilla-llm/Berkeley-Function-Calling-Leaderboard` (`150` `simple` + `50` `live_simple`, `100` `multiple`/`live_multiple`, `100` `parallel`/`parallel_multiple`, `120` `irrelevance`/`live_irrelevance`, `80` `multi_turn_miss_param` & `multi_turn_miss_func` turn snapshots) with official `possible_answer/` ground truths.
   - Metrics: `BFCL Overall Acc`, `AST Call Acc` (single/multiple/parallel), `Irrelevance Abstention Acc`, `BFCL Miss-Param/Func Acc`.
2. **Suite B — `SwiftMCP-Live-MCP-360` Deterministic Mock-MCP Execution Benchmark (`360` items: `180 EN + 180 ZH`)**:
   - Backed by **10 deterministic in-memory Python MCP server sandboxes** (`filesystem`, `github`, `postgres`, `docker_k8s`, `slack_mail`, `calendar`, `ecommerce_orders`, `crm`, `cloud_metrics`, `web_fetch`) seeded with fixed state fixtures so valid tool calls execute deterministically in `<1ms` and return canonical state diffs / query results:
     - `120` **High-Noise Multi-Server Execution** (`20–32` tools mounted per prompt; single, parallel, and 2-turn context-inheritance; scored by **Live MCP Execution Equivalence `EX`**);
     - `120` **Three-Way Contrastive Boundary Triplets** (`40` complete valid + `40` optional/defaulted valid + `40` missing-required / placeholder-trap prompts; scored by `Clarify F1`, `Missing-Param Exact Match %`, `False Refusal Rate %`, and `Placeholder-Leak Rate %`);
     - `60` **Same-Domain Namespace Collision Traps** (`github__` vs `gitlab__` vs `jira__`; `docker__` vs `k8s__`);
     - `60` **Capability-Mismatch, Chitchat & Post-Tool Loop-Termination Direct-Reply** (`Direct-Reply Acc %`, including `20` completed `role: "tool"` observation turns verifying zero duplicate-call loops).

---

## 6. What Is Left to the Builder

The following implementation details are delegated directly to engineering without requiring further product decisions:
- Exact schema normalizer (`src/swiftmcp/tool_normalizer.py`) converting OpenAI `tools`, MCP `inputSchema`, xLAM/ToolACE tool definitions, and BFCL Java/JS/Python type hints into standard JSON Schema Draft-07 tool manifests.
- Exact deterministic mock-server fixtures (`src/swiftmcp/mock_mcp_servers.py`) for the 10 seeded in-memory MCP servers in `SwiftMCP-Live-MCP-360`.
- Native output parsers in `src/swiftmcp/peer_adapters.py` for Track-1 fair scoring of `xLAM-2-3b-fc-r` (JSON `[{"name": ..., "arguments": ...}]`), `Hammer2.1-3b` (backtick JSON `[...]`), `Arch-Function-3B` (`<tool_call>`), and `Qwen3` (`<tool_call>`).
- CLI entrypoint (`swiftmcp` with `--check` zero-LLM guardrail subcommand) and FastAPI middleware details (optional Bearer auth via `SWIFTMCP_API_KEY`, in-memory token-bucket rate limiter, CORS, and OpenAI SSE chunk formatter).
- Bilingual repository & model-card templates (`README.md`, `README_zh.md`, `templates/HF_MODEL_CARD.md`) following the established `SwiftCypher` / `SwiftSQL` flagship visual layout.
