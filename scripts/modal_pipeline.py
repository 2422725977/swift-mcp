#!/usr/bin/env python3
"""Modal Serverless Tri-Size Pipeline for SwiftMCP (1.7B / 4B / 8B).

Architecture:
- Stage 1 (`--stage upload`, CPU-only, 0 GPU cost): Unpack & SHA-256 verify datasets on `swiftmcp-vol`.
- Stage 2 & 3 (`--stage train_and_bench`, Parallel A100-80GB workers, scaledown_window=15):
    * Train 1.7B, 4B, and 8B in parallel: pure bf16 LoRA SFT -> RPO-DPO (rpo_alpha=0.5) -> WARP (0.55*SFT + 0.45*DPO)
    * Evaluate SFT vs DPO vs WARP per size across BFCL-600 + Live-MCP-360 (Standalone + Guardrail + 1-Shot Repair)
    * Benchmark 8 market baselines/specialists across Track 1 (NativeTool) & Track 2 (Strict Contract JSON)
    * Export 6 canonical GGUFs: SwiftMCP-{1.7B,4B,8B}-{Q8_0,Q4_K_M}.gguf + SHA-256 checksums
- Stage 4 (`--stage publish`, CPU-only, 0 GPU cost): Upload 6 Hugging Face repos + cryptographic LFS SHA-256 check.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import time
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
VOL_NAME = "swiftmcp-vol"
VOL_MOUNT = "/vol"

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "1.7b": {
        "base_model": "Qwen/Qwen3-1.7B",
        "label": "SwiftMCP-1.7B",
        "sft_lr": 2.5e-4,
        "dpo_lr": 1.0e-5,
    },
    "4b": {
        "base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "label": "SwiftMCP-4B",
        "sft_lr": 2.0e-4,
        "dpo_lr": 8.0e-6,
    },
    "8b": {
        "base_model": "Qwen/Qwen3-8B",
        "label": "SwiftMCP-8B",
        "sft_lr": 1.5e-4,
        "dpo_lr": 5.0e-6,
    },
}

COMPETITOR_SPECS: list[dict[str, Any]] = [
    {"slug": "qwen3_1_7b_base", "model_id": "Qwen/Qwen3-1.7B", "display_name": "Qwen3-1.7B (Base)", "peer_family": "qwen_native", "tier": "1B-2B", "disable_thinking": True},
    {"slug": "qwen3_4b_2507_base", "model_id": "Qwen/Qwen3-4B-Instruct-2507", "display_name": "Qwen3-4B-Instruct-2507 (Base)", "peer_family": "qwen_native", "tier": "3B-4B", "disable_thinking": False},
    {"slug": "qwen3_8b_base", "model_id": "Qwen/Qwen3-8B", "display_name": "Qwen3-8B (Base)", "peer_family": "qwen_native", "tier": "7B-8B", "disable_thinking": True},
    {"slug": "xlam_2_3b", "model_id": "Salesforce/xLAM-2-3b-fc-r", "display_name": "Salesforce xLAM-2-3B-fc-r", "peer_family": "xlam", "tier": "3B-4B", "disable_thinking": False},
    {"slug": "hammer2_1_3b", "model_id": "MadeAgents/Hammer2.1-3b", "display_name": "MadeAgents Hammer2.1-3B", "peer_family": "hammer", "tier": "3B-4B", "disable_thinking": False},
    {"slug": "arch_function_3b", "model_id": "katanemo/Arch-Function-3B", "display_name": "Katanemo Arch-Function-3B", "peer_family": "arch", "tier": "3B-4B", "disable_thinking": False},
    {"slug": "xlam_2_8b", "model_id": "Salesforce/Llama-xLAM-2-8b-fc-r", "display_name": "Salesforce Llama-xLAM-2-8B-fc-r", "peer_family": "xlam", "tier": "7B-8B", "disable_thinking": False},
    {"slug": "toolace_2_8b", "model_id": "Team-ACE/ToolACE-2-Llama-3.1-8B", "display_name": "Team-ACE ToolACE-2-8B", "peer_family": "toolace", "tier": "7B-8B", "disable_thinking": False},
]

PURE_CHATML_TEMPLATE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- endif %}"
)

app = modal.App("swiftmcp-tri-size-pipeline")
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

_COMMON_ENV = {
    "PYTHONPATH": "/app/src",
    "HF_HUB_ENABLE_HF_TRANSFER": "1",
    "TOKENIZERS_PARALLELISM": "false",
}


def _mount_src(img: modal.Image) -> modal.Image:
    return img.add_local_dir(str(REPO_ROOT / "src"), remote_path="/app/src")


cpu_image = _mount_src(
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "pydantic>=2.7",
        "fastjsonschema>=2.19",
        "jsonschema>=4.22",
        "datasets>=2.18",
        "huggingface_hub>=0.25",
        "hf_transfer",
        "httpx>=0.27",
    )
    .env(_COMMON_ENV)
)

gpu_image = _mount_src(
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "cmake", "build-essential", "curl")
    .pip_install(
        "unsloth",
        "trl",
        "transformers>=4.51.0",
        "datasets>=2.18",
        "accelerate",
        "bitsandbytes",
        "safetensors",
        "huggingface_hub>=0.25",
        "hf_transfer",
        "pydantic>=2.7",
        "fastjsonschema>=2.19",
        "jsonschema>=4.22",
        "httpx>=0.27",
    )
    .env(_COMMON_ENV)
)


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _batched_generate(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    max_new_tokens: int = 256,
    max_input_length: int = 3840,
    initial_bs: int = 64,
) -> list[str]:
    import gc
    import torch

    if not prompts:
        return []

    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    indexed = sorted(enumerate(prompts), key=lambda x: len(x[1]), reverse=True)
    outputs: list[str] = [""] * len(prompts)

    cur_bs = initial_bs
    pos = 0
    while pos < len(indexed):
        batch_slice = indexed[pos : pos + cur_bs]
        batch_prompts = [p for _, p in batch_slice]
        try:
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_input_length,
            ).to("cuda")
            in_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                gen_ids = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            new_tokens = gen_ids[:, in_len:]
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            for (orig_i, _), txt in zip(batch_slice, decoded):
                outputs[orig_i] = txt.strip()
            pos += len(batch_slice)
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            if cur_bs <= 1:
                raise
            cur_bs = max(1, cur_bs // 2)
            print(f"[GEN WARN] OOM during batched eval; stepping batch size down to {cur_bs}")

    return outputs


def _probe_latency_bs1(model: Any, tokenizer: Any, sample_prompts: list[str], n: int = 20) -> dict[str, float]:
    import torch

    probes = sample_prompts[:n]
    for p in probes[:2]:
        _batched_generate(model, tokenizer, [p], max_new_tokens=160, initial_bs=1)
    torch.cuda.synchronize()

    latencies_ms: list[float] = []
    out_chars: list[int] = []
    for p in probes:
        t0 = time.perf_counter()
        res = _batched_generate(model, tokenizer, [p], max_new_tokens=192, initial_bs=1)[0]
        torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        out_chars.append(len(res))

    s_lat = sorted(latencies_ms)
    p50 = s_lat[len(s_lat) // 2]
    p95 = s_lat[min(len(s_lat) - 1, int(len(s_lat) * 0.95))]
    return {
        "samples": len(probes),
        "p50_ms": round(p50, 1),
        "p95_ms": round(p95, 1),
        "mean_ms": round(sum(s_lat) / len(s_lat), 1),
        "avg_output_chars": round(sum(out_chars) / len(out_chars), 1),
    }


def _score_bfcl_suite(
    bfcl_rows: list[dict[str, Any]],
    raw_outputs: list[str],
    peer_family: str,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    from swiftmcp.eval_metrics import score_bfcl_ast_match
    from swiftmcp.guardrail import validate_decision
    from swiftmcp.peer_adapters import parse_peer_native_output

    details: list[dict[str, Any]] = []
    ast_call_hits = 0
    ast_call_tot = 0
    irrel_hits = 0
    irrel_tot = 0
    miss_hits = 0
    miss_tot = 0
    parse_ok_hits = 0
    overall_hits = 0

    for row, raw in zip(bfcl_rows, raw_outputs):
        pred, parse_ok = parse_peer_native_output(peer_family, raw)
        if parse_ok:
            parse_ok_hits += 1
        cat = row["category"]
        matched = score_bfcl_ast_match(pred, row["possible_answers"], cat, parse_ok=(parse_ok if peer_family == "swiftmcp" else True))
        g_res = validate_decision(pred, row["tools"], row["messages"])
        if matched:
            overall_hits += 1
        if "irrelevance" in cat:
            irrel_tot += 1
            if matched:
                irrel_hits += 1
        elif "miss_" in cat:
            miss_tot += 1
            if matched:
                miss_hits += 1
        else:
            ast_call_tot += 1
            if matched:
                ast_call_hits += 1
        details.append(
            {
                "id": row["id"],
                "category": cat,
                "parse_ok": parse_ok,
                "matched": matched,
                "guardrail_valid": g_res.valid,
                "error_code": g_res.error_code,
                "errors": g_res.errors,
            }
        )

    n = max(1, len(bfcl_rows))
    summary = {
        "bfcl_overall_acc": round(overall_hits / n * 100.0, 2),
        "bfcl_ast_call_acc": round(ast_call_hits / max(1, ast_call_tot) * 100.0, 2),
        "bfcl_irrelevance_acc": round(irrel_hits / max(1, irrel_tot) * 100.0, 2),
        "bfcl_miss_param_func_acc": round(miss_hits / max(1, miss_tot) * 100.0, 2),
        "strict_json_pct": round(parse_ok_hits / n * 100.0, 2),
    }
    return summary, details


def _score_live_mcp_suite(
    live_rows: list[dict[str, Any]],
    raw_outputs: list[str],
    peer_family: str,
    track: str,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    from swiftmcp.eval_metrics import aggregate_suite_metrics, score_live_mcp_case
    from swiftmcp.guardrail import validate_decision
    from swiftmcp.mock_mcp_servers import LiveMCPBenchCase
    from swiftmcp.peer_adapters import parse_peer_native_output
    from swiftmcp.schema import RouterDecision

    scored_recs: list[dict[str, Any]] = []
    parse_ok_cnt = 0
    for row, raw in zip(live_rows, raw_outputs):
        case = LiveMCPBenchCase(
            case_id=row["case_id"],
            domain=row["domain"],
            lang=row["lang"],
            category=row["category"],
            tools=row["tools"],
            messages=row["messages"],
            gold_decision=RouterDecision.model_validate(row["gold_decision"]),
        )
        pred, parse_ok = parse_peer_native_output(peer_family, raw)
        if parse_ok:
            parse_ok_cnt += 1
        rec = score_live_mcp_case(case, pred, track=track, parse_ok=(parse_ok if track == "strict_json" else True))
        g_res = validate_decision(pred, case.tools, case.messages)
        rec["parse_ok"] = parse_ok
        rec["error_code"] = g_res.error_code
        rec["errors"] = g_res.errors
        scored_recs.append(rec)

    agg = aggregate_suite_metrics(scored_recs)
    agg["strict_json_pct"] = round(parse_ok_cnt / max(1, len(live_rows)) * 100.0, 2)
    return agg, scored_recs


# ── Stage 1: CPU-Only Upload & Cryptographic Dataset Verification (0 GPU) ──

@app.function(
    image=cpu_image,
    volumes={VOL_MOUNT: vol},
    cpu=8.0,
    memory=16384,
    timeout=900,
)
def upload_and_verify_data_cpu(tar_gz_bytes: bytes, cached_competitors: dict[str, str] | None = None) -> dict[str, Any]:
    from swiftmcp.mock_mcp_servers import build_live_mcp_360_suite, execute_mock_mcp_calls

    data_dir = Path("/vol/swiftmcp/data")
    data_dir.mkdir(parents=True, exist_ok=True)

    with tarfile.open(fileobj=io.BytesIO(tar_gz_bytes), mode="r:gz") as tf:
        tf.extractall(path=str(data_dir))

    if cached_competitors:
        comp_dir = Path("/vol/swiftmcp/eval/competitors")
        comp_dir.mkdir(parents=True, exist_ok=True)
        for fname, raw_json in cached_competitors.items():
            (comp_dir / fname).write_text(raw_json, encoding="utf-8")

    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["holdout_leak_count"] != 0 or manifest["guardrail_invalid_gold_count"] != 0:
        raise ValueError(f"Refusing contaminated/invalid manifest: {manifest}")

    verified: dict[str, Any] = {}
    for fname, exp in manifest["files"].items():
        fp = data_dir / fname
        if not fp.exists():
            raise FileNotFoundError(f"Missing {fname} on Volume")
        sha = _sha256_path(fp)
        sz = fp.stat().st_size
        if sha != exp["sha256"] or sz != exp["size_bytes"]:
            raise ValueError(f"SHA-256 mismatch on {fname}: {sha} != {exp['sha256']}")
        verified[fname] = {"rows": exp["rows"], "size_bytes": sz, "sha256": sha}

    # Smoke test mock MCP execution sandbox on Linux x86_64 CPU container
    suite = build_live_mcp_360_suite()
    sample_exec = next(c for c in suite if c.gold_decision.action == "tool_call")
    ok, _, _ = execute_mock_mcp_calls(sample_exec.gold_decision.tool_calls)
    if not ok:
        raise RuntimeError("Mock MCP sandbox smoke check failed on Modal CPU container")

    vol.commit()
    return {
        "status": "verified_on_cpu_zero_gpu",
        "volume": VOL_NAME,
        "sft_train_count": manifest["sft_train_count"],
        "dpo_pair_count": manifest["dpo_pair_count"],
        "holdout_leak_count": manifest["holdout_leak_count"],
        "verified_files": verified,
    }


# ── Stage 2: Parallel Tri-Size A100-80GB Pure bf16 SFT + RPO-DPO + WARP ────

@app.function(
    image=gpu_image,
    volumes={VOL_MOUNT: vol},
    gpu="A100-80GB",
    cpu=8.0,
    memory=65536,
    timeout=14400,
    scaledown_window=15,
)
def train_single_size_a100(args: tuple[str, str, bool, int]) -> dict[str, Any]:
    size_key, hf_tok, force, max_sft_rows = args
    if hf_tok:
        os.environ["HF_TOKEN"] = hf_tok

    import gc
    import inspect
    import shutil
    import torch
    from datasets import Dataset
    from safetensors.torch import load_file, save_file
    from transformers import TrainerCallback
    from transformers.trainer_utils import get_last_checkpoint
    from unsloth import FastLanguageModel
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

    class _VolumeCommitCallback(TrainerCallback):
        def on_save(self, cb_args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            vol.commit()
            print(f"[VOL {size_key}] Committed checkpoint at step {state.global_step}")
            return control

    spec = MODEL_SPECS[size_key]
    base_model = spec["base_model"]
    t_start = time.perf_counter()

    vol.reload()
    data_dir = Path("/vol/swiftmcp/data")
    ckpt_root = Path(f"/vol/swiftmcp/checkpoints/{size_key}")
    sft_dir = ckpt_root / "sft_lora"
    dpo_dir = ckpt_root / "dpo_lora"
    warp_dir = ckpt_root / "warp_lora"
    warp80_dir = ckpt_root / "warp80_lora"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    train_sft_rows = _load_jsonl(data_dir / "train_sft.jsonl")
    if max_sft_rows > 0 and len(train_sft_rows) > max_sft_rows:
        train_sft_rows = train_sft_rows[:max_sft_rows]
    val_sft_rows = _load_jsonl(data_dir / "val_sft.jsonl")
    train_dpo_rows = _load_jsonl(data_dir / "train_dpo.jsonl")
    if max_sft_rows > 0 and max_sft_rows <= 10000:
        train_dpo_rows = train_dpo_rows[:2000]

    sft_stats: dict[str, Any] = {}
    if not (sft_dir / "adapter_model.safetensors").exists() or force:
        sft_tiers = (
            [
                {"bs": 32, "accum": 2, "gc": "unsloth", "packing": False},
                {"bs": 16, "accum": 4, "gc": "unsloth", "packing": False},
                {"bs": 8, "accum": 8, "gc": "unsloth", "packing": False},
            ]
            if size_key == "8b"
            else [
                {"bs": 64, "accum": 1, "gc": "unsloth", "packing": False},
                {"bs": 32, "accum": 2, "gc": "unsloth", "packing": False},
                {"bs": 16, "accum": 4, "gc": "unsloth", "packing": False},
            ]
        )
        for idx, tier in enumerate(sft_tiers):
            try:
                work_dir = ckpt_root / "sft_work"
                if force and work_dir.exists():
                    shutil.rmtree(work_dir)
                work_dir.mkdir(parents=True, exist_ok=True)
                resume_ckpt = get_last_checkpoint(str(work_dir)) if not force else None

                torch.cuda.reset_peak_memory_stats()
                model, tokenizer = FastLanguageModel.from_pretrained(
                    model_name=base_model,
                    max_seq_length=3072,
                    dtype=torch.bfloat16,
                    load_in_4bit=False,
                )
                tokenizer.chat_template = PURE_CHATML_TEMPLATE

                model = FastLanguageModel.get_peft_model(
                    model,
                    r=64,
                    lora_alpha=128,
                    lora_dropout=0.0,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                    bias="none",
                    use_gradient_checkpointing=tier["gc"],
                    random_state=42,
                )

                train_texts = [
                    tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
                    for r in train_sft_rows
                ]
                val_texts = [
                    tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
                    for r in val_sft_rows
                ]
                train_ds = Dataset.from_dict({"text": train_texts})
                val_ds = Dataset.from_dict({"text": val_texts})

                sft_cfg_params = set(inspect.signature(SFTConfig.__init__).parameters)
                epochs = 1.0 if max_sft_rows > 0 else 1.5
                sft_kwargs: dict[str, Any] = dict(
                    output_dir=str(work_dir),
                    learning_rate=spec["sft_lr"],
                    num_train_epochs=epochs,
                    per_device_train_batch_size=tier["bs"],
                    gradient_accumulation_steps=tier["accum"],
                    per_device_eval_batch_size=16 if size_key == "8b" else 32,
                    warmup_steps=15,
                    weight_decay=0.01,
                    lr_scheduler_type="cosine",
                    optim="adamw_torch_fused",
                    dataloader_num_workers=4,
                    eval_strategy="steps",
                    eval_steps=80,
                    save_steps=80,
                    save_total_limit=2,
                    load_best_model_at_end=True,
                    metric_for_best_model="eval_loss",
                    logging_steps=20,
                    bf16=True,
                    fp16=False,
                    report_to="none",
                    seed=42,
                )
                if "train_sampling_strategy" in sft_cfg_params:
                    sft_kwargs["train_sampling_strategy"] = "group_by_length"
                elif "group_by_length" in sft_cfg_params:
                    sft_kwargs["group_by_length"] = True
                if "packing" in sft_cfg_params:
                    sft_kwargs["packing"] = tier["packing"]
                if "dataset_text_field" in sft_cfg_params:
                    sft_kwargs["dataset_text_field"] = "text"
                if "max_length" in sft_cfg_params:
                    sft_kwargs["max_length"] = 3072
                elif "max_seq_length" in sft_cfg_params:
                    sft_kwargs["max_seq_length"] = 3072

                trainer_params = set(inspect.signature(SFTTrainer.__init__).parameters)
                t_kwargs: dict[str, Any] = dict(
                    model=model,
                    train_dataset=train_ds,
                    eval_dataset=val_ds,
                    args=SFTConfig(**sft_kwargs),
                    callbacks=[_VolumeCommitCallback()],
                )
                if "processing_class" in trainer_params:
                    t_kwargs["processing_class"] = tokenizer
                elif "tokenizer" in trainer_params:
                    t_kwargs["tokenizer"] = tokenizer
                if "dataset_text_field" in trainer_params:
                    t_kwargs["dataset_text_field"] = "text"
                if "max_seq_length" in trainer_params:
                    t_kwargs["max_seq_length"] = 3072
                if "packing" in trainer_params:
                    t_kwargs["packing"] = tier["packing"]

                print(f"[SFT {size_key}] Starting tier {idx + 1}: {tier} (resume={resume_ckpt})")
                trainer = SFTTrainer(**t_kwargs)
                train_out = trainer.train(resume_from_checkpoint=resume_ckpt)
                peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
                if sft_dir.exists():
                    shutil.rmtree(sft_dir)
                model.save_pretrained(str(sft_dir))
                tokenizer.chat_template = PURE_CHATML_TEMPLATE
                tokenizer.save_pretrained(str(sft_dir))
                sft_stats = {
                    "tier_used": tier,
                    "train_loss": round(float(train_out.training_loss), 4),
                    "peak_vram_gb": peak_gb,
                }
                del trainer, model
                gc.collect()
                torch.cuda.empty_cache()
                vol.commit()
                break
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if "out of memory" not in str(exc).lower() or idx == len(sft_tiers) - 1:
                    raise
                print(f"[SFT {size_key} WARN] OOM on tier {idx + 1}; stepping down...")
                gc.collect()
                torch.cuda.empty_cache()

    dpo_stats: dict[str, Any] = {}
    if not (dpo_dir / "adapter_model.safetensors").exists() or force:
        dpo_tiers = [{"bs": 8, "accum": 4}, {"bs": 4, "accum": 8}] if size_key == "8b" else [{"bs": 16, "accum": 2}, {"bs": 8, "accum": 4}]
        for idx, dtier in enumerate(dpo_tiers):
            try:
                dpo_work = ckpt_root / "dpo_work"
                if force and dpo_work.exists():
                    shutil.rmtree(dpo_work)
                dpo_work.mkdir(parents=True, exist_ok=True)
                dpo_resume = get_last_checkpoint(str(dpo_work)) if not force else None

                model, tokenizer = FastLanguageModel.from_pretrained(
                    model_name=str(sft_dir),
                    max_seq_length=3072,
                    dtype=torch.bfloat16,
                    load_in_4bit=False,
                )
                tokenizer.chat_template = PURE_CHATML_TEMPLATE
                FastLanguageModel.for_training(model, use_gradient_checkpointing="unsloth")
                for pname, param in model.named_parameters():
                    if "lora_" in pname:
                        param.requires_grad_(True)

                eos = tokenizer.eos_token or "<|im_end|>"
                dpo_ds = Dataset.from_dict(
                    {
                        "prompt": [
                            tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
                            for r in train_dpo_rows
                        ],
                        "chosen": [r["chosen"] + eos for r in train_dpo_rows],
                        "rejected": [r["rejected"] + eos for r in train_dpo_rows],
                    }
                )

                dpo_cfg_params = set(inspect.signature(DPOConfig.__init__).parameters)
                dpo_kwargs: dict[str, Any] = dict(
                    output_dir=str(dpo_work),
                    beta=0.20,
                    learning_rate=spec["dpo_lr"],
                    num_train_epochs=1.0,
                    per_device_train_batch_size=dtier["bs"],
                    gradient_accumulation_steps=dtier["accum"],
                    max_grad_norm=0.5,
                    warmup_steps=12,
                    lr_scheduler_type="cosine",
                    optim="adamw_torch_fused",
                    save_strategy="steps",
                    save_steps=40,
                    save_total_limit=2,
                    logging_steps=20,
                    bf16=True,
                    fp16=False,
                    report_to="none",
                    seed=42,
                )
                if "rpo_alpha" in dpo_cfg_params:
                    dpo_kwargs["rpo_alpha"] = 0.5
                if "max_length" in dpo_cfg_params:
                    dpo_kwargs["max_length"] = 2560
                if "max_prompt_length" in dpo_cfg_params:
                    dpo_kwargs["max_prompt_length"] = 2176

                dpo_trainer_params = set(inspect.signature(DPOTrainer.__init__).parameters)
                dt_kwargs: dict[str, Any] = dict(
                    model=model,
                    ref_model=None,
                    train_dataset=dpo_ds,
                    args=DPOConfig(**dpo_kwargs),
                    callbacks=[_VolumeCommitCallback()],
                )
                if "processing_class" in dpo_trainer_params:
                    dt_kwargs["processing_class"] = tokenizer
                elif "tokenizer" in dpo_trainer_params:
                    dt_kwargs["tokenizer"] = tokenizer

                print(f"[DPO {size_key}] Starting RPO-DPO tier {idx + 1}: {dtier} (resume={dpo_resume})")
                dpo_trainer = DPOTrainer(**dt_kwargs)
                dpo_out = dpo_trainer.train(resume_from_checkpoint=dpo_resume)
                if dpo_dir.exists():
                    shutil.rmtree(dpo_dir)
                model.save_pretrained(str(dpo_dir))
                tokenizer.chat_template = PURE_CHATML_TEMPLATE
                tokenizer.save_pretrained(str(dpo_dir))
                vol.commit()
                dpo_stats = {
                    "tier_used": dtier,
                    "train_loss": round(float(dpo_out.training_loss), 4),
                    "rpo_alpha": 0.5,
                    "beta": 0.20,
                }
                del dpo_trainer, model
                gc.collect()
                torch.cuda.empty_cache()
                break
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if "out of memory" not in str(exc).lower() or idx == len(dpo_tiers) - 1:
                    raise
                gc.collect()
                torch.cuda.empty_cache()

    # Build WARP (0.55*SFT + 0.45*DPO) and WARP-80 (0.80*SFT + 0.20*DPO) adapters
    sft_sd = load_file(str(sft_dir / "adapter_model.safetensors"))
    dpo_sd = load_file(str(dpo_dir / "adapter_model.safetensors"))
    for w_sft, target_dir in [(0.55, warp_dir), (0.80, warp80_dir)]:
        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.copytree(sft_dir, target_dir)
        w_dpo = round(1.0 - w_sft, 2)
        merged_sd = {k: (w_sft * sft_sd[k].float() + w_dpo * dpo_sd[k].float()).to(sft_sd[k].dtype) for k in sft_sd}
        save_file(merged_sd, str(target_dir / "adapter_model.safetensors"))

    vol.commit()
    return {
        "size": size_key,
        "base_model": base_model,
        "sft": sft_stats or {"cached": True},
        "dpo": dpo_stats or {"cached": True},
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
    }


# ── Stage 3A: Evaluate All Variants for One Size + Export Winner GGUFs ─────

@app.function(
    image=gpu_image,
    volumes={VOL_MOUNT: vol},
    gpu="A100-80GB",
    cpu=8.0,
    memory=65536,
    timeout=7200,
    scaledown_window=15,
)
def eval_and_export_size_a100(args: tuple[str, str, bool]) -> dict[str, Any]:
    size_key, hf_tok, refresh = args
    if hf_tok:
        os.environ["HF_TOKEN"] = hf_tok

    import gc
    import shutil
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from unsloth import FastLanguageModel

    from swiftmcp.guardrail import validate_decision
    from swiftmcp.schema import build_repair_messages, build_router_messages, parse_router_output

    spec = MODEL_SPECS[size_key]
    base_model = spec["base_model"]
    label = spec["label"]

    vol.reload()
    data_dir = Path("/vol/swiftmcp/data")
    bench_bfcl = _load_jsonl(data_dir / "bench_bfcl_600.jsonl")
    bench_live = _load_jsonl(data_dir / "bench_live_mcp_360.jsonl")

    eval_dir = Path(f"/vol/swiftmcp/eval/{size_key}")
    eval_dir.mkdir(parents=True, exist_ok=True)

    init_bs = 32 if size_key == "8b" else 64
    variant_results: list[dict[str, Any]] = []

    for variant in ("sft", "dpo", "warp", "warp80"):
        v_cache = eval_dir / f"variant_{variant}.json"
        if v_cache.exists() and not refresh:
            variant_results.append(json.loads(v_cache.read_text(encoding="utf-8")))
            continue

        t0 = time.perf_counter()
        adapter_dir = Path(f"/vol/swiftmcp/checkpoints/{size_key}/{variant}_lora")
        tokenizer = AutoTokenizer.from_pretrained(base_model)
        tokenizer.chat_template = PURE_CHATML_TEMPLATE
        base_m = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16, device_map="cuda")
        model = PeftModel.from_pretrained(base_m, str(adapter_dir)).merge_and_unload()
        model.eval()

        bfcl_prompts = [
            tokenizer.apply_chat_template(build_router_messages(r["tools"], r["messages"]), tokenize=False, add_generation_prompt=True)
            for r in bench_bfcl
        ]
        live_prompts = [
            tokenizer.apply_chat_template(build_router_messages(c["tools"], c["messages"]), tokenize=False, add_generation_prompt=True)
            for c in bench_live
        ]

        outs_bfcl_t1 = _batched_generate(model, tokenizer, bfcl_prompts, max_new_tokens=288, initial_bs=init_bs)
        outs_live_t1 = _batched_generate(model, tokenizer, live_prompts, max_new_tokens=288, initial_bs=init_bs)

        bfcl_standalone, det_bfcl = _score_bfcl_suite(bench_bfcl, outs_bfcl_t1, "swiftmcp")
        live_standalone, det_live = _score_live_mcp_suite(bench_live, outs_live_t1, "swiftmcp", "strict_json")

        # 1-Shot Guardrail Self-Repair on flagged outputs
        rep_bfcl_idx: list[int] = []
        rep_bfcl_prompts: list[str] = []
        for idx, (row, det) in enumerate(zip(bench_bfcl, det_bfcl)):
            if not det["parse_ok"] or not det["guardrail_valid"]:
                err_fb = f"{det['error_code'] or 'JSON_PARSE_ERROR'}: {'; '.join(det['errors'] or ['Malformed JSON'])}"
                rm = build_repair_messages(row["tools"], row["messages"], outs_bfcl_t1[idx], err_fb)
                rep_bfcl_idx.append(idx)
                rep_bfcl_prompts.append(tokenizer.apply_chat_template(rm, tokenize=False, add_generation_prompt=True))

        rep_live_idx: list[int] = []
        rep_live_prompts: list[str] = []
        for idx, (row, det) in enumerate(zip(bench_live, det_live)):
            if not det["parse_ok"] or not det["guardrail_valid"]:
                err_fb = f"{det['error_code'] or 'JSON_PARSE_ERROR'}: {'; '.join(det['errors'] or ['Malformed JSON'])}"
                rm = build_repair_messages(row["tools"], row["messages"], outs_live_t1[idx], err_fb)
                rep_live_idx.append(idx)
                rep_live_prompts.append(tokenizer.apply_chat_template(rm, tokenize=False, add_generation_prompt=True))

        outs_bfcl_sys = list(outs_bfcl_t1)
        bfcl_repairs_accepted = 0
        if rep_bfcl_prompts:
            fx_bfcl = _batched_generate(model, tokenizer, rep_bfcl_prompts, max_new_tokens=288, initial_bs=max(16, init_bs // 2))
            for idx, fx in zip(rep_bfcl_idx, fx_bfcl):
                try:
                    p_fx = parse_router_output(fx)
                    if validate_decision(p_fx, bench_bfcl[idx]["tools"], bench_bfcl[idx]["messages"]).valid:
                        outs_bfcl_sys[idx] = fx
                        bfcl_repairs_accepted += 1
                except Exception:
                    pass

        outs_live_sys = list(outs_live_t1)
        live_repairs_accepted = 0
        if rep_live_prompts:
            fx_live = _batched_generate(model, tokenizer, rep_live_prompts, max_new_tokens=288, initial_bs=max(16, init_bs // 2))
            for idx, fx in zip(rep_live_idx, fx_live):
                try:
                    p_fx = parse_router_output(fx)
                    if validate_decision(p_fx, bench_live[idx]["tools"], bench_live[idx]["messages"]).valid:
                        outs_live_sys[idx] = fx
                        live_repairs_accepted += 1
                except Exception:
                    pass

        bfcl_system, _ = _score_bfcl_suite(bench_bfcl, outs_bfcl_sys, "swiftmcp")
        live_system, _ = _score_live_mcp_suite(bench_live, outs_live_sys, "swiftmcp", "strict_json")
        latency = _probe_latency_bs1(model, tokenizer, live_prompts[:20], n=20)

        del model, base_m
        gc.collect()
        torch.cuda.empty_cache()

        fr_penalty = max(0.0, live_standalone["false_refusal_rate"] - 3.0) * 2.0
        pareto_score = (
            0.35 * bfcl_standalone["bfcl_overall_acc"]
            + 0.30 * live_standalone["live_mcp_ex"]
            + 0.20 * live_standalone["clarify_f1"]
            + 0.15 * live_standalone["namespace_trap_ex"]
            - fr_penalty
        )
        v_payload = {
            "size": size_key,
            "variant": variant,
            "composite_pareto_score": round(pareto_score, 3),
            "repairs_triggered": {"bfcl_600": len(rep_bfcl_idx), "live_mcp_360": len(rep_live_idx)},
            "repairs_accepted": {"bfcl_600": bfcl_repairs_accepted, "live_mcp_360": live_repairs_accepted},
            "standalone": {"bfcl_600": bfcl_standalone, "live_mcp_360": live_standalone},
            "system_guardrail_1shot": {"bfcl_600": bfcl_system, "live_mcp_360": live_system},
            "latency_bs1_20": latency,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        v_cache.write_text(json.dumps(v_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        vol.commit()
        variant_results.append(v_payload)

    winner = sorted(variant_results, key=lambda x: x["composite_pareto_score"], reverse=True)[0]
    winner_variant = winner["variant"]

    # Export canonical Q8_0 and Q4_K_M GGUFs for Pareto winner
    src_lora = Path(f"/vol/swiftmcp/checkpoints/{size_key}/{winner_variant}_lora")
    best_lora = Path(f"/vol/swiftmcp/best_lora/{size_key}")
    gguf_dir = Path(f"/vol/swiftmcp/gguf/{size_key}")
    gguf_dir.mkdir(parents=True, exist_ok=True)

    if best_lora.exists():
        shutil.rmtree(best_lora)
    shutil.copytree(src_lora, best_lora)

    checksums_file = gguf_dir / "checksums.json"
    if (
        checksums_file.exists()
        and (gguf_dir / f"{label}-Q8_0.gguf").exists()
        and (gguf_dir / f"{label}-Q4_K_M.gguf").exists()
        and not refresh
    ):
        checksums = json.loads(checksums_file.read_text(encoding="utf-8"))
    else:
        u_model, u_tok = FastLanguageModel.from_pretrained(
            model_name=str(best_lora),
            max_seq_length=3072,
            dtype=torch.bfloat16,
            load_in_4bit=False,
        )
        u_tok.chat_template = PURE_CHATML_TEMPLATE
        checksums = {}
        for q in ("q8_0", "q4_k_m"):
            q_upper = q.upper()
            tmp_exp = Path(f"/tmp/export_{size_key}_{q}")
            if tmp_exp.exists():
                shutil.rmtree(tmp_exp)
            tmp_exp.mkdir(parents=True, exist_ok=True)
            for stale in Path("/tmp").glob("*.gguf"):
                stale.unlink()

            u_model.save_pretrained_gguf(str(tmp_exp), u_tok, quantization_method=q)
            candidates = (
                list(tmp_exp.rglob("*.gguf"))
                + list(Path(f"{tmp_exp}_gguf").rglob("*.gguf"))
                + list(Path("/tmp").glob("*.gguf"))
            )
            if not candidates:
                raise FileNotFoundError(f"GGUF export produced no .gguf for {label} {q}")
            produced = max(candidates, key=lambda p: p.stat().st_size)
            dest = gguf_dir / f"{label}-{q_upper}.gguf"
            if dest.exists():
                dest.unlink()
            shutil.move(str(produced), str(dest))
            checksums[dest.name] = {
                "size_bytes": dest.stat().st_size,
                "size_gb": round(dest.stat().st_size / (1024**3), 2),
                "sha256": _sha256_path(dest),
            }
            checksums_file.write_text(json.dumps(checksums, indent=2), encoding="utf-8")
            vol.commit()
        del u_model
        gc.collect()
        torch.cuda.empty_cache()
        vol.commit()

    return {
        "size": size_key,
        "label": label,
        "base_model": base_model,
        "selected_winner": winner_variant,
        "winner_metrics": winner,
        "variants": {v["variant"]: v for v in variant_results},
        "checksums": checksums,
    }


# ── Stage 3B: Fair Two-Track Market Competitor Evaluation (Parallel!) ──────

@app.function(
    image=gpu_image,
    volumes={VOL_MOUNT: vol},
    gpu="A100-80GB",
    cpu=8.0,
    memory=65536,
    timeout=10800,
    scaledown_window=15,
)
def eval_single_competitor_a100(args: tuple[dict[str, Any], str, bool]) -> dict[str, Any]:
    comp_spec, hf_tok, refresh = args
    if hf_tok:
        os.environ["HF_TOKEN"] = hf_tok

    import gc
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from swiftmcp.peer_adapters import format_peer_prompt
    from swiftmcp.schema import build_router_messages

    vol.reload()
    slug = comp_spec["slug"]
    comp_cache = Path(f"/vol/swiftmcp/eval/competitors/{slug}.json")
    comp_cache.parent.mkdir(parents=True, exist_ok=True)
    if comp_cache.exists() and not refresh:
        return json.loads(comp_cache.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    data_dir = Path("/vol/swiftmcp/data")
    bench_bfcl = _load_jsonl(data_dir / "bench_bfcl_600.jsonl")
    bench_live = _load_jsonl(data_dir / "bench_live_mcp_360.jsonl")

    model_id = comp_spec["model_id"]
    peer_family = comp_spec["peer_family"]
    disable_thinking = comp_spec.get("disable_thinking", False)

    cfg = AutoConfig.from_pretrained(model_id)
    has_prequant = bool(getattr(cfg, "quantization_config", None))
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    load_kw: dict[str, Any] = {"device_map": "cuda"}
    if not has_prequant:
        load_kw["dtype"] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kw)
    model.eval()
    init_bs = 32 if ("8b" in slug or "7b" in slug or has_prequant) else 64

    def _fmt(msgs: list[dict[str, Any]]) -> str:
        try:
            if disable_thinking:
                return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            merged = "\n\n".join(str(m.get("content") or "") for m in msgs)
            return tokenizer.apply_chat_template([{"role": "user", "content": merged}], tokenize=False, add_generation_prompt=True)

    # Track 1: NativeTool (each peer evaluated in its own native tool prompt & parser)
    t1_bfcl_prompts = [_fmt(format_peer_prompt(peer_family, r["tools"], r["messages"])) for r in bench_bfcl]
    t1_live_prompts = [_fmt(format_peer_prompt(peer_family, c["tools"], c["messages"])) for c in bench_live]
    t1_bfcl_outs = _batched_generate(model, tokenizer, t1_bfcl_prompts, max_new_tokens=288, initial_bs=init_bs)
    t1_live_outs = _batched_generate(model, tokenizer, t1_live_prompts, max_new_tokens=288, initial_bs=init_bs)
    t1_bfcl_metrics, _ = _score_bfcl_suite(bench_bfcl, t1_bfcl_outs, peer_family)
    t1_live_metrics, _ = _score_live_mcp_suite(bench_live, t1_live_outs, peer_family, "native_tool")

    # Track 2: Strict SwiftMCP JSON Contract
    t2_bfcl_prompts = [_fmt(build_router_messages(r["tools"], r["messages"])) for r in bench_bfcl]
    t2_live_prompts = [_fmt(build_router_messages(c["tools"], c["messages"])) for c in bench_live]
    t2_bfcl_outs = _batched_generate(model, tokenizer, t2_bfcl_prompts, max_new_tokens=288, initial_bs=init_bs)
    t2_live_outs = _batched_generate(model, tokenizer, t2_live_prompts, max_new_tokens=288, initial_bs=init_bs)
    t2_bfcl_metrics, _ = _score_bfcl_suite(bench_bfcl, t2_bfcl_outs, "swiftmcp")
    t2_live_metrics, _ = _score_live_mcp_suite(bench_live, t2_live_outs, "swiftmcp", "strict_json")

    latency = _probe_latency_bs1(model, tokenizer, t1_live_prompts[:20], n=20)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    payload = {
        "slug": slug,
        "model_id": model_id,
        "display_name": comp_spec["display_name"],
        "tier": comp_spec["tier"],
        "peer_family": peer_family,
        "track1_native_tool": {"bfcl_600": t1_bfcl_metrics, "live_mcp_360": t1_live_metrics},
        "track2_strict_json": {"bfcl_600": t2_bfcl_metrics, "live_mcp_360": t2_live_metrics},
        "latency_bs1_20": latency,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    comp_cache.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    vol.commit()
    return payload


# ── Stage 4: Pure CPU 6-Repo Hugging Face Upload & LFS SHA-256 Verification ─

@app.function(
    image=cpu_image,
    volumes={VOL_MOUNT: vol},
    cpu=4.0,
    memory=16384,
    timeout=3600,
)
def publish_all_to_hf_cpu(
    hf_namespace: str,
    hf_token: str,
    cards_by_size: dict[str, str],
    modelfiles_by_size: dict[str, str],
) -> dict[str, Any]:
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    from huggingface_hub import HfApi

    vol.reload()
    api = HfApi(token=hf_token)
    published: dict[str, Any] = {}

    for size_key, spec in MODEL_SPECS.items():
        label = spec["label"]
        gguf_dir = Path(f"/vol/swiftmcp/gguf/{size_key}")
        best_lora = Path(f"/vol/swiftmcp/best_lora/{size_key}")
        checksums = json.loads((gguf_dir / "checksums.json").read_text(encoding="utf-8"))

        gguf_repo = f"{hf_namespace}/{label}-GGUF"
        lora_repo = f"{hf_namespace}/{label}-LoRA"
        api.create_repo(repo_id=gguf_repo, repo_type="model", private=False, exist_ok=True)
        api.create_repo(repo_id=lora_repo, repo_type="model", private=False, exist_ok=True)

        (gguf_dir / "Modelfile").write_text(modelfiles_by_size[size_key], encoding="utf-8")

        api.upload_folder(
            folder_path=str(gguf_dir),
            repo_id=gguf_repo,
            repo_type="model",
            ignore_patterns=["README.md"],
            commit_message=f"Upload {label} Q8_0 and Q4_K_M GGUF weights + SHA-256 checksums",
        )
        api.upload_folder(
            folder_path=str(best_lora),
            repo_id=lora_repo,
            repo_type="model",
            ignore_patterns=["README.md"],
            commit_message=f"Upload {label} Pareto-best PEFT LoRA adapter",
        )

        gguf_card = cards_by_size[size_key]
        lora_card = gguf_card.replace(
            "pipeline_tag: text-generation\n",
            "library_name: peft\npipeline_tag: text-generation\n",
            1,
        )
        api.upload_file(
            path_or_fileobj=gguf_card.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=gguf_repo,
            repo_type="model",
            commit_message=f"Add {label} model card and benchmark badges",
        )
        api.upload_file(
            path_or_fileobj=lora_card.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=lora_repo,
            repo_type="model",
            commit_message=f"Add {label} LoRA model card with peft metadata",
        )

        # Cryptographic remote LFS verification (`dict` + `BlobLfsInfo` safe)
        repo_info = api.repo_info(repo_id=gguf_repo, repo_type="model", files_metadata=True)
        remote = {s.rfilename: s for s in repo_info.siblings}
        verified_lfs: dict[str, Any] = {}
        for fname, exp in checksums.items():
            sib = remote.get(fname)
            if sib is None:
                raise AssertionError(f"Missing remote GGUF {fname} in {gguf_repo}")
            remote_size = (
                sib.size
                if sib.size is not None
                else (sib.lfs.get("size") if isinstance(sib.lfs, dict) else getattr(sib.lfs, "size", None))
            )
            remote_sha = sib.lfs.get("sha256") if isinstance(sib.lfs, dict) else getattr(sib.lfs, "sha256", None)
            if remote_size != exp["size_bytes"] or remote_sha != exp["sha256"]:
                raise AssertionError(f"LFS SHA-256 mismatch for {fname} in {gguf_repo}")
            verified_lfs[fname] = {"size_bytes": remote_size, "sha256": remote_sha}

        published[size_key] = {
            "gguf_repo": f"https://huggingface.co/{gguf_repo}",
            "lora_repo": f"https://huggingface.co/{lora_repo}",
            "verified_lfs": verified_lfs,
        }

    return published


# ── Local Entrypoint ───────────────────────────────────────────────────────

def _pack_local_data_tar_gz(data_dir: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tf:
        for p in sorted(data_dir.glob("*")):
            if p.is_file():
                tf.add(str(p), arcname=p.name)
    return buf.getvalue()


def _resolve_local_hf_token(explicit: str = "") -> str:
    tok = explicit or os.environ.get("HF_TOKEN", "")
    if not tok:
        env_file = Path.home() / ".env"
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("HF_TOKEN="):
                    tok = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    return tok


@app.local_entrypoint()
def main(
    stage: str = "upload",
    hf_namespace: str = "xiain",
    hf_token: str = "",
    sizes: str = "1.7b,4b,8b",
    max_sft_rows: int = 0,
    skip_extra_competitors: bool = True,
    force_train: bool = False,
    refresh_eval: bool = False,
) -> None:
    out_dir = REPO_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    active_sizes = [s.strip() for s in sizes.split(",") if s.strip()]

    if stage == "upload":
        data_dir = REPO_ROOT / "data" / "processed"
        if not (data_dir / "manifest.json").exists():
            raise FileNotFoundError("Run scripts/build_dataset.py before --stage upload.")
        cached_comp_dir = out_dir / "cached_competitors" / "competitors"
        cached_comps = (
            {p.name: p.read_text(encoding="utf-8") for p in cached_comp_dir.glob("*.json")}
            if cached_comp_dir.exists()
            else {}
        )
        blob = _pack_local_data_tar_gz(data_dir)
        print(f"[LOCAL] Uploading compressed dataset archive ({len(blob)/(1024**2):.2f} MB) + {len(cached_comps)} cached competitors to Modal CPU...")
        res = upload_and_verify_data_cpu.remote(blob, cached_comps)
        print("[LOCAL] CPU Upload Verified:", json.dumps(res, indent=2))
        return

    if stage == "train_and_bench":
        t_all = time.perf_counter()
        tok = _resolve_local_hf_token(hf_token)

        comp_results: dict[str, Any] = {}
        cached_comp_dir = out_dir / "cached_competitors" / "competitors"
        if cached_comp_dir.exists():
            for p in sorted(cached_comp_dir.glob("*.json")):
                comp_results[p.stem] = json.loads(p.read_text(encoding="utf-8"))

        comp_future = []
        if not skip_extra_competitors:
            remaining_specs = [c for c in COMPETITOR_SPECS if c["slug"] not in comp_results]
            comp_future = [(c, eval_single_competitor_a100.spawn((c, tok, refresh_eval))) for c in remaining_specs]

        print(f"[LOCAL] Fanning out A100-80GB Training for sizes={active_sizes} (max_sft_rows={max_sft_rows or 'all'}, periodic vol.commit enabled)...")
        train_summaries = list(train_single_size_a100.map([(sz, tok, force_train, max_sft_rows) for sz in active_sizes]))
        print("[LOCAL] Finished SFT + RPO-DPO + WARP:", json.dumps(train_summaries, indent=2))

        print(f"[LOCAL] Running Pareto Selection + 1-Shot Guardrail Eval + GGUF Export for {active_sizes}...")
        size_eval_results = list(eval_and_export_size_a100.map([(sz, tok, refresh_eval) for sz in active_sizes]))

        for c_spec, fut in comp_future:
            try:
                comp_results[c_spec["slug"]] = fut.get()
            except Exception as exc:
                print(f"[WARN] Competitor {c_spec['display_name']} failed: {exc}")

        pareto_report = {
            "models": {r["size"]: {k: v for k, v in r.items() if k != "checksums"} for r in size_eval_results},
            "training_summaries": {t["size"]: t for t in train_summaries},
        }
        all_checksums: dict[str, Any] = {}
        for r in size_eval_results:
            all_checksums.update(r["checksums"])

        bench_report = {
            "swiftmcp": {r["size"]: r["winner_metrics"] for r in size_eval_results},
            "selected_winners": {r["size"]: r["selected_winner"] for r in size_eval_results},
            "competitors": comp_results,
            "total_wall_clock_sec": round(time.perf_counter() - t_all, 1),
        }

        (out_dir / "pareto_selection_report.json").write_text(json.dumps(pareto_report, indent=2, ensure_ascii=False), encoding="utf-8")
        (out_dir / "benchmark_report.json").write_text(json.dumps(bench_report, indent=2, ensure_ascii=False), encoding="utf-8")
        (out_dir / "checksums.json").write_text(json.dumps(all_checksums, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[LOCAL] Saved pareto_selection_report.json, benchmark_report.json, and checksums.json!")
        return

    if stage == "publish":
        tok = _resolve_local_hf_token(hf_token)
        if not tok:
            raise ValueError("HF_TOKEN is required for --stage publish.")
        cards_by_size = {
            sz: (out_dir / f"HF_MODEL_CARD_{sz}.md").read_text(encoding="utf-8")
            for sz in ("1.7b", "4b", "8b")
        }
        modelfiles_by_size = {
            sz: (REPO_ROOT / f"Modelfile.{sz}").read_text(encoding="utf-8")
            for sz in ("1.7b", "4b", "8b")
        }
        pub_res = publish_all_to_hf_cpu.remote(
            hf_namespace=hf_namespace,
            hf_token=tok,
            cards_by_size=cards_by_size,
            modelfiles_by_size=modelfiles_by_size,
        )
        (out_dir / "publish_report.json").write_text(json.dumps(pub_res, indent=2, ensure_ascii=False), encoding="utf-8")
        print("[LOCAL] All 6 Hugging Face repos published & cryptographically verified:", json.dumps(pub_res, indent=2))
        return

    raise ValueError(f"Unknown --stage {stage!r}")
