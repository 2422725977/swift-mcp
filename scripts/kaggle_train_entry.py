#!/usr/bin/env python3
"""Kaggle Dual-T4 GPU Training, RPO-DPO, WARP Pareto Selection, GGUF Export & Periodic HF Commit Worker.

Supports two execution modes controlled by `SWIFTMCP_KAGGLE_MODE` / `DEFAULT_KAGGLE_MODE`:
- `"dual_1_7b_4b"`: Spawns isolated `1.7b` worker on GPU 0 and `4b` worker on GPU 1 simultaneously inside one T4x2 Kernel.
- `"single_8b"`: Trains `8b` in an isolated GPU-0 subprocess (4-bit NF4 QLoRA + chunked assistant-only lm_head loss),
  then spawns a fresh `CUDA_VISIBLE_DEVICES="0,1"` subprocess for lossless `fp16` `device_map="auto"` Pareto evaluation & GGUF export.
"""

from __future__ import annotations

import fcntl
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any

DEFAULT_KAGGLE_MODE = "dual_1_7b_4b"

PURE_CHATML_TEMPLATE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- endif %}"
)

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "1.7b": {
        "base_model": "Qwen/Qwen3-1.7B",
        "label": "SwiftMCP-1.7B",
        "sft_lr": 2.5e-4,
        "dpo_lr": 1.0e-5,
        "sft_rows": 8000,
        "dpo_rows": 1120,
        "lora_r": 64,
        "lora_alpha": 128,
        "use_4bit": False,
        "sft_bs": 4,
        "sft_accum": 8,
        "sft_save_steps": 50,
        "dpo_bs": 2,
        "dpo_accum": 8,
        "dpo_save_steps": 35,
        "eval_bs": 24,
    },
    "4b": {
        "base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "label": "SwiftMCP-4B",
        "sft_lr": 2.0e-4,
        "dpo_lr": 8.0e-6,
        "sft_rows": 4800,
        "dpo_rows": 480,
        "lora_r": 64,
        "lora_alpha": 128,
        "use_4bit": True,
        "sft_bs": 2,
        "sft_accum": 16,
        "sft_save_steps": 30,
        "dpo_bs": 1,
        "dpo_accum": 16,
        "dpo_save_steps": 15,
        "eval_bs": 24,
    },
    "8b": {
        "base_model": "Qwen/Qwen3-8B",
        "label": "SwiftMCP-8B",
        "sft_lr": 1.5e-4,
        "dpo_lr": 5.0e-6,
        "sft_rows": 4800,
        "dpo_rows": 480,
        "lora_r": 48,
        "lora_alpha": 96,
        "use_4bit": True,
        "sft_bs": 1,
        "sft_accum": 24,
        "sft_save_steps": 40,
        "dpo_bs": 1,
        "dpo_accum": 16,
        "dpo_save_steps": 15,
        "eval_bs": 16,
    },
}


def _resolve_bundle_paths() -> tuple[Path, Path, str, dict[str, str]]:
    hf_tok_path = next(Path("/kaggle/input").rglob("hf_token.txt"))
    bundle_dir = hf_tok_path.parent

    if (bundle_dir / "swiftmcp_src" / "src" / "swiftmcp").exists():
        work_src = bundle_dir / "swiftmcp_src"
    elif (bundle_dir / "src" / "swiftmcp").exists():
        work_src = bundle_dir
    else:
        work_src = Path("/tmp/swiftmcp_pkg")
        if not (work_src / "src" / "swiftmcp").exists():
            work_src.mkdir(parents=True, exist_ok=True)
            with tarfile.open(bundle_dir / "swiftmcp_src.tar.gz", "r:gz") as tf:
                tf.extractall(path=str(work_src))

    if (bundle_dir / "data_processed" / "train_sft.jsonl").exists():
        data_dir = bundle_dir / "data_processed"
    elif (bundle_dir / "train_sft.jsonl").exists():
        data_dir = bundle_dir
    else:
        data_dir = Path("/tmp/swiftmcp_data")
        if not (data_dir / "train_sft.jsonl").exists():
            data_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(bundle_dir / "data_processed.tar.gz", "r:gz") as tf:
                tf.extractall(path=str(data_dir))

    hf_token = hf_tok_path.read_text(encoding="utf-8").strip()
    modelfiles = json.loads((bundle_dir / "modelfiles.json").read_text(encoding="utf-8"))
    return work_src, data_dir, hf_token, modelfiles


def bootstrap_environment() -> tuple[Path, Path, str, dict[str, str]]:
    """Install compatible packages without touching Kaggle's pre-installed torch, and locate bundle."""
    import torch

    torch_base = torch.__version__.split("+")[0]
    pin_file = Path("/tmp/torch_pin.txt")
    pin_file.write_text(f"torch=={torch_base}\n", encoding="utf-8")

    print(
        f"[BOOT] Pre-installed PyTorch={torch.__version__}, CUDA={torch.cuda.is_available()}, "
        f"GPUs={torch.cuda.device_count()}",
        flush=True,
    )
    pkgs = [
        "transformers>=4.51.0,<5.0.0",
        "peft>=0.15.0",
        "accelerate>=1.2.0",
        "datasets>=3.0.0",
        "huggingface_hub>=0.26.0",
        "fastjsonschema>=2.19.0",
        "jsonschema>=4.22.0",
        "gguf>=0.10.0",
        "sentencepiece",
        "protobuf",
    ]
    if torch.cuda.is_available():
        pkgs.append("bitsandbytes>=0.45.0")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-c", str(pin_file), "-U", *pkgs],
        check=True,
    )

    work_src, data_dir, hf_token, modelfiles = _resolve_bundle_paths()
    print(f"[BOOT] Resolved work_src={work_src}, data_dir={data_dir}", flush=True)
    os.environ["HF_TOKEN"] = hf_token
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
    os.environ["HF_HUB_ETAG_TIMEOUT"] = "60"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.path.insert(0, str(work_src / "src"))
    return work_src, data_dir, hf_token, modelfiles


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _ensure_llama_cpp() -> Path:
    llama_dir = Path("/tmp/llama_cpp")
    quant_bin = llama_dir / "build" / "bin" / "llama-quantize"
    if quant_bin.exists():
        return llama_dir
    if llama_dir.exists():
        shutil.rmtree(llama_dir)
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)],
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-e", str(llama_dir / "gguf-py")],
        check=True,
    )
    subprocess.run(
        ["cmake", "-B", str(llama_dir / "build"), "-S", str(llama_dir), "-DGGML_CUDA=OFF", "-DCMAKE_BUILD_TYPE=Release"],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", str(llama_dir / "build"), "--target", "llama-quantize", "-j", "4"],
        check=True,
    )
    return llama_dir


def _batched_generate(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    max_new_tokens: int = 256,
    max_input_length: int = 8192,
    initial_bs: int = 16,
) -> list[str]:
    import torch

    if not prompts:
        return []
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    indexed = sorted(enumerate(prompts), key=lambda x: len(x[1]), reverse=True)
    outputs = [""] * len(prompts)
    cur_bs = initial_bs
    pos = 0
    first_dev = next(model.parameters()).device

    while pos < len(indexed):
        max_chars_here = len(indexed[pos][1])
        eff_bs = cur_bs
        if max_chars_here > 14000:
            eff_bs = min(eff_bs, 4)
        elif max_chars_here > 9000:
            eff_bs = min(eff_bs, 8)
        batch_slice = indexed[pos : pos + eff_bs]
        batch_prompts = [p for _, p in batch_slice]
        try:
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_input_length,
            ).to(first_dev)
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
            decoded = tokenizer.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)
            for (orig_i, _), txt in zip(batch_slice, decoded):
                outputs[orig_i] = txt.strip()
            pos += len(batch_slice)
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            if eff_bs <= 1:
                raise
            cur_bs = max(1, eff_bs // 2)
            print(f"[EVAL OOM] Stepped batch size down to {cur_bs}", flush=True)
    return outputs


def _probe_latency_bs1(model: Any, tokenizer: Any, sample_prompts: list[str], n: int = 20) -> dict[str, Any]:
    import torch

    probes = sample_prompts[:n]
    for p in probes[:2]:
        _batched_generate(model, tokenizer, [p], max_new_tokens=160, initial_bs=1)
    torch.cuda.synchronize()
    lats: list[float] = []
    chars: list[int] = []
    for p in probes:
        t0 = time.perf_counter()
        out = _batched_generate(model, tokenizer, [p], max_new_tokens=192, initial_bs=1)[0]
        torch.cuda.synchronize()
        lats.append((time.perf_counter() - t0) * 1000.0)
        chars.append(len(out))
    s_lat = sorted(lats)
    return {
        "samples": len(probes),
        "p50_ms": round(s_lat[len(s_lat) // 2], 1),
        "p95_ms": round(s_lat[min(len(s_lat) - 1, int(len(s_lat) * 0.95))], 1),
        "mean_ms": round(sum(s_lat) / len(s_lat), 1),
        "avg_output_chars": round(sum(chars) / len(chars), 1),
        "eval_gpu": torch.cuda.get_device_name(0),
    }


def _repo_files_set(api: Any, repo_id: str) -> set[str]:
    try:
        info = api.repo_info(repo_id=repo_id, repo_type="model")
        return {s.rfilename for s in info.siblings}
    except Exception:
        return set()


def _download_subfolder_from_hf(api: Any, repo_id: str, prefix: str, local_dst: Path, hf_token: str) -> None:
    from huggingface_hub import hf_hub_download

    local_dst.mkdir(parents=True, exist_ok=True)
    files = _repo_files_set(api, repo_id)
    plen = len(prefix.rstrip("/")) + 1
    for rf in sorted(files):
        if rf.startswith(prefix.rstrip("/") + "/"):
            rel = rf[plen:]
            if not rel:
                continue
            cached = hf_hub_download(repo_id=repo_id, repo_type="model", filename=rf, token=hf_token)
            target = local_dst / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cached, target)


def _tokenize_assistant_only_sft(
    rows: list[dict[str, Any]],
    tokenizer: Any,
    max_seq_len: int = 3200,
) -> list[dict[str, list[int]]]:
    """Tokenize ChatML messages masking everything except the final gold assistant turn (`labels=-100`)."""
    encoded: list[dict[str, list[int]]] = []
    for r in rows:
        msgs = r["messages"]
        prefix_txt = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        full_txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        p_ids = tokenizer(prefix_txt, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_txt, add_special_tokens=False)["input_ids"]
        comp_ids = f_ids[len(p_ids) :]
        if not comp_ids:
            comp_ids = tokenizer(msgs[-1]["content"] + (tokenizer.eos_token or "<|im_end|>"), add_special_tokens=False)[
                "input_ids"
            ]
        if len(p_ids) + len(comp_ids) > max_seq_len:
            keep_p = max(64, max_seq_len - len(comp_ids))
            p_ids = p_ids[-keep_p:]
            comp_ids = comp_ids[: max_seq_len - len(p_ids)]
        input_ids = p_ids + comp_ids
        labels = ([-100] * len(p_ids)) + comp_ids
        encoded.append(
            {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": labels,
            }
        )
    return encoded


def _tokenize_dpo_pair(
    row: dict[str, Any],
    tokenizer: Any,
    max_seq_len: int = 3200,
) -> dict[str, list[int]]:
    eos = tokenizer.eos_token or "<|im_end|>"
    p_txt = tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
    p_ids = tokenizer(p_txt, add_special_tokens=False)["input_ids"]
    c_comp = tokenizer(row["chosen"] + eos + "\n", add_special_tokens=False)["input_ids"]
    r_comp = tokenizer(row["rejected"] + eos + "\n", add_special_tokens=False)["input_ids"]

    max_comp = max(len(c_comp), len(r_comp))
    if len(p_ids) + max_comp > max_seq_len:
        keep_p = max(64, max_seq_len - max_comp)
        p_ids = p_ids[-keep_p:]

    c_ids = (p_ids + c_comp)[:max_seq_len]
    c_lbl = (([-100] * len(p_ids)) + c_comp)[:max_seq_len]
    r_ids = (p_ids + r_comp)[:max_seq_len]
    r_lbl = (([-100] * len(p_ids)) + r_comp)[:max_seq_len]
    return {
        "c_input_ids": c_ids,
        "c_attention_mask": [1] * len(c_ids),
        "c_labels": c_lbl,
        "r_input_ids": r_ids,
        "r_attention_mask": [1] * len(r_ids),
        "r_labels": r_lbl,
    }


def run_train_stage(
    size_key: str,
    work_src: Path,
    data_dir: Path,
    hf_token: str,
    hf_namespace: str = "xiain",
) -> None:
    """Phase 1 (Chunked Assistant-Only SFT) + Phase 2 (Chunked RPO-DPO) + Phase 3 (WARP) on single GPU."""
    if str(work_src / "src") not in sys.path:
        sys.path.insert(0, str(work_src / "src"))

    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    from datasets import Dataset
    from huggingface_hub import HfApi
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from safetensors.torch import load_file, save_file
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )
    from transformers.trainer_utils import get_last_checkpoint

    spec = MODEL_SPECS[size_key]
    base_model = spec["base_model"]
    label = spec["label"]
    lora_repo = f"{hf_namespace}/{label}-LoRA"
    gguf_repo = f"{hf_namespace}/{label}-GGUF"

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=lora_repo, repo_type="model", private=False, exist_ok=True)
    api.create_repo(repo_id=gguf_repo, repo_type="model", private=False, exist_ok=True)

    major_cc, minor_cc = torch.cuda.get_device_capability(0)
    use_bf16 = major_cc >= 8
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(
        f"[{label} TRAIN] GPU={torch.cuda.get_device_name(0)} (sm_{major_cc}{minor_cc}), "
        f"dtype={compute_dtype}, visible_gpus={torch.cuda.device_count()}",
        flush=True,
    )

    ckpt_root = Path(f"/tmp/ckpt_{size_key}")
    sft_dir = ckpt_root / "sft_lora"
    dpo_dir = ckpt_root / "dpo_lora"
    warp_dir = ckpt_root / "warp_lora"
    warp80_dir = ckpt_root / "warp80_lora"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    lora_remote_files = _repo_files_set(api, lora_repo)

    class _HFPeriodicCommitCallback(TrainerCallback):
        def __init__(self, stage_name: str, local_work: Path) -> None:
            self.stage_name = stage_name
            self.local_work = local_work

        def on_save(self, cb_args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            latest = get_last_checkpoint(str(self.local_work))
            if latest:
                try:
                    api.upload_folder(
                        folder_path=latest,
                        path_in_repo=f"ckpt_progress/{self.stage_name}_latest",
                        repo_id=lora_repo,
                        repo_type="model",
                        ignore_patterns=["optimizer.pt", "scheduler.pt", "rng_state*.pth"],
                        commit_message=f"[Auto-Commit] {label} {self.stage_name} step {state.global_step}",
                    )
                    print(
                        f"[{label} COMMIT] Uploaded {self.stage_name} step {state.global_step} to {lora_repo}",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"[{label} COMMIT WARN] Transient HF upload error: {exc}", flush=True)
            return control

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.chat_template = PURE_CHATML_TEMPLATE
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = int(tokenizer.pad_token_id)

    def _load_train_base() -> Any:
        if spec["use_4bit"]:
            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
            )
            m = AutoModelForCausalLM.from_pretrained(
                base_model,
                quantization_config=bnb,
                torch_dtype=compute_dtype,
                device_map={"": 0},
                attn_implementation="sdpa",
            )
            m = prepare_model_for_kbit_training(m, use_gradient_checkpointing=True)
            # Keep frozen 2D embedding & lm_head matrices in compute_dtype (saves 2.5 GiB static VRAM on 8B!)
            for _, p in m.named_parameters():
                if not p.requires_grad and p.dtype == torch.float32 and p.ndim >= 2:
                    p.data = p.data.to(compute_dtype)
            m.enable_input_require_grads()
        else:
            m = AutoModelForCausalLM.from_pretrained(
                base_model,
                torch_dtype=compute_dtype,
                device_map={"": 0},
                attn_implementation="sdpa",
            )
            m.enable_input_require_grads()
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        m.config.use_cache = False
        return m

    def _cast_trainable_fp32(m: Any) -> None:
        for p in m.parameters():
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.to(torch.float32)

    def _chunked_assistant_ce_loss(hidden_states: Any, labels: Any, lm_head: Any, chunk_tokens: int = 128) -> Any:
        shift_h = hidden_states[:, :-1, :]
        shift_y = labels[:, 1:].to(shift_h.device)
        valid_cnt = (shift_y != -100).sum().clamp(min=1)
        tot_loss = shift_h[:, -1, :].sum() * 0.0

        def _slice_ce(hs: Any, ys: Any) -> Any:
            lg = lm_head(hs.to(lm_head.weight.dtype)).float()
            return F.cross_entropy(lg.reshape(-1, lg.size(-1)), ys.reshape(-1), ignore_index=-100, reduction="sum")

        seq_m1 = shift_h.size(1)
        for st in range(0, seq_m1, chunk_tokens):
            ys = shift_y[:, st : st + chunk_tokens]
            if (ys != -100).any():
                hs = shift_h[:, st : st + chunk_tokens, :]
                if torch.is_grad_enabled() and hs.requires_grad:
                    step_sum = checkpoint(_slice_ce, hs, ys, use_reentrant=False)
                else:
                    step_sum = _slice_ce(hs, ys)
                tot_loss = tot_loss + step_sum
        return tot_loss / valid_cnt.float()

    def _chunked_seq_logprob(hidden_states: Any, labels: Any, lm_head: Any, chunk_tokens: int = 128) -> tuple[Any, Any]:
        shift_h = hidden_states[:, :-1, :]
        shift_y = labels[:, 1:].to(shift_h.device)
        tok_counts = (shift_y != -100).sum(dim=-1)
        seq_sum = shift_h[:, -1, 0] * 0.0

        def _slice_lp(hs: Any, ys: Any) -> Any:
            lg = lm_head(hs.to(lm_head.weight.dtype)).float()
            lp = F.log_softmax(lg, dim=-1)
            mask = ys != -100
            safe_y = ys.masked_fill(~mask, 0)
            return (lp.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1) * mask.float()).sum(dim=-1)

        seq_m1 = shift_h.size(1)
        for st in range(0, seq_m1, chunk_tokens):
            ys = shift_y[:, st : st + chunk_tokens]
            if (ys != -100).any():
                hs = shift_h[:, st : st + chunk_tokens, :]
                if torch.is_grad_enabled() and hs.requires_grad:
                    part = checkpoint(_slice_lp, hs, ys, use_reentrant=False)
                else:
                    part = _slice_lp(hs, ys)
                seq_sum = seq_sum + part
        return seq_sum, tok_counts

    class _ChunkedSFTTrainer(Trainer):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.model_accepts_loss_kwargs = False

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            base_causal = model.get_base_model() if hasattr(model, "get_base_model") else model
            out = base_causal.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                use_cache=False,
            )
            loss = _chunked_assistant_ce_loss(out.last_hidden_state, inputs["labels"], base_causal.lm_head)
            if return_outputs:
                return loss, {"logits": out.last_hidden_state[:, :1, :1].detach()}
            return loss

    class _ChunkedRPODPOTrainer(Trainer):
        def __init__(self, *args: Any, beta: float = 0.20, rpo_alpha: float = 0.50, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.model_accepts_loss_kwargs = False
            self.beta = beta
            self.rpo_alpha = rpo_alpha

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            base_causal = model.get_base_model() if hasattr(model, "get_base_model") else model
            hc = base_causal.model(
                input_ids=inputs["c_input_ids"],
                attention_mask=inputs["c_attention_mask"],
                use_cache=False,
            ).last_hidden_state
            pi_c, n_c = _chunked_seq_logprob(hc, inputs["c_labels"], base_causal.lm_head)
            del hc

            hr = base_causal.model(
                input_ids=inputs["r_input_ids"],
                attention_mask=inputs["r_attention_mask"],
                use_cache=False,
            ).last_hidden_state
            pi_r, _ = _chunked_seq_logprob(hr, inputs["r_labels"], base_causal.lm_head)
            del hr

            ref_c = inputs["ref_c"].to(pi_c.device, dtype=torch.float32)
            ref_r = inputs["ref_r"].to(pi_r.device, dtype=torch.float32)
            dpo_margin = self.beta * ((pi_c - ref_c) - (pi_r - ref_r))
            loss_dpo = -F.logsigmoid(dpo_margin).mean()
            loss_nll = (-pi_c / n_c.clamp(min=1).float()).mean()
            loss = loss_dpo + self.rpo_alpha * loss_nll
            if return_outputs:
                return loss, {"logits": dpo_margin.detach().unsqueeze(-1)}
            return loss

    def _sft_collator(features: list[dict[str, Any]]) -> dict[str, Any]:
        max_l = max(len(f["input_ids"]) for f in features)
        b_ids, b_att, b_lbl = [], [], []
        for f in features:
            pad_n = max_l - len(f["input_ids"])
            b_ids.append(f["input_ids"] + [pad_id] * pad_n)
            b_att.append(f["attention_mask"] + [0] * pad_n)
            b_lbl.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(b_ids, dtype=torch.long),
            "attention_mask": torch.tensor(b_att, dtype=torch.long),
            "labels": torch.tensor(b_lbl, dtype=torch.long),
        }

    def _dpo_collator(features: list[dict[str, Any]]) -> dict[str, Any]:
        max_c = max(len(f["c_input_ids"]) for f in features)
        max_r = max(len(f["r_input_ids"]) for f in features)
        c_ids, c_att, c_lbl = [], [], []
        r_ids, r_att, r_lbl = [], [], []
        ref_c, ref_r = [], []
        for f in features:
            pc = max_c - len(f["c_input_ids"])
            pr = max_r - len(f["r_input_ids"])
            c_ids.append(f["c_input_ids"] + [pad_id] * pc)
            c_att.append(f["c_attention_mask"] + [0] * pc)
            c_lbl.append(f["c_labels"] + [-100] * pc)
            r_ids.append(f["r_input_ids"] + [pad_id] * pr)
            r_att.append(f["r_attention_mask"] + [0] * pr)
            r_lbl.append(f["r_labels"] + [-100] * pr)
            ref_c.append(float(f["ref_c"]))
            ref_r.append(float(f["ref_r"]))
        return {
            "c_input_ids": torch.tensor(c_ids, dtype=torch.long),
            "c_attention_mask": torch.tensor(c_att, dtype=torch.long),
            "c_labels": torch.tensor(c_lbl, dtype=torch.long),
            "r_input_ids": torch.tensor(r_ids, dtype=torch.long),
            "r_attention_mask": torch.tensor(r_att, dtype=torch.long),
            "r_labels": torch.tensor(r_lbl, dtype=torch.long),
            "ref_c": torch.tensor(ref_c, dtype=torch.float32),
            "ref_r": torch.tensor(ref_r, dtype=torch.float32),
        }

    t_train0 = time.perf_counter()
    sft_loss = 0.0
    dpo_loss = 0.0

    # ── Phase 1: Chunked Assistant-Only SFT (or Resume from HF) ──
    if "variants/sft/adapter_model.safetensors" in lora_remote_files:
        print(f"[{label} RESUME] Found completed variants/sft on {lora_repo}; reusing!", flush=True)
        _download_subfolder_from_hf(api, lora_repo, "variants/sft", sft_dir, hf_token)
    else:
        train_sft_rows = _load_jsonl(data_dir / "train_sft.jsonl")[: spec["sft_rows"]]
        val_sft_rows = _load_jsonl(data_dir / "val_sft.jsonl")[:320]

        sft_work = ckpt_root / "sft_work"
        sft_work.mkdir(parents=True, exist_ok=True)
        m_sft = _load_train_base()

        sft_max_steps = -1
        eff_sft_lr = spec["sft_lr"]
        eff_warmup = 12
        if "ckpt_progress/sft_latest/adapter_model.safetensors" in lora_remote_files:
            resume_sft_dir = ckpt_root / "sft_partial_resume"
            _download_subfolder_from_hf(api, lora_repo, "ckpt_progress/sft_latest", resume_sft_dir, hf_token)
            st_file = resume_sft_dir / "trainer_state.json"
            done_steps = json.loads(st_file.read_text(encoding="utf-8")).get("global_step", 0) if st_file.exists() else 0
            total_steps = max(1, len(train_sft_rows) // (spec["sft_bs"] * spec["sft_accum"]))
            if 0 < done_steps < total_steps:
                m_sft = PeftModel.from_pretrained(m_sft, str(resume_sft_dir), is_trainable=True)
                sft_max_steps = total_steps - done_steps
                # group_by_length trained longest examples first; sort descending so slice takes the remaining shorter examples!
                train_sft_rows = sorted(
                    train_sft_rows,
                    key=lambda r: sum(len(m["content"]) for m in r["messages"]),
                    reverse=True,
                )
                skip_n = min(len(train_sft_rows) - 32, done_steps * spec["sft_bs"] * spec["sft_accum"])
                train_sft_rows = train_sft_rows[skip_n:]
                eff_sft_lr = spec["sft_lr"] * 0.55
                eff_warmup = 4
                print(
                    f"[{label} RESUME] Warm-starting SFT from HF step {done_steps}/{total_steps} "
                    f"(remaining={sft_max_steps} short steps, lr={eff_sft_lr})",
                    flush=True,
                )
            else:
                peft_cfg = LoraConfig(
                    r=spec["lora_r"],
                    lora_alpha=spec["lora_alpha"],
                    lora_dropout=0.0,
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                )
                m_sft = get_peft_model(m_sft, peft_cfg)
        else:
            peft_cfg = LoraConfig(
                r=spec["lora_r"],
                lora_alpha=spec["lora_alpha"],
                lora_dropout=0.0,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
            m_sft = get_peft_model(m_sft, peft_cfg)

        _cast_trainable_fp32(m_sft)

        print(f"[{label} TRAIN] Tokenizing {len(train_sft_rows)} SFT examples (assistant-only loss)...", flush=True)
        train_ds = Dataset.from_list(_tokenize_assistant_only_sft(train_sft_rows, tokenizer, max_seq_len=3200))
        val_ds = Dataset.from_list(_tokenize_assistant_only_sft(val_sft_rows, tokenizer, max_seq_len=3200))

        ta_sig = set(inspect.signature(TrainingArguments.__init__).parameters)
        ta_kw: dict[str, Any] = dict(
            output_dir=str(sft_work),
            learning_rate=eff_sft_lr,
            num_train_epochs=1.0,
            max_steps=sft_max_steps,
            per_device_train_batch_size=spec["sft_bs"],
            gradient_accumulation_steps=spec["sft_accum"],
            per_device_eval_batch_size=spec["sft_bs"],
            prediction_loss_only=True,
            remove_unused_columns=False,
            warmup_steps=eff_warmup,
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            optim="paged_adamw_8bit" if spec["use_4bit"] else "adamw_torch",
            eval_strategy="steps",
            eval_steps=spec["sft_save_steps"],
            save_strategy="steps",
            save_steps=spec["sft_save_steps"],
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            logging_steps=10,
            bf16=use_bf16,
            fp16=not use_bf16,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            report_to="none",
            seed=42,
        )
        if "group_by_length" in ta_sig:
            ta_kw["group_by_length"] = True

        sft_trainer = _ChunkedSFTTrainer(
            model=m_sft,
            args=TrainingArguments(**ta_kw),
            train_dataset=train_ds,
            eval_dataset=val_ds,
            data_collator=_sft_collator,
            callbacks=[_HFPeriodicCommitCallback("sft", sft_work)],
        )
        sft_out = sft_trainer.train()
        sft_loss = round(float(sft_out.training_loss), 4)
        m_sft.save_pretrained(str(sft_dir))
        tokenizer.chat_template = PURE_CHATML_TEMPLATE
        tokenizer.save_pretrained(str(sft_dir))
        shutil.rmtree(sft_work, ignore_errors=True)
        api.upload_folder(
            folder_path=str(sft_dir),
            path_in_repo="variants/sft",
            repo_id=lora_repo,
            repo_type="model",
            commit_message=f"[Commit] {label} SFT complete (loss={sft_loss})",
        )
        del sft_trainer, m_sft
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[{label} TRAIN] SFT complete (loss={sft_loss}) & committed to HF!", flush=True)

    # ── Phase 2: Chunked RPO-Stabilized DPO (or Resume from HF) ──
    if "variants/dpo/adapter_model.safetensors" in lora_remote_files:
        print(f"[{label} RESUME] Found completed variants/dpo on {lora_repo}; reusing!", flush=True)
        _download_subfolder_from_hf(api, lora_repo, "variants/dpo", dpo_dir, hf_token)
    else:
        train_dpo_rows = _load_jsonl(data_dir / "train_dpo.jsonl")[: spec["dpo_rows"]]
        dpo_work = ckpt_root / "dpo_work"
        dpo_work.mkdir(parents=True, exist_ok=True)
        base_dpo = _load_train_base()
        m_dpo = PeftModel.from_pretrained(base_dpo, str(sft_dir), is_trainable=True)
        _cast_trainable_fp32(m_dpo)

        print(f"[{label} TRAIN] Tokenizing & precomputing reference logprobs for {len(train_dpo_rows)} DPO pairs...", flush=True)
        dpo_items = [_tokenize_dpo_pair(r, tokenizer, max_seq_len=3200) for r in train_dpo_rows]

        # Precompute frozen SFT reference logprobs (since DPO warm-starts from SFT adapter, m_dpo BEFORE updates IS pi_ref!)
        m_dpo.eval()
        base_causal_ref = m_dpo.get_base_model()
        with torch.inference_mode():
            for idx, item in enumerate(dpo_items):
                ci = torch.tensor([item["c_input_ids"]], dtype=torch.long, device="cuda:0")
                ca = torch.tensor([item["c_attention_mask"]], dtype=torch.long, device="cuda:0")
                cl = torch.tensor([item["c_labels"]], dtype=torch.long, device="cuda:0")
                hc = base_causal_ref.model(input_ids=ci, attention_mask=ca, use_cache=False).last_hidden_state
                rc_val, _ = _chunked_seq_logprob(hc, cl, base_causal_ref.lm_head)
                del hc, ci, ca, cl

                ri = torch.tensor([item["r_input_ids"]], dtype=torch.long, device="cuda:0")
                ra = torch.tensor([item["r_attention_mask"]], dtype=torch.long, device="cuda:0")
                rl = torch.tensor([item["r_labels"]], dtype=torch.long, device="cuda:0")
                hr = base_causal_ref.model(input_ids=ri, attention_mask=ra, use_cache=False).last_hidden_state
                rr_val, _ = _chunked_seq_logprob(hr, rl, base_causal_ref.lm_head)
                del hr, ri, ra, rl

                item["ref_c"] = float(rc_val.item())
                item["ref_r"] = float(rr_val.item())
                if (idx + 1) % 200 == 0:
                    print(f"[{label} DPO REF] Precomputed {idx + 1}/{len(dpo_items)} pairs", flush=True)
        m_dpo.train()
        torch.cuda.empty_cache()

        dpo_ds = Dataset.from_list(dpo_items)
        dpo_args = TrainingArguments(
            output_dir=str(dpo_work),
            learning_rate=spec["dpo_lr"],
            num_train_epochs=1.0,
            per_device_train_batch_size=spec["dpo_bs"],
            gradient_accumulation_steps=spec["dpo_accum"],
            max_grad_norm=0.5,
            warmup_steps=8,
            lr_scheduler_type="cosine",
            optim="paged_adamw_8bit" if spec["use_4bit"] else "adamw_torch",
            remove_unused_columns=False,
            save_strategy="steps",
            save_steps=spec["dpo_save_steps"],
            save_total_limit=1,
            logging_steps=10,
            bf16=use_bf16,
            fp16=not use_bf16,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            report_to="none",
            seed=42,
        )
        dpo_trainer = _ChunkedRPODPOTrainer(
            model=m_dpo,
            args=dpo_args,
            train_dataset=dpo_ds,
            data_collator=_dpo_collator,
            callbacks=[_HFPeriodicCommitCallback("dpo", dpo_work)],
            beta=0.20,
            rpo_alpha=0.50,
        )
        dpo_out = dpo_trainer.train()
        dpo_loss = round(float(dpo_out.training_loss), 4)
        m_dpo.save_pretrained(str(dpo_dir))
        tokenizer.chat_template = PURE_CHATML_TEMPLATE
        tokenizer.save_pretrained(str(dpo_dir))
        shutil.rmtree(dpo_work, ignore_errors=True)
        api.upload_folder(
            folder_path=str(dpo_dir),
            path_in_repo="variants/dpo",
            repo_id=lora_repo,
            repo_type="model",
            commit_message=f"[Commit] {label} RPO-DPO complete (loss={dpo_loss})",
        )
        del dpo_trainer, m_dpo, base_dpo
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[{label} TRAIN] DPO complete (loss={dpo_loss}) & committed to HF!", flush=True)

    # ── Phase 3: WARP Weight Interpolation (0.55/0.45 and 0.80/0.20) ──
    sft_sd = load_file(str(sft_dir / "adapter_model.safetensors"))
    dpo_sd = load_file(str(dpo_dir / "adapter_model.safetensors"))
    for w_sft, v_dir, v_tag in [(0.55, warp_dir, "warp"), (0.80, warp80_dir, "warp80")]:
        shutil.copytree(sft_dir, v_dir, dirs_exist_ok=True)
        w_dpo = round(1.0 - w_sft, 2)
        merged = {k: (w_sft * sft_sd[k].float() + w_dpo * dpo_sd[k].float()).to(sft_sd[k].dtype) for k in sft_sd}
        save_file(merged, str(v_dir / "adapter_model.safetensors"))
        if f"variants/{v_tag}/adapter_model.safetensors" not in lora_remote_files:
            api.upload_folder(
                folder_path=str(v_dir),
                path_in_repo=f"variants/{v_tag}",
                repo_id=lora_repo,
                repo_type="model",
                commit_message=f"[Commit] {label} {v_tag} adapter",
            )

    train_elapsed = round(time.perf_counter() - t_train0, 1)
    train_meta = {"sft_loss": sft_loss, "dpo_loss": dpo_loss, "elapsed_sec": train_elapsed}
    (ckpt_root / "train_meta.json").write_text(json.dumps(train_meta, indent=2), encoding="utf-8")
    api.upload_file(
        path_or_fileobj=json.dumps(train_meta, indent=2).encode("utf-8"),
        path_in_repo="variants/train_meta.json",
        repo_id=lora_repo,
        repo_type="model",
        commit_message=f"[Commit] {label} training metadata",
    )


def run_eval_and_export_stage(
    size_key: str,
    work_src: Path,
    data_dir: Path,
    hf_token: str,
    modelfile_txt: str,
    hf_namespace: str = "xiain",
) -> dict[str, Any]:
    """Phase 4 (Pareto Benchmark across SFT/DPO/WARP/WARP80) + Phase 5 (Lossless fp16 -> Q8_0 & Q4_K_M GGUF)."""
    if str(work_src / "src") not in sys.path:
        sys.path.insert(0, str(work_src / "src"))

    import torch
    from huggingface_hub import HfApi, hf_hub_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from swiftmcp.eval_metrics import aggregate_suite_metrics, score_bfcl_ast_match, score_live_mcp_case
    from swiftmcp.guardrail import validate_decision
    from swiftmcp.mock_mcp_servers import LiveMCPBenchCase
    from swiftmcp.peer_adapters import parse_peer_native_output
    from swiftmcp.schema import RouterDecision, build_repair_messages, build_router_messages, parse_router_output

    spec = MODEL_SPECS[size_key]
    base_model = spec["base_model"]
    label = spec["label"]
    lora_repo = f"{hf_namespace}/{label}-LoRA"
    gguf_repo = f"{hf_namespace}/{label}-GGUF"

    api = HfApi(token=hf_token)
    ckpt_root = Path(f"/tmp/ckpt_{size_key}")
    ckpt_root.mkdir(parents=True, exist_ok=True)

    gguf_remote_files = _repo_files_set(api, gguf_repo)
    if f"summary_{size_key}.json" in gguf_remote_files and os.environ.get("SWIFTMCP_FORCE_RERUN") != "1":
        cached_sum = hf_hub_download(repo_id=gguf_repo, repo_type="model", filename=f"summary_{size_key}.json", token=hf_token)
        out_json = Path(f"/kaggle/working/summary_{size_key}.json")
        shutil.copy2(cached_sum, out_json)
        print(f"[{label} RESUME] summary_{size_key}.json already complete on {gguf_repo}!", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    for variant in ("sft", "dpo", "warp", "warp80"):
        v_dir = ckpt_root / f"{variant}_lora"
        if not (v_dir / "adapter_model.safetensors").exists():
            _download_subfolder_from_hf(api, lora_repo, f"variants/{variant}", v_dir, hf_token)

    train_meta_path = ckpt_root / "train_meta.json"
    if train_meta_path.exists():
        train_meta = json.loads(train_meta_path.read_text(encoding="utf-8"))
    else:
        try:
            tm = hf_hub_download(repo_id=lora_repo, repo_type="model", filename="variants/train_meta.json", token=hf_token)
            train_meta = json.loads(Path(tm).read_text(encoding="utf-8"))
        except Exception:
            train_meta = {"sft_loss": 0.0, "dpo_loss": 0.0, "elapsed_sec": 0.0}

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.chat_template = PURE_CHATML_TEMPLATE
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    bench_bfcl = _load_jsonl(data_dir / "bench_bfcl_600.jsonl")
    bench_live = _load_jsonl(data_dir / "bench_live_mcp_360.jsonl")

    bfcl_prompts = [
        tokenizer.apply_chat_template(
            build_router_messages(r["tools"], r["messages"]),
            tokenize=False,
            add_generation_prompt=True,
        )
        for r in bench_bfcl
    ]
    live_prompts = [
        tokenizer.apply_chat_template(
            build_router_messages(c["tools"], c["messages"]),
            tokenize=False,
            add_generation_prompt=True,
        )
        for c in bench_live
    ]

    def _score_bfcl(outs: list[str]) -> tuple[dict[str, float], list[dict[str, Any]]]:
        dets = []
        ast_h = ast_t = irr_h = irr_t = mis_h = mis_t = pk_h = ov_h = 0
        for row, raw in zip(bench_bfcl, outs):
            pred, pk = parse_peer_native_output("swiftmcp", raw)
            if pk:
                pk_h += 1
            cat = row["category"]
            m = score_bfcl_ast_match(pred, row["possible_answers"], cat, parse_ok=pk)
            gr = validate_decision(pred, row["tools"], row["messages"])
            if m:
                ov_h += 1
            if "irrelevance" in cat:
                irr_t += 1
                irr_h += int(m)
            elif "miss_" in cat:
                mis_t += 1
                mis_h += int(m)
            else:
                ast_t += 1
                ast_h += int(m)
            dets.append({"parse_ok": pk, "guardrail_valid": gr.valid, "error_code": gr.error_code, "errors": gr.errors})
        n = len(bench_bfcl)
        return {
            "bfcl_overall_acc": round(ov_h / n * 100.0, 2),
            "bfcl_ast_call_acc": round(ast_h / max(1, ast_t) * 100.0, 2),
            "bfcl_irrelevance_acc": round(irr_h / max(1, irr_t) * 100.0, 2),
            "bfcl_miss_param_func_acc": round(mis_h / max(1, mis_t) * 100.0, 2),
            "strict_json_pct": round(pk_h / n * 100.0, 2),
        }, dets

    def _score_live(outs: list[str]) -> tuple[dict[str, float], list[dict[str, Any]]]:
        recs = []
        pk_h = 0
        for row, raw in zip(bench_live, outs):
            case = LiveMCPBenchCase(
                case_id=row["case_id"],
                domain=row["domain"],
                lang=row["lang"],
                category=row["category"],
                tools=row["tools"],
                messages=row["messages"],
                gold_decision=RouterDecision.model_validate(row["gold_decision"]),
            )
            pred, pk = parse_peer_native_output("swiftmcp", raw)
            pk_h += int(pk)
            rec = score_live_mcp_case(case, pred, track="strict_json", parse_ok=pk)
            gr = validate_decision(pred, case.tools, case.messages)
            rec["parse_ok"] = pk
            rec["error_code"] = gr.error_code
            rec["errors"] = gr.errors
            recs.append(rec)
        agg = aggregate_suite_metrics(recs)
        agg["strict_json_pct"] = round(pk_h / len(bench_live) * 100.0, 2)
        return agg, recs

    n_vis_gpus = torch.cuda.device_count()
    dev_map_eval: Any = "auto" if (size_key in ("4b", "8b") and n_vis_gpus > 1) else {"": 0}
    print(f"[{label} EVAL] visible_gpus={n_vis_gpus}, device_map={dev_map_eval}", flush=True)

    variant_results: list[dict[str, Any]] = []
    for variant in ("sft", "dpo", "warp", "warp80"):
        if f"eval/variant_{variant}.json" in gguf_remote_files:
            ev_cached = hf_hub_download(
                repo_id=gguf_repo,
                repo_type="model",
                filename=f"eval/variant_{variant}.json",
                token=hf_token,
            )
            vp = json.loads(Path(ev_cached).read_text(encoding="utf-8"))
            variant_results.append(vp)
            print(f"[{label} RESUME] Reused cached eval/variant_{variant}.json (Pareto={vp['composite_pareto_score']})", flush=True)
            continue

        t_v0 = time.perf_counter()
        v_dir = ckpt_root / f"{variant}_lora"
        base_ev = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map=dev_map_eval,
            attn_implementation="sdpa",
        )
        ev_model = PeftModel.from_pretrained(base_ev, str(v_dir)).merge_and_unload()
        ev_model.eval()

        outs_b1 = _batched_generate(ev_model, tokenizer, bfcl_prompts, max_new_tokens=256, initial_bs=spec["eval_bs"])
        outs_l1 = _batched_generate(ev_model, tokenizer, live_prompts, max_new_tokens=256, initial_bs=spec["eval_bs"])
        bfcl_std, det_b = _score_bfcl(outs_b1)
        live_std, det_l = _score_live(outs_l1)

        rb_idx, rb_p = [], []
        for idx, (row, det) in enumerate(zip(bench_bfcl, det_b)):
            if not det["parse_ok"] or not det["guardrail_valid"]:
                fb = f"{det['error_code'] or 'JSON_PARSE_ERROR'}: {'; '.join(det['errors'] or ['Malformed JSON'])}"
                rb_idx.append(idx)
                rb_p.append(
                    tokenizer.apply_chat_template(
                        build_repair_messages(row["tools"], row["messages"], outs_b1[idx], fb),
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )

        rl_idx, rl_p = [], []
        for idx, (row, det) in enumerate(zip(bench_live, det_l)):
            if not det["parse_ok"] or not det["guardrail_valid"]:
                fb = f"{det['error_code'] or 'JSON_PARSE_ERROR'}: {'; '.join(det['errors'] or ['Malformed JSON'])}"
                rl_idx.append(idx)
                rl_p.append(
                    tokenizer.apply_chat_template(
                        build_repair_messages(row["tools"], row["messages"], outs_l1[idx], fb),
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )

        outs_bsys = list(outs_b1)
        acc_b = 0
        if rb_p:
            fx_b = _batched_generate(
                ev_model,
                tokenizer,
                rb_p,
                max_new_tokens=256,
                initial_bs=max(8, spec["eval_bs"] // 2),
            )
            for idx, fx in zip(rb_idx, fx_b):
                try:
                    pf = parse_router_output(fx)
                    if validate_decision(pf, bench_bfcl[idx]["tools"], bench_bfcl[idx]["messages"]).valid:
                        outs_bsys[idx] = fx
                        acc_b += 1
                except Exception:
                    pass

        outs_lsys = list(outs_l1)
        acc_l = 0
        if rl_p:
            fx_l = _batched_generate(
                ev_model,
                tokenizer,
                rl_p,
                max_new_tokens=256,
                initial_bs=max(8, spec["eval_bs"] // 2),
            )
            for idx, fx in zip(rl_idx, fx_l):
                try:
                    pf = parse_router_output(fx)
                    if validate_decision(pf, bench_live[idx]["tools"], bench_live[idx]["messages"]).valid:
                        outs_lsys[idx] = fx
                        acc_l += 1
                except Exception:
                    pass

        bfcl_sys, _ = _score_bfcl(outs_bsys)
        live_sys, _ = _score_live(outs_lsys)
        latency = _probe_latency_bs1(ev_model, tokenizer, live_prompts[:20], n=20)

        del ev_model, base_ev
        gc.collect()
        torch.cuda.empty_cache()

        fr_pen = max(0.0, live_std["false_refusal_rate"] - 3.0) * 2.0
        p_score = (
            0.35 * bfcl_std["bfcl_overall_acc"]
            + 0.30 * live_std["live_mcp_ex"]
            + 0.20 * live_std["clarify_f1"]
            + 0.15 * live_std["namespace_trap_ex"]
            - fr_pen
        )
        vp = {
            "size": size_key,
            "variant": variant,
            "composite_pareto_score": round(p_score, 3),
            "repairs_triggered": {"bfcl_600": len(rb_idx), "live_mcp_360": len(rl_idx)},
            "repairs_accepted": {"bfcl_600": acc_b, "live_mcp_360": acc_l},
            "standalone": {"bfcl_600": bfcl_std, "live_mcp_360": live_std},
            "system_guardrail_1shot": {"bfcl_600": bfcl_sys, "live_mcp_360": live_sys},
            "latency_bs1_20": latency,
            "elapsed_sec": round(time.perf_counter() - t_v0, 1),
        }
        variant_results.append(vp)
        api.upload_file(
            path_or_fileobj=json.dumps(vp, indent=2, ensure_ascii=False).encode("utf-8"),
            path_in_repo=f"eval/variant_{variant}.json",
            repo_id=gguf_repo,
            repo_type="model",
            commit_message=f"[Commit] {label} {variant} evaluation report",
        )
        print(
            f"[{label} EVAL] {variant}: Pareto={p_score:.2f}, "
            f"BFCL={bfcl_sys['bfcl_overall_acc']}%, LiveEX={live_sys['live_mcp_ex']}%, "
            f"ClarF1={live_sys['clarify_f1']}%, FR={live_sys['false_refusal_rate']}%",
            flush=True,
        )

    winner = sorted(variant_results, key=lambda x: x["composite_pareto_score"], reverse=True)[0]
    winner_name = winner["variant"]
    best_lora_dir = ckpt_root / f"{winner_name}_lora"

    api.upload_folder(
        folder_path=str(best_lora_dir),
        path_in_repo="",
        repo_id=lora_repo,
        repo_type="model",
        commit_message=f"Publish {label} Pareto-winner ({winner_name}) PEFT LoRA adapter",
    )

    if os.environ.get("SWIFTMCP_SKIP_GGUF_ON_GPU") == "1":
        print(f"[{label} GPU DONE] Winner={winner_name} uploaded; skipping CPU GGUF export on GPU worker to save quota!", flush=True)
        return {
            "size": size_key,
            "label": label,
            "base_model": base_model,
            "training_summary": train_meta,
            "selected_winner": winner_name,
            "winner_metrics": winner,
            "variants": {v["variant"]: v for v in variant_results},
            "checksums": {},
        }

    # ── Phase 5: Lossless fp16 CPU Merge -> Q8_0 & Q4_K_M GGUF + Streaming HF Upload ──
    lock_fd = open("/tmp/gguf_export.lock", "w")
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    try:
        llama_dir = _ensure_llama_cpp()
        merged_dir = Path(f"/tmp/merged_hf_{size_key}")
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        merged_dir.mkdir(parents=True, exist_ok=True)

        print(f"[{label} GGUF] Merging {winner_name} onto fp16 {base_model} on CPU...", flush=True)
        cpu_base = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map="cpu",
        )
        cpu_merged = PeftModel.from_pretrained(cpu_base, str(best_lora_dir)).merge_and_unload()
        cpu_merged.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="4GB")
        tokenizer.chat_template = PURE_CHATML_TEMPLATE
        tokenizer.save_pretrained(str(merged_dir))
        del cpu_merged, cpu_base
        gc.collect()

        f16_path = Path(f"/kaggle/working/{label}-f16.gguf")
        subprocess.run(
            [
                sys.executable,
                str(llama_dir / "convert_hf_to_gguf.py"),
                str(merged_dir),
                "--outfile",
                str(f16_path),
                "--outtype",
                "f16",
            ],
            check=True,
        )
        shutil.rmtree(merged_dir, ignore_errors=True)

        checksums: dict[str, Any] = {}
        q8_path = Path(f"/tmp/{label}-Q8_0.gguf")
        subprocess.run(
            [str(llama_dir / "build" / "bin" / "llama-quantize"), str(f16_path), str(q8_path), "q8_0"],
            check=True,
        )
        q8_sha = _sha256_path(q8_path)
        q8_sz = q8_path.stat().st_size
        checksums[q8_path.name] = {"size_bytes": q8_sz, "size_gb": round(q8_sz / (1024**3), 2), "sha256": q8_sha}

        api.upload_file(
            path_or_fileobj=str(q8_path),
            path_in_repo=q8_path.name,
            repo_id=gguf_repo,
            repo_type="model",
            commit_message=f"[Commit] Upload {q8_path.name} ({checksums[q8_path.name]['size_gb']} GB)",
        )
        print(f"[{label} GGUF] Uploaded {q8_path.name} ({q8_sha[:12]}...)", flush=True)
        q8_path.unlink(missing_ok=True)

        q4_path = Path(f"/tmp/{label}-Q4_K_M.gguf")
        subprocess.run(
            [str(llama_dir / "build" / "bin" / "llama-quantize"), str(f16_path), str(q4_path), "q4_k_m"],
            check=True,
        )
        f16_path.unlink(missing_ok=True)

        q4_sha = _sha256_path(q4_path)
        q4_sz = q4_path.stat().st_size
        checksums[q4_path.name] = {"size_bytes": q4_sz, "size_gb": round(q4_sz / (1024**3), 2), "sha256": q4_sha}

        api.upload_file(
            path_or_fileobj=str(q4_path),
            path_in_repo=q4_path.name,
            repo_id=gguf_repo,
            repo_type="model",
            commit_message=f"[Commit] Upload {q4_path.name} ({checksums[q4_path.name]['size_gb']} GB)",
        )
        print(f"[{label} GGUF] Uploaded {q4_path.name} ({q4_sha[:12]}...)", flush=True)
        q4_path.unlink(missing_ok=True)

        api.upload_file(
            path_or_fileobj=json.dumps(checksums, indent=2).encode("utf-8"),
            path_in_repo="checksums.json",
            repo_id=gguf_repo,
            repo_type="model",
            commit_message=f"Upload {label} GGUF SHA-256 checksums",
        )
        api.upload_file(
            path_or_fileobj=modelfile_txt.encode("utf-8"),
            path_in_repo="Modelfile",
            repo_id=gguf_repo,
            repo_type="model",
            commit_message=f"Upload Ollama Modelfile for {label}",
        )
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()

    summary = {
        "size": size_key,
        "label": label,
        "base_model": base_model,
        "training_summary": train_meta,
        "selected_winner": winner_name,
        "winner_metrics": winner,
        "variants": {v["variant"]: v for v in variant_results},
        "checksums": checksums,
    }
    out_json = Path(f"/kaggle/working/summary_{size_key}.json")
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    api.upload_file(
        path_or_fileobj=out_json.read_bytes(),
        path_in_repo=f"summary_{size_key}.json",
        repo_id=gguf_repo,
        repo_type="model",
        commit_message=f"Upload full {label} training & benchmark summary",
    )
    print(f"[{label}] COMPLETE! Winner={winner_name}, Checksums={list(checksums.keys())}", flush=True)
    return summary


def _spawn_stage_worker(size_key: str, stage: str, cuda_devices: str) -> subprocess.Popen[str]:
    child_env = dict(os.environ)
    child_env["CUDA_VISIBLE_DEVICES"] = cuda_devices
    child_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    child_env["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
    child_env["HF_HUB_ETAG_TIMEOUT"] = "60"
    child_env["TOKENIZERS_PARALLELISM"] = "false"
    child_env["SWIFTMCP_WORKER_SIZE"] = size_key
    child_env["SWIFTMCP_WORKER_STAGE"] = stage
    return subprocess.Popen(
        [sys.executable, "-u", str(Path(__file__).resolve()), "--child-worker"],
        env=child_env,
    )


def _run_model_sequence(size_key: str, gpu_train: str, gpu_eval: str) -> None:
    p_tr = _spawn_stage_worker(size_key, "train", gpu_train)
    rc_tr = p_tr.wait()
    if rc_tr != 0:
        raise RuntimeError(f"[{size_key}] train subprocess failed with rc={rc_tr}")
    p_ev = _spawn_stage_worker(size_key, "eval_export", gpu_eval)
    rc_ev = p_ev.wait()
    if rc_ev != 0:
        raise RuntimeError(f"[{size_key}] eval_export subprocess failed with rc={rc_ev}")


def _run_child_worker_from_env() -> None:
    work_src, data_dir, hf_token, modelfiles = _resolve_bundle_paths()
    os.environ["HF_TOKEN"] = hf_token

    sz = os.environ["SWIFTMCP_WORKER_SIZE"]
    st = os.environ["SWIFTMCP_WORKER_STAGE"]
    if st == "train":
        run_train_stage(sz, work_src, data_dir, hf_token)
    elif st == "eval_export":
        run_eval_and_export_stage(sz, work_src, data_dir, hf_token, modelfiles[sz])
    else:
        raise ValueError(f"Unknown SWIFTMCP_WORKER_STAGE={st}")


def run_cpu_gguf_export_for_ready_models(
    work_src: Path,
    hf_token: str,
    modelfiles: dict[str, str],
    hf_namespace: str = "xiain",
) -> None:
    """Zero-GPU-quota CPU worker: exports lossless fp16 -> Q8_0 & Q4_K_M GGUF + summary_{sz}.json for any evaluated size."""
    import torch
    from huggingface_hub import HfApi, hf_hub_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    api = HfApi(token=hf_token)
    completed_here: list[str] = []

    for size_key in ("1.7b", "4b", "8b"):
        spec = MODEL_SPECS[size_key]
        base_model = spec["base_model"]
        label = spec["label"]
        lora_repo = f"{hf_namespace}/{label}-LoRA"
        gguf_repo = f"{hf_namespace}/{label}-GGUF"

        gguf_files = _repo_files_set(api, gguf_repo)
        if f"summary_{size_key}.json" in gguf_files and os.environ.get("SWIFTMCP_FORCE_RERUN") != "1":
            print(f"[CPU EXPORT] {label} already has summary_{size_key}.json on {gguf_repo}; skipping.", flush=True)
            completed_here.append(size_key)
            continue

        needed_evals = {f"eval/variant_{v}.json" for v in ("sft", "dpo", "warp", "warp80")}
        if not needed_evals.issubset(gguf_files):
            print(f"[CPU EXPORT] {label} missing eval files ({needed_evals - gguf_files}); skipping for now.", flush=True)
            continue

        print(f"[CPU EXPORT] Starting lossless fp16 -> Q8_0 & Q4_K_M GGUF export for {label}...", flush=True)
        variant_results = []
        for v in ("sft", "dpo", "warp", "warp80"):
            ev_p = hf_hub_download(repo_id=gguf_repo, repo_type="model", filename=f"eval/variant_{v}.json", token=hf_token)
            variant_results.append(json.loads(Path(ev_p).read_text(encoding="utf-8")))

        try:
            tm_p = hf_hub_download(repo_id=lora_repo, repo_type="model", filename="variants/train_meta.json", token=hf_token)
            train_meta = json.loads(Path(tm_p).read_text(encoding="utf-8"))
        except Exception:
            train_meta = {"sft_loss": 0.0, "dpo_loss": 0.0, "elapsed_sec": 0.0}
        if not train_meta.get("sft_loss"):
            try:
                st_p = hf_hub_download(repo_id=lora_repo, repo_type="model", filename="ckpt_progress/sft_latest/trainer_state.json", token=hf_token)
                st_d = json.loads(Path(st_p).read_text(encoding="utf-8"))
                losses = [x["loss"] for x in st_d.get("log_history", []) if "loss" in x]
                if losses:
                    train_meta["sft_loss"] = round(float(losses[-1]), 4)
            except Exception:
                pass

        winner = sorted(variant_results, key=lambda x: x["composite_pareto_score"], reverse=True)[0]
        winner_name = winner["variant"]
        best_lora_dir = Path(f"/tmp/cpu_best_{size_key}_{winner_name}")
        if best_lora_dir.exists():
            shutil.rmtree(best_lora_dir)
        _download_subfolder_from_hf(api, lora_repo, f"variants/{winner_name}", best_lora_dir, hf_token)

        api.upload_folder(
            folder_path=str(best_lora_dir),
            path_in_repo="",
            repo_id=lora_repo,
            repo_type="model",
            commit_message=f"Publish {label} Pareto-winner ({winner_name}) PEFT LoRA adapter",
        )

        llama_dir = _ensure_llama_cpp()
        merged_dir = Path(f"/tmp/merged_hf_{size_key}")
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        merged_dir.mkdir(parents=True, exist_ok=True)

        tokenizer = AutoTokenizer.from_pretrained(base_model)
        tokenizer.chat_template = PURE_CHATML_TEMPLATE
        cpu_base = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map="cpu",
        )
        cpu_merged = PeftModel.from_pretrained(cpu_base, str(best_lora_dir)).merge_and_unload()
        cpu_merged.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="4GB")
        tokenizer.save_pretrained(str(merged_dir))
        del cpu_merged, cpu_base
        gc.collect()

        f16_path = Path(f"/kaggle/working/{label}-f16.gguf")
        subprocess.run(
            [
                sys.executable,
                str(llama_dir / "convert_hf_to_gguf.py"),
                str(merged_dir),
                "--outfile",
                str(f16_path),
                "--outtype",
                "f16",
            ],
            check=True,
        )
        shutil.rmtree(merged_dir, ignore_errors=True)
        shutil.rmtree(best_lora_dir, ignore_errors=True)

        checksums: dict[str, Any] = {}
        q8_path = Path(f"/tmp/{label}-Q8_0.gguf")
        subprocess.run(
            [str(llama_dir / "build" / "bin" / "llama-quantize"), str(f16_path), str(q8_path), "q8_0"],
            check=True,
        )
        q8_sha = _sha256_path(q8_path)
        q8_sz = q8_path.stat().st_size
        checksums[q8_path.name] = {"size_bytes": q8_sz, "size_gb": round(q8_sz / (1024**3), 2), "sha256": q8_sha}
        api.upload_file(
            path_or_fileobj=str(q8_path),
            path_in_repo=q8_path.name,
            repo_id=gguf_repo,
            repo_type="model",
            commit_message=f"[Commit] Upload {q8_path.name} ({checksums[q8_path.name]['size_gb']} GB)",
        )
        q8_path.unlink(missing_ok=True)

        q4_path = Path(f"/tmp/{label}-Q4_K_M.gguf")
        subprocess.run(
            [str(llama_dir / "build" / "bin" / "llama-quantize"), str(f16_path), str(q4_path), "q4_k_m"],
            check=True,
        )
        f16_path.unlink(missing_ok=True)

        q4_sha = _sha256_path(q4_path)
        q4_sz = q4_path.stat().st_size
        checksums[q4_path.name] = {"size_bytes": q4_sz, "size_gb": round(q4_sz / (1024**3), 2), "sha256": q4_sha}
        api.upload_file(
            path_or_fileobj=str(q4_path),
            path_in_repo=q4_path.name,
            repo_id=gguf_repo,
            repo_type="model",
            commit_message=f"[Commit] Upload {q4_path.name} ({checksums[q4_path.name]['size_gb']} GB)",
        )
        q4_path.unlink(missing_ok=True)

        api.upload_file(
            path_or_fileobj=json.dumps(checksums, indent=2).encode("utf-8"),
            path_in_repo="checksums.json",
            repo_id=gguf_repo,
            repo_type="model",
            commit_message=f"Upload {label} GGUF SHA-256 checksums",
        )
        api.upload_file(
            path_or_fileobj=modelfiles[size_key].encode("utf-8"),
            path_in_repo="Modelfile",
            repo_id=gguf_repo,
            repo_type="model",
            commit_message=f"Upload Ollama Modelfile for {label}",
        )

        summary = {
            "size": size_key,
            "label": label,
            "base_model": base_model,
            "training_summary": train_meta,
            "selected_winner": winner_name,
            "winner_metrics": winner,
            "variants": {v["variant"]: v for v in variant_results},
            "checksums": checksums,
        }
        out_json = Path(f"/kaggle/working/summary_{size_key}.json")
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        api.upload_file(
            path_or_fileobj=out_json.read_bytes(),
            path_in_repo=f"summary_{size_key}.json",
            repo_id=gguf_repo,
            repo_type="model",
            commit_message=f"Upload full {label} training & benchmark summary",
        )
        print(f"[CPU EXPORT] {label} COMPLETE! Winner={winner_name}, Checksums={list(checksums.keys())}", flush=True)
        completed_here.append(size_key)

    Path("/kaggle/working/cpu_export_done.json").write_text(
        json.dumps({"completed": completed_here}, indent=2),
        encoding="utf-8",
    )


def main_from_mode(mode: str) -> None:
    if "--child-worker" in sys.argv:
        _run_child_worker_from_env()
        return

    work_src, _, hf_token, modelfiles = bootstrap_environment()
    if mode == "cpu_gguf_export":
        run_cpu_gguf_export_for_ready_models(work_src, hf_token, modelfiles)
    elif mode == "single_4b":
        os.environ["SWIFTMCP_SKIP_GGUF_ON_GPU"] = "1"
        _run_model_sequence("4b", "0", "0,1")
        Path("/kaggle/working/kernel_done.json").write_text(
            json.dumps({"completed": ["4b_eval"]}, indent=2),
            encoding="utf-8",
        )
    elif mode == "finish_8b_then_4b":
        os.environ["SWIFTMCP_SKIP_GGUF_ON_GPU"] = "1"
        _run_model_sequence("8b", "0", "0,1")
        _run_model_sequence("4b", "0", "0,1")
        Path("/kaggle/working/kernel_done.json").write_text(
            json.dumps({"completed": ["8b_eval", "4b_eval"]}, indent=2),
            encoding="utf-8",
        )
    elif mode == "dual_1_7b_4b":
        import threading

        errs: list[str] = []

        def _runner(sz: str, g_tr: str, g_ev: str) -> None:
            try:
                _run_model_sequence(sz, g_tr, g_ev)
            except Exception as exc:
                errs.append(f"{sz}: {exc}")

        t1 = threading.Thread(target=_runner, args=("1.7b", "0", "0"), daemon=False)
        t2 = threading.Thread(target=_runner, args=("4b", "1", "0,1"), daemon=False)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        if errs:
            raise RuntimeError("Dual T4 worker error(s): " + " | ".join(errs))
        Path("/kaggle/working/kernel_done.json").write_text(
            json.dumps({"completed": ["1.7b", "4b"]}, indent=2),
            encoding="utf-8",
        )
    elif mode == "single_8b":
        _run_model_sequence("8b", "0", "0,1")
        Path("/kaggle/working/kernel_done.json").write_text(
            json.dumps({"completed": ["8b"]}, indent=2),
            encoding="utf-8",
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    main_from_mode(os.environ.get("SWIFTMCP_KAGGLE_MODE", DEFAULT_KAGGLE_MODE))
