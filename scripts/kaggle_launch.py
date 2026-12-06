#!/usr/bin/env python3
"""Package private dataset bundle and push dual T4x2 Kaggle GPU Kernels for SwiftMCP (1.7B / 4B / 8B)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
KAGGLE_USER = "adm1nx"
DATASET_SLUG = f"{KAGGLE_USER}/swiftmcp-private-bundle"
KAGGLE_BIN = shutil.which("kaggle") or "/opt/anaconda3/bin/kaggle"


def _resolve_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        env_p = Path.home() / ".env"
        if env_p.exists():
            for ln in env_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.startswith("HF_TOKEN="):
                    tok = ln.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    if not tok:
        raise RuntimeError("Missing HF_TOKEN in environment or ~/.env")
    return tok


def _wait_dataset_ready(timeout_sec: int = 120) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        chk = subprocess.run([KAGGLE_BIN, "datasets", "status", DATASET_SLUG], capture_output=True, text=True)
        out = (chk.stdout + " " + chk.stderr).strip().lower()
        if chk.returncode == 0 and "ready" in out:
            print(f"[DATASET] {DATASET_SLUG} status is READY.")
            return
        print(f"[DATASET] Waiting for {DATASET_SLUG} to become ready (current={out!r})...")
        time.sleep(5)
    raise TimeoutError(f"Timed out waiting for Kaggle dataset {DATASET_SLUG} to become ready")


def build_and_push_private_dataset() -> None:
    staging = Path("/tmp/swiftmcp_kaggle_dataset")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Pack data/processed/*.jsonl + manifest.json
        data_dir = REPO_ROOT / "data" / "processed"
        with tarfile.open(staging / "data_processed.tar.gz", "w:gz", compresslevel=6) as tf:
            for p in sorted(data_dir.glob("*")):
                if p.is_file():
                    tf.add(str(p), arcname=p.name)

        # 2. Pack src/swiftmcp
        with tarfile.open(staging / "swiftmcp_src.tar.gz", "w:gz", compresslevel=6) as tf:
            tf.add(str(REPO_ROOT / "src"), arcname="src")

        # 3. Modelfiles + HF token (strictly private Kaggle dataset, wiped immediately in finally)
        modelfiles = {
            sz: (REPO_ROOT / f"Modelfile.{sz}").read_text(encoding="utf-8")
            for sz in ("1.7b", "4b", "8b")
        }
        (staging / "modelfiles.json").write_text(json.dumps(modelfiles, ensure_ascii=False, indent=2), encoding="utf-8")
        (staging / "hf_token.txt").write_text(_resolve_hf_token(), encoding="utf-8")

        meta = {
            "title": "SwiftMCP Private Training Bundle",
            "id": DATASET_SLUG,
            "licenses": [{"name": "Apache 2.0"}],
        }
        (staging / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        chk = subprocess.run([KAGGLE_BIN, "datasets", "status", DATASET_SLUG], capture_output=True, text=True)
        if chk.returncode == 0 and ("ready" in chk.stdout.lower() or "pending" in chk.stdout.lower()):
            print(f"[DATASET] Updating existing private dataset {DATASET_SLUG}...")
            subprocess.run([KAGGLE_BIN, "datasets", "version", "-p", str(staging), "-m", "Update SwiftMCP bundle"], check=True)
        else:
            print(f"[DATASET] Creating new private dataset {DATASET_SLUG}...")
            subprocess.run([KAGGLE_BIN, "datasets", "create", "-p", str(staging)], check=True)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    _wait_dataset_ready(timeout_sec=180)


def push_gpu_kernels(only_slug: str | None = None) -> None:
    entry_code = (REPO_ROOT / "scripts" / "kaggle_train_entry.py").read_text(encoding="utf-8")
    target_marker = 'DEFAULT_KAGGLE_MODE = "dual_1_7b_4b"'
    if target_marker not in entry_code:
        raise RuntimeError(f"Expected {target_marker!r} in scripts/kaggle_train_entry.py")

    kernels = [
        ("swiftmcp-train-1-7b-and-4b-dual-t4", "SwiftMCP Train 1.7B and 4B Dual T4", "dual_1_7b_4b", True),
        ("swiftmcp-train-8b-dual-t4", "SwiftMCP Train 8B Dual T4", "single_8b", True),
        ("swiftmcp-cpu-gguf-export", "SwiftMCP CPU GGUF Export", "cpu_gguf_export", False),
    ]
    for slug, title, mode, use_gpu in kernels:
        if only_slug and slug != only_slug:
            continue
        k_dir = Path(f"/tmp/kaggle_kernel_{slug}")
        if k_dir.exists():
            shutil.rmtree(k_dir)
        k_dir.mkdir(parents=True, exist_ok=True)

        patched_code = entry_code.replace(target_marker, f'DEFAULT_KAGGLE_MODE = "{mode}"', 1)
        compile(patched_code, f"{slug}/train_worker.py", "exec")
        (k_dir / "train_worker.py").write_text(patched_code, encoding="utf-8")

        k_meta = {
            "id": f"{KAGGLE_USER}/{slug}",
            "title": title,
            "code_file": "train_worker.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": use_gpu,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [DATASET_SLUG],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        (k_dir / "kernel-metadata.json").write_text(json.dumps(k_meta, indent=2), encoding="utf-8")
        cmd = [KAGGLE_BIN, "kernels", "push", "-p", str(k_dir)]
        if use_gpu:
            cmd += ["--accelerator", "NvidiaTeslaT4"]
        print(f"[KERNEL] Pushing {KAGGLE_USER}/{slug} (gpu={use_gpu})...")
        subprocess.run(cmd, check=True)


def collect_reports_from_hf(hf_namespace: str = "xiain") -> None:
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    from huggingface_hub import hf_hub_download

    tok = _resolve_hf_token()
    out_dir = REPO_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    size_summaries: dict[str, dict] = {}
    all_checksums: dict[str, dict] = {}
    for sz, label in [("1.7b", "SwiftMCP-1.7B"), ("4b", "SwiftMCP-4B"), ("8b", "SwiftMCP-8B")]:
        p = hf_hub_download(
            repo_id=f"{hf_namespace}/{label}-GGUF",
            repo_type="model",
            filename=f"summary_{sz}.json",
            token=tok,
            force_download=True,
        )
        s = json.loads(Path(p).read_text(encoding="utf-8"))
        size_summaries[sz] = s
        all_checksums.update(s["checksums"])

    comp_results: dict[str, dict] = {}
    cached_comp_dir = out_dir / "cached_competitors" / "competitors"
    if cached_comp_dir.exists():
        for cp in sorted(cached_comp_dir.glob("*.json")):
            comp_results[cp.stem] = json.loads(cp.read_text(encoding="utf-8"))

    pareto_report = {
        "models": {
            sz: {k: v for k, v in s.items() if k not in ("checksums", "training_summary")}
            for sz, s in size_summaries.items()
        },
        "training_summaries": {sz: s["training_summary"] for sz, s in size_summaries.items()},
    }
    bench_report = {
        "swiftmcp": {sz: s["winner_metrics"] for sz, s in size_summaries.items()},
        "selected_winners": {sz: s["selected_winner"] for sz, s in size_summaries.items()},
        "competitors": comp_results,
    }

    (out_dir / "pareto_selection_report.json").write_text(json.dumps(pareto_report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "benchmark_report.json").write_text(json.dumps(bench_report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "checksums.json").write_text(json.dumps(all_checksums, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[COLLECT] Wrote outputs/pareto_selection_report.json, benchmark_report.json, and checksums.json!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["upload_dataset", "push_kernels", "all_launch", "collect"], required=True)
    ap.add_argument("--only-slug", default=None, help="Push only a single kernel slug without disturbing the other")
    args = ap.parse_args()
    if args.stage in ("upload_dataset", "all_launch"):
        build_and_push_private_dataset()
    if args.stage in ("push_kernels", "all_launch"):
        push_gpu_kernels(only_slug=args.only_slug)
    if args.stage == "collect":
        collect_reports_from_hf()


if __name__ == "__main__":
    main()
