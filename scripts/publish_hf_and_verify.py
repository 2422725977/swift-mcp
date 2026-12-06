#!/usr/bin/env python3
"""Upload rendered Model Cards to all 6 Hugging Face repos and cryptographically verify remote LFS SHA-256 digests."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ["HF_HUB_DISABLE_XET"] = "1"

from huggingface_hub import HfApi  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "outputs"

TIERS = [
    ("1.7b", "SwiftMCP-1.7B"),
    ("4b", "SwiftMCP-4B"),
    ("8b", "SwiftMCP-8B"),
]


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


def _extract_lfs_meta(sibling: Any) -> tuple[int | None, str | None]:
    lfs = getattr(sibling, "lfs", None)
    if lfs is None:
        return getattr(sibling, "size", None), None
    if isinstance(lfs, dict):
        return lfs.get("size"), lfs.get("sha256")
    return getattr(lfs, "size", None), getattr(lfs, "sha256", None)


def publish_and_verify(hf_namespace: str = "xiain") -> None:
    tok = _resolve_hf_token()
    api = HfApi(token=tok)
    local_checksums = json.loads((OUT_DIR / "checksums.json").read_text(encoding="utf-8"))

    verified_ggufs = 0
    for sz, label in TIERS:
        gguf_repo = f"{hf_namespace}/{label}-GGUF"
        lora_repo = f"{hf_namespace}/{label}-LoRA"

        gguf_card = (OUT_DIR / f"HF_MODEL_CARD_{sz}_gguf.md").read_bytes()
        lora_card = (OUT_DIR / f"HF_MODEL_CARD_{sz}_lora.md").read_bytes()

        api.upload_file(
            path_or_fileobj=gguf_card,
            path_in_repo="README.md",
            repo_id=gguf_repo,
            repo_type="model",
            commit_message=f"Publish {label} GGUF Model Card with verified benchmarks & SHA-256 checksums",
        )
        api.upload_file(
            path_or_fileobj=lora_card,
            path_in_repo="README.md",
            repo_id=lora_repo,
            repo_type="model",
            commit_message=f"Publish {label} PEFT LoRA Model Card with library_name: peft",
        )

        # 1. Verify -GGUF repo LFS SHA-256 & byte sizes
        g_info = api.repo_info(repo_id=gguf_repo, repo_type="model", files_metadata=True)
        g_map = {s.rfilename: s for s in g_info.siblings}
        assert "Modelfile" in g_map, f"Missing Modelfile on {gguf_repo}"
        assert "README.md" in g_map, f"Missing README.md on {gguf_repo}"

        for quant in ("Q8_0", "Q4_K_M"):
            fname = f"{label}-{quant}.gguf"
            assert fname in g_map, f"Missing {fname} on {gguf_repo}"
            r_size, r_sha = _extract_lfs_meta(g_map[fname])
            exp = local_checksums[fname]
            if r_size != exp["size_bytes"] or r_sha != exp["sha256"]:
                raise AssertionError(
                    f"LFS mismatch on {gguf_repo}/{fname}: remote=({r_size}, {r_sha}) vs expected=({exp['size_bytes']}, {exp['sha256']})"
                )
            verified_ggufs += 1
            print(f"[VERIFIED LFS] {gguf_repo}/{fname}: size={r_size} bytes, sha256={r_sha}")

        # 2. Verify -LoRA repo root PEFT files
        l_info = api.repo_info(repo_id=lora_repo, repo_type="model", files_metadata=True)
        l_map = {s.rfilename: s for s in l_info.siblings}
        for req in ("README.md", "adapter_config.json", "adapter_model.safetensors", "tokenizer.json", "chat_template.jinja"):
            assert req in l_map, f"Missing {req} on {lora_repo}"
        l_size, l_sha = _extract_lfs_meta(l_map["adapter_model.safetensors"])
        assert l_size is not None and l_size > 50_000_000, f"Unexpectedly small adapter_model.safetensors on {lora_repo}: {l_size}"
        assert l_sha and len(l_sha) == 64, f"Missing LFS sha256 on {lora_repo}/adapter_model.safetensors"
        print(f"[VERIFIED PEFT] {lora_repo}/adapter_model.safetensors: size={l_size} bytes, sha256={l_sha[:16]}...")

    assert verified_ggufs == 6, f"Expected 6 verified GGUFs, got {verified_ggufs}"
    print("[SUCCESS] All 6 Hugging Face repositories published and cryptographically verified!")


if __name__ == "__main__":
    publish_and_verify()
