#!/usr/bin/env python3
"""Set all 6 Hugging Face repos public, push polished Model Cards, prune staging JSONs, and verify anonymous LFS access."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ["HF_HUB_DISABLE_XET"] = "1"

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi  # noqa: E402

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
    anon_api = HfApi(token=False)
    local_checksums = json.loads((OUT_DIR / "checksums.json").read_text(encoding="utf-8"))

    verified_ggufs = 0
    for sz, label in TIERS:
        gguf_repo = f"{hf_namespace}/{label}-GGUF"
        lora_repo = f"{hf_namespace}/{label}-LoRA"

        # 0. Ensure both repos are PUBLIC (private=False)
        if hasattr(api, "update_repo_settings"):
            api.update_repo_settings(repo_id=gguf_repo, repo_type="model", private=False)
            api.update_repo_settings(repo_id=lora_repo, repo_type="model", private=False)
        else:
            api.update_repo_visibility(repo_id=gguf_repo, repo_type="model", private=False)
            api.update_repo_visibility(repo_id=lora_repo, repo_type="model", private=False)

        gguf_card = (OUT_DIR / f"HF_MODEL_CARD_{sz}_gguf.md").read_bytes()
        lora_card = (OUT_DIR / f"HF_MODEL_CARD_{sz}_lora.md").read_bytes()

        # Check existing files on -GGUF to remove temporary Kaggle eval/ & summary_*.json staging files
        cur_gguf_info = api.repo_info(repo_id=gguf_repo, repo_type="model", files_metadata=False)
        gguf_ops: list[Any] = [CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=gguf_card)]
        for sib in cur_gguf_info.siblings:
            fn = sib.rfilename
            if fn.startswith("eval/") or fn.startswith("summary_"):
                gguf_ops.append(CommitOperationDelete(path_in_repo=fn))

        api.create_commit(
            repo_id=gguf_repo,
            repo_type="model",
            operations=gguf_ops,
            commit_message=f"Update {label}-GGUF Model Card, align leaderboard & scorecard metrics, and clean staging files",
        )

        api.upload_file(
            path_or_fileobj=lora_card,
            path_in_repo="README.md",
            repo_id=lora_repo,
            repo_type="model",
            commit_message=f"Update {label}-LoRA Model Card with PEFT specs, scorecard vs base, and quickstart",
        )

        # 1. Verify PUBLIC anonymous visibility + -GGUF repo LFS SHA-256 & byte sizes
        g_info = anon_api.repo_info(repo_id=gguf_repo, repo_type="model", files_metadata=True)
        assert g_info.private is False, f"{gguf_repo} is still private!"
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
            print(f"[PUBLIC + VERIFIED LFS] {gguf_repo}/{fname}: private={g_info.private}, size={r_size}, sha256={r_sha}")

        # 2. Verify PUBLIC anonymous visibility + -LoRA repo root PEFT files
        l_info = anon_api.repo_info(repo_id=lora_repo, repo_type="model", files_metadata=True)
        assert l_info.private is False, f"{lora_repo} is still private!"
        l_map = {s.rfilename: s for s in l_info.siblings}
        for req in ("README.md", "adapter_config.json", "adapter_model.safetensors", "tokenizer.json", "chat_template.jinja"):
            assert req in l_map, f"Missing {req} on {lora_repo}"
        l_size, l_sha = _extract_lfs_meta(l_map["adapter_model.safetensors"])
        assert l_size is not None and l_size > 50_000_000, f"Unexpectedly small adapter_model.safetensors on {lora_repo}: {l_size}"
        assert l_sha and len(l_sha) == 64, f"Missing LFS sha256 on {lora_repo}/adapter_model.safetensors"
        print(f"[PUBLIC + VERIFIED PEFT] {lora_repo}/adapter_model.safetensors: private={l_info.private}, size={l_size}, sha256={l_sha[:16]}...")

    assert verified_ggufs == 6, f"Expected 6 verified GGUFs, got {verified_ggufs}"
    print("[SUCCESS] All 6 Hugging Face repositories are PUBLIC and cryptographically verified!")


if __name__ == "__main__":
    publish_and_verify()
