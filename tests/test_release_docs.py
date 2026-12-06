"""Tests for rendered bilingual READMEs, HTML section anchors, local links, and 6 HF Model Cards."""

from __future__ import annotations

from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_bilingual_readmes_anchors_and_links() -> None:
    for fn in ("README.md", "README_zh.md"):
        p = REPO_ROOT / fn
        assert p.exists(), f"Missing {fn}"
        txt = p.read_text(encoding="utf-8")
        assert not re.findall(r"__[A-Z0-9_]+__", txt), f"Unreplaced placeholder in {fn}"

        defined_ids = set(re.findall(r'<a id="([^"]+)"></a>', txt))
        for required_id in ("why-swiftmcp", "architecture", "benchmarks", "downloads", "quickstart", "contract", "limitations"):
            assert required_id in defined_ids, f"Missing <a id='{required_id}'> in {fn}"

        for target in re.findall(r"\]\(([^)]+)\)", txt):
            if target.startswith(("http://", "https://")):
                continue
            if target.startswith("#"):
                anchor = target[1:]
                assert anchor in defined_ids, f"Broken anchor #{anchor} in {fn}"
            else:
                rel_path = target.split("#", 1)[0]
                assert (REPO_ROOT / rel_path).exists(), f"Broken relative path {rel_path} in {fn}"


def test_rendered_hf_model_cards_and_modelfiles() -> None:
    out_dir = REPO_ROOT / "outputs"
    for sz, base_id in [
        ("1.7b", "Qwen/Qwen3-1.7B"),
        ("4b", "Qwen/Qwen3-4B-Instruct-2507"),
        ("8b", "Qwen/Qwen3-8B"),
    ]:
        assert (REPO_ROOT / f"Modelfile.{sz}").exists()
        gguf_card = (out_dir / f"HF_MODEL_CARD_{sz}_gguf.md").read_text(encoding="utf-8")
        lora_card = (out_dir / f"HF_MODEL_CARD_{sz}_lora.md").read_text(encoding="utf-8")

        for card in (gguf_card, lora_card):
            assert card.startswith("---\nlicense: apache-2.0\n")
            assert f"- {base_id}\n" in card
            assert "model-index:" in card
            assert not re.findall(r"__[A-Z0-9_]+__", card)

        assert "library_name: peft\n" in lora_card
        assert "library_name: peft\n" not in gguf_card
