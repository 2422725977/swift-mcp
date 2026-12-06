"""Tests for rendered bilingual READMEs, HTML section anchors, markdown table column alignment, and 6 HF Model Cards."""

from __future__ import annotations

from pathlib import Path
import re

from huggingface_hub import ModelCard

REPO_ROOT = Path(__file__).resolve().parents[1]


def _assert_markdown_tables_well_formed(md_text: str, label: str) -> None:
    lines = md_text.splitlines()
    in_fence = False
    block: list[str] = []

    def _check_block(tbl: list[str]) -> None:
        if len(tbl) < 2:
            return
        counts = [len(re.split(r"(?<!\\)\|", row.strip().strip("|"))) for row in tbl]
        header_cols = counts[0]
        for idx, c in enumerate(counts[1:], 1):
            assert c == header_cols, (
                f"Column count mismatch in {label} table row {idx}: expected {header_cols} cols, got {c} in {tbl[idx]!r}"
            )

    for ln in lines:
        if ln.strip().startswith("```"):
            if block:
                _check_block(block)
                block = []
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if ln.strip().startswith("|") and ln.strip().endswith("|"):
            block.append(ln)
        else:
            if block:
                _check_block(block)
                block = []
    if block:
        _check_block(block)


def test_bilingual_readmes_anchors_and_links() -> None:
    for fn in ("README.md", "README_zh.md"):
        p = REPO_ROOT / fn
        assert p.exists(), f"Missing {fn}"
        txt = p.read_text(encoding="utf-8")
        assert not re.findall(r"__[A-Z0-9_]+__", txt), f"Unreplaced placeholder in {fn}"
        _assert_markdown_tables_well_formed(txt, fn)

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
    for sz, base_id, label in [
        ("1.7b", "Qwen/Qwen3-1.7B", "SwiftMCP-1.7B"),
        ("4b", "Qwen/Qwen3-4B-Instruct-2507", "SwiftMCP-4B"),
        ("8b", "Qwen/Qwen3-8B", "SwiftMCP-8B"),
    ]:
        assert (REPO_ROOT / f"Modelfile.{sz}").exists()
        gguf_path = out_dir / f"HF_MODEL_CARD_{sz}_gguf.md"
        lora_path = out_dir / f"HF_MODEL_CARD_{sz}_lora.md"
        gguf_card = gguf_path.read_text(encoding="utf-8")
        lora_card = lora_path.read_text(encoding="utf-8")

        for name, card, p in ((f"{sz}_gguf", gguf_card, gguf_path), (f"{sz}_lora", lora_card, lora_path)):
            assert card.startswith("---\nlicense: apache-2.0\n")
            assert f"- {base_id}\n" in card
            assert "model-index:" in card
            assert not re.findall(r"__[A-Z0-9_]+__", card)
            _assert_markdown_tables_well_formed(card, name)
            parsed = ModelCard.load(p)
            assert parsed.data.license == "apache-2.0"

        assert f"# ⚡ {label}-GGUF" in gguf_card
        assert f"# ⚡ {label}-LoRA" in lora_card
        assert "library_name: peft\n" in lora_card
        assert "library_name: peft\n" not in gguf_card
        assert "PeftModel.from_pretrained" in lora_card
        assert f"ollama run hf.co/xiain/{label}-GGUF:Q4_K_M" in gguf_card
