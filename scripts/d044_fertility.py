"""D-044: tokens per word of each model's tokenizer on the parallel FLORES sentences of the bench.

Uses each model's full Hugging Face tokenizer (some ship only a SentencePiece model), so the same
counting applies to every model, including the two vocabulary swaps. Run in the vLLM venv:
    PYTHONPATH=src ~/.cache/indicspec/venv-vllm/bin/python scripts/d044_fertility.py \
        --out results/tables/d044_tokens_per_word.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from transformers import AutoTokenizer

from indicspec.harness.sweep import target_dir
from indicspec.tokens.taxcheck import bench_texts

REPO = Path(__file__).resolve().parents[1]
MODELS = [
    "qwen3-4b", "qwen3-8b", "qwen2.5-7b", "gemma-4-e4b", "navarasa-7b", "openhathi-7b",
    "tamil-llama-7b", "sarvam-1", "qwen3-4b-swap", "openhathi-7b-swap",
]  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    targets = yaml.safe_load((REPO / "configs/models.yaml").read_text(encoding="utf-8"))["targets"]
    texts = bench_texts(REPO / "data/bench")
    out: dict[str, dict[str, float]] = {}
    for m in MODELS:
        try:
            tok = AutoTokenizer.from_pretrained(target_dir(targets[m]))
        except Exception as e:  # missing swap etc.
            print(m, "skipped:", e)
            continue
        out[m] = {}
        for lang, items in sorted(texts.items()):
            ids = list(items)
            n_tok = sum(len(tok.encode(items[i], add_special_tokens=False)) for i in ids)
            n_words = sum(len(items[i].split()) for i in ids)
            out[m][lang] = round(n_tok / n_words, 3)
        print(m, out[m])
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
