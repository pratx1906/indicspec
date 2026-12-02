"""Download the pinned models the paper's experiments use, and prepare Tamil-LLaMA's tokenizer.

    PYTHONPATH=src python scripts/fetch_models.py            # all models in DEFAULT
    PYTHONPATH=src python scripts/fetch_models.py qwen3-4b   # some

Revisions come from configs/models.yaml. Tamil-LLaMA ships only a SentencePiece tokenizer
(which the CPU venv cannot read) and .bin weights; a folder linking the same weights plus a
converted tokenizer.json is written to ~/.cache/indicspec/d044/tamil_llama_fast.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

from indicspec.hub import MODEL_PATTERNS, download_snapshot

REPO = Path(__file__).resolve().parents[1]
DEFAULT = [
    "qwen3-4b", "qwen3-8b", "qwen2.5-7b", "gemma-4-e4b", "openhathi-7b", "sarvam-1",
]  # fmt: skip
TAMIL = ("abhinand/tamil-llama-7b-instruct-v0.2", "94259494a475b9a6718e4463519d87b592dd50c5")
TAMIL_FAST = Path.home() / ".cache/indicspec/d044/tamil_llama_fast"


def main() -> None:
    targets = yaml.safe_load((REPO / "configs/models.yaml").read_text(encoding="utf-8"))["targets"]
    names = sys.argv[1:] or [*DEFAULT, "tamil-llama-7b"]
    for n in names:
        if n == "tamil-llama-7b":
            from huggingface_hub import snapshot_download

            src = Path(
                snapshot_download(
                    TAMIL[0], revision=TAMIL[1], allow_patterns=[*MODEL_PATTERNS, "*.bin"]
                )
            )
            TAMIL_FAST.mkdir(parents=True, exist_ok=True)
            for f in src.iterdir():
                if f.name.startswith("tokenizer") or f.name in {
                    "special_tokens_map.json",
                    "added_tokens.json",
                }:
                    continue
                dst = TAMIL_FAST / f.name
                if not dst.exists():
                    os.symlink(f.resolve(), dst)
            from transformers import AutoTokenizer

            AutoTokenizer.from_pretrained(src).save_pretrained(TAMIL_FAST)
            print(n, "->", TAMIL_FAST)
            continue
        t = targets[n]
        print(n, "->", download_snapshot(t["repo"], t["revision"]))


if __name__ == "__main__":
    main()
