"""D-044: add the D-037 Indian word list (24,000 tokens) to OpenHathi-7B (Llama-2), no training.

Used only for the speed test (per-token cost of a larger vocabulary in a second model family);
the model's answers are not meaningful. Each new embedding and output row is the mean of the rows
of the word's original pieces (the D-037 initialisation). Run in the training venv (CPU is enough):
    ~/.cache/indicspec/venv-train/bin/python scripts/d044_swap.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HUB = Path.home() / ".cache/huggingface/hub"
REV = "2cb5807b852028defa07c56c96a7ff5c11f8df0e"
SRC = HUB / "models--sarvamai--OpenHathi-7B-Hi-v0.1-Base/snapshots" / REV
WORDS = Path.home() / ".cache/indicspec/d037/new_tokens.json"
OUT = Path.home() / ".cache/indicspec/d044/openhathi_swap"


def main() -> None:
    if (OUT / "config.json").exists():
        print("exists:", OUT)
        return
    words = json.loads(WORDS.read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(SRC)
    model = AutoModelForCausalLM.from_pretrained(SRC, torch_dtype=torch.bfloat16)
    old = model.get_input_embeddings().weight.shape[0]
    pieces = [tok.encode(w, add_special_tokens=False) for w in words]
    added = tok.add_tokens(words)
    if added != len(words):
        print(f"warning: {len(words) - added} words were already single tokens", file=sys.stderr)
    model.resize_token_embeddings(len(tok))
    emb = model.get_input_embeddings().weight
    head = model.get_output_embeddings().weight
    with torch.no_grad():
        for w, ps in zip(words, pieces, strict=True):
            i = tok.convert_tokens_to_ids(w)
            if i < old or not ps:
                continue
            emb[i] = emb[ps].float().mean(0).to(emb.dtype)
            head[i] = head[ps].float().mean(0).to(head.dtype)
    OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT, safe_serialization=True)
    tok.save_pretrained(OUT)
    print(f"vocabulary {old} -> {len(tok)}; saved {OUT}")


if __name__ == "__main__":
    main()
