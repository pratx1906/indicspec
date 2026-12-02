"""Build an untrained vocabulary swap: a model plus the 24,000 Indian word tokens of D-037.

Each new input (and, if untied, output) row is the mean of the rows of the word's original pieces
(the D-037 initialisation). No training: answers are not meaningful, but the per-token serving
cost is the same as for a trained swap, which is what the same-weights tests (D-042, D-044)
measure. Used by scripts/datacenter_run.sh; CPU is enough (needs RAM ~2x the model in bf16).

    python scripts/build_swap.py --src Qwen/Qwen3-4B --out ~/.cache/indicspec/swap/qwen3-4b
    python scripts/build_swap.py --src <local snapshot dir> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = Path(__file__).resolve().parents[1]
WORDS = REPO / "data/vocab/indic_words_24k.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Hugging Face repo id or local model directory")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--words", type=Path, default=WORDS)
    a = ap.parse_args()
    out = a.out.expanduser()
    if (out / "config.json").exists():
        print("exists:", out)
        return
    words = json.loads(a.words.read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(a.src, revision=a.revision)
    model = AutoModelForCausalLM.from_pretrained(
        a.src, revision=a.revision, torch_dtype=torch.bfloat16
    )
    old = model.get_input_embeddings().weight.shape[0]
    pieces = [tok.encode(w, add_special_tokens=False) for w in words]
    added = tok.add_tokens(words)
    if added != len(words):
        print(f"note: {len(words) - added} words were already tokens", file=sys.stderr)
    model.resize_token_embeddings(len(tok))
    emb = model.get_input_embeddings().weight
    head = model.get_output_embeddings().weight
    tied = head.data_ptr() == emb.data_ptr()
    with torch.no_grad():
        for w, ps in zip(words, pieces, strict=True):
            i = tok.convert_tokens_to_ids(w)
            if i < old or not ps:
                continue
            emb[i] = emb[ps].float().mean(0).to(emb.dtype)
            if not tied:
                head[i] = head[ps].float().mean(0).to(head.dtype)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    print(f"vocabulary {old} -> {len(tok)} (tied={tied}); saved {out}")


if __name__ == "__main__":
    main()
