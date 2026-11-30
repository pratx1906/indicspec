"""Count the token tax of any tokenizer on Indian-language text before choosing a model.

Compares tokenizers on *parallel* text (the same content in every language) and reports, per
language, tokens relative to English (ratio of sums, bootstrap 95% CI) and tokens per word.

Default text: the 220 FLORES-200 devtest sentences per language in IndicSpec-Bench
(``data/bench/translation.jsonl``, field ``reference_text``). Your own text: line-aligned files,
one sentence per line, with ``--text en=en.txt --text ta=ta.txt ...`` (English is the reference).

Tokenizer specs (repeat ``--tokenizer NAME=SPEC``):
  ``tiktoken:cl100k_base`` (GPT-4), ``tiktoken:o200k_base`` (GPT-4o); needs ``tiktoken``
  ``hf:<path>``  a local ``tokenizer.json`` or a model directory containing one

    python -m indicspec.tokens.taxcheck --tokenizer gpt4o=tiktoken:o200k_base \\
        --tokenizer qwen3=hf:/path/to/Qwen3-4B
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
Encoder = Callable[[str], int]


def load_encoder(spec: str) -> Encoder:
    """A function text -> number of tokens (no special tokens) for a tokenizer spec."""
    kind, _, arg = spec.partition(":")
    if kind == "tiktoken":
        import tiktoken

        enc = tiktoken.get_encoding(arg)
        return lambda s: len(enc.encode_ordinary(s))
    if kind == "hf":
        from tokenizers import Tokenizer

        p = Path(arg)
        tok = Tokenizer.from_file(str(p / "tokenizer.json" if p.is_dir() else p))
        return lambda s: len(tok.encode(s, add_special_tokens=False).ids)
    raise ValueError(f"unknown tokenizer spec {spec!r} (use tiktoken:<name> or hf:<path>)")


def bench_texts(bench: Path) -> dict[str, dict[str, str]]:
    """lang -> {item_id: sentence} from the parallel FLORES-derived translation items."""
    out: dict[str, dict[str, str]] = {}
    for line in (bench / "translation.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("flores_derived") and r.get("reference_text"):
            out.setdefault(r["lang"], {})[str(r["item_id"])] = r["reference_text"]
    return out


def file_texts(pairs: Sequence[str]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for pair in pairs:
        lang, _, path = pair.partition("=")
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        out[lang] = {str(i): s for i, s in enumerate(lines) if s.strip()}
    return out


def tax(
    texts: Mapping[str, Mapping[str, str]], encode: Encoder, ref: str = "en", seed: int = 1234
) -> dict[str, dict[str, float]]:
    """Per language: tokens vs the reference language on shared items, with a bootstrap CI."""
    en = {k: encode(v) for k, v in texts[ref].items()}
    rng = np.random.default_rng(seed)
    res: dict[str, dict[str, float]] = {}
    for lang, items in texts.items():
        shared = sorted(set(items) & set(en))
        a = np.array([encode(items[k]) for k in shared], dtype=float)
        b = np.array([en[k] for k in shared], dtype=float)
        words = sum(len(items[k].split()) for k in shared)
        idx = rng.integers(0, len(shared), size=(2000, len(shared)))
        boots = a[idx].sum(1) / b[idx].sum(1)
        lo, hi = np.quantile(boots, [0.025, 0.975])
        res[lang] = {
            "ratio": float(a.sum()) / float(b.sum()),
            "ci_lo": float(lo),
            "ci_hi": float(hi),
            "tokens_per_word": float(a.sum() / max(1, words)),
            "n": float(len(shared)),
        }
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tokenizer", action="append", required=True, help="NAME=SPEC")
    ap.add_argument("--text", action="append", default=[], help="LANG=FILE (line-aligned)")
    ap.add_argument("--bench", type=Path, default=REPO / "data/bench")
    ap.add_argument("--out", type=Path, help="write a CSV here")
    a = ap.parse_args(argv)
    texts = file_texts(a.text) if a.text else bench_texts(a.bench)
    if "en" not in texts:
        ap.error("English text is needed as the reference")
    langs = ["en", *sorted(lang for lang in texts if lang != "en")]
    rows = []
    for item in a.tokenizer:
        name, _, spec = item.partition("=")
        for lang, r in tax(texts, load_encoder(spec)).items():
            rows.append({"tokenizer": name, "lang": lang, **r})
    print(f"{'tokenizer':<14}" + "".join(f"{lang:>18}" for lang in langs))
    for name in dict.fromkeys(r["tokenizer"] for r in rows):
        cells = {r["lang"]: r for r in rows if r["tokenizer"] == name}
        print(
            f"{name:<14}"
            + "".join(
                f"{cells[lang]['ratio']:6.2f}x ({cells[lang]['tokens_per_word']:4.1f}/w)"
                for lang in langs
            )
        )
    if a.out:
        with a.out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
