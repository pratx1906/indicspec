"""Check whether an EAGLE-3 draft head can draft a language before deploying it.

Pruned-vocabulary EAGLE-3 heads only propose tokens in their draft vocabulary (``d2t``). If a
language's text needs tokens outside it (for Indian scripts: the tokens that start a character), the
head can never draft through them, whatever its training. Per language, on parallel reference text:

* token coverage: share of the text's target tokens that are in the draft vocabulary;
* character-start coverage: share of tokens that begin a character (byte-fragment lead or whole
  character) that are in the draft vocabulary;
* the oracle ceiling: tokens per verification step a *perfect* drafter limited to that vocabulary
  could reach with k draft tokens (``analysis.oracle_bound``), next to the full-vocabulary ceiling;
* a WARN flag when the ceiling is below ``--warn-share`` (default 0.5) of the full-vocabulary one.

    python -m indicspec.tokens.speccheck --target /path/to/target --drafter /path/to/eagle3_head
        [--text ta=my_tamil.txt ...] [--k 3 5]

Default text: IndicSpec-Bench parallel FLORES passages (``data/bench/translation.jsonl``; 220 per
language, Belebele groupings of about 4 devtest sentences, so ceilings are per passage).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from indicspec.analysis.oracle_bound import oracle_steps
from indicspec.tokens.classes import TokenClass
from indicspec.tokens.draftvocab import load_draft_vocab
from indicspec.tokens.taxcheck import bench_texts, file_texts
from indicspec.tokens.vocab import classify_vocab

REPO = Path(__file__).resolve().parents[3]
STARTS = {TokenClass.BYTE_FRAGMENT_LEAD, TokenClass.CHAR, TokenClass.MULTI_CHAR}


def check(seqs: list[list[int]], draft_ids: set[int], starts: set[int], k: int) -> dict[str, float]:
    toks = [t for s in seqs for t in s]
    st = [t for t in toks if t in starts]
    ceil = [float(np.mean(oracle_steps([t in draft_ids for t in s], k))) for s in seqs if s]
    full = [float(np.mean(oracle_steps([True] * len(s), k))) for s in seqs if s]
    return {
        "token_coverage": sum(t in draft_ids for t in toks) / max(1, len(toks)),
        "char_start_coverage": sum(t in draft_ids for t in st) / max(1, len(st)),
        "ceiling": float(np.mean(ceil)) if ceil else float("nan"),
        "full_vocab_ceiling": float(np.mean(full)) if full else float("nan"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", type=Path, required=True, help="target model dir (tokenizer.json)")
    ap.add_argument("--drafter", type=Path, required=True, help="EAGLE-3 head dir (with d2t)")
    ap.add_argument("--text", action="append", default=[], help="LANG=FILE (one text per line)")
    ap.add_argument("--k", type=int, nargs="+", default=[3, 5])
    ap.add_argument("--warn-share", type=float, default=0.5)
    ap.add_argument("--bench", type=Path, default=REPO / "data/bench")
    a = ap.parse_args(argv)
    from tokenizers import Tokenizer

    tj = a.target / "tokenizer.json" if a.target.is_dir() else a.target
    tok = Tokenizer.from_file(str(tj))
    info = classify_vocab(tj)
    starts = {i for i, ti in info.items() if ti.cls in STARTS}
    draft_ids = load_draft_vocab(a.drafter).target_ids
    texts = file_texts(a.text) if a.text else bench_texts(a.bench)
    warned = False
    print(f"draft vocabulary: {len(draft_ids)} of {tok.get_vocab_size()} target tokens")
    for lang in sorted(texts):
        seqs = [tok.encode(s, add_special_tokens=False).ids for s in texts[lang].values()]
        for k in a.k:
            r = check(seqs, draft_ids, starts, k)
            flag = "WARN" if r["ceiling"] < a.warn_share * r["full_vocab_ceiling"] else "ok"
            warned |= flag == "WARN"
            print(
                f"{lang:4} k={k}  tokens {r['token_coverage']:6.1%}  char-starts "
                f"{r['char_start_coverage']:6.1%}  ceiling {r['ceiling']:.2f} "
                f"(full vocab {r['full_vocab_ceiling']:.2f})  {flag}"
            )
    return 1 if warned else 0


if __name__ == "__main__":
    sys.exit(main())
