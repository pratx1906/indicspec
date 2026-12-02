"""D-042: same model, two tokenizers. GPU tokens/s of Qwen3-4B vs its vocabulary swap, and the
implied words/s gain using tokens-per-word ratios measured in C92.

    python scripts/d042_tokswap.py --out results/tables/d042_tokswap.json

GPU tokens/s per cell = total output tokens / wall time (fixed 512-token answers, EOS ignored).
Repeats (r1, r2, ...) are pooled by summing tokens and wall times.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
from pathlib import Path

# tokens per word, swap / original, on each model's own answers (C92)
FERTILITY_RATIO = {"te": 0.34, "kn": 0.38, "ml": 0.44, "ta": 0.45, "hi": 0.50, "en": 0.96}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--prefix", default="", help="run-name prefix, e.g. h100__ (data-centre reruns)"
    )
    a = ap.parse_args()
    toks: dict = collections.defaultdict(float)
    wall: dict = collections.defaultdict(float)
    per_rep: dict = collections.defaultdict(dict)
    for f in glob.glob(f"results/raw/{a.prefix}tokswap_d042_*/*/cells.jsonl"):
        run = Path(f).parent.parent.name
        model = "swap" if "-swap_" in run else "orig"
        rep = run.rsplit("_", 1)[-1]
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            k = (model, c["language"], c["concurrency"])
            toks[k] += c["total_output_tokens"]
            wall[k] += c["wall_s"]
            per_rep[k][rep] = c["total_output_tokens"] / c["wall_s"]
    rows = []
    for lang, users in sorted({(k[1], k[2]) for k in toks}):
        o, s = ("orig", lang, users), ("swap", lang, users)
        if o not in toks or s not in toks:
            continue
        to, ts = toks[o] / wall[o], toks[s] / wall[s]
        ratio = ts / to
        rows.append(
            {
                "lang": lang,
                "users": users,
                "orig_tok_s": round(to, 1),
                "swap_tok_s": round(ts, 1),
                "tok_s_ratio": round(ratio, 3),
                "words_s_gain": round(ratio / FERTILITY_RATIO[lang], 2),
                "orig_repeats": {r: round(v, 1) for r, v in per_rep[o].items()},
                "swap_repeats": {r: round(v, 1) for r, v in per_rep[s].items()},
            }
        )
    a.out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    for r in rows:
        print(
            f"{r['lang']} {r['users']:3}u  orig {r['orig_tok_s']:7.1f}"
            f"  swap {r['swap_tok_s']:7.1f} tok/s"
            f"  ratio {r['tok_s_ratio']:.3f}  words/s gain {r['words_s_gain']:.2f}x"
            f"  reps {r['orig_repeats']} {r['swap_repeats']}"
        )


if __name__ == "__main__":
    main()
