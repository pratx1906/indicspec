"""D-044 analysis: capacity across model families, and the second-family same-weights swap.

    python scripts/d044_analysis.py --out results/tables/d044_analysis.json

1. Cross-family: GPU tokens/s per (model, language, users) = output tokens / cell wall time (fixed
   512-token answers); words/s = tokens/s / tokens per word
   (results/tables/d044_tokens_per_word.json).
   Per language and load, Spearman rank correlation across models of words/s with 1 / tokens per
   word and with parameter count.
2. Same weights: OpenHathi-7B swap / original GPU tokens/s per (language, users), repeats pooled,
   and the implied words/s gain (tokens-per-word ratio from the same table).
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import math
from pathlib import Path

PARAMS_B = {  # parameters in billions (Gemma 4 E4B: ~4B effective, ~8B with per-layer embeddings)
    "qwen3-4b": 4.0,
    "qwen3-8b": 8.2,
    "qwen2.5-7b": 7.6,
    "gemma-4-e4b": 8.0,
    "navarasa-7b": 8.5,
    "openhathi-7b": 7.0,
    "tamil-llama-7b": 7.0,
    "sarvam-1": 2.5,
}


def ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb) if va and vb else float("nan")


def tok_per_s(pattern: str) -> dict:
    toks: dict = collections.defaultdict(float)
    wall: dict = collections.defaultdict(float)
    for f in glob.glob(f"results/raw/{pattern}/*/cells.jsonl"):
        run = Path(f).parent.parent.name
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            k = (run, c["language"], c["concurrency"])
            toks[k] += c["total_output_tokens"]
            wall[k] += c["wall_s"]
    return {k: toks[k] / wall[k] for k in toks if wall[k] > 0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--prefix", default="", help="run-name prefix, e.g. h100__ (data-centre reruns)"
    )
    a = ap.parse_args()
    px = a.prefix
    tpw = json.loads(Path("results/tables/d044_tokens_per_word.json").read_text(encoding="utf-8"))

    xf = tok_per_s(f"{px}xfam_d044b_*")
    # Qwen3-4B: three d044b cells ran just before the 18:25 crash; use the clean rerun if present
    clean = {
        (r.replace("xfam_d044c_", "xfam_d044b_"), lang, u): v
        for (r, lang, u), v in tok_per_s(f"{px}xfam_d044c_*").items()
    }
    if clean:
        xf = {k: v for k, v in xf.items() if k[0] not in {c[0] for c in clean}} | clean
    rows = []
    for (run, lang, users), ts in sorted(xf.items()):
        m = run.removeprefix(f"{px}xfam_d044b_")
        rows.append(
            {
                "model": m,
                "lang": lang,
                "users": users,
                "tok_s": round(ts, 1),
                "tokens_per_word": tpw[m][lang],
                "words_s": round(ts / tpw[m][lang], 1),
            }
        )
    corr = []
    for lang, users in sorted({(r["lang"], r["users"]) for r in rows}):
        rs = [r for r in rows if r["lang"] == lang and r["users"] == users]
        if len(rs) < 4:
            continue
        ws = [r["words_s"] for r in rs]
        corr.append(
            {
                "lang": lang,
                "users": users,
                "n_models": len(rs),
                "rho_words_s_vs_inverse_tokens_per_word": round(
                    spearman(ws, [1 / r["tokens_per_word"] for r in rs]), 3
                ),
                "rho_words_s_vs_params": round(spearman(ws, [PARAMS_B[r["model"]] for r in rs]), 3),
            }
        )

    # variance split across models (Indian languages):
    # log words/s = log tokens/s - log tokens per word
    split = []
    for lang, users in sorted({(r["lang"], r["users"]) for r in rows}):
        rs = [r for r in rows if r["lang"] == lang and r["users"] == users]
        if lang == "en" or len(rs) < 4:
            continue
        lw = [math.log(r["words_s"]) for r in rs]
        lt = [math.log(r["tok_s"]) for r in rs]
        lf = [math.log(r["tokens_per_word"]) for r in rs]

        def var(x: list[float]) -> float:
            m = sum(x) / len(x)
            return sum((v - m) ** 2 for v in x) / len(x)

        split.append(
            {
                "lang": lang,
                "users": users,
                "var_log_words_s": round(var(lw), 3),
                "var_log_tok_s": round(var(lt), 3),
                "var_log_tokens_per_word": round(var(lf), 3),
                "tokenizer_share": round(var(lf) / (var(lf) + var(lt)), 2),
            }
        )

    sw = tok_per_s(f"{px}tokswap_d044b_*")
    pooled: dict = collections.defaultdict(lambda: [0.0, 0])
    for (run, lang, users), ts in sw.items():
        which = "swap" if "-swap_" in run else "orig"
        pooled[(which, lang, users)][0] += ts
        pooled[(which, lang, users)][1] += 1
    swap = []
    for lang, users in sorted({(k[1], k[2]) for k in pooled}):
        o, s = pooled.get(("orig", lang, users)), pooled.get(("swap", lang, users))
        if not o or not s:
            continue
        ratio = (s[0] / s[1]) / (o[0] / o[1])
        fert = tpw["openhathi-7b-swap"][lang] / tpw["openhathi-7b"][lang]
        swap.append(
            {
                "lang": lang,
                "users": users,
                "tok_s_ratio": round(ratio, 3),
                "tokens_per_word_ratio": round(fert, 3),
                "words_s_gain": round(ratio / fert, 2),
                "repeats": [s[1], o[1]],
            }
        )

    out = {
        "cross_family": rows,
        "rank_correlations": corr,
        "variance_split": split,
        "openhathi_swap": swap,
    }
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for r in rows:
        print(
            f"{r['model']:16} {r['lang']} {r['users']:3}u  tok/s {r['tok_s']:7.1f}"
            f"  tpw {r['tokens_per_word']:5.2f}  words/s {r['words_s']:7.1f}"
        )
    for c in corr:
        print(c)
    for s in split:
        print(s)
    for s in swap:
        print(s)


if __name__ == "__main__":
    main()
