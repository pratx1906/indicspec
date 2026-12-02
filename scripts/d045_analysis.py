"""D-045: two passes of the cross-family test (D-044 pass 1, D-045 pass 2): agreement and intervals.

    python scripts/d045_analysis.py --out results/tables/d045_two_pass.json

Pass 1 = xfam_d044b_* (Qwen3-4B: the clean rerun xfam_d044c_*), pass 2 = xfam_d044r2_*.
Per (model, language, users): pass-2 / pass-1 GPU tokens/s (flag > 15%), pooled words/s
(mean of passes) with the two-pass range. Per language and load: Spearman rho of words/s with
1 / tokens per word for each pass and pooled, a bootstrap over models (2,000 draws, seed 0)
for a 95% interval on the pooled rho, and the variance split per pass.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
from pathlib import Path

_spec = importlib.util.spec_from_file_location("d044", Path(__file__).with_name("d044_analysis.py"))
assert _spec and _spec.loader
d044 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d044)


def per_pass(pattern: str, clean: str | None, prefix: str) -> dict:
    xf = d044.tok_per_s(pattern)
    if clean:
        c = {
            (r.replace(clean, prefix), lang, u): v
            for (r, lang, u), v in d044.tok_per_s(f"{clean}*").items()
        }
        xf = {k: v for k, v in xf.items() if k[0] not in {x[0] for x in c}} | c
    return {(r.removeprefix(prefix), lang, u): v for (r, lang, u), v in xf.items()}


def var(x: list[float]) -> float:
    m = sum(x) / len(x)
    return sum((v - m) ** 2 for v in x) / len(x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tpw = json.loads(Path("results/tables/d044_tokens_per_word.json").read_text(encoding="utf-8"))
    p1 = per_pass("xfam_d044b_*", "xfam_d044c_", "xfam_d044b_")
    p1 = {(m.removeprefix("xfam_d044c_"), lang, u): v for (m, lang, u), v in p1.items()}
    p2 = per_pass("xfam_d044r2_*", None, "xfam_d044r2_")
    cells = []
    for k in sorted(set(p1) & set(p2)):
        m, lang, u = k
        t = tpw[m][lang]
        w1, w2 = p1[k] / t, p2[k] / t
        ratio = p2[k] / p1[k]
        cells.append(
            {
                "model": m,
                "lang": lang,
                "users": u,
                "tok_s_pass1": round(p1[k], 1),
                "tok_s_pass2": round(p2[k], 1),
                "pass_ratio": round(ratio, 3),
                "flag": abs(ratio - 1) > 0.15,
                "words_s": round((w1 + w2) / 2, 1),
                "words_s_range": [round(min(w1, w2), 1), round(max(w1, w2), 1)],
            }
        )
    rng = random.Random(0)
    stats = []
    for lang, u in sorted({(c["lang"], c["users"]) for c in cells}):
        if lang == "en":
            continue
        cs = [c for c in cells if c["lang"] == lang and c["users"] == u]
        if len(cs) < 4:
            continue
        inv = [1 / tpw[c["model"]][lang] for c in cs]
        r1 = d044.spearman([c["tok_s_pass1"] * i for c, i in zip(cs, inv, strict=True)], inv)
        r2 = d044.spearman([c["tok_s_pass2"] * i for c, i in zip(cs, inv, strict=True)], inv)
        pooled = [c["words_s"] for c in cs]
        rp = d044.spearman(pooled, inv)
        boots = []
        for _ in range(2000):
            idx = [rng.randrange(len(cs)) for _ in cs]
            x = [pooled[i] for i in idx]
            y = [inv[i] for i in idx]
            r = d044.spearman(x, y)
            if not math.isnan(r):
                boots.append(r)
        boots.sort()
        lo = boots[int(0.025 * len(boots))] if boots else float("nan")
        hi = boots[int(0.975 * len(boots)) - 1] if boots else float("nan")
        shares = []
        for key in ("tok_s_pass1", "tok_s_pass2"):
            lt = [math.log(c[key]) for c in cs]
            lf = [math.log(tpw[c["model"]][lang]) for c in cs]
            shares.append(round(var(lf) / (var(lf) + var(lt)), 2))
        stats.append(
            {
                "lang": lang,
                "users": u,
                "n_models": len(cs),
                "rho_pass1": round(r1, 3),
                "rho_pass2": round(r2, 3),
                "rho_pooled": round(rp, 3),
                "rho_pooled_95ci_bootstrap_models": [round(lo, 3), round(hi, 3)],
                "tokenizer_share_pass1_pass2": shares,
            }
        )
    out = {"cells": cells, "per_language_load": stats}
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    rs = sorted(c["pass_ratio"] for c in cells)
    if rs:
        print(
            f"{len(cells)} shared cells; pass ratio {rs[0]:.2f}-{rs[-1]:.2f}, "
            f"median {rs[len(rs) // 2]:.2f}; flagged {sum(c['flag'] for c in cells)}"
        )
    for c in cells:
        if c["flag"]:
            print("  FLAG", c["model"], c["lang"], c["users"], c["pass_ratio"])
    for s in stats:
        print(s)


if __name__ == "__main__":
    main()
