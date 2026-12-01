"""Capacity curves from sweep logs (D-040), the input of IndicRoute.

    python -m indicspec.analysis.capacity_curves "capacity_d040_*" \
        --out results/tables/d040_capacity.json

Per (system = model|arm, language, users): per-user words/s (output words / end-to-end latency of
each request; mean and 10th percentile over requests) and the GPU's total words/s (all output
words of the cell / the cell's wall time). Repeats of a cell are pooled (requests together, wall
times added).
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
from pathlib import Path


def pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    if not s:
        return 0.0
    k = (len(s) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (k - lo) * (s[hi] - s[lo])


def build(patterns: list[str], root: str = "results/raw") -> list[dict]:
    per_req: dict = collections.defaultdict(list)
    words: dict = collections.defaultdict(float)
    wall: dict = collections.defaultdict(float)
    for pat in patterns:
        for block in sorted(glob.glob(f"{root}/{pat}/*/")):
            req_f, cell_f = Path(block) / "requests.jsonl", Path(block) / "cells.jsonl"
            if not req_f.exists() or not cell_f.exists():
                continue
            walls = {}
            for line in cell_f.read_text(encoding="utf-8").splitlines():
                c = json.loads(line)
                walls[(c["language"], c["concurrency"], c["repeat"])] = c["wall_s"]
            seen_cells = set()
            for line in req_f.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if r.get("error") or not r.get("e2e_latency_s"):
                    continue
                ck = (r["language"], r["concurrency"], r["repeat"])
                if ck not in walls:
                    continue  # cell not finished (no cells.jsonl row)
                key = (f"{r['model']}|{r['arm'].split('.')[0]}", r["language"], r["concurrency"])
                per_req[key].append(r["output_words"] / r["e2e_latency_s"])
                words[key] += r["output_words"]
                if (block, ck) not in seen_cells:
                    seen_cells.add((block, ck))
                    wall[key] += walls[ck]
    return [
        {
            "system": s,
            "lang": lang,
            "users": u,
            "n": len(v),
            "mean_wps": round(sum(v) / len(v), 3),
            "p10_wps": round(pct(v, 0.10), 3),
            "total_wps": round(words[(s, lang, u)] / wall[(s, lang, u)], 2),
        }
        for (s, lang, u), v in sorted(per_req.items())
        if wall[(s, lang, u)] > 0
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run directory names or globs under results/raw")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = build(a.runs)
    a.out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    for r in rows:
        print(
            f"{r['system']:20} {r['lang']} {r['users']:3}u  per-user {r['mean_wps']:6.1f}"
            f" (p10 {r['p10_wps']:5.1f})  GPU {r['total_wps']:7.1f} words/s  n={r['n']}"
        )


if __name__ == "__main__":
    main()
