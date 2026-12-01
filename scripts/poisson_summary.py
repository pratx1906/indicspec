"""D-041: per-user speed and waiting under random (Poisson) arrivals.

    python scripts/poisson_summary.py "poisson_d041_*" --out results/tables/d041_poisson.json

Per (system = model|arm, language, request rate): per-user words/s (output words / end-to-end
latency; mean and 10th percentile), time to first token (median and 90th percentile), and the
GPU's words/s (output words / cell wall time).
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
from pathlib import Path

from indicspec.analysis.capacity_curves import pct


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    wps: dict = collections.defaultdict(list)
    ttft: dict = collections.defaultdict(list)
    words: dict = collections.defaultdict(float)
    wall: dict = collections.defaultdict(float)
    for pat in a.runs:
        for block in sorted(glob.glob(f"results/raw/{pat}/*/")):
            cells = Path(block) / "cells.jsonl"
            if not cells.exists():
                continue
            walls = {}
            for line in cells.read_text(encoding="utf-8").splitlines():
                c = json.loads(line)
                walls[c["language"]] = walls.get(c["language"], 0.0) + c["wall_s"]
            seen = set()
            for line in (Path(block) / "requests.jsonl").read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if r.get("error") or not r.get("e2e_latency_s") or r["language"] not in walls:
                    continue
                key = (
                    f"{r['model']}|{r['arm'].split('.')[0]}",
                    r["language"],
                    float(r["request_rate"]),
                )
                wps[key].append(r["output_words"] / r["e2e_latency_s"])
                ttft[key].append(r["ttft_s"] or 0.0)
                words[key] += r["output_words"]
                if (block, r["language"]) not in seen:
                    seen.add((block, r["language"]))
                    wall[key] += walls[r["language"]]
    rows = [
        {
            "system": s,
            "lang": lang,
            "rate": rate,
            "n": len(v),
            "mean_wps": round(sum(v) / len(v), 2),
            "p10_wps": round(pct(v, 0.1), 2),
            "ttft_med_s": round(pct(ttft[(s, lang, rate)], 0.5), 3),
            "ttft_p90_s": round(pct(ttft[(s, lang, rate)], 0.9), 3),
            "total_wps": round(words[(s, lang, rate)] / wall[(s, lang, rate)], 1),
        }
        for (s, lang, rate), v in sorted(wps.items())
    ]
    a.out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    for r in rows:
        print(
            f"{r['system']:18} {r['lang']} {r['rate']:4} req/s  per-user {r['mean_wps']:6.1f}"
            f" (p10 {r['p10_wps']:5.1f})  TTFT {r['ttft_med_s']:.2f}/{r['ttft_p90_s']:.2f} s"
            f"  GPU {r['total_wps']:6.1f}  n={r['n']}"
        )


if __name__ == "__main__":
    main()
