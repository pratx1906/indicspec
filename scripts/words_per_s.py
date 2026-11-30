"""Per-user words/s by model, arm, language and load, pooling repeats (C95 corrected, D-038).

    python scripts/words_per_s.py <run_or_glob> [<run_or_glob> ...] --out results/tables/<name>.json

Words/s per request = output words (whitespace split) / end-to-end latency. Repeats of one system
(A7.abba1 / A7.abba2, or one arm across runs *_r1 / *_r2) are pooled per prompt (geometric
mean), then averaged over prompts. Also reports the share of answers at the token cap and each
repeat's mean, so thermal drift between repeats is visible.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import re
from pathlib import Path


def system_of(run: str, arm: str, model: str) -> str:
    base = re.sub(r"\.(abba\d|r\d)$", "", arm)
    return f"{model}|{base}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--cap", type=int, default=0, help="max_tokens used (for the cap share); 0 = skip"
    )
    a = ap.parse_args()
    reps: dict = collections.defaultdict(lambda: collections.defaultdict(dict))
    cap_hits: dict = collections.defaultdict(lambda: [0, 0])
    for pat in a.runs:
        for run_dir in sorted(glob.glob(f"results/raw/{pat}")):
            for f in glob.glob(f"{run_dir}/*/requests.jsonl"):
                for line in Path(f).read_text(encoding="utf-8").splitlines():
                    r = json.loads(line)
                    if r.get("error") or not r.get("e2e_latency_s"):
                        continue
                    sysk = system_of(run_dir, r["arm"], r["model"])
                    rep = f"{Path(run_dir).name}:{r['arm']}"
                    key = (r["language"], r["concurrency"], r["prompt_id"])
                    reps[sysk][rep][key] = r["output_words"] / r["e2e_latency_s"]
                    if a.cap:
                        c = cap_hits[(sysk, r["language"])]
                        c[0] += r["output_tokens"] >= a.cap
                        c[1] += 1
    out = []
    for sysk, by_rep in sorted(reps.items()):
        keys = set.intersection(*(set(v) for v in by_rep.values()))
        for lang, conc in sorted({(k[0], k[1]) for k in keys}):
            ks = [k for k in keys if k[0] == lang and k[1] == conc]
            pooled = [
                math.exp(sum(math.log(max(1e-9, by_rep[rp][k])) for rp in by_rep) / len(by_rep))
                for k in ks
            ]
            per_rep = {rp: sum(by_rep[rp][k] for k in ks) / len(ks) for rp in by_rep}
            row = {
                "system": sysk,
                "lang": lang,
                "users": conc,
                "n": len(ks),
                "words_per_s": sum(pooled) / len(pooled),
                "per_repeat": per_rep,
            }
            if a.cap:
                h = cap_hits[(sysk, lang)]
                row["cap_share"] = h[0] / max(1, h[1])
            out.append(row)
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for r in out:
        reps_s = " ".join(f"{v:.1f}" for v in r["per_repeat"].values())
        head = f"{r['system']:28} {r['lang']} {r['users']:2}u"
        print(f"{head}  {r['words_per_s']:6.1f}  (repeats {reps_s})")


if __name__ == "__main__":
    main()
