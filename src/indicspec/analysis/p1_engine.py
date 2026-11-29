"""P1 engine run (D-031): longer n-gram drafts and vLLM's suffix drafter vs k8 (exploratory).

Speed-up of an arm in a (language, concurrency) cell = mean per-prompt tokens/s of the arm over
that of A0 on the same prompts (the pilot.py estimator). The D-031 rule compares each candidate
with A1 k8:

* Dravidian at 1 user: mean over ta/te/kn/ml of the speed-up, ratio to A1 k8's >= 1.10 with the
  paired bootstrap CI of the ratio above 1 (prompts resampled within each language, same indices
  for all arms);
* 8 and 32 users: the CI of the same ratio not entirely below 1;
* English at 1 user: speed-up ratio to A1 k8 >= 0.98.

Usage: python -m indicspec.analysis.p1_engine [--run explore_p1_lookup_vllm_4b]
Writes results/tables/p1_engine_<run>.csv and _go.json.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from indicspec.rawio import read_jsonl

REPO = Path(__file__).resolve().parents[3]
DRAV = ("ta", "te", "kn", "ml")
BASE = "A1.k8"


def load(
    run: str, merge: dict[str, str] | None = None
) -> dict[tuple[str, str, int], dict[str, float]]:
    """(arm, language, concurrency) -> {prompt_id: tokens/s} (mean over repeats).

    ``merge`` maps logged arm names to a pooled name (e.g. the A and B blocks of an ABBA order).
    """
    acc: dict[tuple[str, str, int], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for block in sorted((REPO / "results/raw" / run).glob("*-*")):
        if not (block / "requests.jsonl").exists():
            continue
        for r in read_jsonl(block / "requests.jsonl"):
            e2e = r.get("e2e_latency_s")
            if r.get("error") or not e2e or not r.get("output_tokens"):
                continue
            arm = (merge or {}).get(r["arm"], r["arm"])
            key = (arm, r["language"], int(r["concurrency"]))
            acc[key][r["prompt_id"]].append(float(r["output_tokens"]) / float(e2e))
    return {k: {p: float(np.mean(v)) for p, v in d.items()} for k, d in acc.items()}


def analyse(
    run: str,
    n_boot: int = 2000,
    seed: int = 1234,
    pairs: list[tuple[str, str]] | None = None,
    merge: dict[str, str] | None = None,
    base: str = BASE,
) -> dict[str, Any]:
    """Speed-ups vs plain decoding (arm ``A0``), the D-031/D-032 rule vs A1 k8, and extra
    candidate-vs-reference Dravidian ratios for ``pairs`` (e.g. the script ablation)."""
    tps = load(run, merge)
    arms = sorted({a for a, _, _ in tps if a != "A0"})
    a0 = {(lang, c): v for (a, lang, c), v in tps.items() if a == "A0"}
    concs = sorted({c for _, _, c in tps})
    langs = sorted({lang for _, lang, _ in tps})
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    go: dict[str, Any] = {}
    extra: dict[str, Any] = {}

    def common(lang: str, c: int) -> list[str]:
        ids = set(a0.get((lang, c), {}))
        for arm in arms:
            ids &= set(tps.get((arm, lang, c), {}))
        return sorted(ids)

    for c in concs:
        idx_sets = {lang: common(lang, c) for lang in langs}
        boots = {
            lang: [rng.integers(0, len(ids), len(ids)) for _ in range(n_boot)]
            for lang, ids in idx_sets.items()
            if ids
        }

        def sp(
            arm: str,
            lang: str,
            sel: np.ndarray | None = None,
            c: int = c,
            idx_sets: dict[str, list[str]] = idx_sets,
        ) -> float:
            ids = idx_sets[lang]
            a = np.array([tps[(arm, lang, c)][p] for p in ids])
            b = np.array([a0[(lang, c)][p] for p in ids])
            if sel is not None:
                a, b = a[sel], b[sel]
            return float(a.mean() / b.mean())

        for arm in arms:
            for lang in langs:
                if not idx_sets[lang]:
                    continue
                rows.append(
                    {
                        "arm": arm,
                        "language": lang,
                        "concurrency": c,
                        "n": len(idx_sets[lang]),
                        "speedup": sp(arm, lang),
                        "ratio_to_A1k8": sp(arm, lang) / sp(base, lang),
                    }
                )

        def drav_ratio(
            arm: str, ref: str, boots: dict[str, list[np.ndarray]] = boots
        ) -> list[float]:
            est = np.mean([sp(arm, x) for x in DRAV]) / np.mean([sp(ref, x) for x in DRAV])
            bs = [
                np.mean([sp(arm, x, boots[x][i]) for x in DRAV])
                / np.mean([sp(ref, x, boots[x][i]) for x in DRAV])
                for i in range(n_boot)
            ]
            lo, hi = np.quantile(bs, [0.025, 0.975])
            return [float(est), float(lo), float(hi)]

        for cand, ref in pairs or []:
            if cand in arms and ref in arms:
                key = f"{cand} vs {ref}"
                extra.setdefault(key, {})[f"dravidian_ratio_c{c}"] = drav_ratio(cand, ref)
                if idx_sets.get("en"):
                    extra[key][f"english_ratio_c{c}"] = sp(cand, "en") / sp(ref, "en")
        for arm in arms:
            if arm == base:
                continue
            est, lo, hi = drav_ratio(arm, base)
            g = go.setdefault(arm, {})
            g[f"dravidian_ratio_c{c}"] = [float(est), float(lo), float(hi)]
            if idx_sets.get("en"):
                g[f"english_ratio_c{c}"] = sp(arm, "en") / sp(base, "en")
    for _arm, g in go.items():
        d1 = g.get("dravidian_ratio_c1")
        ok1 = d1 is not None and d1[0] >= 1.10 and d1[1] > 1.0
        ok_load = all(g[f"dravidian_ratio_c{c}"][2] >= 1.0 for c in concs if c > 1)
        ok_en = g.get("english_ratio_c1", 0) >= 0.98
        g.update(
            pass_1user=ok1,
            pass_load=ok_load,
            pass_english=ok_en,
            go=bool(ok1 and ok_load and ok_en),
        )
    return {"rows": rows, "go": go, "pairs": extra}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="explore_p1_lookup_vllm_4b")
    ap.add_argument(
        "--pair", action="append", default=[], help="CAND:REF extra ratio, e.g. A8.triton:A8.x"
    )
    ap.add_argument("--merge", action="append", default=[], help="LOGGED=POOLED arm name")
    ap.add_argument("--base", default=BASE, help="reference arm for the rule (SGLang: A1)")
    a = ap.parse_args(argv)
    pairs = [tuple(x.split(":", 1)) for x in a.pair]
    merge = dict(x.split("=", 1) for x in a.merge)
    res = analyse(a.run, pairs=pairs, merge=merge, base=a.base)
    out = REPO / "results/tables"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"p1_engine_{a.run}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res["rows"][0]))
        w.writeheader()
        for r in res["rows"]:
            w.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()})
    go_out = {**res["go"], **({"pairs": res["pairs"]} if res["pairs"] else {})}
    (out / f"p1_engine_{a.run}_go.json").write_bytes(json.dumps(go_out, indent=2).encode())
    for r in res["rows"]:
        print(
            f"{r['arm']:12} {r['language']} c{r['concurrency']:<3} x{r['speedup']:.2f}"
            f"  vs k8 x{r['ratio_to_A1k8']:.3f}"
        )
    print(json.dumps(go_out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
