"""Confidence table for the script-aware copy drafter (D-032), from tuning-split logs only.

Greedy replay of vLLM's GPU n-gram rule (longest earlier suffix match of ``min_n``..``max_n``
tokens, rightmost; draft the next ``k`` tokens that exist) over logged greedy outputs. At every
step with a match, for each draft slot j that the target would verify (all earlier slots
accepted), count whether slot j is accepted, keyed by (context script, match-length bucket,
j). Slots beyond the available continuation are filler and get no entry (the drafter reports
confidence 0 for them).

Conditional acceptance per cell is shrunk towards the script-pooled rate of the same (bucket, j):
conf = (accepted + m * pooled) / (observed + m), with m = 8; the pooled table itself is
Laplace-smoothed.

Usage: python -m indicspec.drafters.calibrate --run tune_vllm_4b --model qwen3-4b
Writes results/tables/script_ngram_conf_<model>.json.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from indicspec.analysis.replay_lookup import _longest_suffix_match, load_requests
from indicspec.tokens.script import GROUPS, context_script

REPO = Path(__file__).resolve().parents[3]
BOUNDARIES = (2, 3, 5, 8)  # bucket = number of boundaries < n: <=2, 3, 4-5, 6-8, >8
SHRINK = 8.0


def bucket(n: int) -> int:
    return int(np.searchsorted(np.asarray(BOUNDARIES), n, side="left"))


def count(
    reqs: Sequence[Any], flags: Sequence[int], k: int, min_n: int, max_n: int
) -> tuple[np.ndarray, Counter[str]]:
    """stats[g, b, j] = (accepted, observed); also step and no-match counts per script."""
    stats = np.zeros((len(GROUPS), len(BOUNDARIES) + 1, k, 2))
    info: Counter[str] = Counter()
    for r in reqs:
        out = r.output
        ctx = list(r.prompt) + list(out[:1])
        i = 1
        while i < len(out):
            g = context_script(ctx, flags)
            info[f"steps_{GROUPS[g]}"] += 1
            hit = _longest_suffix_match(ctx, min_n, min(max_n, len(ctx) - 1))
            if hit is None:
                info[f"nomatch_{GROUPS[g]}"] += 1
                ctx.append(out[i])
                i += 1
                continue
            n, start = hit
            d = ctx[start + n : start + n + k]
            a = 0
            while a < len(d) and i + a < len(out) and d[a] == out[i + a]:
                a += 1
            s = stats[g, bucket(n)]
            for j in range(min(len(d), a + 1)):
                s[j, 1] += 1
                if j < a:
                    s[j, 0] += 1
            produced = min(a + 1, len(out) - i)
            ctx.extend(out[i : i + produced])
            i += produced
    return stats, info


def table(stats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pooled_counts = stats.sum(axis=0)  # [B, k, 2]
    pooled = (pooled_counts[..., 0] + 1.0) / (pooled_counts[..., 1] + 2.0)
    conf = (stats[..., 0] + SHRINK * pooled[None]) / (stats[..., 1] + SHRINK)
    return conf, pooled


def main(argv: list[str] | None = None) -> int:
    from indicspec.tokens.script import token_scripts
    from indicspec.tokens.vocab import PinnedTokenizer, fetch_tokenizer_json

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="tune_vllm_4b")
    ap.add_argument("--model", default="qwen3-4b")
    ap.add_argument("--arm-prefix", default="A1-k8", help="block glob prefix with greedy outputs")
    ap.add_argument("--k", type=int, default=24)
    ap.add_argument("--min-n", type=int, default=2)
    ap.add_argument("--max-n", type=int, default=16)
    a = ap.parse_args(argv)
    import yaml

    models = yaml.safe_load((REPO / "configs/models.yaml").read_text(encoding="utf-8"))
    entry = {**models.get("targets", {}), **models.get("crossmodel", {})}[a.model]
    tj = fetch_tokenizer_json(PinnedTokenizer(entry["repo"], entry["revision"]))
    flags = token_scripts(tj)
    reqs = load_requests(a.run, arm_prefix=a.arm_prefix)
    splits = {r.prompt_id.split(":")[0] for r in reqs}
    stats, info = count(reqs, flags, a.k, a.min_n, a.max_n)
    conf, pooled = table(stats)
    out = {
        "model": a.model,
        "source_run": a.run,
        "source_arm": a.arm_prefix,
        "n_requests": len(reqs),
        "tasks": sorted(splits),
        "k": a.k,
        "min_n": a.min_n,
        "max_n": a.max_n,
        "boundaries": list(BOUNDARIES),
        "groups": list(GROUPS),
        "shrink": SHRINK,
        "conf": conf.round(4).tolist(),
        "pooled": pooled.round(4).tolist(),
        "observed": stats[..., 1].astype(int).tolist(),
        "info": dict(info),
    }
    dst = REPO / "results/tables" / f"script_ngram_conf_{a.model}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out), encoding="utf-8")
    print(f"{len(reqs)} requests -> {dst.relative_to(REPO)}")
    for g, name in enumerate(GROUPS):
        steps = info.get(f"steps_{name}", 0)
        nm = info.get(f"nomatch_{name}", 0)
        if steps:
            row = " ".join(f"{conf[g, b, 0]:.2f}" for b in range(conf.shape[1]))
            print(f"{name:10} steps {steps:6} no-match {nm / steps:.2f}  slot-1 conf: {row}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
