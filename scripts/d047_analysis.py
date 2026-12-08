"""D-047: check `vllm bench draft-coverage` against independent L4 measurements, and audit vLLM's
spec-decode acceptance counters on our own run (CPU only; reads head A's d2t with range reads).

    python scripts/d047_analysis.py --out results/tables/d047_analysis.json

Inputs (results/raw/d047_l4_validation/):
- coverage_cjk_head{A,B}.json: `vllm bench draft-coverage --output-json` for samal92 heads
  A (RedHat d2t) and B (per-language d2t), FLORES-200 devtest (1,012 sentences), k=3;
- ahlag_l4_heads_cb89263.tsv: throughput and acceptance on one L4 (vLLM 0.34, K=3);
- headA_spec_run_*.json: our run of head A (scripts/d047_spec_run.py): counter deltas and
  output token ids.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "results/raw/d047_l4_validation"
sys.path.insert(0, str(REPO / "scripts"))
HEAD_A = "samal92/Qwen3-8B-eagle3-multilingual-redhat-vocab"
EOS = 151645  # Qwen3 <|im_end|>


def oracle_accepts(flags: list[bool], k: int = 3) -> list[int]:
    """Accepted drafts per step of a perfect chain drafter; the first token comes from prefill."""
    out, i, n = [], 1, len(flags)
    while i < n:
        run = 0
        while run < k and i + run < n and flags[i + run]:
            run += 1
        out.append(min(run, n - i - 1))
        i += min(run + 1, n - i)
    return out


def flags_vs_l4() -> dict:
    cov = {"A": json.loads((RAW / "coverage_cjk_headA.json").read_text())}
    cov["B"] = json.loads((RAW / "coverage_cjk_headB.json").read_text())
    rows = [
        line.rstrip("\n").split("\t")
        for line in (RAW / "ahlag_l4_heads_cb89263.tsv")
        .read_text(encoding="utf-8")
        .splitlines(True)
        if not line.startswith("#")
    ][1:]
    tok = {(c, int(n), g): float(t) for c, n, g, t, *_ in rows}
    out = {}
    for conc in (16, 1):
        cells, counts = (
            [],
            {
                "flagged_slower": 0,
                "flagged_faster": 0,
                "unflagged_slower": 0,
                "unflagged_faster": 0,
            },
        )
        for c, n, g, t, tau, *_ in rows:
            if int(n) != conc or c == "none":
                continue
            r = cov["B" if c == "headB" else "A"]
            ratio = r["results"][g]["ceiling_ratio"]
            decl = r["declared_languages"]
            undeclared = decl is not None and g.casefold() not in {d.casefold() for d in decl}
            flagged = ratio < 0.5 or undeclared
            speed = float(t) / tok[("none", conc, g)]
            counts[
                f"{'flagged' if flagged else 'unflagged'}_{'slower' if speed < 1 else 'faster'}"
            ] += 1
            cells.append(
                {
                    "head": c,
                    "lang": g,
                    "ratio": round(ratio, 3),
                    "undeclared": undeclared,
                    "speedup": round(speed, 3),
                    "tau": float(tau),
                    "ceiling_ref_text": round(r["results"][g]["ceiling"], 3),
                }
            )
        out[f"{conc}_clients"] = {"counts": counts, "cells": cells}
    return out


def counter_audit(head_a: set[int]) -> dict:
    out = {}
    for name in ("headA_spec_run_500.json", "headA_spec_run_ignoreeos_200.json"):
        run = json.loads((RAW / name).read_text(encoding="utf-8"))
        res = {}
        for lang, r in run.items():
            c = r["counters"]
            drafts, acc = (
                c["vllm:spec_decode_num_drafts"],
                c["vllm:spec_decode_num_accepted_tokens"],
            )
            seqs = [s for s in r["token_ids"] if s]
            n, returned = len(r["token_ids"]), sum(len(s) for s in r["token_ids"])
            excess = n + drafts + acc - returned  # tokens the counters account for but not returned
            o = [a for s in seqs for a in oracle_accepts([t in head_a for t in s])]
            res[lang] = {
                "requests": n,
                "ended_on_eos": sum(1 for s in seqs if s[-1] == EOS),
                "tau_reported": round(1 + acc / drafts, 3),
                "tau_on_returned_tokens": round(1 + (acc - excess) / drafts, 3),
                "oracle_tau_same_tokens": round(1 + sum(o) / len(o), 3),
                "per_pos_reported": [round(p, 4) for p in r["per_pos"]],
                "per_pos_oracle_same_tokens": [
                    round(sum(a > p for a in o) / len(o), 4) for p in range(3)
                ],
                "excess_tokens": round(excess),
                "excess_per_request": round(excess / n, 2),
            }
        out[name] = res
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=REPO / "results/tables/d047_analysis.json")
    a = ap.parse_args()
    from d046_head_survey import read_head
    from huggingface_hub import HfApi, HfFileSystem

    _, d2t = read_head(HfApi(), HfFileSystem(), HEAD_A)
    head_a = {i + o for i, o in enumerate(d2t)}
    result = {"flags_vs_l4": flags_vs_l4(), "counter_audit": counter_audit(head_a)}
    a.out.write_text(json.dumps(result, indent=1))
    for conc, v in result["flags_vs_l4"].items():
        print(conc, v["counts"])
    for name, res in result["counter_audit"].items():
        for lang, r in res.items():
            print(
                name,
                lang,
                {
                    k: r[k]
                    for k in (
                        "tau_reported",
                        "tau_on_returned_tokens",
                        "oracle_tau_same_tokens",
                        "excess_per_request",
                    )
                },
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
