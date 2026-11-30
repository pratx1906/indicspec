"""Fitted step-cost model: predicted vs measured speed-up (D5, D-032; exploratory).

Per request, decode step time s = (e2e - ttft) / steps, where steps = verification steps for a
speculative arm and output_tokens - 1 for plain decoding. Per (arm, language, concurrency) cell the
model is

    s = a + b * T + e * C,     T = c * q  (tokens the target processes per step),  C = c * L

with c the concurrency, q = 1 (plain) or 1 + k (verified tokens per request, k drafts), and L the
mean context length (prompt + half the answer) in thousands of tokens, a KV-read proxy. It is
fitted by least squares on the plain and n-gram cells of a *fit* run, then used to predict the
speed-up of every cell of *test* runs from its measured acceptance:

    predicted speed-up = tau * s_plain(c) / s_arm(c),     tau = tokens per step (measured).

Model drafters (EAGLE-3, DFlash) add their own forward pass, which this model does not price, so
their predictions are upper bounds. Arms using vLLM adaptive verification (A7, A8) verify fewer than
1 + k tokens per step; this model still uses q = 1 + k for them (design() below), so their predicted
cost is an overestimate (the 2026-12-01 audit found earlier wording here claimed otherwise).

Usage: python -m indicspec.analysis.costmodel --fit confirm_vllm_4b --test explore_p1_lookup_vllm_4b
Writes results/tables/costmodel_<fit>.json and costmodel_<fit>_predictions.csv.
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
MODEL_DRAFTERS = ("A2", "A3", "A4", "A5")


def _k(r: dict[str, Any]) -> int:
    dp = r.get("draft_params") or {}
    raw = r.get("spec_engine_raw") or {}
    return int(dp.get("num_speculative_tokens") or raw.get("num_spec_tokens") or 0)


def cells(run: str) -> dict[tuple[str, str, int], dict[str, float]]:
    acc: dict[tuple[str, str, int], list[dict[str, float]]] = defaultdict(list)
    for block in sorted((REPO / "results/raw" / run).glob("*-*")):
        f = block / "requests.jsonl"
        if not f.exists():
            continue
        for r in read_jsonl(f):
            e2e, ttft, out = r.get("e2e_latency_s"), r.get("ttft_s"), r.get("output_tokens")
            if r.get("error") or not e2e or ttft is None or not out or out < 2:
                continue
            arm = r["arm"]
            spec = arm.split(".")[0] != "A0"
            steps = r.get("spec_verify_steps") if spec else out - 1
            if not steps:
                continue
            k = _k(r) if spec else 0
            tau = (out - 1) / steps if spec else 1.0
            acc[(arm, r["language"], int(r["concurrency"]))].append(
                {
                    "s": (e2e - ttft) / steps,
                    "tau": tau,
                    "k": float(k),
                    "L": (float(r.get("input_tokens") or 0) + out / 2) / 1000.0,
                    "tps": out / e2e,
                }
            )
    return {
        key: {m: float(np.mean([x[m] for x in xs])) for m in ("s", "tau", "k", "L", "tps")}
        | {"n": float(len(xs))}
        for key, xs in acc.items()
    }


def design(arm: str, c: int, cell: dict[str, float]) -> list[float]:
    q = 1.0 if arm.split(".")[0] == "A0" else 1.0 + cell["k"]
    return [1.0, c * q, c * cell["L"]]


def fit(cs: dict[tuple[str, str, int], dict[str, float]]) -> np.ndarray:
    rows, ys = [], []
    for (arm, _lang, c), cell in cs.items():
        base = arm.split(".")[0]
        if base in ("A0", "A1"):
            rows.append(design(arm, c, cell))
            ys.append(cell["s"])
    coef, *_ = np.linalg.lstsq(np.asarray(rows), np.asarray(ys), rcond=None)
    return np.asarray(coef)


def predict(
    cs: dict[tuple[str, str, int], dict[str, float]], coef: np.ndarray, run: str
) -> list[dict[str, Any]]:
    out = []
    for (arm, lang, c), cell in sorted(cs.items()):
        if arm == "A0":
            continue
        a0 = cs.get(("A0", lang, c))
        if a0 is None:
            continue
        s_plain = float(np.dot(coef, design("A0", c, a0)))
        s_arm = float(np.dot(coef, design(arm, c, cell)))
        out.append(
            {
                "run": run,
                "arm": arm,
                "language": lang,
                "concurrency": c,
                "tau": cell["tau"],
                "step_ms_measured": 1000 * cell["s"],
                "step_ms_predicted": 1000 * s_arm,
                "speedup_measured": cell["tps"] / a0["tps"],
                "speedup_predicted": cell["tau"] * s_plain / s_arm,
                "model_drafter": arm.split(".")[0] in MODEL_DRAFTERS,
            }
        )
    return out


def _round(x: Any) -> Any:
    if isinstance(x, float):
        return float(f"{x:.6g}")
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    return x


def _ranks(x: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(x)).astype(float)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", default="confirm_vllm_4b")
    ap.add_argument("--test", action="append", default=[])
    a = ap.parse_args(argv)
    fit_cells = cells(a.fit)
    coef = fit(fit_cells)
    preds = predict(fit_cells, coef, a.fit)
    for run in a.test:
        preds += predict(cells(run), coef, run)
    out_dir = REPO / "results/tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / f"costmodel_{a.fit}_predictions.csv"
    with open(pred_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(preds[0]))
        w.writeheader()
        for r in preds:
            w.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()})
    summary: dict[str, Any] = {
        "fit_run": a.fit,
        "coef_ms": {
            "a": 1000 * coef[0],
            "b_per_token": 1000 * coef[1],
            "e_per_kctx": 1000 * coef[2],
        },
        "runs": {},
    }
    for run in [a.fit, *a.test]:
        xs = [p for p in preds if p["run"] == run and not p["model_drafter"]]
        if not xs:
            continue
        m = np.array([p["speedup_measured"] for p in xs])
        q = np.array([p["speedup_predicted"] for p in xs])
        summary["runs"][run] = {
            "cells": len(xs),
            "median_abs_rel_error": float(np.median(np.abs(q / m - 1))),
            "rank_corr": float(np.corrcoef(_ranks(m), _ranks(q))[0, 1]),
        }
    summ_path = out_dir / f"costmodel_{a.fit}.json"
    # 6 significant digits: the least-squares fit differs in the last bits across BLAS builds
    summ_path.write_bytes(json.dumps(_round(summary), indent=2).encode())  # LF on every OS
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
