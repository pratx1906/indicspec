"""Sampling-distribution correctness test (brief D4 / §9; design fixed in D-029 before any data).

Speculative decoding claims to be lossless under sampling too: the accept/reject rule must leave the
output distribution exactly that of the target model. The greedy-equality gate cannot check this, so
this test draws many independent sampled continuations of the same prompts from each arm and the
baseline, and compares the distributions.

Design (D-029):

* Prompts: 4 report-split prompts per language (24), the same items for every arm.
* Each arm (tuned draft length, as in the confirmatory sweeps) and a second, independent baseline
  launch ``A0b`` (the calibration control) answer every prompt ``n_samples`` times (default 800)
  with Qwen3's non-thinking sampling settings (temperature 0.7, top_p 0.8, top_k 20), no per-request
  seed, ``max_tokens`` 8, 32 requests in flight.
* For each prompt and output position 1..8, the arm's token counts are compared with A0's by a
  chi-square test of homogeneity (tokens seen fewer than 10 times in the two samples together are
  pooled; a finished sequence counts as an ``<end>`` symbol). Position 1 comes from prefill and is a
  sanity check; speculation acts from position 2.
* Decision rule per arm: **pass** if no test is significant after Holm correction over the arm's
  tests at family-wise alpha 0.05 **and** the global test (sum of chi-squares, summed degrees of
  freedom) has p >= 0.01. The control A0b must itself pass, or the test is invalid. Largest total
  variation distance per arm is reported as an effect size.

Usage (WSL):
  python -m indicspec.harness.sampling_test --model qwen3-4b --arms A1:8 A5:15
  python -m indicspec.harness.sampling_test --model qwen3-8b --arms A3:3 A4:3 A5:15
  python -m indicspec.harness.sampling_test --model qwen3-4b --analyse-only
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
END = -1  # symbol for "sequence already finished" at a position
MIN_COUNT = 10
ALPHA = 0.05
GLOBAL_ALPHA = 0.01
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}


def position_counts(samples: Sequence[Sequence[int]], length: int) -> list[Counter[int]]:
    """Token counts per position 0..length-1; shorter sequences contribute ``END``."""
    out: list[Counter[int]] = [Counter() for _ in range(length)]
    for s in samples:
        for j in range(length):
            out[j][s[j] if j < len(s) else END] += 1
    return out


def pooled_table(a: Counter[int], b: Counter[int], min_count: int = MIN_COUNT) -> list[list[int]]:
    """2 x k contingency table; categories with combined count < min_count are pooled."""
    keep = sorted(t for t in set(a) | set(b) if a[t] + b[t] >= min_count)
    rest_a = sum(v for t, v in a.items() if t not in keep)
    rest_b = sum(v for t, v in b.items() if t not in keep)
    rows = [[a[t] for t in keep], [b[t] for t in keep]]
    if rest_a + rest_b > 0:
        rows[0].append(rest_a)
        rows[1].append(rest_b)
    return rows


def chi2_stat(table: Sequence[Sequence[int]]) -> tuple[float, int]:
    """Pearson chi-square statistic and degrees of freedom for a 2 x k table (0, 0 if k < 2)."""
    k = len(table[0])
    if k < 2:
        return 0.0, 0
    n1, n2 = sum(table[0]), sum(table[1])
    n = n1 + n2
    stat = 0.0
    for j in range(k):
        col = table[0][j] + table[1][j]
        for row, nr in ((table[0], n1), (table[1], n2)):
            e = nr * col / n
            stat += (row[j] - e) ** 2 / e
    return stat, k - 1


def tv_distance(a: Counter[int], b: Counter[int]) -> float:
    na, nb = sum(a.values()), sum(b.values())
    return 0.5 * sum(abs(a[t] / na - b[t] / nb) for t in set(a) | set(b))


def holm(pvals: Sequence[float], alpha: float = ALPHA) -> list[bool]:
    """Holm step-down: True where the hypothesis is rejected."""
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    rejected = [False] * len(pvals)
    m = len(pvals)
    for rank, i in enumerate(order):
        if pvals[i] <= alpha / (m - rank):
            rejected[i] = True
        else:
            break
    return rejected


def compare(
    base: Mapping[str, Sequence[Sequence[int]]],
    arm: Mapping[str, Sequence[Sequence[int]]],
    length: int,
) -> dict[str, Any]:
    """Per (prompt, position) chi-square tests of arm vs baseline, Holm + global decision."""
    from scipy.stats import chi2  # analysis extra

    tests: list[dict[str, Any]] = []
    for pid in sorted(set(base) & set(arm)):
        cb, ca = position_counts(base[pid], length), position_counts(arm[pid], length)
        for j in range(length):
            stat, df = chi2_stat(pooled_table(ca[j], cb[j]))
            p = float(chi2.sf(stat, df)) if df else 1.0
            tests.append(
                {
                    "prompt": pid,
                    "position": j + 1,
                    "chi2": stat,
                    "df": df,
                    "p": p,
                    "tv": tv_distance(ca[j], cb[j]),
                }
            )
    rej = holm([t["p"] for t in tests])
    for t, r in zip(tests, rej, strict=True):
        t["holm_rejected"] = r
    g_stat = sum(t["chi2"] for t in tests)
    g_df = sum(t["df"] for t in tests)
    g_p = float(chi2.sf(g_stat, g_df)) if g_df else 1.0
    worst = max(tests, key=lambda t: t["tv"]) if tests else None
    return {
        "n_tests": len(tests),
        "n_holm_rejected": sum(rej),
        "min_p": min((t["p"] for t in tests), default=1.0),
        "global_chi2": g_stat,
        "global_df": g_df,
        "global_p": g_p,
        "max_tv": worst["tv"] if worst else 0.0,
        "max_tv_at": f"{worst['prompt']}@{worst['position']}" if worst else None,
        "pass": sum(rej) == 0 and g_p >= GLOBAL_ALPHA,
        "tests": tests,
    }


def with_numerics(plan: Any, dtype: str, prefix_cache: bool) -> Any:
    """Copy of a vLLM launch plan with another --dtype and, optionally, prefix caching off.

    D-029 outcome: with prefix caching, all samples of a prompt reuse one bf16 prefill whose logits
    depend on the batch it ran in, so two launches sample from slightly different distributions.
    """
    import dataclasses

    cmd = list(plan.cmd)
    if "--dtype" in cmd:
        cmd[cmd.index("--dtype") + 1] = dtype
    else:
        cmd += ["--dtype", dtype]
    if not prefix_cache:
        cmd.append("--no-enable-prefix-caching")
    return dataclasses.replace(plan, cmd=cmd)


def _arm_spec(s: str) -> tuple[str, dict[str, Any] | None]:
    """'A5:15' -> ('A5', {'num_speculative_tokens': 15}); 'A0' / 'A0b' -> (name, None)."""
    name, _, k = s.partition(":")
    return name, ({"num_speculative_tokens": int(k)} if k else None)


async def _collect(
    base_url: str, model: str, prompts: Mapping[str, list[int]], n: int, max_tokens: int
) -> dict[str, list[list[int]]]:
    import httpx

    sem = asyncio.Semaphore(32)
    out: dict[str, list[list[int]]] = {pid: [] for pid in prompts}

    async def one(client: httpx.AsyncClient, pid: str, ids: list[int]) -> None:
        body = {
            "model": model,
            "prompt": ids,
            "max_tokens": max_tokens,
            "return_token_ids": True,
            **SAMPLING,
        }
        async with sem:
            r = await client.post(f"{base_url}/v1/completions", json=body)
        r.raise_for_status()
        out[pid].append([int(t) for t in r.json()["choices"][0].get("token_ids") or []])

    async with httpx.AsyncClient(timeout=600) as client:
        await asyncio.gather(
            *(one(client, pid, ids) for pid, ids in prompts.items() for _ in range(n))
        )
    return out


def _run_arm(
    model: str,
    arm: str,
    override: dict[str, Any] | None,
    prompts: Mapping[str, list[int]],
    n: int,
    max_tokens: int,
    out_dir: Path,
    seed: int,
    dtype: str = "bfloat16",
    prefix_cache: bool = True,
    max_model_len: int = 4096,
) -> dict[str, list[list[int]]]:
    from indicspec.harness import gpu_guard
    from indicspec.harness.server import Server, build_plan, load_configs
    from indicspec.hub import local_snapshot

    engines, arms, models = load_configs()
    tgt = models["targets"][model]
    real = "A0" if arm == "A0b" else arm
    drafter_path = None
    dkey = arms["arms"][real].get("drafter")
    if dkey:
        d = arms["drafters"][dkey.format(size=model.split("-")[-1])]
        drafter_path = str(local_snapshot(d["repo"], d["revision"]))
    vram = gpu_guard.query()
    frac = round(
        gpu_guard.max_safe_fraction(vram)
        - float(engines["vllm"].get("mem_fraction_headroom", 0.01)),
        3,
    )
    gpu_guard.preflight(frac, vram)
    gpu_guard.power_preflight(gpu_guard.power_state(), 140.0)
    plan = build_plan(
        "vllm",
        real,
        model=model,
        target_path=str(local_snapshot(tgt["repo"], tgt["revision"])),
        drafter_path=drafter_path,
        gpu_mem_util=frac,
        max_model_len=max_model_len,
        seed=seed,
        overrides=override,
    )
    plan = with_numerics(plan, dtype, prefix_cache)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    t0 = time.time()
    with Server(plan, out_dir / f"server-{arm}-{stamp}.log") as srv:
        res = asyncio.run(_collect(srv.base_url, model, prompts, n, max_tokens))
    with open(out_dir / f"{arm}.jsonl", "w", encoding="utf-8") as fh:
        meta = {
            "arm": arm,
            "override": override,
            "n": n,
            "max_tokens": max_tokens,
            "sampling": SAMPLING,
            "server_seed": seed,
            "time": stamp,
            "seconds": round(time.time() - t0, 1),
            "spec_config": plan.spec_config,
            "dtype": dtype,
            "prefix_cache": prefix_cache,
            "max_model_len": max_model_len,
        }
        fh.write(json.dumps({"meta": meta}) + "\n")
        for pid, samples in res.items():
            for s in samples:
                fh.write(json.dumps({"prompt": pid, "ids": s}) + "\n")
    return res


def load_samples(path: Path) -> dict[str, list[list[int]]]:
    out: dict[str, list[list[int]]] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if "prompt" in r:
                out.setdefault(r["prompt"], []).append(r["ids"])
    return out


def analyse(out_dir: Path, max_tokens: int) -> dict[str, Any]:
    base = load_samples(out_dir / "A0.jsonl")
    summary: dict[str, Any] = {
        "rule": "Holm FWER 0.05 over (prompt, position) and global p >= 0.01"
    }
    for f in sorted(out_dir.glob("*.jsonl")):
        arm = f.stem
        if arm == "A0":
            continue
        res = compare(base, load_samples(f), max_tokens)
        tests = res.pop("tests")
        with open(out_dir / f"tests-{arm}.json", "w", encoding="utf-8") as fh:
            json.dump(tests, fh)
        summary[arm] = res
    summary["valid"] = bool(summary.get("A0b", {}).get("pass"))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arms", nargs="*", default=[], help="e.g. A1:8 A5:15 (A0 and A0b are added)")
    ap.add_argument("--n-per-lang", type=int, default=4)
    ap.add_argument("--n-samples", type=int, default=800)
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--tag", default="", help="output folder suffix, e.g. fp32")
    a = ap.parse_args(argv)
    out_dir = REPO / "results/raw" / f"sampling_{a.model}{'_' + a.tag if a.tag else ''}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not a.analyse_only:
        from indicspec.harness.sweep import load_prompts

        ps, _ = load_prompts(
            REPO / "data/bench",
            "report",
            ("en", "hi", "ta", "te", "kn", "ml"),
            ("chat", "qa", "summarisation", "translation"),
            4096 - a.max_tokens,
            a.n_per_lang,
            a.seed,
        )
        prompts = {f"{lang}|{p.prompt_id}": p.token_ids for lang, xs in ps.items() for p in xs}
        # baseline, then arms, then the independent second baseline (calibration control)
        for spec in ["A0", *a.arms, "A0b"]:
            name, override = _arm_spec(spec)
            if (out_dir / f"{name}.jsonl").exists():
                print(f"skip {name}: already collected")
                continue
            print(f"{time.strftime('%T')} collecting {name} {override or ''}", flush=True)
            _run_arm(
                a.model,
                name,
                override,
                prompts,
                a.n_samples,
                a.max_tokens,
                out_dir,
                a.seed + (1 if name == "A0b" else 0),
                a.dtype,
                not a.no_prefix_cache,
                a.max_model_len,
            )
    summary = analyse(out_dir, a.max_tokens)
    print(json.dumps(summary, indent=1))
    return (
        0
        if summary["valid"]
        and all(v["pass"] for k, v in summary.items() if isinstance(v, dict) and k != "A0b")
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
