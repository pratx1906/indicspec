"""Exact greedy replay of lookup (prompt/n-gram) drafters on logged outputs (exploratory, D-031).

Under greedy decoding, the tokens a draft gets accepted at a verification step are its longest
prefix match with the target's own continuation. So any lookup rule can be scored exactly on logs:
walk through the logged output ids, ask the rule for a draft from the context (prompt + output so
far), count the matching prefix, advance by matches + 1 (the target's bonus token), and repeat. bf16
near-tie flips (D-021) are the only source of difference from a live engine run.

Rules:

* ``ngram`` (vLLM 0.34, ``v1/worker/gpu/spec_decode/ngram/speculator.py``): the longest suffix of
  ``min_n``..``max_n`` tokens that occurs earlier in the context, at its rightmost earlier position;
  draft the next ``k`` tokens, padded with the last token when fewer are available (no match: ``k``
  copies of the last token, still verified).
* ``word``: key = tokens from the start of the last ``words`` words (a word starts at a token whose
  text begins with a space or newline) to the end of the context; rightmost earlier occurrence;
  falls back to ``ngram`` (2..5) when the key does not occur.
* ``suffix``: longest suffix match of up to ``max_n`` tokens (at least 2), rightmost occurrence.

Usage (WSL or Windows; needs the Qwen3 tokenizer for word boundaries):
  python -m indicspec.analysis.replay_lookup --run confirm_vllm_4b
Outputs results/tables/replay_lookup_<run>.csv and _go.json, and a printed go/no-go summary.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from indicspec.rawio import read_jsonl

REPO = Path(__file__).resolve().parents[3]
TABLES = REPO / "results/tables"
DRAV = ("ta", "te", "kn", "ml")
LANGS = ("en", "hi", *DRAV)

Rule = Callable[[Sequence[int]], list[int]]


def _rightmost(ctx: Sequence[int], key: Sequence[int]) -> int | None:
    """Start index of the rightmost occurrence of ``key`` that ends before the final position."""
    n = len(key)
    last = len(ctx) - n - 1  # the match must end before the suffix itself
    first = key[0]
    for pos in range(last, -1, -1):
        if ctx[pos] == first and list(ctx[pos : pos + n]) == list(key):
            return pos
    return None


def _draft_from(ctx: Sequence[int], start: int, k: int) -> list[int]:
    out = list(ctx[start : start + k])
    return out + [ctx[-1]] * (k - len(out))


def _longest_suffix_match(ctx: Sequence[int], min_n: int, max_n: int) -> tuple[int, int] | None:
    """(n, start) of the longest earlier suffix match (min_n..max_n tokens); rightmost on ties."""
    size = len(ctx)
    last = ctx[-1]
    best_n, best_start = 0, -1
    for end in range(size - 2, -1, -1):  # candidate match ends at `end` (before the final token)
        if ctx[end] != last:
            continue
        n = 1
        while n < max_n and end - n >= 0 and ctx[end - n] == ctx[size - 1 - n]:
            n += 1
        if n > best_n:  # scanning right to left, so ties keep the rightmost
            best_n, best_start = n, end - n + 1
            if n == max_n:
                break
    if best_n >= min_n:
        return best_n, best_start
    return None


def ngram_rule(min_n: int, max_n: int, k: int) -> Rule:
    def rule(ctx: Sequence[int]) -> list[int]:
        hit = _longest_suffix_match(ctx, min_n, min(max_n, len(ctx) - 1))
        if hit is None:
            return [ctx[-1]] * k
        n, start = hit
        return _draft_from(ctx, start + n, k)

    return rule


def word_rule(words: int, k: int, word_start: Sequence[bool]) -> Rule:
    fallback = ngram_rule(2, 5, k)

    def rule(ctx: Sequence[int]) -> list[int]:
        seen = 0
        start = None
        for i in range(len(ctx) - 1, -1, -1):
            t = ctx[i]
            if 0 <= t < len(word_start) and word_start[t]:
                seen += 1
                if seen == words:
                    start = i
                    break
        if start is not None and len(ctx) - start >= 2:
            key = ctx[start:]
            pos = _rightmost(ctx, key)
            if pos is not None:
                return _draft_from(ctx, pos + len(key), k)
        return fallback(ctx)

    return rule


def replay(prompt: Sequence[int], output: Sequence[int], rule: Rule) -> tuple[int, int, int]:
    """(accepted, steps, drafted) for one request; the first output token comes from prefill."""
    ctx = list(prompt) + list(output[:1])
    i, acc, steps, drafted = 1, 0, 0, 0
    while i < len(output):
        d = rule(ctx)
        a = 0
        while a < len(d) and i + a < len(output) and d[a] == output[i + a]:
            a += 1
        produced = min(a + 1, len(output) - i)
        acc += produced - 1
        steps += 1
        drafted += len(d)
        ctx.extend(output[i : i + produced])
        i += produced
    return acc, steps, drafted


@dataclass
class Req:
    language: str
    prompt_id: str
    prompt: list[int]
    output: list[int]
    measured_tau: float


def load_requests(run: str, arm_prefix: str = "A1", conc: int = 1, repeat: int = 0) -> list[Req]:
    import yaml

    from indicspec.harness.sweep import load_prompts

    raw = REPO / "results/raw" / run
    cfg = yaml.safe_load((raw / "config.yaml").read_text(encoding="utf-8"))
    ps, _ = load_prompts(
        REPO / "data/bench",
        cfg["split"],
        cfg["languages"],
        cfg["tasks"],
        int(cfg["max_model_len"]) - int(cfg["max_tokens"]),
        int(cfg["max_prompts_per_cell"]),
        int(cfg["seed"]),
    )
    models = yaml.safe_load((REPO / "configs/models.yaml").read_text(encoding="utf-8"))
    tgt = models["targets"].get(cfg["model"], {})
    if tgt.get("retokenize"):  # non-Qwen target: prompts were re-encoded with its own template
        from indicspec.harness.sweep import local_snapshot, retokenize

        ps = retokenize(ps, str(local_snapshot(tgt["repo"], tgt["revision"])), cfg["split"])
    prompts = {(lang, p.prompt_id): p.token_ids for lang, xs in ps.items() for p in xs}
    out: list[Req] = []
    for block in sorted(raw.glob(f"vllm-{arm_prefix}-*")):
        for r in read_jsonl(block / "requests.jsonl"):
            if int(r["concurrency"]) != conc or int(r.get("repeat", 0)) != repeat or r.get("error"):
                continue
            ids = r.get("output_token_ids")
            steps = r.get("spec_verify_steps") or 0
            key = (r["language"], r["prompt_id"])
            if not ids or not steps or key not in prompts:
                continue
            tau = (float(r["spec_accepted_tokens"]) + steps) / steps
            out.append(Req(r["language"], r["prompt_id"], prompts[key], ids, tau))
    return out


def word_starts(model: str = "qwen3-4b") -> list[bool]:
    import yaml

    from indicspec.tokens.vocab import PinnedTokenizer, fetch_tokenizer_json, vocab_bytes

    m = yaml.safe_load((REPO / "configs/models.yaml").read_text(encoding="utf-8"))
    t = m["targets"][model]
    vb, _ = vocab_bytes(fetch_tokenizer_json(PinnedTokenizer(t["repo"], t["revision"])))
    size = max(vb) + 1
    flags = [False] * size
    for i, b in vb.items():
        flags[i] = bool(b) and b[:1] in (b" ", b"\n")
    return flags


def rules(word_start: Sequence[bool]) -> dict[str, tuple[Rule, bool]]:
    """name -> (rule, counts for the go rule)."""
    out: dict[str, tuple[Rule, bool]] = {"V0 ngram 2-5 k8": (ngram_rule(2, 5, 8), True)}
    for k, primary in ((8, True), (16, False)):
        for mx in (8, 16, 32):
            out[f"V1 ngram 2-{mx} k{k}"] = (ngram_rule(2, mx, k), primary)
        for w in (1, 2):
            out[f"V2 word{w} k{k}"] = (word_rule(w, k, word_start), primary)
        out[f"V3 suffix<=64 k{k}"] = (ngram_rule(2, 64, k), primary)
    return out


def _boot_ratio(a: np.ndarray, b: np.ndarray, n_boot: int = 2000) -> tuple[float, float, float]:
    rng = np.random.default_rng(1234)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    boots = a[idx].mean(1) / b[idx].mean(1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(a.mean() / b.mean()), float(lo), float(hi)


def analyse(reqs: Sequence[Req], word_start: Sequence[bool]) -> dict[str, Any]:
    taus: dict[str, dict[tuple[str, str], float]] = defaultdict(dict)
    drafted: dict[str, list[float]] = defaultdict(list)
    for name, (rule, _) in rules(word_start).items():
        for r in reqs:
            acc, steps, dr = replay(r.prompt, r.output, rule)
            taus[name][(r.language, r.prompt_id)] = (acc + steps) / steps if steps else 1.0
            drafted[name].append(dr / steps if steps else 0.0)
    measured = {(r.language, r.prompt_id): r.measured_tau for r in reqs}
    rows: list[dict[str, Any]] = []
    for name, t in taus.items():
        for lang in LANGS:
            keys = [k for k in t if k[0] == lang]
            if not keys:
                continue
            rows.append(
                {
                    "rule": name,
                    "language": lang,
                    "n": len(keys),
                    "tau_replay": float(np.mean([t[k] for k in keys])),
                    "tau_measured_A1": float(np.mean([measured[k] for k in keys])),
                }
            )
    v0 = taus["V0 ngram 2-5 k8"]
    calib = {
        lang: float(
            np.mean([v0[k] for k in v0 if k[0] == lang])
            / np.mean([measured[k] for k in measured if k[0] == lang])
        )
        for lang in LANGS
    }
    valid = all(abs(c - 1) <= 0.05 for c in calib.values())
    go: dict[str, Any] = {}
    dkeys = sorted(k for k in v0 if k[0] in DRAV)
    ekeys = sorted(k for k in v0 if k[0] == "en")
    for name, (_, primary) in rules(word_start).items():
        if name.startswith("V0"):
            continue
        a = np.array([taus[name][k] for k in dkeys])
        b = np.array([v0[k] for k in dkeys])
        est, lo, hi = _boot_ratio(a, b)
        en = float(np.mean([taus[name][k] for k in ekeys]) / np.mean([v0[k] for k in ekeys]))
        go[name] = {
            "dravidian_ratio": est,
            "ci": [lo, hi],
            "english_ratio": en,
            "drafted_per_step": float(np.mean(drafted[name])),
            "counts_for_go": primary,
            "go": bool(primary and est >= 1.10 and lo > 1.0 and en >= 0.98),
        }
    return {"rows": rows, "calibration": calib, "valid": valid, "go": go}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="confirm_vllm_4b")
    a = ap.parse_args(argv)
    reqs = load_requests(a.run)
    res = analyse(reqs, word_starts())
    TABLES.mkdir(parents=True, exist_ok=True)
    with open(TABLES / f"replay_lookup_{a.run}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res["rows"][0]))
        w.writeheader()
        for r in res["rows"]:
            w.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()})
    (TABLES / f"replay_lookup_{a.run}_go.json").write_text(
        json.dumps({k: res[k] for k in ("calibration", "valid", "go")}, indent=2), encoding="utf-8"
    )
    print(f"requests: {len(reqs)}  calibration valid: {res['valid']}  {res['calibration']}")
    for name, g in res["go"].items():
        print(
            f"{name:22} drav x{g['dravidian_ratio']:.3f} [{g['ci'][0]:.3f}, {g['ci'][1]:.3f}]"
            f"  en x{g['english_ratio']:.3f}  drafted/step {g['drafted_per_step']:.1f}"
            f"  {'GO' if g['go'] else '-'}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
