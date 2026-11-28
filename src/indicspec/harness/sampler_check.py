"""P0 (D-031): numerics-free check of vLLM 0.34's speculative rejection sampler.

Speculative sampling is lossless if, whatever the drafts are, the first emitted token follows the
target distribution p0 and, given that the first draft was accepted, the second emitted token
follows p1. This calls vLLM's own ``rejection_sample`` (in ``v1/worker/gpu/spec_decode/``)
directly with known target logits, so no model numerics are involved, and compares the empirical
distributions of emitted tokens with the exact softmax targets.

Two paths, as used by the project's drafters:

* ``no_draft_logits``: deterministic proposals (n-gram, suffix). Drafts are drawn per request
  from q but verified as one-hot proposals.
* ``draft_logits``: probabilistic drafts with cached draft logits (EAGLE-3, DFlash). Drafts are
  drawn from q = softmax(draft_logits / T) and q is given to the sampler.

Each (path, temperature) gives a chi-square goodness-of-fit test for the first token (vs p0) and
for the second token among requests whose first draft was accepted (vs p1); the observed
first-draft acceptance rate is compared with its exact value. Pass: no test rejected after Holm
(alpha 0.05), every total-variation distance below 0.01, acceptance rates within 0.005.

Runs in the vLLM venv on the GPU (seconds), e.g.
  ~/.cache/indicspec/venv-vllm/bin/python -m indicspec.harness.sampler_check
Writes results/raw/sampler_check/summary.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]


def _holm(ps: list[float], alpha: float = 0.05) -> list[bool]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    rej = [False] * len(ps)
    for rank, i in enumerate(order):
        if ps[i] <= alpha / (len(ps) - rank):
            rej[i] = True
        else:
            break
    return rej


def run_case(
    use_draft_logits: bool,
    temperature: float,
    n_req: int = 200_000,
    k: int = 3,
    vocab: int = 64,
    seed: int = 1234,
    chunk: int = 500_000,
) -> dict[str, Any]:
    """Run ``n_req`` requests in chunks of at most ``chunk`` (fresh drafts and seeds per chunk)."""
    import torch

    parts = []
    done = 0
    while done < n_req:
        m = min(chunk, n_req - done)
        parts.append(_run_chunk(use_draft_logits, temperature, m, k, vocab, seed, done // chunk))
        done += m
    first = torch.cat([p["first"] for p in parts])
    second = torch.cat([p["second"] for p in parts])
    accepted0 = torch.cat([p["accepted0"] for p in parts])
    num_sampled = torch.cat([p["num_sampled"] for p in parts])
    p, q = parts[0]["p"], parts[0]["q"]
    return _summarise(
        use_draft_logits,
        temperature,
        n_req,
        k,
        vocab,
        first,
        second,
        accepted0,
        num_sampled,
        p,
        q,
        sum(x["seconds"] for x in parts),
    )


def _run_chunk(
    use_draft_logits: bool,
    temperature: float,
    n_req: int,
    k: int,
    vocab: int,
    seed: int,
    chunk_idx: int,
) -> dict[str, Any]:
    import torch
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

    dev = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(seed)
    tl = (
        torch.randn(k + 1, vocab, generator=g) * 2.0
    )  # target logits per position (k drafts + bonus)
    dl = tl[:k] + torch.randn(k, vocab, generator=g) * 1.5  # draft logits: related but different
    p = torch.softmax(tl / temperature, dim=-1)
    q = torch.softmax(dl / temperature, dim=-1)
    if chunk_idx:  # same target/draft distributions, fresh drafts and request seeds per chunk
        g = torch.Generator(device="cpu").manual_seed(seed + 1000 * chunk_idx)

    drafts = torch.stack(
        [torch.multinomial(q[i], n_req, replacement=True, generator=g) for i in range(k)], dim=1
    )  # [n_req, k]
    n_logits = n_req * (k + 1)
    # vLLM scales target logits by temperature before rejection sampling
    # (Sampler.apply_sampling_params); draft logits are cached unscaled and scaled in the kernel.
    target_logits = (tl / temperature).repeat(n_req, 1).to(dev).contiguous()
    draft_sampled = torch.zeros(n_req, k + 1, dtype=torch.int64)
    draft_sampled[:, 1:] = drafts  # slot 0 holds the previously sampled token (unused here)
    draft_sampled = draft_sampled.reshape(-1).to(dev)
    cu = (torch.arange(n_req + 1, dtype=torch.int32) * (k + 1)).to(dev)
    idx_mapping = torch.arange(n_req, dtype=torch.int32).to(dev)
    expanded_idx = torch.arange(n_req, dtype=torch.int32).repeat_interleave(k + 1).to(dev)
    local_pos = torch.arange(k + 1, dtype=torch.int32).repeat(n_req).to(dev)
    pos = (1000 + local_pos).to(torch.int64)
    temp = torch.full((n_req,), temperature, dtype=torch.float32, device=dev)
    seeds = torch.randint(0, 2**62, (n_req,), generator=g, dtype=torch.int64).to(dev)

    cache = None
    if use_draft_logits:
        cache = DraftLogitsCache(n_req, k, vocab, dtype=torch.float32, fill=0.0, device=dev)
        cache.values.copy_(dl.unsqueeze(0).expand(n_req, k, vocab))

    t0 = time.time()
    sampled, num_sampled = rejection_sample(
        target_logits,
        cache,
        draft_sampled,
        cu,
        pos,
        idx_mapping,
        expanded_idx,
        local_pos,
        temp,
        seeds,
        k,
    )
    torch.cuda.synchronize()
    secs = time.time() - t0
    sampled = sampled.cpu()
    num_sampled = num_sampled.cpu()
    assert n_logits == target_logits.shape[0]

    first = sampled[:, 0]
    accepted0 = first == drafts[:, 0]
    second = sampled[accepted0 & (num_sampled >= 2), 1]
    del target_logits, cache
    torch.cuda.empty_cache()
    return {
        "first": first,
        "second": second,
        "accepted0": accepted0,
        "num_sampled": num_sampled,
        "p": p,
        "q": q,
        "seconds": secs,
    }


def _summarise(
    use_draft_logits: bool,
    temperature: float,
    n_req: int,
    k: int,
    vocab: int,
    first: Any,
    second: Any,
    accepted0: Any,
    num_sampled: Any,
    p: Any,
    q: Any,
    secs: float,
) -> dict[str, Any]:
    import torch

    def gof(x: Any, probs: Any) -> dict[str, Any]:
        obs = torch.bincount(x, minlength=vocab).double()
        exp = probs.double() * obs.sum()
        keep = exp >= 5
        o = [*obs[keep].tolist(), float(obs[~keep].sum())]
        e = [*exp[keep].tolist(), float(exp[~keep].sum())]
        if e[-1] == 0:
            o, e = o[:-1], e[:-1]
        stat = sum((oi - ei) ** 2 / ei for oi, ei in zip(o, e, strict=True))
        df = len(o) - 1
        # chi-square survival function: regularised upper incomplete gamma Q(df/2, stat/2)
        pval = float(torch.special.gammaincc(torch.tensor(df / 2), torch.tensor(stat / 2)))
        tv = 0.5 * float((obs / obs.sum() - probs.double()).abs().sum())
        return {"n": int(obs.sum()), "chi2": float(stat), "p": pval, "tv": tv}

    if use_draft_logits:
        acc_exact = float(torch.minimum(p[0], q[0]).sum())  # sum_x min(p, q)
    else:
        acc_exact = float((q[0] * p[0]).sum())  # E_{d~q}[p(d)] for a one-hot proposal
    return {
        "path": "draft_logits" if use_draft_logits else "no_draft_logits",
        "temperature": temperature,
        "n_requests": n_req,
        "k": k,
        "vocab": vocab,
        "seconds": round(secs, 3),
        "first_token": gof(first, p[0]),
        "second_token_given_accept": gof(second, p[1]),
        "accept_rate_observed": float(accepted0.double().mean()),
        "accept_rate_exact": acc_exact,
        "mean_tokens_per_step": float(num_sampled.double().mean()),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--n-req", type=int, default=200_000)
    ap.add_argument("--tag", default="", help="output dir suffix, e.g. 2m")
    a = ap.parse_args(argv)
    cases = [run_case(dl, t, n_req=a.n_req) for dl in (False, True) for t in (1.0, 0.7)]
    tests = [(c, key) for c in cases for key in ("first_token", "second_token_given_accept")]
    rej = _holm([c[key]["p"] for c, key in tests])
    for (c, key), r in zip(tests, rej, strict=True):
        c[key]["holm_rejected"] = r
    acc_ok = all(abs(c["accept_rate_observed"] - c["accept_rate_exact"]) < 0.005 for c in cases)
    passed = not any(rej) and all(c[key]["tv"] < 0.01 for c, key in tests) and acc_ok
    out = {"pass": passed, "accept_rates_match": acc_ok, "cases": cases}
    d = REPO / ("results/raw/sampler_check" + (f"_{a.tag}" if a.tag else ""))
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
