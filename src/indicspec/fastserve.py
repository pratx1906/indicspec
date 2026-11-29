"""fastserve: pick the fastest lossless vLLM serving setup for *your* model, prompts and load.

The study (D-031, D-032) found that the best speculative-decoding setup depends on the model, the
language and the number of concurrent users, and that a configuration change (vLLM's suffix drafter
with adaptive verification) beat everything else on three models. fastserve turns that into a
general procedure that does not assume our results transfer: it measures each candidate on the
user's own hardware and prompts, then recommends (or launches) the winner.

Candidates (all lossless: speculative decoding verifies every token with the target model):

* ``plain``      no speculation (reference);
* ``ngram8``     vLLM n-gram prompt lookup, 8 drafts (window 2-5);
* ``suffix-av``  vLLM suffix drafter, 24 drafts, adaptive verification, default attention backend;
* ``suffix-av-triton``  the same on the Triton attention backend (needed on GPUs whose
  default backend cannot replay variable-length decode graphs, e.g. sm_120 laptops);
* ``bytecomp-av-triton``  suffix + adaptive verification + the byte-completion fallback
  (D-034), whose successor table is built here from the prompt texts and the model's tokenizer
  (no model outputs).

A candidate whose server fails to start (e.g. adaptive verification unsupported on this backend) is
recorded as unsupported and skipped. Selection rule: among candidates never slower than ``plain`` by
more than ``--tolerance`` (default 2%) at any tested concurrency, pick the highest geometric-mean
throughput ratio over the tested concurrencies; ``plain`` if none qualifies.

Usage (driver in the CPU venv; servers run from the vLLM venv in configs/engines.yaml)::

    python -m indicspec.fastserve tune --model Qwen/Qwen3-4B --languages ta,te,en
    python -m indicspec.fastserve tune --model /path/to/model --prompts my_prompts.jsonl
    python -m indicspec.fastserve serve --plan results/fastserve/<name>/plan.json --port 8000

``--prompts`` is a JSONL file of ``{"messages": [...]}`` (chat) or ``{"prompt": "..."}`` (raw text)
rows. Without it, items from the IndicSpec-Bench tuning split in ``--languages`` are used.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from indicspec.harness.loadgen import LoadSpec, Prompt, run_load
from indicspec.harness.server import REPO, Server, build_plan, load_configs
from indicspec.harness.sweep import encode_messages

CANDIDATES: dict[str, dict[str, Any]] = {
    "plain": {"spec": None, "args": []},
    "ngram8": {
        "spec": {
            "method": "ngram",
            "num_speculative_tokens": 8,
            "prompt_lookup_min": 2,
            "prompt_lookup_max": 5,
        },
        "args": [],
    },
    "suffix-av": {
        "spec": {
            "method": "suffix",
            "num_speculative_tokens": 24,
            "suffix_decoding_max_cached_requests": 0,
            "enable_adaptive_verification": True,
        },
        "args": [],
    },
    "suffix-av-triton": {
        "spec": {
            "method": "suffix",
            "num_speculative_tokens": 24,
            "suffix_decoding_max_cached_requests": 0,
            "enable_adaptive_verification": True,
        },
        "args": ["--attention-backend", "TRITON_ATTN"],
    },
    # D-034 B2: suffix + script-gated byte-completion fallback (plugins/vllm); tune() fills in
    # "{table}" (smoothed, alpha 2)
    "bytecomp-av-triton": {
        "spec": {
            "method": "bytecomp2_suffix",
            "num_speculative_tokens": 24,
            "suffix_decoding_max_cached_requests": 0,
            "enable_adaptive_verification": True,
            "speculator_options": {
                "table": "{table}",
                "chain": 8,
                "gate": ["devanagari", "dravidian"],
            },
        },
        "args": ["--attention-backend", "TRITON_ATTN"],
    },
}


def _with_table(spec: dict[str, Any] | None, table: str | None) -> dict[str, Any] | None:
    if not spec or "speculator_options" not in spec:
        return spec
    opts = {k: (table if v == "{table}" else v) for k, v in spec["speculator_options"].items()}
    return {**spec, "speculator_options": opts}


def build_bytecomp_table(model_path: str, texts: list[str], dst: Path) -> Path:
    """Successor table from plain text and the model's own tokenizer (D-034); no model outputs."""
    from tokenizers import Tokenizer

    from indicspec.drafters.bytecomp_table import build, save_npz

    tok = Tokenizer.from_file(str(Path(model_path) / "tokenizer.json"))
    cfg = json.loads((Path(model_path) / "config.json").read_text(encoding="utf-8"))
    vocab = int(cfg.get("vocab_size") or cfg.get("text_config", {}).get("vocab_size") or 0)
    vocab = max(vocab, tok.get_vocab_size())
    table = build([tok.encode(x, add_special_tokens=False).ids for x in texts], vocab, alpha=2.0)
    save_npz(dst, table)
    return dst


@dataclass
class Measurement:
    candidate: str
    supported: bool
    error: str | None = None
    tps: dict[int, float] = field(default_factory=dict)  # concurrency -> output tokens / s
    p50_latency_s: dict[int, float] = field(default_factory=dict)


def choose(ms: list[Measurement], tolerance: float = 0.02) -> tuple[str, dict[str, Any]]:
    """Selection rule (see module docstring). Returns (winner, per-candidate ratios)."""
    base = next((m for m in ms if m.candidate == "plain" and m.supported), None)
    if base is None or not base.tps:
        raise ValueError("plain decoding must be measured first")
    table: dict[str, Any] = {}
    best, best_score = "plain", 1.0
    for m in ms:
        if not m.supported or m.candidate == "plain":
            continue
        cs = sorted(c for c in base.tps if c in m.tps)
        if not cs:
            continue
        ratios = {c: m.tps[c] / base.tps[c] for c in cs}
        geo = math.exp(sum(math.log(r) for r in ratios.values()) / len(ratios))
        safe = all(r >= 1.0 - tolerance for r in ratios.values())
        table[m.candidate] = {"ratios": ratios, "geomean": geo, "never_slower": safe}
        if safe and geo > best_score:
            best, best_score = m.candidate, geo
    return best, table


def load_user_prompts(path: Path, model_path: str, limit: int) -> list[Prompt]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    out = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        r = json.loads(line)
        if "messages" in r:
            ids = encode_messages(tok, r["messages"])
        else:
            ids = list(tok.encode(r["prompt"]))
        out.append(Prompt(f"user:{i}", str(r.get("language", "user")), "user", ids))
        if len(out) >= limit:
            break
    return out


def bench_prompts(model_path: str, languages: list[str], n: int, max_len: int) -> list[Prompt]:
    from indicspec.harness.sweep import load_prompts, retokenize

    ps, _ = load_prompts(
        REPO / "data/bench",
        "tuning",
        languages,
        ["chat", "qa", "summarisation", "translation"],
        max_len,
        n,
        1234,
    )
    ps = retokenize(ps, model_path, "tuning")
    return [p for lang in languages for p in ps.get(lang, []) if len(p.token_ids) <= max_len]


def resolve_model(model: str, revision: str | None) -> str:
    if Path(model).exists():
        return str(Path(model).resolve())
    from indicspec.hub import local_snapshot

    return str(local_snapshot(model, revision))


def measure(
    name: str,
    model_path: str,
    prompts: list[Prompt],
    concurrency: list[int],
    max_tokens: int,
    max_model_len: int,
    gpu_mem_util: float,
    log_dir: Path,
    table: str | None = None,
) -> Measurement:
    cand = CANDIDATES[name]
    engines, _, _ = load_configs()
    plan = build_plan(
        "vllm",
        "cand",
        model="fastserve",
        target_path=model_path,
        drafter_path=None,
        max_model_len=max_model_len,
        gpu_mem_util=gpu_mem_util,
        max_num_seqs=max(concurrency),
        engines=engines,
        arms={"arms": {"cand": {"vllm": _with_table(cand["spec"], table)}}},
        extra_args=cand["args"],
    )
    m = Measurement(name, supported=True)
    try:
        with Server(plan, log_dir / f"server-{name}.log") as srv:
            for c in concurrency:
                spec = LoadSpec(
                    base_url=srv.base_url,
                    model="fastserve",
                    max_tokens=max_tokens,
                    concurrency=c,
                )
                asyncio.run(run_load(spec, prompts[: min(len(prompts), 4)]))  # warm-up
                results, wall = asyncio.run(run_load(spec, prompts))
                ok = [r for r in results if not r.error]
                m.tps[c] = sum(r.output_tokens for r in ok) / wall
                lat = sorted(r.e2e_s for r in ok if r.e2e_s is not None)
                m.p50_latency_s[c] = lat[len(lat) // 2] if lat else float("nan")
                print(f"  {name:18} c={c:<3} {m.tps[c]:8.1f} tok/s", flush=True)
    except (RuntimeError, TimeoutError) as exc:
        m.supported, m.error = False, str(exc)[-600:]
        print(f"  {name:18} unsupported here: {str(exc).splitlines()[-1][:160]}", flush=True)
    return m


def serve_command(
    model_path: str, name: str, port: int, max_model_len: int, table: str | None = None
) -> list[str]:
    engines, _, _ = load_configs()
    venv = os.path.expanduser(engines["vllm"]["venv"])
    cmd = [f"{venv}/bin/vllm", "serve", model_path, "--port", str(port)]
    cmd += ["--max-model-len", str(max_model_len)]
    cand = CANDIDATES[name]
    if cand["spec"]:
        cmd += ["--speculative-config", json.dumps(_with_table(cand["spec"], table))]
    return cmd + list(cand["args"])


def tune(a: argparse.Namespace) -> int:
    from indicspec.harness import gpu_guard

    model_path = resolve_model(a.model, a.revision)
    conc = [int(x) for x in a.concurrency.split(",")]
    limit = a.max_model_len - a.max_tokens
    if a.prompts:
        prompts = load_user_prompts(Path(a.prompts), model_path, a.n * 8)
        texts = []
        for line in Path(a.prompts).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                texts += [m["content"] for m in r.get("messages", [])] or [r.get("prompt", "")]
    else:
        from indicspec.drafters.bytecomp_table import pilot_texts

        langs = a.languages.split(",")
        prompts = bench_prompts(model_path, langs, a.n, limit)
        texts = pilot_texts()
    prompts = [p for p in prompts if len(p.token_ids) <= limit]
    if not prompts:
        raise SystemExit("no prompts fit the length limit")
    vram = gpu_guard.query()
    frac = a.gpu_mem_util or round(gpu_guard.max_safe_fraction(vram) - 0.01, 3)
    gpu_guard.preflight(frac, vram)
    name = a.name or Path(model_path).name
    out_dir = REPO / "results/fastserve" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    table = str(build_bytecomp_table(model_path, texts, out_dir / "bytecomp.npz"))
    print(f"fastserve: {len(prompts)} prompts, concurrency {conc}, model {model_path}", flush=True)
    t0 = time.time()
    ms = [
        measure(c, model_path, prompts, conc, a.max_tokens, a.max_model_len, frac, out_dir, table)
        for c in a.candidates.split(",")
    ]
    winner, comp = choose(ms, a.tolerance)
    plan = {
        "model": a.model,
        "model_path": model_path,
        "prompts": a.prompts or f"IndicSpec-Bench tuning split: {a.languages}",
        "n_prompts": len(prompts),
        "concurrency": conc,
        "max_tokens": a.max_tokens,
        "tolerance": a.tolerance,
        "measurements": [m.__dict__ for m in ms],
        "comparison": comp,
        "winner": winner,
        "table": table,
        "serve_command": serve_command(model_path, winner, 8000, a.max_model_len, table),
        "seconds": round(time.time() - t0, 1),
    }
    path = out_dir / "plan.json"
    path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(f"\nwinner: {winner}")
    for k, v in comp.items():
        rs = " ".join(f"c{c}:x{r:.2f}" for c, r in v["ratios"].items())
        print(f"  {k:18} {rs}  geomean x{v['geomean']:.2f}  never slower: {v['never_slower']}")
    print("serve with:\n  " + " ".join(plan["serve_command"]))
    print(f"plan: {path}")
    return 0


def serve(a: argparse.Namespace) -> int:
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    cmd = serve_command(
        plan["model_path"], plan["winner"], a.port, a.max_model_len, plan.get("table")
    )
    engines, _, _ = load_configs()
    env = {**os.environ, **{k: str(v) for k, v in (engines["vllm"].get("env") or {}).items()}}
    print(" ".join(cmd), flush=True)
    return subprocess.call(cmd, env=env)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fastserve")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune", help="measure candidates and write a plan")
    t.add_argument("--model", required=True, help="HF repo id (cached) or local path")
    t.add_argument("--revision", default=None)
    t.add_argument("--name", default=None)
    t.add_argument("--prompts", default=None, help="JSONL of {messages} or {prompt} rows")
    t.add_argument("--languages", default="ta,te,kn,ml,hi,en")
    t.add_argument("--n", type=int, default=8, help="bench items per language")
    t.add_argument("--concurrency", default="1,8,32")
    t.add_argument("--max-tokens", type=int, default=256)
    t.add_argument("--max-model-len", type=int, default=4096)
    t.add_argument("--gpu-mem-util", type=float, default=None)
    t.add_argument("--tolerance", type=float, default=0.02)
    t.add_argument("--candidates", default=",".join(CANDIDATES))
    s = sub.add_parser("serve", help="launch vLLM with a plan's winner")
    s.add_argument("--plan", required=True)
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--max-model-len", type=int, default=4096)
    a = ap.parse_args(argv)
    return tune(a) if a.cmd == "tune" else serve(a)


if __name__ == "__main__":
    raise SystemExit(main())
