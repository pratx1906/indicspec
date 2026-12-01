"""D-040 live router test on one GPU: what IndicRoute costs, and whether it routes as designed.

Starts one vLLM server (Gemma 4 E4B, plain), then the IndicRoute proxy in front of it with two
backend entries that both point at that server but carry different capacity-curve labels
(``gemma-4-e4b|A0`` and ``qwen3-4b|A7``), so the router makes real language- and load-dependent
choices while every request is served by the same engine. Sends chat requests (text, so the
router detects the script) directly and through the proxy, in ABBA order (direct, proxy, proxy,
direct), at 1 and 32 users, English and Telugu. Measures per-request time to first token and
end-to-end latency, and the routing decisions.

Both models cannot share the 24 GB GPU (7.6 GB + 15 GB of weights), so model-to-model routing is
evaluated with the capacity calculator; this test covers the router's own overhead and logic.

Run in WSL with the vLLM venv:
    PYTHONPATH=src ~/.cache/indicspec/venv-vllm/bin/python scripts/d040_proxy_test.py \
        --curves results/tables/d040_capacity.json --out results/tables/d040_proxy_test.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx

from indicspec.harness.server import Server, build_plan, load_configs
from indicspec.hub import local_snapshot

ROOT = Path(__file__).resolve().parents[1]
MODEL = "gemma-4-e4b"


def prompts(lang: str, n: int, offset: int = 300) -> list[list[dict]]:
    out = []
    for task in ("qa", "translation"):
        for line in (ROOT / f"data/bench/{task}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["split"] == "report" and r["lang"] == lang:
                out.append(r["messages"])
    out.sort(key=lambda m: json.dumps(m, ensure_ascii=False))
    return out[offset : offset + n]


async def one(client: httpx.AsyncClient, url: str, msgs: list[dict], max_tokens: int) -> dict:
    body = {
        "model": MODEL,
        "messages": msgs,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    ttft = None
    toks = 0
    backend = None
    async with client.stream("POST", f"{url}/v1/chat/completions", json=body) as resp:
        backend = resp.headers.get("x-indicroute-backend")
        async for line in resp.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            if ttft is None and ev.get("choices") and ev["choices"][0]["delta"].get("content"):
                ttft = time.perf_counter() - t0
            if ev.get("usage"):
                toks = int(ev["usage"]["completion_tokens"])
    return {
        "e2e": time.perf_counter() - t0,
        "ttft": ttft or 0.0,
        "tokens": toks,
        "backend": backend,
    }


async def load(url: str, msgs: list[list[dict]], users: int, max_tokens: int) -> list[dict]:
    sem = asyncio.Semaphore(users)
    async with httpx.AsyncClient(timeout=600, limits=httpx.Limits(max_connections=users + 4)) as c:

        async def g(m: list[dict]) -> dict:
            async with sem:
                return await one(c, url, m, max_tokens)

        return list(await asyncio.gather(*(g(m) for m in msgs)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--curves", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=256)
    a = ap.parse_args()
    engines, arms, models = load_configs()
    tgt = models["targets"][MODEL]
    plan = build_plan(
        "vllm",
        "A0",
        model=MODEL,
        target_path=str(local_snapshot(tgt["repo"], tgt["revision"])),
        drafter_path=None,
        port=8101,
        max_model_len=6144,
        gpu_mem_util=0.85,
        max_num_seqs=64,
        engines=engines,
        arms=arms,
    )
    log_dir = Path.home() / ".cache/indicspec/logs"
    results: dict = {"runs": []}
    with Server(plan, log_dir / "d040_proxy_server.log") as srv:
        proxy = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "indicspec.route",
                "serve",
                "--curves",
                a.curves,
                "--port",
                "8100",
                "--backend",
                f"gemma={srv.base_url},{MODEL},gemma-4-e4b|A0",
                "--backend",
                f"qwen={srv.base_url},{MODEL},qwen3-4b|A7",
            ],
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        )
        try:
            for _ in range(60):
                try:
                    if httpx.get("http://127.0.0.1:8100/v1/models", timeout=2).status_code == 200:
                        break
                except httpx.HTTPError:
                    time.sleep(1)
            urls = {"direct": srv.base_url, "proxy": "http://127.0.0.1:8100"}
            asyncio.run(load(urls["direct"], prompts("en", 4), 4, 16))  # warm-up
            for users in (1, 32):
                for lang in ("en", "te"):
                    msgs = prompts(lang, 16 if users == 1 else 64)
                    for rep, via in enumerate(("direct", "proxy", "proxy", "direct")):
                        t0 = time.perf_counter()
                        rs = asyncio.run(load(urls[via], msgs, users, a.max_tokens))
                        wall = time.perf_counter() - t0
                        row = {
                            "users": users,
                            "lang": lang,
                            "via": via,
                            "rep": rep,
                            "n": len(rs),
                            "wall_s": wall,
                            "ttft_med_s": statistics.median(r["ttft"] for r in rs),
                            "e2e_med_s": statistics.median(r["e2e"] for r in rs),
                            "tokens_per_s_total": sum(r["tokens"] for r in rs) / wall,
                            "backends": {
                                b: sum(r["backend"] == b for r in rs) for b in ("gemma", "qwen")
                            }
                            if via == "proxy"
                            else None,
                        }
                        results["runs"].append(row)
                        print(json.dumps(row), flush=True)
            results["router_stats"] = httpx.get("http://127.0.0.1:8100/route/stats").json()
        finally:
            proxy.terminate()
            proxy.wait(timeout=30)
    a.out.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
