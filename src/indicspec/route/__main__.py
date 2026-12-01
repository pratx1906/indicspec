"""IndicRoute command line.

Capacity calculator (users per GPU at a per-user speed, for a language mix):
    python -m indicspec.route capacity --curves results/tables/d040_capacity.json \\
        --mix hi=0.6,en=0.3,te=0.1 --target 8 --users 1000

Router (OpenAI-compatible proxy in front of several servers):
    python -m indicspec.route serve --curves results/tables/d040_capacity.json \\
        --backend gemma=http://localhost:8001,google/gemma-4-E4B-it,gemma-4-e4b|A0 \\
        --backend qwen=http://localhost:8002,Qwen/Qwen3-4B,qwen3-4b|A7 --port 8000
"""

from __future__ import annotations

import argparse
import json
import math

from indicspec.route.capacity import Curves
from indicspec.route.policy import Backend, Router


def parse_backend(s: str) -> Backend:
    name, rest = s.split("=", 1)
    parts = rest.split(",")
    if len(parts) < 3:
        raise argparse.ArgumentTypeError("backend is name=url,served_model,system[,lang+lang]")
    langs = tuple(parts[3].split("+")) if len(parts) > 3 and parts[3] else ()
    return Backend(name, parts[0].rstrip("/"), parts[1], parts[2], langs)


def main() -> None:
    ap = argparse.ArgumentParser(prog="indicroute")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capacity", help="users per GPU for a language mix")
    c.add_argument("--curves", required=True)
    c.add_argument("--mix", required=True, help="lang=share,... e.g. hi=0.6,en=0.3,te=0.1")
    c.add_argument("--target", type=float, required=True, help="per-user words/s to guarantee")
    c.add_argument("--users", type=int, default=1000, help="simultaneous users to plan for")
    c.add_argument("--stat", choices=["p10", "mean"], default="p10")
    c.add_argument("--json", action="store_true")
    s = sub.add_parser("serve", help="run the routing proxy")
    s.add_argument("--curves", required=True)
    s.add_argument("--backend", action="append", type=parse_backend, required=True)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()

    curves = Curves.load(a.curves)
    if a.cmd == "capacity":
        mix = {k: float(v) for k, v in (kv.split("=") for kv in a.mix.split(","))}
        p = curves.plan(mix, a.target, a.users, a.stat)
        if a.json:
            print(json.dumps(p, indent=1))
            return
        print(f"{a.users} users, each >= {a.target} words/s ({a.stat}), mix {a.mix}")
        print("users per GPU (by language):")
        for sysk, d in p["capacity_per_gpu"].items():
            cells = "  ".join(
                f"{lang} {v['users']}{'+' if v['at_limit'] else ''}" for lang, v in d.items()
            )
            print(f"  {sysk:22} {cells}")
        for sysk, g in p["gpus_single_system"].items():
            print(f"  GPUs, all on {sysk:16} {'n/a' if math.isinf(g) else f'{g:.1f}'}")
        print(f"  GPUs, routed {p['route']}: {p['gpus_routed']:.1f}")
        if p["saving_vs_best_single"] is not None:
            print(f"  saving vs best single system: {100 * p['saving_vs_best_single']:.0f}%")
        print("  ('+' = capacity at least the highest load measured)")
    else:
        import uvicorn

        from indicspec.route.proxy import build_app

        uvicorn.run(
            build_app(Router(a.backend, curves)), host=a.host, port=a.port, log_level="warning"
        )


if __name__ == "__main__":
    main()
