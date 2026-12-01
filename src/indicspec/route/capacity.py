"""Capacity curves and the capacity calculator (D-040).

A *system* is one model with one drafting setup, e.g. ``qwen3-4b|A7`` (Qwen3-4B + tuned copier).
Its capacity curve gives, per language and number of simultaneous users on one GPU, the per-user
speed (words/s each user sees; mean and 10th percentile over requests) and the GPU's total words/s.

Questions answered:
* ``speed(system, lang, users)``: expected per-user speed at a load (log-users interpolation).
* ``max_users(system, lang, target)``: most users one GPU holds while each still gets ``target``
  words/s.
* ``plan(mix, target, users)``: GPUs needed for a traffic mix with one system for everything vs
  routing each language to its best system (separate pools per system).

Curves are measured with one language at a time; a mixed GPU is approximated by adding each
language's share of the load (harmonic mix of capacities).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Point:
    users: int
    mean_wps: float  # per-user words/s, mean over requests
    p10_wps: float  # per-user words/s, 10th percentile over requests
    total_wps: float  # words/s of the whole GPU (all users)


class Curves:
    def __init__(self, rows: list[dict]) -> None:
        self.pts: dict[tuple[str, str], list[Point]] = {}
        for r in rows:
            key = (r["system"], r["lang"])
            self.pts.setdefault(key, []).append(
                Point(int(r["users"]), r["mean_wps"], r["p10_wps"], r["total_wps"])
            )
        for v in self.pts.values():
            v.sort(key=lambda p: p.users)

    @classmethod
    def load(cls, path: str | Path) -> Curves:
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    @property
    def systems(self) -> list[str]:
        return sorted({s for s, _ in self.pts})

    def langs(self, system: str) -> list[str]:
        return sorted(lang for s, lang in self.pts if s == system)

    def speed(self, system: str, lang: str, users: float, stat: str = "mean") -> float:
        """Per-user words/s at ``users``, linear in log2(users) between measured loads.

        Below the lowest measured load the lowest point is used; above the highest, the last
        segment is extended (and floored at 0), so far extrapolation should not be trusted.
        """
        pts = self.pts[(system, lang)]
        val = [p.mean_wps if stat == "mean" else p.p10_wps for p in pts]
        x = math.log2(max(users, 1))
        xs = [math.log2(p.users) for p in pts]
        if len(pts) == 1 or x <= xs[0]:
            return val[0]
        for i in range(1, len(pts)):
            if x <= xs[i]:
                f = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
                return val[i - 1] + f * (val[i] - val[i - 1])
        f = (x - xs[-2]) / (xs[-1] - xs[-2])
        return max(0.0, val[-2] + f * (val[-1] - val[-2]))

    def max_users(
        self, system: str, lang: str, target: float, stat: str = "p10"
    ) -> tuple[int, bool]:
        """(users, at_limit): most users with per-user speed >= target, within the measured range.

        Speed may not fall perfectly monotonically (noise), so the first load that misses the
        target ends the search. ``at_limit`` is True when even the highest measured load meets
        the target (the real capacity is at least that)."""
        top = self.pts[(system, lang)][-1].users
        best = 0
        for n in range(1, top + 1):
            if self.speed(system, lang, n, stat) >= target:
                best = n
            else:
                return best, False
        return best, True

    def plan(self, mix: dict[str, float], target: float, users: int, stat: str = "p10") -> dict:
        """GPUs for ``users`` simultaneous users with language shares ``mix`` at ``target`` words/s.

        For each single system: GPUs = sum over languages of share * users / capacity (a GPU's
        load split across languages). Routed: each language goes to the system with the largest
        capacity for it. Systems missing a language in ``mix`` are skipped."""
        tot = sum(mix.values())
        shares = {k: v / tot for k, v in mix.items()}
        caps: dict[str, dict[str, tuple[int, bool]]] = {}
        for s in self.systems:
            if all((s, lang) in self.pts for lang in shares):
                caps[s] = {lang: self.max_users(s, lang, target, stat) for lang in shares}

        def gpus(choice: dict[str, str]) -> float:
            g = 0.0
            for lang, sh in shares.items():
                cap = caps[choice[lang]][lang][0]
                g += math.inf if cap == 0 else sh * users / cap
            return g

        single = {s: gpus({lang: s for lang in shares}) for s in caps}
        route: dict[str, str] = {}
        for lang in shares:
            route[lang] = max(caps, key=lambda s: caps[s][lang][0])
        routed = gpus(route)
        best_single = min(single, key=lambda s: single[s]) if single else None
        return {
            "target_wps": target,
            "stat": stat,
            "users": users,
            "mix": shares,
            "capacity_per_gpu": {
                s: {lang: {"users": n, "at_limit": lim} for lang, (n, lim) in d.items()}
                for s, d in caps.items()
            },
            "gpus_single_system": single,
            "best_single_system": best_single,
            "route": route,
            "gpus_routed": routed,
            "saving_vs_best_single": (
                None
                if best_single is None or math.isinf(single[best_single])
                else 1 - routed / single[best_single]
            ),
        }
