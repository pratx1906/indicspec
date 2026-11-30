"""Drafter governor (D-039): per batch-size bucket, pick the drafting mode with the highest
measured tokens per millisecond, by a small epsilon-greedy bandit.

The D-035 hybrid lost to the plain copier under load because running both drafters cost more than a
fixed cost model predicted (extra verification, KV writes; C89, D-039 diagnosis). Instead of
predicting the cost, the governor measures it: each step it records which mode ran ("off" = copier
only, "on" = copier + trained head for the requests the copier cannot serve), how many tokens the
step produced and how long it took, and keeps an exponential moving average of tokens/ms per
(batch-size bucket, mode). It explores each mode a minimum number of times per bucket, then
exploits the better one, still exploring a small fraction of steps to follow changes in load mix
and thermal state.

Pure Python on purpose (no torch), so it is unit-tested in CI; the vLLM plug-in calls it.
"""

from __future__ import annotations

import random

BUCKETS = (1, 2, 4, 8, 16, 32, 64)
MODES = ("off", "on")


def bucket(n: int) -> int:
    """Index of the largest bucket bound not above n (n >= 1)."""
    i = 0
    for j, b in enumerate(BUCKETS):
        if n >= b:
            i = j
    return i


class DrafterBandit:
    def __init__(
        self, min_samples: int = 20, explore: float = 0.05, ema: float = 0.1, seed: int = 0
    ) -> None:
        self.min_samples = min_samples
        self.explore = explore
        self.ema = ema
        self.rng = random.Random(seed)
        self.rate = {(b, m): 0.0 for b in range(len(BUCKETS)) for m in MODES}
        self.count = {(b, m): 0 for b in range(len(BUCKETS)) for m in MODES}

    def choose(self, n: int) -> str:
        b = bucket(n)
        for m in MODES:  # make sure both modes are measured in this bucket
            if self.count[(b, m)] < self.min_samples:
                return m
        if self.rng.random() < self.explore:
            return self.rng.choice(MODES)
        return max(MODES, key=lambda m: self.rate[(b, m)])

    def update(self, n: int, mode: str, tokens: float, dt_ms: float) -> None:
        if dt_ms <= 0:
            return
        key = (bucket(n), mode)
        r = tokens / dt_ms
        self.rate[key] = (
            r if self.count[key] == 0 else self.rate[key] + self.ema * (r - self.rate[key])
        )
        self.count[key] += 1

    def summary(self) -> dict[str, tuple[float, int]]:
        return {
            f"{BUCKETS[b]}+/{m}": (round(self.rate[(b, m)], 3), self.count[(b, m)])
            for (b, m) in self.rate
            if self.count[(b, m)]
        }
