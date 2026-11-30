"""Drafter governor bandit: explores both modes per bucket, then keeps the faster one."""

from __future__ import annotations

from indicspec.drafters.governor import DrafterBandit, bucket


def test_bucket_bounds() -> None:
    assert bucket(1) == 0 and bucket(3) == 1 and bucket(8) == 3 and bucket(40) == 5


def test_bandit_learns_per_bucket() -> None:
    g = DrafterBandit(min_samples=5, explore=0.0)
    # at 1 user the head helps (more tokens per ms); at 32 users it hurts
    for n, on_rate, off_rate in ((1, 0.30, 0.20), (32, 3.0, 4.0)):
        for _ in range(40):
            m = g.choose(n)
            g.update(n, m, tokens=(on_rate if m == "on" else off_rate) * 10.0, dt_ms=10.0)
    assert g.choose(1) == "on"
    assert g.choose(32) == "off"
    assert g.count[(bucket(1), "off")] >= 5 and g.count[(bucket(32), "on")] >= 5
