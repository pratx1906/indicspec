"""fastserve selection rule."""

from __future__ import annotations

import pytest

from indicspec.fastserve import CANDIDATES, Measurement, choose


def m(name: str, tps: dict[int, float], ok: bool = True) -> Measurement:
    return Measurement(name, supported=ok, tps=tps)


def test_picks_best_geomean_that_is_never_slower() -> None:
    ms = [
        m("plain", {1: 100, 32: 1000}),
        m("ngram8", {1: 300, 32: 800}),  # big win at 1 user, slower at 32: not eligible
        m("suffix-av", {1: 200, 32: 1500}),  # never slower
        m("suffix-av-triton", {}, ok=False),
    ]
    winner, table = choose(ms)
    assert winner == "suffix-av"
    assert table["ngram8"]["never_slower"] is False
    assert "suffix-av-triton" not in table


def test_falls_back_to_plain_and_respects_tolerance() -> None:
    ms = [m("plain", {1: 100, 8: 400}), m("ngram8", {1: 150, 8: 390})]  # -2.5% at c8
    assert choose(ms, tolerance=0.02)[0] == "plain"
    assert choose(ms, tolerance=0.03)[0] == "ngram8"


def test_needs_plain() -> None:
    with pytest.raises(ValueError):
        choose([m("ngram8", {1: 1.0})])


def test_candidates_are_lossless_methods() -> None:
    for name, c in CANDIDATES.items():
        spec = c["spec"]
        assert name == "plain" or spec["method"] in {"ngram", "suffix", "bytecomp2_suffix"}
