"""EAGLE-3 draft-vocabulary checker: coverage and oracle ceiling on toy sequences."""

from __future__ import annotations

from indicspec.tokens.speccheck import check


def test_check_coverage_and_ceiling() -> None:
    seqs = [[1, 2, 3, 4], [1, 5, 1, 2]]
    r = check(seqs, draft_ids={1, 2, 3, 4}, starts={1, 5}, k=3)
    assert r["token_coverage"] == 7 / 8
    assert r["char_start_coverage"] == 3 / 4  # starts present: 1, 1, 5, 1
    assert r["full_vocab_ceiling"] > r["ceiling"] >= 1.0
