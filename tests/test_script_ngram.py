"""D-032 script-aware copy drafter: script flags, context script, calibration counting."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from indicspec.drafters.calibrate import bucket, count, table
from indicspec.tokens.script import (
    DEVANAGARI,
    DRAVIDIAN,
    OTHER,
    bytes_flag,
    context_script,
    text_flag,
)


def test_bytes_flag_scripts_and_fragments() -> None:
    assert bytes_flag("தமிழ்".encode()) == DRAVIDIAN
    assert bytes_flag("తెలుగు".encode()) == DRAVIDIAN
    assert bytes_flag("ಕನ್ನಡ".encode()) == DRAVIDIAN
    assert bytes_flag("മലയാളം".encode()) == DRAVIDIAN
    assert bytes_flag("हिन्दी".encode()) == DEVANAGARI
    assert bytes_flag(b"hello") == OTHER
    assert bytes_flag("த".encode()[:2]) == DRAVIDIAN  # lead pair of a split character
    assert bytes_flag("த".encode()[2:]) == OTHER  # continuation byte only: no flag
    assert bytes_flag("বাংলা".encode()) == OTHER  # Bengali is neither group


def test_text_flag() -> None:
    assert text_flag("▁தமிழ்") == DRAVIDIAN
    assert text_flag("नमस्ते") == DEVANAGARI
    assert text_flag("▁the") == OTHER


def test_context_script_majority_and_window() -> None:
    flags = [OTHER, DEVANAGARI, DRAVIDIAN]
    assert context_script([0, 0, 0], flags) == OTHER
    assert context_script([2, 2, 1], flags) == DRAVIDIAN
    assert context_script([1, 1, 2], flags) == DEVANAGARI
    assert context_script([1, 2], flags) == DRAVIDIAN  # tie -> Dravidian
    assert context_script([2] * 3 + [0] * 8, flags) == OTHER  # only the last 8 tokens count


def test_bucket_boundaries() -> None:
    assert [bucket(n) for n in (2, 3, 4, 5, 6, 8, 9, 16)] == [0, 1, 2, 2, 3, 3, 4, 4]


def test_count_matches_hand_replay() -> None:
    # prompt "1 2 3 4 5 1 2", output "3 4 9 ...": the 2-token suffix "1 2" matches, the draft is
    # "3 4 5 1 2": slots 0-1 accepted, slot 2 rejected (target says 9).
    req = SimpleNamespace(prompt=[1, 2, 3, 4, 5, 1], output=[2, 3, 4, 9])
    flags = [OTHER] * 16
    stats, info = count([req], flags, k=5, min_n=2, max_n=4)
    g, b = OTHER, bucket(2)
    np.testing.assert_array_equal(stats[g, b, :3, 1], [1, 1, 1])  # observed slots 0, 1, 2
    np.testing.assert_array_equal(stats[g, b, :3, 0], [1, 1, 0])  # accepted 0, 1; rejected 2
    assert stats[g, b, 3:, 1].sum() == 0  # slots after the first rejection are not observed
    assert info["steps_other"] >= 1
    conf, pooled = table(stats)
    assert conf.shape == stats.shape[:3] and pooled.shape == stats.shape[1:3]
    assert 0 < conf[g, b, 0] < 1 and conf[g, b, 2] < conf[g, b, 0]
