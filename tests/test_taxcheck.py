"""Token-tax checker: ratio vs English on parallel text."""

from __future__ import annotations

from pathlib import Path

from indicspec.tokens.taxcheck import file_texts, tax


def test_tax_ratio_and_words(tmp_path: Path) -> None:
    (tmp_path / "en.txt").write_text("a b\nc d\n", encoding="utf-8")
    (tmp_path / "ta.txt").write_text("xx yy\nzz ww\n", encoding="utf-8")
    texts = file_texts([f"en={tmp_path / 'en.txt'}", f"ta={tmp_path / 'ta.txt'}"])
    res = tax(texts, lambda s: len(s.replace(" ", "")))  # one token per character
    assert res["en"]["ratio"] == 1.0
    assert res["ta"]["ratio"] == 2.0  # 8 characters vs 4
    assert res["ta"]["tokens_per_word"] == 2.0
    assert res["ta"]["ci_lo"] <= 2.0 <= res["ta"]["ci_hi"]
