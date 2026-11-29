"""D-035: leakage guard for drafter-training prompts and the hybrid drafter's choice rule."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from indicspec.drafters.train_data import BenchGuard


def test_guard_flags_shared_content_not_templates(tmp_path: Path) -> None:
    passage = "இது ஒரு சோதனை பத்தி, இதில் அறுபது எழுத்துகளுக்கு மேல் உள்ளது என்பதை உறுதி செய்கிறோம்."
    row = {
        "messages": [{"role": "user", "content": f"Summarise the following passage.\n\n{passage}"}]
    }
    (tmp_path / "summarisation.jsonl").write_text(
        json.dumps(row, ensure_ascii=False) + "\n", "utf-8"
    )
    g = BenchGuard(tmp_path)
    assert g.rows == 1
    assert g.leaks("prefix text  " + passage + " suffix")  # whitespace-normalised containment
    assert not g.leaks("A completely different passage that shares nothing with the bench row.")


def test_choose_prefers_longer_expected_acceptance() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("vllm")
    from indicspec.drafters.vllm_hybrid import choose, expected_accepted

    conf = torch.tensor([[0.9, 0.9, 0.0], [0.5, 0.0, 0.0]])
    assert torch.allclose(expected_accepted(conf), torch.tensor([0.9 + 0.81, 0.5]))
    s = torch.tensor([[0.9, 0.9, 0.9], [0.9, 0.9, 0.9], [0.2, 0.0, 0.0]])
    h = torch.tensor([[0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.9, 0.0, 0.0]])
    valid = torch.tensor([3, 0, 1])
    assert choose(s, valid, h, 0.0).tolist() == [True, False, False]
