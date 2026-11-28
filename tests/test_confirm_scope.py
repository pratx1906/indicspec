"""H4 counts only Qwen3-4B (PREREG §3); other models are reported, not counted (D-030)."""

from indicspec.analysis.confirm import DRAVIDIAN, h4


def _tps(model, fast_langs, grid=(1, 2, 4, 8)):
    out = {}
    for lang in ("en", *DRAVIDIAN):
        for c in grid:
            base = {f"p{i}": 100.0 + i % 3 for i in range(30)}
            factor = 1.5 if lang in fast_langs else 0.6
            out[("A0", model, "vllm", lang, c)] = base
            out[("A5.k15", model, "vllm", lang, c)] = {k: v * factor for k, v in base.items()}
    return out


def test_h4_overall_uses_only_prereg_model():
    tps = {
        **_tps(
            "qwen3-4b", fast_langs={"en"}
        ),  # en never crosses, Dravidian cross at 1 -> confirmed
        **_tps("qwen3-8b", fast_langs=set()),  # every language crosses at 1 -> falsified
    }
    res = h4(tps)
    assert res["pairs"]["A5.k15@qwen3-4b"]["verdict"] == "confirmed"
    assert res["pairs"]["A5.k15@qwen3-8b"]["verdict"] == "falsified"
    assert res["pairs"]["A5.k15@qwen3-8b"]["prereg_scope"] is False
    assert res["verdict"] == "confirmed"
