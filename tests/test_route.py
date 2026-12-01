"""IndicRoute (D-040): script detection, capacity curves, calculator, routing rule."""

from __future__ import annotations

import math

from indicspec.route.capacity import Curves
from indicspec.route.policy import Backend, Router
from indicspec.route.script import detect_lang, request_text


def test_detect_lang() -> None:
    assert detect_lang("What is the capital of France?") == "en"
    assert detect_lang("भारत की राजधानी क्या है?") == "hi"
    assert detect_lang("தமிழ்நாட்டின் தலைநகரம் எது?") == "ta"
    assert detect_lang("తెలుగు భాష") == "te"
    assert detect_lang("ಕನ್ನಡ ಭಾಷೆ") == "kn"
    assert detect_lang("മലയാളം") == "ml"
    # mostly English with a single Indian word stays English
    assert detect_lang("Please translate this long English sentence into Tamil: வணக்கம்") == "en"
    assert detect_lang("12345 !!") == "en"


def test_request_text() -> None:
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}
    assert request_text(body) == "hi"
    assert request_text({"prompt": "abc"}) == "abc"
    assert request_text({"prompt": [1, 2, 3]}) == ""


def rows() -> list[dict]:
    # fast-at-low-load system "spec" vs. high-capacity system "tok" (shape of C99)
    out = []
    for users, spec, tok in [(1, 40, 30), (8, 25, 24), (32, 6, 15)]:
        for lang in ("te", "en"):
            en = lang == "en"
            out.append(
                {
                    "system": "spec",
                    "lang": lang,
                    "users": users,
                    "mean_wps": spec * (1.5 if en else 1),
                    "p10_wps": spec * (1.5 if en else 1) * 0.8,
                    "total_wps": spec * users,
                }
            )
            out.append(
                {
                    "system": "tok",
                    "lang": lang,
                    "users": users,
                    "mean_wps": tok,
                    "p10_wps": tok * 0.8,
                    "total_wps": tok * users,
                }
            )
    return out


def test_speed_interpolates_in_log_users() -> None:
    c = Curves(rows())
    assert c.speed("spec", "te", 1) == 40
    assert math.isclose(c.speed("spec", "te", 8), 25)
    mid = c.speed("spec", "te", 16)  # halfway between 8 and 32 in log2
    assert math.isclose(mid, 15.5)
    assert c.speed("spec", "te", 0.5) == 40


def test_max_users_and_plan() -> None:
    c = Curves(rows())
    n_spec, lim_spec = c.max_users("spec", "te", 10, stat="mean")
    n_tok, lim_tok = c.max_users("tok", "te", 10, stat="mean")
    assert not lim_spec and n_spec < 32
    assert lim_tok and n_tok == 32  # still above target at the highest load measured
    p = c.plan({"te": 1.0, "en": 1.0}, target=10, users=320, stat="mean")
    assert p["route"]["te"] == "tok"
    assert p["gpus_routed"] <= min(p["gpus_single_system"].values()) + 1e-9


def test_router_switches_with_load() -> None:
    c = Curves(rows())
    r = Router([Backend("a", "http://a", "m", "spec"), Backend("b", "http://b", "m", "tok")], c)
    first = r.choose("te")
    assert first == "a"  # one user: the speculative system is faster
    for _ in range(20):
        r.choose("te")
    # after many requests both backends are busy; requests are spread, none starve
    s = r.stats()
    assert s["inflight"]["a"] > 0 and s["inflight"]["b"] > 0
    r.done("a")
    assert r.stats()["inflight"]["a"] == s["inflight"]["a"] - 1


def test_router_respects_language_limits() -> None:
    c = Curves(rows())
    r = Router(
        [Backend("a", "http://a", "m", "spec", ("en",)), Backend("b", "http://b", "m", "tok")], c
    )
    assert r.choose("te") == "b"
