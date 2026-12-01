"""IndicRoute routing rule (D-040): send each request to the backend that, by its measured capacity
curve, gives this request's language the highest per-user speed at the backend's load once the
request joins.

Why per request and outside the engine: D-039 showed that switching drafters inside one engine
costs speed under load even when the extra drafter is idle (C102). Separate backends, each running
one fixed setup, avoid that cost; the router does the load- and language-aware choice.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

from indicspec.route.capacity import Curves


@dataclass
class Backend:
    name: str
    url: str  # OpenAI-compatible base URL, e.g. http://localhost:8001
    served_model: str  # the "model" field the backend expects
    system: str  # key into the capacity curves, e.g. "gemma-4-e4b|A0"
    langs: tuple[str, ...] = ()  # languages it may serve; empty = all


class Router:
    def __init__(self, backends: list[Backend], curves: Curves, default: str | None = None) -> None:
        if not backends:
            raise ValueError("no backends")
        self.backends = {b.name: b for b in backends}
        self.curves = curves
        self.default = default or backends[0].name
        self.inflight = dict.fromkeys(self.backends, 0)
        self.served: dict[str, dict[str, int]] = {n: {} for n in self.backends}
        self._lock = threading.Lock()

    def _predict(self, b: Backend, lang: str, users: int) -> float | None:
        if b.langs and lang not in b.langs:
            return None
        key_lang = lang if (b.system, lang) in self.curves.pts else "en"
        if (b.system, key_lang) not in self.curves.pts:
            return None
        return self.curves.speed(b.system, key_lang, users)

    def choose(self, lang: str) -> str:
        """Pick a backend for a request in ``lang`` and count it as in flight (call ``done``)."""
        with self._lock:
            best, best_v = self.default, -1.0
            for n, b in self.backends.items():
                v = self._predict(b, lang, self.inflight[n] + 1)
                if v is not None and v > best_v:
                    best, best_v = n, v
            self.inflight[best] += 1
            self.served[best][lang] = self.served[best].get(lang, 0) + 1
            return best

    def done(self, name: str) -> None:
        with self._lock:
            self.inflight[name] = max(0, self.inflight[name] - 1)

    def stats(self) -> dict:
        with self._lock:
            return {
                "inflight": dict(self.inflight),
                "served": {k: dict(v) for k, v in self.served.items()},
            }
