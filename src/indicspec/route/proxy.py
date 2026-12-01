"""IndicRoute proxy (D-040): an OpenAI-compatible front door that routes each request by language
and load to one of several inference servers (vLLM, SGLang, anything OpenAI-compatible).

Needs ``starlette`` and ``uvicorn`` (present in the vLLM venv; ``pip install starlette uvicorn``).
Streaming responses are passed through. The response carries ``x-indicroute-backend`` and
``x-indicroute-lang`` headers; ``GET /route/stats`` shows in-flight and served counts.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from indicspec.route.policy import Router
from indicspec.route.script import detect_lang, request_text


def build_app(router: Router, timeout_s: float = 600.0) -> Any:
    from starlette.applications import Starlette
    from starlette.background import BackgroundTask
    from starlette.requests import Request
    from starlette.responses import JSONResponse, StreamingResponse
    from starlette.routing import Route

    client = httpx.AsyncClient(timeout=timeout_s, limits=httpx.Limits(max_connections=512))

    async def forward(request: Request) -> Any:
        body = await request.json()
        lang = detect_lang(request_text(body))
        name = router.choose(lang)
        b = router.backends[name]
        body["model"] = b.served_model
        try:
            req = client.build_request(
                "POST",
                f"{b.url}{request.url.path}",
                content=json.dumps(body).encode("utf-8"),
                headers={"content-type": "application/json"},
            )
            resp = await client.send(req, stream=True)
        except Exception:
            router.done(name)
            raise

        async def close() -> None:
            await resp.aclose()
            router.done(name)

        headers = {
            "x-indicroute-backend": name,
            "x-indicroute-lang": lang,
            "content-type": resp.headers.get("content-type", "application/json"),
        }
        return StreamingResponse(
            resp.aiter_raw(),
            status_code=resp.status_code,
            headers=headers,
            background=BackgroundTask(close),
        )

    async def stats(_: Request) -> Any:
        return JSONResponse(router.stats())

    async def models(_: Request) -> Any:
        return JSONResponse({"object": "list", "data": [{"id": "indicroute", "object": "model"}]})

    @contextlib.asynccontextmanager
    async def lifespan(_: Any) -> AsyncIterator[None]:
        yield
        await client.aclose()

    return Starlette(
        routes=[
            Route("/v1/chat/completions", forward, methods=["POST"]),
            Route("/v1/completions", forward, methods=["POST"]),
            Route("/v1/models", models, methods=["GET"]),
            Route("/route/stats", stats, methods=["GET"]),
        ],
        lifespan=lifespan,
    )
