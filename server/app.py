"""FastAPI app: a thin HTTP layer over AsyncEngine.

Endpoints
    GET  /health            liveness (503 if the engine loop has crashed)
    GET  /v1/models         the served model
    POST /v1/completions    OpenAI-style completions; stream=true streams server-sent events
    GET  /info              engine config + model revision (recorded with benchmark results)
    GET  /metrics           engine state: queue depths, KV gauges, per-step timing summary
    POST /metrics/reset     clear step stats and peaks (benchmarks call this after warmup)

Streaming format (server-sent events, the same as OpenAI's):
    data: {"id": …, "choices": [{"text": "Hel", "finish_reason": null}]}\n\n
    data: {"id": …, "choices": [{"text": "lo", "finish_reason": "length"}]}\n\n
    data: {"id": …, "choices": [], "usage": {…}}\n\n      (only if include_usage)
    data: [DONE]\n\n
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError as FastAPIValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from engine.async_engine import AsyncEngine, EngineDeadError
from engine.detokenizer import IncrementalDetokenizer
from engine.engine import RequestOutput, RequestValidationError
from engine.logging_utils import get_logger
from engine.sampler import SamplingParams
from engine.tokenizer import Tokenizer
from server.protocol import (
    CompletionChoice,
    CompletionRequest,
    CompletionResponse,
    Usage,
    new_request_id,
)

log = get_logger(__name__)


def _error(status: int, message: str, kind: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": kind}})


def create_app(
    async_engine: AsyncEngine,
    tokenizer: Tokenizer,
    model_name: str,
    info: dict | None = None,
    manage_engine: bool = True,
) -> FastAPI:
    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if manage_engine:
            async_engine.start()
        yield
        if manage_engine:
            async_engine.stop()

    app = FastAPI(title="minivllm", lifespan=lifespan)
    engine = async_engine.engine

    @app.exception_handler(FastAPIValidationError)
    async def _bad_request(_: Request, exc: FastAPIValidationError) -> JSONResponse:
        msgs = "; ".join(str(e.get("msg", e)) for e in exc.errors())
        return _error(400, msgs)

    @app.get("/health")
    async def health() -> JSONResponse:
        if not async_engine.is_alive:
            return _error(503, "engine not running", "server_error")
        return JSONResponse({"status": "ok"})

    @app.get("/v1/models")
    async def models() -> dict:
        return {
            "object": "list",
            "data": [{"id": model_name, "object": "model", "owned_by": "minivllm"}],
        }

    @app.get("/info")
    async def server_info() -> dict:
        return {"engine": type(engine).__name__, **(info or {})}

    @app.get("/metrics")
    async def metrics(steps: bool = True) -> dict:
        # /metrics?steps=false: cheap gauges only, for frequent polling during benchmarks.
        return {
            "num_waiting": engine.num_waiting(),
            "num_running": engine.num_running(),
            "kv_bytes_per_token": engine.kv_bytes_per_token,
            **engine.stats.summary(include_steps=steps),
        }

    @app.post("/metrics/reset")
    async def metrics_reset() -> dict:
        engine.stats.reset()
        return {"status": "ok"}

    @app.post("/v1/completions", response_model=None)
    async def completions(req: CompletionRequest) -> JSONResponse | StreamingResponse:
        prompt_ids = tokenizer.encode(req.prompt) if isinstance(req.prompt, str) else req.prompt
        params = SamplingParams(
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            top_k=max(req.top_k, 0),
            top_p=req.top_p,
            seed=req.seed,
            stop_token_ids=list(req.stop_token_ids),
            ignore_eos=req.ignore_eos,
        )
        rid = new_request_id()
        try:
            engine.validate(prompt_ids, params)
        except RequestValidationError as e:
            return _error(400, str(e))
        if not async_engine.is_alive:
            return _error(503, "engine not running", "server_error")

        gen = async_engine.generate(rid, prompt_ids, params)
        if req.stream:
            include_usage = bool(req.stream_options and req.stream_options.include_usage)
            return StreamingResponse(
                _stream(gen, rid, model_name, tokenizer, include_usage),
                media_type="text/event-stream",
            )

        tokens: list[int] = []
        final: RequestOutput | None = None
        try:
            async for out in gen:
                tokens.extend(out.new_token_ids)
                final = out
        except EngineDeadError as e:
            return _error(503, str(e), "server_error")
        assert final is not None
        return JSONResponse(
            CompletionResponse(
                id=rid,
                model=model_name,
                choices=[
                    CompletionChoice(
                        text=tokenizer.decode(tokens), finish_reason=final.finish_reason
                    )
                ],
                usage=_usage(final),
                server_timing=final.server_timing(),
            ).model_dump()
        )

    return app


def _usage(out: RequestOutput) -> Usage:
    return Usage(
        prompt_tokens=out.num_prompt_tokens,
        completion_tokens=out.num_output_tokens,
        total_tokens=out.num_prompt_tokens + out.num_output_tokens,
    )


async def _stream(
    gen: AsyncIterator[RequestOutput],
    rid: str,
    model_name: str,
    tokenizer: Tokenizer,
    include_usage: bool,
) -> AsyncIterator[str]:
    detok = IncrementalDetokenizer(tokenizer)
    created = int(time.time())

    def chunk(choices: list[CompletionChoice], **extra: object) -> str:
        body = CompletionResponse(
            id=rid, created=created, model=model_name, choices=choices, **extra
        ).model_dump_json(exclude_none=True)
        return f"data: {body}\n\n"

    try:
        async for out in gen:
            text = detok.add(out.new_token_ids)
            if out.finished:
                text += detok.flush()
                yield chunk([CompletionChoice(text=text, finish_reason=out.finish_reason)])
                if include_usage:
                    yield chunk([], usage=_usage(out), server_timing=out.server_timing())
            elif text:
                # Tokens that complete no character yet (partial UTF-8) produce no chunk.
                yield chunk([CompletionChoice(text=text)])
    except EngineDeadError as e:
        log.error("stream_failed", extra={"request_id": rid, "error": str(e)})
        yield f'data: {{"error": {{"message": "{e}", "type": "server_error"}}}}\n\n'
    yield "data: [DONE]\n\n"
