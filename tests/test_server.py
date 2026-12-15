"""HTTP layer: OpenAI-style responses, SSE streaming, error handling."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from engine.async_engine import AsyncEngine
from engine.sequential import SequentialEngine
from engine.tokenizer import Tokenizer
from engine.weights import download
from server.app import create_app
from tests.conftest import MODEL_NAME
from tests.helpers import TINY_EOS, prompt, tiny_model


@pytest.fixture(scope="module")
def tok() -> Tokenizer:
    return Tokenizer(download(MODEL_NAME, tokenizer_only=True))


@pytest.fixture()
def client(tok: Tokenizer):  # type: ignore[no-untyped-def]
    engine = SequentialEngine(tiny_model(), TINY_EOS, 256)
    app = create_app(AsyncEngine(engine), tok, "tiny", info={"test": True})
    with TestClient(app) as c:  # runs lifespan: starts/stops the engine thread
        yield c


def _sse(resp) -> list[dict | str]:  # type: ignore[no-untyped-def]
    events: list[dict | str] = []
    for line in resp.iter_lines():
        if line.startswith("data: "):
            data = line[6:]
            events.append(data if data == "[DONE]" else json.loads(data))
    return events


def test_health_models_info(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/v1/models").json()["data"][0]["id"] == "tiny"
    assert client.get("/info").json()["engine"] == "SequentialEngine"


def test_completion_non_streaming(client: TestClient) -> None:
    body = {"prompt": prompt(7), "max_tokens": 5, "temperature": 0, "ignore_eos": True}
    r = client.post("/v1/completions", json=body)
    assert r.status_code == 200
    j = r.json()
    assert j["object"] == "text_completion" and j["model"] == "tiny"
    assert j["choices"][0]["finish_reason"] == "length"
    assert j["usage"] == {"prompt_tokens": 7, "completion_tokens": 5, "total_tokens": 12}
    assert set(j["server_timing"]) == {"queue", "ttft", "e2e"}


def test_streaming_matches_non_streaming(client: TestClient) -> None:
    body = {"prompt": prompt(6), "max_tokens": 12, "temperature": 0, "ignore_eos": True}
    full = client.post("/v1/completions", json=body).json()["choices"][0]["text"]
    stream_body = {**body, "stream": True, "stream_options": {"include_usage": True}}
    with client.stream("POST", "/v1/completions", json=stream_body) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        events = _sse(r)
    assert events[-1] == "[DONE]"
    usage_evt = events[-2]
    assert isinstance(usage_evt, dict) and usage_evt["choices"] == []
    assert usage_evt["usage"]["completion_tokens"] == 12
    chunks = [e for e in events[:-2] if isinstance(e, dict)]
    assert chunks[-1]["choices"][0]["finish_reason"] == "length"
    assert "".join(c["choices"][0]["text"] for c in chunks) == full


def test_text_prompt_is_tokenized(client: TestClient, tok: Tokenizer) -> None:
    r = client.post("/v1/completions", json={"prompt": "Hello there", "max_tokens": 2})
    assert r.status_code == 200
    assert r.json()["usage"]["prompt_tokens"] == len(tok.encode("Hello there"))


@pytest.mark.parametrize(
    "body",
    [
        {"prompt": prompt(10), "max_tokens": 1000},  # exceeds max_model_len=256
        {"prompt": "hi", "n": 2},
        {"prompt": "hi", "stop": ["\n"]},
        {"prompt": ""},
        {"prompt": "hi", "temperature": -1},
        {"max_tokens": 3},  # no prompt
    ],
)
def test_bad_requests_get_400(client: TestClient, body: dict) -> None:
    r = client.post("/v1/completions", json=body)
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_request_error"


def test_metrics_and_reset(client: TestClient) -> None:
    client.post("/v1/completions", json={"prompt": prompt(4), "max_tokens": 3, "ignore_eos": True})
    m = client.get("/metrics").json()
    assert m["steps"]["prefill"]["count"] == 1 and m["steps"]["decode"]["count"] == 2
    assert m["num_finished"] == 1
    client.post("/metrics/reset")
    assert client.get("/metrics").json()["steps"] == {}


def test_metrics_gauges_only(client: TestClient) -> None:
    client.post("/v1/completions", json={"prompt": prompt(4), "max_tokens": 2, "ignore_eos": True})
    m = client.get("/metrics?steps=false").json()
    assert "steps" not in m and m["num_finished"] == 1
