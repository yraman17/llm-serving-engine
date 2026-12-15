"""Open-loop load generator for OpenAI-compatible /v1/completions servers.

Open loop means each request is sent at its scheduled arrival time *whether or not earlier
requests have finished*, like real users who don't coordinate with each other. A closed-loop
client (send the next request only after the last one completes) would hide queueing: as the
server slows down, the offered load would quietly drop with it. This mistake is called
"coordinated omission."

Consequences for the client:
  * No connection limit. If the client capped concurrency, the client's own queue would
    absorb the backlog and the server would look better than it is.
  * One asyncio task per request, sleeping until its arrival time.

Timing (time.perf_counter on the client):
  ttft       send -> first chunk carrying text
  e2e        send -> final chunk
  tpot       (e2e - ttft) / (output_tokens - 1)   mean decode time per token, per request
  itl        gaps between successive text chunks  (a chunk may carry >1 token when the
                                                   detokenizer holds back a partial char)
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from dataclasses import dataclass, field

import httpx

from benchmarks.workloads import BenchRequest


@dataclass
class RequestResult:
    index: int
    prompt_len: int
    output_len: int  # requested
    scheduled_s: float  # intended send time, relative to run start
    send_time: float = 0.0  # absolute perf_counter
    first_token_time: float | None = None
    end_time: float | None = None
    chunk_times: list[float] = field(default_factory=list)
    output_tokens: int | None = None  # as reported by the server's usage
    finish_reason: str | None = None
    ok: bool = False
    error: str | None = None
    server_timing: dict = field(default_factory=dict)

    @property
    def ttft(self) -> float | None:
        return None if self.first_token_time is None else self.first_token_time - self.send_time

    @property
    def e2e(self) -> float | None:
        return None if self.end_time is None else self.end_time - self.send_time

    @property
    def tpot(self) -> float | None:
        n = self.output_tokens
        if self.ttft is None or self.e2e is None or not n or n < 2:
            return None
        return (self.e2e - self.ttft) / (n - 1)

    @property
    def itls(self) -> list[float]:
        return [b - a for a, b in zip(self.chunk_times, self.chunk_times[1:], strict=False)]


async def _send_one(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    req: BenchRequest,
    res: RequestResult,
    extra_body: dict,
) -> None:
    body = {
        "model": model,
        "prompt": req.prompt_token_ids,
        "max_tokens": req.output_len,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        **extra_body,
    }
    res.send_time = time.perf_counter()
    try:
        async with client.stream("POST", url, json=body) as resp:
            if resp.status_code != 200:
                res.error = f"HTTP {resp.status_code}: {(await resp.aread())[:200]!r}"
                return
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                now = time.perf_counter()
                msg = json.loads(data)
                if "error" in msg:
                    res.error = str(msg["error"])
                    return
                for choice in msg.get("choices", []):
                    if choice.get("text"):
                        if res.first_token_time is None:
                            res.first_token_time = now
                        res.chunk_times.append(now)
                    if choice.get("finish_reason"):
                        res.finish_reason = choice["finish_reason"]
                if msg.get("usage"):
                    res.output_tokens = msg["usage"]["completion_tokens"]
                if msg.get("server_timing"):
                    res.server_timing = msg["server_timing"]
            res.end_time = time.perf_counter()
            res.ok = res.error is None and res.first_token_time is not None
            if res.ok and res.output_tokens is None:
                res.output_tokens = len(res.chunk_times)  # server sent no usage; best effort
    except Exception as e:  # noqa: BLE001 (record and keep the run going)
        res.error = f"{type(e).__name__}: {e}"


async def run_load(
    base_url: str,
    model: str,
    requests: list[BenchRequest],
    extra_body: dict | None = None,
    timeout_s: float = 3600.0,
) -> tuple[list[RequestResult], float, float]:
    """Send `requests` on schedule. Returns (results, run_start, run_end) in perf_counter time."""
    url = base_url.rstrip("/") + "/v1/completions"
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    results = [
        RequestResult(i, r.prompt_len, r.output_len, r.arrival_s) for i, r in enumerate(requests)
    ]
    async with httpx.AsyncClient(timeout=timeout_s, limits=limits) as client:
        start = time.perf_counter()

        async def scheduled(i: int) -> None:
            delay = start + requests[i].arrival_s - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            await _send_one(client, url, model, requests[i], results[i], extra_body or {})

        await asyncio.gather(*(scheduled(i) for i in range(len(requests))))
        end = time.perf_counter()
    return results, start, end


async def poll_metrics(base_url: str, interval_s: float, stop: asyncio.Event) -> list[dict]:
    """Sample the server's /metrics (if it has one) for time series of queue depth and KV
    usage. Other engines (llama.cpp, mlx-lm) don't expose ours, so failures are ignored."""
    samples: list[dict] = []
    async with httpx.AsyncClient(timeout=5.0) as client:
        while not stop.is_set():
            try:
                r = await client.get(base_url.rstrip("/") + "/metrics?steps=false")
                if r.status_code == 200 and r.headers.get("content-type", "").startswith(
                    "application/json"
                ):
                    m = r.json()
                    samples.append(
                        {
                            "t": time.perf_counter(),
                            "num_waiting": m.get("num_waiting"),
                            "num_running": m.get("num_running"),
                            "kv_used_bytes": m.get("kv_used_bytes"),
                            "kv_reserved_bytes": m.get("kv_reserved_bytes"),
                        }
                    )
            except (httpx.HTTPError, ValueError):
                pass
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=interval_s)
    return samples
