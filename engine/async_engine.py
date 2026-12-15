"""Bridge between the asyncio HTTP server and the synchronous engine.

    HTTP handlers (event loop thread)            engine thread
    ─────────────────────────────────            ─────────────
    generate() ── inbox.put(("add", …)) ──────►  drain inbox → engine.add_request
                                                 engine.step()   (blocks on the GPU)
    per-request asyncio.Queue  ◄── call_soon_threadsafe(put) ── RequestOutput

Why a dedicated thread: a forward pass blocks for milliseconds to seconds. Running it on the
event loop would freeze every connection (no new requests accepted, no tokens streamed)
for that whole time. The engine thread owns the engine exclusively, so the engine needs no
locks. The only shared structures are the thread-safe inbox and the per-request queues,
which are written via the loop's thread-safe call_soon_threadsafe.

PyTorch releases the GIL inside heavy kernels and while waiting on the GPU, so the event
loop keeps serving HTTP while a step runs. Python-level dispatch still contends for the
GIL. That's one source of serving overhead the benchmarks measure (client-observed TTFT
vs. engine-measured TTFT).
"""

from __future__ import annotations

import asyncio
import queue
import threading
import time
from collections.abc import AsyncIterator

from engine.engine import Engine, RequestOutput
from engine.logging_utils import get_logger
from engine.sampler import SamplingParams

log = get_logger(__name__)


class EngineDeadError(RuntimeError):
    pass


class AsyncEngine:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self._inbox: queue.Queue[tuple] = queue.Queue()
        self._streams: dict[str, asyncio.Queue[RequestOutput | BaseException]] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stopping = threading.Event()
        self._dead: BaseException | None = None

    # ---- lifecycle ------------------------------------------------------------------------

    def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._thread = threading.Thread(target=self._run, name="engine", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stopping.set()
        self._inbox.put(("wake",))
        if self._thread is not None:
            self._thread.join(timeout=10)

    @property
    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and self._dead is None

    # ---- request API (event loop thread) --------------------------------------------------

    async def generate(
        self, request_id: str, prompt_token_ids: list[int], params: SamplingParams
    ) -> AsyncIterator[RequestOutput]:
        """Submit a request and yield its outputs as the engine produces them.

        If the consumer stops iterating early (client disconnected), the request is aborted
        so it stops consuming GPU time and KV memory."""
        if self._dead is not None:
            raise EngineDeadError("engine loop has crashed") from self._dead
        self.engine.validate(prompt_token_ids, params)  # raises before anything is queued
        if request_id in self._streams:
            raise ValueError(f"duplicate request id {request_id}")
        stream: asyncio.Queue[RequestOutput | BaseException] = asyncio.Queue()
        self._streams[request_id] = stream
        self._inbox.put(("add", request_id, prompt_token_ids, params, time.perf_counter()))
        finished = False
        try:
            while True:
                item = await stream.get()
                if isinstance(item, BaseException):
                    raise item
                finished = item.finished
                yield item
                if finished:
                    return
        finally:
            self._streams.pop(request_id, None)
            if not finished:
                self._inbox.put(("abort", request_id))

    # ---- engine thread --------------------------------------------------------------------

    def _run(self) -> None:
        try:
            while not self._stopping.is_set():
                # Block only when idle; while busy, just pick up whatever has arrived.
                self._drain(block=not self.engine.has_unfinished())
                if self._stopping.is_set() or not self.engine.has_unfinished():
                    continue
                for out in self.engine.step():
                    self._deliver(out)
        except BaseException as e:  # noqa: BLE001 (surface *any* crash to every client)
            log.exception("engine_loop_crashed")
            self._dead = e
            for rid in list(self._streams):
                self._deliver_error(rid, EngineDeadError(f"engine loop crashed: {e!r}"))

    def _drain(self, block: bool) -> None:
        try:
            item = self._inbox.get(timeout=0.1) if block else self._inbox.get_nowait()
        except queue.Empty:
            return
        while True:
            self._handle(item)
            try:
                item = self._inbox.get_nowait()
            except queue.Empty:
                return

    def _handle(self, item: tuple) -> None:
        op = item[0]
        if op == "add":
            _, rid, prompt, params, arrival = item
            try:
                self.engine.add_request(rid, prompt, params, arrival_time=arrival)
            except Exception as e:  # noqa: BLE001
                self._deliver_error(rid, e)
        elif op == "abort":
            out = self.engine.abort_request(item[1])
            if out is not None:
                log.info("request_aborted", extra={"request_id": item[1]})

    def _deliver(self, out: RequestOutput) -> None:
        assert self._loop is not None
        stream = self._streams.get(out.request_id)
        if stream is not None:
            self._loop.call_soon_threadsafe(stream.put_nowait, out)

    def _deliver_error(self, rid: str, err: BaseException) -> None:
        assert self._loop is not None
        stream = self._streams.get(rid)
        if stream is not None:
            self._loop.call_soon_threadsafe(stream.put_nowait, err)
