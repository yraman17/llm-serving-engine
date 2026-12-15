"""Baseline: serve one request at a time, first come first served.

    waiting: [r3, r4, r5]        running: r2 (prefill done, decoding token 17 of 200)

Each step() either prefills the next waiting request (if nothing is running) or runs one
decode step for the running request. A request that arrives while another is generating
waits for *all* of that request's tokens. This is head-of-line blocking, and why the
baseline's time-to-first-token explodes as load rises.

KV memory: the running request gets a contiguous cache sized for prompt + max_tokens,
allocated at admission and freed at completion, so "reserved" is the worst case the request
*could* need while "used" is what it has actually filled. The gap is the waste that paging
(milestone 4) eliminates.
"""

from __future__ import annotations

import time
from collections import deque

import torch

from engine.engine import Engine, RequestOutput
from engine.kv_cache import ContiguousKVCache
from engine.sampler import sample
from engine.sequence import Sequence, SequenceStatus, check_stop
from engine.stats import StepStats


class SequentialEngine(Engine):
    def __init__(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
        super().__init__(*args, **kwargs)
        self._waiting: deque[Sequence] = deque()
        self._running: Sequence | None = None
        self._cache: ContiguousKVCache | None = None

    def _enqueue(self, seq: Sequence) -> None:
        self._waiting.append(seq)

    def has_unfinished(self) -> bool:
        return self._running is not None or bool(self._waiting)

    def num_waiting(self) -> int:
        return len(self._waiting)

    def num_running(self) -> int:
        return 0 if self._running is None else 1

    def abort_request(self, request_id: str) -> RequestOutput | None:
        if self._running is not None and self._running.request_id == request_id:
            seq = self._running
            self._finish(seq, "abort")
            return self.make_output(seq, [])
        for seq in self._waiting:
            if seq.request_id == request_id:
                self._waiting.remove(seq)
                seq.finish_time = time.perf_counter()
                seq.status, seq.finish_reason = SequenceStatus.FINISHED, "abort"
                self.stats.num_aborted += 1
                return self.make_output(seq, [])
        return None

    @torch.inference_mode()
    def step(self) -> list[RequestOutput]:
        t0 = time.perf_counter()
        if self._running is None:
            if not self._waiting:
                return []
            seq = self._admit(self._waiting.popleft(), t0)
            kind = "prefill"
            start = 0
            token_ids = seq.prompt_token_ids
        else:
            seq = self._running
            kind = "decode"
            start = seq.num_tokens - 1  # position of the last token, not yet in the cache
            token_ids = [seq.last_token_id]
        assert self._cache is not None

        n = len(token_ids)
        input_ids = torch.tensor([token_ids], device=self.device)
        positions = torch.arange(start, start + n, device=self.device)[None]
        self._cache.prepare(positions, kv_len=start + n)
        last = torch.tensor([n - 1], device=self.device)
        t1 = time.perf_counter()

        logits = self.model(input_ids, positions, self._cache, logits_indices=last)
        token_id = int(sample(logits, [seq.params], [seq.generator]).item())  # GPU sync
        t2 = time.perf_counter()

        new_tokens = self._append(seq, token_id, t2)
        out = self.make_output(seq, new_tokens)
        self._update_kv_gauges()
        t3 = time.perf_counter()

        self.stats.record_step(StepStats(kind, 1, n, t1 - t0, t2 - t1, t3 - t2))
        return [out]

    # ---- internals ------------------------------------------------------------------------

    def _admit(self, seq: Sequence, now: float) -> Sequence:
        seq.status = SequenceStatus.RUNNING
        seq.first_scheduled_time = now
        # Worst case this request can occupy. The last sampled token is never fed back, so
        # prompt + max_tokens - 1 slots would do; +0 keeps the arithmetic obvious.
        slots = seq.num_prompt_tokens + seq.params.max_tokens
        self._cache = ContiguousKVCache(self.model.args, 1, slots, self.device, self.dtype)
        self._running = seq
        self.stats.note_running(1)
        return seq

    def _append(self, seq: Sequence, token_id: int, now: float) -> list[int]:
        if seq.first_token_time is None:
            seq.first_token_time = now
        reason = check_stop(seq, token_id, self.eos_token_ids, self.max_model_len)
        new_tokens: list[int] = []
        if reason != "stop":
            seq.output_token_ids.append(token_id)
            new_tokens = [token_id]
        if reason is not None:
            self._finish(seq, reason, now)
        return new_tokens

    def _finish(self, seq: Sequence, reason: str, now: float | None = None) -> None:
        seq.status, seq.finish_reason = SequenceStatus.FINISHED, reason
        seq.finish_time = time.perf_counter() if now is None else now
        if reason == "abort":
            self.stats.num_aborted += 1
        else:
            self.stats.num_finished += 1
        self._running = None
        self._cache = None  # drop the tensors; the allocator reclaims the memory
        self._update_kv_gauges()

    def _update_kv_gauges(self) -> None:
        if self._running is None or self._cache is None:
            self.stats.set_kv(0, 0)
            return
        # Slots holding real K/V right now: every token except the newest sampled one.
        used = (self._running.num_tokens - 1) * self.kv_bytes_per_token
        self.stats.set_kv(used, self._cache.nbytes)
