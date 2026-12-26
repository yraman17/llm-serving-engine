"""The engine interface every batching strategy implements.

A serving engine is driven by a loop that calls step() repeatedly:

    engine.add_request(...)          # any time, from the serving layer
    while engine.has_unfinished():
        for out in engine.step():    # one model forward pass per step
            deliver(out)             # stream new tokens to the client

Each step() makes one scheduling decision (which sequences run, prefill or decode), runs one
forward pass, samples, and returns a RequestOutput for every sequence that produced a token.
Sequential (M2), static batching (M3) and continuous batching (M4) differ *only* in that
scheduling decision, so the server, the async wrapper and the benchmarks are shared.
"""

from __future__ import annotations

import abc
import time
from dataclasses import dataclass

import torch

from engine.model import CausalLM
from engine.sampler import SamplingParams, make_generator
from engine.sequence import Sequence, SequenceStatus, check_stop
from engine.stats import StatsCollector


@dataclass
class RequestOutput:
    request_id: str
    new_token_ids: list[int]
    finished: bool
    finish_reason: str | None
    num_prompt_tokens: int
    num_output_tokens: int
    # Server-side timestamps (perf_counter), filled when finished.
    arrival_time: float | None = None
    first_scheduled_time: float | None = None
    first_token_time: float | None = None
    finish_time: float | None = None

    def server_timing(self) -> dict[str, float]:
        """Durations in seconds, measured inside the engine (no HTTP)."""
        if self.arrival_time is None or self.finish_time is None:
            return {}
        t: dict[str, float] = {"e2e": self.finish_time - self.arrival_time}
        if self.first_scheduled_time is not None:
            t["queue"] = self.first_scheduled_time - self.arrival_time
        if self.first_token_time is not None:
            t["ttft"] = self.first_token_time - self.arrival_time
        return t


class RequestValidationError(ValueError):
    pass


class Engine(abc.ABC):
    def __init__(self, model: CausalLM, eos_token_ids: list[int], max_model_len: int) -> None:
        self.model = model
        self.eos_token_ids = set(eos_token_ids)
        self.max_model_len = max_model_len
        weight = model.model.embed_tokens.weight
        self.device: torch.device = weight.device
        self.dtype: torch.dtype = weight.dtype
        self.kv_bytes_per_token = model.args.kv_bytes_per_token(self.dtype)
        self.stats = StatsCollector()

    # ---- request intake -------------------------------------------------------------------

    def validate(self, prompt_token_ids: list[int], params: SamplingParams) -> None:
        """Reject requests that can never be served. Pure function, so it's safe to call
        from any thread, letting the HTTP layer return a 400 before queueing anything."""
        n = len(prompt_token_ids)
        if n == 0:
            raise RequestValidationError("prompt is empty")
        vocab = self.model.args.vocab_size
        if any(not 0 <= t < vocab for t in prompt_token_ids):
            raise RequestValidationError(f"prompt contains token ids outside [0, {vocab})")
        if n + params.max_tokens > self.max_model_len:
            raise RequestValidationError(
                f"prompt ({n} tokens) + max_tokens ({params.max_tokens}) exceeds "
                f"max_model_len ({self.max_model_len})"
            )

    def add_request(
        self,
        request_id: str,
        prompt_token_ids: list[int],
        params: SamplingParams,
        arrival_time: float | None = None,
    ) -> None:
        self.validate(prompt_token_ids, params)
        seq = Sequence(
            request_id=request_id,
            prompt_token_ids=list(prompt_token_ids),
            params=params,
            arrival_time=time.perf_counter() if arrival_time is None else arrival_time,
            generator=make_generator(params.seed, self.device),
        )
        self._enqueue(seq)

    # ---- implemented by each strategy -----------------------------------------------------

    @abc.abstractmethod
    def _enqueue(self, seq: Sequence) -> None: ...

    @abc.abstractmethod
    def abort_request(self, request_id: str) -> RequestOutput | None:
        """Stop a request (e.g. the client disconnected) and free its memory. Returns its
        final output if it existed."""

    @abc.abstractmethod
    def step(self) -> list[RequestOutput]: ...

    @abc.abstractmethod
    def has_unfinished(self) -> bool: ...

    @abc.abstractmethod
    def num_waiting(self) -> int: ...

    @abc.abstractmethod
    def num_running(self) -> int: ...

    # ---- helpers --------------------------------------------------------------------------

    def _append_token(self, seq: Sequence, token_id: int, now: float) -> list[int]:
        """Record a freshly sampled token. Returns the tokens to stream (empty for a stop
        token, which carries no text). Marks the sequence finished if it should stop; the
        caller frees its memory."""
        if seq.first_token_time is None:
            seq.first_token_time = now
        reason = check_stop(seq, token_id, self.eos_token_ids, self.max_model_len)
        new_tokens: list[int] = []
        if reason != "stop":
            seq.output_token_ids.append(token_id)
            new_tokens = [token_id]
        if reason is not None:
            self._mark_finished(seq, reason, now)
        return new_tokens

    def _mark_finished(self, seq: Sequence, reason: str, now: float | None = None) -> None:
        seq.status, seq.finish_reason = SequenceStatus.FINISHED, reason
        seq.finish_time = time.perf_counter() if now is None else now
        if reason == "abort":
            self.stats.num_aborted += 1
        else:
            self.stats.num_finished += 1

    @staticmethod
    def make_output(seq: Sequence, new_token_ids: list[int]) -> RequestOutput:
        done = seq.is_finished
        return RequestOutput(
            request_id=seq.request_id,
            new_token_ids=new_token_ids,
            finished=done,
            finish_reason=seq.finish_reason,
            num_prompt_tokens=seq.num_prompt_tokens,
            num_output_tokens=seq.num_output_tokens,
            arrival_time=seq.arrival_time if done else None,
            first_scheduled_time=seq.first_scheduled_time if done else None,
            first_token_time=seq.first_token_time if done else None,
            finish_time=seq.finish_time if done else None,
        )
