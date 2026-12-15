"""Single-request generation, kept as a convenience API for scripts and tests.

It runs the SequentialEngine for one request. There is exactly one decode loop in the
codebase, so the HF parity tests that call generate() also exercise the engine the server
uses.

Prefill (the whole prompt in one forward pass) is compute-bound. Decode (one token per pass)
is memory-bound: every step reads all ~1 GB of weights to produce a single token. Batching
decode steps across requests (milestones 3 and 4) amortizes that read.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from engine.model import CausalLM
from engine.sampler import SamplingParams
from engine.sequential import SequentialEngine


@dataclass
class GenerationResult:
    prompt_token_ids: list[int]
    token_ids: list[int]
    finish_reason: str  # "stop" | "length"
    start_time: float = 0.0
    token_times: list[float] = field(default_factory=list)

    @property
    def ttft(self) -> float:
        """Time to first token, seconds."""
        return self.token_times[0] - self.start_time if self.token_times else float("nan")

    @property
    def tpot(self) -> float:
        """Mean time per output token after the first, seconds."""
        n = len(self.token_times)
        if n < 2:
            return float("nan")
        return (self.token_times[-1] - self.token_times[0]) / (n - 1)


def generate(
    model: CausalLM,
    prompt_token_ids: list[int],
    params: SamplingParams,
    eos_token_ids: list[int],
    max_model_len: int | None = None,
) -> GenerationResult:
    limit = max_model_len or model.args.max_position_embeddings
    if len(prompt_token_ids) + params.max_tokens > limit:
        # Convenience for scripts: clamp instead of rejecting. The server rejects (400).
        params = SamplingParams(**{**vars(params), "max_tokens": limit - len(prompt_token_ids)})
    engine = SequentialEngine(model, eos_token_ids, limit)
    start = time.perf_counter()
    engine.add_request("0", prompt_token_ids, params, arrival_time=start)

    tokens: list[int] = []
    times: list[float] = []
    reason = "length"
    while engine.has_unfinished():
        for out in engine.step():
            times.append(time.perf_counter())
            tokens.extend(out.new_token_ids)
            if out.finished:
                reason = out.finish_reason or reason
    return GenerationResult(list(prompt_token_ids), tokens, reason, start, times)
