"""Single-request generation: the simplest correct decode loop.

    prefill: run the whole prompt in ONE forward pass. This fills the KV cache for every
             prompt position and yields the logits of the last prompt token.
    decode:  repeatedly feed back the single sampled token (T = 1), attending over the
             cache, until a stop token or max_tokens.

Prefill is compute-bound (big matmuls over many tokens at once). Decode is memory-bound:
each step reads every weight (about 1 GB in bf16) to produce ONE token. That asymmetry is why
batching decode steps from many requests (milestones 3 and 4) is the main throughput lever:
the weights are read once per step no matter how many sequences share it.

This loop is also the baseline the later milestones build on.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from engine.device import synchronize
from engine.kv_cache import ContiguousKVCache
from engine.model import CausalLM
from engine.sampler import SamplingParams, make_generator, sample


@dataclass
class GenerationResult:
    prompt_token_ids: list[int]
    token_ids: list[int]
    finish_reason: str  # "stop" | "length"
    # Wall-clock timestamps (time.perf_counter) for metrics.
    start_time: float = 0.0
    token_times: list[float] = field(default_factory=list)

    @property
    def ttft(self) -> float:
        """Time to first token, seconds."""
        return self.token_times[0] - self.start_time if self.token_times else float("nan")

    @property
    def tpot(self) -> float:
        """Mean time per output token after the first, in seconds."""
        n = len(self.token_times)
        if n < 2:
            return float("nan")
        return (self.token_times[-1] - self.token_times[0]) / (n - 1)


@torch.inference_mode()
def generate(
    model: CausalLM,
    prompt_token_ids: list[int],
    params: SamplingParams,
    eos_token_ids: list[int],
    max_model_len: int | None = None,
) -> GenerationResult:
    device = model.model.embed_tokens.weight.device
    dtype = model.model.embed_tokens.weight.dtype
    n_prompt = len(prompt_token_ids)
    if n_prompt == 0:
        raise ValueError("empty prompt")
    limit = max_model_len or model.args.max_position_embeddings
    max_new = min(params.max_tokens, limit - n_prompt)
    if max_new < 1:
        raise ValueError(f"prompt of {n_prompt} tokens leaves no room under max_model_len={limit}")

    stop_ids = set(params.stop_token_ids) | (set() if params.ignore_eos else set(eos_token_ids))
    gen = make_generator(params.seed, device)
    cache = ContiguousKVCache(model.args, 1, n_prompt + max_new, device, dtype)

    start = time.perf_counter()
    # ---- prefill ----
    input_ids = torch.tensor([prompt_token_ids], device=device)
    positions = torch.arange(n_prompt, device=device)[None]
    cache.prepare(positions, kv_len=n_prompt)
    logits = model(input_ids, positions, cache, logits_indices=torch.tensor([n_prompt - 1]))

    out: list[int] = []
    times: list[float] = []
    finish = "length"
    seq_len = n_prompt
    while True:
        token = sample(logits, [params], [gen])
        # .item() copies to the CPU and waits for the GPU. It's unavoidable here: we need the
        # token on the host to check stop conditions (and later, to stream it to the client).
        tok = int(token.item())
        times.append(time.perf_counter())
        if tok in stop_ids:
            finish = "stop"
            break
        out.append(tok)
        if len(out) >= max_new:
            break
        # ---- decode step: one token, attending over the whole cache ----
        positions = torch.tensor([[seq_len]], device=device)
        cache.prepare(positions, kv_len=seq_len + 1)
        logits = model(token.view(1, 1), positions, cache, logits_indices=torch.tensor([0]))
        seq_len += 1

    synchronize(device)
    return GenerationResult(
        prompt_token_ids=list(prompt_token_ids),
        token_ids=out,
        finish_reason=finish,
        start_time=start,
        token_times=times,
    )
