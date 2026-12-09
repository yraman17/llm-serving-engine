"""Batched token sampling: greedy, temperature, top-k, top-p, with per-request seeds.

Pipeline for each row (one request) of the [B, V] logits:

    temperature  -> logits / T          (T = 0 means greedy: argmax, skip the rest)
    top-k        -> keep the k highest logits
    top-p        -> keep the smallest set of tokens whose probability mass >= p
                    (computed on the distribution *after* top-k, i.e. renormalized)
    sample       -> exponential race (below)

Sampling with the exponential race (a.k.a. Gumbel-max in another form):
    token = argmax_i  p_i / E_i,   E_i ~ Exponential(1) i.i.d.
This picks token i with probability exactly p_i. We use it instead of torch.multinomial
because it lets each row draw its noise from *its own* torch.Generator. A request's output
then depends only on its own seed, not on which other requests happen to share its batch,
which is what makes seeded outputs reproducible under continuous batching.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class SamplingParams:
    max_tokens: int = 128
    temperature: float = 1.0  # 0.0 -> greedy
    top_k: int = 0  # 0 -> disabled
    top_p: float = 1.0  # 1.0 -> disabled
    seed: int | None = None
    stop_token_ids: list[int] = field(default_factory=list)
    # Benchmarks need exact output lengths from the trace, so they ignore EOS.
    ignore_eos: bool = False

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")

    @property
    def greedy(self) -> bool:
        return self.temperature == 0.0 or self.top_k == 1


def make_generator(seed: int | None, device: torch.device) -> torch.Generator | None:
    if seed is None:
        return None
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return g


@torch.inference_mode()
def sample(
    logits: torch.Tensor,
    params: list[SamplingParams],
    generators: list[torch.Generator | None],
) -> torch.Tensor:
    """logits: [B, V] float32. Returns sampled token ids, [B] int64 (on logits.device)."""
    b, _ = logits.shape
    assert len(params) == b == len(generators)
    greedy_tokens = logits.argmax(dim=-1)
    if all(p.greedy for p in params):
        return greedy_tokens

    device = logits.device
    temps = torch.tensor([p.temperature if not p.greedy else 1.0 for p in params], device=device)
    logits = logits / temps[:, None]

    if any(p.top_k > 0 for p in params) or any(p.top_p < 1.0 for p in params):
        logits = _apply_top_k_top_p(logits, params)

    probs = torch.softmax(logits, dim=-1)
    noise = torch.empty_like(probs)
    for i, g in enumerate(generators):
        noise[i].exponential_(generator=g)
    sampled = (probs / noise).argmax(dim=-1)

    is_greedy = torch.tensor([p.greedy for p in params], device=device)
    return torch.where(is_greedy, greedy_tokens, sampled)


def _apply_top_k_top_p(logits: torch.Tensor, params: list[SamplingParams]) -> torch.Tensor:
    b, v = logits.shape
    device = logits.device
    # k = V disables top-k for that row; p = 1 disables top-p.
    k = torch.tensor([p.top_k if p.top_k > 0 else v for p in params], device=device)
    top_p = torch.tensor([p.top_p for p in params], device=device)

    sorted_logits, sorted_idx = logits.sort(dim=-1, descending=True)
    rank = torch.arange(v, device=device)[None, :]
    sorted_logits = sorted_logits.masked_fill(rank >= k[:, None], float("-inf"))

    sorted_probs = torch.softmax(sorted_logits, dim=-1)
    # Probability mass strictly *before* each token. A token is dropped once the tokens
    # ranked above it already cover top_p. The first token always has 0 mass before it,
    # so it always survives and the distribution never becomes empty.
    mass_before = sorted_probs.cumsum(dim=-1) - sorted_probs
    sorted_logits = sorted_logits.masked_fill(mass_before >= top_p[:, None], float("-inf"))

    return torch.full_like(logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)
