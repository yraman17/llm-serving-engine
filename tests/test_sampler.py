from __future__ import annotations

import math

import pytest
import torch

from engine.sampler import SamplingParams, make_generator, sample

CPU = torch.device("cpu")


def _logits(*probs: float) -> torch.Tensor:
    return torch.tensor([[math.log(p) for p in probs]])


def test_greedy_is_argmax() -> None:
    logits = torch.randn(4, 100)
    params = [SamplingParams(temperature=0.0)] * 4
    assert torch.equal(sample(logits, params, [None] * 4), logits.argmax(-1))


def test_top_k_1_is_greedy_even_with_temperature() -> None:
    logits = torch.randn(3, 50)
    params = [SamplingParams(temperature=1.5, top_k=1)] * 3
    gens = [make_generator(i, CPU) for i in range(3)]
    assert torch.equal(sample(logits, params, gens), logits.argmax(-1))


def test_seeded_sampling_is_deterministic() -> None:
    logits = torch.randn(1, 1000)
    p = [SamplingParams(temperature=1.0)]
    a = [sample(logits, p, [make_generator(42, CPU)]).item() for _ in range(5)]
    assert len(set(a)) == 1


def test_row_result_independent_of_batch_composition() -> None:
    """A seeded request must produce the same token whether it is sampled alone or with
    other requests in the batch. Continuous batching changes batch composition every step,
    so without this, seeded outputs would not be reproducible."""
    torch.manual_seed(0)
    target = torch.randn(1, 500)
    alone = sample(target, [SamplingParams(temperature=1.0)], [make_generator(7, CPU)])
    batch_logits = torch.cat([torch.randn(1, 500), target, torch.randn(1, 500)])
    params = [
        SamplingParams(temperature=0.8, top_p=0.9),
        SamplingParams(temperature=1.0),
        SamplingParams(temperature=0.0),
    ]
    gens = [make_generator(1, CPU), make_generator(7, CPU), None]
    batched = sample(batch_logits, params, gens)
    assert batched[1].item() == alone.item()


def test_top_k_restricts_support() -> None:
    logits = torch.randn(1, 100)
    allowed = set(logits.topk(3).indices[0].tolist())
    g = make_generator(0, CPU)
    p = [SamplingParams(temperature=2.0, top_k=3)]
    seen = {sample(logits, p, [g]).item() for _ in range(300)}
    assert seen <= allowed
    assert len(seen) == 3  # with T=2 all three should appear in 300 draws


@pytest.mark.parametrize(
    ("top_p", "expected_support"),
    # Cases sit away from the exact cumulative boundaries (0.6, 0.9, 0.96), where float
    # rounding of the cumsum decides the outcome and no implementation is "right".
    [(0.5, {0}), (0.59, {0}), (0.61, {0, 1}), (0.89, {0, 1}), (0.91, {0, 1, 2})],
)
def test_top_p_keeps_smallest_set_reaching_p(top_p: float, expected_support: set[int]) -> None:
    # probs: 0.6, 0.3, 0.06, 0.04 -> cumulative 0.6, 0.9, 0.96, 1.0
    logits = _logits(0.6, 0.3, 0.06, 0.04)
    g = make_generator(0, CPU)
    p = [SamplingParams(temperature=1.0, top_p=top_p)]
    seen = {sample(logits, p, [g]).item() for _ in range(2000)}
    assert seen == expected_support


def test_empirical_distribution_matches_softmax() -> None:
    """The exponential-race sampler must sample p_i exactly. 40k draws: the standard error
    per bucket is at most sqrt(0.25/40000) = 0.0025, so 0.01 is 4 sigma."""
    target = [0.5, 0.25, 0.15, 0.1]
    n = 40_000
    logits = _logits(*target).expand(n, 4).contiguous()
    params = [SamplingParams(temperature=1.0)] * n
    g = make_generator(123, CPU)
    # One generator shared across rows here just for speed; still a valid i.i.d. stream.
    tokens = sample(logits, params, [g] * n)
    freq = torch.bincount(tokens, minlength=4).float() / n
    assert torch.allclose(freq, torch.tensor(target), atol=0.01)


def test_invalid_params_rejected() -> None:
    with pytest.raises(ValueError):
        SamplingParams(temperature=-1)
    with pytest.raises(ValueError):
        SamplingParams(top_p=0.0)
    with pytest.raises(ValueError):
        SamplingParams(max_tokens=0)
