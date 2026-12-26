"""Our forward pass must match the Hugging Face reference implementation.

Measured on M5 Pro / torch 2.15 / transformers 5.26 when these tests were written: our
logits were bit-for-bit identical to HF (max |diff| = 0) in fp32 on CPU and in bf16 and fp16
on MPS, because both sides run the same kernels in the same order. The tolerances
below are looser than that on purpose. Bitwise equality is not a guarantee across CPU
architectures (CI runs on Linux x86) or library versions, and a test that fails on harmless
float reordering trains people to ignore it.

Sensitivity check (also done during development): using rope_theta=1e4 instead of 1e6
moves logits by about 8, so these tolerances are many orders of magnitude tighter than
a real bug.
"""

from __future__ import annotations

import pytest
import torch

from engine.generate import generate
from engine.kv_cache import ContiguousKVCache
from engine.sampler import SamplingParams
from engine.tokenizer import Tokenizer
from engine.weights import LoadedModel, load_model
from tests.conftest import HAS_MPS, MODEL_NAME, load_hf_reference

pytestmark = pytest.mark.slow

CHAT_PROMPTS = [
    "Write a detailed, multi-paragraph explanation of how virtual memory works.",
    "List twenty countries and their capitals, one per line.",
    "Write a Python function that parses a CSV file, then explain it step by step.",
]
RAW_PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    " * 8,
    "A",  # single token: exercises the T=1 prefill edge case
]


def _all_prompts(tok: Tokenizer) -> list[list[int]]:
    chats = [tok.apply_chat_template([{"role": "user", "content": p}]) for p in CHAT_PROMPTS]
    return chats + [tok.encode(p) for p in RAW_PROMPTS]


def _forward(lm: LoadedModel, ids: list[int]) -> torch.Tensor:
    device = lm.model.model.embed_tokens.weight.device
    x = torch.tensor([ids], device=device)
    pos = torch.arange(len(ids), device=device)[None]
    return lm.model(x, pos)[0]


@torch.inference_mode()
def _hf_greedy(hf, ids: list[int], max_new: int, eos: list[int]) -> list[int]:  # type: ignore[no-untyped-def]
    # Qwen's generation_config.json enables sampling (temperature=0.7, top_k=20, top_p=0.8)
    # and repetition_penalty=1.1 by default. Every one must be overridden for a pure greedy
    # reference, or HF silently compares a *different* decoding algorithm.
    out = hf.generate(
        torch.tensor([ids], device=hf.device),
        max_new_tokens=max_new,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        repetition_penalty=1.0,
        eos_token_id=eos,
        pad_token_id=eos[0],
    )[0, len(ids) :].tolist()
    # HF includes the EOS token in its output; ours reports it as finish_reason="stop".
    return out[:-1] if out and out[-1] in eos else out


def test_logits_match_hf_cpu_fp32(cpu_fp32, hf_cpu_fp32, tokenizer):  # type: ignore[no-untyped-def]
    for ids in _all_prompts(tokenizer):
        ours = _forward(cpu_fp32, ids)
        with torch.inference_mode():
            ref = hf_cpu_fp32(torch.tensor([ids])).logits[0].float()
        torch.testing.assert_close(ours, ref, atol=1e-4, rtol=1e-4)


def test_greedy_generation_matches_hf_cpu_fp32(cpu_fp32, hf_cpu_fp32, tokenizer):  # type: ignore[no-untyped-def]
    for ids in _all_prompts(tokenizer):
        ours = generate(
            cpu_fp32.model,
            ids,
            SamplingParams(max_tokens=64, temperature=0),
            cpu_fp32.eos_token_ids,
        )
        ref = _hf_greedy(hf_cpu_fp32, ids, 64, cpu_fp32.eos_token_ids)
        assert ours.token_ids == ref


def test_cached_decode_matches_full_forward(cpu_fp32, tokenizer):  # type: ignore[no-untyped-def]
    """Prefill a prefix, then decode the remaining tokens one at a time through the cache.
    The logits must match a single cache-free forward pass over the full sequence. This
    isolates the KV cache (write positions, read range, mask) from everything else."""
    m = cpu_fp32.model
    ids = tokenizer.apply_chat_template([{"role": "user", "content": CHAT_PROMPTS[0]}])
    n, k = len(ids), len(ids) - 10
    x = torch.tensor([ids])
    pos = torch.arange(n)[None]

    cache = ContiguousKVCache(m.args, 1, n, torch.device("cpu"), torch.float32)
    cache.prepare(pos[:, :k], kv_len=k)
    prefill = m(x[:, :k], pos[:, :k], cache)[0]
    steps = []
    for t in range(k, n):
        cache.prepare(pos[:, t : t + 1], kv_len=t + 1)
        steps.append(m(x[:, t : t + 1], pos[:, t : t + 1], cache)[0, 0])

    full = m(x, pos)[0]
    torch.testing.assert_close(prefill, full[:k], atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(torch.stack(steps), full[k:], atol=1e-3, rtol=1e-3)


def test_right_padded_batch_matches_single(cpu_fp32, tokenizer):  # type: ignore[no-untyped-def]
    """Two prompts of different length in one [2, T] batch (shorter one right-padded).
    The causal-by-position mask means padding at the end can't affect earlier tokens, so
    each row's real positions must match running that prompt alone. Static batching in
    milestone 3 relies on this."""
    m = cpu_fp32.model
    a, b = _all_prompts(tokenizer)[0], _all_prompts(tokenizer)[3]
    t = max(len(a), len(b))
    pad = 0
    x = torch.tensor([a + [pad] * (t - len(a)), b + [pad] * (t - len(b))])
    pos = torch.arange(t)[None].expand(2, t)
    batched = m(x, pos)
    torch.testing.assert_close(batched[0, : len(a)], _forward(cpu_fp32, a), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(batched[1, : len(b)], _forward(cpu_fp32, b), atol=1e-4, rtol=1e-4)


@pytest.mark.mps
@pytest.mark.skipif(not HAS_MPS, reason="MPS not available")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mps_matches_hf_same_dtype(dtype, tokenizer):  # type: ignore[no-untyped-def]
    """On MPS we compare against HF at the *same* device and dtype. Comparing bf16 to an fp32
    reference would mostly measure bf16 rounding, not our implementation.
    atol=0.25 is two bf16 ulps for logits of magnitude 16-32 (observed max |logit| about 29)."""
    device = torch.device("mps")
    ours = load_model(MODEL_NAME, device, dtype)
    hf = load_hf_reference(str(ours.path), device, dtype)
    for ids in _all_prompts(tokenizer):
        with torch.inference_mode():
            ref = hf(torch.tensor([ids], device=device)).logits[0].float()
        torch.testing.assert_close(_forward(ours, ids), ref, atol=0.25, rtol=1e-2)
    for ids in _all_prompts(tokenizer)[:3]:
        got = generate(
            ours.model, ids, SamplingParams(max_tokens=48, temperature=0), ours.eos_token_ids
        )
        assert got.token_ids == _hf_greedy(hf, ids, 48, ours.eos_token_ids)


def test_static_batch_greedy_matches_hf_cpu_fp32(cpu_fp32, hf_cpu_fp32, tokenizer):  # type: ignore[no-untyped-def]
    """All prompts in one padded static batch: every row must still decode exactly what HF
    decodes for that prompt alone."""
    from engine.static import StaticBatchEngine

    prompts = _all_prompts(tokenizer)
    e = StaticBatchEngine(cpu_fp32.model, cpu_fp32.eos_token_ids, 4096, len(prompts))
    for i, ids in enumerate(prompts):
        e.add_request(str(i), ids, SamplingParams(max_tokens=64, temperature=0))
    got: dict[str, list[int]] = {}
    while e.has_unfinished():
        for o in e.step():
            got.setdefault(o.request_id, []).extend(o.new_token_ids)
    assert e.stats.steps()[0].num_seqs == len(prompts)  # really one batch
    for i, ids in enumerate(prompts):
        assert got[str(i)] == _hf_greedy(hf_cpu_fp32, ids, 64, cpu_fp32.eos_token_ids), i
