"""Shared test utilities.

tiny_model() builds a randomly initialized 2-layer model with the real Qwen vocabulary
size. It needs no download and runs in milliseconds on CPU, which makes engine, scheduler
and server tests cheap enough to run on every commit. Its outputs are meaningless text, but
deterministic under greedy decoding, which is all those tests need.
"""

from __future__ import annotations

import torch

from engine.model import CausalLM, ModelArgs
from engine.sampler import SamplingParams

QWEN_VOCAB = 151_936
TINY_EOS = [151645, 151643]


def tiny_args(vocab_size: int = QWEN_VOCAB) -> ModelArgs:
    return ModelArgs(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        rms_norm_eps=1e-6,
        rope_theta=10_000.0,
        max_position_embeddings=4096,
        tie_word_embeddings=True,
        attention_bias=True,
    )


def tiny_model(seed: int = 0, vocab_size: int = QWEN_VOCAB) -> CausalLM:
    torch.manual_seed(seed)
    model = CausalLM(tiny_args(vocab_size))
    model.init_buffers(torch.device("cpu"))
    return model.eval()


def greedy(max_tokens: int, **kw) -> SamplingParams:  # type: ignore[no-untyped-def]
    return SamplingParams(max_tokens=max_tokens, temperature=0.0, ignore_eos=True, **kw)


def prompt(n: int, offset: int = 0) -> list[int]:
    return [(1000 + offset + 7 * i) % 150_000 for i in range(n)]
