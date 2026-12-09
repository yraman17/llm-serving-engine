from __future__ import annotations

import warnings

import pytest
import torch

from engine.tokenizer import Tokenizer
from engine.weights import LoadedModel, load_model

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

HAS_MPS = torch.backends.mps.is_available()


@pytest.fixture(scope="session")
def cpu_fp32() -> LoadedModel:
    return load_model(MODEL_NAME, torch.device("cpu"), torch.float32)


@pytest.fixture(scope="session")
def tokenizer(cpu_fp32: LoadedModel) -> Tokenizer:
    return Tokenizer(cpu_fp32.path)


def load_hf_reference(path: str, device: torch.device, dtype: torch.dtype):  # type: ignore[no-untyped-def]
    from transformers import AutoModelForCausalLM

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
    return model.to(device).eval()


@pytest.fixture(scope="session")
def hf_cpu_fp32(cpu_fp32: LoadedModel):  # type: ignore[no-untyped-def]
    return load_hf_reference(str(cpu_fp32.path), torch.device("cpu"), torch.float32)
