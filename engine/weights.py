"""Load a Hugging Face checkpoint into our CausalLM.

We read the raw safetensors files ourselves instead of calling
transformers.AutoModel.from_pretrained. The steps:

1. Build the module tree on the *meta* device: parameters have shapes but no storage, so
   construction is instant and allocates nothing (a normal build would randomly initialize
   494M parameters, only to overwrite them).
2. Read each tensor from the safetensors file (memory-mapped), cast it to the target dtype
   and move it to the device.
3. load_state_dict(assign=True) makes those tensors *become* the parameters, with no copy.
   strict=True guarantees every parameter was provided and nothing unexpected was in the
   file, so a naming mismatch fails loudly instead of leaving random weights behind.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from engine.logging_utils import get_logger
from engine.model import CausalLM, ModelArgs

log = get_logger(__name__)


@dataclass
class LoadedModel:
    model: CausalLM
    args: ModelArgs
    path: Path
    eos_token_ids: list[int]


def download(name: str, revision: str | None = None, tokenizer_only: bool = False) -> Path:
    patterns = ["*.json", "*.txt", "tokenizer*"]
    if not tokenizer_only:
        patterns.append("*.safetensors")
    return Path(snapshot_download(name, revision=revision, allow_patterns=patterns))


def load_model(
    name: str,
    device: torch.device,
    dtype: torch.dtype,
    revision: str | None = None,
) -> LoadedModel:
    t0 = time.perf_counter()
    path = download(name, revision)
    hf_cfg = json.loads((path / "config.json").read_text())
    args = ModelArgs.from_hf_config(hf_cfg)

    with torch.device("meta"):
        model = CausalLM(args)

    state: dict[str, torch.Tensor] = {}
    for file in sorted(path.glob("*.safetensors")):
        with safe_open(str(file), framework="pt") as f:
            for key in f.keys():  # noqa: SIM118 (safe_open is not a dict)
                state[key] = f.get_tensor(key).to(device=device, dtype=dtype)

    if args.tie_word_embeddings:
        # Some tied checkpoints also save the duplicate; we use embed_tokens for both.
        state.pop("lm_head.weight", None)

    model.load_state_dict(state, strict=True, assign=True)
    model.init_buffers(device)
    model.eval()

    eos = _eos_token_ids(path, hf_cfg)
    n_params = sum(p.numel() for p in model.parameters())
    log.info(
        "model_loaded",
        extra={
            "model": name,
            "device": str(device),
            "dtype": str(dtype).removeprefix("torch."),
            "params": n_params,
            "kv_bytes_per_token": args.kv_bytes_per_token(dtype),
            "seconds": round(time.perf_counter() - t0, 3),
        },
    )
    return LoadedModel(model=model, args=args, path=path, eos_token_ids=eos)


def _eos_token_ids(path: Path, hf_cfg: dict) -> list[int]:
    """Stop tokens. generation_config.json takes precedence. For Qwen2.5-Instruct it lists
    both <|im_end|> (end of chat turn) and <|endoftext|>."""
    ids = hf_cfg.get("eos_token_id")
    gen_path = path / "generation_config.json"
    if gen_path.exists():
        ids = json.loads(gen_path.read_text()).get("eos_token_id", ids)
    if ids is None:
        return []
    return [ids] if isinstance(ids, int) else list(ids)
