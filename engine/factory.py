"""Build the configured engine. The one place that maps config -> engine class."""

from __future__ import annotations

from engine.config import EngineConfig
from engine.engine import Engine
from engine.model import CausalLM
from engine.sequential import SequentialEngine
from engine.static import StaticBatchEngine

_ENGINES: dict[str, type[Engine]] = {
    "sequential": SequentialEngine,
    "static": StaticBatchEngine,
}


def build_engine(cfg: EngineConfig, model: CausalLM, eos_token_ids: list[int]) -> Engine:
    try:
        cls = _ENGINES[cfg.scheduler.batching]
    except KeyError:
        raise ValueError(
            f"unknown scheduler.batching {cfg.scheduler.batching!r}; choose from {list(_ENGINES)}"
        ) from None
    if cls is StaticBatchEngine:
        return StaticBatchEngine(
            model, eos_token_ids, cfg.model.max_model_len, cfg.scheduler.max_batch_size
        )
    return cls(model, eos_token_ids, cfg.model.max_model_len)
