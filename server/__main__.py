"""Run the server:  python -m server --config configs/default.yaml [--port 8000]"""

from __future__ import annotations

import argparse

import torch
import uvicorn

from engine.async_engine import AsyncEngine
from engine.config import EngineConfig
from engine.device import resolve_device, resolve_dtype
from engine.factory import build_engine
from engine.logging_utils import configure_logging, get_logger
from engine.tokenizer import Tokenizer
from engine.weights import load_model
from server.app import create_app

log = get_logger("server")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    ap.add_argument("--batching", help="override scheduler.batching")
    ap.add_argument("--max-batch-size", type=int, help="override scheduler.max_batch_size")
    a = ap.parse_args()

    cfg = EngineConfig.from_yaml(a.config)
    if a.batching:
        cfg.scheduler.batching = a.batching
    if a.max_batch_size:
        cfg.scheduler.max_batch_size = a.max_batch_size
    configure_logging(cfg.logging.level, cfg.logging.json)
    torch.manual_seed(cfg.runtime.seed)

    device = resolve_device(cfg.runtime.device)
    lm = load_model(cfg.model.name, device, resolve_dtype(cfg.model.dtype), cfg.model.revision)
    engine = build_engine(cfg, lm.model, lm.eos_token_ids)
    info = {"config": cfg.to_dict(), "model_revision": lm.path.name, "device": str(device)}
    app = create_app(
        AsyncEngine(engine),
        Tokenizer(lm.path),
        cfg.server.served_model_name or cfg.model.name,
        info=info,
    )
    log.info("server_config", extra={"config": cfg.to_dict()})
    uvicorn.run(
        app,
        host=a.host or cfg.server.host,
        port=a.port or cfg.server.port,
        log_level="warning",  # our own structured logs cover requests; skip access-log noise
    )


if __name__ == "__main__":
    main()
