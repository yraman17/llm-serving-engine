"""Generate a reply with our engine and print simple timing.

    python scripts/generate.py "Explain paged attention."
    python scripts/generate.py --device cpu --dtype float32 --temperature 0.7 --seed 1 "Hi"

The timing is a smoke check, not a benchmark: one request, no warmup control, and no
repetitions. Real numbers come from benchmarks/ (milestone 2 onward).
"""

from __future__ import annotations

import argparse
import sys

from engine.config import EngineConfig
from engine.device import resolve_device, resolve_dtype
from engine.generate import generate
from engine.logging_utils import configure_logging
from engine.sampler import SamplingParams
from engine.tokenizer import Tokenizer
from engine.weights import load_model


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("prompt")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--device", help="override runtime.device")
    ap.add_argument("--dtype", help="override model.dtype")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--raw", action="store_true", help="no chat template")
    a = ap.parse_args()

    cfg = EngineConfig.from_yaml(a.config)
    configure_logging(cfg.logging.level, cfg.logging.json)
    device = resolve_device(a.device or cfg.runtime.device)
    dtype = resolve_dtype(a.dtype or cfg.model.dtype)

    lm = load_model(cfg.model.name, device, dtype, cfg.model.revision)
    tok = Tokenizer(lm.path)
    ids = (
        tok.encode(a.prompt)
        if a.raw
        else tok.apply_chat_template([{"role": "user", "content": a.prompt}])
    )
    params = SamplingParams(
        max_tokens=a.max_tokens,
        temperature=a.temperature,
        top_k=a.top_k,
        top_p=a.top_p,
        seed=a.seed,
    )
    r = generate(lm.model, ids, params, lm.eos_token_ids, cfg.model.max_model_len)

    print(tok.decode(r.token_ids))
    n = len(r.token_ids)
    print(
        f"\n[{device.type}/{a.dtype or cfg.model.dtype}] prompt={len(ids)} tok, "
        f"generated={n} tok, finish={r.finish_reason}, "
        f"ttft={r.ttft * 1000:.1f} ms, tpot={r.tpot * 1000:.2f} ms",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
