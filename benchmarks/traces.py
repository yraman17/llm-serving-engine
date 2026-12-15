"""Public LLM request traces: download and parse into a common format.

None of the traces contain prompt text (only arrival times and token counts; Mooncake also
has prefix-block hashes), so the workload builder synthesizes token ids of the right lengths.

  azure-conv  Azure LLM inference trace 2023, conversation (Splitwise, ISCA'24). ~1 h,
              near-Poisson arrivals.
  azure-code  Azure LLM inference trace 2023, code. Long prompts, tiny outputs, very bursty.
  burstgpt    BurstGPT v1.1 (Azure OpenAI GPT usage), first 2 months, failures removed.
  mooncake    Mooncake FAST'25 conversation trace (Kimi). Long prompts, 512-token block
              hashes (used for prefix-caching analysis).

Files are downloaded on first use into data/traces/ (gitignored) and not redistributed. Each
benchmark run records the file's sha256 so a result can be tied to the exact data.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "traces"

TRACE_URLS = {
    "azure-conv": "https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_conv.csv",
    "azure-code": "https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_code.csv",
    "burstgpt": "https://github.com/HPMLL/BurstGPT/releases/download/v1.1/BurstGPT_without_fails_1.csv",
    "mooncake": "https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/conversation_trace.jsonl",
}


@dataclass(frozen=True)
class TraceRecord:
    t: float  # arrival time, seconds since the first record
    input_len: int
    output_len: int
    hash_ids: tuple[int, ...] | None = None  # Mooncake only: one id per 512-token block


def trace_path(name: str) -> Path:
    if name not in TRACE_URLS:
        raise ValueError(f"unknown trace {name!r}; choose from {list(TRACE_URLS)}")
    return DATA_DIR / Path(TRACE_URLS[name]).name


def ensure_trace(name: str) -> Path:
    path = trace_path(name)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(TRACE_URLS[name], tmp)  # noqa: S310 (fixed https URLs)
        tmp.rename(path)
    return path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_trace(name: str, path: Path | None = None) -> list[TraceRecord]:
    path = path or ensure_trace(name)
    if name in ("azure-conv", "azure-code"):
        recs = _load_azure(path)
    elif name == "burstgpt":
        recs = _load_burstgpt(path)
    elif name == "mooncake":
        recs = _load_mooncake(path)
    else:
        raise ValueError(name)
    recs.sort(key=lambda r: r.t)
    t0 = recs[0].t
    return [TraceRecord(r.t - t0, r.input_len, r.output_len, r.hash_ids) for r in recs]


def _load_azure(path: Path) -> list[TraceRecord]:
    out = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            # "2023-11-16 18:15:46.6805900": 7 fractional digits; datetime takes 6.
            ts = dt.datetime.strptime(row["TIMESTAMP"][:26], "%Y-%m-%d %H:%M:%S.%f")
            out.append(
                TraceRecord(ts.timestamp(), int(row["ContextTokens"]), int(row["GeneratedTokens"]))
            )
    return out


def _load_burstgpt(path: Path) -> list[TraceRecord]:
    out = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            out.append(
                TraceRecord(
                    float(row["Timestamp"]), int(row["Request tokens"]), int(row["Response tokens"])
                )
            )
    return out


def _load_mooncake(path: Path) -> list[TraceRecord]:
    out = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out.append(
                TraceRecord(
                    r["timestamp"] / 1000.0,  # milliseconds
                    int(r["input_length"]),
                    int(r["output_length"]),
                    tuple(r.get("hash_ids", ())) or None,
                )
            )
    return out
