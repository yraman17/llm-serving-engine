"""Build benchmark workloads: which requests to send (lengths) and when (arrival times).

Two independent choices:

  lengths  synthetic presets, or a window of a real trace (benchmarks/traces.py)
  arrivals poisson  memoryless arrivals at a given mean rate (inter-arrival CV = 1)
           gamma    same mean rate, but burstier when cv > 1 (clumps followed by lulls)
           trace    the trace's own timestamps, time-scaled to the requested mean rate
           burst    everything at t = 0 (peak-throughput / offline-batch measurement)

Prompts are random token ids of exactly the requested length, and outputs are forced to
exact lengths with ignore_eos, so every engine does exactly the same amount of work.
Content doesn't affect our model's cost per token. (It would matter for speculative
decoding, which is out of scope.)

Everything is seeded: the same spec produces the same requests and arrival times.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from benchmarks.traces import load_trace

# Qwen2.5's ordinary BPE tokens are ids [0, 151643); special tokens start at 151643.
DEFAULT_VOCAB = 151_643

SYNTHETIC_PRESETS: dict[str, list[tuple[float, tuple[int, int], tuple[int, int]]]] = {
    # name: [(weight, (prompt_lo, prompt_hi), (output_lo, output_hi)), ...] (uniform ranges)
    "short": [(1.0, (32, 256), (32, 128))],
    "long": [(1.0, (1024, 3072), (128, 512))],
    # Mostly short chat turns with a tail of long-context requests.
    "mixed": [(0.8, (32, 256), (32, 128)), (0.2, (1024, 3072), (128, 512))],
}


@dataclass
class BenchRequest:
    prompt_token_ids: list[int]
    output_len: int
    arrival_s: float  # offset from the start of the run

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_token_ids)


@dataclass
class WorkloadSpec:
    source: str = "synthetic:mixed"  # synthetic:<preset> | fixed:<prompt>:<output> | trace:<name>
    num_requests: int = 100
    arrival: str = "poisson"  # poisson | gamma | trace | burst
    rate: float | None = 1.0  # mean requests/s (None with arrival=trace: native timing)
    cv: float = 2.0  # gamma burstiness (coefficient of variation of inter-arrival gaps)
    seed: int = 0
    max_model_len: int = 4096
    vocab_size: int = DEFAULT_VOCAB

    def to_dict(self) -> dict:
        return asdict(self)


def build_workload(spec: WorkloadSpec) -> tuple[list[BenchRequest], dict]:
    """Returns the requests and a dict of workload facts to record with the results."""
    rng = np.random.default_rng(spec.seed)
    info: dict = {}
    trace_times: np.ndarray | None = None

    kind, _, rest = spec.source.partition(":")
    if kind == "synthetic":
        lengths = _synthetic_lengths(rest, spec.num_requests, rng)
    elif kind == "fixed":
        p, o = (int(x) for x in rest.split(":"))
        lengths = [(p, o)] * spec.num_requests
    elif kind == "trace":
        lengths, trace_times, info = _trace_window(rest, spec, rng)
    else:
        raise ValueError(f"unknown workload source {spec.source!r}")

    for p, o in lengths:
        if p + o > spec.max_model_len:
            raise ValueError(f"request {p}+{o} tokens exceeds max_model_len {spec.max_model_len}")

    arrivals = make_arrivals(spec, rng, trace_times)
    reqs = [
        BenchRequest(rng.integers(0, spec.vocab_size, p).tolist(), o, float(t))
        for (p, o), t in zip(lengths, arrivals, strict=True)
    ]
    prompt = np.array([r.prompt_len for r in reqs])
    output = np.array([r.output_len for r in reqs])
    info.update(
        num_requests=len(reqs),
        prompt_len_mean=float(prompt.mean()),
        prompt_len_p50=float(np.median(prompt)),
        prompt_len_max=int(prompt.max()),
        output_len_mean=float(output.mean()),
        output_len_p50=float(np.median(output)),
        output_len_max=int(output.max()),
        offered_span_s=float(arrivals[-1]) if len(arrivals) else 0.0,
    )
    return reqs, info


def make_arrivals(
    spec: WorkloadSpec, rng: np.random.Generator, trace_times: np.ndarray | None = None
) -> np.ndarray:
    n = spec.num_requests
    if spec.arrival == "burst":
        return np.zeros(n)
    if spec.arrival == "trace":
        if trace_times is None:
            raise ValueError("arrival=trace requires a trace: source")
        t = trace_times - trace_times[0]
        if spec.rate is not None and n > 1 and t[-1] > 0:
            native_rate = (n - 1) / t[-1]
            t = t * (native_rate / spec.rate)  # stretch/compress time; keeps burst shape
        return t
    if spec.rate is None or spec.rate <= 0:
        raise ValueError(f"arrival={spec.arrival} needs a positive rate")
    if spec.arrival == "poisson":
        gaps = rng.exponential(1.0 / spec.rate, n)
    elif spec.arrival == "gamma":
        shape = 1.0 / spec.cv**2  # gamma(k, θ): mean kθ, CV 1/√k
        gaps = rng.gamma(shape, 1.0 / (spec.rate * shape), n)
    else:
        raise ValueError(f"unknown arrival process {spec.arrival!r}")
    gaps[0] = 0.0  # first request at t = 0
    return np.cumsum(gaps)


def _synthetic_lengths(preset: str, n: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    if preset not in SYNTHETIC_PRESETS:
        raise ValueError(
            f"unknown synthetic preset {preset!r}; choose from {list(SYNTHETIC_PRESETS)}"
        )
    groups = SYNTHETIC_PRESETS[preset]
    weights = np.array([g[0] for g in groups])
    picks = rng.choice(len(groups), size=n, p=weights / weights.sum())
    out = []
    for g in picks:
        _, (plo, phi), (olo, ohi) = groups[g]
        out.append((int(rng.integers(plo, phi + 1)), int(rng.integers(olo, ohi + 1))))
    return out


def _trace_window(
    name: str, spec: WorkloadSpec, rng: np.random.Generator
) -> tuple[list[tuple[int, int]], np.ndarray, dict]:
    """A *contiguous* run of trace requests (preserving its burst structure), starting at a
    seeded random offset. Requests that can't fit in max_model_len are skipped, and how many
    were skipped is recorded so the filtering is visible in the results."""
    recs = load_trace(name)
    n = spec.num_requests
    start = int(rng.integers(0, max(1, len(recs) - 4 * n)))
    lengths: list[tuple[int, int]] = []
    times: list[float] = []
    skipped = 0
    for r in recs[start:]:
        if len(lengths) == n:
            break
        out_len = max(r.output_len, 1)
        if r.input_len < 1 or r.input_len + out_len > spec.max_model_len:
            skipped += 1
            continue
        lengths.append((r.input_len, out_len))
        times.append(r.t)
    if len(lengths) < n:
        raise ValueError(f"trace {name} has only {len(lengths)} usable requests after offset")
    info = {
        "trace": name,
        "trace_start_index": start,
        "trace_skipped_too_long": skipped,
        "trace_native_rate": (n - 1) / (times[-1] - times[0]) if times[-1] > times[0] else None,
    }
    return lengths, np.array(times), info
