"""Engine-side instrumentation: per-step timing and KV-cache gauges.

Every engine.step() records one StepStats. The phases are:

    schedule_s  CPU work before the model runs: choose sequences, build input tensors,
                prepare the KV cache. This is the "scheduling / bookkeeping overhead" that
                the C++ block manager (milestone 5) is meant to shrink.
    forward_s   Model forward + sampling, up to the point where the sampled token ids are
                on the CPU. GPU work is asynchronous, so this window ends with the .item()
                / .tolist() sync that waits for the GPU; it therefore measures real compute.
    post_s      CPU work after: append tokens, check stop conditions, free finished requests,
                build outputs.

Thread safety: the engine thread writes, while HTTP handlers read summaries (/metrics), so
access goes through a lock.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class StepStats:
    kind: str  # "prefill" | "decode" (later: "mixed")
    num_seqs: int
    num_tokens: int  # tokens fed through the model this step
    schedule_s: float
    forward_s: float
    post_s: float
    # Rows x tokens the model computed beyond num_tokens: right-padding in a batched
    # prefill, and finished rows that a static batch keeps computing until the batch ends.
    wasted_tokens: int = 0

    @property
    def total_s(self) -> float:
        return self.schedule_s + self.forward_s + self.post_s


class StatsCollector:
    def __init__(self, max_steps: int = 200_000) -> None:
        self._lock = threading.Lock()
        self._steps: deque[StepStats] = deque(maxlen=max_steps)
        self.kv_used_bytes = 0
        self.kv_reserved_bytes = 0
        self.kv_capacity_bytes: int | None = None  # None = no fixed pool (contiguous cache)
        self.peak_kv_used_bytes = 0
        self.peak_kv_reserved_bytes = 0
        self.peak_running = 0
        self.num_finished = 0
        self.num_aborted = 0

    def record_step(self, s: StepStats) -> None:
        with self._lock:
            self._steps.append(s)

    def set_kv(self, used: int, reserved: int) -> None:
        with self._lock:
            self.kv_used_bytes, self.kv_reserved_bytes = used, reserved
            self.peak_kv_used_bytes = max(self.peak_kv_used_bytes, used)
            self.peak_kv_reserved_bytes = max(self.peak_kv_reserved_bytes, reserved)

    def note_running(self, n: int) -> None:
        with self._lock:
            self.peak_running = max(self.peak_running, n)

    def reset(self) -> None:
        with self._lock:
            self._steps.clear()
            self.peak_kv_used_bytes = self.kv_used_bytes
            self.peak_kv_reserved_bytes = self.kv_reserved_bytes
            self.peak_running = 0
            self.num_finished = self.num_aborted = 0

    def steps(self) -> list[StepStats]:
        with self._lock:
            return list(self._steps)

    def summary(self, include_steps: bool = True) -> dict:
        """include_steps=False returns only O(1) gauges. Pollers use that, because
        summarizing every recorded step costs time that grows during a run and contends for
        the GIL with the engine thread (an observer effect on the measurement)."""
        steps = self.steps() if include_steps else []
        with self._lock:
            out: dict = {
                "kv_used_bytes": self.kv_used_bytes,
                "kv_reserved_bytes": self.kv_reserved_bytes,
                "kv_capacity_bytes": self.kv_capacity_bytes,
                "peak_kv_used_bytes": self.peak_kv_used_bytes,
                "peak_kv_reserved_bytes": self.peak_kv_reserved_bytes,
                "peak_running": self.peak_running,
                "num_finished": self.num_finished,
                "num_aborted": self.num_aborted,
            }
        if not include_steps:
            return out
        out["steps"] = {
            kind: _summarize([s for s in steps if s.kind == kind])
            for kind in sorted({s.kind for s in steps})
        }
        return out


def _summarize(steps: list[StepStats]) -> dict:
    if not steps:
        return {"count": 0}
    res: dict = {
        "count": len(steps),
        "tokens": int(sum(s.num_tokens for s in steps)),
        "wasted_tokens": int(sum(s.wasted_tokens for s in steps)),
        "mean_seqs": float(np.mean([s.num_seqs for s in steps])),
    }
    for phase in ("schedule_s", "forward_s", "post_s", "total_s"):
        v = np.array([getattr(s, phase) for s in steps])
        res[phase] = {
            "sum": float(v.sum()),
            "mean": float(v.mean()),
            "p50": float(np.percentile(v, 50)),
            "p99": float(np.percentile(v, 99)),
        }
    return res


def steps_as_rows(steps: list[StepStats]) -> list[dict]:
    return [{**asdict(s), "total_s": s.total_s} for s in steps]
