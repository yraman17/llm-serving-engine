"""Per-request state shared by every engine (sequential, static, continuous)."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

import torch

from engine.sampler import SamplingParams


class SequenceStatus(enum.Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class Sequence:
    request_id: str
    prompt_token_ids: list[int]
    params: SamplingParams
    arrival_time: float
    generator: torch.Generator | None = None
    output_token_ids: list[int] = field(default_factory=list)
    status: SequenceStatus = SequenceStatus.WAITING
    finish_reason: str | None = None  # "stop" | "length" | "abort"
    # time.perf_counter() timestamps, recorded by the engine.
    first_scheduled_time: float | None = None
    first_token_time: float | None = None
    finish_time: float | None = None

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def num_output_tokens(self) -> int:
        return len(self.output_token_ids)

    @property
    def num_tokens(self) -> int:
        return self.num_prompt_tokens + self.num_output_tokens

    @property
    def last_token_id(self) -> int:
        return (self.output_token_ids or self.prompt_token_ids)[-1]

    @property
    def is_finished(self) -> bool:
        return self.status is SequenceStatus.FINISHED


def check_stop(
    seq: Sequence, token_id: int, eos_token_ids: set[int], max_model_len: int
) -> str | None:
    """Decide whether `token_id`, just sampled for `seq`, ends the sequence.

    Returns the finish reason, or None to continue. Stop tokens are *not* appended to the
    output (they carry no text). The caller appends `token_id` only when this returns
    None or "length".
    """
    p = seq.params
    if token_id in p.stop_token_ids or (not p.ignore_eos and token_id in eos_token_ids):
        return "stop"
    if seq.num_output_tokens + 1 >= p.max_tokens or seq.num_tokens + 1 >= max_model_len:
        return "length"
    return None
