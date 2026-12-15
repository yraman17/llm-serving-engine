"""OpenAI-compatible request/response schemas for /v1/completions.

Defaults follow the OpenAI API (max_tokens=16, temperature=1). Extensions shared with vLLM:
top_k, ignore_eos, stop_token_ids. Features we don't implement are *rejected* with a 400
rather than silently ignored, so a client can't receive output it didn't ask for.
"""

from __future__ import annotations

import time
import uuid
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StreamOptions(BaseModel):
    include_usage: bool = False


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")  # OpenAI SDKs send fields we don't use (user, …)

    model: str | None = None
    prompt: str | list[int]  # text, or pre-tokenized ids (lets benchmarks fix exact lengths)
    max_tokens: int = Field(16, ge=1)
    temperature: float = Field(1.0, ge=0.0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    top_k: int = Field(0, ge=-1)  # 0 or -1 = disabled (vLLM uses -1)
    seed: int | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    ignore_eos: bool = False
    stop_token_ids: list[int] = Field(default_factory=list)

    # Accepted only at their no-op values.
    n: int = 1
    best_of: int | None = None
    echo: bool = False
    logprobs: int | None = None
    stop: str | list[str] | None = None
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0

    @model_validator(mode="after")
    def _reject_unsupported(self) -> CompletionRequest:
        unsupported = []
        if self.n != 1 or (self.best_of not in (None, 1)):
            unsupported.append("n/best_of > 1")
        if self.echo:
            unsupported.append("echo")
        if self.logprobs is not None:
            unsupported.append("logprobs")
        if self.stop:
            unsupported.append("stop strings (use stop_token_ids)")
        if self.presence_penalty or self.frequency_penalty:
            unsupported.append("presence/frequency penalties")
        if unsupported:
            raise ValueError(f"unsupported parameters: {', '.join(unsupported)}")
        if isinstance(self.prompt, str) and not self.prompt:
            raise ValueError("prompt is empty")
        return self


class CompletionChoice(BaseModel):
    index: int = 0
    text: str
    logprobs: None = None
    finish_reason: str | None = None


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class CompletionResponse(BaseModel):
    id: str
    object: Literal["text_completion"] = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[CompletionChoice]
    usage: Usage | None = None
    # Extension: engine-measured durations (queue, ttft, e2e), excluding HTTP overhead.
    server_timing: dict[str, float] | None = None


def new_request_id() -> str:
    return f"cmpl-{uuid.uuid4().hex}"
