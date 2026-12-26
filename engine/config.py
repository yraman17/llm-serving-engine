"""Typed engine configuration loaded from YAML.

Plain dataclasses (not pydantic) keep the dependency surface small. Unknown keys raise
instead of being silently ignored, which matters for benchmarks: a typo in an ablation
flag must not quietly run the wrong configuration.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    revision: str | None = None
    dtype: str = "bfloat16"
    max_model_len: int = 4096


@dataclass
class RuntimeConfig:
    device: str = "auto"
    seed: int = 0


@dataclass
class SchedulerConfig:
    # sequential: one request at a time (M2 baseline). static: fixed batches (M3).
    batching: str = "sequential"
    # Most requests run together in one batch (static batching).
    max_batch_size: int = 8


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    served_model_name: str | None = None  # defaults to model.name


@dataclass
class LoggingConfig:
    level: str = "INFO"
    json: bool = False


@dataclass
class EngineConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> EngineConfig:
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> EngineConfig:
        sections = {f.name: f.type for f in dataclasses.fields(cls)}
        unknown = set(raw) - set(sections)
        if unknown:
            raise ValueError(f"unknown config sections: {sorted(unknown)}")
        kwargs = {}
        for f in dataclasses.fields(cls):
            section_cls = f.default_factory  # type: ignore[misc]
            values = raw.get(f.name) or {}
            allowed = {sf.name for sf in dataclasses.fields(section_cls)}
            bad = set(values) - allowed
            if bad:
                raise ValueError(f"unknown keys in '{f.name}': {sorted(bad)}")
            kwargs[f.name] = section_cls(**values)
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)
