from __future__ import annotations

from pathlib import Path

import pytest

from engine.config import EngineConfig

ROOT = Path(__file__).resolve().parents[1]


def test_default_yaml_loads() -> None:
    cfg = EngineConfig.from_yaml(ROOT / "configs" / "default.yaml")
    assert cfg.model.name == "Qwen/Qwen2.5-0.5B-Instruct"
    assert cfg.runtime.device == "auto"


def test_unknown_key_is_an_error() -> None:
    # A typo in an ablation flag must fail loudly, not silently run the default.
    with pytest.raises(ValueError, match="unknown keys"):
        EngineConfig.from_dict({"model": {"dtpye": "float16"}})
    with pytest.raises(ValueError, match="unknown config sections"):
        EngineConfig.from_dict({"schedular": {}})
