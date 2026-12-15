"""Record the hardware and software environment with every benchmark run."""

from __future__ import annotations

import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, timeout=5, check=True
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _version(pkg: str) -> str | None:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def collect_env() -> dict:
    env: dict = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        **{
            f"{p}_version": _version(p)
            for p in ("torch", "transformers", "numpy", "fastapi", "uvicorn", "httpx")
        },
    }
    if sys.platform == "darwin":
        env["macos"] = platform.mac_ver()[0]
        env["chip"] = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        mem = _run(["sysctl", "-n", "hw.memsize"])
        env["memory_bytes"] = int(mem) if mem else None
        # Thermals and power policy change results on laptops, so record them.
        batt = _run(["pmset", "-g", "batt"]) or ""
        env["power_source"] = (
            "AC" if "AC Power" in batt else "battery" if "Battery Power" in batt else None
        )
        lpm = _run(["pmset", "-g"]) or ""
        env["low_power_mode"] = next(
            (line.split()[-1] == "1" for line in lpm.splitlines() if "lowpowermode" in line),
            None,
        )
    else:
        env["cpu"] = platform.processor() or None
    try:
        import torch

        env["mps_available"] = torch.backends.mps.is_available()
        env["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    env["git_sha"] = _run(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    status = _run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"])
    env["git_dirty"] = bool(status) if status is not None else None
    return env
