"""Launch the server with a given batching mode, run a list of request rates, shut it down.

    python -m benchmarks.sweep --experiment m2_baseline --batching sequential \
        --source trace:azure-conv --arrival trace --rates 0.15 0.3 0.45 0.6 -n 100

A fresh server per sweep keeps runs independent of earlier sweeps (allocator state, etc.).
Within a sweep, rates run in the given order, each after its own warmup.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

from benchmarks.env import require_ac
from benchmarks.run import run_benchmark
from benchmarks.workloads import WorkloadSpec

ROOT = Path(__file__).resolve().parents[1]


def start_server(
    config: str, batching: str, port: int, log_path: Path, max_batch_size: int | None = None
) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "w")  # noqa: SIM115 (lives as long as the server process)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "server",
            "--config",
            config,
            "--batching",
            batching,
            "--port",
            str(port),
            *(["--max-batch-size", str(max_batch_size)] if max_batch_size else []),
        ],
        cwd=ROOT,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 300
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}; see {log_path}")
        try:
            if httpx.get(url + "/health", timeout=2).status_code == 200:
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(1)
    stop_server(proc)
    raise TimeoutError("server did not become healthy")


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--batching", default="sequential")
    ap.add_argument("--max-batch-size", type=int, help="static batching batch size")
    ap.add_argument("--label", help="defaults to --batching")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--source", default="trace:azure-conv")
    ap.add_argument("--arrival", default="trace")
    ap.add_argument("--rates", type=float, nargs="+", required=True)
    ap.add_argument("--cv", type=float, default=2.0)
    ap.add_argument("-n", "--num-requests", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--notes", default="")
    ap.add_argument("--allow-battery", action="store_true", help="run even if unplugged")
    a = ap.parse_args()

    require_ac(a.allow_battery)  # fail before spending minutes loading the model
    label = a.label or a.batching
    log_path = ROOT / "results" / "raw" / a.experiment / f"server-{label}.log"
    proc = start_server(a.config, a.batching, a.port, log_path, a.max_batch_size)
    try:
        for rate in a.rates:
            spec = WorkloadSpec(
                a.source, a.num_requests, a.arrival, rate, a.cv, a.seed, a.max_model_len
            )
            row = run_benchmark(
                f"http://127.0.0.1:{a.port}",
                a.experiment,
                label,
                spec,
                notes=a.notes,
                allow_battery=a.allow_battery,
            )
            print(
                f"rate={rate}: ok={row['num_ok']} req/s={row['request_tput']:.3f} "
                f"ttft_p50={row['ttft_p50_ms']:.0f}ms ttft_p99={row['ttft_p99_ms']:.0f}ms "
                f"tpot_p50={row['tpot_p50_ms']:.2f}ms",
                flush=True,
            )
    finally:
        stop_server(proc)


if __name__ == "__main__":
    main()
