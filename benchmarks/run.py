"""Run one benchmark against a running server and save everything it measured.

    python -m benchmarks.run --url http://127.0.0.1:8000 --experiment m2_baseline \
        --label sequential --source trace:azure-conv --arrival trace --rate 0.5 -n 100

Outputs:
    results/raw/<experiment>/<run_id>/requests.csv    one row per request (client timings)
    results/raw/<experiment>/<run_id>/timeseries.csv  sampled server queue depth / KV usage
    results/raw/<experiment>/<run_id>/meta.json       env, workload, server info + final /metrics
    results/<experiment>.csv                          one summary row per run (appended)

Nothing is rounded or post-processed beyond the definitions in benchmarks/metrics.py.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import csv
import datetime as dt
import json
import os
import time
from pathlib import Path

import httpx

from benchmarks.env import collect_env, power_source, require_ac
from benchmarks.loadgen import poll_metrics, run_load
from benchmarks.metrics import summarize
from benchmarks.traces import ensure_trace, sha256
from benchmarks.workloads import BenchRequest, WorkloadSpec, build_workload

RESULTS = Path(__file__).resolve().parents[1] / "results"


def _get_json(client: httpx.Client, url: str) -> dict | None:
    try:
        r = client.get(url)
        return r.json() if r.status_code == 200 else None
    except (httpx.HTTPError, ValueError):
        return None


def _warmup_requests(n: int) -> list[BenchRequest]:
    # Sent one at a time with a fixed small shape. They exist only to compile/load GPU kernels
    # and warm allocator caches before measuring; they are never recorded.
    return [BenchRequest(list(range(1000, 1256)), 32, 0.0) for _ in range(n)]


async def _measure(url: str, model: str, reqs: list[BenchRequest], extra: dict, poll_s: float):
    stop = asyncio.Event()
    poller = asyncio.create_task(poll_metrics(url, poll_s, stop)) if poll_s > 0 else None
    try:
        results, start, end = await run_load(url, model, reqs, extra)
    finally:
        stop.set()
    samples = await poller if poller is not None else []
    return results, start, end, samples


def run_benchmark(
    url: str,
    experiment: str,
    label: str,
    spec: WorkloadSpec,
    warmup: int = 3,
    extra_body: dict | None = None,
    poll_s: float = 0.25,
    notes: str = "",
    allow_battery: bool = False,
) -> dict:
    require_ac(allow_battery)
    power_start = power_source()
    reqs, workload_info = build_workload(spec)
    if spec.source.startswith("trace:"):
        workload_info["trace_sha256"] = sha256(ensure_trace(spec.source.split(":", 1)[1]))

    with httpx.Client(timeout=30.0) as c:
        models = _get_json(c, url.rstrip("/") + "/v1/models")
        model = models["data"][0]["id"] if models else "default"
        server_info = _get_json(c, url.rstrip("/") + "/info")

    for w in _warmup_requests(warmup):
        asyncio.run(run_load(url, model, [w], extra_body))

    with httpx.Client(timeout=30.0) as c, contextlib.suppress(httpx.HTTPError):
        c.post(url.rstrip("/") + "/metrics/reset")

    load_start = os.getloadavg()[0]  # background load: a noisy machine shows up here
    wall_start = dt.datetime.now().astimezone()
    results, start, end, samples = asyncio.run(_measure(url, model, reqs, extra_body or {}, poll_s))
    with httpx.Client(timeout=30.0) as c:
        server_metrics = _get_json(c, url.rstrip("/") + "/metrics")

    load_end = os.getloadavg()[0]
    summary = summarize(results, start, end)
    run_id = f"{wall_start:%Y%m%d-%H%M%S}-{label}-{spec.arrival}-r{spec.rate}"
    out_dir = RESULTS / "raw" / experiment / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    _write_requests(out_dir / "requests.csv", results, start)
    _write_timeseries(out_dir / "timeseries.csv", samples, start)
    meta = {
        "run_id": run_id,
        "experiment": experiment,
        "label": label,
        "notes": notes,
        "started_at": wall_start.isoformat(),
        "url": url,
        "model": model,
        "workload_spec": spec.to_dict(),
        "workload": workload_info,
        "extra_body": extra_body or {},
        "warmup_requests": warmup,
        "env": collect_env(),
        "server_info": server_info,
        "server_metrics": server_metrics,
        "summary": summary,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    row = {
        "run_id": run_id,
        "started_at": wall_start.isoformat(),
        "label": label,
        "source": spec.source,
        "arrival": spec.arrival,
        "rate": spec.rate,
        "cv": spec.cv if spec.arrival == "gamma" else None,
        "seed": spec.seed,
        **summary,
        **_server_columns(server_metrics),
        "git_sha": meta["env"].get("git_sha"),
        "git_dirty": meta["env"].get("git_dirty"),
        "power_source_start": power_start,
        "power_source": meta["env"].get("power_source"),  # at the end of the run
        "loadavg_1m_start": load_start,
        "loadavg_1m_end": load_end,
    }
    _append_summary(RESULTS / f"{experiment}.csv", row)
    if "battery" in (power_start, row["power_source"]):
        print(f"WARNING: {label} ran partly on battery; its numbers are likely throttled.")
    return row


def _server_columns(m: dict | None) -> dict:
    if not m:
        return {}
    cols: dict = {
        "server_peak_running": m.get("peak_running"),
        "server_peak_kv_used_bytes": m.get("peak_kv_used_bytes"),
        "server_peak_kv_reserved_bytes": m.get("peak_kv_reserved_bytes"),
    }
    for kind, s in (m.get("steps") or {}).items():
        if s.get("count"):
            cols[f"server_{kind}_steps"] = s["count"]
            cols[f"server_{kind}_tokens"] = s.get("tokens")
            cols[f"server_{kind}_wasted_tokens"] = s.get("wasted_tokens")
            cols[f"server_{kind}_mean_seqs"] = s.get("mean_seqs")
            for phase in ("schedule_s", "forward_s", "post_s"):
                cols[f"server_{kind}_{phase}_mean_ms"] = s[phase]["mean"] * 1000
    return cols


def _write_requests(path: Path, results, start: float) -> None:  # type: ignore[no-untyped-def]
    fields = [
        "index",
        "prompt_len",
        "output_len",
        "output_tokens",
        "ok",
        "error",
        "finish_reason",
        "scheduled_s",
        "send_s",
        "ttft_s",
        "tpot_s",
        "e2e_s",
        "num_chunks",
        "server_queue_s",
        "server_ttft_s",
        "server_e2e_s",
    ]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow(
                {
                    "index": r.index,
                    "prompt_len": r.prompt_len,
                    "output_len": r.output_len,
                    "output_tokens": r.output_tokens,
                    "ok": r.ok,
                    "error": r.error,
                    "finish_reason": r.finish_reason,
                    "scheduled_s": r.scheduled_s,
                    "send_s": r.send_time - start if r.send_time else None,
                    "ttft_s": r.ttft,
                    "tpot_s": r.tpot,
                    "e2e_s": r.e2e,
                    "num_chunks": len(r.chunk_times),
                    "server_queue_s": r.server_timing.get("queue"),
                    "server_ttft_s": r.server_timing.get("ttft"),
                    "server_e2e_s": r.server_timing.get("e2e"),
                }
            )


def _write_timeseries(path: Path, samples: list[dict], start: float) -> None:
    fields = ["t_s", "num_waiting", "num_running", "kv_used_bytes", "kv_reserved_bytes"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in samples:
            w.writerow({"t_s": s["t"] - start, **{k: s[k] for k in fields[1:]}})


def _append_summary(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    if path.exists():
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
    rows.append({k: ("" if v is None else v) for k, v in row.items()})
    fields: list[str] = []
    for r in rows:  # union of columns, first-seen order (new metrics may appear over time)
        fields += [k for k in r if k not in fields]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--label", required=True, help="what is being measured, e.g. sequential")
    ap.add_argument("--source", default="synthetic:mixed")
    ap.add_argument("--arrival", default="poisson", choices=["poisson", "gamma", "trace", "burst"])
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--cv", type=float, default=2.0)
    ap.add_argument("-n", "--num-requests", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--notes", default="")
    ap.add_argument("--allow-battery", action="store_true", help="run even if unplugged")
    a = ap.parse_args()

    spec = WorkloadSpec(
        source=a.source,
        num_requests=a.num_requests,
        arrival=a.arrival,
        rate=a.rate,
        cv=a.cv,
        seed=a.seed,
        max_model_len=a.max_model_len,
    )
    t = time.perf_counter()
    row = run_benchmark(
        a.url,
        a.experiment,
        a.label,
        spec,
        warmup=a.warmup,
        notes=a.notes,
        allow_battery=a.allow_battery,
    )
    keys = [
        "num_ok",
        "num_failed",
        "duration_s",
        "request_tput",
        "output_tput",
        "ttft_p50_ms",
        "ttft_p99_ms",
        "tpot_p50_ms",
        "e2e_p50_ms",
        "e2e_p99_ms",
        "max_concurrency",
    ]
    print(json.dumps({k: row.get(k) for k in keys}, indent=2))
    print(f"(wall time {time.perf_counter() - t:.1f}s, run_id {row['run_id']})")


if __name__ == "__main__":
    main()
