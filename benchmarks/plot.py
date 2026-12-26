"""Charts from benchmark results.

    python -m benchmarks.plot load-sweep --experiment m2_baseline --source trace:azure-conv \
        --arrival trace --out results/charts/m2_load_sweep.png
    python -m benchmarks.plot queue --run results/raw/m2_baseline/<run_id> \
        --out results/charts/m2_queue.png
    python -m benchmarks.plot batch-size --experiment m3_static --out results/charts/m3_batch.png

load-sweep takes several experiments, so one chart can compare engines measured in
different milestones (e.g. m2_baseline vs. m3_static).

Every chart is drawn straight from the CSVs and carries its own caveat line (request count,
hardware). Colors follow the engine, not its rank: each label has a fixed slot, so a label
keeps its color across every chart in the repo.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Validated categorical palette (light mode), assigned in fixed order to engines.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
LABEL_ORDER = ["sequential", "static", "continuous", "paged", "paged+prefix", "llama.cpp", "mlx-lm"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def color_for(label: str) -> str:
    if label in LABEL_ORDER:
        return SLOTS[LABEL_ORDER.index(label) % len(SLOTS)]
    return SLOTS[(len(LABEL_ORDER) + sum(map(ord, label))) % len(SLOTS)]


def _style(ax) -> None:  # type: ignore[no-untyped-def]
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(TEXT_2)
    ax.yaxis.label.set_color(TEXT_2)


def _read_rows(experiment: str) -> list[dict]:
    path = Path("results") / f"{experiment}.csv"
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _f(row: dict, key: str) -> float | None:
    v = row.get(key, "")
    return float(v) if v not in ("", None) else None


def _caveat(rows: list[dict]) -> str:
    meta = json.loads(
        (Path("results/raw") / rows[0]["_experiment"] / rows[0]["run_id"] / "meta.json").read_text()
    )
    env = meta["env"]
    ns = sorted({r["num_ok"] for r in rows})
    return (
        f"{'/'.join(ns)} requests per point · {env.get('chip')} · "
        f"torch {env.get('torch_version')} · {meta['model']}"
    )


def load_sweep(
    experiments: list[str],
    source: str,
    arrival: str,
    out: Path,
    labels_filter: list[str] | None = None,
) -> None:
    rows = []
    for exp in experiments:
        for r in _read_rows(exp):
            wanted = labels_filter is None or r["label"] in labels_filter
            if r["source"] == source and r["arrival"] == arrival and wanted:
                r["_experiment"] = exp
                rows.append(r)
    if not rows:
        raise SystemExit("no matching rows")
    labels = [lb for lb in LABEL_ORDER if any(r["label"] == lb for r in rows)]
    labels += sorted({r["label"] for r in rows} - set(labels))

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    panels = [
        (
            "Time to first token (ms, log)",
            [("ttft_p50_ms", "p50", "-"), ("ttft_p99_ms", "p99", "--")],
            True,
        ),
        (
            "Time per output token (ms)",
            [("tpot_p50_ms", "p50", "-"), ("tpot_p99_ms", "p99", "--")],
            False,
        ),
        ("Completed requests/s", [("request_tput", "achieved", "-")], False),
    ]
    for ax, (title, series, logy) in zip(axes, panels, strict=True):
        _style(ax)
        for lb in labels:
            pts = sorted((float(r["rate"]), r) for r in rows if r["label"] == lb)
            xs = [x for x, _ in pts]
            for key, name, ls in series:
                ys = [_f(r, key) for _, r in pts]
                ax.plot(
                    xs,
                    ys,
                    ls,
                    color=color_for(lb),
                    linewidth=2,
                    marker="o",
                    markersize=6,
                    markeredgecolor="white",
                    markeredgewidth=1.5,
                    label=f"{lb} {name}" if len(series) > 1 or len(labels) > 1 else None,
                )
                if len(series) > 1 and xs:
                    ax.annotate(
                        name,
                        (xs[-1], ys[-1]),
                        xytext=(6, 0),
                        textcoords="offset points",
                        va="center",
                        fontsize=8,
                        color=TEXT_2,
                    )
        if title.startswith("Completed"):
            lim = max(float(r["rate"]) for r in rows) * 1.05
            ax.plot([0, lim], [0, lim], ":", color=TEXT_2, linewidth=1)
            ax.annotate(
                "offered = achieved",
                (lim * 0.55, lim * 0.62),
                fontsize=8,
                color=TEXT_2,
                rotation=30,
            )
        if logy:
            ax.set_yscale("log")
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("Offered load (requests/s)")
        ax.set_ylim(bottom=None if logy else 0)
        ax.set_xlim(left=0)
    if len(labels) > 1:
        handles = [plt.Line2D([], [], color=color_for(lb), linewidth=2) for lb in labels]
        fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=9)
    fig.suptitle(
        f"Latency and throughput vs. offered load ({source}, {arrival} arrivals)",
        x=0.01,
        ha="left",
        fontsize=11,
        color=TEXT,
    )
    fig.text(0.01, 0.01, _caveat(rows), fontsize=8, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


def batch_size(experiment: str, out: Path) -> None:
    """Burst runs at different static batch sizes: what batching buys, and what it costs."""
    rows = [
        r
        for r in _read_rows(experiment)
        if r["arrival"] == "burst" and r["label"].startswith("static-b")
    ]
    if not rows:
        raise SystemExit("no static-b* burst rows")
    for r in rows:
        r["_experiment"] = experiment
    rows.sort(key=lambda r: int(r["label"].removeprefix("static-b")))
    bs = [int(r["label"].removeprefix("static-b")) for r in rows]
    c = color_for("static")

    def waste(r: dict) -> float:
        tot = wasted = 0.0
        for kind in ("prefill", "decode"):
            tot += (_f(r, f"server_{kind}_tokens") or 0) + (
                _f(r, f"server_{kind}_wasted_tokens") or 0
            )
            wasted += _f(r, f"server_{kind}_wasted_tokens") or 0
        return 100 * wasted / tot if tot else 0.0

    panels = [
        ("Output tokens/s", [_f(r, "output_tput") for r in rows]),
        ("Decode step time (ms, mean)", [_f(r, "server_decode_forward_s_mean_ms") for r in rows]),
        ("Tokens computed then discarded (%)", [waste(r) for r in rows]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (title, ys) in zip(axes, panels, strict=True):
        _style(ax)
        ax.plot(
            bs,
            ys,
            "-",
            color=c,
            linewidth=2,
            marker="o",
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=1.5,
        )
        for x, y in zip(bs, ys, strict=True):
            if y is not None:
                ax.annotate(
                    f"{y:.0f}" if y >= 10 else f"{y:.1f}",
                    (x, y),
                    xytext=(0, 7),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color=TEXT_2,
                )
        ax.set_xscale("log", base=2)
        ax.set_xticks(bs, [str(b) for b in bs])
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("max_batch_size")
        ax.set_ylim(bottom=0)
    s = rows[0]
    fig.suptitle(
        f"Static batching vs. batch size ({s['source']}, all {s['num_ok']} requests at once)",
        x=0.01,
        ha="left",
        fontsize=11,
        color=TEXT,
    )
    fig.text(
        0.01,
        0.01,
        _caveat(rows) + " · decode step = forward + sampling, server-side",
        fontsize=8,
        color=TEXT_2,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


def queue(run_dir: Path, out: Path) -> None:
    meta = json.loads((run_dir / "meta.json").read_text())
    with open(run_dir / "timeseries.csv", newline="") as f:
        ts = list(csv.DictReader(f))
    t = [float(r["t_s"]) for r in ts]
    waiting = [float(r["num_waiting"] or 0) for r in ts]
    used = [float(r["kv_used_bytes"] or 0) / 2**20 for r in ts]
    reserved = [float(r["kv_reserved_bytes"] or 0) / 2**20 for r in ts]
    label = meta["label"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    ax = axes[0]
    _style(ax)
    ax.plot(t, waiting, color=color_for(label), linewidth=2)
    ax.set_title("Requests waiting in queue", fontsize=10, color=TEXT, loc="left")
    ax.set_xlabel("Time since start (s)")
    ax.set_ylim(bottom=0)

    ax = axes[1]
    _style(ax)
    c = color_for(label)
    ax.fill_between(t, 0, used, step="post", color=c, linewidth=0, label="used")
    ax.fill_between(
        t, used, reserved, step="post", color="#b8b8b8", linewidth=0, label="reserved but unused"
    )
    ax.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=TEXT_2)
    ax.set_title("KV cache memory (MiB)", fontsize=10, color=TEXT, loc="left")
    ax.set_xlabel("Time since start (s)")
    ax.set_ylim(bottom=0)

    s = meta["workload_spec"]
    fig.suptitle(
        f"{label}: {s['source']}, {s['arrival']} arrivals at {s['rate']} req/s",
        x=0.01,
        ha="left",
        fontsize=11,
        color=TEXT,
    )
    fig.text(
        0.01,
        0.01,
        f"{meta['summary']['num_ok']} requests · {meta['env'].get('chip')} · "
        f"/metrics sampled every 0.25 s",
        fontsize=8,
        color=TEXT_2,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("load-sweep")
    a.add_argument("--experiment", nargs="+", required=True)
    a.add_argument("--labels", nargs="+", help="only these engine labels")
    a.add_argument("--source", required=True)
    a.add_argument("--arrival", required=True)
    a.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("batch-size")
    b.add_argument("--experiment", required=True)
    b.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("queue")
    q.add_argument("--run", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "load-sweep":
        load_sweep(args.experiment, args.source, args.arrival, args.out, args.labels)
    elif args.cmd == "batch-size":
        batch_size(args.experiment, args.out)
    else:
        queue(args.run, args.out)


if __name__ == "__main__":
    main()
