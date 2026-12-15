"""Turn per-request results into the summary metrics we report.

Definitions (all from client-side timestamps unless prefixed server_):

  duration         first scheduled send -> last request completion
  request_tput     completed requests / duration                      (req/s)
  output_tput      sum of output tokens / duration                    (tok/s)
  total_tput       sum of (prompt + output) tokens / duration         (tok/s)
  ttft_*           time to first token, percentiles across requests   (ms)
  tpot_*           per-request mean time per output token after the first (ms)
  itl_*            inter-chunk latency, pooled over all chunks of all requests (ms)
  e2e_*            end-to-end latency per request                     (ms)
  max_concurrency  max number of requests in flight at once, from the client's view

Percentiles use linear interpolation (numpy default). With N requests, p99 is only
meaningful when N is at least about 100; the request count is reported beside every summary.
"""

from __future__ import annotations

import numpy as np

from benchmarks.loadgen import RequestResult

PCTS = (50, 95, 99)


def _dist(prefix: str, values: list[float], scale: float = 1000.0) -> dict[str, float | None]:
    if not values:
        return {f"{prefix}_mean_ms": None, **{f"{prefix}_p{p}_ms": None for p in PCTS}}
    v = np.asarray(values) * scale
    out: dict[str, float | None] = {f"{prefix}_mean_ms": float(v.mean())}
    for p in PCTS:
        out[f"{prefix}_p{p}_ms"] = float(np.percentile(v, p))
    return out


def max_concurrency(results: list[RequestResult]) -> int:
    events = []
    for r in results:
        if r.end_time is not None:
            events += [(r.send_time, 1), (r.end_time, -1)]
    cur = best = 0
    for _, delta in sorted(events, key=lambda e: (e[0], e[1])):  # ends sort before starts
        cur += delta
        best = max(best, cur)
    return best


def summarize(results: list[RequestResult], run_start: float, run_end: float) -> dict:
    ok = [r for r in results if r.ok]
    ends = [r.end_time for r in ok if r.end_time is not None]
    duration = (max(ends) if ends else run_end) - run_start
    out_tokens = sum(r.output_tokens or 0 for r in ok)
    prompt_tokens = sum(r.prompt_len for r in ok)
    mismatched = sum(1 for r in ok if r.output_tokens != r.output_len)
    server_ttft = [r.server_timing["ttft"] for r in ok if "ttft" in r.server_timing]
    server_queue = [r.server_timing["queue"] for r in ok if "queue" in r.server_timing]

    summary: dict = {
        "num_requests": len(results),
        "num_ok": len(ok),
        "num_failed": len(results) - len(ok),
        "num_output_len_mismatch": mismatched,
        "duration_s": duration,
        "request_tput": len(ok) / duration if duration > 0 else None,
        "output_tput": out_tokens / duration if duration > 0 else None,
        "total_tput": (prompt_tokens + out_tokens) / duration if duration > 0 else None,
        "total_output_tokens": out_tokens,
        "total_prompt_tokens": prompt_tokens,
        "max_concurrency": max_concurrency(ok),
    }
    summary |= _dist("ttft", [r.ttft for r in ok if r.ttft is not None])
    summary |= _dist("tpot", [r.tpot for r in ok if r.tpot is not None])
    summary |= _dist("itl", [x for r in ok for x in r.itls])
    summary |= _dist("e2e", [r.e2e for r in ok if r.e2e is not None])
    summary |= _dist("server_ttft", server_ttft)
    summary |= _dist("server_queue", server_queue)
    return summary
