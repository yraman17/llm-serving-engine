from __future__ import annotations

import pytest

from benchmarks.loadgen import RequestResult
from benchmarks.metrics import max_concurrency, summarize


def _res(i: int, send: float, first: float, end: float, n_out: int, n_chunks: int) -> RequestResult:
    step = (end - first) / max(n_chunks - 1, 1)
    r = RequestResult(i, prompt_len=100, output_len=n_out, scheduled_s=send)
    r.send_time, r.first_token_time, r.end_time = send, first, end
    r.chunk_times = [first + k * step for k in range(n_chunks)]
    r.output_tokens, r.ok = n_out, True
    return r


def test_per_request_timings() -> None:
    r = _res(0, send=10.0, first=10.5, end=12.5, n_out=5, n_chunks=5)
    assert r.ttft == pytest.approx(0.5)
    assert r.e2e == pytest.approx(2.5)
    assert r.tpot == pytest.approx(0.5)  # 2.0 s over 4 tokens after the first
    assert r.itls == pytest.approx([0.5] * 4)


def test_summary_throughput_and_percentiles() -> None:
    rs = [
        _res(i, send=float(i), first=i + 0.1 * (i + 1), end=i + 2.0, n_out=10, n_chunks=10)
        for i in range(10)
    ]
    s = summarize(rs, run_start=0.0, run_end=11.0)
    assert s["num_ok"] == 10 and s["num_failed"] == 0
    assert s["duration_s"] == pytest.approx(11.0)  # last completion at t=11
    assert s["output_tput"] == pytest.approx(100 / 11.0)
    assert s["total_tput"] == pytest.approx((100 + 1000) / 11.0)
    assert s["ttft_p50_ms"] == pytest.approx(550.0)  # TTFTs are 0.1 .. 1.0 s
    assert s["ttft_mean_ms"] == pytest.approx(550.0)
    assert s["max_concurrency"] == 2  # each lasts 2 s, one starts every 1 s
    assert s["num_output_len_mismatch"] == 0


def test_failures_excluded_and_counted() -> None:
    good = _res(0, 0.0, 0.1, 1.0, 4, 4)
    bad = RequestResult(1, 10, 4, 0.0)
    bad.error = "HTTP 500"
    s = summarize([good, bad], 0.0, 1.0)
    assert s["num_ok"] == 1 and s["num_failed"] == 1


def test_max_concurrency_back_to_back_is_one() -> None:
    a = _res(0, 0.0, 0.1, 1.0, 2, 2)
    b = _res(1, 1.0, 1.1, 2.0, 2, 2)  # starts exactly when a ends
    assert max_concurrency([a, b]) == 1
