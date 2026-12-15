from __future__ import annotations

import numpy as np
import pytest

from benchmarks import workloads
from benchmarks.traces import TraceRecord, load_trace
from benchmarks.workloads import WorkloadSpec, build_workload, make_arrivals


def test_same_spec_same_workload() -> None:
    spec = WorkloadSpec(source="synthetic:mixed", num_requests=50, rate=2.0, seed=3)
    a, _ = build_workload(spec)
    b, _ = build_workload(spec)
    assert [(r.prompt_token_ids, r.output_len, r.arrival_s) for r in a] == [
        (r.prompt_token_ids, r.output_len, r.arrival_s) for r in b
    ]
    c, _ = build_workload(WorkloadSpec(source="synthetic:mixed", num_requests=50, rate=2.0, seed=4))
    assert [r.output_len for r in a] != [r.output_len for r in c]


def test_fixed_lengths_and_vocab_range() -> None:
    reqs, info = build_workload(WorkloadSpec(source="fixed:100:20", num_requests=5, rate=1.0))
    assert all(r.prompt_len == 100 and r.output_len == 20 for r in reqs)
    assert all(0 <= t < workloads.DEFAULT_VOCAB for r in reqs for t in r.prompt_token_ids)
    assert info["prompt_len_mean"] == 100


def _gaps(arrival: str, rate: float, cv: float = 1.0, n: int = 50_000) -> np.ndarray:
    spec = WorkloadSpec(num_requests=n, arrival=arrival, rate=rate, cv=cv)
    t = make_arrivals(spec, np.random.default_rng(0))
    assert t[0] == 0 and np.all(np.diff(t) >= 0)
    return np.diff(t)


def test_poisson_rate_and_cv() -> None:
    g = _gaps("poisson", rate=4.0)
    assert g.mean() == pytest.approx(0.25, rel=0.02)
    assert g.std() / g.mean() == pytest.approx(1.0, rel=0.03)


def test_gamma_is_burstier_at_same_rate() -> None:
    g = _gaps("gamma", rate=4.0, cv=3.0)
    assert g.mean() == pytest.approx(0.25, rel=0.05)
    assert g.std() / g.mean() == pytest.approx(3.0, rel=0.08)


def test_burst_is_all_at_zero() -> None:
    t = make_arrivals(WorkloadSpec(num_requests=7, arrival="burst"), np.random.default_rng())
    assert len(t) == 7 and not t.any()


def _fake_trace(monkeypatch: pytest.MonkeyPatch, recs: list[TraceRecord]) -> None:
    monkeypatch.setattr(workloads, "load_trace", lambda name: recs)


def test_trace_window_skips_too_long_and_rescales_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    # 2 req/s native; every 5th request is too long for max_model_len=1000.
    recs = [TraceRecord(i * 0.5, 2000 if i % 5 == 0 else 100 + i, 10) for i in range(400)]
    _fake_trace(monkeypatch, recs)
    spec = WorkloadSpec(
        source="trace:x", num_requests=40, arrival="trace", rate=0.5, max_model_len=1000
    )
    reqs, info = build_workload(spec)
    assert len(reqs) == 40 and all(r.prompt_len < 1000 for r in reqs)
    assert info["trace_skipped_too_long"] > 0
    t = np.array([r.arrival_s for r in reqs])
    assert (len(t) - 1) / t[-1] == pytest.approx(0.5)  # rescaled to the requested rate


def test_trace_native_timing_when_rate_none(monkeypatch: pytest.MonkeyPatch) -> None:
    recs = [TraceRecord(float(i * i), 50, 5) for i in range(100)]
    _fake_trace(monkeypatch, recs)
    reqs, _ = build_workload(
        WorkloadSpec(source="trace:x", num_requests=10, arrival="trace", rate=None, seed=1)
    )
    t = np.array([r.arrival_s for r in reqs])
    # Gaps grow like the native i^2 timestamps (not uniform), and start at zero.
    assert t[0] == 0 and np.all(np.diff(np.diff(t)) > 0)


def test_azure_csv_parser(tmp_path) -> None:  # type: ignore[no-untyped-def]
    p = tmp_path / "azure.csv"
    p.write_text(
        "TIMESTAMP,ContextTokens,GeneratedTokens\n"
        "2023-11-16 18:15:46.6805900,374,44\n"
        "2023-11-16 18:15:50.9951690,396,109\n"
    )
    recs = load_trace("azure-conv", p)
    assert [(r.input_len, r.output_len) for r in recs] == [(374, 44), (396, 109)]
    assert recs[0].t == 0 and recs[1].t == pytest.approx(4.314579, abs=1e-5)
