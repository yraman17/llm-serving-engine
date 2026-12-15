from __future__ import annotations

import pytest

from engine.engine import RequestValidationError
from engine.sequential import SequentialEngine
from tests.helpers import TINY_EOS, greedy, prompt, tiny_model


def _engine(max_model_len: int = 512) -> SequentialEngine:
    return SequentialEngine(tiny_model(), TINY_EOS, max_model_len)


def _run_all(engine: SequentialEngine) -> dict[str, list]:
    outs: dict[str, list] = {}
    while engine.has_unfinished():
        for o in engine.step():
            outs.setdefault(o.request_id, []).append(o)
    return outs


def _tokens(outs: list) -> list[int]:
    return [t for o in outs for t in o.new_token_ids]


def _alone(p: list[int], max_tokens: int) -> list[int]:
    e = _engine()
    e.add_request("x", p, greedy(max_tokens))
    return _tokens(_run_all(e)["x"])


def test_fifo_and_each_request_matches_running_alone() -> None:
    e = _engine()
    specs = {"a": (prompt(10), 5), "b": (prompt(3, 1), 8), "c": (prompt(20, 2), 1)}
    for rid, (p, n) in specs.items():
        e.add_request(rid, p, greedy(n))
    assert e.num_waiting() == 3 and e.num_running() == 0
    outs = _run_all(e)
    for rid, (p, n) in specs.items():
        toks = _tokens(outs[rid])
        assert len(toks) == n
        assert toks == _alone(p, n)
        assert outs[rid][-1].finished and outs[rid][-1].finish_reason == "length"
    # Strictly one at a time, in arrival order: b starts only after a finished, etc.
    fin = {rid: o[-1] for rid, o in outs.items()}
    assert fin["a"].finish_time <= fin["b"].first_scheduled_time
    assert fin["b"].finish_time <= fin["c"].first_scheduled_time


def test_one_prefill_then_one_decode_per_token() -> None:
    e = _engine()
    e.add_request("a", prompt(12), greedy(6))
    _run_all(e)
    steps = e.stats.steps()
    assert [s.kind for s in steps] == ["prefill"] + ["decode"] * 5
    assert steps[0].num_tokens == 12 and all(s.num_tokens == 1 for s in steps[1:])


def test_stop_token_ends_sequence_and_is_not_emitted() -> None:
    p = prompt(8)
    free = _alone(p, 6)
    stop_tok = free[3]
    first = free.index(stop_tok)  # the token may also appear earlier
    e = _engine()
    e.add_request("a", p, greedy(6, stop_token_ids=[stop_tok]))
    outs = _run_all(e)["a"]
    assert _tokens(outs) == free[:first]
    assert outs[-1].finish_reason == "stop"


def test_abort_running_and_waiting_frees_kv() -> None:
    e = _engine()
    e.add_request("a", prompt(5), greedy(50))
    e.add_request("b", prompt(5), greedy(50))
    e.step()  # prefill a
    assert e.stats.kv_reserved_bytes > 0
    out_b = e.abort_request("b")
    assert out_b is not None and out_b.finish_reason == "abort" and e.num_waiting() == 0
    out_a = e.abort_request("a")
    assert out_a is not None and out_a.finished
    assert not e.has_unfinished()
    assert e.stats.kv_reserved_bytes == 0 and e.stats.kv_used_bytes == 0
    assert e.abort_request("nope") is None


def test_kv_gauges_reserved_vs_used() -> None:
    """The contiguous cache reserves prompt + max_tokens up front, while 'used' grows by one
    token per step. That gap is the waste paging removes."""
    e = _engine()
    per_tok = e.kv_bytes_per_token
    e.add_request("a", prompt(10), greedy(30))
    e.step()  # prefill
    assert e.stats.kv_reserved_bytes == (10 + 30) * per_tok
    assert e.stats.kv_used_bytes == 10 * per_tok
    e.step()  # one decode
    assert e.stats.kv_used_bytes == 11 * per_tok


@pytest.mark.parametrize(
    ("p", "max_tokens", "msg"),
    [([], 4, "empty"), (prompt(500), 100, "max_model_len"), ([10**7], 4, "outside")],
)
def test_validation(p: list[int], max_tokens: int, msg: str) -> None:
    with pytest.raises(RequestValidationError, match=msg):
        _engine().add_request("a", p, greedy(max_tokens))
