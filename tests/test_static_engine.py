from __future__ import annotations

import pytest

from engine.sampler import SamplingParams
from engine.sequential import SequentialEngine
from engine.static import StaticBatchEngine
from tests.helpers import TINY_EOS, greedy, prompt, tiny_model


def _static(max_batch_size: int = 4, max_model_len: int = 512) -> StaticBatchEngine:
    return StaticBatchEngine(tiny_model(), TINY_EOS, max_model_len, max_batch_size)


def _run_all(engine) -> dict[str, list]:  # type: ignore[no-untyped-def]
    outs: dict[str, list] = {}
    while engine.has_unfinished():
        for o in engine.step():
            outs.setdefault(o.request_id, []).append(o)
    return outs


def _tokens(outs: list) -> list[int]:
    return [t for o in outs for t in o.new_token_ids]


def _alone(p: list[int], params: SamplingParams) -> list[int]:
    e = SequentialEngine(tiny_model(), TINY_EOS, 512)
    e.add_request("x", p, params)
    return _tokens(_run_all(e)["x"])


SPECS = {
    "a": (prompt(10), 5),
    "b": (prompt(3, 1), 9),
    "c": (prompt(20, 2), 1),
    "d": (prompt(7, 3), 4),
}


def test_batched_output_matches_running_alone() -> None:
    """Padding, per-row positions and finished rows must not change anyone's tokens."""
    e = _static(max_batch_size=4)
    for rid, (p, n) in SPECS.items():
        e.add_request(rid, p, greedy(n))
    outs = _run_all(e)
    for rid, (p, n) in SPECS.items():
        assert _tokens(outs[rid]) == _alone(p, greedy(n)), rid
        assert outs[rid][-1].finish_reason == "length"


def test_seeded_sampling_independent_of_batch() -> None:
    params = {
        rid: SamplingParams(max_tokens=n, temperature=0.9, top_p=0.9, seed=i, ignore_eos=True)
        for i, (rid, (_, n)) in enumerate(SPECS.items())
    }
    e = _static(max_batch_size=4)
    for rid, (p, _) in SPECS.items():
        e.add_request(rid, p, params[rid])
    outs = _run_all(e)
    for rid, (p, _) in SPECS.items():
        assert _tokens(outs[rid]) == _alone(p, params[rid]), rid


def test_batches_are_fifo_and_closed() -> None:
    """Batches of at most max_batch_size, in arrival order; a later batch starts only after
    every member of the earlier one has finished."""
    e = _static(max_batch_size=2)
    order = ["a", "b", "c", "d", "e"]
    for i, rid in enumerate(order):
        e.add_request(rid, prompt(4 + i, i), greedy(2 + 3 * i))
    outs = _run_all(e)
    fin = {rid: o[-1] for rid, o in outs.items()}
    batches = [["a", "b"], ["c", "d"], ["e"]]
    for earlier, later in zip(batches, batches[1:], strict=False):
        done = max(fin[r].finish_time for r in earlier)
        assert all(fin[r].first_scheduled_time >= done for r in later)
        starts = {fin[r].first_scheduled_time for r in later}
        assert len(starts) == 1  # the whole batch is admitted at once
    prefills = [s for s in e.stats.steps() if s.kind == "prefill"]
    assert [s.num_seqs for s in prefills] == [2, 2, 1]
    assert e.stats.peak_running == 2


def test_request_arriving_mid_batch_waits_for_whole_batch() -> None:
    e = _static(max_batch_size=4)
    e.add_request("long", prompt(5), greedy(20))
    e.step()  # prefill the 1-request batch
    e.add_request("late", prompt(5, 1), greedy(2))
    assert e.num_waiting() == 1 and e.num_running() == 1
    outs = _run_all(e)
    assert outs["late"][-1].first_scheduled_time >= outs["long"][-1].finish_time


def test_wasted_tokens_counts_padding_and_finished_rows() -> None:
    e = _static(max_batch_size=3)
    e.add_request("a", prompt(10), greedy(1))  # finishes at prefill
    e.add_request("b", prompt(4, 1), greedy(4))
    e.add_request("c", prompt(6, 2), greedy(2))
    _run_all(e)
    steps = e.stats.steps()
    assert steps[0].kind == "prefill"
    assert steps[0].num_tokens == 20 and steps[0].wasted_tokens == 3 * 10 - 20
    decodes = steps[1:]
    # b needs 3 decode steps; a is dead in all of them, c is dead after its first.
    assert [s.num_seqs for s in decodes] == [2, 1, 1]
    assert [s.wasted_tokens for s in decodes] == [1, 2, 2]


def test_batch_size_one_matches_sequential_schedule() -> None:
    s, q = _static(max_batch_size=1), SequentialEngine(tiny_model(), TINY_EOS, 512)
    for e in (s, q):
        for rid, (p, n) in SPECS.items():
            e.add_request(rid, p, greedy(n))
    out_s, out_q = _run_all(s), _run_all(q)
    assert {r: _tokens(o) for r, o in out_s.items()} == {r: _tokens(o) for r, o in out_q.items()}
    kinds = lambda e: [(x.kind, x.num_tokens) for x in e.stats.steps()]  # noqa: E731
    assert kinds(s) == kinds(q)


def test_stop_token_finishes_one_row_others_continue() -> None:
    pa, pb = prompt(8), prompt(5, 1)
    free = _alone(pa, greedy(6))
    stop_tok = free[2]
    e = _static(max_batch_size=2)
    e.add_request("a", pa, greedy(6, stop_token_ids=[stop_tok]))
    e.add_request("b", pb, greedy(6))
    outs = _run_all(e)
    assert _tokens(outs["a"]) == free[: free.index(stop_tok)]
    assert outs["a"][-1].finish_reason == "stop"
    assert _tokens(outs["b"]) == _alone(pb, greedy(6))


def test_abort_row_and_waiting() -> None:
    e = _static(max_batch_size=2)
    e.add_request("a", prompt(5), greedy(30))
    e.add_request("b", prompt(5, 1), greedy(30))
    e.add_request("w", prompt(5, 2), greedy(3))
    e.step()  # prefill a, b
    assert e.abort_request("w").finish_reason == "abort"  # type: ignore[union-attr]
    assert e.abort_request("a").finish_reason == "abort"  # type: ignore[union-attr]
    assert e.num_running() == 1 and e.stats.kv_reserved_bytes > 0
    assert e.abort_request("b") is not None
    assert not e.has_unfinished()
    assert e.stats.kv_reserved_bytes == 0 and e.stats.num_aborted == 3
    assert e.abort_request("missing") is None


def test_kv_reserved_is_batch_times_longest_row() -> None:
    e = _static(max_batch_size=2)
    e.add_request("a", prompt(10), greedy(5))
    e.add_request("b", prompt(4, 1), greedy(30))
    e.step()
    slots = max(10 + 5, 4 + 30)
    assert e.stats.kv_reserved_bytes == 2 * slots * e.kv_bytes_per_token
    assert e.stats.kv_used_bytes == (10 + 4) * e.kv_bytes_per_token
    _run_all(e)
    assert e.stats.kv_reserved_bytes == 0 and e.stats.peak_kv_reserved_bytes > 0


def test_rejects_bad_batch_size() -> None:
    with pytest.raises(ValueError):
        _static(max_batch_size=0)
