"""AsyncEngine: many concurrent callers, one engine thread."""

from __future__ import annotations

import asyncio

from engine.async_engine import AsyncEngine
from engine.sequential import SequentialEngine
from tests.helpers import TINY_EOS, greedy, prompt, tiny_model


def _reference(p: list[int], n: int) -> list[int]:
    e = SequentialEngine(tiny_model(), TINY_EOS, 512)
    e.add_request("x", p, greedy(n))
    toks: list[int] = []
    while e.has_unfinished():
        for o in e.step():
            toks += o.new_token_ids
    return toks


async def _collect(ae: AsyncEngine, rid: str, p: list[int], n: int) -> list[int]:
    toks: list[int] = []
    async for out in ae.generate(rid, p, greedy(n)):
        toks += out.new_token_ids
    return toks


def test_concurrent_requests_all_complete_correctly() -> None:
    specs = [(prompt(5 + i, i), 4 + i) for i in range(6)]

    async def main() -> list[list[int]]:
        ae = AsyncEngine(SequentialEngine(tiny_model(), TINY_EOS, 512))
        ae.start()
        try:
            return await asyncio.gather(
                *(_collect(ae, f"r{i}", p, n) for i, (p, n) in enumerate(specs))
            )
        finally:
            ae.stop()

    results = asyncio.run(main())
    for (p, n), toks in zip(specs, results, strict=True):
        assert toks == _reference(p, n)


def test_consumer_leaving_early_aborts_request() -> None:
    async def main() -> tuple[int, list[int]]:
        engine = SequentialEngine(tiny_model(), TINY_EOS, 512)
        ae = AsyncEngine(engine)
        ae.start()
        try:
            seen = 0
            async for _ in ae.generate("long", prompt(5), greedy(400)):
                seen += 1
                if seen == 3:
                    break  # like a client disconnecting mid-stream
            await asyncio.sleep(0)  # let the generator's finally run
            # The engine must drop the request instead of generating 397 more tokens.
            for _ in range(200):
                if not engine.has_unfinished():
                    break
                await asyncio.sleep(0.01)
            aborted = engine.stats.num_aborted
            after = await _collect(ae, "next", prompt(4, 9), 3)
            return aborted, after
        finally:
            ae.stop()

    aborted, after = asyncio.run(main())
    assert aborted == 1
    assert after == _reference(prompt(4, 9), 3)
