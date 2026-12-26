"""Static batching: run a fixed batch of requests together until all of them finish.

    waiting: [r9, r10]
    batch:   r1 (decoding)  r2 (done, row idle)  r3 (decoding) ... up to max_batch_size rows

When the engine is idle, it takes up to `max_batch_size` waiting requests (FIFO) as one
batch. The batch is prefilled in a single forward pass (prompts right-padded to the
longest), then decoded one token per row per step. Membership is fixed: nobody joins until
the whole batch is done, and a row whose request finished keeps occupying its slot, being
computed and discarded, until the slowest request in the batch finishes. That is the
"static" in static batching, and its two costs are what continuous batching (M4) removes:

  * Requests that arrive while a batch runs wait for its *longest* member to finish.
  * Finished rows and prompt padding are compute spent on nothing (`wasted_tokens`).

Why batch at all: a decode step reads every weight once, whatever the batch size, so B rows
cost little more than one row while producing B tokens (decode is memory-bound).

Padding and the mask. Prompts are right-padded with token 0. Pad tokens sit at positions
len..T-1, so their K/V land in slots that the row's real tokens never attend to (the mask is
key_pos <= query_pos), and decoding overwrites each such slot before any query can see it:
the token at position p writes slot p, then attends to slots <= p. So padding is harmless
for correctness and only costs compute.

KV memory: one contiguous cache of [batch, max(prompt + max_tokens)] slots, reserved when the
batch starts and freed when it ends.
"""

from __future__ import annotations

import time
from collections import deque

import torch

from engine.engine import Engine, RequestOutput
from engine.kv_cache import ContiguousKVCache
from engine.model import CausalLM
from engine.sampler import sample
from engine.sequence import Sequence, SequenceStatus
from engine.stats import StepStats

PAD_TOKEN_ID = 0


class StaticBatchEngine(Engine):
    def __init__(
        self,
        model: CausalLM,
        eos_token_ids: list[int],
        max_model_len: int,
        max_batch_size: int = 8,
    ) -> None:
        super().__init__(model, eos_token_ids, max_model_len)
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")
        self.max_batch_size = max_batch_size
        self._waiting: deque[Sequence] = deque()
        self._batch: list[Sequence] = []  # fixed for the batch's lifetime, finished rows included
        self._cache: ContiguousKVCache | None = None
        self._prefilled = False

    def _enqueue(self, seq: Sequence) -> None:
        self._waiting.append(seq)

    def has_unfinished(self) -> bool:
        return bool(self._batch) or bool(self._waiting)

    def num_waiting(self) -> int:
        return len(self._waiting)

    def num_running(self) -> int:
        return sum(not s.is_finished for s in self._batch)

    def abort_request(self, request_id: str) -> RequestOutput | None:
        for seq in self._batch:
            if seq.request_id == request_id and not seq.is_finished:
                # The row stays in the batch (membership is fixed) but stops producing output.
                self._mark_finished(seq, "abort")
                self._end_batch_if_done()
                return self.make_output(seq, [])
        for seq in self._waiting:
            if seq.request_id == request_id:
                self._waiting.remove(seq)
                self._mark_finished(seq, "abort")
                return self.make_output(seq, [])
        return None

    @torch.inference_mode()
    def step(self) -> list[RequestOutput]:
        t0 = time.perf_counter()
        if not self._batch:
            if not self._waiting:
                return []
            self._start_batch(t0)
        if not self._prefilled:
            return self._prefill(t0)
        return self._decode(t0)

    # ---- phases ---------------------------------------------------------------------------

    def _prefill(self, t0: float) -> list[RequestOutput]:
        batch = self._batch
        lens = [s.num_prompt_tokens for s in batch]
        t = max(lens)
        ids = [
            s.prompt_token_ids + [PAD_TOKEN_ID] * (t - n) for s, n in zip(batch, lens, strict=True)
        ]
        input_ids = torch.tensor(ids, device=self.device)
        positions = torch.arange(t, device=self.device)[None].expand(len(batch), t)
        last = torch.tensor([n - 1 for n in lens], device=self.device)
        assert self._cache is not None
        self._cache.prepare(positions, kv_len=t)
        t1 = time.perf_counter()

        logits = self.model(input_ids, positions, self._cache, logits_indices=last)
        tokens = sample(logits, [s.params for s in batch], [s.generator for s in batch]).tolist()
        t2 = time.perf_counter()

        self._prefilled = True
        outs = [
            self.make_output(s, self._append_token(s, tok, t2))
            for s, tok in zip(batch, tokens, strict=True)
        ]
        self._end_batch_if_done()
        self._update_kv_gauges()
        t3 = time.perf_counter()
        useful = sum(lens)
        self.stats.record_step(
            StepStats(
                "prefill",
                len(batch),
                useful,
                t1 - t0,
                t2 - t1,
                t3 - t2,
                wasted_tokens=len(batch) * t - useful,
            )
        )
        return outs

    def _decode(self, t0: float) -> list[RequestOutput]:
        batch = self._batch
        # Each row feeds its newest token at its own position (rows have different lengths).
        # A finished row keeps re-feeding its last token at a frozen position: the batch has a
        # fixed shape, so the row is computed anyway and its result thrown away.
        pos = [s.num_tokens - 1 for s in batch]
        input_ids = torch.tensor([[s.last_token_id] for s in batch], device=self.device)
        positions = torch.tensor(pos, device=self.device)[:, None]
        alive = [i for i, s in enumerate(batch) if not s.is_finished]
        assert self._cache is not None
        self._cache.prepare(positions, kv_len=max(pos) + 1)
        logits_idx = torch.zeros(len(batch), dtype=torch.long, device=self.device)
        t1 = time.perf_counter()

        logits = self.model(input_ids, positions, self._cache, logits_indices=logits_idx)
        live = [batch[i] for i in alive]
        tokens = sample(logits[alive], [s.params for s in live], [s.generator for s in live])
        tokens = tokens.tolist()  # GPU sync
        t2 = time.perf_counter()

        outs = [
            self.make_output(s, self._append_token(s, tok, t2))
            for s, tok in zip(live, tokens, strict=True)
        ]
        self._end_batch_if_done()
        self._update_kv_gauges()
        t3 = time.perf_counter()
        self.stats.record_step(
            StepStats(
                "decode",
                len(live),
                len(live),
                t1 - t0,
                t2 - t1,
                t3 - t2,
                wasted_tokens=len(batch) - len(live),
            )
        )
        return outs

    # ---- internals ------------------------------------------------------------------------

    def _start_batch(self, now: float) -> None:
        n = min(self.max_batch_size, len(self._waiting))
        self._batch = [self._waiting.popleft() for _ in range(n)]
        for s in self._batch:
            s.status = SequenceStatus.RUNNING
            s.first_scheduled_time = now
        # Worst case any row can reach; all rows share the slab's length.
        slots = max(s.num_prompt_tokens + s.params.max_tokens for s in self._batch)
        self._cache = ContiguousKVCache(self.model.args, n, slots, self.device, self.dtype)
        self._prefilled = False
        self.stats.note_running(n)
        self._update_kv_gauges()

    def _end_batch_if_done(self) -> None:
        if self._batch and all(s.is_finished for s in self._batch):
            self._batch = []
            self._cache = None
            self._prefilled = False
            self._update_kv_gauges()

    def _update_kv_gauges(self) -> None:
        if self._cache is None:
            self.stats.set_kv(0, 0)
            return
        # "Used" counts only K/V that live requests still need; finished rows' slots are
        # still reserved (the slab can't shrink) but hold nothing anyone will read.
        live_tokens = sum(s.num_tokens - 1 for s in self._batch if not s.is_finished)
        used = live_tokens * self.kv_bytes_per_token if self._prefilled else 0
        self.stats.set_kv(used, self._cache.nbytes)
