"""KV caches.

Why a KV cache at all: in autoregressive decoding, token t attends to the keys and values
of tokens 0..t. Those K/V never change once computed (causal attention + RoPE applied at
write time), so we store them instead of recomputing the whole prefix every step. This turns
each decode step from O(t) layer work into O(1) layer work plus O(t) attention reads.

This file currently holds the *contiguous* cache: one [max_len] slab per sequence, reserved
up front. Its weakness is the point of milestone 4: a request that might generate 4096 tokens
reserves all 4096 slots even if it stops after 20, so memory, not compute, caps the
number of concurrent requests. The paged cache will replace the slab with fixed-size blocks.
"""

from __future__ import annotations

import torch

from engine.model import ModelArgs


class ContiguousKVCache:
    """K and V stored as [num_layers, batch, max_len, num_kv_heads, head_dim].

    Slot `p` of row `b` holds the K/V of the token at position `p` of sequence `b`, so the
    position *is* the storage index. This is the simplest possible layout.

    Per forward pass:
        cache.prepare(positions, kv_len)   # once, before the model runs
        model(input_ids, positions, cache) # each layer calls cache.update(...)

    `kv_len` (the number of valid slots after this step) is passed in from the caller, which
    tracks sequence lengths on the CPU. Deriving it from `positions.max().item()` would force
    a GPU->CPU sync every step, stalling the pipeline. Keep bookkeeping on the host.
    """

    def __init__(
        self,
        args: ModelArgs,
        batch_size: int,
        max_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        shape = (args.num_layers, batch_size, max_len, args.num_kv_heads, args.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.max_len = max_len
        self.device = device
        self._positions: torch.Tensor | None = None
        self._rows: torch.Tensor | None = None
        self._kv_len = 0
        self._mask: torch.Tensor | None = None

    @property
    def nbytes(self) -> int:
        return self.k.numel() * self.k.element_size() * 2

    def prepare(self, positions: torch.Tensor, kv_len: int) -> None:
        """positions: [B, T] where this step's tokens go. kv_len: slots to attend over."""
        if kv_len > self.max_len:
            raise ValueError(f"sequence length {kv_len} exceeds cache max_len {self.max_len}")
        b, t = positions.shape
        self._positions = positions
        self._rows = torch.arange(b, device=self.device)[:, None].expand(b, t)
        self._kv_len = kv_len
        key_pos = torch.arange(kv_len, device=self.device)
        # Causal mask expressed with absolute positions: query at position p sees keys at
        # positions <= p. Slots beyond a row's own length are therefore never visible, so
        # stale data in unused slots can't leak into attention.
        self._mask = (key_pos[None, None, :] <= positions[:, :, None])[:, None]  # [B,1,T,S]

    @property
    def attn_mask(self) -> torch.Tensor:
        assert self._mask is not None, "prepare() not called"
        return self._mask

    def update(
        self, layer: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._positions is not None and self._rows is not None
        # Scatter: token (b, t) -> slot (b, positions[b, t]).
        self.k[layer][self._rows, self._positions] = k
        self.v[layer][self._rows, self._positions] = v
        return self.k[layer, :, : self._kv_len], self.v[layer, :, : self._kv_len]
