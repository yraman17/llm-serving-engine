"""Our own Qwen2 / Llama-family decoder forward pass.

Architecture per layer (pre-norm residual block):

    x = x + Attention(RMSNorm(x))      # GQA attention with RoPE
    x = x + MLP(RMSNorm(x))            # SwiGLU: down(silu(gate(x)) * up(x))

followed by a final RMSNorm and the LM head (which, for Qwen2.5-0.5B, *is* the token
embedding matrix: tie_word_embeddings=True).

Differences from vanilla Llama that we must reproduce exactly to match Hugging Face:
  * q/k/v projections have a bias (o_proj does not).
  * rope_theta = 1e6 instead of 1e4.
  * RoPE uses the "rotate_half" layout: dimension i pairs with i + head_dim/2, NOT with
    i+1 (the interleaved layout of the original Meta checkpoints).

The model knows nothing about how the KV cache is laid out. Attention calls
`kv_cache.update(layer, k, v)` and gets back the keys/values to attend over; the mask comes
from `kv_cache.prepare(...)`. That seam is what lets milestone 4 swap a contiguous cache for
a paged one without touching this file.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class ModelArgs:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool
    attention_bias: bool

    @classmethod
    def from_hf_config(cls, cfg: dict[str, Any]) -> ModelArgs:
        if cfg.get("rope_scaling"):
            raise NotImplementedError(f"rope_scaling not supported: {cfg['rope_scaling']}")
        if cfg.get("use_sliding_window"):
            raise NotImplementedError("sliding-window attention not supported")
        if cfg.get("hidden_act", "silu") != "silu":
            raise NotImplementedError(f"activation {cfg['hidden_act']} not supported")
        num_heads = cfg["num_attention_heads"]
        return cls(
            vocab_size=cfg["vocab_size"],
            hidden_size=cfg["hidden_size"],
            intermediate_size=cfg["intermediate_size"],
            num_layers=cfg["num_hidden_layers"],
            num_heads=num_heads,
            num_kv_heads=cfg.get("num_key_value_heads", num_heads),
            head_dim=cfg.get("head_dim") or cfg["hidden_size"] // num_heads,
            rms_norm_eps=cfg["rms_norm_eps"],
            rope_theta=cfg.get("rope_theta", 10000.0),
            max_position_embeddings=cfg["max_position_embeddings"],
            tie_word_embeddings=cfg.get("tie_word_embeddings", False),
            # Qwen2 always has qkv bias; Llama configs spell it "attention_bias".
            attention_bias=cfg.get("attention_bias", cfg.get("model_type") == "qwen2"),
        )

    def kv_bytes_per_token(self, dtype: torch.dtype) -> int:
        """Bytes of KV cache one token occupies across all layers (K and V)."""
        elem = torch.tensor([], dtype=dtype).element_size()
        return self.num_layers * 2 * self.num_kv_heads * self.head_dim * elem


class KVCacheLike(Protocol):
    """What the model needs from a KV cache. Implemented in engine/kv_cache.py."""

    def update(
        self, layer: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Store this step's k/v ([B, T, Hkv, D]) and return all keys/values to attend
        over, as [B, S, Hkv, D]."""
        ...

    @property
    def attn_mask(self) -> torch.Tensor:
        """Boolean [B, 1, T, S] mask, True = query may attend to key."""
        ...


# --------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """y = x / sqrt(mean(x^2) + eps) * weight, computed in float32 like the reference.

    Unlike LayerNorm there is no mean subtraction and no bias. Doing the reduction in fp32
    matters: in bf16 the sum of 896 squares loses enough precision to shift logits.
    """

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(in_dtype)


class RotaryEmbedding:
    """Rotary position embedding (RoPE).

    Each pair of dimensions (i, i + D/2) of q and k is rotated by angle pos * theta^(-2i/D).
    The dot product q·k then depends only on the *relative* distance between positions,
    which is why we can cache k after rotating it: a cached key never needs updating.

    Plain object, not an nn.Module: it has no learned weights, and keeping inv_freq out of
    the state dict lets us build the model on the meta device and load weights by assignment.
    """

    def __init__(self, head_dim: int, theta: float, device: torch.device) -> None:
        exponent = torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim
        self.inv_freq = (1.0 / (theta**exponent)).to(device)  # [D/2], float32

    def cos_sin(self, positions: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
        # positions: [B, T] int64 -> cos/sin: [B, T, D], computed in fp32 then cast.
        freqs = positions[..., None].float() * self.inv_freq  # [B, T, D/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # rotate_half layout
        return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, T, H, D]; cos/sin: [B, T, D] -> broadcast over heads.
    cos, sin = cos[:, :, None, :], sin[:, :, None, :]
    return x * cos + _rotate_half(x) * sin


class Attention(nn.Module):
    """Grouped-query attention: 14 query heads share 2 key/value heads (7 queries per KV).

    GQA is the reason the KV cache is small: we cache 2 heads per layer, not 14.
    """

    def __init__(self, args: ModelArgs, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = args.num_heads
        self.num_kv_heads = args.num_kv_heads
        self.head_dim = args.head_dim
        h, d = args.hidden_size, args.head_dim
        self.q_proj = nn.Linear(h, args.num_heads * d, bias=args.attention_bias)
        self.k_proj = nn.Linear(h, args.num_kv_heads * d, bias=args.attention_bias)
        self.v_proj = nn.Linear(h, args.num_kv_heads * d, bias=args.attention_bias)
        self.o_proj = nn.Linear(args.num_heads * d, h, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCacheLike | None,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(b, t, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(b, t, self.num_kv_heads, self.head_dim)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if kv_cache is not None:
            # Writes this step's k/v into the cache and returns the full history.
            k, v = kv_cache.update(self.layer_idx, k, v)

        # SDPA wants [B, heads, seq, D]. enable_gqa lets 2 KV heads serve 14 query heads
        # without materializing 7 copies of each (no repeat_interleave).
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=mask,
            enable_gqa=self.num_kv_heads != self.num_heads,
        )  # scale defaults to 1/sqrt(head_dim)
        return self.o_proj(out.transpose(1, 2).reshape(b, t, self.num_heads * self.head_dim))


class MLP(nn.Module):
    """SwiGLU feed-forward: down(silu(gate(x)) * up(x)). Holds about 2/3 of the
    non-embedding parameters, so it dominates the FLOPs in prefill."""

    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.up_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.down_proj = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(args.hidden_size, args.rms_norm_eps)
        self.self_attn = Attention(args, layer_idx)
        self.post_attention_layernorm = RMSNorm(args.hidden_size, args.rms_norm_eps)
        self.mlp = MLP(args)

    def forward(self, x, cos, sin, kv_cache, mask):  # type: ignore[no-untyped-def]
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, kv_cache, mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen2Model(nn.Module):
    """The transformer stack (embedding -> layers -> final norm). Names match HF's
    `model.*` keys so the checkpoint loads without renaming."""

    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(args, i) for i in range(args.num_layers))
        self.norm = RMSNorm(args.hidden_size, args.rms_norm_eps)


class CausalLM(nn.Module):
    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.args = args
        self.model = Qwen2Model(args)
        self.lm_head = (
            None
            if args.tie_word_embeddings
            else nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        )
        self.rope: RotaryEmbedding | None = None  # created by init_buffers() after loading

    def init_buffers(self, device: torch.device) -> None:
        self.rope = RotaryEmbedding(self.args.head_dim, self.args.rope_theta, device)

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: KVCacheLike | None = None,
        logits_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        input_ids:      [B, T] token ids for *this step* (whole prompt for prefill, 1 for decode)
        positions:      [B, T] absolute position of each token in its sequence
        kv_cache:       None = no cache (attend only within input_ids, causally)
        logits_indices: [B] index into T per row -> returns [B, V]. None -> all, [B, T, V].
                        Generation only needs the last token's logits; projecting every prompt
                        token onto the 151,936-token vocabulary would be wasted work.
        Returns float32 logits.
        """
        assert self.rope is not None, "call init_buffers() first"
        x = self.model.embed_tokens(input_ids)
        cos, sin = self.rope.cos_sin(positions, x.dtype)

        if kv_cache is not None:
            mask = kv_cache.attn_mask
        else:
            # Causal by position: key j is visible to query i iff pos_j <= pos_i.
            mask = (positions[:, None, :] <= positions[:, :, None])[:, None]

        for layer in self.model.layers:
            x = layer(x, cos, sin, kv_cache, mask)
        x = self.model.norm(x)

        if logits_indices is not None:
            rows = torch.arange(x.shape[0], device=x.device)
            x = x[rows, logits_indices.to(x.device)]  # [B, H]
        weight = self.model.embed_tokens.weight if self.lm_head is None else self.lm_head.weight
        return F.linear(x, weight).float()
