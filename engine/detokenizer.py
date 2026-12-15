"""Incremental detokenization for streaming.

Streaming must turn each new token into new *text*, but tokens don't map 1:1 onto text:

  * Byte-level BPE (Qwen, GPT) can split one UTF-8 character across tokens. "😀" is 4
    bytes, which may be 2-3 tokens. Decoding a partial character yields U+FFFD (the
    replacement character), so emitting it would show garbage to the user.
  * Some tokenizers (SentencePiece) decide spacing based on neighbouring tokens, so decoding a
    token on its own can differ from decoding it in context.

The algorithm (the same idea vLLM uses) keeps two offsets into the token list:

    tokens:  [ ... already emitted ... | prefix window | new, not yet emitted ]
                                       ^prefix_offset   ^read_offset

Each step decodes the prefix window with and without the new tokens. The difference is the
new text. If it ends in U+FFFD the character is incomplete, so we emit nothing and wait for
more tokens. The window keeps per-token work O(1) instead of re-decoding the whole output.
"""

from __future__ import annotations

from typing import Protocol

REPLACEMENT_CHAR = "�"


class _Decoder(Protocol):
    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str: ...


class IncrementalDetokenizer:
    def __init__(self, tokenizer: _Decoder, skip_special_tokens: bool = True) -> None:
        self._tok = tokenizer
        self._skip = skip_special_tokens
        self._ids: list[int] = []
        self._prefix_offset = 0
        self._read_offset = 0

    def add(self, new_ids: list[int]) -> str:
        """Append tokens; return the newly completed text (possibly empty)."""
        self._ids.extend(new_ids)
        prefix = self._decode(self._ids[self._prefix_offset : self._read_offset])
        full = self._decode(self._ids[self._prefix_offset :])
        if len(full) > len(prefix) and not full.endswith(REPLACEMENT_CHAR):
            self._prefix_offset = self._read_offset
            self._read_offset = len(self._ids)
            return full[len(prefix) :]
        return ""

    def flush(self) -> str:
        """At end of generation, emit whatever is pending, even if it is an incomplete
        character: the model really did produce those bytes."""
        prefix = self._decode(self._ids[self._prefix_offset : self._read_offset])
        full = self._decode(self._ids[self._prefix_offset :])
        self._prefix_offset = self._read_offset = len(self._ids)
        return full[len(prefix) :]

    def _decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=self._skip) if ids else ""
