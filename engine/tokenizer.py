"""Thin tokenizer wrapper.

Tokenization is not part of the systems story, so we use the HF tokenizer (a Rust BPE
implementation) and its chat template instead of reimplementing them. Everything past the
token ids (model, cache, scheduling, sampling) is ours.
"""

from __future__ import annotations

from pathlib import Path

from transformers import AutoTokenizer


class Tokenizer:
    def __init__(self, path: str | Path) -> None:
        self._tok = AutoTokenizer.from_pretrained(str(path))

    @property
    def vocab_size(self) -> int:
        return len(self._tok)

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def apply_chat_template(self, messages: list[dict[str, str]]) -> list[int]:
        """Render chat messages to the prompt the instruct model was trained on and append
        the assistant turn header so the model starts answering."""
        text = self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.encode(text)
