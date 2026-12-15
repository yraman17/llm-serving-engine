"""Thin tokenizer wrapper.

Tokenization isn't part of the systems story, so we use the HF tokenizer (a Rust BPE
implementation) and its chat template. Everything after token ids is ours.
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
        # clean_up_tokenization_spaces=False: the cleanup rewrites text based on
        # neighbouring characters, so decoding in pieces and all at once could disagree.
        return self._tok.decode(
            ids, skip_special_tokens=skip_special_tokens, clean_up_tokenization_spaces=False
        )

    def apply_chat_template(self, messages: list[dict[str, str]]) -> list[int]:
        """Render chat messages into the prompt format the instruct model was trained on,
        ending with the assistant-turn header so the model starts answering."""
        text = self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.encode(text)
