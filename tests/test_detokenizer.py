from __future__ import annotations

import random

import pytest

from engine.detokenizer import REPLACEMENT_CHAR, IncrementalDetokenizer
from engine.tokenizer import Tokenizer
from engine.weights import download
from tests.conftest import MODEL_NAME


@pytest.fixture(scope="module")
def tok() -> Tokenizer:
    return Tokenizer(download(MODEL_NAME, tokenizer_only=True))


def _stream(tok: Tokenizer, ids: list[int]) -> tuple[str, list[str]]:
    d = IncrementalDetokenizer(tok)
    deltas = [d.add([i]) for i in ids]
    tail = d.flush()
    return "".join(deltas) + tail, deltas


def test_multibyte_characters_are_held_back_not_garbled(tok: Tokenizer) -> None:
    text = "Emoji 😀🎉 and 中文字符 and ñ."
    ids = tok.encode(text)
    streamed, deltas = _stream(tok, ids)
    assert streamed == text
    assert not any(REPLACEMENT_CHAR in d for d in deltas)
    # Byte-level BPE really does split these characters across tokens, so some steps must
    # have produced no text. Otherwise this test wouldn't be exercising the hold-back path.
    assert "" in deltas


@pytest.mark.parametrize("seed", range(5))
def test_random_token_streams_match_full_decode(tok: Tokenizer, seed: int) -> None:
    rng = random.Random(seed)
    ids = [rng.randrange(0, 151_643) for _ in range(300)]
    streamed, _ = _stream(tok, ids)
    assert streamed == tok.decode(ids)


def test_special_tokens_are_skipped(tok: Tokenizer) -> None:
    ids = tok.encode("Hi") + [151645] + tok.encode(" there")  # <|im_end|> in the middle
    streamed, _ = _stream(tok, ids)
    assert streamed == "Hi there"
