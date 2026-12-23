import pytest
import torch

from nawah.model import Config, Nawah
from nawah.speculative import greedy, propose
from nawah.tokenizer import Tokenizer


def test_proposal_uses_the_latest_match():
    assert propose([1, 2, 3, 9, 1, 2, 4, 5, 1, 2], match=2, length=2) == [4, 5]
    assert propose([1, 2, 3], match=2, length=2) == []


@pytest.mark.parametrize("seed", range(6))
def test_output_is_identical_to_plain_greedy(seed):
    torch.manual_seed(seed)
    model = Nawah(Config(vocab_size=257, context=96, width=16, layers=2, heads=2))
    plain, slow = greedy(model, Tokenizer([]), "abcabcab", max_tokens=60, guess=0)
    fast, calls = greedy(model, Tokenizer([]), "abcabcab", max_tokens=60, guess=8)
    assert fast == plain
    assert calls <= slow


def test_context_is_never_exceeded():
    model = Nawah(Config(vocab_size=257, context=20, width=16, layers=1, heads=2))
    assert len(greedy(model, Tokenizer([]), "a" * 15, max_tokens=99)[0]) <= 4
    with pytest.raises(ValueError, match="context"):
        greedy(model, Tokenizer([]), "a" * 30)
