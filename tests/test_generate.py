import pytest
import torch

from nawah.generate import complete, filter_logits, stream
from nawah.model import Config, Nawah
from nawah.tokenizer import END, Tokenizer

TOK = Tokenizer([])


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return Nawah(Config(vocab_size=257, context=16, width=16, layers=2, heads=2))


def test_top_k_and_top_p():
    logits = torch.tensor([3.0, 2.0, 1.0, 0.0])
    assert filter_logits(logits, top_k=2).isfinite().tolist() == [True, True, False, False]
    assert filter_logits(logits, top_p=0.01).isfinite().tolist() == [True, False, False, False]
    assert filter_logits(logits.flip(0), top_p=0.7).isfinite().tolist() == [
        False,
        False,
        True,
        True,
    ]


def test_same_seed_same_text(model):
    assert complete(model, TOK, "a", seed=3) == complete(model, TOK, "a", seed=3)


def test_can_run_past_the_context(model):
    torch.nn.init.normal_(model.embed.weight, std=0.02)
    ids = list(stream(model, TOK, "abc", max_tokens=60, seed=1))
    assert len(ids) <= 60
    assert END not in ids


def test_long_prompt_is_trimmed(model):
    assert complete(model, TOK, "a" * 100, max_tokens=2, seed=0).startswith("a" * 100)


@pytest.mark.parametrize("bad", [{"temperature": -1}, {"top_p": 0}, {"top_k": -2}])
def test_bad_settings(model, bad):
    with pytest.raises(ValueError, match="range"):
        complete(model, TOK, "a", **bad)


def test_greedy_matches_full_recomputation(model):
    ids = [END, 97, 98]
    expected = []
    for _ in range(8):
        token = int(model.eval()(torch.tensor([ids]))[0][0, -1].argmax())
        if token == END:
            break
        expected.append(token)
        ids.append(token)
    assert list(stream(model, TOK, "ab", max_tokens=8, temperature=0)) == expected
