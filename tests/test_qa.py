import torch

from nawah.model import Config, Nawah
from nawah.qa import IGNORE, Example, encode_example, exact, pad, token_f1
from nawah.tokenizer import END, Tokenizer

TOK = Tokenizer([])
EXAMPLE = Example("مصر", "أين؟", ("هنا",))


def test_only_the_answer_is_scored():
    x, y = encode_example(TOK, EXAMPLE, 200)
    scored = [t for t in y if t != IGNORE]
    assert len(x) == len(y)
    assert TOK.decode(scored) == " هنا"
    assert scored[-1] == END


def test_long_examples_are_skipped():
    assert encode_example(TOK, EXAMPLE, 10) is None


def test_padding_does_not_change_the_loss():
    model = Nawah(Config(vocab_size=257, context=200, width=16, layers=1, heads=2)).eval()
    row = encode_example(TOK, EXAMPLE, 200)
    longer = encode_example(TOK, Example("مصر الجميلة", "أين؟", ("هنا",)), 200)
    x, y = pad([row, longer])
    y[1] = IGNORE
    assert torch.allclose(model.loss(*pad([row])), model.loss(x, y), atol=1e-5)


def test_scores():
    assert token_f1("القاهرة", ["في القاهرة"]) == 2 / 3
    assert exact("القاهِرة.", ["القاهرة"])
    assert not exact("", [""])
