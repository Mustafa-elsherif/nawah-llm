import random

import pytest

from nawah.tokenizer import END, Tokenizer

TEXT = ["كتب الكاتب كتابا في المكتبة. " * 20, "القاهرة عاصمة مصر، 2026! " * 20]


@pytest.fixture(scope="module")
def tok():
    return Tokenizer.train(TEXT, 320)


@pytest.mark.parametrize(
    "text",
    ["كَتَبَ الولدُ", "Hello, world_1", "  سطر\n\nجديد  ", "🙂 日本", "", "__a__ 12 ـ", "\t\x00"],
)
def test_round_trip_is_exact(tok, text):
    assert tok.decode(tok.encode(text)) == text


def test_random_unicode_round_trip(tok):
    rng = random.Random(0)
    for _ in range(300):
        text = "".join(
            chr(rng.choice([rng.randrange(0xD800), rng.randrange(0xE000, 0x11000)]))
            for _ in range(12)
        )
        assert tok.decode(tok.encode(text)) == text


def test_training_text_gets_shorter(tok):
    assert len(tok.encode(TEXT[0])) < len(TEXT[0].encode()) / 3


def test_first_merge_is_the_most_common_pair():
    assert Tokenizer.train(["ababab ab"], 258).merges == [(97, 98)]


def test_text_cannot_produce_the_document_separator(tok):
    assert END not in tok.encode("<|end|> \x00 256")


def test_save_and_load(tok, tmp_path):
    tok.save(tmp_path / "t.json")
    assert Tokenizer.load(tmp_path / "t.json").encode(TEXT[1]) == tok.encode(TEXT[1])


def test_bad_merges_are_refused():
    with pytest.raises(ValueError, match="does not exist"):
        Tokenizer([(9999, 1)])
    with pytest.raises(ValueError, match="at least"):
        Tokenizer.train(["a"], 10)
