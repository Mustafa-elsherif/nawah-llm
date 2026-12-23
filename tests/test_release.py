"""The shipped model must load and write Arabic."""

from pathlib import Path

import pytest

from nawah.checkpoint import load
from nawah.data import encode_documents
from nawah.evaluate import total_nats
from nawah.generate import complete

FOLDER = Path(__file__).resolve().parent.parent / "model"


@pytest.fixture(scope="module")
def shipped():
    return load(FOLDER)


def test_text_is_repeatable_and_arabic(shipped):
    first = complete(*shipped, "تقع المدينة", max_tokens=30, seed=1)
    assert first == complete(*shipped, "تقع المدينة", max_tokens=30, seed=1)
    letters = [c for c in first if c.isalpha()]
    assert sum("\u0600" <= c <= "\u06ff" for c in letters) > 0.9 * len(letters)


def test_real_word_order_is_more_likely_than_shuffled(shipped):
    model, tokenizer = shipped

    def cost(text):
        ids = encode_documents(tokenizer, [text])
        return total_nats(model, ids) / (len(ids) - 1)

    assert cost("تقع المدينة في شمال البلاد") < cost("شمال في البلاد المدينة تقع")
