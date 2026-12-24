import json

import numpy as np
import pytest
import torch

from nawah.data import (
    batch,
    encode_documents,
    read_articles,
    read_chronicles,
    split_articles,
    split_of,
)
from nawah.tokenizer import END, Tokenizer


def test_repeated_passages_are_dropped(tmp_path):
    paragraphs = [{"context": "نص  أول"}, {"context": "نص أول"}]
    path = tmp_path / "a.json"
    path.write_text(json.dumps({"data": [{"title": "ع", "paragraphs": paragraphs}]}))
    assert read_articles([path, path]) == {"ع": ["نص أول"]}


def test_an_article_stays_in_one_split():
    articles = {f"مقال {i}": [f"{i} أ", f"{i} ب"] for i in range(400)}
    splits = split_articles(articles)
    assert sum(map(len, splits.values())) == 800
    assert all(v in splits[split_of(t)] for t, texts in articles.items() for v in texts)
    assert 0.84 < len(splits["train"]) / 800 < 0.95


def test_documents_are_separated():
    ids = encode_documents(Tokenizer([]), ["a", "b"])
    assert ids.tolist() == [END, 97, END, 98, END]


def test_targets_are_inputs_shifted_by_one():
    x, y = batch(np.arange(100, dtype=np.uint16), 4, 10, torch.Generator().manual_seed(0))
    assert torch.equal(x + 1, y)
    assert x.shape == (4, 10)


BOOK = """######OpenITI#
#META# 000.SortField :: Shamela_0000001
#META#Header#End#

# Page
### | ذكر مصر وفضلها
# قال المؤلف رحمه الله: كانت مصر PageV01P012 ذات
~~ قرى كثيرة (1) وأرض واسعة ms12 تسقيها مياه النيل.
# «2» وكان أهلها أهل زرع وضرع.
### | ثم دخلت سنة ست
# وفيها توفي القاضي، وكانت جنازته عظيمة جدا في البلد كله.
### | قصير
# لا.
"""


def test_chronicles_are_cut_at_headings_without_the_corpus_marks(tmp_path):
    (tmp_path / "khitat.txt").write_text(BOOK, encoding="utf-8")
    sections = read_chronicles(tmp_path)
    assert list(sections) == ["khitat/00000", "khitat/00001"]
    first = sections["khitat/00000"][0]
    assert first.split("\n")[0] == "ذكر مصر وفضلها"
    assert "كانت مصر ذات قرى كثيرة وأرض واسعة تسقيها مياه النيل." in first
    assert not any(mark in first for mark in ("PageV", "ms12", "(1)", "«2»", "#", "~", "|"))
    assert sections["khitat/00001"][0].startswith("ثم دخلت سنة ست\nوفيها توفي")


def test_a_file_without_the_openiti_header_is_refused(tmp_path):
    (tmp_path / "x.txt").write_text("نص عادي", encoding="utf-8")
    with pytest.raises(ValueError, match="not an OpenITI text"):
        read_chronicles(tmp_path)
