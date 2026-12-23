import json

import numpy as np
import torch

from nawah.data import batch, encode_documents, read_articles, split_articles, split_of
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
