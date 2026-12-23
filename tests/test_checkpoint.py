import pytest
import torch

from nawah.checkpoint import load, save
from nawah.model import Config, Nawah
from nawah.tokenizer import Tokenizer

CONFIG = Config(vocab_size=257, context=16, width=16, layers=1, heads=2)


def test_round_trip(tmp_path):
    model = Nawah(CONFIG).eval()
    save(tmp_path, model, Tokenizer([]))
    again, _ = load(tmp_path)
    ids = torch.randint(0, 257, (1, 8))
    assert torch.equal(model(ids)[0], again(ids)[0])


def test_mismatched_tokenizer_is_refused(tmp_path):
    save(tmp_path, Nawah(CONFIG), Tokenizer([(97, 98)]))
    with pytest.raises(ValueError, match="belong"):
        load(tmp_path)


def test_int8_round_trip_is_close(tmp_path):
    model = Nawah(CONFIG).eval()
    save(tmp_path, model, Tokenizer([]), int8=True)
    again, _ = load(tmp_path)
    ids = torch.randint(0, 257, (1, 8))
    assert torch.allclose(model(ids)[0], again(ids)[0], atol=0.01)
