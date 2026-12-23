import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from nawah.evaluate import report, total_nats
from nawah.model import Config, Nawah

CONFIG = Config(vocab_size=50, context=16, width=16, layers=1, heads=2)


@pytest.mark.parametrize("length", [5, 17, 18, 25, 100, 101])
def test_every_token_is_scored_exactly_once(length):
    model = Nawah(CONFIG)
    torch.nn.init.zeros_(model.embed.weight)  # Uniform output, so each token costs log(50).
    ids = np.zeros(length, dtype=np.uint16)
    assert total_nats(model, ids, 4) == pytest.approx((length - 1) * math.log(50), rel=1e-5)


def test_matches_a_plain_loss_inside_one_window():
    model = Nawah(CONFIG).eval()
    ids = torch.randint(0, 50, (17,))
    plain = F.cross_entropy(model(ids[None, :-1])[0][0], ids[1:], reduction="sum")
    assert total_nats(model, ids.numpy()) == pytest.approx(plain.item(), rel=1e-5)


def test_report():
    assert report(math.log(8) * 10, 10, 15) == {"perplexity": 8.0, "bits_per_byte": 2.0}
