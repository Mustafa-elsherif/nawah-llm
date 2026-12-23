import math

import pytest

from nawah.ngram import KneserNey

IDS = [1, 2, 3, 1, 2, 4, 1, 2, 3, 0]


@pytest.mark.parametrize("context", [(), (2,), (1, 2), (4, 4), (9, 2)])
def test_probabilities_sum_to_one(context):
    model = KneserNey(3, 6).fit(IDS)
    assert sum(model.probability(context, t) for t in range(6)) == pytest.approx(1.0)


def test_frequent_continuation_wins():
    model = KneserNey(3, 6).fit(IDS)
    assert model.probability((1, 2), 3) > model.probability((1, 2), 4) > 0


def test_seen_text_costs_less_than_uniform():
    model = KneserNey(3, 6).fit(IDS)
    assert model.total_nats(IDS) < (len(IDS) - 1) * math.log(6)
