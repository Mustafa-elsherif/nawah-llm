import pytest
import torch

from nawah.model import Config, Nawah, rotary_angles, rotate

SMALL = Config(vocab_size=64, context=32, width=32, layers=2, heads=4, dropout=0.0)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return Nawah(SMALL).eval()


def test_future_tokens_cannot_change_the_past(model):
    a = torch.randint(0, 64, (1, 16))
    b = a.clone()
    b[0, 10:] = torch.randint(0, 64, (6,))
    x, y = model(a)[0], model(b)[0]
    assert torch.allclose(x[:, :10], y[:, :10], atol=1e-5)
    assert not torch.allclose(x[:, 10:], y[:, 10:], atol=1e-3)


@pytest.mark.parametrize("split", [[1] * 12, [5, 7], [1, 10, 1]])
def test_cache_gives_the_same_answer_as_a_full_pass(model, split):
    ids = torch.randint(0, 64, (2, 12))
    cache, parts = None, []
    for piece in ids.split(split, dim=1):
        logits, cache = model(piece, cache)
        parts.append(logits)
    assert torch.allclose(torch.cat(parts, 1), model(ids)[0], atol=1e-5)


def test_rotation_keeps_length_and_depends_on_distance_only():
    angles = rotary_angles(8, 20)
    q, k = torch.randn(8), torch.randn(8)
    assert torch.allclose(rotate(q, angles[7]).norm(), q.norm())
    near = rotate(q, angles[3]) @ rotate(k, angles[5])
    far = rotate(q, angles[13]) @ rotate(k, angles[15])
    assert torch.allclose(near, far, atol=1e-5)


def test_untrained_loss_is_close_to_uniform(model):
    ids = torch.randint(0, 64, (8, 32))
    assert model.loss(ids, ids.roll(-1, 1)).item() == pytest.approx(4.16, abs=0.2)


def test_can_memorise_one_batch():
    torch.manual_seed(0)
    model = Nawah(SMALL)
    ids = torch.randint(0, 64, (2, 17))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(150):
        optimizer.zero_grad()
        loss = model.loss(ids[:, :-1], ids[:, 1:])
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.1


def test_limits_are_checked(model):
    with pytest.raises(ValueError, match="longer"):
        model(torch.zeros(1, 33, dtype=torch.long))
    with pytest.raises(ValueError, match="heads"):
        Config(width=30, heads=4)
