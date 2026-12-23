import torch

from nawah.model import Config, Nawah
from nawah.quantize import dequantize, pack, quantize, unpack


def test_error_is_at_most_half_a_step():
    weight = torch.randn(20, 50)
    values, scale = quantize(weight)
    assert ((dequantize(values, scale) - weight).abs() <= scale / 2 + 1e-6).all()


def test_zero_rows_are_safe():
    values, scale = quantize(torch.zeros(2, 4))
    assert dequantize(values, scale).equal(torch.zeros(2, 4))


def test_packed_model_is_smaller_and_loads():
    model = Nawah(Config(vocab_size=300, context=8, width=64, layers=1, heads=2))
    state = model.state_dict()
    packed = pack(state)

    def size(d):
        return sum(t.numel() * t.element_size() for t in d.values())

    assert size(packed) < size(state) * 0.35
    model.load_state_dict(unpack(packed))
