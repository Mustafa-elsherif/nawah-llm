import torch

from nawah.lora import add_lora, merge_lora
from nawah.model import Config, Nawah


def make():
    torch.manual_seed(0)
    return Nawah(Config(vocab_size=40, context=16, width=32, layers=2, heads=4, dropout=0.0))


def test_new_adapters_change_nothing():
    model = make().eval()
    ids = torch.randint(0, 40, (1, 8))
    before = model(ids)[0]
    add_lora(model, 4)
    assert torch.equal(model(ids)[0], before)


def test_only_adapters_are_trained_and_merging_keeps_the_output():
    model = make()
    names = set(model.state_dict())
    ids = torch.randint(0, 40, (2, 9))
    frozen = model.embed.weight.clone()
    parameters = add_lora(model, 4)
    optimizer = torch.optim.AdamW(parameters, lr=1e-2)
    first = model.loss(ids[:, :-1], ids[:, 1:]).item()
    for _ in range(20):
        optimizer.zero_grad()
        loss = model.loss(ids[:, :-1], ids[:, 1:])
        loss.backward()
        optimizer.step()
    assert loss.item() < first
    assert torch.equal(model.embed.weight, frozen)
    model.eval()
    adapted = model(ids[:, :-1])[0]
    merge_lora(model)
    assert set(model.state_dict()) == names
    assert torch.allclose(model(ids[:, :-1])[0], adapted, atol=1e-4)
