import torch

from promptshield.data import Vocab, collate, set_seed
from promptshield.model_bag import BagClassifier


def test_shapes_and_finite_gradients(raw):
    rows = raw[0][:8]
    v = Vocab.build([r["text"] for r in rows])
    ids, offsets, y = collate(rows, v)
    model = BagClassifier(len(v), 16)
    logits = model(ids, offsets)
    assert logits.shape == (8, 2)
    loss = torch.nn.CrossEntropyLoss()(logits, y)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_overfits_tiny_fixture(raw):
    set_seed(0)
    rows = raw[0][:12]
    v = Vocab.build([r["text"] for r in rows])
    ids, offsets, y = collate(rows, v)
    model = BagClassifier(len(v), 16)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(100):
        opt.zero_grad()
        loss = torch.nn.CrossEntropyLoss()(model(ids, offsets), y)
        loss.backward()
        opt.step()
    assert loss.item() < 0.05
    assert (model(ids, offsets).argmax(1) == y).all()
