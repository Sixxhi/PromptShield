"""Train Model A with a plain PyTorch loop and save a self-contained artifact."""
import json
import platform
from functools import partial
from pathlib import Path

import numpy as np
import sklearn
import torch
from torch.utils.data import DataLoader

from . import __version__
from .data import MAX_TOKENS, SEED, Vocab, collate, set_seed, truncation_rate
from .evaluate import choose_threshold, metrics_at
from .model_bag import BagClassifier


def make_loader(rows, vocab, batch_size, shuffle, seed=SEED):
    g = torch.Generator().manual_seed(seed)  # seeded shuffling
    return DataLoader(rows, batch_size=batch_size, shuffle=shuffle, generator=g,
                      collate_fn=partial(collate, vocab=vocab))


@torch.no_grad()
def predict_scores(model, loader, device):
    model.eval()
    scores, labels = [], []
    for ids, offsets, y in loader:
        logits = model(ids.to(device), offsets.to(device))
        scores.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
        labels.extend(y.tolist())
    return np.array(labels), np.array(scores)


def train_bag(train, val, out_dir, dim=64, epochs=30, lr=5e-3, batch_size=32,
              patience=5, seed=SEED, split_id="unknown"):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = Vocab.build([r["text"] for r in train])  # training rows only
    model = BagClassifier(len(vocab), dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()  # takes raw logits + integer labels [B]
    train_loader = make_loader(train, vocab, batch_size, shuffle=True, seed=seed)
    val_loader = make_loader(val, vocab, batch_size, shuffle=False)
    best_ap, best_state, history, bad_epochs = -1.0, None, [], 0
    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        for ids, offsets, y in train_loader:
            ids, offsets, y = ids.to(device), offsets.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(ids, offsets)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)  # weight by batch size
            count += len(y)
        yv, sv = predict_scores(model, val_loader, device)
        ap = metrics_at(yv, sv, 0.5)["average_precision"]  # selection criterion: validation AP
        history.append({"epoch": epoch, "train_loss": total / count, "val_ap": ap})
        if ap > best_ap:
            best_ap, bad_epochs = ap, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    model.load_state_dict(best_state)
    yv, sv = predict_scores(model, val_loader, device)
    threshold = choose_threshold(yv, sv)  # validation only
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out / "model.pt")
    (out / "vocab.json").write_text(json.dumps(vocab.itos, ensure_ascii=False))
    config = {
        "model_version": f"bag-{__version__}", "architecture": "BagClassifier",
        "vocab_size": len(vocab), "dim": dim, "max_tokens": MAX_TOKENS,
        "tokenizer": "NFKC+lowercase, regex \\w+|[^\\w\\s], first max_tokens kept",
        "threshold": threshold, "threshold_rule": "max validation F1, tie -> higher threshold",
        "selection": "best validation average precision", "split_id": split_id,
        "seed": seed, "lr": lr, "batch_size": batch_size, "epochs_run": len(history),
        "train_truncation_rate": truncation_rate(train),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "sklearn": sklearn.__version__, "numpy": np.__version__},
        "device": str(device),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    (out / "history.json").write_text(json.dumps(history, indent=2))
    return config, metrics_at(yv, sv, threshold)
