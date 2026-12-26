"""Optional stretch: fine-tune DistilBERT with a plain PyTorch loop on the SAME frozen splits.

Needs: pip install -e ".[bert]". The dataset has many German rows, so this uses the
multilingual checkpoint, not distilbert-base-uncased.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .data import read_jsonl, set_seed
from .evaluate import choose_threshold, metrics_at

MODEL_NAME = "distilbert-base-multilingual-cased"
REVISION = "45c032ab32cc946ad88a166f7cb282f58c753c2e"
MAX_LEN = 256


def _device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def truncation_counts(texts, tokenizer, max_len=MAX_LEN):
    """Count rows longer than max_len tokens. Does not return or print the texts."""
    over = 0
    lengths = []
    for text in texts:
        n = len(tokenizer(text, truncation=False, add_special_tokens=True)["input_ids"])
        lengths.append(n)
        if n > max_len:
            over += 1
    return {
        "n": len(texts),
        "max_len": max_len,
        "over_max_len": over,
        "truncation_rate": over / max(len(texts), 1),
        "max_tokens": max(lengths) if lengths else 0,
        "mean_tokens": (sum(lengths) / len(lengths)) if lengths else 0.0,
    }


def _collate(tokenizer, rows):
    enc = tokenizer(
        [r["text"] for r in rows],
        truncation=True,
        max_length=MAX_LEN,
        padding=True,
        return_tensors="pt",
    )
    enc["labels"] = torch.tensor([r["label"] for r in rows], dtype=torch.long)
    return enc


@torch.no_grad()
def _scores(model, loader, device):
    model.eval()
    ys, ss = [], []
    for batch in loader:
        labels = batch["labels"]
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits
        ss.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
        ys.extend(labels.tolist())
    return np.array(ys), np.array(ss)


def run(data_dir="data", out_dir="artifacts/bert", epochs=3, lr=2e-5, batch_size=16, seed=42):
    set_seed(seed)
    device = _device()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, revision=REVISION, num_labels=2
    ).to(device)
    data_dir = Path(data_dir)
    train = read_jsonl(data_dir / "train.jsonl")
    val = read_jsonl(data_dir / "val.jsonl")
    split_id = json.loads((data_dir / "split_manifest.json").read_text())["split_id"]
    trunc = {
        "train": truncation_counts([r["text"] for r in train], tok),
        "validation": truncation_counts([r["text"] for r in val], tok),
    }

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train, batch_size=batch_size, shuffle=True, generator=g,
        collate_fn=lambda rows: _collate(tok, rows),
    )
    val_loader = DataLoader(
        val, batch_size=64, shuffle=False, collate_fn=lambda rows: _collate(tok, rows)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    best_ap, out, history = -1.0, Path(out_dir), []
    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}  # inputs AND labels on device
            optimizer.zero_grad()
            loss = model(**batch).loss  # labels given -> model returns cross-entropy loss
            loss.backward()
            optimizer.step()
            n = int(batch["labels"].size(0))
            total += float(loss.item()) * n
            count += n
        ys, ss = _scores(model, val_loader, device)
        ap = metrics_at(ys, ss, 0.5)["average_precision"]
        history.append({"epoch": epoch, "train_loss": total / count, "val_ap": ap})
        if ap > best_ap:  # keep the epoch with the best validation AP
            best_ap = ap
            model.save_pretrained(out)  # safetensors format
            tok.save_pretrained(out)
    model = AutoModelForSequenceClassification.from_pretrained(out).to(device)
    ys, ss = _scores(model, val_loader, device)
    threshold = choose_threshold(ys, ss)
    meta = {
        "base_model": MODEL_NAME,
        "revision": REVISION,
        "max_len": MAX_LEN,
        "threshold": threshold,
        "threshold_rule": "max validation F1, tie -> higher threshold",
        "selection": "best validation AP",
        "split_id": split_id,
        "seed": seed,
        "lr": lr,
        "batch_size": batch_size,
        "epochs": epochs,
        "device": str(device),
        "truncation": trunc,
        "history": history,
        "model_version": "bert-0.1.0",
    }
    (out / "promptshield.json").write_text(json.dumps(meta, indent=2))
    return metrics_at(ys, ss, threshold), meta


class BertClassifier:
    """Load a trusted local DistilBERT artifact folder."""

    def __init__(self, artifact_dir):
        d = Path(artifact_dir)
        meta_path = d / "promptshield.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Artifact {d} is missing: promptshield.json")
        self.config = json.loads(meta_path.read_text())
        self.tokenizer = AutoTokenizer.from_pretrained(d)
        self.model = AutoModelForSequenceClassification.from_pretrained(d)
        self.model.eval()
        self.device = torch.device("cpu")
        self.model.to(self.device)

    @torch.no_grad()
    def scores(self, texts):
        if not texts:
            return []
        enc = self.tokenizer(
            list(texts),
            truncation=True,
            max_length=self.config["max_len"],
            padding=True,
            return_tensors="pt",
        )
        logits = self.model(**enc).logits
        return torch.softmax(logits, dim=1)[:, 1].tolist()

    def classify(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input must be a non-empty string")
        score = self.scores([text])[0]
        return {
            "label": "flagged" if score >= self.config["threshold"] else "benign",
            "score": round(score, 4),
            "threshold": self.config["threshold"],
            "model_version": self.config["model_version"],
        }


if __name__ == "__main__":
    metrics, meta = run()
    print(json.dumps({"validation": metrics, "threshold": meta["threshold"], "split_id": meta["split_id"]}, indent=2))
