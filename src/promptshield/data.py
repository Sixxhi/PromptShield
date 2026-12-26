"""Load, audit, deduplicate and split the data. Build the vocabulary and batches."""
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

import torch
from sklearn.model_selection import train_test_split

SEED = 42
VAL_FRACTION = 0.15
MAX_TOKENS = 256
PAD, UNK = "<pad>", "<unk>"
TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

# Confirmed from the dataset card and an audit of 30 training rows (metadata only).
# Maps the dataset's raw label value to our label: 0 = benign, 1 = flagged.
LABEL_MAP = {0: 0, 1: 1}


# ---------- reading and writing ----------
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_hf(revision):
    """Download deepset/prompt-injections at a pinned revision (commit hash)."""
    from datasets import load_dataset  # optional dependency: pip install -e ".[data]"

    ds = load_dataset("deepset/prompt-injections", revision=revision)
    return [dict(r) for r in ds["train"]], [dict(r) for r in ds["test"]]


# ---------- auditing and leakage control ----------
def normalize(text):
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"\s+", " ", text).strip()


def fingerprint(text):
    """Label-blind key used ONLY for overlap checks, never as model input."""
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()[:16]


def map_labels(rows):
    out = []
    for i, r in enumerate(rows):
        if r["label"] not in LABEL_MAP:
            raise ValueError(f"Unknown label {r['label']!r} in row {i}")
        out.append({"text": str(r["text"]), "label": LABEL_MAP[r["label"]]})
    return out


def prepare_splits(dev_rows, test_rows, seed=SEED, val_fraction=VAL_FRACTION):
    """Keep the official test split unchanged. Clean the dev pool, then split it."""
    dev, test = map_labels(dev_rows), map_labels(test_rows)
    for i, r in enumerate(test):
        r["id"] = f"test-{i}"
    test_fps = {fingerprint(r["text"]) for r in test}
    groups = {}
    removed_test_overlap = 0
    for i, r in enumerate(dev):
        fp = fingerprint(r["text"])
        if fp in test_fps:
            removed_test_overlap += 1
            continue
        groups.setdefault(fp, []).append({**r, "id": f"dev-{i}"})
    pool, conflicts, duplicates = [], [], 0
    for fp, members in groups.items():
        labels = {m["label"] for m in members}
        if len(labels) > 1:  # same text, different labels: flag, do not guess
            conflicts.append({"fingerprint": fp, "ids": [m["id"] for m in members]})
            continue
        duplicates += len(members) - 1
        pool.append(members[0])  # one row per group, so no group can cross splits
    labels = [r["label"] for r in pool]
    if len(set(labels)) < 2:
        raise ValueError("Development pool has only one class")
    train, val = train_test_split(
        pool, test_size=val_fraction, stratify=labels, random_state=seed
    )
    for name, part in (("train", train), ("validation", val), ("test", test)):
        if len({r["label"] for r in part}) < 2:
            raise ValueError(f"{name} split is missing a class")
    manifest = {
        "seed": seed,
        "val_fraction": val_fraction,
        "label_map": {str(k): v for k, v in LABEL_MAP.items()},
        "source_rows": {"dev": len(dev_rows), "test": len(test_rows)},
        "removed_dev_overlapping_test": removed_test_overlap,
        "removed_exact_duplicates": duplicates,
        "removed_label_conflicts": conflicts,
        "used_rows": {"train": len(train), "validation": len(val), "test": len(test)},
        "class_counts": {
            n: dict(Counter(r["label"] for r in p))
            for n, p in (("train", train), ("validation", val), ("test", test))
        },
        "test_internal_duplicates": len(test) - len(test_fps),
        "ids": {n: sorted(r["id"] for r in p) for n, p in (("train", train), ("validation", val))},
    }
    return train, val, test, manifest


def save_splits(train, val, test, manifest, out_dir):
    out = Path(out_dir)
    write_jsonl(train, out / "train.jsonl")
    write_jsonl(val, out / "val.jsonl")
    write_jsonl(test, out / "test.jsonl")
    blob = json.dumps(manifest["ids"], sort_keys=True).encode()
    manifest["split_id"] = hashlib.sha256(blob).hexdigest()[:12]
    (out / "split_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


# ---------- tokens, vocabulary, batches ----------
def tokenize(text, max_tokens=MAX_TOKENS):
    """One documented rule: NFKC + lowercase, words and single punctuation marks, first N kept."""
    tokens = TOKEN_RE.findall(normalize(text))
    return tokens[:max_tokens], len(tokens) > max_tokens


class Vocab:
    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    @classmethod
    def build(cls, texts, min_freq=1, max_size=20000):
        """Build from TRAINING texts only."""
        counts = Counter(t for text in texts for t in tokenize(text)[0])
        common = [t for t, c in counts.most_common(max_size) if c >= min_freq]
        return cls([PAD, UNK] + common)

    def encode(self, text, max_tokens=MAX_TOKENS):
        tokens, _ = tokenize(text, max_tokens)
        ids = [self.stoi.get(t, 1) for t in tokens]
        return ids or [1]  # empty input -> one <unk> token (documented sentinel)

    def __len__(self):
        return len(self.itos)


def collate(batch, vocab, max_tokens=MAX_TOKENS):
    """batch: list of {'text', 'label'}. Returns flat ids, B start offsets, labels (all torch.long)."""
    encoded = [vocab.encode(r["text"], max_tokens) for r in batch]
    lengths = [len(e) for e in encoded]
    offsets = torch.tensor([0] + lengths[:-1], dtype=torch.long).cumsum(0)
    ids = torch.tensor([i for e in encoded for i in e], dtype=torch.long)
    labels = torch.tensor([r.get("label", 0) for r in batch], dtype=torch.long)
    return ids, offsets, labels


def truncation_rate(rows, max_tokens=MAX_TOKENS):
    return sum(tokenize(r["text"], max_tokens)[1] for r in rows) / max(len(rows), 1)


def set_seed(seed=SEED):
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
