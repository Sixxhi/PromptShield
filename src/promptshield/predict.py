"""Load a trusted local artifact and classify text."""
import json
from pathlib import Path

import torch

from .data import Vocab, collate
from .model_bag import BagClassifier

REQUIRED = ("model.pt", "vocab.json", "config.json")


class Classifier:
    def __init__(self, artifact_dir):
        d = Path(artifact_dir)
        missing = [f for f in REQUIRED if not (d / f).is_file()]
        if missing:
            raise FileNotFoundError(f"Artifact {d} is missing: {', '.join(missing)}")
        self.config = json.loads((d / "config.json").read_text())
        self.vocab = Vocab(json.loads((d / "vocab.json").read_text()))
        if len(self.vocab) != self.config["vocab_size"]:
            raise ValueError("vocab.json does not match config.json")
        self.model = BagClassifier(self.config["vocab_size"], self.config["dim"])
        # weights_only=True refuses pickled code: only tensors are loaded
        try:
            state = torch.load(d / "model.pt", map_location="cpu", weights_only=True)
            self.model.load_state_dict(state)
        except Exception as e:  # corrupt file, wrong shapes, or pickled code
            raise ValueError(f"Artifact {d} could not be loaded: {type(e).__name__}") from e
        self.model.eval()

    @torch.no_grad()
    def scores(self, texts):
        ids, offsets, _ = collate([{"text": t} for t in texts], self.vocab, self.config["max_tokens"])
        return torch.softmax(self.model(ids, offsets), dim=1)[:, 1].tolist()

    def classify(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input must be a non-empty string")
        score = self.scores([text])[0]
        return {
            "label": "flagged" if score >= self.config["threshold"] else "benign",
            "score": round(score, 4),  # model score, not a calibrated probability
            "threshold": self.config["threshold"],
            "model_version": self.config["model_version"],
        }
