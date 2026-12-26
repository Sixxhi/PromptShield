"""Model A: mean of token embeddings followed by a linear layer."""
from torch import nn


class BagClassifier(nn.Module):
    def __init__(self, vocab_size, dim=64, num_classes=2):
        super().__init__()
        self.emb = nn.EmbeddingBag(vocab_size, dim, mode="mean")
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, token_ids, offsets):
        # token_ids: [total_tokens] long, offsets: [B] long -> logits [B, 2]
        return self.fc(self.emb(token_ids, offsets))
