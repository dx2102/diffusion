import torch
import torch.nn as nn
import math

class ClassEmbedder(nn.Module):
    def __init__(self, embed_dim, n_classes=1000, cond_drop_rate=0.1):
        super().__init__()

        # one extra embedding (index n_classes) for the unconditional / null class
        self.embedding = nn.Embedding(n_classes + 1, embed_dim)
        self.cond_drop_rate = cond_drop_rate
        self.num_classes = n_classes

    def forward(self, x):
        b = x.shape[0]

        if self.cond_drop_rate > 0 and self.training:
            # replace a random subset of labels with the null class
            drop = torch.rand(b, device=x.device) < self.cond_drop_rate
            x = torch.where(drop, torch.full_like(x, self.num_classes), x)

        # N, embed_dim
        c = self.embedding(x)
        return c
