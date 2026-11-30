"""Query-only head. Its only input is x."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .world import N_LAWS

HIDDEN = 128
EPOCHS = 30
BATCH = 256
LR = 2e-3
WEIGHT_DECAY = 0.01


class QueryOnlyChooser(nn.Module):
    def __init__(self, d_in: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, N_LAWS),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_head(x: np.ndarray, targets: np.ndarray, seed: int) -> QueryOnlyChooser:
    """Fit on soft (N, K) or hard (N,) targets; soft uses KL, hard uses CE."""
    torch.manual_seed(seed)
    head = QueryOnlyChooser(x.shape[1])
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    xt = torch.from_numpy(x)
    soft = targets.ndim == 2
    tt = torch.from_numpy(targets) if soft else torch.from_numpy(targets).long()
    gen = torch.Generator().manual_seed(seed)
    n = len(xt)
    for _ in range(EPOCHS):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, BATCH):
            idx = perm[i : i + BATCH]
            logits = head(xt[idx])
            if soft:
                loss = F.kl_div(F.log_softmax(logits, -1), tt[idx], reduction="batchmean")
            else:
                loss = F.cross_entropy(logits, tt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return head


@torch.no_grad()
def logits_for(head: QueryOnlyChooser, x: np.ndarray) -> np.ndarray:
    head.eval()
    return head(torch.from_numpy(x)).numpy()
