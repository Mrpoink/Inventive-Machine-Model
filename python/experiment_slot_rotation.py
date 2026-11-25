#!/usr/bin/env python3
"""
Content-free slot rotation (lattice helpers shared by amend suite).

Lattice is block-factored:
  x = [μ_c ; σ_s] + ε
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


D_MU = 56
D_SLOT = 8
D = D_MU + D_SLOT
N_SLOTS = 16
SLOT_SCALE = 0.35
NOISE = 0.01
TRAIN_SLOTS = np.arange(0, 12)
HELD_SLOTS = np.arange(12, 16)


class FreeMiddle(nn.Module):
    def __init__(self, d: int = D, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_world(seed: int, n_train: int = 24, n_held: int = 8, n_spawn: int = 8) -> dict:
    rng = np.random.default_rng(seed)
    n = n_train + n_held + n_spawn
    if n > D_MU:
        raise ValueError("need n cabinets ≤ d_mu so they can be mutually orthogonal")
    raw = rng.normal(size=(D_MU, n))
    q, r = np.linalg.qr(raw)
    q = q[:, :n] * np.sign(np.diag(r)[:n])
    mu = q.T.astype(np.float32)
    sigma = np.zeros((N_SLOTS, D_SLOT), dtype=np.float32)
    ang = 2.0 * np.pi * np.arange(N_SLOTS) / N_SLOTS
    sigma[:, 0] = SLOT_SCALE * np.cos(ang)
    sigma[:, 1] = SLOT_SCALE * np.sin(ang)
    return {
        "mu": mu,
        "sigma": sigma,
        "train": np.arange(0, n_train),
        "held": np.arange(n_train, n_train + n_held),
        "spawn": np.arange(n_train + n_held, n),
        "seed": seed,
    }


def compose(world: dict, c: np.ndarray, s: np.ndarray, rng: np.random.Generator, noise: float) -> np.ndarray:
    mu = world["mu"][c]
    sig = world["sigma"][s]
    x = np.concatenate((mu, sig), axis=-1).astype(np.float32)
    if noise > 0:
        x = x + rng.normal(0, noise, size=x.shape).astype(np.float32)
    return x


def nearest(block: np.ndarray, bank: np.ndarray) -> np.ndarray:
    d2 = ((block[:, None, :] - bank[None, :, :]) ** 2).sum(axis=-1)
    return d2.argmin(axis=-1).astype(np.int64)


def train_mse(model: nn.Module, x: np.ndarray, y: np.ndarray, epochs: int, seed: int, device: torch.device, extra: np.ndarray | None = None) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    xt = torch.tensor(x)
    yt = torch.tensor(y)
    model.train()
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(xt, yt), batch_size=256, shuffle=True, generator=g)
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = ((model(xb) - yb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def predict_free(model: FreeMiddle, x: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    return model(torch.tensor(x, device=device)).cpu().numpy()
