#!/usr/bin/env python3
"""Slot-spine helpers used by the amend suite (same symbols as Inventive-Machine-Model)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_slot_rotation import (
    D,
    D_MU,
    D_SLOT,
    N_SLOTS,
    NOISE,
    FreeMiddle,
    build_world,
    compose,
    nearest,
    predict_free,
    train_mse,
)

__all__ = [
    "D",
    "D_MU",
    "D_SLOT",
    "N_SLOTS",
    "NOISE",
    "CatalogEmit",
    "SlotReg",
    "address",
    "build_world",
    "catalog_of",
    "compose",
    "eval_ce",
    "nearest",
    "read_c",
    "read_s",
    "rebuild",
    "step_target",
    "train_ce",
    "train_slot_reg",
]


class SlotReg(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D_SLOT, 64), nn.GELU(), nn.Linear(64, D_SLOT))

    def forward(self, slot: torch.Tensor) -> torch.Tensor:
        return self.net(slot)


class CatalogEmit(nn.Module):
    def __init__(self, d: int, catalog: np.ndarray):
        super().__init__()
        self.proj = nn.Linear(d, d)
        self.register_buffer("catalog", torch.tensor(catalog, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.normalize(self.proj(x), dim=-1)
        bank = F.normalize(self.catalog, dim=-1)
        return z @ bank.T


def catalog_of(world: dict) -> np.ndarray:
    rows = []
    n = len(world["mu"])
    for c in range(n):
        for s in range(N_SLOTS):
            rows.append(np.concatenate((world["mu"][c], world["sigma"][s])))
    return np.stack(rows).astype(np.float32)


def address(c: np.ndarray, s: np.ndarray) -> np.ndarray:
    return (c.astype(np.int64) * N_SLOTS + s.astype(np.int64)).astype(np.int64)


def rebuild(world: dict, c: np.ndarray, s: np.ndarray) -> np.ndarray:
    return np.concatenate((world["mu"][c], world["sigma"][s]), axis=-1).astype(np.float32)


def read_c(world: dict, x: np.ndarray) -> np.ndarray:
    return nearest(x[:, :D_MU], world["mu"])


def read_s(world: dict, x: np.ndarray) -> np.ndarray:
    return nearest(x[:, D_MU:], world["sigma"])


def step_target(s: np.ndarray, kind: str, c: np.ndarray | None = None) -> np.ndarray:
    s = s.astype(np.int64)
    if kind == "plus1":
        return (s + 1) % N_SLOTS
    if kind == "plus3":
        return (s + 3) % N_SLOTS
    if kind == "mirror":
        return (N_SLOTS - s) % N_SLOTS
    if kind == "pose":
        return np.where(s < 8, (s + 1) % N_SLOTS, (s + 2) % N_SLOTS).astype(np.int64)
    if kind == "parity":
        if c is None:
            raise ValueError("parity gait needs cabinet ids")
        return np.where(c % 2 == 0, (s + 1) % N_SLOTS, (s + 2) % N_SLOTS).astype(np.int64)
    raise ValueError(kind)


def train_ce(model: nn.Module, x: np.ndarray, y: np.ndarray, epochs: int, seed: int, device: torch.device, batch: int = 128) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    model.train()
    xt = torch.tensor(x)
    yt = torch.tensor(y, dtype=torch.long)
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(xt, yt), batch_size=batch, shuffle=True, generator=g)
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def eval_ce(model: nn.Module, x: np.ndarray, y: np.ndarray, device: torch.device) -> float:
    model.eval()
    logits = model(torch.tensor(x, device=device))
    return float((logits.argmax(-1).cpu().numpy() == y).mean())


def train_slot_reg(reg: SlotReg, slot: np.ndarray, target_vec: np.ndarray, epochs: int, seed: int, device: torch.device) -> None:
    opt = torch.optim.AdamW(reg.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    xt = torch.tensor(slot)
    yt = torch.tensor(target_vec)
    reg.train()
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(xt, yt), batch_size=256, shuffle=True, generator=g)
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = ((reg(xb) - yb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
