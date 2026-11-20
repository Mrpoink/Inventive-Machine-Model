#!/usr/bin/env python3
"""
Never-seen remedies for the middle layer (honest holdout).

Methods:
  baseline   — discrete CE on (c,p); loss masked on holdout targets
  lattice    — (1) predict continuous ê; decode argmin_{c,p} ||ê-μ_c-σ_p|| over FULL lattice
  factorized — (2) c-copy bias + shared Idea-agnostic p-head; compose (c,p)
  combo      — (1+2) soft α over μ + soft β over σ → ê; MSE on seen; lattice decode

Audit fixes: auto_peel codebook; world-space rotate bar; default 48 epochs;
pass = holdout≈seen and holdout≈world-rotate (not "beat rotate").

```bash
cd python && python3 experiment_neverseen_remedies.py --scales S M --n-seeds 5 --max-epochs 48
```
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_ideas import SCALES, make_sequences, make_world
from ideas.codebook import IdeaPositionCodebook
from statsutil import mean_ci_95

WORLDS = ["additive", "slot_dominates", "additive_hi_sep"]
METHODS = ["baseline", "lattice", "factorized", "combo"]


def choose_holdout(n_ideas: int, n_slots: int, frac: float, seed: int) -> set[int]:
    rng = np.random.default_rng(seed)
    all_ids = [c * n_slots + s for c in range(n_ideas) for s in range(n_slots)]
    must_keep = {c * n_slots + 0 for c in range(n_ideas)}
    candidates = [i for i in all_ids if i not in must_keep]
    n_hold = min(max(1, int(round(frac * len(all_ids)))), len(candidates))
    return set(rng.choice(candidates, size=n_hold, replace=False).tolist())


def lattice_table(mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """(C*S, D) rows = μ_c + σ_s in row-major c,s."""
    c, d = mu.shape
    s = sigma.shape[0]
    out = np.zeros((c * s, d), dtype=np.float32)
    for i in range(c):
        for j in range(s):
            out[i * s + j] = mu[i] + sigma[j]
    return out


def nn_lattice(e_hat: np.ndarray, table: np.ndarray) -> np.ndarray:
    shape = e_hat.shape
    flat = e_hat.reshape(-1, shape[-1]).astype(np.float32)
    # squared L2 (matches compose geometry better than cosine here)
    # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a·b
    a2 = (flat ** 2).sum(1, keepdims=True)
    b2 = (table ** 2).sum(1)
    dots = flat @ table.T
    dist = a2 + b2[None, :] - 2 * dots
    return dist.argmin(1).reshape(shape[:-1])


# ── models ──────────────────────────────────────────────────────────────────


class BaselineLM(nn.Module):
    """Discrete CE on (c,p) — known never-seen failure mode."""

    def __init__(self, n_ideas: int, n_slots: int, hidden: int = 128, n_layers: int = 2):
        super().__init__()
        self.n_ideas, self.n_slots = n_ideas, n_slots
        self.c_emb = nn.Embedding(n_ideas, hidden)
        self.p_emb = nn.Embedding(n_slots, hidden)
        self.pos = nn.Embedding(256, hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=4, dim_feedforward=hidden * 2, batch_first=True, dropout=0.1
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out_c = nn.Linear(hidden, n_ideas)
        self.out_p = nn.Linear(hidden, n_slots)

    def forward(self, c: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t = c.shape
        h = self.c_emb(c) + self.p_emb(p) + self.pos(
            torch.arange(t, device=c.device).unsqueeze(0).expand(b, -1)
        )
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=c.device)
        h = self.blocks(h, mask=mask, is_causal=True)
        return self.out_c(h), self.out_p(h)


class LatticeLM(nn.Module):
    """(1) Continuous ê predictor; decode by full-lattice NN."""

    def __init__(self, dim: int, hidden: int = 128, n_layers: int = 2):
        super().__init__()
        self.in_proj = nn.Linear(dim, hidden)
        self.pos = nn.Embedding(256, hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=4, dim_feedforward=hidden * 2, batch_first=True, dropout=0.1
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out = nn.Linear(hidden, dim)

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        b, t, _ = e.shape
        h = self.in_proj(e) + self.pos(
            torch.arange(t, device=e.device).unsqueeze(0).expand(b, -1)
        )
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=e.device)
        return self.out(self.blocks(h, mask=mask, is_causal=True))


class FactorizedCopyLM(nn.Module):
    """(2) c-copy bias + Idea-agnostic p pathway; compose (c,p)."""

    def __init__(self, n_ideas: int, n_slots: int, hidden: int = 128, n_layers: int = 2):
        super().__init__()
        self.n_ideas, self.n_slots = n_ideas, n_slots
        self.c_emb = nn.Embedding(n_ideas, hidden)
        self.p_emb = nn.Embedding(n_slots, hidden)
        self.pos = nn.Embedding(256, hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=4, dim_feedforward=hidden * 2, batch_first=True, dropout=0.1
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers)
        # Idea pathway → c logits + copy gate
        self.out_c = nn.Linear(hidden, n_ideas)
        self.copy_gate = nn.Linear(hidden, 1)
        # Drawer pathway: p-only (no c_emb) so rule can transfer across Ideas
        p_layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=4, dim_feedforward=hidden * 2, batch_first=True, dropout=0.1
        )
        self.p_blocks = nn.TransformerEncoder(p_layer, num_layers=n_layers)
        self.out_p = nn.Linear(hidden, n_slots)

    def forward(self, c: torch.Tensor, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t = c.shape
        pos = self.pos(torch.arange(t, device=c.device).unsqueeze(0).expand(b, -1))
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=c.device)
        h = self.blocks(self.c_emb(c) + self.p_emb(p) + pos, mask=mask, is_causal=True)
        lc = self.out_c(h)
        # copy previous cabinet: boost logit for current input c (predict next ≈ same c)
        gate = torch.sigmoid(self.copy_gate(h))  # (B,T,1)
        one_hot = F.one_hot(c, self.n_ideas).float()
        lc = lc + gate * 4.0 * one_hot
        hp = self.p_blocks(self.p_emb(p) + pos, mask=mask, is_causal=True)
        lp = self.out_p(hp)
        return lc, lp


class ComboLM(nn.Module):
    """(1+2) Soft α over μ + soft β over σ → ê; lattice decode."""

    def __init__(
        self,
        n_ideas: int,
        n_slots: int,
        dim: int,
        hidden: int = 128,
        n_layers: int = 2,
    ):
        super().__init__()
        self.n_ideas, self.n_slots, self.dim = n_ideas, n_slots, dim
        self.c_emb = nn.Embedding(n_ideas, hidden)
        self.p_emb = nn.Embedding(n_slots, hidden)
        self.pos = nn.Embedding(256, hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=4, dim_feedforward=hidden * 2, batch_first=True, dropout=0.1
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out_c = nn.Linear(hidden, n_ideas)
        self.copy_gate = nn.Linear(hidden, 1)
        p_layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=4, dim_feedforward=hidden * 2, batch_first=True, dropout=0.1
        )
        self.p_blocks = nn.TransformerEncoder(p_layer, num_layers=n_layers)
        self.out_p = nn.Linear(hidden, n_slots)
        # registered buffers set each run
        self.register_buffer("mu", torch.zeros(n_ideas, dim), persistent=False)
        self.register_buffer("sigma", torch.zeros(n_slots, dim), persistent=False)

    def set_codebook(self, mu: np.ndarray, sigma: np.ndarray) -> None:
        self.mu = torch.tensor(mu, dtype=torch.float32, device=self.out_c.weight.device)
        self.sigma = torch.tensor(sigma, dtype=torch.float32, device=self.out_c.weight.device)

    def forward(
        self, c: torch.Tensor, p: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t = c.shape
        pos = self.pos(torch.arange(t, device=c.device).unsqueeze(0).expand(b, -1))
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=c.device)
        h = self.blocks(self.c_emb(c) + self.p_emb(p) + pos, mask=mask, is_causal=True)
        lc = self.out_c(h) + torch.sigmoid(self.copy_gate(h)) * 4.0 * F.one_hot(
            c, self.n_ideas
        ).float()
        hp = self.p_blocks(self.p_emb(p) + pos, mask=mask, is_causal=True)
        lp = self.out_p(hp)
        alpha = F.softmax(lc, dim=-1)  # (B,T,C)
        beta = F.softmax(lp, dim=-1)  # (B,T,S)
        e_hat = alpha @ self.mu + beta @ self.sigma  # (B,T,D)
        return lc, lp, e_hat


# ── train / eval ─────────────────────────────────────────────────────────────


def _allowed_mask(tgt: torch.Tensor, hold_t: torch.Tensor) -> torch.Tensor:
    return ~torch.isin(tgt.reshape(-1), hold_t)


def train_baseline(
    c, p, gold, holdout, n_ideas, n_slots, epochs, seed, device
) -> BaselineLM:
    torch.manual_seed(seed)
    model = BaselineLM(n_ideas, n_slots).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    hold_t = torch.tensor(sorted(holdout), device=device, dtype=torch.long)
    loader = DataLoader(
        TensorDataset(
            torch.tensor(c, dtype=torch.long),
            torch.tensor(p, dtype=torch.long),
            torch.tensor(gold, dtype=torch.long),
        ),
        batch_size=64,
        shuffle=True,
    )
    model.train()
    for _ in range(epochs):
        for ca, pa, y in loader:
            ca, pa, y = ca.to(device), pa.to(device), y.to(device)
            tgt = y[:, 1:]
            yc, yp = tgt // n_slots, tgt % n_slots
            lc, lp = model(ca[:, :-1], pa[:, :-1])
            allowed = _allowed_mask(tgt, hold_t)
            if int(allowed.sum()) == 0:
                continue
            loss = F.cross_entropy(lc.reshape(-1, n_ideas)[allowed], yc.reshape(-1)[allowed])
            loss = loss + F.cross_entropy(
                lp.reshape(-1, n_slots)[allowed], yp.reshape(-1)[allowed]
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


def train_lattice(
    e_seq, gold, holdout, dim, epochs, seed, device
) -> LatticeLM:
    torch.manual_seed(seed)
    model = LatticeLM(dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    hold_t = torch.tensor(sorted(holdout), device=device, dtype=torch.long)
    loader = DataLoader(
        TensorDataset(
            torch.tensor(e_seq, dtype=torch.float32),
            torch.tensor(gold, dtype=torch.long),
        ),
        batch_size=64,
        shuffle=True,
    )
    model.train()
    for _ in range(epochs):
        for xb, y in loader:
            xb, y = xb.to(device), y.to(device)
            tgt_e = xb[:, 1:]  # next continuous e (from sequence features / compose)
            pred = model(xb[:, :-1])
            allowed = _allowed_mask(y[:, 1:], hold_t).reshape(tgt_e.shape[0], tgt_e.shape[1])
            if int(allowed.sum()) == 0:
                continue
            diff = (pred - tgt_e) ** 2
            loss = diff[allowed].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


def train_factorized(
    c, p, gold, holdout, n_ideas, n_slots, epochs, seed, device
) -> FactorizedCopyLM:
    torch.manual_seed(seed)
    model = FactorizedCopyLM(n_ideas, n_slots).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    hold_t = torch.tensor(sorted(holdout), device=device, dtype=torch.long)
    loader = DataLoader(
        TensorDataset(
            torch.tensor(c, dtype=torch.long),
            torch.tensor(p, dtype=torch.long),
            torch.tensor(gold, dtype=torch.long),
        ),
        batch_size=64,
        shuffle=True,
    )
    model.train()
    for _ in range(epochs):
        for ca, pa, y in loader:
            ca, pa, y = ca.to(device), pa.to(device), y.to(device)
            tgt = y[:, 1:]
            yc, yp = tgt // n_slots, tgt % n_slots
            lc, lp = model(ca[:, :-1], pa[:, :-1])
            allowed = _allowed_mask(tgt, hold_t)
            if int(allowed.sum()) == 0:
                continue
            loss = F.cross_entropy(lc.reshape(-1, n_ideas)[allowed], yc.reshape(-1)[allowed])
            loss = loss + F.cross_entropy(
                lp.reshape(-1, n_slots)[allowed], yp.reshape(-1)[allowed]
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


def train_combo(
    c, p, e_seq, gold, holdout, n_ideas, n_slots, mu, sigma, epochs, seed, device
) -> ComboLM:
    torch.manual_seed(seed)
    dim = mu.shape[1]
    model = ComboLM(n_ideas, n_slots, dim).to(device)
    model.set_codebook(mu, sigma)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    hold_t = torch.tensor(sorted(holdout), device=device, dtype=torch.long)
    loader = DataLoader(
        TensorDataset(
            torch.tensor(c, dtype=torch.long),
            torch.tensor(p, dtype=torch.long),
            torch.tensor(e_seq, dtype=torch.float32),
            torch.tensor(gold, dtype=torch.long),
        ),
        batch_size=64,
        shuffle=True,
    )
    model.train()
    for _ in range(epochs):
        for ca, pa, ea, y in loader:
            ca, pa, ea, y = ca.to(device), pa.to(device), ea.to(device), y.to(device)
            tgt = y[:, 1:]
            yc, yp = tgt // n_slots, tgt % n_slots
            lc, lp, e_hat = model(ca[:, :-1], pa[:, :-1])
            allowed = _allowed_mask(tgt, hold_t)
            allowed_2d = allowed.reshape(tgt.shape)
            if int(allowed.sum()) == 0:
                continue
            # MSE on composed ê vs next e (seen only) + light CE for stability
            mse = ((e_hat - ea[:, 1:]) ** 2)[allowed_2d].mean()
            ce = F.cross_entropy(lc.reshape(-1, n_ideas)[allowed], yc.reshape(-1)[allowed])
            ce = ce + F.cross_entropy(
                lp.reshape(-1, n_slots)[allowed], yp.reshape(-1)[allowed]
            )
            loss = mse + 0.5 * ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


@torch.no_grad()
def eval_preds_world(
    pred_world: np.ndarray,
    gold_world: np.ndarray,
    holdout_world: set[int],
    n_ideas: int,
    n_slots: int,
) -> dict[str, float]:
    """Score in world token-id space (honest rotate / Bayes bar)."""
    hold_m = np.isin(gold_world, list(holdout_world))
    seen_m = ~hold_m

    def acc(mask: np.ndarray) -> float:
        if int(mask.sum()) == 0:
            return float("nan")
        return float((pred_world[mask] == gold_world[mask]).mean())

    n_tokens = n_ideas * n_slots
    hold = acc(hold_m)
    seen = acc(seen_m)
    cabinet_floor = 1.0 / n_ideas  # drawer is often trivial; informative floor
    return {
        "holdout_acc": hold,
        "seen_acc": seen,
        "holdout_n": float(hold_m.sum()),
        "seen_n": float(seen_m.sum()),
        "chance": 1.0 / n_tokens,
        "cabinet_floor": cabinet_floor,
        "holdout_minus_chance": hold - 1.0 / n_tokens,
        "holdout_minus_cabinet_floor": hold - cabinet_floor,
        "holdout_over_seen": (hold / seen) if seen == seen and seen > 1e-8 else float("nan"),
    }


def world_rotate_acc(
    prev_world: np.ndarray,
    gold_world: np.ndarray,
    holdout_world: set[int],
    n_slots: int,
) -> float:
    """Rotate rule in WORLD drawer indices (Bayes on this generator)."""
    hold_m = np.isin(gold_world, list(holdout_world))
    if not hold_m.any():
        return float("nan")
    rotate = (prev_world // n_slots) * n_slots + ((prev_world % n_slots + 1) % n_slots)
    return float((rotate[hold_m] == gold_world[hold_m]).mean())


def cb_ids_to_world(
    pred_cb: np.ndarray,
    codebook: IdeaPositionCodebook,
    proto: np.ndarray,
    n_slots: int,
) -> np.ndarray:
    """Map codebook-native (c,p) ids → world token ids via compose + L2 NN."""
    flat = pred_cb.reshape(-1)
    c = flat // n_slots
    s = flat % n_slots
    e = codebook.compose(c, s)
    return nn_lattice(e, proto).reshape(pred_cb.shape)


@torch.no_grad()
def predict_baseline(model, c, p, n_slots, device) -> np.ndarray:
    model.eval()
    ca = torch.tensor(c, dtype=torch.long, device=device)
    pa = torch.tensor(p, dtype=torch.long, device=device)
    lc, lp = model(ca[:, :-1], pa[:, :-1])
    return (lc.argmax(-1) * n_slots + lp.argmax(-1)).cpu().numpy()


@torch.no_grad()
def predict_lattice(model, e_seq, table, device) -> np.ndarray:
    model.eval()
    xb = torch.tensor(e_seq, dtype=torch.float32, device=device)
    e_hat = model(xb[:, :-1]).cpu().numpy()
    return nn_lattice(e_hat, table)


@torch.no_grad()
def predict_factorized(model, c, p, n_slots, device) -> np.ndarray:
    model.eval()
    ca = torch.tensor(c, dtype=torch.long, device=device)
    pa = torch.tensor(p, dtype=torch.long, device=device)
    lc, lp = model(ca[:, :-1], pa[:, :-1])
    return (lc.argmax(-1) * n_slots + lp.argmax(-1)).cpu().numpy()


@torch.no_grad()
def predict_combo(model, c, p, table, device) -> np.ndarray:
    model.eval()
    ca = torch.tensor(c, dtype=torch.long, device=device)
    pa = torch.tensor(p, dtype=torch.long, device=device)
    _, _, e_hat = model(ca[:, :-1], pa[:, :-1])
    return nn_lattice(e_hat.cpu().numpy(), table)


def run_one(
    scale_name: str,
    world: str,
    method: str,
    seed: int,
    device: torch.device,
    holdout_frac: float,
    max_epochs: int,
) -> dict[str, Any]:
    scale = SCALES[scale_name]
    w = make_world(world, scale, seed)
    n_ideas, n_slots = w["n_ideas"], w["n_slots"]
    holdout_world = choose_holdout(n_ideas, n_slots, holdout_frac, seed)

    proto = w["prototypes"].astype(np.float32)
    codebook = IdeaPositionCodebook(n_ideas, n_slots).fit(proto, seed=seed, peel="auto")
    assert codebook.mu is not None and codebook.sigma is not None
    table = lattice_table(codebook.mu, codebook.sigma)
    coverage = codebook.catalog_coverage(proto)

    world_ids, seq_feats = make_sequences(w, n_seq=640, seq_len=24, seed=seed + 11)
    clean = codebook.encode(proto)
    world_to_cb = clean.cluster * n_slots + clean.slot
    holdout_cb = {int(world_to_cb[i]) for i in holdout_world}

    flat = seq_feats.reshape(-1, seq_feats.shape[-1])
    enc = codebook.encode(flat)
    c_seq = enc.cluster.reshape(world_ids.shape)
    p_seq = enc.slot.reshape(world_ids.shape)
    gold_cb = world_to_cb[world_ids]
    e_seq = codebook.compose(c_seq.reshape(-1), p_seq.reshape(-1)).reshape(
        *c_seq.shape, -1
    )

    n = len(gold_cb)
    n_train = int(0.8 * n)
    epochs = max_epochs

    if method == "baseline":
        model = train_baseline(
            c_seq[:n_train],
            p_seq[:n_train],
            gold_cb[:n_train],
            holdout_cb,
            n_ideas,
            n_slots,
            epochs,
            seed,
            device,
        )
        pred_cb = predict_baseline(model, c_seq[n_train:], p_seq[n_train:], n_slots, device)
    elif method == "lattice":
        model = train_lattice(
            e_seq[:n_train],
            gold_cb[:n_train],
            holdout_cb,
            e_seq.shape[-1],
            epochs,
            seed,
            device,
        )
        pred_cb = predict_lattice(model, e_seq[n_train:], table, device)
    elif method == "factorized":
        model = train_factorized(
            c_seq[:n_train],
            p_seq[:n_train],
            gold_cb[:n_train],
            holdout_cb,
            n_ideas,
            n_slots,
            epochs,
            seed,
            device,
        )
        pred_cb = predict_factorized(model, c_seq[n_train:], p_seq[n_train:], n_slots, device)
    elif method == "combo":
        model = train_combo(
            c_seq[:n_train],
            p_seq[:n_train],
            e_seq[:n_train],
            gold_cb[:n_train],
            holdout_cb,
            n_ideas,
            n_slots,
            codebook.mu,
            codebook.sigma,
            epochs,
            seed,
            device,
        )
        pred_cb = predict_combo(model, c_seq[n_train:], p_seq[n_train:], table, device)
    else:
        raise ValueError(method)

    pred_world = cb_ids_to_world(pred_cb, codebook, proto, n_slots)
    gold_world = world_ids[n_train:][:, 1:]
    prev_world = world_ids[n_train:][:, :-1]
    metrics = eval_preds_world(
        pred_world, gold_world, holdout_world, n_ideas, n_slots
    )
    rot = world_rotate_acc(prev_world, gold_world, holdout_world, n_slots)
    metrics["rotate_holdout_acc"] = rot
    # On this generator rotate ≈ Bayes; report gap (expect ~0 when composition works)
    metrics["holdout_minus_rotate"] = (
        metrics["holdout_acc"] - rot if rot == rot else float("nan")
    )
    return {
        "scale": scale_name,
        "world": world,
        "method": method,
        "seed": seed,
        "n_holdout_world": len(holdout_world),
        "n_holdout_cb": len(holdout_cb),
        "peel_choice": codebook.peel_choice,
        "recon_error": codebook.recon_error,
        "catalog_coverage": coverage["coverage"],
        "n_unique_addresses": coverage["n_unique_addresses"],
        "max_epochs": epochs,
        **metrics,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", nargs="+", default=["S", "M"])
    ap.add_argument("--worlds", nargs="+", default=WORLDS)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--holdout-frac", type=float, default=0.25)
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument(
        "--max-epochs",
        type=int,
        default=48,
        help="Training epochs (audit: 14–16 under-trained lattice on M)",
    )
    ap.add_argument(
        "--out",
        default=str(
            Path(__file__).resolve().parents[1]
            / "public"
            / "data"
            / "experiment_neverseen_remedies.json"
        ),
    )
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = list(range(args.n_seeds))
    print(
        f"NEVER-SEEN REMEDIES device={device} scales={args.scales} "
        f"worlds={args.worlds} methods={args.methods} holdout={args.holdout_frac} "
        f"epochs={args.max_epochs}",
        flush=True,
    )
    t0 = time.time()
    runs: list[dict[str, Any]] = []
    for sn in args.scales:
        for world in args.worlds:
            for method in args.methods:
                for seed in seeds:
                    r = run_one(
                        sn,
                        world,
                        method,
                        seed,
                        device,
                        args.holdout_frac,
                        args.max_epochs,
                    )
                    print(
                        f"→ {sn}/{world}/{method}/s{seed}  "
                        f"hold={r['holdout_acc']:.3f} seen={r['seen_acc']:.3f} "
                        f"h/s={r['holdout_over_seen']:.3f} "
                        f"Δrot={r['holdout_minus_rotate']:+.3f} "
                        f"cov={r['catalog_coverage']:.2f} peel={r['peel_choice']}",
                        flush=True,
                    )
                    runs.append(r)

    by: dict[str, list] = {}
    for r in runs:
        key = f"{r['scale']}/{r['world']}/{r['method']}"
        by.setdefault(key, []).append(r)
    metrics = [
        "holdout_acc",
        "seen_acc",
        "holdout_over_seen",
        "holdout_minus_chance",
        "holdout_minus_cabinet_floor",
        "rotate_holdout_acc",
        "holdout_minus_rotate",
        "catalog_coverage",
    ]
    summary = {
        k: {m: mean_ci_95([float(x[m]) for x in rs]) for m in metrics}
        for k, rs in sorted(by.items())
    }

    # Honest bars (audit): match seen; match world-rotate (≈ Bayes). Do NOT require beating rotate.
    claims = []
    for method in args.methods:
        keys = [k for k in summary if k.endswith(f"/{method}")]
        seen_ok = [k for k in keys if summary[k]["seen_acc"]["ci95_low"] > 0.6]
        match_seen = [
            k
            for k in keys
            if summary[k]["holdout_over_seen"]["ci95_low"] >= 0.9
            and summary[k]["seen_acc"]["mean"] > 0.6
        ]
        match_rotate = [
            k
            for k in keys
            if summary[k]["holdout_minus_rotate"]["ci95_low"] >= -0.05
            and summary[k]["holdout_acc"]["mean"] > 0.5
        ]
        above_cab = [
            k
            for k in keys
            if summary[k]["holdout_minus_cabinet_floor"]["ci95_low"] > 0.1
        ]
        claims.append(
            {
                "method": method,
                "claim": f"{method}: seen CI_low>0.6",
                "supported": bool(seen_ok),
                "supported_by": seen_ok,
            }
        )
        claims.append(
            {
                "method": method,
                "claim": f"{method}: holdout/seen CI_low>=0.9 (composition)",
                "supported": bool(match_seen),
                "supported_by": match_seen,
            }
        )
        claims.append(
            {
                "method": method,
                "claim": f"{method}: holdout ≈ world-rotate (Δ CI_low>=-0.05)",
                "supported": bool(match_rotate),
                "supported_by": match_rotate,
            }
        )
        claims.append(
            {
                "method": method,
                "claim": f"{method}: holdout beats cabinet floor (Δ CI_low>0.1)",
                "supported": bool(above_cab),
                "supported_by": above_cab,
            }
        )

    method_verdicts = {}
    for method in args.methods:
        mclaims = [c for c in claims if c["method"] == method]
        n = sum(1 for c in mclaims if c["supported"])
        comp = any("holdout/seen" in c["claim"] and c["supported"] for c in mclaims)
        rot_ok = any("world-rotate" in c["claim"] and c["supported"] for c in mclaims)
        if comp and rot_ok:
            v = "PASS"
        elif comp or rot_ok or any("cabinet floor" in c["claim"] and c["supported"] for c in mclaims):
            v = "MIXED"
        else:
            v = "FAIL"
        method_verdicts[method] = {
            "verdict": v,
            "n_supported": n,
            "n_claims": len(mclaims),
            "matches_seen": comp,
            "matches_world_rotate": rot_ok,
        }

    overall = (
        "REMEDIES_PASS"
        if any(v["verdict"] == "PASS" for v in method_verdicts.values())
        else (
            "REMEDIES_MIXED"
            if any(v["verdict"] == "MIXED" for v in method_verdicts.values())
            else "REMEDIES_FAIL"
        )
    )
    verd = {
        "overall": overall,
        "methods": method_verdicts,
        "claims": claims,
        "note": (
            "On this generator world-rotate ≈ Bayes; PASS means holdout matches "
            "seen and rotate, not that the LM beats the hand rule."
        ),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Never-seen remedies (audit-fixed)",
                "protocol": (
                    "Hold out ~25% (c,s) from LM targets; auto_peel codebook; "
                    "score in WORLD id space; world-space rotate bar; "
                    f"{args.max_epochs} epochs."
                ),
                "audit_fixes": [
                    "auto_peel codebook (not hardcoded slot_first)",
                    "rotate bar in world drawer indices",
                    f"max_epochs={args.max_epochs}",
                    "pass = holdout≈seen and holdout≈world-rotate",
                ],
                "config": {
                    "scales": args.scales,
                    "worlds": args.worlds,
                    "methods": args.methods,
                    "holdout_frac": args.holdout_frac,
                    "max_epochs": args.max_epochs,
                    "seeds": seeds,
                    "device": str(device),
                },
                "runs": runs,
                "summary": summary,
                "verdict": verd,
                "elapsed_seconds": time.time() - t0,
            },
            indent=2,
        )
    )
    print("\n=== VERDICT ===")
    print(json.dumps(verd, indent=2))
    print("\n=== means (world-space) ===")
    for k, e in summary.items():
        print(
            f"{k:42s} hold={e['holdout_acc']['mean']:.3f} "
            f"seen={e['seen_acc']['mean']:.3f} "
            f"h/s={e['holdout_over_seen']['mean']:.3f} "
            f"Δrot={e['holdout_minus_rotate']['mean']:+.3f} "
            f"rot={e['rotate_holdout_acc']['mean']:.3f}"
        )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
