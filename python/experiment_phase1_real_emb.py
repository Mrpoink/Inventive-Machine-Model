#!/usr/bin/env python3
"""
Phase 1.1–1.3 — real embedding slice (audit GO_WITH_GUARDS).

Drawer-disambiguation patch (address OK → token pick with idea context):
  lattice_drawer           — addr on L + token-id CE inside drawer (h·E) [seen-biased]
  lattice_drawer_lstm      — same, LSTM backbone
  lattice_drawer_geom      — addr on L + ê_raw MSE only; pick by −‖ê−E‖ inside drawer (no token CE)
  lattice_drawer_geom_neg  — same + dist-CE over full E for seen targets (holdouts as negatives)

Also reports per-arm wall time + peak memory (CUDA alloc or CPU RSS).

```bash
cd python && python3 phase1_download_glove.py
python3 experiment_phase1_real_emb.py --max-vocab 1000 --n-seeds 3 --max-epochs 60 --walk det_nn \\
  --arms raw_dist lattice_A lattice_drawer_geom lattice_drawer_geom_neg
```
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from ideas.codebook import IdeaPositionCodebook
from statsutil import mean_ci_95

ARMS = [
    "flat_untied",
    "tied_ce",
    "raw_dist",
    "idea_soft",
    "lattice",
    "lattice_A",
    "lattice_A_cabfirst",
    "idea_aux",
    "lattice_drawer",
    "lattice_drawer_lstm",
    "lattice_drawer_geom",
    "lattice_drawer_geom_neg",
]
IDEA_ARMS = (
    "idea_soft",
    "lattice",
    "lattice_A",
    "lattice_A_cabfirst",
    "idea_aux",
    "lattice_drawer",
    "lattice_drawer_lstm",
    "lattice_drawer_geom",
    "lattice_drawer_geom_neg",
)
SPACE_ALIGN_ARMS = ("lattice_A", "lattice_A_cabfirst", "idea_aux")
DRAWER_ARMS = (
    "lattice_drawer",
    "lattice_drawer_lstm",
    "lattice_drawer_geom",
    "lattice_drawer_geom_neg",
)
DRAWER_ID_ARMS = ("lattice_drawer", "lattice_drawer_lstm")
DRAWER_GEOM_ARMS = ("lattice_drawer_geom", "lattice_drawer_geom_neg")


def _rss_peak_mb() -> float:
    """Max RSS of this process in MiB (Linux: ru_maxrss is KiB; macOS: bytes)."""
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def _reset_peak_mem(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _peak_mem_mb(device: torch.device) -> dict[str, float]:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        return {
            "peak_alloc_mb": torch.cuda.max_memory_allocated(device) / (1024.0 ** 2),
            "peak_reserved_mb": torch.cuda.max_memory_reserved(device) / (1024.0 ** 2),
            "rss_peak_mb": _rss_peak_mb(),
        }
    return {
        "peak_alloc_mb": float("nan"),
        "peak_reserved_mb": float("nan"),
        "rss_peak_mb": _rss_peak_mb(),
    }


def load_glove(path: Path, max_vocab: int) -> tuple[list[str], np.ndarray]:
    words: list[str] = []
    vecs: list[np.ndarray] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if len(words) >= max_vocab:
                break
            parts = line.rstrip().split(" ")
            if len(parts) < 10:
                continue
            w, vals = parts[0], parts[1:]
            try:
                v = np.asarray(vals, dtype=np.float32)
            except ValueError:
                continue
            words.append(w)
            vecs.append(v)
    e = np.stack(vecs)
    e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)
    return words, e.astype(np.float32)


def choose_type_holdout(
    n_vocab: int, frac: float, seed: int, band: tuple[float, float] = (0.2, 0.6)
) -> set[int]:
    rng = np.random.default_rng(seed)
    lo = int(band[0] * n_vocab)
    hi = int(band[1] * n_vocab)
    pool = list(range(max(lo, 1), max(hi, lo + 2)))
    n_hold = min(max(1, int(round(frac * n_vocab))), len(pool))
    return set(rng.choice(pool, size=n_hold, replace=False).tolist())


def _nn_graph(emb: np.ndarray, knn: int) -> np.ndarray:
    sim = emb @ emb.T
    np.fill_diagonal(sim, -np.inf)
    k = min(knn, emb.shape[0] - 1)
    # sorted neighbors high→low sim within top-k
    part = np.argpartition(-sim, kth=k, axis=1)[:, :k]
    rows = np.arange(emb.shape[0])[:, None]
    order = np.argsort(-sim[rows, part], axis=1)
    return part[rows, order]


def build_sequences(
    emb: np.ndarray,
    n_seq: int,
    seq_len: int,
    seed: int,
    walk: str,
    knn: int = 16,
    jump_p: float = 0.15,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    walk:
      det_nn     — always hop to nearest neighbor (deterministic; high Bayes)
      stoch_knn  — old random top-k hop + jumps (exact-acc ceiling ~1/k)
    """
    rng = np.random.default_rng(seed)
    nn_idx = _nn_graph(emb, knn)
    nearest = nn_idx[:, 0]
    v = emb.shape[0]
    ids = np.zeros((n_seq, seq_len), dtype=np.int64)
    for i in range(n_seq):
        t = int(rng.integers(0, v))
        for j in range(seq_len):
            ids[i, j] = t
            if walk == "det_nn":
                t = int(nearest[t])
            elif walk == "stoch_knn":
                if rng.random() < jump_p:
                    t = int(rng.integers(0, v))
                else:
                    t = int(rng.choice(nn_idx[t]))
            else:
                raise ValueError(walk)
    # Bayes / baselines on next-token of these sequences
    prev, nxt = ids[:, :-1], ids[:, 1:]
    nn_baseline = float((nearest[prev] == nxt).mean())
    meta = {
        "walk": walk,
        "knn": float(knn),
        "jump_p": float(jump_p if walk == "stoch_knn" else 0.0),
        "nn_baseline_acc": nn_baseline,  # predict 1-NN of previous
        "chance": 1.0 / v,
    }
    return ids, meta


def dist_logits(e_hat: torch.Tensor, table: torch.Tensor, temp: float) -> torch.Tensor:
    a2 = (e_hat ** 2).sum(-1, keepdim=True)
    b2 = (table ** 2).sum(-1)
    dist2 = torch.clamp(a2 + b2 - 2 * (e_hat @ table.T), min=0.0)
    return -torch.sqrt(dist2) / temp


class Trunk(nn.Module):
    def __init__(self, dim: int, hidden: int = 128, n_layers: int = 2):
        super().__init__()
        self.in_proj = nn.Linear(dim, hidden)
        self.pos = nn.Embedding(256, hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=4, dim_feedforward=hidden * 2, batch_first=True, dropout=0.1
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        h = self.in_proj(x) + self.pos(
            torch.arange(t, device=x.device).unsqueeze(0).expand(b, -1)
        )
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=x.device)
        return self.blocks(h, mask=mask, is_causal=True)


class FlatUntied(nn.Module):
    def __init__(self, dim: int, n_vocab: int, hidden: int = 128):
        super().__init__()
        self.trunk = Trunk(dim, hidden)
        self.out = nn.Linear(hidden, n_vocab)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.trunk(x))


class TiedCE(nn.Module):
    def __init__(self, dim: int, emb: np.ndarray, hidden: int = 128):
        super().__init__()
        self.trunk = Trunk(dim, hidden)
        self.to_e = nn.Linear(hidden, dim)
        self.register_buffer("E", torch.tensor(emb, dtype=torch.float32), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.normalize(self.to_e(self.trunk(x)), dim=-1)
        return h @ self.E.T


class DistHead(nn.Module):
    """Predict continuous ê; score by distance to a decode table (raw E or lattice L)."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        table: np.ndarray,
        hidden: int = 128,
    ):
        super().__init__()
        self.trunk = Trunk(in_dim, hidden)
        self.to_e = nn.Linear(hidden, out_dim)
        self.register_buffer("E", torch.tensor(table, dtype=torch.float32), persistent=False)

    def forward_e(self, x: torch.Tensor) -> torch.Tensor:
        return self.to_e(self.trunk(x))

    def forward(self, x: torch.Tensor, temp: float) -> torch.Tensor:
        return dist_logits(self.forward_e(x), self.E, temp)


class LstmTrunk(nn.Module):
    """Compressed running idea-state (O(T) vs Transformer O(T²))."""

    def __init__(self, dim: int, hidden: int = 128, n_layers: int = 2):
        super().__init__()
        self.in_proj = nn.Linear(dim, hidden)
        self.lstm = nn.LSTM(
            hidden, hidden, num_layers=n_layers, batch_first=True, dropout=0.1 if n_layers > 1 else 0.0
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(self.in_proj(x))
        return h


class LatticeDrawer(nn.Module):
    """
    Address on lattice L, then disambiguate tokens inside the predicted drawer.

    Modes:
      id    — h·E token scores (token-id CE at train; seen-biased)
      geom  — ê_raw in GloVe space; −‖ê−E‖ inside drawer (geometry only)
    """

    def __init__(
        self,
        dim: int,
        lattice: np.ndarray,
        emb: np.ndarray,
        token_addr: np.ndarray,
        hidden: int = 128,
        backbone: str = "transformer",
        score_mode: str = "id",
    ):
        super().__init__()
        if backbone == "transformer":
            self.trunk: nn.Module = Trunk(dim, hidden)
        elif backbone == "lstm":
            self.trunk = LstmTrunk(dim, hidden)
        else:
            raise ValueError(backbone)
        self.backbone = backbone
        self.score_mode = score_mode
        self.to_e = nn.Linear(hidden, dim)  # next lattice point
        self.to_q = nn.Linear(hidden, dim)  # id-mode query
        self.to_raw = nn.Linear(hidden, dim)  # geom-mode ê in E-space
        self.register_buffer("L", torch.tensor(lattice, dtype=torch.float32), persistent=False)
        self.register_buffer("E", torch.tensor(emb, dtype=torch.float32), persistent=False)
        self.register_buffer(
            "token_addr", torch.tensor(token_addr, dtype=torch.long), persistent=False
        )

    def forward_h(self, x: torch.Tensor) -> torch.Tensor:
        return self.trunk(x)

    def addr_logits(self, h: torch.Tensor, temp: float) -> torch.Tensor:
        return dist_logits(self.to_e(h), self.L, temp)

    def forward_raw_e(self, h: torch.Tensor) -> torch.Tensor:
        return self.to_raw(h)

    def token_scores(self, h: torch.Tensor) -> torch.Tensor:
        q = F.normalize(self.to_q(h), dim=-1)
        e = F.normalize(self.E, dim=-1)
        return q @ e.T

    def token_dist_logits(self, h: torch.Tensor, temp: float) -> torch.Tensor:
        return dist_logits(self.forward_raw_e(h), self.E, temp)

    def drawer_token_logits(
        self,
        h: torch.Tensor,
        addr_for_mask: torch.Tensor,
        temp: float = 0.3,
    ) -> torch.Tensor:
        """Mask token scores to the drawer of addr_for_mask (B,T) address ids."""
        if self.score_mode == "geom":
            scores = self.token_dist_logits(h, temp)
        else:
            scores = self.token_scores(h)
        allowed = self.token_addr.view(1, 1, -1) == addr_for_mask.unsqueeze(-1)
        return scores.masked_fill(~allowed, -1.0e4)


def _mask_holdout(tgt: torch.Tensor, hold: torch.Tensor) -> torch.Tensor:
    return ~torch.isin(tgt.reshape(-1), hold)


def train_ce_model(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    holdout: set[int],
    epochs: int,
    seed: int,
    device: torch.device,
) -> nn.Module:
    torch.manual_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    hold_t = torch.tensor(sorted(holdout), device=device, dtype=torch.long)
    loader = DataLoader(
        TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)),
        batch_size=64,
        shuffle=True,
    )
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb[:, :-1])
            tgt = yb[:, 1:]
            allowed = _mask_holdout(tgt, hold_t)
            if int(allowed.sum()) == 0:
                continue
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1])[allowed], tgt.reshape(-1)[allowed]
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


def train_dist_model(
    model: DistHead,
    x: np.ndarray,
    y: np.ndarray,
    holdout: set[int],
    epochs: int,
    seed: int,
    device: torch.device,
    temp: float,
    ce_weight: float,
    pure_mse: bool,
    target_e: np.ndarray | None = None,
) -> DistHead:
    """
    target_e: optional next-vector supervision in the same space as ê / decode table.
    Defaults to x (input) when shapes match. For idea_aux, pass raw emb[seq] while x is concat.
    """
    torch.manual_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    hold_t = torch.tensor(sorted(holdout), device=device, dtype=torch.long)
    te = x if target_e is None else target_e
    loader = DataLoader(
        TensorDataset(
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(te, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long),
        ),
        batch_size=64,
        shuffle=True,
    )
    model.train()
    for _ in range(epochs):
        for xb, eb, yb in loader:
            xb, eb, yb = xb.to(device), eb.to(device), yb.to(device)
            e_hat = model.forward_e(xb[:, :-1])
            tgt = yb[:, 1:]
            allowed_2d = ~torch.isin(tgt, hold_t)
            if int(allowed_2d.sum()) == 0:
                continue
            mse = ((e_hat - eb[:, 1:]) ** 2)[allowed_2d].mean()
            if pure_mse or ce_weight <= 0:
                loss = mse
            else:
                logits = dist_logits(e_hat, model.E, temp)
                allowed = allowed_2d.reshape(-1)
                ce = F.cross_entropy(
                    logits.reshape(-1, model.E.shape[0])[allowed],
                    tgt.reshape(-1)[allowed],
                )
                loss = mse + ce_weight * ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


def ranking_metrics(
    logits: np.ndarray, gold: np.ndarray, mask: np.ndarray
) -> dict[str, float]:
    if int(mask.sum()) == 0:
        return {"mrr": float("nan"), "r1": float("nan"), "r5": float("nan"), "r10": float("nan")}
    lg = logits[mask]
    g = gold[mask]
    # rank of gold: 1 = best
    # argsort descending
    order = np.argsort(-lg, axis=1)
    # find position of g in each row
    matches = order == g[:, None]
    ranks = matches.argmax(axis=1) + 1  # 1-indexed
    # if somehow missing (shouldn't), rank = V
    missing = ~matches.any(axis=1)
    ranks[missing] = lg.shape[1]
    return {
        "mrr": float((1.0 / ranks).mean()),
        "r1": float((ranks == 1).mean()),
        "r5": float((ranks <= 5).mean()),
        "r10": float((ranks <= 10).mean()),
    }


def eval_logits(
    logits: np.ndarray,
    gold: np.ndarray,
    prev: np.ndarray,
    holdout: set[int],
    n_vocab: int,
    nearest: np.ndarray,
) -> dict[str, float]:
    hold_m = np.isin(gold, list(holdout))
    seen_m = ~hold_m
    pred = logits.argmax(-1)

    def acc(mask: np.ndarray) -> float:
        if int(mask.sum()) == 0:
            return float("nan")
        return float((pred[mask] == gold[mask]).mean())

    nn_base = nearest[prev] == gold
    hold = acc(hold_m)
    seen = acc(seen_m)
    seen_rank = ranking_metrics(logits, gold, seen_m)
    hold_rank = ranking_metrics(logits, gold, hold_m)
    return {
        "holdout_acc": hold,
        "seen_acc": seen,
        "holdout_over_seen": (hold / seen) if seen == seen and seen > 1e-8 else float("nan"),
        "chance": 1.0 / n_vocab,
        "holdout_minus_chance": hold - 1.0 / n_vocab,
        "nn_baseline_acc": float(nn_base.mean()),
        "seen_minus_nn_baseline": seen - float(nn_base[seen_m].mean()) if seen_m.any() else float("nan"),
        "holdout_n": float(hold_m.sum()),
        "seen_n": float(seen_m.sum()),
        "seen_mrr": seen_rank["mrr"],
        "seen_r5": seen_rank["r5"],
        "seen_r10": seen_rank["r10"],
        "holdout_mrr": hold_rank["mrr"],
        "holdout_r5": hold_rank["r5"],
        "holdout_r10": hold_rank["r10"],
        "addr_seen_acc": float("nan"),
        "addr_holdout_acc": float("nan"),
    }


def diagnose_slot_encode(
    cb: IdeaPositionCodebook, emb: np.ndarray
) -> dict[str, float]:
    """
    Probe the user's concern: is 'position within cluster' well-defined?

    Compares joint (c,s) encode vs cabinet-then-slot, and reports collisions /
    how much residual variance global shared drawers explain inside each cabinet.
    """
    joint = cb.encode(emb)
    cab = cb.encode_cabinet_then_slot(emb)
    disagree = float((joint.cluster != cab.cluster).mean() + (joint.slot != cab.slot).mean()) / 2.0
    addr_j = joint.cluster * cb.n_slots + joint.slot
    addr_c = cab.cluster * cb.n_slots + cab.slot
    n = len(emb)
    cov_j = len(np.unique(addr_j)) / n
    cov_c = len(np.unique(addr_c)) / n
    # within-cabinet residual fit of global σ
    assert cb.mu is not None and cb.sigma is not None
    resid_norms = []
    explained = []
    for c in range(cb.n_ideas):
        m = joint.cluster == c
        if int(m.sum()) < 2:
            continue
        r = emb[m] - cb.mu[c]
        r_norm = float((r ** 2).mean())
        recon_s = cb.sigma[joint.slot[m]]
        err = float(((r - recon_s) ** 2).mean())
        resid_norms.append(r_norm)
        explained.append(1.0 - err / (r_norm + 1e-8))
    # NN preservation: does encode(NN(w)) share cabinet with encode(w)?
    sim = emb @ emb.T
    np.fill_diagonal(sim, -np.inf)
    nn = sim.argmax(axis=1)
    same_cab = float((joint.cluster == joint.cluster[nn]).mean())
    same_addr = float((addr_j == addr_j[nn]).mean())
    return {
        "joint_vs_cabfirst_disagree": disagree,
        "coverage_joint": float(cov_j),
        "coverage_cabfirst": float(cov_c),
        "within_cab_resid_explained_by_sigma": float(np.mean(explained)) if explained else float("nan"),
        "mean_within_cab_resid": float(np.mean(resid_norms)) if resid_norms else float("nan"),
        "nn_same_cabinet": same_cab,
        "nn_same_address": same_addr,
    }


def _encode_seq(
    emb: np.ndarray,
    seq_ids: np.ndarray,
    cb: IdeaPositionCodebook,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (compose_x, cluster, slot) shaped like seq."""
    flat = emb[seq_ids.reshape(-1)]
    if mode == "joint":
        enc = cb.encode(flat)
    elif mode == "cabfirst":
        enc = cb.encode_cabinet_then_slot(flat)
    else:
        raise ValueError(mode)
    shape = seq_ids.shape
    x = enc.embedding.reshape(*shape, -1)
    c = enc.cluster.reshape(shape)
    s = enc.slot.reshape(shape)
    return x, c, s


def addr_logits_to_token_logits(addr_logits: np.ndarray, token_addr: np.ndarray) -> np.ndarray:
    """Expand (..., A) address logits to (..., V) by copying each token's address score."""
    return addr_logits[..., token_addr]


@torch.no_grad()
def logits_ce(model: nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    xb = torch.tensor(x, dtype=torch.float32, device=device)
    return model(xb[:, :-1]).cpu().numpy()


@torch.no_grad()
def logits_dist(model: DistHead, x: np.ndarray, temp: float, device: torch.device) -> np.ndarray:
    model.eval()
    xb = torch.tensor(x, dtype=torch.float32, device=device)
    return model(xb[:, :-1], temp).cpu().numpy()


def fit_codebook_grid(
    emb: np.ndarray,
    seed: int,
    grid: list[tuple[int, int]],
    *,
    pick: str = "recon",
    fixed_cs: tuple[int, int] | None = None,
) -> tuple[IdeaPositionCodebook, dict[str, Any]]:
    """
    pick:
      recon     — min val reconstruction (old; does NOT prefer larger C×S)
      coverage  — max catalog coverage (unique addresses / V); tie-break lower recon
      capacity  — max C×S among grid, then best coverage, then lower recon

    C×S may exceed V (empty invent slots). Previously C×S>V was dropped, which
    blocked larger cabinets.
    """
    if fixed_cs is not None:
        c, s = fixed_cs
        cb = IdeaPositionCodebook(c, s).fit(emb, seed=seed, peel="auto")
        cov = cb.catalog_coverage(emb)["coverage"]
        enc = cb.encode(emb)
        recon = float(((emb - enc.embedding) ** 2).mean())
        return cb, {
            "chosen_C": c,
            "chosen_S": s,
            "val_recon": recon,
            "peel": cb.peel_choice,
            "coverage": cov,
            "pick": "fixed",
            "capacity": float(c * s),
            "mean_drawer": float(len(emb) / max(cov * len(emb), 1e-8)),
            "trials": [{"C": c, "S": s, "recon_val": recon, "coverage_all": cov, "fixed": True}],
        }

    rng = np.random.default_rng(seed)
    n = len(emb)
    idx = rng.permutation(n)
    n_val = max(100, n // 5)
    val = emb[idx[:n_val]]
    train = emb[idx[n_val:]] if n > 2 * n_val else emb
    trials: list[dict[str, Any]] = []
    for c, s in grid:
        # Need C,S ≤ n points to fit; C×S may still exceed V (empty invent slots).
        if c < 1 or s < 1 or c > n or s > n:
            continue
        cb = IdeaPositionCodebook(c, s).fit(train, seed=seed, peel="auto")
        enc = cb.encode(val)
        recon = cb.compose(enc.cluster, enc.slot)
        err = float(((val - recon) ** 2).mean())
        cov = cb.catalog_coverage(emb)["coverage"]
        trials.append(
            {
                "C": c,
                "S": s,
                "capacity": c * s,
                "recon_val": err,
                "peel": cb.peel_choice,
                "coverage_all": cov,
            }
        )
    if not trials:
        raise ValueError("empty codebook grid")

    def rank_key(t: dict[str, Any]) -> tuple:
        # lower tuple wins
        if pick == "recon":
            return (t["recon_val"], -t["coverage_all"], -t["capacity"])
        if pick == "coverage":
            return (-t["coverage_all"], t["recon_val"], -t["capacity"])
        if pick == "capacity":
            return (-t["capacity"], -t["coverage_all"], t["recon_val"])
        raise ValueError(pick)

    best_t = min(trials, key=rank_key)
    c, s = int(best_t["C"]), int(best_t["S"])
    cb = IdeaPositionCodebook(c, s).fit(emb, seed=seed, peel="auto")
    cov = cb.catalog_coverage(emb)["coverage"]
    return cb, {
        "chosen_C": c,
        "chosen_S": s,
        "val_recon": float(best_t["recon_val"]),
        "peel": cb.peel_choice,
        "coverage": cov,
        "pick": pick,
        "capacity": float(c * s),
        "mean_drawer": float(n / max(cov * n, 1e-8)),
        "trials": trials,
    }


def run_one(
    emb: np.ndarray,
    seq_ids: np.ndarray,
    holdout: set[int],
    arm: str,
    seed: int,
    device: torch.device,
    epochs: int,
    temp: float,
    ce_weight: float,
    codebook: IdeaPositionCodebook | None,
    nearest: np.ndarray,
) -> dict[str, Any]:
    y = seq_ids
    n_train = int(0.8 * len(y))
    dim = emb.shape[1]
    n_vocab = emb.shape[0]
    gold_te = y[n_train:][:, 1:]
    prev_te = y[n_train:][:, :-1]
    addr_seen = float("nan")
    addr_hold = float("nan")
    eval_meta: dict[str, float] = {}
    decode_table_rows = float(n_vocab)
    mean_drawer_size = float("nan")

    _reset_peak_mem(device)
    rss_before = _rss_peak_mb()
    t_arm0 = time.perf_counter()
    t_train0 = time.perf_counter()

    if arm == "flat_untied":
        x = emb[seq_ids]
        model: nn.Module = FlatUntied(dim, n_vocab)
        model = train_ce_model(model, x[:n_train], y[:n_train], holdout, epochs, seed, device)
        train_s = time.perf_counter() - t_train0
        t_eval0 = time.perf_counter()
        lg = logits_ce(model, x[n_train:], device)
        eval_s = time.perf_counter() - t_eval0

    elif arm == "tied_ce":
        x = emb[seq_ids]
        model = TiedCE(dim, emb)
        model = train_ce_model(model, x[:n_train], y[:n_train], holdout, epochs, seed, device)
        train_s = time.perf_counter() - t_train0
        t_eval0 = time.perf_counter()
        lg = logits_ce(model, x[n_train:], device)
        eval_s = time.perf_counter() - t_eval0

    elif arm == "raw_dist":
        x = emb[seq_ids]
        model = DistHead(dim, dim, emb)
        model = train_dist_model(
            model, x[:n_train], y[:n_train], holdout, epochs, seed, device, temp, ce_weight, False
        )
        train_s = time.perf_counter() - t_train0
        t_eval0 = time.perf_counter()
        lg = logits_dist(model, x[n_train:], temp, device)
        eval_s = time.perf_counter() - t_eval0

    elif arm in ("idea_soft", "lattice"):
        assert codebook is not None
        x, _, _ = _encode_seq(emb, seq_ids, codebook, "joint")
        model = DistHead(dim, dim, emb)
        pure = arm == "lattice"
        model = train_dist_model(
            model,
            x[:n_train],
            y[:n_train],
            holdout,
            epochs,
            seed,
            device,
            temp,
            0.0 if pure else ce_weight,
            pure,
        )
        train_s = time.perf_counter() - t_train0
        t_eval0 = time.perf_counter()
        lg = logits_dist(model, x[n_train:], temp, device)
        eval_s = time.perf_counter() - t_eval0

    elif arm in ("lattice_A", "lattice_A_cabfirst"):
        assert codebook is not None
        mode = "cabfirst" if arm == "lattice_A_cabfirst" else "joint"
        x, clusters, slots = _encode_seq(emb, seq_ids, codebook, mode)
        L = codebook.composed_catalog()
        decode_table_rows = float(L.shape[0])
        if mode == "cabfirst":
            enc_all = codebook.encode_cabinet_then_slot(emb)
        else:
            enc_all = codebook.encode(emb)
        token_addr = enc_all.cluster * codebook.n_slots + enc_all.slot
        addr_y = clusters * codebook.n_slots + slots
        # mean tokens per occupied address
        _, counts = np.unique(token_addr, return_counts=True)
        mean_drawer_size = float(counts.mean())
        model = DistHead(dim, dim, L)
        model = _train_lattice_A(
            model,
            x[:n_train],
            addr_y[:n_train],
            y[:n_train],
            holdout,
            epochs,
            seed,
            device,
            temp,
            ce_weight,
        )
        train_s = time.perf_counter() - t_train0
        t_eval0 = time.perf_counter()
        addr_lg = logits_dist(model, x[n_train:], temp, device)
        eval_s = time.perf_counter() - t_eval0
        gold_addr = addr_y[n_train:][:, 1:]
        hold_m = np.isin(gold_te, list(holdout))
        seen_m = ~hold_m
        pred_a = addr_lg.argmax(-1)
        if seen_m.any():
            addr_seen = float((pred_a[seen_m] == gold_addr[seen_m]).mean())
        if hold_m.any():
            addr_hold = float((pred_a[hold_m] == gold_addr[hold_m]).mean())
        lg = addr_logits_to_token_logits(addr_lg, token_addr)

    elif arm == "idea_aux":
        assert codebook is not None
        compose, _, _ = _encode_seq(emb, seq_ids, codebook, "joint")
        raw = emb[seq_ids]
        x = np.concatenate([raw, compose], axis=-1)
        model = DistHead(2 * dim, dim, emb)
        model = train_dist_model(
            model,
            x[:n_train],
            y[:n_train],
            holdout,
            epochs,
            seed,
            device,
            temp,
            ce_weight,
            False,
            target_e=raw[:n_train],
        )
        train_s = time.perf_counter() - t_train0
        t_eval0 = time.perf_counter()
        lg = logits_dist(model, x[n_train:], temp, device)
        eval_s = time.perf_counter() - t_eval0

    elif arm in DRAWER_ARMS:
        assert codebook is not None
        x, clusters, slots = _encode_seq(emb, seq_ids, codebook, "joint")
        L = codebook.composed_catalog()
        decode_table_rows = float(L.shape[0] + emb.shape[0])  # L for addr + E for drawer
        enc_all = codebook.encode(emb)
        token_addr = enc_all.cluster * codebook.n_slots + enc_all.slot
        _, counts = np.unique(token_addr, return_counts=True)
        mean_drawer_size = float(counts.mean())
        addr_y = clusters * codebook.n_slots + slots
        backbone = "lstm" if arm == "lattice_drawer_lstm" else "transformer"
        score_mode = "geom" if arm in DRAWER_GEOM_ARMS else "id"
        geom_neg = arm == "lattice_drawer_geom_neg"
        model = LatticeDrawer(
            dim, L, emb, token_addr, backbone=backbone, score_mode=score_mode
        )
        raw_seq = emb[seq_ids] if score_mode == "geom" else None
        model = _train_lattice_drawer(
            model,
            x[:n_train],
            addr_y[:n_train],
            y[:n_train],
            holdout,
            epochs,
            seed,
            device,
            temp,
            ce_weight,
            raw_e=raw_seq[:n_train] if raw_seq is not None else None,
            geom_neg=geom_neg,
        )
        train_s = time.perf_counter() - t_train0
        lg, addr_lg, eval_meta = logits_lattice_drawer(model, x[n_train:], temp, device)
        eval_s = float(eval_meta.get("eval_forward_seconds", 0.0))
        gold_addr = addr_y[n_train:][:, 1:]
        hold_m = np.isin(gold_te, list(holdout))
        seen_m = ~hold_m
        pred_a = addr_lg.argmax(-1)
        if seen_m.any():
            addr_seen = float((pred_a[seen_m] == gold_addr[seen_m]).mean())
        if hold_m.any():
            addr_hold = float((pred_a[hold_m] == gold_addr[hold_m]).mean())

    else:
        raise ValueError(arm)

    wall_s = time.perf_counter() - t_arm0
    mem = _peak_mem_mb(device)
    n_params = sum(p.numel() for p in model.parameters())
    # Static table footprint (float32)
    table_mb = 0.0
    for buf in model.buffers():
        table_mb += buf.numel() * buf.element_size() / (1024.0 ** 2)
    param_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024.0 ** 2)

    metrics = eval_logits(lg, gold_te, prev_te, holdout, n_vocab, nearest)
    metrics["addr_seen_acc"] = addr_seen
    metrics["addr_holdout_acc"] = addr_hold
    metrics.update(
        {
            "train_seconds": float(train_s),
            "eval_seconds": float(eval_s),
            "wall_seconds": float(wall_s),
            "peak_alloc_mb": float(mem["peak_alloc_mb"]),
            "peak_reserved_mb": float(mem["peak_reserved_mb"]),
            "rss_peak_mb": float(mem["rss_peak_mb"]),
            "rss_delta_mb": float(mem["rss_peak_mb"] - rss_before),
            "param_mb": float(param_mb),
            "table_buffer_mb": float(table_mb),
            "decode_table_rows": decode_table_rows,
            "mean_drawer_size": mean_drawer_size,
            **{k: float(v) for k, v in eval_meta.items()},
        }
    )
    return {"arm": arm, "seed": seed, "n_params": int(n_params), **metrics}


def _train_lattice_A(
    model: DistHead,
    x: np.ndarray,
    addr_y: np.ndarray,
    token_y: np.ndarray,
    holdout: set[int],
    epochs: int,
    seed: int,
    device: torch.device,
    temp: float,
    ce_weight: float,
) -> DistHead:
    """MSE to next compose (in x) + CE over address ids; holdout masked by token id."""
    torch.manual_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    hold_t = torch.tensor(sorted(holdout), device=device, dtype=torch.long)
    loader = DataLoader(
        TensorDataset(
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(addr_y, dtype=torch.long),
            torch.tensor(token_y, dtype=torch.long),
        ),
        batch_size=64,
        shuffle=True,
    )
    model.train()
    for _ in range(epochs):
        for xb, ab, tb in loader:
            xb, ab, tb = xb.to(device), ab.to(device), tb.to(device)
            e_hat = model.forward_e(xb[:, :-1])
            addr_tgt = ab[:, 1:]
            tok_tgt = tb[:, 1:]
            allowed_2d = ~torch.isin(tok_tgt, hold_t)
            if int(allowed_2d.sum()) == 0:
                continue
            mse = ((e_hat - xb[:, 1:]) ** 2)[allowed_2d].mean()
            logits = dist_logits(e_hat, model.E, temp)
            allowed = allowed_2d.reshape(-1)
            ce = F.cross_entropy(
                logits.reshape(-1, model.E.shape[0])[allowed],
                addr_tgt.reshape(-1)[allowed],
            )
            loss = mse + ce_weight * ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


def _train_lattice_drawer(
    model: LatticeDrawer,
    x: np.ndarray,
    addr_y: np.ndarray,
    token_y: np.ndarray,
    holdout: set[int],
    epochs: int,
    seed: int,
    device: torch.device,
    temp: float,
    ce_weight: float,
    tok_weight: float = 1.0,
    raw_e: np.ndarray | None = None,
    geom_neg: bool = False,
) -> LatticeDrawer:
    """
    Address CE (+ MSE to next μ+σ).

    id mode: gold-drawer token CE via h·E (holdout targets masked).
    geom mode: MSE(ê_raw, E[next]) on seen; optional dist-CE over full E
               (holdout rows compete as negatives; never as CE targets).
    """
    torch.manual_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    hold_t = torch.tensor(sorted(holdout), device=device, dtype=torch.long)
    if raw_e is None:
        loader = DataLoader(
            TensorDataset(
                torch.tensor(x, dtype=torch.float32),
                torch.tensor(addr_y, dtype=torch.long),
                torch.tensor(token_y, dtype=torch.long),
            ),
            batch_size=64,
            shuffle=True,
        )
        use_raw = False
    else:
        loader = DataLoader(
            TensorDataset(
                torch.tensor(x, dtype=torch.float32),
                torch.tensor(addr_y, dtype=torch.long),
                torch.tensor(token_y, dtype=torch.long),
                torch.tensor(raw_e, dtype=torch.float32),
            ),
            batch_size=64,
            shuffle=True,
        )
        use_raw = True
    model.train()
    for _ in range(epochs):
        for batch in loader:
            if use_raw:
                xb, ab, tb, eb = batch
                eb = eb.to(device)
            else:
                xb, ab, tb = batch
            xb, ab, tb = xb.to(device), ab.to(device), tb.to(device)
            h = model.forward_h(xb[:, :-1])
            addr_tgt = ab[:, 1:]
            tok_tgt = tb[:, 1:]
            allowed_2d = ~torch.isin(tok_tgt, hold_t)
            if int(allowed_2d.sum()) == 0:
                continue
            e_hat = model.to_e(h)
            mse = ((e_hat - xb[:, 1:]) ** 2)[allowed_2d].mean()
            a_logits = dist_logits(e_hat, model.L, temp)
            allowed = allowed_2d.reshape(-1)
            addr_ce = F.cross_entropy(
                a_logits.reshape(-1, a_logits.shape[-1])[allowed],
                addr_tgt.reshape(-1)[allowed],
            )
            loss = mse + ce_weight * addr_ce

            if model.score_mode == "geom":
                assert use_raw
                e_raw = model.forward_raw_e(h)
                mse_raw = ((e_raw - eb[:, 1:]) ** 2)[allowed_2d].mean()
                loss = loss + mse_raw
                if geom_neg:
                    # Holdout rows sit in E and act as negatives; targets stay seen-only.
                    d_logits = dist_logits(e_raw, model.E, temp)
                    tok_ce = F.cross_entropy(
                        d_logits.reshape(-1, d_logits.shape[-1])[allowed],
                        tok_tgt.reshape(-1)[allowed],
                    )
                    loss = loss + tok_weight * tok_ce
            else:
                t_logits = model.drawer_token_logits(h, addr_tgt, temp=temp)
                tok_ce = F.cross_entropy(
                    t_logits.reshape(-1, t_logits.shape[-1])[allowed],
                    tok_tgt.reshape(-1)[allowed],
                )
                loss = loss + tok_weight * tok_ce

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


@torch.no_grad()
def logits_lattice_drawer(
    model: LatticeDrawer, x: np.ndarray, temp: float, device: torch.device
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Returns (token_logits, addr_logits, cost meta)."""
    model.eval()
    xb = torch.tensor(x, dtype=torch.float32, device=device)
    t0 = time.perf_counter()
    h = model.forward_h(xb[:, :-1])
    a_lg = model.addr_logits(h, temp)
    pred_a = a_lg.argmax(-1)
    t_lg = model.drawer_token_logits(h, pred_a, temp=temp)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    eval_s = time.perf_counter() - t0
    act_bytes = float(
        h.numel() * h.element_size()
        + a_lg.numel() * a_lg.element_size()
        + t_lg.numel() * t_lg.element_size()
    )
    return (
        t_lg.cpu().numpy(),
        a_lg.cpu().numpy(),
        {"eval_forward_seconds": eval_s, "eval_activation_mb": act_bytes / (1024.0 ** 2)},
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--glove",
        default=str(Path(__file__).resolve().parents[1] / "data" / "glove" / "glove.6B.50d.txt"),
    )
    ap.add_argument("--max-vocab", type=int, default=1000)
    ap.add_argument("--n-seq", type=int, default=800)
    ap.add_argument("--seq-len", type=int, default=24)
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--temp", type=float, default=0.3)
    ap.add_argument("--ce-weight", type=float, default=0.25)
    ap.add_argument("--walk", choices=["det_nn", "stoch_knn"], default="det_nn")
    ap.add_argument("--knn", type=int, default=16)
    ap.add_argument(
        "--arms",
        nargs="+",
        default=["flat_untied", "tied_ce", "raw_dist", "lattice_A"],
        help="Default = Phase 1.5 baseline head-to-head (see PHASE1_NEXT.md).",
    )
    ap.add_argument(
        "--grid",
        default="64,8;128,4;128,8;256,8;256,16;512,8;512,16",
        help="Codebook (C,S) grid as C,S;C,S;... (C×S may exceed V).",
    )
    ap.add_argument(
        "--codebook-pick",
        choices=["recon", "coverage", "capacity"],
        default="coverage",
        help="How to choose (C,S): recon=old (no size bias); coverage=max unique addrs; capacity=max C×S.",
    )
    ap.add_argument(
        "--fixed-cs",
        default="",
        help="Force C,S (e.g. 256,8); skips grid search.",
    )
    ap.add_argument(
        "--out",
        default=str(
            Path(__file__).resolve().parents[1]
            / "public"
            / "data"
            / "experiment_phase1_real_emb.json"
        ),
    )
    args = ap.parse_args()
    glove_path = Path(args.glove)
    if not glove_path.exists():
        raise SystemExit(f"Missing {glove_path}. Run: python3 phase1_download_glove.py")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"PHASE1 device={device} vocab≤{args.max_vocab} walk={args.walk} arms={args.arms} "
        f"codebook_pick={args.codebook_pick} fixed_cs={args.fixed_cs or '-'}",
        flush=True,
    )
    t0 = time.time()
    words, emb = load_glove(glove_path, args.max_vocab)
    print(f"Loaded {len(words)}×{emb.shape[1]} embeddings", flush=True)

    grid = []
    for part in args.grid.split(";"):
        part = part.strip()
        if not part:
            continue
        c_s = part.split(",")
        grid.append((int(c_s[0]), int(c_s[1])))
    if not grid and not args.fixed_cs:
        raise SystemExit("Empty codebook grid")
    fixed_cs: tuple[int, int] | None = None
    if args.fixed_cs.strip():
        a, b = args.fixed_cs.split(",")
        fixed_cs = (int(a), int(b))
    cb0, meta0 = fit_codebook_grid(
        emb, seed=0, grid=grid, pick=args.codebook_pick, fixed_cs=fixed_cs
    )
    print(
        f"1.1 codebook chosen C={meta0['chosen_C']} S={meta0['chosen_S']} "
        f"cap={meta0.get('capacity', meta0['chosen_C']*meta0['chosen_S']):.0f} "
        f"peel={meta0['peel']} cov={meta0['coverage']:.3f} "
        f"drawer≈{meta0.get('mean_drawer', float('nan')):.2f} "
        f"recon={meta0['val_recon']:.5f} pick={meta0.get('pick')}",
        flush=True,
    )
    slot_diag0 = diagnose_slot_encode(cb0, emb)
    print(f"1.1 slot/position diagnostic: {slot_diag0}", flush=True)

    nearest = _nn_graph(emb, max(2, args.knn))[:, 0]
    seeds = list(range(args.n_seeds))
    runs: list[dict[str, Any]] = []
    codebooks_meta = []
    walk_meta_last: dict[str, float] = {}

    for seed in seeds:
        holdout = choose_type_holdout(len(words), args.holdout_frac, seed)
        seq, walk_meta = build_sequences(
            emb, args.n_seq, args.seq_len, seed=seed + 11, walk=args.walk, knn=args.knn
        )
        walk_meta_last = walk_meta
        cb, meta = fit_codebook_grid(
            emb, seed=seed, grid=grid, pick=args.codebook_pick, fixed_cs=fixed_cs
        )
        codebooks_meta.append({"seed": seed, **meta})
        print(
            f"seed {seed}: holdout={len(holdout)} C,S=({meta['chosen_C']},{meta['chosen_S']}) "
            f"cap={meta.get('capacity', meta['chosen_C']*meta['chosen_S']):.0f} "
            f"cov={meta['coverage']:.3f} drawer≈{meta.get('mean_drawer', float('nan')):.2f} "
            f"nn_baseline={walk_meta['nn_baseline_acc']:.3f}",
            flush=True,
        )
        needs_cb = {
            "idea_soft",
            "lattice",
            "lattice_A",
            "lattice_A_cabfirst",
            "idea_aux",
            "lattice_drawer",
            "lattice_drawer_lstm",
            "lattice_drawer_geom",
            "lattice_drawer_geom_neg",
        }
        slot_diag = diagnose_slot_encode(cb, emb)
        print(f"  slot_diag: {slot_diag}", flush=True)
        for arm in args.arms:
            r = run_one(
                emb,
                seq,
                holdout,
                arm,
                seed,
                device,
                args.max_epochs,
                args.temp,
                args.ce_weight,
                cb if arm in needs_cb else None,
                nearest,
            )
            r.update(
                {
                    "n_vocab": len(words),
                    "n_holdout_types": len(holdout),
                    "codebook_C": meta["chosen_C"],
                    "codebook_S": meta["chosen_S"],
                    "catalog_coverage": meta["coverage"],
                    "walk": args.walk,
                    "walk_nn_baseline": walk_meta["nn_baseline_acc"],
                    "slot_diag": slot_diag,
                }
            )
            extra = ""
            if not np.isnan(r.get("addr_holdout_acc", float("nan"))):
                extra = (
                    f" addr_seen={r['addr_seen_acc']:.3f} "
                    f"addr_hold={r['addr_holdout_acc']:.3f}"
                )
            peak = r["peak_alloc_mb"]
            peak_s = f"{peak:.1f}MB" if peak == peak else f"rss={r['rss_peak_mb']:.0f}MB"
            print(
                f"→ s{seed}/{arm:22s} "
                f"seen={r['seen_acc']:.3f} hold={r['holdout_acc']:.3f} "
                f"sMRR={r['seen_mrr']:.3f} hMRR={r['holdout_mrr']:.3f} "
                f"t={r['train_seconds']:.1f}s/{r['eval_seconds']:.2f}s "
                f"peak={peak_s} params={r['n_params']} "
                f"drawer≈{r['mean_drawer_size']:.2f}{extra}",
                flush=True,
            )
            runs.append(r)

    by: dict[str, list] = {}
    for r in runs:
        by.setdefault(r["arm"], []).append(r)
    metrics = [
        "holdout_acc",
        "seen_acc",
        "holdout_over_seen",
        "holdout_minus_chance",
        "seen_mrr",
        "holdout_mrr",
        "seen_r5",
        "holdout_r5",
        "seen_minus_nn_baseline",
        "addr_seen_acc",
        "addr_holdout_acc",
        "n_params",
        "train_seconds",
        "eval_seconds",
        "wall_seconds",
        "peak_alloc_mb",
        "peak_reserved_mb",
        "rss_peak_mb",
        "param_mb",
        "table_buffer_mb",
        "mean_drawer_size",
        "decode_table_rows",
    ]
    summary = {
        a: {
            m: mean_ci_95([float(x[m]) for x in rs if x[m] == x[m]])
            for m in metrics
            if any(x[m] == x[m] for x in rs)
        }
        for a, rs in sorted(by.items())
    }

    def mean_of(arm: str, key: str) -> float:
        if arm not in summary or key not in summary[arm]:
            return float("nan")
        return summary[arm][key]["mean"]

    ctrl_candidates = [
        mean_of(a, "holdout_acc")
        for a in ("tied_ce", "raw_dist")
        if a in summary and "holdout_acc" in summary[a]
    ]
    stronger_ctrl_hold = max(ctrl_candidates) if ctrl_candidates else -1.0
    ctrl_mrr = [
        mean_of(a, "holdout_mrr")
        for a in ("tied_ce", "raw_dist")
        if a in summary and "holdout_mrr" in summary[a]
    ]
    stronger_ctrl_mrr = max(ctrl_mrr) if ctrl_mrr else -1.0
    idea_eval_arms = [a for a in IDEA_ARMS if a in summary]
    ideas_beat_acc = any(
        mean_of(a, "holdout_acc") > stronger_ctrl_hold + 0.02 for a in idea_eval_arms
    )
    ideas_beat_mrr = any(
        mean_of(a, "holdout_mrr") > stronger_ctrl_mrr + 0.02 for a in idea_eval_arms
    )
    addr_arms = (
        "lattice_A",
        "lattice_A_cabfirst",
        "lattice_drawer",
        "lattice_drawer_lstm",
        "lattice_drawer_geom",
        "lattice_drawer_geom_neg",
    )
    ideas_beat_addr = any(
        mean_of(a, "addr_holdout_acc") > 0.5
        for a in addr_arms
        if a in summary and "addr_holdout_acc" in summary.get(a, {})
    )
    drawer_beats_lattice_a = any(
        mean_of(a, "holdout_acc") > mean_of("lattice_A", "holdout_acc") + 0.02
        for a in DRAWER_ARMS
        if a in summary and "lattice_A" in summary
    )
    geom_beats_id_drawer = False
    if "lattice_drawer" in summary:
        geom_beats_id_drawer = any(
            mean_of(a, "holdout_acc") > mean_of("lattice_drawer", "holdout_acc") + 0.02
            for a in DRAWER_GEOM_ARMS
            if a in summary
        )
    # Task learnable: some arm approaches NN baseline on seen (det_nn)
    nn_base = float(walk_meta_last.get("nn_baseline_acc", 0.0))
    best_seen = max((summary[a]["seen_acc"]["mean"] for a in summary), default=0.0)
    task_ok = best_seen >= max(0.25, 0.5 * nn_base) if args.walk == "det_nn" else best_seen > 0.05

    # Phase 1.5 claims (PHASE1_NEXT.md) — score vs flat / tied separately from raw_dist
    flat_h = mean_of("flat_untied", "holdout_acc")
    tied_h = mean_of("tied_ce", "holdout_acc")
    raw_h = mean_of("raw_dist", "holdout_acc")
    lat_h = mean_of("lattice_A", "holdout_acc")
    lat_addr = mean_of("lattice_A", "addr_holdout_acc")
    c1 = ("flat_untied" not in summary) or (flat_h == flat_h and flat_h <= 0.02)
    c2 = ("tied_ce" not in summary) or (tied_h == tied_h and tied_h >= 0.40)
    c3 = (
        "raw_dist" in summary
        and "tied_ce" in summary
        and raw_h == raw_h
        and tied_h == tied_h
        and raw_h >= tied_h + 0.05
    )
    c4 = (
        "lattice_A" in summary
        and lat_h == lat_h
        and lat_h >= 0.60
        and (lat_addr != lat_addr or lat_addr >= 0.75)  # nan addr → skip addr part
    )
    if "lattice_A" in summary and lat_addr == lat_addr:
        c4 = lat_h >= 0.60 and lat_addr >= 0.75
    c5 = (
        "lattice_A" in summary
        and "flat_untied" in summary
        and lat_h == lat_h
        and flat_h == flat_h
        and lat_h >= flat_h + 0.50
    )
    c6 = (
        "lattice_A" in summary
        and "tied_ce" in summary
        and lat_h == lat_h
        and tied_h == tied_h
        and lat_h >= tied_h + 0.02
    )
    c7 = (
        "lattice_A" in summary
        and "raw_dist" in summary
        and lat_h == lat_h
        and raw_h == raw_h
        and lat_h >= raw_h + 0.02
    )
    if c7:
        p15 = "P15_IDEAS_BEAT_RAW"
    elif c6 and c1 and c4:
        p15 = "P15_IDEAS_BEAT_TIED"
    elif c1 and c4 and c5:
        p15 = "P15_BASELINE_TABLE_OK"
    elif task_ok:
        p15 = "P15_PARTIAL"
    else:
        p15 = "P15_FAIL"
    if c3 and not c7 and task_ok:
        p15_probe = "P15_RAW_WINS_PROBE"
    else:
        p15_probe = "P15_PROBE_MIXED"

    claims = [
        {
            "claim": "1.1 codebook coverage mean>0.3 OR V large",
            "supported": float(np.mean([m["coverage"] for m in codebooks_meta])) > 0.25,
        },
        {
            "claim": "task learnable (seen vs nn-baseline / floor)",
            "supported": bool(task_ok),
            "best_seen": best_seen,
            "nn_baseline": nn_base,
        },
        {
            "claim": "Ideas beat max(tied_ce, raw_dist) on holdout acc by >0.02",
            "supported": bool(ideas_beat_acc),
            "stronger_control": stronger_ctrl_hold,
        },
        {
            "claim": "Ideas beat max(tied_ce, raw_dist) on holdout MRR by >0.02",
            "supported": bool(ideas_beat_mrr),
            "stronger_control": stronger_ctrl_mrr,
        },
        {"claim": "C1 flat_untied hold≤0.02 (plague)", "supported": bool(c1)},
        {"claim": "C2 tied_ce hold≥0.40", "supported": bool(c2)},
        {"claim": "C3 raw_dist hold≥tied+0.05", "supported": bool(c3)},
        {"claim": "C4 lattice_A hold≥0.60 and addr_hold≥0.75", "supported": bool(c4)},
        {"claim": "C5 lattice_A hold≥flat+0.50", "supported": bool(c5)},
        {"claim": "C6 lattice_A hold≥tied+0.02", "supported": bool(c6)},
        {"claim": "C7 lattice_A hold≥raw_dist+0.02", "supported": bool(c7)},
    ]
    ideas_help = ideas_beat_acc or ideas_beat_mrr
    verd = {
        "overall": (
            "PHASE1_PASS"
            if task_ok and ideas_help
            else ("PHASE1_TASK_OK_NO_IDEA_WIN" if task_ok else "PHASE1_TASK_NOT_LEARNED")
        ),
        "phase15": p15,
        "phase15_probe": p15_probe,
        "task_learnable": bool(task_ok),
        "ideas_beat_controls": bool(ideas_help),
        "ideas_beat_tied": bool(c6),
        "ideas_beat_flat": bool(c5),
        "lattice_address_ok": bool(ideas_beat_addr),
        "claims": claims
        + [
            {
                "claim": "lattice addr_holdout_acc mean>0.5 (closed lattice loop)",
                "supported": bool(ideas_beat_addr),
            },
            {
                "claim": "drawer arms beat lattice_A token holdout by >0.02",
                "supported": bool(drawer_beats_lattice_a),
            },
            {
                "claim": "geom drawer beats id-CE drawer holdout by >0.02",
                "supported": bool(geom_beats_id_drawer),
            },
        ],
        "drawer_beats_lattice_A": bool(drawer_beats_lattice_a),
        "geom_beats_id_drawer": bool(geom_beats_id_drawer),
        "audit": "GO_WITH_GUARDS + Phase 1.5 claims (C1–C7)",
        "slot_diag_seed0": slot_diag0,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Phase 1 geometric drawer decode + time/mem",
                "protocol": (
                    f"walk={args.walk}; type holdout; "
                    "geom: ê_raw MSE + drawer −‖ê−E‖; "
                    "geom_neg: + dist-CE over full E (holdouts as negatives); "
                    "per-arm train/eval seconds + peak MB."
                ),
                "config": vars(args) | {"device": str(device), "seeds": seeds},
                "walk_meta": walk_meta_last,
                "codebook_selection_seed0": meta0,
                "slot_diag_seed0": slot_diag0,
                "codebooks_per_seed": codebooks_meta,
                "runs": runs,
                "summary": summary,
                "verdict": verd,
                "elapsed_seconds": time.time() - t0,
            },
            indent=2,
            default=str,
        )
    )
    print("\n=== VERDICT ===")
    print(json.dumps(verd, indent=2))
    print(f"\nnn_baseline (predict 1-NN of prev)={nn_base:.3f} walk={args.walk}")
    print("=== means ===")
    for a, e in summary.items():
        line = (
            f"{a:22s} seen={e['seen_acc']['mean']:.3f} hold={e['holdout_acc']['mean']:.3f} "
            f"sMRR={e['seen_mrr']['mean']:.3f} hMRR={e['holdout_mrr']['mean']:.3f} "
            f"Δnn={e['seen_minus_nn_baseline']['mean']:+.3f}"
        )
        if "addr_holdout_acc" in e:
            line += (
                f" addr_s={e['addr_seen_acc']['mean']:.3f} "
                f"addr_h={e['addr_holdout_acc']['mean']:.3f}"
            )
        if "train_seconds" in e:
            peak = e.get("peak_alloc_mb", {}).get("mean", float("nan"))
            peak_s = f"{peak:.1f}MB" if peak == peak else f"rss={e['rss_peak_mb']['mean']:.0f}"
            line += (
                f" | t={e['train_seconds']['mean']:.1f}s "
                f"eval={e['eval_seconds']['mean']:.2f}s peak={peak_s} "
                f"params={e['n_params']['mean']:.0f}"
            )
        print(line)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
