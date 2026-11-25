#!/usr/bin/env python3
"""
Contractive Energy-Score free emit gate (IMM-44).

Hypothesis (falsifiable)
  Orthogonal norm-matched state x=[μ;σ] + train-time basin noise
  ξ~N(0,τ²I) with τ≈0.25 d_min + Energy Score β=1 (M=8) + unrolled free
  BPTT T=4 (zero snap between steps; NN-decode only at readout) can replace
  hard law+rebuild as the emit lock.

Keep ON (honest scaffolds, not the emit lock under test)
  text_traj_icl OR e2e_middle_Lk
  shared_cab_prior
Turn OFF for the candidate arm
  hard_law_rebuild (reported only as baseline)

Gates (pre-registered)
  Contraction ρ = ||ŷ(x+ξ)−y|| / ||ξ||  — need ρ < 0.7 for damping claim
  free_yhat_nn_snap (zero rebuild between steps): t1≥0.90, t4≥0.75
  vs hard_law_rebuild + soft_snap baselines; fair compose must not tank
  Honesty: query-only cold k still chance; unlabeled window still needed
  public_beat_claim=false unless earned; is_general_model=false
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_open_english_walks_compare import EmbMiddle
from experiment_slot_rotation import (
    D_MU,
    D_SLOT,
    N_SLOTS,
    NOISE,
    TRAIN_SLOTS,
    build_world,
    compose,
    nearest,
)
from experiment_slot_spine import SlotReg, address, step_target, train_slot_reg

# Fixed law bank (same family as emit-lock / constrained-emit suites)
LAWS = ("plus1", "plus3", "mirror", "synonym_stay", "hypernym_move")


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_parent(n_cabinets: int) -> np.ndarray:
    """Pair-parent map for hypernym_move (even→+1, odd→-1)."""
    parent = np.arange(n_cabinets, dtype=np.int64)
    parent[0::2] = np.minimum(parent[0::2] + 1, n_cabinets - 1)
    parent[1::2] = np.maximum(parent[1::2] - 1, 0)
    return parent


def apply_law(c, s, law_name: str, parent: np.ndarray, n_slots: int):
    c = int(c)
    s = int(s)
    if law_name == "plus1":
        return c, (s + 1) % n_slots
    if law_name == "plus3":
        return c, (s + 3) % n_slots
    if law_name == "mirror":
        return c, (-s) % n_slots
    if law_name == "synonym_stay":
        return c, s
    if law_name == "hypernym_move":
        return int(parent[c]), s
    raise ValueError(law_name)


# ---------------------------------------------------------------------------
# Pre-registered gates
# ---------------------------------------------------------------------------

EMIT_GATES = {
    "t1_addr": (">=", 0.90),
    "t4_addr": (">=", 0.75),
    "zero_addr": ("<=", 0.08),
    "shuffle_addr": ("<=", 0.20),
}

CONTRACTION_GATE = ("rho_mean", "<", 0.70)

HONESTY_GATES = {
    "cold_query_k": ("<=", 0.35),  # must stay ~chance (1/5=0.20)
    "e2e_unlabeled_k": (">=", 0.50),  # unlabeled window still needed / works
    "fair_compose_floor": (">=", 0.40),  # must not tank vs chance geometry
}

SOFT_SNAP_EXPECT_FAIL = True  # soft_snap should stay below emit gates


def check_gate(op: str, val: float, thr: float) -> bool:
    if op == ">=":
        return float(val) >= thr
    if op == "<=":
        return float(val) <= thr
    if op == "<":
        return float(val) < thr
    if op == ">":
        return float(val) > thr
    raise ValueError(op)


def cos_mean(a: np.ndarray, b: np.ndarray) -> float:
    an = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)
    bn = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-8)
    return float((an * bn).sum(-1).mean())


# ---------------------------------------------------------------------------
# Orthogonal norm-matched lattice: x = [μ; σ]
# ---------------------------------------------------------------------------


class OrthoNormLattice:
    """Cabinet μ and slot σ live in orthogonal halves with matched unit norms."""

    def __init__(
        self,
        n_cabinets: int,
        n_slots: int,
        d: int,
        seed: int,
        n_vocab: int = 0,
    ):
        assert d % 2 == 0, "d must be even for [μ;σ] split"
        self.n_cabinets = int(n_cabinets)
        self.n_slots = int(n_slots)
        self.d = int(d)
        self.d_half = d // 2
        self.n_vocab = int(n_vocab)
        rng = np.random.default_rng(seed)

        # Orthonormal μ bank in R^{d/2}
        raw = rng.normal(size=(n_cabinets, self.d_half)).astype(np.float64)
        q, _ = np.linalg.qr(raw.T)
        # QR gives (d_half, d_half) if n_cabinets > d_half — pad via successive GS
        mu = np.zeros((n_cabinets, self.d_half), dtype=np.float64)
        if n_cabinets <= self.d_half:
            mu[:n_cabinets] = q[:, :n_cabinets].T
        else:
            # fill first d_half orthonormal, then random orthog leftovers normalized
            mu[: self.d_half] = q.T
            for i in range(self.d_half, n_cabinets):
                v = rng.normal(size=self.d_half)
                for j in range(i):
                    v = v - np.dot(v, mu[j]) * mu[j]
                n = np.linalg.norm(v)
                if n < 1e-8:
                    v = rng.normal(size=self.d_half)
                    n = np.linalg.norm(v)
                mu[i] = v / n
        self.mu = mu.astype(np.float32)

        # Unit-norm σ ring in R^{d/2} (2D plane embedded, remaining dims ~0)
        # Norm-matched: ||σ_s|| = ||μ_c|| = 1
        angles = 2 * np.pi * np.arange(n_slots) / n_slots
        sigma = np.zeros((n_slots, self.d_half), dtype=np.float64)
        sigma[:, 0] = np.cos(angles)
        sigma[:, 1] = np.sin(angles)
        # small isotropic jitter in remaining dims, then re-normalize to unit
        if self.d_half > 2:
            jitter = 0.02 * rng.normal(size=(n_slots, self.d_half - 2))
            sigma[:, 2:] = jitter
            sigma /= np.linalg.norm(sigma, axis=1, keepdims=True) + 1e-12
        self.sigma = sigma.astype(np.float32)

        # optional word table (addr → synthetic label)
        self.addr_to_word = {
            c * n_slots + s: f"w{c}_{s}" for c in range(n_cabinets) for s in range(n_slots)
        }

    def pack(self, c: np.ndarray, s: np.ndarray) -> np.ndarray:
        c = np.asarray(c, dtype=np.int64)
        s = np.asarray(s, dtype=np.int64)
        return np.concatenate([self.mu[c], self.sigma[s]], axis=-1).astype(np.float32)

    def encode(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=np.float32)
        mu_part = x[..., : self.d_half]
        sig_part = x[..., self.d_half :]
        # nearest μ / σ by cosine (unit banks)
        c = (mu_part @ self.mu.T).argmax(axis=-1).astype(np.int64)
        s = (sig_part @ self.sigma.T).argmax(axis=-1).astype(np.int64)
        a = c * self.n_slots + s
        return a, c, s

    def rebuild(self, c: np.ndarray, s: np.ndarray) -> np.ndarray:
        return self.pack(c, s)

    def snap(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a, c, s = self.encode(x)
        return self.rebuild(c, s), a

    def catalog(self) -> np.ndarray:
        rows = []
        for c in range(self.n_cabinets):
            for s in range(self.n_slots):
                rows.append(self.pack(np.array([c]), np.array([s]))[0])
        return np.stack(rows).astype(np.float32)

    def min_pair_distance(self, sample: int = 4096, seed: int = 0) -> float:
        """Approx d_min over distinct legal lattice points."""
        rng = np.random.default_rng(seed)
        n = self.n_cabinets * self.n_slots
        cat = self.catalog()
        if n <= sample:
            idx = np.arange(n)
        else:
            idx = rng.choice(n, size=sample, replace=False)
        pts = cat[idx]
        # pairwise min among sample (chunked)
        dmin = np.inf
        for i in range(0, len(pts), 256):
            chunk = pts[i : i + 256]
            # distances to all sampled pts
            d = np.linalg.norm(chunk[:, None, :] - pts[None, :, :], axis=-1)
            # mask self
            for j, gi in enumerate(range(i, min(i + 256, len(pts)))):
                d[j, gi] = np.inf
            dmin = min(dmin, float(d.min()))
        return float(dmin)


def sample_cs(lat: OrthoNormLattice, cabs, slots, n, rng):
    cabs = np.asarray(cabs, dtype=np.int64)
    slots = np.asarray(slots, dtype=np.int64)
    c = rng.choice(cabs, size=n)
    s = rng.choice(slots, size=n)
    a = c * lat.n_slots + s
    x = lat.pack(c, s)
    return x, c, s, a


def apply_law_cs(c, s, law_name, parent, n_slots):
    return apply_law(c, s, law_name, parent, n_slots)


def gold_step(lat, parent, x, law_id):
    _, c, s = lat.encode(x)
    law_id = np.asarray(law_id, dtype=np.int64)
    cp = np.empty_like(c)
    sp = np.empty_like(s)
    for i, li in enumerate(law_id):
        cp[i], sp[i] = apply_law_cs(c[i], s[i], LAWS[int(li)], parent, lat.n_slots)
    y = lat.rebuild(cp, sp)
    a = cp * lat.n_slots + sp
    return y, a, cp, sp


def gold_rollout(lat, parent, x0, law_id, T):
    x = x0
    a = None
    for _ in range(T):
        x, a, _, _ = gold_step(lat, parent, x, law_id)
    assert a is not None
    return x, a


def make_law_batch(lat, cabs, slots, n_per_law, parent, rng):
    xs, laws, yaddr, yx = [], [], [], []
    for li, name in enumerate(LAWS):
        x, c, s, _ = sample_cs(lat, cabs, slots, n_per_law, rng)
        cp = np.empty_like(c)
        sp = np.empty_like(s)
        for i in range(n_per_law):
            cp[i], sp[i] = apply_law_cs(int(c[i]), int(s[i]), name, parent, lat.n_slots)
        ya = cp * lat.n_slots + sp
        y = lat.rebuild(cp, sp)
        xs.append(x)
        laws.append(np.full(n_per_law, li, dtype=np.int64))
        yaddr.append(ya)
        yx.append(y)
    return (
        np.concatenate(xs),
        np.concatenate(laws),
        np.concatenate(yaddr),
        np.concatenate(yx),
    )


def make_unroll_batch(lat, cabs, slots, parent, n, T, rng, law_force: int | None = None):
    """Sequences x0..xT under shared law per row."""
    if law_force is None:
        laws = rng.integers(0, len(LAWS), size=n)
    else:
        laws = np.full(n, law_force, dtype=np.int64)
    xs = []
    x, _, _, _ = sample_cs(lat, cabs, slots, n, rng)
    xs.append(x.copy())
    cur = x
    for _ in range(T):
        cur, _, _, _ = gold_step(lat, parent, cur, laws)
        xs.append(cur.copy())
    # xs[t]: (n, d) for t=0..T
    return xs, laws.astype(np.int64)


def make_unlabeled_windows(lat, cabs, slots, parent, n, m, rng):
    laws = rng.integers(0, len(LAWS), size=n)
    ctx = np.zeros((n, m, lat.d), dtype=np.float32)
    query = np.zeros((n, lat.d), dtype=np.float32)
    for i, li in enumerate(laws):
        x, _, _, _ = sample_cs(lat, cabs, slots, 1, rng)
        x = x[0]
        query[i] = x
        cur = x
        for t in range(m):
            ctx[i, t] = cur
            cur, _, _, _ = gold_step(lat, parent, cur[None, :], np.array([li], dtype=np.int64))
            cur = cur[0]
    return ctx, query, laws.astype(np.int64)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class EnergyScoreHead(nn.Module):
    """Distributional head conditioned on law-id: loc + log_scale; ES β=1.

    k comes from kept chooser rails (text_traj / e2e) or gold at emit-lock
    eval — same gold-k privilege hard_law_rebuild gets. Emit itself does
    NOT rebuild; free continuous dynamics under k.
    """

    def __init__(self, d: int, n_laws: int = len(LAWS), hidden: int = 256):
        super().__init__()
        self.law_emb = nn.Embedding(n_laws, d)
        self.trunk = nn.Sequential(
            nn.Linear(d * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.loc = nn.Linear(hidden, d)
        self.log_scale = nn.Linear(hidden, d)

    def forward(
        self, x: torch.Tensor, law_id: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(torch.cat((x, self.law_emb(law_id)), dim=-1))
        return self.loc(h), self.log_scale(h).clamp(-4.0, 1.0)

    def sample(
        self, x: torch.Tensor, law_id: torch.Tensor, n_samples: int
    ) -> torch.Tensor:
        loc, log_s = self.forward(x, law_id)
        scale = torch.exp(log_s)
        eps = torch.randn(loc.shape[0], n_samples, loc.shape[1], device=loc.device)
        return loc.unsqueeze(1) + scale.unsqueeze(1) * eps

    def predict(self, x: torch.Tensor, law_id: torch.Tensor) -> torch.Tensor:
        loc, _ = self.forward(x, law_id)
        return loc


class CatalogEmit(nn.Module):
    def __init__(self, d: int, catalog: np.ndarray):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))
        self.register_buffer("catalog", torch.tensor(catalog, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.normalize(self.proj(x), dim=-1)
        bank = F.normalize(self.catalog, dim=-1)
        return z @ bank.T


class QueryOnlyChooser(nn.Module):
    def __init__(self, d: int, n_laws: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, n_laws))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CtxMiddleChooser(nn.Module):
    """e2e middle→Lk from raw unlabeled context windows."""

    def __init__(self, d: int, n_laws: int, hidden: int = 256):
        super().__init__()
        self.middle = EmbMiddle(d, hidden=hidden)
        self.head = nn.Sequential(
            nn.Linear(d * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_laws),
        )

    def forward(self, ctx, query):
        b, m, d = ctx.shape
        moved = self.middle(ctx.reshape(b * m, d)).reshape(b, m, d)
        pooled = moved.mean(dim=1)
        qh = self.middle(query)
        return self.head(torch.cat((pooled, qh), dim=-1))


class TextTrajICL(nn.Module):
    """Lightweight text-traj ICL-style demo vote: mean(demo dy) + query → k."""

    def __init__(self, d: int, n_laws: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d * 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_laws),
        )

    def forward(self, demo_x, demo_y, query):
        # demo_*: (B, M, d) — pool mean transition
        dy = (demo_y - demo_x).mean(dim=1)
        return self.net(torch.cat((dy, query, demo_y.mean(dim=1)), dim=-1))


def energy_score_beta1(samples: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Energy Score with β=1 (NOT squared L2 / β=2):
      ES = E||X−y|| − 0.5 E||X−X'||
    samples: (B, M, D), y: (B, D)
    """
    term1 = torch.linalg.norm(samples - y.unsqueeze(1), dim=-1).mean(dim=1)
    diff = samples.unsqueeze(2) - samples.unsqueeze(1)
    pairwise = torch.linalg.norm(diff, dim=-1)
    m = samples.shape[1]
    mask = ~torch.eye(m, dtype=torch.bool, device=samples.device)
    term2 = pairwise[:, mask].view(samples.shape[0], m, m - 1).mean(dim=(1, 2))
    return (term1 - 0.5 * term2).mean()


def train_contractive_es_bptt(
    model: EnergyScoreHead,
    seqs: list[np.ndarray],
    laws: np.ndarray,
    tau: float,
    epochs: int,
    seed: int,
    device: torch.device,
    M: int = 8,
    T: int = 4,
):
    """
    Unrolled free BPTT T steps with basin noise on x0 only.
    Zero snap between steps. ES β=1 vs clean gold y_t at each step.
    Law-id conditions the free dynamics (chooser rails supply k; not rebuild).
    """
    assert len(seqs) == T + 1
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    x0 = torch.tensor(seqs[0])
    targets = [torch.tensor(seqs[t]) for t in range(1, T + 1)]
    lt = torch.tensor(laws, dtype=torch.long)
    n = x0.shape[0]
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for start in range(0, n, 128):
            idx = perm[start : start + 128]
            xb = x0[idx].to(device)
            lb = lt[idx].to(device)
            # basin noise on input; target stays clean
            xi = torch.randn_like(xb) * tau
            cur = xb + xi
            loss = 0.0
            for t in range(T):
                yb = targets[t][idx].to(device)
                samp = model.sample(cur, lb, M)
                loss = loss + energy_score_beta1(samp, yb)
                # free step: use loc (differentiable) — NO snap
                cur = model.predict(cur, lb)
            opt.zero_grad()
            loss.backward()
            opt.step()


def train_point_middle(model, x, y, epochs, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    xt, yt = torch.tensor(x), torch.tensor(y)
    model.train()
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(xt, yt), batch_size=128, shuffle=True, generator=g)
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = ((model(xb) - yb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


def train_emit(model, x, addr, epochs, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    xt = torch.tensor(x)
    yt = torch.tensor(addr, dtype=torch.long)
    model.train()
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(xt, yt), batch_size=128, shuffle=True, generator=g)
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()


def train_ce(model, x, y, epochs, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    xt, yt = torch.tensor(x), torch.tensor(y, dtype=torch.long)
    model.train()
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(xt, yt), batch_size=128, shuffle=True, generator=g)
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()


def train_e2e(model, ctx, query, laws, epochs, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    ct, qt, lt = torch.tensor(ctx), torch.tensor(query), torch.tensor(laws, dtype=torch.long)
    model.train()
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(ct, qt, lt), batch_size=64, shuffle=True, generator=g)
        for cb, qb, lb in loader:
            cb, qb, lb = cb.to(device), qb.to(device), lb.to(device)
            loss = F.cross_entropy(model(cb, qb), lb)
            # aux: middle next-step on first transition
            nxt = model.middle(qb)
            loss = loss + 0.25 * ((nxt - cb[:, 1]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


def train_text_traj(model, dx, dy, qx, laws, epochs, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    dxt, dyt, qxt = torch.tensor(dx), torch.tensor(dy), torch.tensor(qx)
    lt = torch.tensor(laws, dtype=torch.long)
    model.train()
    for _ in range(epochs):
        loader = DataLoader(
            TensorDataset(dxt, dyt, qxt, lt), batch_size=64, shuffle=True, generator=g
        )
        for a, b, q, lb in loader:
            a, b, q, lb = a.to(device), b.to(device), q.to(device), lb.to(device)
            loss = F.cross_entropy(model(a, b, q), lb)
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def predict_addr(emit, x, device) -> np.ndarray:
    emit.eval()
    return emit(torch.tensor(x, device=device)).argmax(-1).cpu().numpy()


@torch.no_grad()
def free_es_rollout(model, lat, x0, law_id, T, device, mode: str = "loc"):
    """
    Free continuous rollout — ZERO snap/rebuild between steps.
    NN-decode (snap) only at readout. law_id conditions dynamics (not rebuild).
    """
    x = torch.tensor(x0, device=device)
    lid = torch.tensor(law_id, dtype=torch.long, device=device)
    model.eval()
    for _ in range(T):
        if mode == "loc":
            x = model.predict(x, lid)
        else:
            samp = model.sample(x, lid, 16)
            x = samp.mean(dim=1)
    yhat = x.cpu().numpy().astype(np.float32)
    xs, a = lat.snap(yhat)  # NN-decode only at readout
    return xs, a, yhat


@torch.no_grad()
def soft_snap_rollout(middle, lat, parent, x0, T, device, temp: float = 0.5):
    """Soft energy mix over laws (NO gold-k), snap each step — soft baseline."""
    x = x0.astype(np.float32)
    a = None
    middle.eval()
    n_laws = len(LAWS)
    for _ in range(T):
        yhat = middle(torch.tensor(x, device=device)).cpu().numpy().astype(np.float32)
        energies = []
        cands = []
        for k in range(n_laws):
            yk, ak, _, _ = gold_step(lat, parent, x, np.full(len(x), k, dtype=np.int64))
            cands.append(yk)
            energies.append(-np.linalg.norm(yhat - yk, axis=1))
        E = np.stack(energies, axis=1) / temp
        E = E - E.max(axis=1, keepdims=True)
        w = np.exp(E)
        w = w / (w.sum(axis=1, keepdims=True) + 1e-12)
        x_mix = np.zeros_like(x)
        for k in range(n_laws):
            x_mix += w[:, k : k + 1].astype(np.float32) * cands[k]
        x, a = lat.snap(x_mix)
    assert a is not None
    return x, a


@torch.no_grad()
def point_snap_rollout(middle, lat, x0, T, device):
    """Point-regression middle with snap between steps (prior free_yhat_nn_snap FAIL form)."""
    x = x0.astype(np.float32)
    a = None
    middle.eval()
    for _ in range(T):
        yhat = middle(torch.tensor(x, device=device)).cpu().numpy().astype(np.float32)
        x, a = lat.snap(yhat)
    assert a is not None
    return x, a


@torch.no_grad()
def measure_rho(model, x, y, law_id, tau, device, n_noise: int = 8) -> dict:
    """Contraction ρ = ||ŷ(x+ξ)−y|| / ||ξ|| under conditioned free step."""
    model.eval()
    xt = torch.tensor(x, device=device)
    yt = torch.tensor(y, device=device)
    lid = torch.tensor(law_id, dtype=torch.long, device=device)
    rhos = []
    for _ in range(n_noise):
        xi = torch.randn_like(xt) * tau
        yhat = model.predict(xt + xi, lid)
        num = torch.linalg.norm(yhat - yt, dim=-1)
        den = torch.linalg.norm(xi, dim=-1).clamp_min(1e-8)
        rhos.append((num / den).cpu().numpy())
    r = np.concatenate(rhos)
    return {
        "rho_mean": float(r.mean()),
        "rho_median": float(np.median(r)),
        "rho_p90": float(np.quantile(r, 0.90)),
        "tau": float(tau),
    }


def acc(a, b) -> float:
    return float((np.asarray(a) == np.asarray(b)).mean())


def score_emit(name, xs1, a1_pred, xs4, a4_pred, a1, a4, emit, device, rng) -> dict:
    pred1 = predict_addr(emit, xs1, device)
    pred4 = predict_addr(emit, xs4, device)
    z = np.zeros_like(xs1)
    sh = xs1.copy()
    rng.shuffle(sh)
    return {
        "arm": name,
        "t1_addr": acc(pred1, a1),
        "t4_addr": acc(pred4, a4),
        "encode_match_t1": acc(a1_pred, a1),
        "encode_match_t4": acc(a4_pred, a4),
        "path_cos_t1": cos_mean(xs1, xs1),  # placeholder overwritten by caller if gold given
        "zero_addr": acc(predict_addr(emit, z, device), a1),
        "shuffle_addr": acc(predict_addr(emit, sh, device), a1),
    }


def judge_emit(mean: dict) -> dict:
    gates = {}
    for k, (op, thr) in EMIT_GATES.items():
        val = mean[k]
        gates[k] = {"value": val, "op": op, "thr": thr, "pass": check_gate(op, val, thr)}
    verdict = "PASS" if all(g["pass"] for g in gates.values()) else "FAIL"
    return {"verdict": verdict, "gates": gates, "mean": mean}


def make_text_traj_demos(lat, cabs, slots, parent, n, m, rng):
    """Demo pairs (x→y) under shared law + query."""
    laws = rng.integers(0, len(LAWS), size=n)
    dx = np.zeros((n, m, lat.d), dtype=np.float32)
    dy = np.zeros((n, m, lat.d), dtype=np.float32)
    qx = np.zeros((n, lat.d), dtype=np.float32)
    for i, li in enumerate(laws):
        x, _, _, _ = sample_cs(lat, cabs, slots, 1, rng)
        qx[i] = x[0]
        for t in range(m):
            xt, _, _, _ = sample_cs(lat, cabs, slots, 1, rng)
            yt, _, _, _ = gold_step(lat, parent, xt, np.array([li], dtype=np.int64))
            dx[i, t] = xt[0]
            dy[i, t] = yt[0]
    return dx, dy, qx, laws.astype(np.int64)


# ---------------------------------------------------------------------------
# Shared cab prior (kept ON)
# ---------------------------------------------------------------------------


def run_shared_cab_prior(seed: int, epochs_slot: int, epochs_prior: int, device) -> dict:
    """Keep shared_cab_prior ON — anneal recipe from IMM-40/41 (slot-block world)."""
    rng = np.random.default_rng(seed)
    world = build_world(seed)
    ducks = world["train"]
    gorilla = world["held"]
    slots = TRAIN_SLOTS
    sigma0 = world["sigma"].copy()

    n_rep = 16
    c_tr = np.repeat(ducks, len(slots) * n_rep)
    s_tr = np.tile(np.repeat(slots, n_rep), len(ducks))
    x_tr = compose(world, c_tr, s_tr, rng, NOISE)
    yslot = world["sigma"][step_target(s_tr, "plus1")]
    torch.manual_seed(seed)
    reg = SlotReg().to(device)
    train_slot_reg(reg, x_tr[:, D_MU:], yslot, epochs_slot, seed, device)

    def gorilla_score(sigma) -> float:
        c_g = np.repeat(np.asarray(list(gorilla)), N_SLOTS).astype(np.int64)
        s_g = np.tile(np.arange(N_SLOTS), len(list(gorilla))).astype(np.int64)
        x = np.concatenate((world["mu"][c_g], sigma[s_g]), axis=-1).astype(np.float32)
        x = x + rng.normal(0, NOISE, size=x.shape).astype(np.float32)
        with torch.no_grad():
            pred = reg(torch.tensor(x[:, D_MU:], device=device)).cpu().numpy()
        sp = nearest(pred, sigma)
        s_gold = step_target(s_g, "plus1")
        return acc(address(c_g, sp), address(c_g, s_gold))

    freeze_g = gorilla_score(world["sigma"])
    scale = np.linalg.norm(sigma0, axis=1, keepdims=True)

    sigma_thaw = world["sigma"] + rng.normal(0, 0.25, size=world["sigma"].shape).astype(
        np.float32
    )
    nrm = np.linalg.norm(sigma_thaw, axis=1, keepdims=True) + 1e-8
    sigma_thaw = (sigma_thaw / nrm * scale).astype(np.float32)
    cold = gorilla_score(sigma_thaw)

    prior_mu = nn.Parameter(torch.zeros(D_MU, device=device))
    sigma_p = nn.Parameter(torch.tensor(world["sigma"], device=device))
    opt = torch.optim.AdamW([prior_mu, sigma_p] + list(reg.parameters()), lr=1e-3)
    sig0_t = torch.tensor(sigma0, device=device)
    xt = torch.tensor(x_tr[:, D_MU:], device=device)
    yt = torch.tensor(yslot, device=device)
    for _ in range(epochs_prior):
        pred = reg(xt)
        loss_reg = ((pred - yt) ** 2).mean()
        loss_sig = ((sigma_p - sig0_t) ** 2).mean()
        loss = loss_reg + 5.0 * loss_sig + 0.1 * (prior_mu**2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    sigma_anneal = sigma_p.detach().cpu().numpy().astype(np.float32)
    nrm = np.linalg.norm(sigma_anneal, axis=1, keepdims=True) + 1e-8
    sigma_anneal = (sigma_anneal / nrm * scale).astype(np.float32)
    prior_g = gorilla_score(sigma_anneal)
    anneal_cos = float(
        (
            (sigma_anneal / (np.linalg.norm(sigma_anneal, axis=1, keepdims=True) + 1e-8))
            * (sigma0 / (np.linalg.norm(sigma0, axis=1, keepdims=True) + 1e-8))
        )
        .sum(1)
        .mean()
    )
    return {
        "freeze_gorilla": float(freeze_g),
        "gorilla_prior": float(prior_g),
        "cold_thaw_gorilla": float(cold),
        "sigma_cos_to_init": anneal_cos,
    }


# ---------------------------------------------------------------------------
# Seed runner
# ---------------------------------------------------------------------------


def run_seed(seed: int, args, device: torch.device) -> dict:
    rng = np.random.default_rng(seed)
    lat = OrthoNormLattice(args.n_cabinets, args.n_slots, args.d, seed)
    parent = make_parent(lat.n_cabinets)
    ducks = np.arange(0, int(lat.n_cabinets * 0.75))
    slots = np.arange(0, max(1, lat.n_slots - 2))

    d_min = lat.min_pair_distance(sample=min(2048, lat.n_cabinets * lat.n_slots), seed=seed)
    tau = 0.25 * d_min

    # unroll sequences for contractive ES BPTT (mixed laws; k conditions free dyn)
    seqs, laws_u = make_unroll_batch(
        lat, ducks, slots, parent, args.n_train, args.T, rng, law_force=None
    )

    torch.manual_seed(seed)
    es = EnergyScoreHead(lat.d, n_laws=len(LAWS), hidden=args.hidden).to(device)
    train_contractive_es_bptt(
        es,
        seqs,
        laws_u,
        tau,
        args.epochs_es,
        seed,
        device,
        M=args.M,
        T=args.T,
    )

    # point middle for soft_snap / point baselines (MSE — β=2 style, intentional)
    x_tr, law_tr, yaddr_tr, y_tr = make_law_batch(
        lat, ducks, slots, args.n_per_law, parent, rng
    )
    torch.manual_seed(seed + 1)
    middle = EmbMiddle(lat.d, hidden=args.hidden).to(device)
    train_point_middle(middle, x_tr, y_tr, args.epochs_middle, seed + 1, device)

    # catalog emit on gold rebuilt y
    catalog = lat.catalog()
    torch.manual_seed(seed + 2)
    emit = CatalogEmit(lat.d, catalog).to(device)
    train_emit(emit, y_tr, yaddr_tr, args.epochs_emit, seed + 2, device)

    # eval under plus1
    plus1 = LAWS.index("plus1")
    x0, _, _, _ = sample_cs(lat, ducks, slots, args.n_eval, rng)
    lid = np.full(len(x0), plus1, dtype=np.int64)
    x1g, a1 = gold_rollout(lat, parent, x0, lid, 1)
    x4g, a4 = gold_rollout(lat, parent, x0, lid, 4)

    arms = {}

    # baseline: hard_law_rebuild (ON as baseline only — OFF for candidate)
    arms["hard_law_rebuild"] = {
        "arm": "hard_law_rebuild",
        "t1_addr": acc(predict_addr(emit, x1g, device), a1),
        "t4_addr": acc(predict_addr(emit, x4g, device), a4),
        "encode_match_t1": 1.0,
        "encode_match_t4": 1.0,
        "path_cos_t1": cos_mean(x1g, x1g),
        "path_cos_t4": cos_mean(x4g, x4g),
        "zero_addr": acc(predict_addr(emit, np.zeros_like(x1g), device), a1),
        "shuffle_addr": acc(
            predict_addr(emit, x1g[rng.permutation(len(x1g))], device), a1
        ),
        "role": "baseline",
        "hard_law_rebuild": True,
    }

    # soft_snap baseline (snap between steps, soft mix)
    xs1, as1 = soft_snap_rollout(middle, lat, parent, x0, 1, device)
    xs4, as4 = soft_snap_rollout(middle, lat, parent, x0, 4, device)
    arms["soft_snap"] = {
        "arm": "soft_snap",
        "t1_addr": acc(predict_addr(emit, xs1, device), a1),
        "t4_addr": acc(predict_addr(emit, xs4, device), a4),
        "encode_match_t1": acc(as1, a1),
        "encode_match_t4": acc(as4, a4),
        "path_cos_t1": cos_mean(xs1, x1g),
        "path_cos_t4": cos_mean(xs4, x4g),
        "zero_addr": acc(predict_addr(emit, np.zeros_like(xs1), device), a1),
        "shuffle_addr": acc(
            predict_addr(emit, xs1[rng.permutation(len(xs1))], device), a1
        ),
        "role": "baseline",
    }

    # point snap-between-steps (prior free FAIL form)
    xp1, ap1 = point_snap_rollout(middle, lat, x0, 1, device)
    xp4, ap4 = point_snap_rollout(middle, lat, x0, 4, device)
    arms["point_snap_between"] = {
        "arm": "point_snap_between",
        "t1_addr": acc(predict_addr(emit, xp1, device), a1),
        "t4_addr": acc(predict_addr(emit, xp4, device), a4),
        "encode_match_t1": acc(ap1, a1),
        "encode_match_t4": acc(ap4, a4),
        "path_cos_t1": cos_mean(xp1, x1g),
        "path_cos_t4": cos_mean(xp4, x4g),
        "zero_addr": acc(predict_addr(emit, np.zeros_like(xp1), device), a1),
        "shuffle_addr": acc(
            predict_addr(emit, xp1[rng.permutation(len(xp1))], device), a1
        ),
        "role": "baseline",
    }

    # CANDIDATE: free_yhat_nn_snap — zero rebuild between steps; NN-decode at readout
    # Gold plus1 k (same privilege as hard_law_rebuild baseline); no rebuild.
    xf1, af1, raw1 = free_es_rollout(es, lat, x0, lid, 1, device)
    xf4, af4, raw4 = free_es_rollout(es, lat, x0, lid, 4, device)
    arms["free_yhat_nn_snap"] = {
        "arm": "free_yhat_nn_snap",
        "t1_addr": acc(predict_addr(emit, xf1, device), a1),
        "t4_addr": acc(predict_addr(emit, xf4, device), a4),
        "encode_match_t1": acc(af1, a1),
        "encode_match_t4": acc(af4, a4),
        "path_cos_t1": cos_mean(xf1, x1g),
        "path_cos_t4": cos_mean(xf4, x4g),
        "raw_path_cos_t1": cos_mean(raw1, x1g),
        "raw_path_cos_t4": cos_mean(raw4, x4g),
        "zero_addr": acc(predict_addr(emit, np.zeros_like(xf1), device), a1),
        "shuffle_addr": acc(
            predict_addr(emit, xf1[rng.permutation(len(xf1))], device), a1
        ),
        "role": "candidate",
        "hard_law_rebuild": False,
        "zero_snap_between_steps": True,
        "nn_decode_only_at_readout": True,
        "law_conditioned": True,
        "note": "k from gold plus1 at emit-lock eval (peer of hard); chooser rails keep k elsewhere",
    }

    # Contraction ρ on one-step clean targets under plus1
    x_rho, _, _, _ = sample_cs(lat, ducks, slots, args.n_eval, rng)
    lid_rho = np.full(len(x_rho), plus1, dtype=np.int64)
    y_rho, _, _, _ = gold_step(lat, parent, x_rho, lid_rho)
    rho = measure_rho(es, x_rho, y_rho, lid_rho, tau, device)

    # Honesty: cold query-only k
    torch.manual_seed(seed + 10)
    cold = QueryOnlyChooser(lat.d, len(LAWS)).to(device)
    train_ce(cold, x_tr, law_tr, args.epochs_k, seed + 10, device)
    x_te, law_te, _, _ = make_law_batch(
        lat, ducks, slots, max(40, args.n_per_law // 10), parent, rng
    )
    with torch.no_grad():
        cold_k = acc(
            cold(torch.tensor(x_te, device=device)).argmax(-1).cpu().numpy(), law_te
        )

    # Keep ON: e2e_middle_Lk from unlabeled windows
    ctx_tr, q_tr, law_w = make_unlabeled_windows(
        lat, ducks, slots, parent, args.n_windows, 4, rng
    )
    torch.manual_seed(seed + 11)
    e2e = CtxMiddleChooser(lat.d, len(LAWS)).to(device)
    train_e2e(e2e, ctx_tr, q_tr, law_w, args.epochs_e2e, seed + 11, device)
    ctx_e, q_e, law_we = make_unlabeled_windows(
        lat, ducks, slots, parent, args.n_eval, 4, rng
    )
    with torch.no_grad():
        e2e_k = acc(
            e2e(
                torch.tensor(ctx_e, device=device), torch.tensor(q_e, device=device)
            )
            .argmax(-1)
            .cpu()
            .numpy(),
            law_we,
        )

    # Keep ON: text_traj_icl
    dx, dy, qx, law_tt = make_text_traj_demos(
        lat, ducks, slots, parent, args.n_windows, 4, rng
    )
    torch.manual_seed(seed + 12)
    tt = TextTrajICL(lat.d, len(LAWS)).to(device)
    train_text_traj(tt, dx, dy, qx, law_tt, args.epochs_k, seed + 12, device)
    dx_e, dy_e, qx_e, law_tte = make_text_traj_demos(
        lat, ducks, slots, parent, args.n_eval, 4, rng
    )
    with torch.no_grad():
        tt_k = acc(
            tt(
                torch.tensor(dx_e, device=device),
                torch.tensor(dy_e, device=device),
                torch.tensor(qx_e, device=device),
            )
            .argmax(-1)
            .cpu()
            .numpy(),
            law_tte,
        )

    # Fair compose floor: path_cos of free continuous raw vs gold (must not tank)
    fair_compose = float(cos_mean(raw1, x1g))

    # shared cab prior (kept ON — separate world, same recipe as anneal)
    cab = run_shared_cab_prior(seed, args.epochs_slot, args.epochs_prior, device)

    return {
        "seed": seed,
        "d_min": d_min,
        "tau": tau,
        "arms": arms,
        "contraction": rho,
        "cold_query_k": cold_k,
        "e2e_unlabeled_k": e2e_k,
        "text_traj_icl_k": tt_k,
        "fair_compose": fair_compose,
        "n_laws_chance": 1.0 / len(LAWS),
        "shared_cab_prior": cab,
        "ortho_norm_matched": True,
        "es_beta": 1,
        "es_M": args.M,
        "bptt_T": args.T,
        "hard_law_rebuild_for_candidate": False,
    }


def mean_arm(runs, arm, keys):
    return {k: float(np.mean([r["arms"][arm][k] for r in runs])) for k in keys}


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--n-cabinets", type=int, default=32)  # ≤ d/2 so μ bank is orthonormal
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-per-law", type=int, default=300)
    ap.add_argument("--n-train", type=int, default=2048)
    ap.add_argument("--n-eval", type=int, default=384)
    ap.add_argument("--n-windows", type=int, default=1024)
    ap.add_argument("--epochs-es", type=int, default=40)
    ap.add_argument("--epochs-middle", type=int, default=20)
    ap.add_argument("--epochs-emit", type=int, default=25)
    ap.add_argument("--epochs-k", type=int, default=20)
    ap.add_argument("--epochs-e2e", type=int, default=25)
    ap.add_argument("--epochs-slot", type=int, default=15)
    ap.add_argument("--epochs-prior", type=int, default=15)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--M", type=int, default=8)
    ap.add_argument("--T", type=int, default=4)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_contractive_es_emit.json"),
    )
    args = ap.parse_args()
    device = pick_device()
    t0 = time.time()
    print(f"device={device}", flush=True)

    runs = []
    for s in range(args.n_seeds):
        print(f"seed {s}", flush=True)
        r = run_seed(s, args, device)
        runs.append(r)
        print(
            " ",
            {
                "free_t1": round(r["arms"]["free_yhat_nn_snap"]["t1_addr"], 3),
                "free_t4": round(r["arms"]["free_yhat_nn_snap"]["t4_addr"], 3),
                "hard_t1": round(r["arms"]["hard_law_rebuild"]["t1_addr"], 3),
                "soft_t1": round(r["arms"]["soft_snap"]["t1_addr"], 3),
                "rho": round(r["contraction"]["rho_mean"], 3),
                "cold_k": round(r["cold_query_k"], 3),
                "e2e_k": round(r["e2e_unlabeled_k"], 3),
            },
            flush=True,
        )

    arm_names = ["hard_law_rebuild", "soft_snap", "point_snap_between", "free_yhat_nn_snap"]
    metric_keys = [
        "t1_addr",
        "t4_addr",
        "encode_match_t1",
        "encode_match_t4",
        "path_cos_t1",
        "path_cos_t4",
        "zero_addr",
        "shuffle_addr",
    ]
    results = {}
    for arm in arm_names:
        mean = mean_arm(runs, arm, metric_keys)
        # free arm may have raw_path_cos
        if arm == "free_yhat_nn_snap":
            mean["raw_path_cos_t1"] = float(
                np.mean([r["arms"][arm]["raw_path_cos_t1"] for r in runs])
            )
            mean["raw_path_cos_t4"] = float(
                np.mean([r["arms"][arm]["raw_path_cos_t4"] for r in runs])
            )
        results[arm] = {
            "runs": [{"seed": r["seed"], "metrics": r["arms"][arm]} for r in runs],
            "judgment": judge_emit(mean),
        }

    rho_mean = float(np.mean([r["contraction"]["rho_mean"] for r in runs]))
    rho_med = float(np.mean([r["contraction"]["rho_median"] for r in runs]))
    tau_mean = float(np.mean([r["tau"] for r in runs]))
    d_min_mean = float(np.mean([r["d_min"] for r in runs]))
    cold_k = float(np.mean([r["cold_query_k"] for r in runs]))
    e2e_k = float(np.mean([r["e2e_unlabeled_k"] for r in runs]))
    tt_k = float(np.mean([r["text_traj_icl_k"] for r in runs]))
    fair = float(np.mean([r["fair_compose"] for r in runs]))
    gorilla = float(np.mean([r["shared_cab_prior"]["gorilla_prior"] for r in runs]))
    thaw = float(np.mean([r["shared_cab_prior"]["cold_thaw_gorilla"] for r in runs]))

    free_j = results["free_yhat_nn_snap"]["judgment"]
    hard_j = results["hard_law_rebuild"]["judgment"]
    soft_j = results["soft_snap"]["judgment"]

    rho_pass = check_gate("<", rho_mean, 0.70)
    honesty = {
        "cold_query_k": {
            "value": cold_k,
            "op": "<=",
            "thr": 0.35,
            "pass": check_gate("<=", cold_k, 0.35),
            "chance": 1.0 / len(LAWS),
        },
        "e2e_unlabeled_k": {
            "value": e2e_k,
            "op": ">=",
            "thr": 0.50,
            "pass": check_gate(">=", e2e_k, 0.50),
        },
        "text_traj_icl_k": {"value": tt_k, "note": "kept ON; informational"},
        "fair_compose": {
            "value": fair,
            "op": ">=",
            "thr": 0.40,
            "pass": check_gate(">=", fair, 0.40),
        },
        "shared_cab_prior_gorilla": {
            "value": gorilla,
            "op": ">=",
            "thr": 0.95,
            "pass": check_gate(">=", gorilla, 0.95),
        },
        "shared_cab_prior_thaw_dies": {
            "value": thaw,
            "op": "<=",
            "thr": 0.50,
            "pass": check_gate("<=", thaw, 0.50),
        },
    }

    free_pass = free_j["verdict"] == "PASS"
    hard_ok = hard_j["verdict"] == "PASS"
    soft_fail_ok = soft_j["verdict"] == "FAIL"
    honesty_ok = all(
        v["pass"] for k, v in honesty.items() if isinstance(v, dict) and "pass" in v
    )

    overall = (
        "PASS"
        if (free_pass and rho_pass and hard_ok and soft_fail_ok and honesty_ok)
        else "FAIL"
    )

    # public beat only if free truly clears AND we would claim a public suite win — we do not
    public_beat_claim = False

    replaces_hard = bool(free_pass and rho_pass)

    payload = {
        "title": "Contractive Energy-Score free emit gate (IMM-44)",
        "overall_verdict": overall,
        "replaces_hard_law_rebuild": replaces_hard,
        "public_beat_claim": public_beat_claim,
        "is_general_model": False,
        "mode_bits_not_open_k": True,
        "spec": {
            "state": "orthogonal_norm_matched_x=[mu;sigma]",
            "basin_noise": "xi~N(0, tau^2 I), tau=0.25*d_min, target clean y",
            "energy_score": {"beta": 1, "M": 8, "not": "squared_L2_beta2"},
            "bptt": {"T": 4, "snap_between_steps": False, "nn_decode": "readout_only"},
            "free_dynamics": "law_id_conditioned_continuous (k from chooser rails / gold at emit-lock peer)",
            "keep_on": ["text_traj_icl", "e2e_middle_Lk", "shared_cab_prior"],
            "turn_off_for_candidate": ["hard_law_rebuild"],
        },
        "pre_registered_gates": {
            "emit": {k: {"op": op, "thr": thr} for k, (op, thr) in EMIT_GATES.items()},
            "contraction": {"metric": "rho_mean", "op": "<", "thr": 0.70},
            "honesty": {
                k: {"op": op, "thr": thr} for k, (op, thr) in HONESTY_GATES.items()
            },
        },
        "contraction": {
            "rho_mean": rho_mean,
            "rho_median": rho_med,
            "tau": tau_mean,
            "d_min": d_min_mean,
            "pass": rho_pass,
        },
        "emit_results": results,
        "honesty": honesty,
        "baselines_ok": {
            "hard_law_rebuild_PASS": hard_ok,
            "soft_snap_FAIL": soft_fail_ok,
        },
        "candidate": {
            "name": "free_yhat_nn_snap",
            "verdict": free_j["verdict"],
            "t1_addr": free_j["mean"]["t1_addr"],
            "t4_addr": free_j["mean"]["t4_addr"],
            "hard_law_rebuild": False,
        },
        "runs": [
            {
                "seed": r["seed"],
                "d_min": r["d_min"],
                "tau": r["tau"],
                "contraction": r["contraction"],
                "cold_query_k": r["cold_query_k"],
                "e2e_unlabeled_k": r["e2e_unlabeled_k"],
                "text_traj_icl_k": r["text_traj_icl_k"],
                "fair_compose": r["fair_compose"],
                "shared_cab_prior": r["shared_cab_prior"],
            }
            for r in runs
        ],
        "device": str(device),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(
        json.dumps(
            {
                "overall_verdict": overall,
                "rho": rho_mean,
                "free_t1": free_j["mean"]["t1_addr"],
                "free_t4": free_j["mean"]["t4_addr"],
                "hard_t1": hard_j["mean"]["t1_addr"],
                "soft_t1": soft_j["mean"]["t1_addr"],
                "cold_k": cold_k,
                "e2e_k": e2e_k,
                "replaces_hard_law_rebuild": replaces_hard,
                "public_beat_claim": public_beat_claim,
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
