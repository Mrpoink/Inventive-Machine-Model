#!/usr/bin/env python3
"""
Never-seen answer test (open-set compositional decode).

Protocol
--------
1) Build shared-slot lattice e(c,s)=μ_c+σ_s from TRAIN tokens only
   (every cluster and every slot still appears in train; held-out are
   specific (c,s) pairs).
2) Train a causal model with structural losses only:
     L = CE(c_hat,c*) + CE(s_hat,s*) + MSE(e_hat, e*) + InfoNCE(e_hat, e*|bank_train)
   Held-out answer IDs are NEVER training targets (no ID reward-maxing).
3) Test decode = nearest neighbor over composed embeddings for ALL tokens,
   including holdout. Success = correct held-out answers without ever
   training on them as targets.

Controls
--------
- open_true / open_residual / open_hybrid / open_radial / open_flat
- closed_exclude : softmax over train IDs only → must be ~0 on holdout
- closed_include : softmax over all IDs (leaky upper bound)
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from shared_slot_tokenizers import (
    FlatKMeansTokenizer,
    HybridRadialResidualTokenizer,
    RadialSlotTokenizer,
    ResidualVQTokenizer,
)
from statsutil import mean_ci_95, paired_ttest
from train import make_synthetic_world, set_seed


@dataclass(frozen=True)
class Scale:
    name: str
    n_clusters: int
    n_slots: int
    feature_dim: int
    embed_dim: int
    hidden_dim: int
    holdout_frac: float
    seq_len: int
    n_seq_train: int
    n_seq_test: int
    epochs: int
    batch_size: int
    lr: float
    noise: float


SCALES = [
    Scale("S", 8, 5, 32, 64, 128, 0.25, 16, 3072, 768, 8, 64, 2e-3, 0.05),
    Scale("M", 24, 5, 64, 96, 192, 0.25, 20, 4096, 1024, 10, 64, 2e-3, 0.08),
]


def choose_holdout(n_clusters: int, n_slots: int, frac: float, seed: int) -> set[int]:
    """
    Hold out (c,s) pairs while keeping:
    - ≥1 train token per cluster
    - ≥1 train token per slot value
    so μ_c and σ_s remain estimable, and holdout e(c,s) is pure composition.
    """
    rng = np.random.default_rng(seed + 99)
    all_ids = [c * n_slots + s for c in range(n_clusters) for s in range(n_slots)]
    n_hold = max(1, int(round(len(all_ids) * frac)))
    rng.shuffle(all_ids)
    hold: set[int] = set()

    def ok_add(tid: int) -> bool:
        c, s = tid // n_slots, tid % n_slots
        train_after = [t for t in all_ids if t not in hold and t != tid]
        if not any(t // n_slots == c for t in train_after):
            return False
        if not any(t % n_slots == s for t in train_after):
            return False
        return True

    for tid in all_ids:
        if len(hold) >= n_hold:
            break
        if ok_add(tid):
            hold.add(tid)
    return hold


def make_rotate_sequences(
    n_clusters: int,
    n_slots: int,
    n_seq: int,
    seq_len: int,
    seed: int,
    forbidden_targets: set[int] | None,
) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    seqs = np.zeros((n_seq, seq_len), dtype=np.int64)
    i = 0
    attempts = 0
    while i < n_seq and attempts < n_seq * 80:
        attempts += 1
        c = int(rng.integers(0, n_clusters))
        s = int(rng.integers(0, n_slots))
        row = np.zeros(seq_len, dtype=np.int64)
        ok = True
        for t in range(seq_len):
            row[t] = c * n_slots + s
            if t > 0 and forbidden_targets is not None and int(row[t]) in forbidden_targets:
                ok = False
                break
            r = rng.random()
            if r < 0.80:
                s = (s + 1) % n_slots
            elif r < 0.92:
                c = int(rng.integers(0, n_clusters))
                s = (s + 1) % n_slots
            else:
                c = int(rng.integers(0, n_clusters))
                s = int(rng.integers(0, n_slots))
        if ok:
            seqs[i] = row
            i += 1
    while i < n_seq:
        c = int(rng.integers(0, n_clusters))
        s = int(rng.integers(0, n_slots))
        for t in range(seq_len):
            tid = c * n_slots + s
            if forbidden_targets and tid in forbidden_targets:
                s = (s + 1) % n_slots
                tid = c * n_slots + s
            seqs[i, t] = tid
            s = (s + 1) % n_slots
        i += 1
    return torch.tensor(seqs)


class Lattice:
    """e(c,s) bank. kind: true | residual_vq | hybrid | radial | flat."""

    def __init__(
        self,
        kind: str,
        world: dict,
        train_ids: list[int],
        seed: int,
    ):
        self.kind = kind
        self.n_clusters = world["n_clusters"]
        self.n_slots = world["n_slots"]
        self.feature_dim = world["feature_dim"]
        feats = world["features"].astype(np.float32)
        n_tokens = world["n_tokens"]
        self.token_emb = np.zeros((n_tokens, self.feature_dim), dtype=np.float32)
        self.token_c = np.array([t // self.n_slots for t in range(n_tokens)], dtype=np.int64)
        self.token_s = np.array([t % self.n_slots for t in range(n_tokens)], dtype=np.int64)

        if kind == "true":
            mu = np.zeros((self.n_clusters, self.feature_dim), dtype=np.float32)
            for c in range(self.n_clusters):
                ids = [t for t in train_ids if t // self.n_slots == c]
                mu[c] = feats[ids].mean(axis=0)
            sigma = np.zeros((self.n_slots, self.feature_dim), dtype=np.float32)
            for s in range(self.n_slots):
                res = []
                for t in train_ids:
                    if t % self.n_slots == s:
                        res.append(feats[t] - mu[t // self.n_slots])
                sigma[s] = np.mean(res, axis=0)
            self.mu, self.sigma = mu, sigma
            for tid in range(n_tokens):
                c, s = tid // self.n_slots, tid % self.n_slots
                self.token_emb[tid] = mu[c] + sigma[s]
            return

        # Fit discovery tokenizers on train token prototypes (+ light noise copies)
        rng = np.random.default_rng(seed)
        xs = []
        for t in train_ids:
            for _ in range(12):
                x = feats[t] + 0.02 * rng.normal(0, 1, size=feats[t].shape).astype(np.float32)
                x = (x / (np.linalg.norm(x) + 1e-8)).astype(np.float32)
                xs.append(x)
        x_fit = np.stack(xs)

        if kind == "residual_vq":
            tok = ResidualVQTokenizer(self.n_clusters, self.n_slots).fit(x_fit, seed=seed)
            for tid in range(n_tokens):
                enc = tok.encode(feats[tid : tid + 1])
                self.token_emb[tid] = enc.embedding[0]
                self.token_c[tid] = int(enc.cluster[0])
                self.token_s[tid] = int(enc.slot[0])
            # For holdout, also store factor-compose using discovered codes of prototypes
            # Re-compose all via assigned (c,s) for consistency
            for tid in range(n_tokens):
                self.token_emb[tid] = tok.compose(
                    np.array([self.token_c[tid]]), np.array([self.token_s[tid]])
                )[0]
            self.tok = tok
        elif kind == "radial":
            tok = RadialSlotTokenizer(self.n_clusters, self.n_slots).fit(x_fit, seed=seed)
            for tid in range(n_tokens):
                enc = tok.encode(feats[tid : tid + 1])
                self.token_c[tid] = int(enc.cluster[0])
                self.token_s[tid] = int(enc.slot[0])
                self.token_emb[tid] = tok.compose(
                    np.array([self.token_c[tid]]), np.array([self.token_s[tid]])
                )[0]
            self.tok = tok
        elif kind == "hybrid":
            tok = HybridRadialResidualTokenizer(
                self.n_clusters, n_radial=3, n_dir=self.n_slots
            ).fit(x_fit, seed=seed)
            for tid in range(n_tokens):
                enc = tok.encode(feats[tid : tid + 1])
                self.token_c[tid] = int(enc.cluster[0])
                self.token_s[tid] = int(enc.direction[0])
                radial = int(enc.radial[0])
                self.token_emb[tid] = tok.compose(
                    np.array([self.token_c[tid]]),
                    np.array([radial]),
                    np.array([self.token_s[tid]]),
                )[0]
            self.tok = tok
        elif kind == "flat":
            tok = FlatKMeansTokenizer(n_codes=n_tokens).fit(x_fit, seed=seed)
            # Flat has no (c,s) factorization — store codebook vectors only.
            # token_c/token_s kept as placeholders for API compatibility; unused at decode.
            for tid in range(n_tokens):
                _ids, emb = tok.encode(feats[tid : tid + 1])
                self.token_emb[tid] = emb[0]
                # Dummy factors so StructuralLM can run; decode ignores them.
                self.token_c[tid] = 0
                self.token_s[tid] = 0
            self.tok = tok
        else:
            raise ValueError(kind)

    def compose_factors(self, c: np.ndarray, s: np.ndarray) -> np.ndarray:
        if self.kind == "true":
            return self.mu[c] + self.sigma[s]
        if self.kind == "flat":
            raise RuntimeError(
                "flat lattice has no factor compose; decode with embedding NN only"
            )
        if self.kind == "hybrid":
            radial = np.full(len(c), 1, dtype=np.int64)
            return self.tok.compose(c, radial, s)
        return self.tok.compose(c, s)


class StructuralLM(nn.Module):
    def __init__(
        self,
        n_clusters: int,
        n_slots: int,
        feature_dim: int,
        embed_dim: int,
        hidden_dim: int,
        max_len: int,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(feature_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=4 if embed_dim % 4 == 0 else 2,
            dim_feedforward=hidden_dim,
            batch_first=True,
            activation="gelu",
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=2)
        self.pos = nn.Embedding(max_len, embed_dim)
        self.n_slots = n_slots
        # jump_head: P(leave cluster). If not jump, c_hat := c_prev (copy).
        self.jump_head = nn.Linear(embed_dim, 2)
        self.cluster_head = nn.Linear(embed_dim, n_clusters)
        # Δ depends primarily on previous SLOT (cluster-invariant) so holdout
        # (c,s) pairs inherit the same Δ rule. Tiny h residual for jump noise.
        self.slot_embed = nn.Embedding(n_slots, embed_dim)
        self.delta_from_slot = nn.Linear(embed_dim, n_slots)
        self.emb_head = nn.Linear(embed_dim, feature_dim)

    def forward(self, ctx_emb: torch.Tensor, s_prev: torch.Tensor):
        """s_prev: (B, T) previous-token slot ids (teacher factors of context)."""
        b, t, _ = ctx_emb.shape
        x = self.input_proj(ctx_emb)
        pos = torch.arange(t, device=ctx_emb.device).unsqueeze(0).expand(b, t)
        x = x + self.pos(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=ctx_emb.device)
        h = self.blocks(x, mask=mask, is_causal=True)
        # Pure slot→Δ (no h): h-conditioned Δ re-learns per-cluster exceptions
        # and kills holdout transfer under longer training.
        delta = self.delta_from_slot(self.slot_embed(s_prev))
        return self.jump_head(h), self.cluster_head(h), delta, self.emb_head(h)


class ClosedLM(nn.Module):
    def __init__(self, n_out: int, feature_dim: int, embed_dim: int, hidden_dim: int, max_len: int):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(feature_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=4 if embed_dim % 4 == 0 else 2,
            dim_feedforward=hidden_dim,
            batch_first=True,
            activation="gelu",
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=2)
        self.pos = nn.Embedding(max_len, embed_dim)
        self.head = nn.Linear(embed_dim, n_out)

    def forward(self, ctx_emb: torch.Tensor) -> torch.Tensor:
        b, t, _ = ctx_emb.shape
        x = self.input_proj(ctx_emb)
        pos = torch.arange(t, device=ctx_emb.device).unsqueeze(0).expand(b, t)
        x = x + self.pos(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=ctx_emb.device)
        h = self.blocks(x, mask=mask, is_causal=True)
        return self.head(h)


def emb_table(lattice: Lattice, device: torch.device) -> torch.Tensor:
    return torch.tensor(lattice.token_emb, device=device, dtype=torch.float32)


def cosine_logits(pred: torch.Tensor, bank: torch.Tensor, temp: float = 0.07) -> torch.Tensor:
    p = F.normalize(pred, dim=-1)
    b = F.normalize(bank, dim=-1)
    return (p @ b.T) / temp


def train_structural(
    model: StructuralLM,
    lattice: Lattice,
    train_seq: torch.Tensor,
    train_ids: list[int],
    holdout: set[int],
    cfg: Scale,
    device: torch.device,
) -> None:
    """
    Train on full sequences but MASK *all* losses on holdout targets
    (jump, Δ, cluster, emb, InfoNCE) — no factor-label leak on H.
    """
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    table = emb_table(lattice, device)
    train_bank = table[torch.tensor(train_ids, device=device)]
    tid_to_bank = {tid: i for i, tid in enumerate(train_ids)}
    hold_t = torch.tensor(sorted(holdout), device=device, dtype=torch.long)
    c_table = torch.tensor(lattice.token_c, device=device, dtype=torch.long)
    s_table = torch.tensor(lattice.token_s, device=device, dtype=torch.long)
    n_slots = lattice.n_slots
    loader = DataLoader(TensorDataset(train_seq), batch_size=cfg.batch_size, shuffle=True)
    model.train()
    for _ in range(cfg.epochs):
        for (batch,) in loader:
            batch = batch.to(device)
            inp, tgt = batch[:, :-1], batch[:, 1:]
            ctx = table[inp]
            c_gold = c_table[tgt]
            s_gold = s_table[tgt]
            c_prev = c_table[inp]
            s_prev = s_table[inp]
            jump_log, c_log, d_log, e_hat = model(ctx, s_prev)
            delta_gold = (s_gold - s_prev) % n_slots
            jump_gold = (c_gold != c_prev).long()
            e_gold = table[tgt]
            b, t, _ = e_hat.shape
            flat_tgt = tgt.reshape(-1)
            allowed = ~torch.isin(flat_tgt, hold_t)
            if int(allowed.sum().item()) == 0:
                continue
            loss = F.cross_entropy(
                jump_log.reshape(b * t, -1)[allowed], jump_gold.reshape(-1)[allowed]
            )
            loss = loss + F.cross_entropy(
                d_log.reshape(b * t, -1)[allowed], delta_gold.reshape(-1)[allowed]
            )
            jump_allowed = allowed & (jump_gold.reshape(-1) == 1)
            if int(jump_allowed.sum().item()) > 0:
                loss = loss + F.cross_entropy(
                    c_log.reshape(b * t, -1)[jump_allowed],
                    c_gold.reshape(-1)[jump_allowed],
                )
            loss = loss + F.mse_loss(
                e_hat.reshape(b * t, -1)[allowed],
                e_gold.reshape(b * t, -1)[allowed],
            )
            logits = cosine_logits(e_hat.reshape(b * t, -1)[allowed], train_bank)
            pos = torch.tensor(
                [tid_to_bank[int(x)] for x in flat_tgt[allowed].detach().cpu().tolist()],
                device=device,
                dtype=torch.long,
            )
            loss = loss + 0.5 * F.cross_entropy(logits, pos)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()


def train_closed(
    model: ClosedLM,
    lattice: Lattice,
    train_seq: torch.Tensor,
    out_ids: list[int],
    cfg: Scale,
    device: torch.device,
    holdout: set[int] | None = None,
) -> None:
    """If holdout is set (closed_exclude), mask those target positions."""
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    table = emb_table(lattice, device)
    id_of = {tid: i for i, tid in enumerate(out_ids)}
    hold_t = (
        torch.tensor(sorted(holdout), device=device, dtype=torch.long)
        if holdout
        else None
    )
    loader = DataLoader(TensorDataset(train_seq), batch_size=cfg.batch_size, shuffle=True)
    model.train()
    for _ in range(cfg.epochs):
        for (batch,) in loader:
            batch = batch.to(device)
            inp, tgt = batch[:, :-1], batch[:, 1:]
            ctx = table[inp]
            logits = model(ctx)
            b, t, v = logits.shape
            flat_tgt = tgt.reshape(-1)
            mapped = []
            keep = []
            for i, g in enumerate(flat_tgt.tolist()):
                g = int(g)
                if hold_t is not None and g in holdout:
                    continue
                if g not in id_of:
                    continue
                mapped.append(id_of[g])
                keep.append(i)
            if not keep:
                continue
            keep_t = torch.tensor(keep, device=device)
            loss = F.cross_entropy(
                logits.reshape(b * t, v)[keep_t],
                torch.tensor(mapped, device=device, dtype=torch.long),
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()


@torch.no_grad()
def eval_open(
    model: StructuralLM,
    lattice: Lattice,
    seqs: torch.Tensor,
    holdout: set[int],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    table = emb_table(lattice, device)
    c_table = torch.tensor(lattice.token_c, device=device, dtype=torch.long)
    s_table = torch.tensor(lattice.token_s, device=device, dtype=torch.long)
    hold_mask_tokens = torch.zeros(table.size(0), dtype=torch.bool, device=device)
    hold_mask_tokens[list(holdout)] = True
    n_tokens = table.size(0)
    hold_ok = hold_n = seen_ok = seen_n = hold_fac = seen_fac = 0
    for start in range(0, len(seqs), 128):
        batch = seqs[start : start + 128].to(device)
        inp, tgt = batch[:, :-1], batch[:, 1:]
        c_prev = c_table[inp]
        s_prev = s_table[inp]
        jump_log, c_log, d_log, e_hat = model(table[inp], s_prev)
        b, tlen = tgt.shape
        gold = tgt.reshape(-1)
        if lattice.kind == "flat":
            # No fake (c,s) compose — score continuous head against codebook table.
            pred = e_hat.reshape(b * tlen, -1)
            factor_ok = torch.zeros(b * tlen, dtype=torch.bool, device=device)
        else:
            jump = jump_log.argmax(-1) == 1
            c_hat = torch.where(jump, c_log.argmax(-1), c_prev)
            delta_hat = d_log.argmax(-1)
            s_hat = (s_prev + delta_hat) % lattice.n_slots
            composed = lattice.compose_factors(
                c_hat.reshape(-1).cpu().numpy(), s_hat.reshape(-1).cpu().numpy()
            )
            pred = torch.tensor(composed, device=device, dtype=torch.float32)
            factor_ok = (c_hat.reshape(-1) == c_table[gold]) & (
                s_hat.reshape(-1) == s_table[gold]
            )
        nn_ids = cosine_logits(pred, table, temp=1.0).argmax(-1)
        ok = nn_ids == gold
        is_hold = hold_mask_tokens[gold]
        hold_n += int(is_hold.sum().item())
        seen_n += int((~is_hold).sum().item())
        hold_ok += int((ok & is_hold).sum().item())
        seen_ok += int((ok & ~is_hold).sum().item())
        hold_fac += int((factor_ok & is_hold).sum().item())
        seen_fac += int((factor_ok & ~is_hold).sum().item())
    chance = 1.0 / n_tokens
    return {
        "holdout_acc": hold_ok / max(hold_n, 1),
        "seen_acc": seen_ok / max(seen_n, 1),
        "holdout_factor_acc": hold_fac / max(hold_n, 1),
        "seen_factor_acc": seen_fac / max(seen_n, 1),
        "holdout_n": hold_n,
        "seen_n": seen_n,
        "chance": chance,
        "holdout_minus_chance": hold_ok / max(hold_n, 1) - chance,
        # Trivial Bayes/rotate rule on this task: always (c, s+1)
        "rotate_rule_holdout_acc": float("nan"),  # filled by caller if available
    }


@torch.no_grad()
def eval_closed(
    model: ClosedLM,
    lattice: Lattice,
    seqs: torch.Tensor,
    out_ids: list[int],
    holdout: set[int],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    table = emb_table(lattice, device)
    inv = torch.tensor(out_ids, device=device, dtype=torch.long)
    hold_mask_tokens = torch.zeros(table.size(0), dtype=torch.bool, device=device)
    hold_mask_tokens[list(holdout)] = True
    hold_ok = hold_n = seen_ok = seen_n = 0
    for start in range(0, len(seqs), 128):
        batch = seqs[start : start + 128].to(device)
        inp, tgt = batch[:, :-1], batch[:, 1:]
        pred_i = model(table[inp]).argmax(-1).reshape(-1)
        pred = inv[pred_i]
        gold = tgt.reshape(-1)
        ok = pred == gold
        is_hold = hold_mask_tokens[gold]
        hold_n += int(is_hold.sum().item())
        seen_n += int((~is_hold).sum().item())
        hold_ok += int((ok & is_hold).sum().item())
        seen_ok += int((ok & ~is_hold).sum().item())
    chance = 1.0 / table.size(0)
    return {
        "holdout_acc": hold_ok / max(hold_n, 1),
        "seen_acc": seen_ok / max(seen_n, 1),
        "holdout_n": hold_n,
        "seen_n": seen_n,
        "chance": chance,
        "holdout_minus_chance": hold_ok / max(hold_n, 1)
        - (0.0 if not any(t in out_ids for t in holdout) else chance),
    }


METHOD_LATTICE = {
    "open_true": "true",
    "open_residual": "residual_vq",
    "open_hybrid": "hybrid",
    "open_radial": "radial",
    "open_flat": "flat",
    "closed_exclude": "true",
    "closed_include": "true",
}


def rotate_rule_holdout_acc(
    seqs: torch.Tensor, holdout: set[int], n_slots: int
) -> float:
    """Trivial rule: always predict same cluster, slot+1."""
    inp, tgt = seqs[:, :-1], seqs[:, 1:]
    c = inp // n_slots
    s = inp % n_slots
    pred = c * n_slots + ((s + 1) % n_slots)
    gold = tgt.reshape(-1)
    pred_f = pred.reshape(-1)
    hold_m = torch.tensor([int(g) in holdout for g in gold.tolist()], dtype=torch.bool)
    if int(hold_m.sum().item()) == 0:
        return float("nan")
    return float((pred_f[hold_m] == gold[hold_m]).float().mean().item())


def run_one(method: str, cfg: Scale, seed: int, device: torch.device) -> dict[str, Any]:
    set_seed(seed)
    world = make_synthetic_world(cfg.n_clusters, cfg.n_slots, cfg.feature_dim, seed=seed)
    holdout = choose_holdout(cfg.n_clusters, cfg.n_slots, cfg.holdout_frac, seed)
    train_ids = sorted(set(range(world["n_tokens"])) - holdout)
    lattice = Lattice(METHOD_LATTICE[method], world, train_ids, seed=seed)

    # Full rotate sequences for everyone; holdout answers are loss-masked, not deleted.
    train_seq = make_rotate_sequences(
        cfg.n_clusters,
        cfg.n_slots,
        cfg.n_seq_train,
        cfg.seq_len,
        seed + 101,
        forbidden_targets=None,
    )
    test_seq = make_rotate_sequences(
        cfg.n_clusters,
        cfg.n_slots,
        cfg.n_seq_test,
        cfg.seq_len,
        seed + 707,
        forbidden_targets=None,
    )
    rot_hold = rotate_rule_holdout_acc(test_seq, holdout, cfg.n_slots)

    out: dict[str, Any] = {
        "method": method,
        "scale": cfg.name,
        "seed": seed,
        "n_holdout": len(holdout),
        "n_train_tokens": len(train_ids),
        "rotate_rule_holdout_acc": rot_hold,
    }

    if method.startswith("open_"):
        model = StructuralLM(
            cfg.n_clusters,
            cfg.n_slots,
            cfg.feature_dim,
            cfg.embed_dim,
            cfg.hidden_dim,
            cfg.seq_len,
        ).to(device)
        train_structural(model, lattice, train_seq, train_ids, holdout, cfg, device)
        metrics = eval_open(model, lattice, test_seq, holdout, device)
    else:
        out_ids = train_ids if method == "closed_exclude" else list(range(world["n_tokens"]))
        model = ClosedLM(
            len(out_ids), cfg.feature_dim, cfg.embed_dim, cfg.hidden_dim, cfg.seq_len
        ).to(device)
        train_closed(
            model,
            lattice,
            train_seq,
            out_ids,
            cfg,
            device,
            holdout=holdout if method == "closed_exclude" else None,
        )
        metrics = eval_closed(model, lattice, test_seq, out_ids, holdout, device)

    out.update(metrics)
    out["rotate_rule_holdout_acc"] = rot_hold
    out["holdout_minus_rotate"] = float(out["holdout_acc"] - rot_hold)
    return out


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    by: dict[tuple[str, str], list] = {}
    for r in runs:
        by.setdefault((r["scale"], r["method"]), []).append(r)
    out: dict[str, Any] = {"by_scale_method": {}, "pairwise": []}
    for (scale, method), rows in sorted(by.items()):
        entry = {"n_seeds": len(rows), "metrics": {}}
        for m in (
            "holdout_acc",
            "seen_acc",
            "holdout_minus_chance",
            "holdout_factor_acc",
            "seen_factor_acc",
            "rotate_rule_holdout_acc",
            "holdout_minus_rotate",
        ):
            vals = [float(r[m]) for r in rows if r.get(m) is not None and r[m] == r[m]]
            if vals:
                entry["metrics"][m] = mean_ci_95(vals)
        out["by_scale_method"][f"{scale}/{method}"] = entry

    for scale in sorted({s for s, _ in by}):
        for treatment in (
            "open_true",
            "open_residual",
            "open_hybrid",
            "open_radial",
            "open_flat",
        ):
            trows = sorted(by.get((scale, treatment), []), key=lambda r: r["seed"])
            for control in ("closed_exclude", "open_flat", "closed_include"):
                if treatment == control:
                    continue
                cmap = {r["seed"]: r for r in by.get((scale, control), [])}
                paired = [r for r in trows if r["seed"] in cmap]
                if len(paired) < 2:
                    continue
                a = [float(r["holdout_acc"]) for r in paired]
                b = [float(cmap[r["seed"]]["holdout_acc"]) for r in paired]
                out["pairwise"].append(
                    {
                        "scale": scale,
                        "treatment": treatment,
                        "control": control,
                        "metric": "holdout_acc",
                        **paired_ttest(a, b),
                        "treatment_mean": sum(a) / len(a),
                        "control_mean": sum(b) / len(b),
                    }
                )
    return out


def verdict(summary: dict[str, Any]) -> dict[str, Any]:
    claims = []
    for method in ("open_true", "open_residual", "open_hybrid", "open_radial"):
        good = []
        for key, entry in summary["by_scale_method"].items():
            if not key.endswith("/" + method):
                continue
            m = entry["metrics"].get("holdout_minus_chance")
            if m and m["ci95_low"] > 0.15:
                good.append(key)
        claims.append(
            {
                "claim": f"{method}: holdout >> chance (Δ CI_low>0.15)",
                "supported": bool(good),
                "supported_by": good,
            }
        )
        for control, label in (("closed_exclude", "closed_exclude"), ("open_flat", "open_flat")):
            wins = []
            for p in summary["pairwise"]:
                if (
                    p["treatment"] == method
                    and p["control"] == control
                    and p.get("p_value") is not None
                    and p["p_value"] < 0.05
                    and p["treatment_mean"] > p["control_mean"]
                ):
                    wins.append(f"{p['scale']}/{method}")
            claims.append(
                {
                    "claim": f"{method} > {label} on holdout (p<0.05)",
                    "supported": bool(wins),
                    "supported_by": wins,
                }
            )

    closed0 = []
    for key, entry in summary["by_scale_method"].items():
        if "/closed_exclude" not in key:
            continue
        m = entry["metrics"].get("holdout_acc")
        if m and m["ci95_high"] < 0.05:
            closed0.append(key)
    claims.append(
        {
            "claim": "closed_exclude holdout ≈ 0",
            "supported": bool(closed0),
            "supported_by": closed0,
        }
    )

    # Audit: holdout accuracy must beat the rotate/Bayes rule, not just chance
    beats_rotate = []
    for method in ("open_true", "open_residual", "open_hybrid"):
        for key, entry in summary["by_scale_method"].items():
            if not key.endswith("/" + method):
                continue
            m = entry["metrics"].get("holdout_minus_rotate")
            if m and m["ci95_low"] > 0.05:
                beats_rotate.append(key)
    claims.append(
        {
            "claim": "open factor models beat rotate/Bayes holdout (Δ CI_low>0.05)",
            "supported": bool(beats_rotate),
            "supported_by": beats_rotate,
        }
    )

    n = sum(1 for c in claims if c["supported"])
    # Never auto-SUPPORT without beating the rotate ceiling on holdout
    if n >= 8 and beats_rotate:
        overall = "NEVER_SEEN_ANSWERS_SUPPORTED"
    elif n >= 3:
        overall = "NEVER_SEEN_ANSWERS_MIXED"
    else:
        overall = "NEVER_SEEN_ANSWERS_FAIL"
    return {"overall": overall, "n_supported": n, "n_claims": len(claims), "claims": claims}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", nargs="+", default=["S", "M"])
    ap.add_argument(
        "--methods",
        nargs="+",
        default=[
            "open_true",
            "open_residual",
            "open_hybrid",
            "open_radial",
            "open_flat",
            "closed_exclude",
            "closed_include",
        ],
    )
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument(
        "--out",
        default=str(
            Path(__file__).resolve().parents[1]
            / "public"
            / "data"
            / "experiment_never_seen.json"
        ),
    )
    args = ap.parse_args()

    if args.quick:
        scales = [
            Scale("S", 8, 5, 32, 64, 128, 0.25, 12, 2048, 512, 6, 64, 2e-3, 0.05),
        ]
        args.n_seeds = 2
        args.methods = [
            "open_true",
            "open_residual",
            "open_hybrid",
            "open_flat",
            "closed_exclude",
            "closed_include",
        ]
    else:
        scales = [s for s in SCALES if s.name in args.scales]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    print(
        f"NEVER-SEEN RUN device={device} scales={[s.name for s in scales]} "
        f"methods={args.methods} seeds={seeds}"
    )
    t0 = time.time()
    runs = []
    for cfg in scales:
        for method in args.methods:
            for seed in seeds:
                print(f"→ {cfg.name}/{method}/seed={seed}")
                r = run_one(method, cfg, seed, device)
                runs.append(r)
                print(
                    f"  holdout={r['holdout_acc']:.3f} seen={r['seen_acc']:.3f} "
                    f"chance={r['chance']:.3f} Δ={r['holdout_minus_chance']:.3f} "
                    f"vs_rot={r.get('holdout_minus_rotate', float('nan')):.3f} "
                    f"hold_fac={r.get('holdout_factor_acc', float('nan')):.3f}"
                )

    summary = summarize(runs)
    artifact = {
        "title": "Never-seen answer test (open-set lattice decode)",
        "protocol": (
            "Hold out (c,s) answer pairs from target loss; fit μ,σ on train only; "
            "train CE(c)+CE(Δslot)+MSE+InfoNCE (relative slot avoids absolute-label "
            "suppression); decode compose(c, s_prev+Δ); NN over full lattice."
        ),
        "config": {
            "scales": [asdict(s) for s in scales],
            "methods": args.methods,
            "seeds": seeds,
            "device": str(device),
        },
        "runs": runs,
        "summary": summary,
        "verdict": verdict(summary),
        "elapsed_seconds": time.time() - t0,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, indent=2))

    print("\n=== MEANS ===")
    for key, entry in summary["by_scale_method"].items():
        def g(m):
            return entry["metrics"].get(m, {})

        print(
            f"{key:28s} hold={g('holdout_acc').get('mean', float('nan')):.3f} "
            f"[{g('holdout_acc').get('ci95_low', float('nan')):.3f},"
            f"{g('holdout_acc').get('ci95_high', float('nan')):.3f}] "
            f"seen={g('seen_acc').get('mean', float('nan')):.3f} "
            f"Δchance={g('holdout_minus_chance').get('mean', float('nan')):.3f}"
        )
    print("\n=== VERDICT ===")
    print(json.dumps(artifact["verdict"], indent=2))
    print(f"\nWrote {out} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
