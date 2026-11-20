#!/usr/bin/env python3
"""
Idea-native LM → lattice bridge → softmax over existing tokens.

Think in idea_e / (c,p); attend over Idea sequence; propose next Idea;
score *existing* tok_emb rows (licensed by distance to ê or by (c,p) mass);
softmax → spelling. Holdout tokens never CE targets.

Methods:
  flat_ce          — standard: CE over all token ids (holdout masked)  [control]
  idea_soft        — predict ê; softmax(-||ê - tok_i|| / T) over full tok table
  cabinet_soft     — predict soft α(c), β(p); P(token)=α_c β_p ; softmax normalize
  idea_attend_soft — same as idea_soft but ê from attention over μ bank + σ bank

```bash
cd python && python3 experiment_idea_gated_softmax.py --scales S M --n-seeds 5 --max-epochs 48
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
METHODS = ["flat_ce", "idea_soft", "cabinet_soft", "idea_attend_soft"]


def choose_holdout(n_ideas: int, n_slots: int, frac: float, seed: int) -> set[int]:
    rng = np.random.default_rng(seed)
    all_ids = [c * n_slots + s for c in range(n_ideas) for s in range(n_slots)]
    must_keep = {c * n_slots + 0 for c in range(n_ideas)}
    candidates = [i for i in all_ids if i not in must_keep]
    n_hold = min(max(1, int(round(frac * len(all_ids)))), len(candidates))
    return set(rng.choice(candidates, size=n_hold, replace=False).tolist())


def lattice_table(mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    c, d = mu.shape
    s = sigma.shape[0]
    out = np.zeros((c * s, d), dtype=np.float32)
    for i in range(c):
        for j in range(s):
            out[i * s + j] = mu[i] + sigma[j]
    return out


# ── models ──────────────────────────────────────────────────────────────────


class FlatCeLM(nn.Module):
    """Standard-style: Idea sequence → logits over all token ids."""

    def __init__(self, dim: int, n_tokens: int, hidden: int = 128, n_layers: int = 2):
        super().__init__()
        self.in_proj = nn.Linear(dim, hidden)
        self.pos = nn.Embedding(256, hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=4, dim_feedforward=hidden * 2, batch_first=True, dropout=0.1
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out = nn.Linear(hidden, n_tokens)

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        b, t, _ = e.shape
        h = self.in_proj(e) + self.pos(
            torch.arange(t, device=e.device).unsqueeze(0).expand(b, -1)
        )
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=e.device)
        return self.out(self.blocks(h, mask=mask, is_causal=True))


class IdeaSoftLM(nn.Module):
    """Predict continuous ê; decode by distance softmax over tok_emb rows."""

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


class CabinetSoftLM(nn.Module):
    """Soft α over μ and β over σ → P(c,p)=α_c β_p over lattice tokens."""

    def __init__(self, n_ideas: int, n_slots: int, dim: int, hidden: int = 128, n_layers: int = 2):
        super().__init__()
        self.n_ideas, self.n_slots = n_ideas, n_slots
        self.in_proj = nn.Linear(dim, hidden)
        self.pos = nn.Embedding(256, hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=4, dim_feedforward=hidden * 2, batch_first=True, dropout=0.1
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out_c = nn.Linear(hidden, n_ideas)
        self.out_p = nn.Linear(hidden, n_slots)

    def forward(self, e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, _ = e.shape
        h = self.in_proj(e) + self.pos(
            torch.arange(t, device=e.device).unsqueeze(0).expand(b, -1)
        )
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=e.device)
        h = self.blocks(h, mask=mask, is_causal=True)
        return self.out_c(h), self.out_p(h)


class IdeaAttendSoftLM(nn.Module):
    """Attend over μ and σ banks to form ê = Σ α μ + Σ β σ; distance-softmax decode."""

    def __init__(self, n_ideas: int, n_slots: int, dim: int, hidden: int = 128, n_layers: int = 2):
        super().__init__()
        self.n_ideas, self.n_slots, self.dim = n_ideas, n_slots, dim
        self.in_proj = nn.Linear(dim, hidden)
        self.pos = nn.Embedding(256, hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=4, dim_feedforward=hidden * 2, batch_first=True, dropout=0.1
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.q_c = nn.Linear(hidden, hidden)
        self.q_p = nn.Linear(hidden, hidden)
        self.k_mu = nn.Linear(dim, hidden)
        self.k_sig = nn.Linear(dim, hidden)
        self.register_buffer("mu", torch.zeros(n_ideas, dim), persistent=False)
        self.register_buffer("sigma", torch.zeros(n_slots, dim), persistent=False)

    def set_codebook(self, mu: np.ndarray, sigma: np.ndarray) -> None:
        device = self.in_proj.weight.device
        self.mu = torch.tensor(mu, dtype=torch.float32, device=device)
        self.sigma = torch.tensor(sigma, dtype=torch.float32, device=device)

    def forward(self, e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, _ = e.shape
        h = self.in_proj(e) + self.pos(
            torch.arange(t, device=e.device).unsqueeze(0).expand(b, -1)
        )
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=e.device)
        h = self.blocks(h, mask=mask, is_causal=True)
        # attention over Idea bank (cabinets) and drawer bank
        qc = self.q_c(h)  # (B,T,H)
        qp = self.q_p(h)
        km = self.k_mu(self.mu)  # (C,H)
        ks = self.k_sig(self.sigma)  # (S,H)
        lc = torch.einsum("bth,ch->btc", qc, km) / (km.shape[-1] ** 0.5)
        lp = torch.einsum("bth,sh->bts", qp, ks) / (ks.shape[-1] ** 0.5)
        alpha = F.softmax(lc, dim=-1)
        beta = F.softmax(lp, dim=-1)
        e_hat = alpha @ self.mu + beta @ self.sigma
        return lc, lp, e_hat


def dist_logits(e_hat: torch.Tensor, tok: torch.Tensor, temp: float) -> torch.Tensor:
    """Logits = -||e - tok_i|| / T  (higher = closer)."""
    # e_hat (B,T,D), tok (V,D)
    # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a·b
    a2 = (e_hat ** 2).sum(-1, keepdim=True)
    b2 = (tok ** 2).sum(-1)
    dist2 = a2 + b2 - 2 * (e_hat @ tok.T)
    dist = torch.sqrt(torch.clamp(dist2, min=0.0))
    return -dist / temp


def _allowed(tgt: torch.Tensor, hold_t: torch.Tensor) -> torch.Tensor:
    return ~torch.isin(tgt.reshape(-1), hold_t)


def train_flat(
    e_seq, gold, holdout, n_tokens, epochs, seed, device
) -> FlatCeLM:
    torch.manual_seed(seed)
    model = FlatCeLM(e_seq.shape[-1], n_tokens).to(device)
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
            logits = model(xb[:, :-1])
            tgt = y[:, 1:]
            allowed = _allowed(tgt, hold_t)
            if int(allowed.sum()) == 0:
                continue
            loss = F.cross_entropy(logits.reshape(-1, n_tokens)[allowed], tgt.reshape(-1)[allowed])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


def train_idea_soft(
    e_seq, gold, holdout, tok_table, epochs, seed, device, temp: float
) -> IdeaSoftLM:
    torch.manual_seed(seed)
    model = IdeaSoftLM(e_seq.shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    hold_t = torch.tensor(sorted(holdout), device=device, dtype=torch.long)
    tok = torch.tensor(tok_table, dtype=torch.float32, device=device)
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
            e_hat = model(xb[:, :-1])
            tgt = y[:, 1:]
            # Supervise ê toward next idea_e on seen only (no holdout target leak of id CE)
            allowed_2d = (~torch.isin(tgt, hold_t))
            if int(allowed_2d.sum()) == 0:
                continue
            target_e = xb[:, 1:]
            mse = ((e_hat - target_e) ** 2)[allowed_2d].mean()
            # Light CE via distance softmax on seen — reinforces tok spelling
            logits = dist_logits(e_hat, tok, temp)
            flat_allow = allowed_2d.reshape(-1)
            ce = F.cross_entropy(
                logits.reshape(-1, tok.shape[0])[flat_allow],
                tgt.reshape(-1)[flat_allow],
            )
            loss = mse + 0.25 * ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


def train_cabinet_soft(
    e_seq, gold, holdout, n_ideas, n_slots, epochs, seed, device
) -> CabinetSoftLM:
    torch.manual_seed(seed)
    model = CabinetSoftLM(n_ideas, n_slots, e_seq.shape[-1]).to(device)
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
            lc, lp = model(xb[:, :-1])
            tgt = y[:, 1:]
            yc, yp = tgt // n_slots, tgt % n_slots
            allowed = _allowed(tgt, hold_t)
            if int(allowed.sum()) == 0:
                continue
            # Factor CE on seen + joint token logit = lc[:,c] + lp[:,p]
            loss = F.cross_entropy(lc.reshape(-1, n_ideas)[allowed], yc.reshape(-1)[allowed])
            loss = loss + F.cross_entropy(
                lp.reshape(-1, n_slots)[allowed], yp.reshape(-1)[allowed]
            )
            # Softmax over lattice tokens: logit_tid = lc[c] + lp[p]
            b, t, _ = lc.shape
            joint = lc.unsqueeze(-1) + lp.unsqueeze(-2)  # (B,T,C,S)
            joint = joint.reshape(b, t, n_ideas * n_slots)
            loss = loss + 0.5 * F.cross_entropy(
                joint.reshape(-1, n_ideas * n_slots)[allowed], tgt.reshape(-1)[allowed]
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


def train_attend_soft(
    e_seq, gold, holdout, mu, sigma, tok_table, epochs, seed, device, temp: float
) -> IdeaAttendSoftLM:
    torch.manual_seed(seed)
    n_ideas, n_slots = mu.shape[0], sigma.shape[0]
    model = IdeaAttendSoftLM(n_ideas, n_slots, mu.shape[1]).to(device)
    model.set_codebook(mu, sigma)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    hold_t = torch.tensor(sorted(holdout), device=device, dtype=torch.long)
    tok = torch.tensor(tok_table, dtype=torch.float32, device=device)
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
            _lc, _lp, e_hat = model(xb[:, :-1])
            tgt = y[:, 1:]
            allowed_2d = ~torch.isin(tgt, hold_t)
            if int(allowed_2d.sum()) == 0:
                continue
            mse = ((e_hat - xb[:, 1:]) ** 2)[allowed_2d].mean()
            allowed = allowed_2d.reshape(-1)
            # Token softmax licensed by Idea geometry (existing tok rows only)
            logits = dist_logits(e_hat, tok, temp)
            ce_tok = F.cross_entropy(
                logits.reshape(-1, tok.shape[0])[allowed], tgt.reshape(-1)[allowed]
            )
            loss = mse + 0.5 * ce_tok
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


@torch.no_grad()
def eval_preds(
    pred: np.ndarray,
    gold_world: np.ndarray,
    prev_world: np.ndarray,
    holdout: set[int],
    n_slots: int,
    n_ideas: int,
) -> dict[str, float]:
    hold_m = np.isin(gold_world, list(holdout))
    seen_m = ~hold_m

    def acc(mask: np.ndarray) -> float:
        if int(mask.sum()) == 0:
            return float("nan")
        return float((pred[mask] == gold_world[mask]).mean())

    hold = acc(hold_m)
    seen = acc(seen_m)
    rotate = (prev_world // n_slots) * n_slots + ((prev_world % n_slots + 1) % n_slots)
    rot = float((rotate[hold_m] == gold_world[hold_m]).mean()) if hold_m.any() else float("nan")
    return {
        "holdout_acc": hold,
        "seen_acc": seen,
        "holdout_over_seen": (hold / seen) if seen == seen and seen > 1e-8 else float("nan"),
        "rotate_holdout_acc": rot,
        "holdout_minus_rotate": hold - rot if rot == rot else float("nan"),
        "cabinet_floor": 1.0 / n_ideas,
        "holdout_minus_cabinet_floor": hold - 1.0 / n_ideas,
        "chance": 1.0 / (n_ideas * n_slots),
    }


@torch.no_grad()
def predict_flat(model, e_seq, device) -> np.ndarray:
    model.eval()
    xb = torch.tensor(e_seq, dtype=torch.float32, device=device)
    return model(xb[:, :-1]).argmax(-1).cpu().numpy()


@torch.no_grad()
def predict_idea_soft(model, e_seq, tok_table, temp, device) -> np.ndarray:
    model.eval()
    xb = torch.tensor(e_seq, dtype=torch.float32, device=device)
    tok = torch.tensor(tok_table, dtype=torch.float32, device=device)
    e_hat = model(xb[:, :-1])
    return dist_logits(e_hat, tok, temp).argmax(-1).cpu().numpy()


@torch.no_grad()
def predict_cabinet_soft(
    model, e_seq, n_ideas, n_slots, cp_to_world: np.ndarray, device
) -> np.ndarray:
    model.eval()
    xb = torch.tensor(e_seq, dtype=torch.float32, device=device)
    lc, lp = model(xb[:, :-1])
    # Softmax over lattice: joint = α⊗β via logits sum (codebook-native ids)
    joint = lc.unsqueeze(-1) + lp.unsqueeze(-2)
    joint = joint.reshape(*lc.shape[:2], n_ideas * n_slots)
    pred_cb = joint.argmax(-1).cpu().numpy()
    return cp_to_world[pred_cb]


@torch.no_grad()
def predict_attend_soft(model, e_seq, tok_table, temp, device) -> np.ndarray:
    model.eval()
    xb = torch.tensor(e_seq, dtype=torch.float32, device=device)
    tok = torch.tensor(tok_table, dtype=torch.float32, device=device)
    _, _, e_hat = model(xb[:, :-1])
    return dist_logits(e_hat, tok, temp).argmax(-1).cpu().numpy()


def run_one(
    scale_name: str,
    world: str,
    method: str,
    seed: int,
    device: torch.device,
    holdout_frac: float,
    max_epochs: int,
    temp: float,
) -> dict[str, Any]:
    scale = SCALES[scale_name]
    w = make_world(world, scale, seed)
    n_ideas, n_slots = w["n_ideas"], w["n_slots"]
    holdout = choose_holdout(n_ideas, n_slots, holdout_frac, seed)

    proto = w["prototypes"].astype(np.float32)
    cb = IdeaPositionCodebook(n_ideas, n_slots).fit(proto, seed=seed, peel="auto")
    assert cb.mu is not None and cb.sigma is not None
    # Tokenizer table = catalog prototypes (existing spellings only)
    tok_table = proto
    idea_lat = lattice_table(cb.mu, cb.sigma)
    # codebook-native id → world token id
    a2 = (idea_lat ** 2).sum(1, keepdims=True)
    b2 = (proto ** 2).sum(1)
    cp_to_world = (a2 + b2[None, :] - 2 * (idea_lat @ proto.T)).argmin(1).astype(np.int64)
    world_to_cb = np.zeros(len(proto), dtype=np.int64)
    for wid in range(len(proto)):
        # inverse: prefer first cb that maps to wid
        hits = np.where(cp_to_world == wid)[0]
        world_to_cb[wid] = int(hits[0]) if len(hits) else 0

    world_ids, seq_feats = make_sequences(w, n_seq=640, seq_len=24, seed=seed + 11)
    flat = seq_feats.reshape(-1, seq_feats.shape[-1])
    enc = cb.encode(flat)
    e_seq = enc.embedding.reshape(*world_ids.shape, -1)
    gold = world_ids
    gold_cb = world_to_cb[world_ids]
    holdout_cb = {int(world_to_cb[i]) for i in holdout}

    n = len(gold)
    n_train = int(0.8 * n)
    epochs = max_epochs

    if method == "flat_ce":
        model = train_flat(
            e_seq[:n_train], gold[:n_train], holdout, n_ideas * n_slots, epochs, seed, device
        )
        pred = predict_flat(model, e_seq[n_train:], device)
    elif method == "idea_soft":
        model = train_idea_soft(
            e_seq[:n_train],
            gold[:n_train],
            holdout,
            tok_table,
            epochs,
            seed,
            device,
            temp,
        )
        pred = predict_idea_soft(model, e_seq[n_train:], tok_table, temp, device)
    elif method == "cabinet_soft":
        # Train factors in codebook id space; decode → world via cp_to_world
        model = train_cabinet_soft(
            e_seq[:n_train],
            gold_cb[:n_train],
            holdout_cb,
            n_ideas,
            n_slots,
            epochs,
            seed,
            device,
        )
        pred = predict_cabinet_soft(
            model, e_seq[n_train:], n_ideas, n_slots, cp_to_world, device
        )
    elif method == "idea_attend_soft":
        model = train_attend_soft(
            e_seq[:n_train],
            gold[:n_train],
            holdout,
            cb.mu,
            cb.sigma,
            tok_table,
            epochs,
            seed,
            device,
            temp,
        )
        pred = predict_attend_soft(model, e_seq[n_train:], tok_table, temp, device)
    else:
        raise ValueError(method)

    metrics = eval_preds(
        pred,
        gold[n_train:][:, 1:],
        gold[n_train:][:, :-1],
        holdout,
        n_slots,
        n_ideas,
    )
    return {
        "scale": scale_name,
        "world": world,
        "method": method,
        "seed": seed,
        "peel_choice": cb.peel_choice,
        "catalog_coverage": cb.catalog_coverage(proto)["coverage"],
        "n_holdout": len(holdout),
        **metrics,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", nargs="+", default=["S", "M"])
    ap.add_argument("--worlds", nargs="+", default=WORLDS)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--holdout-frac", type=float, default=0.25)
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--max-epochs", type=int, default=48)
    ap.add_argument("--temp", type=float, default=0.3)
    ap.add_argument(
        "--out",
        default=str(
            Path(__file__).resolve().parents[1]
            / "public"
            / "data"
            / "experiment_idea_gated_softmax.json"
        ),
    )
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = list(range(args.n_seeds))
    print(
        f"IDEA-GATED SOFTMAX device={device} scales={args.scales} methods={args.methods} "
        f"epochs={args.max_epochs} temp={args.temp}",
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
                        args.temp,
                    )
                    print(
                        f"→ {sn}/{world}/{method}/s{seed}  "
                        f"hold={r['holdout_acc']:.3f} seen={r['seen_acc']:.3f} "
                        f"h/s={r['holdout_over_seen']:.3f} "
                        f"Δrot={r['holdout_minus_rotate']:+.3f}",
                        flush=True,
                    )
                    runs.append(r)

    by: dict[str, list] = {}
    for r in runs:
        by.setdefault(f"{r['scale']}/{r['world']}/{r['method']}", []).append(r)
    metrics = [
        "holdout_acc",
        "seen_acc",
        "holdout_over_seen",
        "rotate_holdout_acc",
        "holdout_minus_rotate",
        "holdout_minus_cabinet_floor",
    ]
    summary = {
        k: {m: mean_ci_95([float(x[m]) for x in rs]) for m in metrics}
        for k, rs in sorted(by.items())
    }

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
        match_rot = [
            k
            for k in keys
            if summary[k]["holdout_minus_rotate"]["ci95_low"] >= -0.05
            and summary[k]["holdout_acc"]["mean"] > 0.5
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
                "claim": f"{method}: holdout/seen CI_low>=0.9",
                "supported": bool(match_seen),
                "supported_by": match_seen,
            }
        )
        claims.append(
            {
                "method": method,
                "claim": f"{method}: holdout≈world-rotate (Δ CI_low>=-0.05)",
                "supported": bool(match_rot),
                "supported_by": match_rot,
            }
        )

    method_verdicts = {}
    for method in args.methods:
        mclaims = [c for c in claims if c["method"] == method]
        comp = any("holdout/seen" in c["claim"] and c["supported"] for c in mclaims)
        rot_ok = any("world-rotate" in c["claim"] and c["supported"] for c in mclaims)
        seen_ok = any(c["claim"].endswith("seen CI_low>0.6") and c["supported"] for c in mclaims)
        if comp and rot_ok:
            v = "PASS"
        elif comp or rot_ok:
            v = "MIXED"
        elif seen_ok:
            v = "FAIL_INVENT"
        else:
            v = "FAIL"
        method_verdicts[method] = {
            "verdict": v,
            "matches_seen": comp,
            "matches_world_rotate": rot_ok,
        }

    overall = (
        "IDEA_GATED_PASS"
        if any(v["verdict"] == "PASS" for v in method_verdicts.values())
        else (
            "IDEA_GATED_MIXED"
            if any(v["verdict"] == "MIXED" for v in method_verdicts.values())
            else "IDEA_GATED_FAIL"
        )
    )
    verd = {
        "overall": overall,
        "methods": method_verdicts,
        "claims": claims,
        "note": (
            "Softmax over existing tok rows licensed by Idea geometry; "
            "holdout never CE-targeted; world-rotate ≈ Bayes."
        ),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Idea-gated token softmax (think Ideas, spell existing tokens)",
                "pipeline": (
                    "attend Idea sequence → propose ê/(c,p) → score existing tok_emb "
                    "via distance or α⊗β lattice → softmax → token"
                ),
                "config": {
                    "scales": args.scales,
                    "worlds": args.worlds,
                    "methods": args.methods,
                    "holdout_frac": args.holdout_frac,
                    "max_epochs": args.max_epochs,
                    "temp": args.temp,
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
    print("\n=== means ===")
    for k, e in summary.items():
        print(
            f"{k:42s} hold={e['holdout_acc']['mean']:.3f} "
            f"seen={e['seen_acc']['mean']:.3f} "
            f"h/s={e['holdout_over_seen']['mean']:.3f} "
            f"Δrot={e['holdout_minus_rotate']['mean']:+.3f}"
        )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
