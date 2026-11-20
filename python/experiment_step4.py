#!/usr/bin/env python3
"""
Step 4 — horizontal LM that lives only in the Idea language.

No raw <tok_emb> bypass in the product path.
Inputs (Idea language only):
  - idea_e:     e_t = μ_c + σ_p  (from joint encode of noisy features)
  - discrete:   Embedding(c) + Embedding(p)  (tied to factor ids)
  - oracle_e:   e from true (c,p) compose  (upper bound encode)

Target: next codebook-native token id (c*S+p).

```bash
cd python && python3 experiment_step4.py --scales S M --n-seeds 5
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


class ContSeqLM(nn.Module):
    """LM over continuous Idea-language vectors e_t."""

    def __init__(self, dim: int, n_tokens: int, hidden: int = 128, n_layers: int = 2):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=4, dim_feedforward=hidden * 2, batch_first=True, dropout=0.1
        )
        self.in_proj = nn.Linear(dim, hidden)
        self.pos = nn.Embedding(256, hidden)
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out = nn.Linear(hidden, n_tokens)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        h = self.in_proj(x) + self.pos(
            torch.arange(t, device=x.device).unsqueeze(0).expand(b, -1)
        )
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=x.device)
        return self.out(self.blocks(h, mask=mask, is_causal=True))


class DiscreteFactorLM(nn.Module):
    """LM over discrete (c, p) — Embedding(c)+Embedding(p)."""

    def __init__(self, n_ideas: int, n_slots: int, hidden: int = 128, n_layers: int = 2):
        super().__init__()
        self.n_slots = n_slots
        self.n_tokens = n_ideas * n_slots
        self.c_emb = nn.Embedding(n_ideas, hidden)
        self.p_emb = nn.Embedding(n_slots, hidden)
        self.pos = nn.Embedding(256, hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=4, dim_feedforward=hidden * 2, batch_first=True, dropout=0.1
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out = nn.Linear(hidden, self.n_tokens)

    def forward(self, c: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        b, t = c.shape
        h = self.c_emb(c) + self.p_emb(p) + self.pos(
            torch.arange(t, device=c.device).unsqueeze(0).expand(b, t)
        )
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=c.device)
        return self.out(self.blocks(h, mask=mask, is_causal=True))


def _train_cont(
    x: np.ndarray, y: np.ndarray, n_tokens: int, epochs: int, seed: int, device: torch.device
) -> float:
    torch.manual_seed(seed)
    model = ContSeqLM(x.shape[-1], n_tokens).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    n_train = int(0.8 * len(y))
    loader = DataLoader(
        TensorDataset(
            torch.tensor(x[:n_train], dtype=torch.float32),
            torch.tensor(y[:n_train], dtype=torch.long),
        ),
        batch_size=64,
        shuffle=True,
    )
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = F.cross_entropy(
                model(xb[:, :-1]).reshape(-1, n_tokens), yb[:, 1:].reshape(-1)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    with torch.no_grad():
        xb = torch.tensor(x[n_train:], dtype=torch.float32, device=device)
        yb = torch.tensor(y[n_train:], dtype=torch.long, device=device)
        pred = model(xb[:, :-1]).argmax(-1)
        return float((pred == yb[:, 1:]).float().mean().cpu())


def _train_disc(
    c: np.ndarray,
    p: np.ndarray,
    y: np.ndarray,
    n_ideas: int,
    n_slots: int,
    epochs: int,
    seed: int,
    device: torch.device,
) -> float:
    torch.manual_seed(seed)
    model = DiscreteFactorLM(n_ideas, n_slots).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    n_train = int(0.8 * len(y))
    n_tokens = n_ideas * n_slots
    loader = DataLoader(
        TensorDataset(
            torch.tensor(c[:n_train], dtype=torch.long),
            torch.tensor(p[:n_train], dtype=torch.long),
            torch.tensor(y[:n_train], dtype=torch.long),
        ),
        batch_size=64,
        shuffle=True,
    )
    model.train()
    for _ in range(epochs):
        for cb, pb, yb in loader:
            cb, pb, yb = cb.to(device), pb.to(device), yb.to(device)
            loss = F.cross_entropy(
                model(cb[:, :-1], pb[:, :-1]).reshape(-1, n_tokens),
                yb[:, 1:].reshape(-1),
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    with torch.no_grad():
        cb = torch.tensor(c[n_train:], dtype=torch.long, device=device)
        pb = torch.tensor(p[n_train:], dtype=torch.long, device=device)
        yb = torch.tensor(y[n_train:], dtype=torch.long, device=device)
        pred = model(cb[:, :-1], pb[:, :-1]).argmax(-1)
        return float((pred == yb[:, 1:]).float().mean().cpu())


def run_one(scale_name: str, world: str, seed: int, device: torch.device) -> dict[str, Any]:
    scale = SCALES[scale_name]
    w = make_world(world, scale, seed)
    n_ideas, n_slots = w["n_ideas"], w["n_slots"]
    n_tokens = n_ideas * n_slots

    cb = IdeaPositionCodebook(n_ideas, n_slots).fit(
        w["prototypes"], seed=seed, peel="auto"
    )
    world_ids, seq_feats = make_sequences(w, n_seq=512, seq_len=24, seed=seed + 9)
    # codebook-native gold from clean prototypes
    clean = cb.encode(w["prototypes"])
    world_to_cb = clean.cluster * n_slots + clean.slot
    gold = world_to_cb[world_ids]

    flat = seq_feats.reshape(-1, seq_feats.shape[-1])
    enc = cb.encode(flat)
    e_seq = enc.embedding.reshape(seq_feats.shape)
    # factor ids from encode (Idea language discrete channel)
    c_seq = enc.cluster.reshape(world_ids.shape)
    p_seq = enc.slot.reshape(world_ids.shape)

    gc = gold // n_slots
    gs = gold % n_slots
    oracle_e = cb.compose(gc.reshape(-1), gs.reshape(-1)).reshape(e_seq.shape)

    epochs = 14 if scale_name == "S" else 12
    lm_idea_e = _train_cont(e_seq, gold, n_tokens, epochs, seed, device)
    lm_oracle_e = _train_cont(oracle_e, gold, n_tokens, epochs, seed + 1, device)
    lm_disc = _train_disc(c_seq, p_seq, gold, n_ideas, n_slots, epochs, seed, device)
    # discrete from gold factors (perfect encode ids)
    lm_disc_oracle = _train_disc(gc, gs, gold, n_ideas, n_slots, epochs, seed + 2, device)

    n_train = int(0.8 * len(gold))
    # World-space rotate (Bayes), mapped into codebook ids for fair Δ vs LM.
    prev_w = world_ids[n_train:][:, :-1]
    tgt_cb = gold[n_train:][:, 1:]
    rotate_w = (prev_w // n_slots) * n_slots + ((prev_w % n_slots + 1) % n_slots)
    rotate_acc = float((world_to_cb[rotate_w] == tgt_cb).mean())

    return {
        "scale": scale_name,
        "world": world,
        "seed": seed,
        "lm_idea_e": lm_idea_e,
        "lm_oracle_e": lm_oracle_e,
        "lm_discrete": lm_disc,
        "lm_discrete_oracle": lm_disc_oracle,
        "rotate_acc": rotate_acc,
        "lm_disc_minus_rotate": lm_disc - rotate_acc,
        "lm_disc_oracle_minus_rotate": lm_disc_oracle - rotate_acc,
        "lm_idea_minus_rotate": lm_idea_e - rotate_acc,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", nargs="+", default=["S", "M"])
    ap.add_argument("--worlds", nargs="+", default=WORLDS)
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument(
        "--out",
        default=str(
            Path(__file__).resolve().parents[1]
            / "public"
            / "data"
            / "experiment_step4.json"
        ),
    )
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = list(range(args.n_seeds))
    print(f"STEP4 Idea-language-only LM device={device} scales={args.scales} worlds={args.worlds}")
    t0 = time.time()
    runs: list[dict[str, Any]] = []
    for sn in args.scales:
        for world in args.worlds:
            for seed in seeds:
                r = run_one(sn, world, seed, device)
                print(
                    f"→ {sn}/{world}/s{seed}  "
                    f"e={r['lm_idea_e']:.3f} orc_e={r['lm_oracle_e']:.3f} "
                    f"disc={r['lm_discrete']:.3f} disc_orc={r['lm_discrete_oracle']:.3f} "
                    f"rot={r['rotate_acc']:.3f}",
                    flush=True,
                )
                runs.append(r)

    by: dict[str, list] = {}
    for r in runs:
        by.setdefault(f"{r['scale']}/{r['world']}", []).append(r)
    metrics = [
        "lm_idea_e",
        "lm_oracle_e",
        "lm_discrete",
        "lm_discrete_oracle",
        "rotate_acc",
        "lm_disc_minus_rotate",
        "lm_disc_oracle_minus_rotate",
        "lm_idea_minus_rotate",
    ]
    summary = {
        k: {m: mean_ci_95([float(x[m]) for x in rs]) for m in metrics}
        for k, rs in sorted(by.items())
    }

    claims = []
    # discrete oracle should be near rotate ceiling or beat chance substantially
    near_rot = []
    for k, e in summary.items():
        if e["lm_discrete_oracle"]["mean"] + 0.05 >= e["rotate_acc"]["mean"]:
            near_rot.append(k)
    claims.append(
        {
            "claim": "discrete oracle LM within 0.05 of rotate (or above) on most keys",
            "supported": len(near_rot) >= max(1, len(summary) // 2),
            "supported_by": near_rot,
        }
    )
    # encoded discrete usable
    disc_ok = [
        k
        for k, e in summary.items()
        if e["lm_discrete"]["mean"] > 0.5
    ]
    claims.append(
        {
            "claim": "discrete LM from encoded (c,p) mean>0.5 somewhere",
            "supported": bool(disc_ok),
            "supported_by": disc_ok,
        }
    )
    # idea_e tracks oracle_e
    track = [
        k
        for k, e in summary.items()
        if abs(e["lm_idea_e"]["mean"] - e["lm_oracle_e"]["mean"]) < 0.08
    ]
    claims.append(
        {
            "claim": "lm_idea_e within 0.08 of lm_oracle_e on most keys",
            "supported": len(track) >= max(1, len(summary) // 2),
            "supported_by": track,
        }
    )
    # product path has no raw — report language works if disc or e clears 0.7 on a world
    usable = [
        k
        for k, e in summary.items()
        if max(e["lm_discrete"]["mean"], e["lm_idea_e"]["mean"]) > 0.7
    ]
    claims.append(
        {
            "claim": "Idea-language-only LM (disc or e) mean>0.7 somewhere",
            "supported": bool(usable),
            "supported_by": usable,
        }
    )

    n = sum(1 for c in claims if c["supported"])
    verd = {
        "overall": "STEP4_PASS" if n >= 3 else "STEP4_MIXED",
        "n_supported": n,
        "n_claims": len(claims),
        "claims": claims,
        "note": "No raw tok_emb channel — Idea language only",
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Step 4 — horizontal LM in Idea language only",
                "design": "Inputs: e=μ+σ and/or discrete (c,p). No raw tok_emb bypass.",
                "config": {
                    "scales": args.scales,
                    "worlds": args.worlds,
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
            f"{k:28s} e={e['lm_idea_e']['mean']:.3f} "
            f"disc={e['lm_discrete']['mean']:.3f} "
            f"disc_orc={e['lm_discrete_oracle']['mean']:.3f} "
            f"rot={e['rotate_acc']['mean']:.3f}"
        )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
