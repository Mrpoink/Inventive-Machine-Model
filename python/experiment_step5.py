#!/usr/bin/env python3
"""
Step 5 — decode Idea language → tok_emb / token id.

Regular LM decoders usually do: h → logits over vocab → CE(token_id).
Here the product path is factor-first:
  LM lives in (c,p) / idea_e
  Decode: (c,p) → e=μ+σ → nearest tok_emb (or InfoNCE-trained projector)

Tests:
  A) Deterministic compose decode: gold (c,p) → e → NN tok_emb table → token
  B) Learned projector: e → pred_tok_emb, InfoNCE vs true tok_emb, then NN
  C) End-to-end smoke: discrete LM next-(c,p) → compose decode → token acc

```bash
cd python && python3 experiment_step5.py --scales S M --n-seeds 5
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


def _nn_ids(emb: np.ndarray, table: np.ndarray) -> np.ndarray:
    shape = emb.shape
    flat = emb.reshape(-1, shape[-1])
    fn = flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-8)
    tn = table / (np.linalg.norm(table, axis=1, keepdims=True) + 1e-8)
    return (fn @ tn.T).argmax(1).reshape(shape[:-1])


def _cosine_logits(pred: torch.Tensor, bank: torch.Tensor, temp: float = 0.07) -> torch.Tensor:
    pred = F.normalize(pred, dim=-1)
    bank = F.normalize(bank, dim=-1)
    return pred @ bank.T / temp


class Projector(nn.Module):
    """idea_e → tok_emb space."""

    def __init__(self, dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        return self.net(e)


class DiscreteFactorLM(nn.Module):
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


def train_projector(
    e: np.ndarray,
    tok_emb: np.ndarray,
    epochs: int,
    seed: int,
    device: torch.device,
) -> Projector:
    torch.manual_seed(seed)
    model = Projector(e.shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    # flatten sequences
    ef = e.reshape(-1, e.shape[-1])
    tf = tok_emb.reshape(-1, tok_emb.shape[-1])
    n = len(ef)
    n_train = int(0.8 * n)
    loader = DataLoader(
        TensorDataset(
            torch.tensor(ef[:n_train], dtype=torch.float32),
            torch.tensor(tf[:n_train], dtype=torch.float32),
        ),
        batch_size=256,
        shuffle=True,
    )
    bank = torch.tensor(tf[:n_train], dtype=torch.float32, device=device)
    # subsample bank for InfoNCE
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            # in-batch InfoNCE + MSE
            logits = _cosine_logits(pred, yb)
            labels = torch.arange(len(xb), device=device)
            loss = F.cross_entropy(logits, labels) + F.mse_loss(pred, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def eval_projector(
    model: Projector, e: np.ndarray, tok_table: np.ndarray, gold_ids: np.ndarray, device: torch.device
) -> float:
    model.eval()
    flat_e = e.reshape(-1, e.shape[-1])
    pred = model(torch.tensor(flat_e, dtype=torch.float32, device=device)).cpu().numpy()
    pred_ids = _nn_ids(pred, tok_table)
    return float((pred_ids == gold_ids.reshape(-1)).mean())


def train_eval_lm_decode(
    c: np.ndarray,
    p: np.ndarray,
    gold_ids: np.ndarray,
    cb: IdeaPositionCodebook,
    tok_table: np.ndarray,
    n_ideas: int,
    n_slots: int,
    epochs: int,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    """Discrete LM predicts next (c,p); decode via e=μ+σ → NN tok_table."""
    torch.manual_seed(seed)
    model = DiscreteFactorLM(n_ideas, n_slots).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    n_train = int(0.8 * len(gold_ids))
    loader = DataLoader(
        TensorDataset(
            torch.tensor(c[:n_train], dtype=torch.long),
            torch.tensor(p[:n_train], dtype=torch.long),
            torch.tensor(gold_ids[:n_train], dtype=torch.long),
        ),
        batch_size=64,
        shuffle=True,
    )
    model.train()
    for _ in range(epochs):
        for cb_, pb_, yb in loader:
            cb_, pb_, yb = cb_.to(device), pb_.to(device), yb.to(device)
            # teacher force on input factors; targets from gold next token → (c,p)
            yc = yb[:, 1:] // n_slots
            yp = yb[:, 1:] % n_slots
            lc, lp = model(cb_[:, :-1], pb_[:, :-1])
            loss = F.cross_entropy(lc.reshape(-1, n_ideas), yc.reshape(-1))
            loss = loss + F.cross_entropy(lp.reshape(-1, n_slots), yp.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        cb_ = torch.tensor(c[n_train:], dtype=torch.long, device=device)
        pb_ = torch.tensor(p[n_train:], dtype=torch.long, device=device)
        yb = gold_ids[n_train:]
        lc, lp = model(cb_[:, :-1], pb_[:, :-1])
        pc = lc.argmax(-1).cpu().numpy()
        pp = lp.argmax(-1).cpu().numpy()
        # compose decode
        assert cb.mu is not None and cb.sigma is not None
        e_hat = cb.mu[pc.reshape(-1)] + cb.sigma[pp.reshape(-1)]
        pred_tok = _nn_ids(e_hat, tok_table).reshape(pc.shape)
        gold_next = yb[:, 1:]
        factor_acc = float(((pc == (gold_next // n_slots)) & (pp == (gold_next % n_slots))).mean())
        tok_acc = float((pred_tok == gold_next).mean())
        # also direct tid from predicted factors
        tid_acc = float(((pc * n_slots + pp) == gold_next).mean())
    return {
        "lm_factor_acc": factor_acc,
        "lm_compose_nn_tok_acc": tok_acc,
        "lm_cp_tid_acc": tid_acc,
    }


def run_one(scale_name: str, world: str, seed: int, device: torch.device) -> dict[str, Any]:
    scale = SCALES[scale_name]
    w = make_world(world, scale, seed)
    n_ideas, n_slots = w["n_ideas"], w["n_slots"]
    n_tokens = n_ideas * n_slots

    codebook = IdeaPositionCodebook(n_ideas, n_slots).fit(
        w["prototypes"], seed=seed, slot_first=True
    )
    # tok_emb table = world prototypes (human/tokenizer side)
    tok_table = w["prototypes"].astype(np.float32)

    world_ids, seq_feats = make_sequences(w, n_seq=512, seq_len=24, seed=seed + 9)
    # Map world tids → codebook (c,p) via encoding clean prototypes
    clean = codebook.encode(w["prototypes"])
    # Gold tok_embs along sequence
    tok_emb_seq = tok_table[world_ids]

    # Encode noisy → idea factors / e
    flat = seq_feats.reshape(-1, seq_feats.shape[-1])
    enc = codebook.encode(flat)
    e_seq = enc.embedding.reshape(seq_feats.shape)
    c_seq = enc.cluster.reshape(world_ids.shape)
    p_seq = enc.slot.reshape(world_ids.shape)

    # Codebook-native gold ids for LM (aligned via clean proto encode)
    world_to_cb = clean.cluster * n_slots + clean.slot
    gold_cb = world_to_cb[world_ids]

    # A) Deterministic: gold codebook (c,p) → e → NN tok_table
    gc = gold_cb // n_slots
    gs = gold_cb % n_slots
    e_det = codebook.compose(gc.reshape(-1), gs.reshape(-1))
    # Need alignment: codebook e may not sit in tok_table coords if μ/σ basis ≠ prototypes
    # Map each codebook tid → best world tid via compose NN into tok_table once
    cb_table = np.stack(
        [codebook.mu[c] + codebook.sigma[s] for c in range(n_ideas) for s in range(n_slots)]
    ).astype(np.float32)
    cb_to_world = _nn_ids(cb_table, tok_table)  # [n_tokens] world tid for each cb tid
    det_world = cb_to_world[gold_cb]
    det_acc = float((det_world == world_ids).mean())

    # Direct: predicted world id from compose of gold cb factors through mapping
    # (same as above)

    # B) Learned projector idea_e → tok_emb, InfoNCE/MSE, NN
    epochs_p = 20 if scale_name == "S" else 16
    proj = train_projector(e_seq, tok_emb_seq, epochs=epochs_p, seed=seed, device=device)
    proj_acc = eval_projector(proj, e_seq, tok_table, world_ids, device)
    # oracle e projector
    oracle_e = codebook.compose(gc.reshape(-1), gs.reshape(-1)).reshape(e_seq.shape)
    proj_o = train_projector(oracle_e, tok_emb_seq, epochs=epochs_p, seed=seed + 1, device=device)
    proj_oracle_acc = eval_projector(proj_o, oracle_e, tok_table, world_ids, device)

    # C) LM predicts next (c,p); decode e=μ+σ → NN tok_emb table
    epochs_lm = 14 if scale_name == "S" else 12
    torch.manual_seed(seed)
    model = DiscreteFactorLM(n_ideas, n_slots).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    n_train = int(0.8 * len(gold_cb))
    loader = DataLoader(
        TensorDataset(
            torch.tensor(c_seq[:n_train], dtype=torch.long),
            torch.tensor(p_seq[:n_train], dtype=torch.long),
            torch.tensor(gold_cb[:n_train], dtype=torch.long),
        ),
        batch_size=64,
        shuffle=True,
    )
    model.train()
    for _ in range(epochs_lm):
        for a, b, y in loader:
            a, b, y = a.to(device), b.to(device), y.to(device)
            yc, yp = y[:, 1:] // n_slots, y[:, 1:] % n_slots
            lc, lp = model(a[:, :-1], b[:, :-1])
            loss = F.cross_entropy(lc.reshape(-1, n_ideas), yc.reshape(-1))
            loss = loss + F.cross_entropy(lp.reshape(-1, n_slots), yp.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        a = torch.tensor(c_seq[n_train:], dtype=torch.long, device=device)
        b = torch.tensor(p_seq[n_train:], dtype=torch.long, device=device)
        lc, lp = model(a[:, :-1], b[:, :-1])
        pc, pp = lc.argmax(-1).cpu().numpy(), lp.argmax(-1).cpu().numpy()
        e_hat = codebook.mu[pc.reshape(-1)] + codebook.sigma[pp.reshape(-1)]
        world_pred = _nn_ids(e_hat, tok_table).reshape(pc.shape)
        world_gold = world_ids[n_train:][:, 1:]
        lm_world_acc = float((world_pred == world_gold).mean())
        cb_pred = pc * n_slots + pp
        lm_cb_acc = float((cb_pred == gold_cb[n_train:][:, 1:]).mean())
        factor_acc = float(
            ((pc == gold_cb[n_train:][:, 1:] // n_slots) & (pp == gold_cb[n_train:][:, 1:] % n_slots)).mean()
        )

    return {
        "scale": scale_name,
        "world": world,
        "seed": seed,
        "det_compose_world_acc": det_acc,
        "proj_idea_e_tok_acc": proj_acc,
        "proj_oracle_e_tok_acc": proj_oracle_acc,
        "lm_cb_factor_tid_acc": lm_cb_acc,
        "lm_compose_nn_world_acc": lm_world_acc,
        "lm_internal_factor_acc": factor_acc,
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
            / "experiment_step5.json"
        ),
    )
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = list(range(args.n_seeds))
    print(f"STEP5 decode device={device} scales={args.scales} worlds={args.worlds}")
    t0 = time.time()
    runs = []
    for sn in args.scales:
        for world in args.worlds:
            for seed in seeds:
                r = run_one(sn, world, seed, device)
                print(
                    f"→ {sn}/{world}/s{seed}  "
                    f"det={r['det_compose_world_acc']:.3f} "
                    f"proj={r['proj_idea_e_tok_acc']:.3f} "
                    f"proj_orc={r['proj_oracle_e_tok_acc']:.3f} "
                    f"lm_cb={r['lm_cb_factor_tid_acc']:.3f} "
                    f"lm_world={r['lm_compose_nn_world_acc']:.3f}",
                    flush=True,
                )
                runs.append(r)

    by: dict[str, list] = {}
    for r in runs:
        by.setdefault(f"{r['scale']}/{r['world']}", []).append(r)
    metrics = [
        "det_compose_world_acc",
        "proj_idea_e_tok_acc",
        "proj_oracle_e_tok_acc",
        "lm_cb_factor_tid_acc",
        "lm_compose_nn_world_acc",
        "lm_internal_factor_acc",
    ]
    summary = {
        k: {m: mean_ci_95([float(x[m]) for x in rs]) for m in metrics}
        for k, rs in sorted(by.items())
    }

    claims = []
    det_ok = [k for k, e in summary.items() if e["det_compose_world_acc"]["mean"] > 0.9]
    claims.append(
        {
            "claim": "deterministic (c,p)→e→NN tok_emb mean>0.9 somewhere",
            "supported": bool(det_ok),
            "supported_by": det_ok,
        }
    )
    proj_ok = [k for k, e in summary.items() if e["proj_oracle_e_tok_acc"]["mean"] > 0.85]
    claims.append(
        {
            "claim": "projector oracle_e→tok_emb mean>0.85 somewhere",
            "supported": bool(proj_ok),
            "supported_by": proj_ok,
        }
    )
    lm_ok = [k for k, e in summary.items() if e["lm_cb_factor_tid_acc"]["mean"] > 0.7]
    claims.append(
        {
            "claim": "LM (c,p) decode to codebook tid mean>0.7 somewhere",
            "supported": bool(lm_ok),
            "supported_by": lm_ok,
        }
    )
    lm_w = [k for k, e in summary.items() if e["lm_compose_nn_world_acc"]["mean"] > 0.5]
    claims.append(
        {
            "claim": "LM compose→NN world tok_emb mean>0.5 somewhere",
            "supported": bool(lm_w),
            "supported_by": lm_w,
        }
    )

    n = sum(1 for c in claims if c["supported"])
    verd = {
        "overall": "STEP5_PASS" if n >= 3 else "STEP5_MIXED",
        "n_supported": n,
        "n_claims": len(claims),
        "claims": claims,
        "decode_path": "(c,p) -> e=mu+sigma -> NN tok_emb (deterministic or after LM)",
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Step 5 — decode Idea language to tok_emb",
                "regular_decoder_note": (
                    "Standard Transformers: h→vocab logits→CE(token_id), often tied E. "
                    "Here: factors first, then e=μ+σ bridge into tok_emb space + NN / InfoNCE."
                ),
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
            f"{k:28s} det={e['det_compose_world_acc']['mean']:.3f} "
            f"proj={e['proj_idea_e_tok_acc']['mean']:.3f} "
            f"lm_cb={e['lm_cb_factor_tid_acc']['mean']:.3f} "
            f"lm_world={e['lm_compose_nn_world_acc']['mean']:.3f}"
        )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
