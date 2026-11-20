#!/usr/bin/env python3
"""
Never-seen + spawn under the Steps 1–5 stack.

Stack: peel codebook → joint encode → discrete (c,p) LM → e=μ+σ → NN tok_emb.

Never-seen protocol (honest):
  - Hold out a fraction of lattice addresses (c,s) / token ids.
  - Codebook may be fit on all prototypes (geometry known) OR train-only prototypes.
  - LM never sees holdout ids as *targets* (loss masked).
  - Eval holdout next-token acc vs chance, vs rotate rule, vs seen.

Spawn protocol:
  - Fit codebook; spawn new μ; reuse σ; check compose+encode on new cabinet.

```bash
cd python && python3 experiment_stack_neverseen.py --scales S M --n-seeds 5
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
from ideas.discovery import hungarian_accuracy
from statsutil import mean_ci_95

WORLDS = ["additive", "slot_dominates", "additive_hi_sep"]


def _nn_ids(emb: np.ndarray, table: np.ndarray) -> np.ndarray:
    shape = emb.shape
    flat = emb.reshape(-1, shape[-1])
    fn = flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-8)
    tn = table / (np.linalg.norm(table, axis=1, keepdims=True) + 1e-8)
    return (fn @ tn.T).argmax(1).reshape(shape[:-1])


def choose_holdout(n_ideas: int, n_slots: int, frac: float, seed: int) -> set[int]:
    """Hold out (c,s) pairs; keep ≥1 slot per idea so μ remains estimable if needed."""
    rng = np.random.default_rng(seed)
    all_ids = [c * n_slots + s for c in range(n_ideas) for s in range(n_slots)]
    # per-idea keep slot 0 always in-train
    must_keep = {c * n_slots + 0 for c in range(n_ideas)}
    candidates = [i for i in all_ids if i not in must_keep]
    n_hold = max(1, int(round(frac * len(all_ids))))
    n_hold = min(n_hold, len(candidates))
    hold = set(rng.choice(candidates, size=n_hold, replace=False).tolist())
    return hold


class DiscreteFactorLM(nn.Module):
    def __init__(self, n_ideas: int, n_slots: int, hidden: int = 128, n_layers: int = 2):
        super().__init__()
        self.n_slots = n_slots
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


def train_lm_masked(
    c: np.ndarray,
    p: np.ndarray,
    gold_ids: np.ndarray,
    holdout: set[int],
    n_ideas: int,
    n_slots: int,
    epochs: int,
    seed: int,
    device: torch.device,
) -> DiscreteFactorLM:
    torch.manual_seed(seed)
    model = DiscreteFactorLM(n_ideas, n_slots).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    hold_t = torch.tensor(sorted(holdout), device=device, dtype=torch.long)
    loader = DataLoader(
        TensorDataset(
            torch.tensor(c, dtype=torch.long),
            torch.tensor(p, dtype=torch.long),
            torch.tensor(gold_ids, dtype=torch.long),
        ),
        batch_size=64,
        shuffle=True,
    )
    model.train()
    for _ in range(epochs):
        for ca, pa, y in loader:
            ca, pa, y = ca.to(device), pa.to(device), y.to(device)
            inp_c, inp_p = ca[:, :-1], pa[:, :-1]
            tgt = y[:, 1:]
            yc, yp = tgt // n_slots, tgt % n_slots
            lc, lp = model(inp_c, inp_p)
            flat_tgt = tgt.reshape(-1)
            allowed = ~torch.isin(flat_tgt, hold_t)
            if int(allowed.sum().item()) == 0:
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


@torch.no_grad()
def eval_lm(
    model: DiscreteFactorLM,
    c: np.ndarray,
    p: np.ndarray,
    gold_ids: np.ndarray,
    world_ids: np.ndarray,
    holdout_world: set[int],
    codebook: IdeaPositionCodebook,
    tok_table: np.ndarray,
    n_slots: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    ca = torch.tensor(c, dtype=torch.long, device=device)
    pa = torch.tensor(p, dtype=torch.long, device=device)
    lc, lp = model(ca[:, :-1], pa[:, :-1])
    pc = lc.argmax(-1).cpu().numpy()
    pp = lp.argmax(-1).cpu().numpy()
    world_gold = world_ids[:, 1:]
    e_hat = codebook.mu[pc.reshape(-1)] + codebook.sigma[pp.reshape(-1)]
    world_pred = _nn_ids(e_hat, tok_table).reshape(pc.shape)

    # Holdout mask / rotate in WORLD id space (audit: codebook slot ids are arbitrary).
    hold_m = np.isin(world_gold, list(holdout_world))
    seen_m = ~hold_m

    def wacc(mask: np.ndarray) -> float:
        if int(mask.sum()) == 0:
            return float("nan")
        return float((world_pred[mask] == world_gold[mask]).mean())

    prev_w = world_ids[:, :-1]
    rotate_w = (prev_w // n_slots) * n_slots + ((prev_w % n_slots + 1) % n_slots)
    rot_hold = (
        float((rotate_w[hold_m] == world_gold[hold_m]).mean()) if hold_m.any() else float("nan")
    )
    world_hold_acc = wacc(hold_m)

    chance = 1.0 / (codebook.n_ideas * n_slots)
    return {
        "holdout_acc": world_hold_acc,
        "seen_acc": wacc(seen_m),
        "holdout_n": float(hold_m.sum()),
        "seen_n": float(seen_m.sum()),
        "chance": chance,
        "holdout_minus_chance": world_hold_acc - chance,
        "rotate_holdout_acc": rot_hold,
        "holdout_minus_rotate": world_hold_acc - rot_hold
        if rot_hold == rot_hold
        else float("nan"),
        "holdout_world_nn_acc": world_hold_acc,
    }


def spawn_test(codebook: IdeaPositionCodebook, dim: int, n_slots: int, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    assert codebook.mu is not None and codebook.sigma is not None
    new_mu = rng.normal(0, 1, size=(dim,)).astype(np.float32)
    new_mu = new_mu / (np.linalg.norm(new_mu) + 1e-8)
    # extend
    old_c = codebook.n_ideas
    codebook.mu = np.concatenate([codebook.mu, new_mu[None, :]], axis=0)
    codebook.n_ideas = old_c + 1
    # synthetic points on new cabinet
    pts = np.stack([new_mu + codebook.sigma[s] for s in range(n_slots)]).astype(np.float32)
    pts = pts + 0.05 * rng.normal(0, 1, size=pts.shape).astype(np.float32)
    enc = codebook.encode(pts)
    # after spawn, joint encode should land on new cluster id old_c
    idea_hit = float((enc.cluster == old_c).mean())
    # slot recovery relative to true s via hungarian-free: compose recon
    recon = codebook.compose(enc.cluster, enc.slot)
    cos = float(
        (
            (pts * recon).sum(1)
            / (np.linalg.norm(pts, axis=1) * np.linalg.norm(recon, axis=1) + 1e-8)
        ).mean()
    )
    return {"spawn_idea_hit": idea_hit, "spawn_recon_cosine": cos}


def run_one(
    scale_name: str,
    world: str,
    seed: int,
    device: torch.device,
    holdout_frac: float,
    fit_mode: str,
) -> dict[str, Any]:
    scale = SCALES[scale_name]
    w = make_world(world, scale, seed)
    n_ideas, n_slots = w["n_ideas"], w["n_slots"]
    holdout = choose_holdout(n_ideas, n_slots, holdout_frac, seed)

    proto = w["prototypes"]
    if fit_mode == "train_only":
        keep = [i for i in range(len(proto)) if i not in holdout]
        fit_x = proto[keep]
    else:
        fit_x = proto  # geometry_all

    codebook = IdeaPositionCodebook(n_ideas, n_slots).fit(fit_x, seed=seed, peel="auto")
    tok_table = proto.astype(np.float32)

    world_ids, seq_feats = make_sequences(w, n_seq=640, seq_len=24, seed=seed + 11)
    # Map to codebook-native ids via encoding clean prototypes (full catalog)
    # For train_only fit, held-out protos may still be encoded by compose geometry
    clean = codebook.encode(proto)
    world_to_cb = clean.cluster * n_slots + clean.slot
    # Remap holdout set into codebook ids
    holdout_cb = {int(world_to_cb[i]) for i in holdout}

    flat = seq_feats.reshape(-1, seq_feats.shape[-1])
    enc = codebook.encode(flat)
    c_seq = enc.cluster.reshape(world_ids.shape)
    p_seq = enc.slot.reshape(world_ids.shape)
    gold_cb = world_to_cb[world_ids]

    n = len(gold_cb)
    n_train = int(0.8 * n)
    epochs = 48
    model = train_lm_masked(
        c_seq[:n_train],
        p_seq[:n_train],
        gold_cb[:n_train],
        holdout_cb,
        n_ideas,
        n_slots,
        epochs=epochs,
        seed=seed,
        device=device,
    )
    metrics = eval_lm(
        model,
        c_seq[n_train:],
        p_seq[n_train:],
        gold_cb[n_train:],
        world_ids[n_train:],
        holdout,  # world-space holdout set
        codebook,
        tok_table,
        n_slots,
        device,
    )

    # spawn on a fresh codebook copy
    cb2 = IdeaPositionCodebook(n_ideas, n_slots).fit(proto, seed=seed, peel="auto")
    spawn = spawn_test(cb2, proto.shape[1], n_slots, seed + 3)

    return {
        "scale": scale_name,
        "world": world,
        "seed": seed,
        "fit_mode": fit_mode,
        "n_holdout": len(holdout),
        "n_holdout_cb": len(holdout_cb),
        **metrics,
        **spawn,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", nargs="+", default=["S", "M"])
    ap.add_argument("--worlds", nargs="+", default=WORLDS)
    ap.add_argument("--fit-modes", nargs="+", default=["geometry_all", "train_only"])
    ap.add_argument("--holdout-frac", type=float, default=0.25)
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument(
        "--out",
        default=str(
            Path(__file__).resolve().parents[1]
            / "public"
            / "data"
            / "experiment_stack_neverseen.json"
        ),
    )
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = list(range(args.n_seeds))
    print(
        f"STACK NEVER-SEEN device={device} scales={args.scales} worlds={args.worlds} "
        f"fit={args.fit_modes} holdout={args.holdout_frac}"
    )
    t0 = time.time()
    runs: list[dict[str, Any]] = []
    for sn in args.scales:
        for world in args.worlds:
            for fit_mode in args.fit_modes:
                for seed in seeds:
                    r = run_one(sn, world, seed, device, args.holdout_frac, fit_mode)
                    print(
                        f"→ {sn}/{world}/{fit_mode}/s{seed}  "
                        f"hold={r['holdout_acc']:.3f} seen={r['seen_acc']:.3f} "
                        f"Δch={r['holdout_minus_chance']:.3f} "
                        f"Δrot={r['holdout_minus_rotate']:.3f} "
                        f"spawn_idea={r['spawn_idea_hit']:.3f} "
                        f"spawn_cos={r['spawn_recon_cosine']:.3f}",
                        flush=True,
                    )
                    runs.append(r)

    by: dict[str, list] = {}
    for r in runs:
        key = f"{r['scale']}/{r['world']}/{r['fit_mode']}"
        by.setdefault(key, []).append(r)
    metrics = [
        "holdout_acc",
        "seen_acc",
        "holdout_minus_chance",
        "rotate_holdout_acc",
        "holdout_minus_rotate",
        "holdout_world_nn_acc",
        "spawn_idea_hit",
        "spawn_recon_cosine",
    ]
    summary = {
        k: {m: mean_ci_95([float(x[m]) for x in rs]) for m in metrics}
        for k, rs in sorted(by.items())
    }

    claims = []
    # seen still works
    seen_ok = [k for k, e in summary.items() if e["seen_acc"]["ci95_low"] > 0.6]
    claims.append(
        {
            "claim": "seen next-token CI_low>0.6",
            "supported": bool(seen_ok),
            "supported_by": seen_ok,
        }
    )
    # holdout beats chance
    beat_ch = [
        k
        for k, e in summary.items()
        if e["holdout_minus_chance"]["ci95_low"] > 0.1
    ]
    claims.append(
        {
            "claim": "holdout beats chance (Δ CI_low>0.1)",
            "supported": bool(beat_ch),
            "supported_by": beat_ch,
        }
    )
    # holdout beats rotate (the hard bar from audit)
    beat_rot = [
        k
        for k, e in summary.items()
        if e["holdout_minus_rotate"]["ci95_low"] > 0.05
    ]
    claims.append(
        {
            "claim": "holdout beats rotate rule (Δ CI_low>0.05)",
            "supported": bool(beat_rot),
            "supported_by": beat_rot,
        }
    )
    spawn_ok = [
        k
        for k, e in summary.items()
        if e["spawn_recon_cosine"]["ci95_low"] > 0.85
    ]
    claims.append(
        {
            "claim": "spawn recon cosine CI_low>0.85",
            "supported": bool(spawn_ok),
            "supported_by": spawn_ok,
        }
    )
    spawn_idea = [
        k for k, e in summary.items() if e["spawn_idea_hit"]["mean"] > 0.7
    ]
    claims.append(
        {
            "claim": "spawn new Idea hit mean>0.7 somewhere",
            "supported": bool(spawn_idea),
            "supported_by": spawn_idea,
        }
    )

    n = sum(1 for c in claims if c["supported"])
    # Never claim full invention without beating rotate
    if n >= 4 and beat_rot:
        overall = "STACK_NEVER_SEEN_PASS"
    elif n >= 3:
        overall = "STACK_NEVER_SEEN_MIXED"
    else:
        overall = "STACK_NEVER_SEEN_FAIL"
    verd = {
        "overall": overall,
        "n_supported": n,
        "n_claims": len(claims),
        "claims": claims,
        "beats_rotate": bool(beat_rot),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Never-seen + spawn on Steps 1–5 stack",
                "stack": "codebook → (c,p) LM → e=μ+σ → NN tok_emb",
                "protocol": (
                    "Hold out 25% of (c,s) from LM targets only; "
                    "fit_mode geometry_all vs train_only prototypes; "
                    "spawn new μ reuse σ."
                ),
                "config": {
                    "scales": args.scales,
                    "worlds": args.worlds,
                    "fit_modes": args.fit_modes,
                    "holdout_frac": args.holdout_frac,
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
    print("\n=== holdout / seen / spawn means ===")
    for k, e in summary.items():
        print(
            f"{k:40s} hold={e['holdout_acc']['mean']:.3f} "
            f"seen={e['seen_acc']['mean']:.3f} "
            f"Δrot={e['holdout_minus_rotate']['mean']:+.3f} "
            f"spawn_cos={e['spawn_recon_cosine']['mean']:.3f} "
            f"spawn_idea={e['spawn_idea_hit']['mean']:.3f}"
        )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
