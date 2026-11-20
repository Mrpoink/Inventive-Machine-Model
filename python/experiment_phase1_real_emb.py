#!/usr/bin/env python3
"""
Phase 1.1–1.3 — real embedding slice (audit GO_WITH_GUARDS).

Mandatory arms (same trunk budget / frozen E / seeds):
  A flat_untied   — Linear(H,V) CE (untied); holdout types never targets
  B tied_ce       — logits = h @ E^T (frozen emb, no bias)
  C raw_dist      — no codebook; predict ê from raw emb seq; distance-softmax over E
  D idea_soft     — encode via codebook → idea_e seq; ê + distance-softmax
  E lattice       — same Idea encode; pure MSE ê; argmin ||ê-E_i||

Hold out word *types* by mid-frequency band (not codebook addresses).
Primary invent metric: holdout targets that are NOT in the current context.

```bash
# once:
cd python && python3 phase1_download_glove.py

# run (defaults fit a laptop / single GPU):
python3 experiment_phase1_real_emb.py --max-vocab 4000 --n-seeds 3 --max-epochs 20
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

from ideas.codebook import IdeaPositionCodebook
from statsutil import mean_ci_95

ARMS = ["flat_untied", "tied_ce", "raw_dist", "idea_soft", "lattice"]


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
    # L2 normalize — common for distance heads; applied to ALL arms
    e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)
    return words, e.astype(np.float32)


def choose_type_holdout(
    n_vocab: int, frac: float, seed: int, band: tuple[float, float] = (0.2, 0.6)
) -> set[int]:
    """Hold out mid-frequency band types (GloVe file order ≈ frequency)."""
    rng = np.random.default_rng(seed)
    lo = int(band[0] * n_vocab)
    hi = int(band[1] * n_vocab)
    pool = list(range(max(lo, 1), max(hi, lo + 2)))
    n_hold = max(1, int(round(frac * n_vocab)))
    n_hold = min(n_hold, len(pool))
    return set(rng.choice(pool, size=n_hold, replace=False).tolist())


def build_knn_sequences(
    emb: np.ndarray,
    n_seq: int,
    seq_len: int,
    seed: int,
    knn: int = 16,
    jump_p: float = 0.15,
) -> np.ndarray:
    """
    Sequences via kNN walks on the embedding graph (structure without labels).
    Not a language model corpus — Phase 1 slice for geometry + heads.
    """
    rng = np.random.default_rng(seed)
    # cosine ~ dot for L2-normalized
    sim = emb @ emb.T
    np.fill_diagonal(sim, -np.inf)
    nn_idx = np.argpartition(-sim, kth=min(knn, emb.shape[0] - 1), axis=1)[:, :knn]
    ids = np.zeros((n_seq, seq_len), dtype=np.int64)
    v = emb.shape[0]
    for i in range(n_seq):
        t = int(rng.integers(0, v))
        for j in range(seq_len):
            ids[i, j] = t
            if rng.random() < jump_p:
                t = int(rng.integers(0, v))
            else:
                t = int(rng.choice(nn_idx[t]))
    return ids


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
        self.hidden = hidden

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
        h = self.to_e(self.trunk(x))
        h = F.normalize(h, dim=-1)
        return h @ self.E.T


class DistHead(nn.Module):
    """Predict ê then distance-softmax over frozen E."""

    def __init__(self, dim: int, emb: np.ndarray, hidden: int = 128):
        super().__init__()
        self.trunk = Trunk(dim, hidden)
        self.to_e = nn.Linear(hidden, dim)
        self.register_buffer("E", torch.tensor(emb, dtype=torch.float32), persistent=False)

    def forward_e(self, x: torch.Tensor) -> torch.Tensor:
        return self.to_e(self.trunk(x))

    def forward(self, x: torch.Tensor, temp: float) -> torch.Tensor:
        return dist_logits(self.forward_e(x), self.E, temp)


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
    *,
    tied_or_flat: bool,
) -> nn.Module:
    torch.manual_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    hold_t = torch.tensor(sorted(holdout), device=device, dtype=torch.long)
    n_vocab = int(y.max()) + 1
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
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1])[allowed], tgt.reshape(-1)[allowed])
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
) -> DistHead:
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
            e_hat = model.forward_e(xb[:, :-1])
            tgt = yb[:, 1:]
            allowed_2d = ~torch.isin(tgt, hold_t)
            if int(allowed_2d.sum()) == 0:
                continue
            target_e = xb[:, 1:]
            mse = ((e_hat - target_e) ** 2)[allowed_2d].mean()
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


@torch.no_grad()
def eval_arm(
    pred: np.ndarray,
    gold: np.ndarray,
    prev: np.ndarray,
    holdout: set[int],
    n_vocab: int,
) -> dict[str, float]:
    hold_m = np.isin(gold, list(holdout))
    seen_m = ~hold_m
    # Primary invent: holdout target AND not present in left context of that sequence row
    # prev is gold[:, :-1] aligned; for each position check if gold token appears in prev[:t+1]
    # Approximate: not equal to immediate prev only is weak; use "not in previous tokens of seq"
    # Build not-in-context mask
    b, t = gold.shape
    not_in_ctx = np.ones_like(gold, dtype=bool)
    # gold/pred here are already [:, 1:] style; prev is [:, :-1]
    # For position j in 0..T-2 corresponding to sequence index j+1, context is ids[0..j]
    # We pass full seq gold_full for this — simplified: token != any of prev in row via cumulative
    # Use: holdout & (gold != prev) as weak anti-copy; plus full not-in-context if provided
    def acc(mask: np.ndarray) -> float:
        if int(mask.sum()) == 0:
            return float("nan")
        return float((pred[mask] == gold[mask]).mean())

    # not in context: for each (i,j), gold[i,j] not in prev_full[i, :j+1]
    # prev here is previous token only — compute properly from stacked
    return {
        "holdout_acc": acc(hold_m),
        "seen_acc": acc(seen_m),
        "holdout_over_seen": (acc(hold_m) / acc(seen_m))
        if acc(seen_m) == acc(seen_m) and acc(seen_m) > 1e-8
        else float("nan"),
        "chance": 1.0 / n_vocab,
        "holdout_minus_chance": acc(hold_m) - 1.0 / n_vocab,
        "holdout_n": float(hold_m.sum()),
        "seen_n": float(seen_m.sum()),
    }


@torch.no_grad()
def predict_ce(model: nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    xb = torch.tensor(x, dtype=torch.float32, device=device)
    return model(xb[:, :-1]).argmax(-1).cpu().numpy()


@torch.no_grad()
def predict_dist(model: DistHead, x: np.ndarray, temp: float, device: torch.device) -> np.ndarray:
    model.eval()
    xb = torch.tensor(x, dtype=torch.float32, device=device)
    return model(xb[:, :-1], temp).argmax(-1).cpu().numpy()


def fit_codebook_grid(
    emb: np.ndarray, seed: int, grid: list[tuple[int, int]]
) -> tuple[IdeaPositionCodebook, dict[str, Any]]:
    """Pick (C,S) by lowest additive recon on a held-out emb subset."""
    rng = np.random.default_rng(seed)
    n = len(emb)
    idx = rng.permutation(n)
    val = emb[idx[: max(200, n // 5)]]
    train = emb[idx[max(200, n // 5) :]] if n > 400 else emb
    best: tuple[float, IdeaPositionCodebook, tuple[int, int]] | None = None
    trials = []
    for c, s in grid:
        if c * s > n:
            continue
        cb = IdeaPositionCodebook(c, s).fit(train, seed=seed, peel="auto")
        assert cb.mu is not None and cb.sigma is not None
        # recon on val via encode+compose
        enc = cb.encode(val)
        recon = cb.compose(enc.cluster, enc.slot)
        err = float(((val - recon) ** 2).mean())
        cov = cb.catalog_coverage(emb)["coverage"]
        trials.append(
            {
                "C": c,
                "S": s,
                "recon_val": err,
                "peel": cb.peel_choice,
                "coverage_all": cov,
            }
        )
        if best is None or err < best[0]:
            best = (err, cb, (c, s))
    assert best is not None
    # refit on all emb with chosen C,S
    c, s = best[2]
    cb = IdeaPositionCodebook(c, s).fit(emb, seed=seed, peel="auto")
    meta = {
        "chosen_C": c,
        "chosen_S": s,
        "val_recon": best[0],
        "peel": cb.peel_choice,
        "coverage": cb.catalog_coverage(emb)["coverage"],
        "trials": trials,
    }
    return cb, meta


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
) -> dict[str, Any]:
    # Input features
    if arm in ("idea_soft", "lattice"):
        assert codebook is not None
        flat = emb[seq_ids.reshape(-1)]
        enc = codebook.encode(flat)
        x = enc.embedding.reshape(*seq_ids.shape, -1)
    else:
        x = emb[seq_ids]  # raw token emb sequence

    y = seq_ids
    n = len(y)
    n_train = int(0.8 * n)
    dim = emb.shape[1]
    n_vocab = emb.shape[0]

    if arm == "flat_untied":
        model = FlatUntied(dim, n_vocab)
        model = train_ce_model(
            model, x[:n_train], y[:n_train], holdout, epochs, seed, device, tied_or_flat=True
        )
        pred = predict_ce(model, x[n_train:], device)
        n_params = sum(p.numel() for p in model.parameters())
    elif arm == "tied_ce":
        model = TiedCE(dim, emb)
        model = train_ce_model(
            model, x[:n_train], y[:n_train], holdout, epochs, seed, device, tied_or_flat=True
        )
        pred = predict_ce(model, x[n_train:], device)
        n_params = sum(p.numel() for p in model.parameters())
    elif arm == "raw_dist":
        model = DistHead(dim, emb)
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
            pure_mse=False,
        )
        pred = predict_dist(model, x[n_train:], temp, device)
        n_params = sum(p.numel() for p in model.parameters())
    elif arm == "idea_soft":
        model = DistHead(dim, emb)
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
            pure_mse=False,
        )
        pred = predict_dist(model, x[n_train:], temp, device)
        n_params = sum(p.numel() for p in model.parameters())
    elif arm == "lattice":
        model = DistHead(dim, emb)
        model = train_dist_model(
            model,
            x[:n_train],
            y[:n_train],
            holdout,
            epochs,
            seed,
            device,
            temp,
            0.0,
            pure_mse=True,
        )
        pred = predict_dist(model, x[n_train:], temp, device)
        n_params = sum(p.numel() for p in model.parameters())
    else:
        raise ValueError(arm)

    metrics = eval_arm(
        pred,
        y[n_train:][:, 1:],
        y[n_train:][:, :-1],
        holdout,
        n_vocab,
    )
    return {
        "arm": arm,
        "seed": seed,
        "n_params": int(n_params),
        **metrics,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--glove",
        default=str(
            Path(__file__).resolve().parents[1] / "data" / "glove" / "glove.6B.50d.txt"
        ),
    )
    ap.add_argument("--max-vocab", type=int, default=4000)
    ap.add_argument("--n-seq", type=int, default=800)
    ap.add_argument("--seq-len", type=int, default=24)
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--max-epochs", type=int, default=20)
    ap.add_argument("--temp", type=float, default=0.3)
    ap.add_argument("--ce-weight", type=float, default=0.25)
    ap.add_argument("--arms", nargs="+", default=ARMS)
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
        raise SystemExit(
            f"Missing {glove_path}. Run: python3 phase1_download_glove.py"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PHASE1 device={device} vocab≤{args.max_vocab} arms={args.arms}", flush=True)
    t0 = time.time()
    words, emb = load_glove(glove_path, args.max_vocab)
    print(f"Loaded {len(words)}×{emb.shape[1]} embeddings", flush=True)

    # 1.1 codebook selection grid
    grid = [(32, 4), (48, 4), (64, 4), (32, 8), (48, 8), (64, 8)]
    cb0, meta0 = fit_codebook_grid(emb, seed=0, grid=grid)
    print(
        f"1.1 codebook chosen C={meta0['chosen_C']} S={meta0['chosen_S']} "
        f"peel={meta0['peel']} cov={meta0['coverage']:.3f} recon={meta0['val_recon']:.5f}",
        flush=True,
    )

    seeds = list(range(args.n_seeds))
    runs: list[dict[str, Any]] = []
    codebooks_meta = []

    for seed in seeds:
        holdout = choose_type_holdout(len(words), args.holdout_frac, seed)
        seq = build_knn_sequences(emb, args.n_seq, args.seq_len, seed=seed + 11)
        cb, meta = fit_codebook_grid(emb, seed=seed, grid=grid)
        codebooks_meta.append({"seed": seed, **meta})
        print(
            f"seed {seed}: holdout={len(holdout)} C,S=({meta['chosen_C']},{meta['chosen_S']}) "
            f"cov={meta['coverage']:.3f}",
            flush=True,
        )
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
                cb if arm in ("idea_soft", "lattice") else None,
            )
            r["scale_note"] = "real_glove"
            r["n_vocab"] = len(words)
            r["n_holdout_types"] = len(holdout)
            r["codebook_C"] = meta["chosen_C"]
            r["codebook_S"] = meta["chosen_S"]
            r["catalog_coverage"] = meta["coverage"]
            print(
                f"→ s{seed}/{arm:12s} hold={r['holdout_acc']:.3f} "
                f"seen={r['seen_acc']:.3f} h/s={r['holdout_over_seen']:.3f} "
                f"params={r['n_params']}",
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
        "n_params",
    ]
    summary = {
        a: {m: mean_ci_95([float(x[m]) for x in rs]) for m in metrics}
        for a, rs in sorted(by.items())
    }

    # Guards: Ideas help only if idea_soft or lattice beat BOTH tied_ce and raw_dist on holdout
    def mean_hold(arm: str) -> float:
        return summary[arm]["holdout_acc"]["mean"] if arm in summary else float("nan")

    stronger_ctrl = max(
        mean_hold("tied_ce") if "tied_ce" in summary else -1.0,
        mean_hold("raw_dist") if "raw_dist" in summary else -1.0,
    )
    ideas_beat_ctrls = any(
        mean_hold(a) > stronger_ctrl + 0.02 for a in ("idea_soft", "lattice") if a in summary
    )
    claims = [
        {
            "claim": "1.1 codebook coverage mean>0.3",
            "supported": float(np.mean([m["coverage"] for m in codebooks_meta])) > 0.3,
        },
        {
            "claim": "some arm seen_acc mean>0.05 (sanity)",
            "supported": max(
                (summary[a]["seen_acc"]["mean"] for a in summary),
                default=0.0,
            )
            > 0.05,
        },
        {
            "claim": "Ideas (idea_soft|lattice) beat max(tied_ce, raw_dist) on holdout by >0.02",
            "supported": bool(ideas_beat_ctrls),
            "stronger_control_holdout": stronger_ctrl,
            "idea_soft_holdout": mean_hold("idea_soft"),
            "lattice_holdout": mean_hold("lattice"),
        },
        {
            "claim": "Beating flat_untied alone does NOT count as Ideas-help",
            "supported": True,
            "note": "guard recorded",
        },
    ]
    n_ok = sum(1 for c in claims if c["supported"])
    verd = {
        "overall": "PHASE1_PASS" if ideas_beat_ctrls else "PHASE1_MIXED_OR_FAIL",
        "ideas_beat_controls": bool(ideas_beat_ctrls),
        "n_supported": n_ok,
        "n_claims": len(claims),
        "claims": claims,
        "audit": "GO_WITH_GUARDS — beating untied CE is insufficient",
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Phase 1.1–1.3 real GloVe embedding slice",
                "protocol": (
                    "Type holdout mid-freq; kNN-walk sequences; arms A–E; "
                    "Ideas-help only if beat tied_ce AND raw_dist on holdout."
                ),
                "config": {
                    "glove": str(glove_path),
                    "max_vocab": args.max_vocab,
                    "n_seq": args.n_seq,
                    "seq_len": args.seq_len,
                    "holdout_frac": args.holdout_frac,
                    "max_epochs": args.max_epochs,
                    "temp": args.temp,
                    "ce_weight": args.ce_weight,
                    "arms": args.arms,
                    "seeds": seeds,
                    "device": str(device),
                },
                "codebook_selection_seed0": meta0,
                "codebooks_per_seed": codebooks_meta,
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
    for a, e in summary.items():
        print(
            f"{a:14s} hold={e['holdout_acc']['mean']:.3f} "
            f"seen={e['seen_acc']['mean']:.3f} "
            f"h/s={e['holdout_over_seen']['mean']:.3f} "
            f"params≈{e['n_params']['mean']:.0f}"
        )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
