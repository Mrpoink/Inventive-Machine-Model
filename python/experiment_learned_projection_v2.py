#!/usr/bin/env python3
"""
Gen-2 learned projection (applies gen1 lessons).

Gen1 finding: ortho-linear MSE compose→emb DESTROYS recover (~0.04 vs ~0.45
identity) and does not lift s0. So identity geometry of compose matters.

Gen2 hypothesis:
  g(x) = x + α * MLP(x)   # residual — default ≈ identity
  train with InfoNCE(g(compose_i), emb_i) + tiny MSE residual
  holdout tokens masked from contrastive positives

Metrics: recover + s0 seen/unseen (both).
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

from experiment_dynamics_ablation import l2_nn_ids, split_windows
from experiment_learned_projection import metrics_recover_s0
from experiment_phase1_real_emb import choose_type_holdout, load_glove
from experiment_phase2_text import build_vocab_glove, read_wikitext, tokens_to_windows
from ideas.pca_maps import build_mapper


class ResidualMap(nn.Module):
    def __init__(self, d: int, hidden: int = 128, alpha_init: float = 0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Linear(hidden, d),
        )
        self.alpha = nn.Parameter(torch.tensor(alpha_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.alpha * self.mlp(x)


def train_residual_infonce(
    compose: np.ndarray,
    emb: np.ndarray,
    holdout: set[int],
    device: torch.device,
    epochs: int,
    seed: int,
    temp: float = 0.07,
) -> ResidualMap:
    torch.manual_seed(seed)
    d = compose.shape[1]
    model = ResidualMap(d).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    allowed = np.array([i for i in range(len(compose)) if i not in holdout], dtype=np.int64)
    xc = torch.tensor(compose[allowed], dtype=torch.float32)
    ye = torch.tensor(emb[allowed], dtype=torch.float32)
    loader = DataLoader(
        TensorDataset(xc, ye, torch.arange(len(allowed))),
        batch_size=min(256, len(allowed)),
        shuffle=True,
    )
    # full emb bank for negatives
    emb_t = torch.tensor(emb, dtype=torch.float32, device=device)
    emb_t = F.normalize(emb_t, dim=-1)

    model.train()
    for _ in range(epochs):
        for a, b, _idx in loader:
            a = a.to(device)
            b = b.to(device)
            z = F.normalize(model(a), dim=-1)
            # InfoNCE against full vocab bank; positive = matching token row in allowed set
            # map batch to global ids via... we have emb rows b equal emb[allowed[i]]
            # Find positive index: nearest in emb_t to b (should be exact)
            with torch.no_grad():
                pos = (b @ emb_t.T).argmax(dim=-1)
            logits = z @ emb_t.T / temp
            loss_c = F.cross_entropy(logits, pos)
            loss_m = F.mse_loss(model(a), b) * 0.05  # tiny — gen1 said big MSE hurts
            # prefer small alpha early
            loss_a = 1e-3 * (model.alpha ** 2)
            loss = loss_c + loss_m + loss_a
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def project_all(model: ResidualMap, compose: np.ndarray, device: torch.device) -> np.ndarray:
    out = []
    t = torch.tensor(compose, dtype=torch.float32, device=device)
    for i in range(0, len(t), 2048):
        out.append(model(t[i : i + 2048]).cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--glove", default=str(root / "data" / "glove" / "glove.6B.50d.txt"))
    ap.add_argument("--wikitext-dir", default=str(root / "data" / "wikitext-2-raw"))
    ap.add_argument("--max-vocab", type=int, default=1000)
    ap.add_argument("--glove-max", type=int, default=40000)
    ap.add_argument("--min-freq", type=int, default=5)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--max-windows", type=int, default=2000)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--fixed-cs", default="256,16")
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_learned_projection_v2.json"),
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"LEARNED PROJECTION gen2 residual+InfoNCE device={device}", flush=True)
    t0 = time.time()
    ni, ns = map(int, args.fixed_cs.split(","))

    g_words, g_emb = load_glove(Path(args.glove), args.glove_max)
    wt = Path(args.wikitext_dir)
    train_toks = read_wikitext(wt / "wiki.train.raw")
    valid_toks = (
        read_wikitext(wt / "wiki.valid.raw") if (wt / "wiki.valid.raw").exists() else []
    )
    words, emb, stoi = build_vocab_glove(
        train_toks, g_words, g_emb, args.max_vocab, args.min_freq
    )

    # load gen1 for comparison note
    gen1_path = root / "public" / "data" / "experiment_learned_projection.json"
    gen1 = json.loads(gen1_path.read_text()) if gen1_path.exists() else {}

    runs = []
    alphas = []
    for seed in range(args.n_seeds):
        holdout = choose_type_holdout(len(words), args.holdout_frac, seed)
        mapper = build_mapper("peel_kmeans", ni, ns)
        mapper.fit(emb, seed=seed)
        enc = mapper.encode(emb)
        compose = enc.embedding.astype(np.float32)
        addr = enc.cluster * mapper.n_slots + enc.slot
        catalog = mapper.composed_catalog()
        wiki, _ = tokens_to_windows(
            train_toks + valid_toks,
            stoi,
            args.seq_len,
            args.stride,
            args.max_windows,
            seed=seed + 21,
        )
        _, ev = split_windows(wiki, 0.7, seed + 3)

        id_row = metrics_recover_s0(compose, emb, addr, catalog, ev, holdout)
        id_row.update({"seed": seed, "method": "identity_compose"})
        runs.append(id_row)

        model = train_residual_infonce(
            compose, emb, holdout, device, args.max_epochs, seed
        )
        alpha = float(model.alpha.detach().cpu())
        alphas.append(alpha)
        mapped = project_all(model, compose, device)
        row = metrics_recover_s0(mapped, emb, addr, catalog, ev, holdout)
        row.update({"seed": seed, "method": "residual_infonce", "alpha": alpha})
        print(
            f"seed {seed} residual α={alpha:.3f} s0_seen={row['s0_seen']:.4f} "
            f"rec_tok={row['recover_token_seen']:.3f} s0_un={row['s0_unseen']:.4f}",
            flush=True,
        )
        runs.append(row)

    def mean_for(method: str, key: str) -> float:
        xs = [float(r[key]) for r in runs if r["method"] == method and r.get(key) == r.get(key)]
        return float(np.mean(xs)) if xs else float("nan")

    id_s0 = mean_for("identity_compose", "s0_seen")
    rs0 = mean_for("residual_infonce", "s0_seen")
    rrec = mean_for("residual_infonce", "recover_token_seen")
    id_rec = mean_for("identity_compose", "recover_token_seen")

    if rs0 > id_s0 + 0.01 and rrec >= id_rec - 0.05:
        overall = "PROJ_GEN2_WIN"
    elif rrec >= id_rec - 0.05 and abs(rs0 - id_s0) <= 0.01:
        overall = "PROJ_GEN2_PRESERVE_NO_S0"
    elif rrec < id_rec - 0.1:
        overall = "PROJ_GEN2_STILL_HURTS_RECOVER"
    else:
        overall = "PROJ_GEN2_MIXED"

    verd = {
        "generation": 2,
        "overall": overall,
        "applied_from_gen1": gen1.get("verdict", {}),
        "identity_s0_seen": id_s0,
        "identity_recover_token_seen": id_rec,
        "residual_s0_seen": rs0,
        "residual_s0_unseen": mean_for("residual_infonce", "s0_unseen"),
        "residual_recover_token_seen": rrec,
        "mean_alpha": float(np.mean(alphas)) if alphas else float("nan"),
        "next_hypothesis": (
            "Stop open-NN s0 via g(compose); instead joint attention decoder "
            "with residual g (Friday win) + explicit new-cabinet spawn probe for invent"
        ),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Learned projection gen2 (residual + InfoNCE)",
                "config": vars(args) | {"device": str(device)},
                "verdict": verd,
                "runs": runs,
                "elapsed_seconds": time.time() - t0,
            },
            indent=2,
            default=str,
        )
    )
    print("\n=== VERDICT gen2 ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
