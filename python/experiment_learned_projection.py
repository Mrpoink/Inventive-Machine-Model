#!/usr/bin/env python3
"""
Gen-1 learned projection g: Idea compose → token-emb space (REAL GloVe + peel).

Not Friday's random synthetic pairs — uses actual lattice compose and GloVe.
Metrics: recover (address / token-in-cloud) + Wiki s0 seen/unseen.
See AUTO_RESEARCH_PROJECTION.md.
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
from experiment_phase1_real_emb import choose_type_holdout, load_glove
from experiment_phase2_text import build_vocab_glove, read_wikitext, tokens_to_windows
from ideas.pca_maps import build_mapper


class OrthoLinear(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.linear = nn.Linear(d, d, bias=True)
        nn.init.orthogonal_(self.linear.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def train_g(
    compose: np.ndarray,
    targets: np.ndarray,
    holdout: set[int],
    device: torch.device,
    epochs: int,
    seed: int,
) -> OrthoLinear:
    torch.manual_seed(seed)
    d = compose.shape[1]
    model = OrthoLinear(d).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    allowed = np.array([i for i in range(len(compose)) if i not in holdout])
    x = torch.tensor(compose[allowed], dtype=torch.float32)
    y = torch.tensor(targets[allowed], dtype=torch.float32)
    loader = DataLoader(TensorDataset(x, y), batch_size=256, shuffle=True)
    model.train()
    for _ in range(epochs):
        for a, b in loader:
            a, b = a.to(device), b.to(device)
            loss = F.mse_loss(model(a), b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def project_all(model: OrthoLinear, compose: np.ndarray, device: torch.device) -> np.ndarray:
    out = []
    t = torch.tensor(compose, dtype=torch.float32, device=device)
    for i in range(0, len(t), 2048):
        out.append(model(t[i : i + 2048]).cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)


def metrics_recover_s0(
    mapped: np.ndarray,
    emb: np.ndarray,
    addr: np.ndarray,
    catalog_comp: np.ndarray,
    wiki_eval: np.ndarray,
    holdout: set[int],
) -> dict[str, float]:
    # Token recover: NN of mapped compose into emb table
    pred_tok = l2_nn_ids(mapped, emb)
    correct = pred_tok == np.arange(len(emb))
    hold_l = list(holdout)
    seen = np.array([i for i in range(len(emb)) if i not in holdout])
    un = np.array(hold_l)
    rec_seen = float(correct[seen].mean()) if len(seen) else float("nan")
    rec_un = float(correct[un].mean()) if len(un) else float("nan")

    # Address recover: map compose → emb space, then? use NN among mapped catalog
    # Simpler: NN of mapped[i] among mapped unique by address — skip
    # Idea: recover gold token's address by NN of mapped to emb then encode — skip
    # Use: nearest emb row's address matches gold address
    pred_addr = addr[pred_tok]
    addr_hit = pred_addr == addr
    addr_seen = float(addr_hit[seen].mean()) if len(seen) else float("nan")
    addr_un = float(addr_hit[un].mean()) if len(un) else float("nan")

    # S0: state = mapped[token]; decode NN into emb
    st = mapped[wiki_eval]
    q = st[:, :-1].reshape(-1, st.shape[-1])
    gold = wiki_eval[:, 1:].reshape(-1)
    cur = wiki_eval[:, :-1].reshape(-1)
    pred = l2_nn_ids(q, emb, exclude_ids=cur)
    hold_m = np.isin(gold, hold_l)
    seen_m = ~hold_m
    s0_seen = float((pred[seen_m] == gold[seen_m]).mean()) if seen_m.any() else float("nan")
    s0_un = float((pred[hold_m] == gold[hold_m]).mean()) if hold_m.any() else float("nan")
    s0_all = float((pred == gold).mean())
    return {
        "recover_token_seen": rec_seen,
        "recover_token_unseen": rec_un,
        "recover_addr_seen": addr_seen,
        "recover_addr_unseen": addr_un,
        "s0_seen": s0_seen,
        "s0_unseen": s0_un,
        "s0_all": s0_all,
    }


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
        default=str(root / "public" / "data" / "experiment_learned_projection.json"),
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"LEARNED PROJECTION gen1 device={device}", flush=True)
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

    runs = []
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

        # baselines: identity
        base = metrics_recover_s0(compose, emb, addr, catalog, ev, holdout)
        base.update({"seed": seed, "method": "identity_compose"})
        print(
            f"seed {seed} identity s0_seen={base['s0_seen']:.4f} "
            f"rec_tok_seen={base['recover_token_seen']:.3f}",
            flush=True,
        )
        runs.append(base)

        model = train_g(compose, emb, holdout, device, args.max_epochs, seed)
        mapped = project_all(model, compose, device)
        row = metrics_recover_s0(mapped, emb, addr, catalog, ev, holdout)
        row.update({"seed": seed, "method": "ortho_linear_mse"})
        print(
            f"seed {seed} ortho_linear s0_seen={row['s0_seen']:.4f} "
            f"rec_tok_seen={row['recover_token_seen']:.3f} "
            f"s0_un={row['s0_unseen']:.4f}",
            flush=True,
        )
        runs.append(row)

    # aggregate
    def mean_for(method: str, key: str) -> float:
        xs = [float(r[key]) for r in runs if r["method"] == method and r.get(key) == r.get(key)]
        return float(np.mean(xs)) if xs else float("nan")

    verd = {
        "generation": 1,
        "overall": "PROJ_GEN1_DONE",
        "identity_s0_seen": mean_for("identity_compose", "s0_seen"),
        "learned_s0_seen": mean_for("ortho_linear_mse", "s0_seen"),
        "learned_s0_unseen": mean_for("ortho_linear_mse", "s0_unseen"),
        "learned_recover_token_seen": mean_for("ortho_linear_mse", "recover_token_seen"),
        "s0_improved": bool(
            mean_for("ortho_linear_mse", "s0_seen")
            > mean_for("identity_compose", "s0_seen") + 0.005
        ),
        "next_hypothesis": (
            "residual MLP + InfoNCE contrastive compose↔emb; "
            "keep holdout-masked train; track s0_seen and s0_unseen"
        ),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Learned projection gen1 (ortho linear, real GloVe+peel)",
                "config": vars(args) | {"device": str(device)},
                "verdict": verd,
                "runs": runs,
                "elapsed_seconds": time.time() - t0,
            },
            indent=2,
            default=str,
        )
    )
    print("\n=== VERDICT gen1 ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
