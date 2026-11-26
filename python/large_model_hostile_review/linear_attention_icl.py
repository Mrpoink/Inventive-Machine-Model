#!/usr/bin/env python3
"""Trained single linear-attention layer on the published held-walk half_icl episodes.

pred(q) = Σ_i y_i · (x_iᵀ Γ q), with Γ ∈ R^{d×d} learned (von Oswald et al. 2023:
one linear self-attention layer = one preconditioned GD step from W=0). Γ=I is
the untrained Hebbian readout. Meta-trained on train-walk rows only, either on the
4 fixed train maps or on a fresh W = 0.75Q + 0.25I per episode; scored on the
exact published held-walk episodes (build_episodes(..., rng=seed+50)).
"""

from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn.functional as F

from paths import WORDS, out_path

from experiment_controlled_emb_loop13_icl_tokenizer import ortho_maps  # noqa: E402
from experiment_fair_tf_benchmark import build_episodes, score  # noqa: E402
from experiment_imm3_public_recheck import PUBLISHED  # noqa: E402
from experiment_open_english_walks_compare import build_open_english_tokenizer, make_dataset  # noqa: E402
from tf_icl_fair import sample_batch  # noqa: E402

BF = PUBLISHED["fair_tf"]["budget"]
K = 32
GD_STEPS = (1, 2, 4, 8, 16, 64, 256, 1024)


def lsa_predict(gamma: torch.Tensor, sx: torch.Tensor, sy: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    att = torch.einsum("bkd,de,be->bk", sx, gamma, q)
    return torch.einsum("bk,bkd->bd", att, sy)


def gd_steps_predict(sx: np.ndarray, sy: np.ndarray, qx: np.ndarray, T: int, eta: float) -> np.ndarray:
    """T steps of GD on Σ‖y_i − W x_i‖² from W=0: what a T-layer linear Transformer can implement."""
    W = np.zeros((sx.shape[0], sy.shape[2], sx.shape[2]))
    for _ in range(T):
        R = sy - np.einsum("bkd,bod->bko", sx, W)
        W = W + eta * np.einsum("bko,bkd->bod", R, sx)
    return np.einsum("bod,bd->bo", W, qx)


def train_gamma(x, pools, train_walks, maps, steps, seed, garg, d):
    torch.manual_seed(seed)
    gamma = torch.nn.Parameter(torch.eye(d))
    opt = torch.optim.Adam([gamma], lr=3e-3)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        seq, gold = sample_batch(x, pools, train_walks, maps, rng, 64, d, garg)
        seq_t = torch.tensor(seq)
        pred = lsa_predict(gamma, seq_t[:, 0 : 2 * K : 2], seq_t[:, 1 : 2 * K : 2], seq_t[:, -1])
        loss = (1 - (F.normalize(pred, dim=-1) * F.normalize(torch.tensor(gold), dim=-1)).sum(-1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return gamma.detach()


def run_seed(seed: int, steps: int) -> dict:
    tok, _ = build_open_english_tokenizer(WORDS, BF["n_vocab"], BF["n_cabinets"], BF["n_slots"], BF["d"], seed)
    maps = ortho_maps(BF["n_walks"], BF["d"], seed + 7)
    all_w = set(range(BF["n_walks"]))
    train_w = set(range(0, BF["n_walks"], 2))
    held_w = all_w - train_w
    x, y, wid, *_ = make_dataset(tok, maps, BF["n_train"] + BF["n_test"], seed + 2, walk_allow=all_w)
    perm = np.random.default_rng(seed + 3).permutation(len(x))
    tr = perm[: BF["n_train"]]
    tr_half = tr[np.isin(wid[tr], list(train_w))]
    sx, sy, qx, qy = build_episodes(x, y, wid, held_w, K, 64, np.random.default_rng(seed + 50))
    pools = {w: [int(i) for i in tr_half if int(wid[i]) == w] for w in train_w}
    d = BF["d"]
    out = {"seed": seed, "steps": steps}
    ev = (torch.tensor(sx), torch.tensor(sy), torch.tensor(qx))
    with torch.no_grad():
        out["untrained_gamma_identity"] = score(tok, lsa_predict(torch.eye(d), *ev).numpy(), qy)
    for name, garg in (("trained_fixed4_maps", False), ("trained_fresh_maps", True)):
        g = train_gamma(x, pools, sorted(train_w), maps, steps, seed + 9, garg, d)
        with torch.no_grad():
            out[name] = score(tok, lsa_predict(g, *ev).numpy(), qy)
    seq, _ = sample_batch(x, pools, sorted(train_w), maps, np.random.default_rng(seed + 31), 256, d, False)
    lam_max = max(np.linalg.eigvalsh(s[0 : 2 * K : 2].T.astype(np.float64) @ s[0 : 2 * K : 2])[-1] for s in seq)
    eta = 1.0 / (1.05 * lam_max)
    out["gd_eta_from_train_walks"] = float(eta)
    for T in GD_STEPS:
        out[f"gd_T{T}"] = score(tok, gd_steps_predict(sx, sy, qx, T, eta).astype(np.float32), qy)
    return out


def main() -> None:
    torch.set_num_threads(2)
    runs = [run_seed(s, 2000) for s in (0, 1)]
    keys = ("untrained_gamma_identity", "trained_fixed4_maps", "trained_fresh_maps") + tuple(f"gd_T{T}" for T in GD_STEPS)
    mean = {k: {m: float(np.mean([r[k][m] for r in runs])) for m in ("acc_cos80", "addr_acc", "emb_cos")} for k in keys}
    payload = {"mean": mean, "runs": runs, "params": BF["d"] ** 2}
    out_path("linear_attention_icl.json").write_text(json.dumps(payload, indent=2, default=float))
    print(json.dumps(mean, indent=1))


if __name__ == "__main__":
    main()
