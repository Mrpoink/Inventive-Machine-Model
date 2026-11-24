#!/usr/bin/env python3
"""
Fair matched-capacity benchmark: Geometry stack vs ComposeTF.

Community-readable metrics (not emb-cos alone):
  - addr_acc  %  — nearest-lattice(pred) == nearest-lattice(gold y)
  - emb_cos      — supporting geometry score

Fairness rules:
  - Same GeometryTokenizer world, same walks, same splits, same seeds
  - ComposeTF takes compose vectors (NO vocab Embedding) — param-matched to EmbMiddle
  - ICL arm: TF is meta-trained on seen-walk episodes (Garg-style); Procrustes is closed-form
  - Every arm reports an absolute BEST CASE = oracle true W (task ceiling)
  - Chance baseline included
  - Adversarial traps on ICL (noise / wrong-walk demos)

Arms:
  all_sup     — supervised train on all walks (x→y)
  half_sup    — supervised train on seen walks only; eval held, no demos
  half_icl    — held walks via K-shot demos (Procrustes vs meta-TF)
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

from experiment_controlled_emb_loop13_icl_tokenizer import apply_map, ortho_maps
from experiment_controlled_emb_loop14_icl_closedform import predict_closedform
from experiment_open_english_walks_compare import (
    EmbMiddle,
    build_open_english_tokenizer,
    make_dataset,
    train_middle,
)


def count_params(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters()))


class ComposeTF(nn.Module):
    """Causal Transformer on compose vectors — no token embedding table."""

    def __init__(self, d: int = 64, n_layers: int = 2, n_heads: int = 4, ff: int = 192, max_len: int = 96):
        super().__init__()
        self.in_proj = nn.Linear(d, d)
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=n_heads,
            dim_feedforward=ff,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.out = nn.Linear(d, d)
        self.max_len = max_len
        self.d = d

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        # seq: (B, T, d)
        b, t, _ = seq.shape
        if t > self.max_len:
            raise ValueError(f"seq len {t} > max_len {self.max_len}")
        pos = torch.arange(t, device=seq.device).unsqueeze(0).expand(b, -1)
        h = self.in_proj(seq) + self.pos(pos)
        mask = torch.triu(torch.ones(t, t, device=seq.device), diagonal=1).bool()
        h = self.enc(h, mask=mask)
        return self.out(h)


def cos_batch(pred: np.ndarray, gold: np.ndarray) -> float:
    p = pred / (np.linalg.norm(pred, axis=-1, keepdims=True) + 1e-8)
    g = gold / (np.linalg.norm(gold, axis=-1, keepdims=True) + 1e-8)
    return float((p * g).sum(-1).mean())


def addr_acc(tok, pred: np.ndarray, gold: np.ndarray) -> float:
    pa = tok.encode_vec(pred, method="factorized")
    ga = tok.encode_vec(gold, method="factorized")
    return float((pa == ga).mean())


def per_example_cos(pred: np.ndarray, gold: np.ndarray) -> np.ndarray:
    p = pred / (np.linalg.norm(pred, axis=-1, keepdims=True) + 1e-8)
    g = gold / (np.linalg.norm(gold, axis=-1, keepdims=True) + 1e-8)
    return (p * g).sum(-1)


def score(tok, pred, gold) -> dict:
    """
    Headline community metrics:
      acc_cos80 / acc_cos50 — % examples with cos(pred,gold) ≥ threshold
      addr_acc — strict nearest-lattice(pred)==nearest-lattice(gold) (harsh on continuous Wx)
      emb_cos — mean cosine (lab metric)
    """
    c = per_example_cos(pred, gold)
    return {
        "acc_cos80": float((c >= 0.8).mean()),
        "acc_cos50": float((c >= 0.5).mean()),
        "addr_acc": addr_acc(tok, pred, gold),
        "emb_cos": float(c.mean()),
        "n": int(len(pred)),
    }


def oracle_predict(x: np.ndarray, wids: np.ndarray, maps: list[np.ndarray]) -> np.ndarray:
    return np.stack([apply_map(x[i : i + 1], maps[int(wids[i])])[0] for i in range(len(x))])


def chance_predict(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    y = rng.normal(0, 1, size=x.shape).astype(np.float32)
    y /= np.linalg.norm(y, axis=-1, keepdims=True) + 1e-8
    return y


@torch.no_grad()
def eval_middle_pred(model, x, device) -> np.ndarray:
    model.eval()
    return model(torch.tensor(x, device=device)).cpu().numpy()


def train_tf_supervised(model, x, y, epochs, seed, device):
    """Single-step x→y (seq len 1)."""
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    model.train()
    xt = torch.tensor(x[:, None, :], dtype=torch.float32)  # (N,1,d)
    yt = torch.tensor(y, dtype=torch.float32)
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(xt, yt), batch_size=128, shuffle=True, generator=g)
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)[:, -1]
            pc = F.normalize(pred, dim=-1)
            gc = F.normalize(yb, dim=-1)
            loss = (1 - (pc * gc).sum(-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def eval_tf_supervised(model, x, device) -> np.ndarray:
    model.eval()
    xt = torch.tensor(x[:, None, :], device=device)
    return model(xt)[:, -1].cpu().numpy()


def build_episodes(x, y, wids, walk_set, k, n_eps, rng, *, corrupt=None):
    """Build ICL episodes from rows belonging to walk_set."""
    pools = {w: [] for w in walk_set}
    for i in range(len(x)):
        w = int(wids[i])
        if w in pools:
            pools[w].append(i)
    walks = [w for w in walk_set if len(pools[w]) >= k + 1]
    if not walks:
        return None
    sx, sy, qx, qy = [], [], [], []
    for _ in range(n_eps):
        w = int(rng.choice(walks))
        idxs = rng.choice(pools[w], size=k + 1, replace=False)
        dem, q = idxs[:-1], idxs[-1]
        xs = x[dem].copy()
        ys = y[dem].copy()
        if corrupt == "noise":
            ys = rng.normal(0, 1, size=ys.shape).astype(np.float32)
        elif corrupt == "wrong_walk":
            others = [u for u in walks if u != w]
            if others:
                w2 = int(rng.choice(others))
                dem2 = rng.choice(pools[w2], size=k, replace=False)
                xs, ys = x[dem2].copy(), y[dem2].copy()
        sx.append(xs)
        sy.append(ys)
        qx.append(x[q])
        qy.append(y[q])
    return (
        np.stack(sx),
        np.stack(sy),
        np.stack(qx),
        np.stack(qy),
    )


def episodes_to_seq(sx, sy, qx):
    """Interleave (x,y)*K + query x → (B, 2K+1, d)."""
    b, k, d = sx.shape
    seq = np.zeros((b, 2 * k + 1, d), dtype=np.float32)
    for i in range(k):
        seq[:, 2 * i, :] = sx[:, i, :]
        seq[:, 2 * i + 1, :] = sy[:, i, :]
    seq[:, -1, :] = qx
    return seq


def train_tf_icl(model, x, y, wids, train_walks, k, epochs, n_eps_per, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(epochs):
        ep = build_episodes(x, y, wids, train_walks, k, n_eps_per, rng)
        if ep is None:
            continue
        sx, sy, qx, qy = ep
        seq = torch.tensor(episodes_to_seq(sx, sy, qx), device=device)
        gold = torch.tensor(qy, device=device)
        pred = model(seq)[:, -1]
        pc = F.normalize(pred, dim=-1)
        gc = F.normalize(gold, dim=-1)
        loss = (1 - (pc * gc).sum(-1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


@torch.no_grad()
def eval_tf_icl(model, sx, sy, qx, device) -> np.ndarray:
    model.eval()
    seq = torch.tensor(episodes_to_seq(sx, sy, qx), device=device)
    return model(seq)[:, -1].cpu().numpy()


def eval_procrustes_episodes(sx, sy, qx) -> np.ndarray:
    return predict_closedform(qx, sx, sy, method="procrustes")


def run_seed(args, seed: int, device) -> dict:
    print(f"seed {seed}", flush=True)
    tok, ameta = build_open_english_tokenizer(
        Path(args.words), args.n_vocab, args.n_cabinets, args.n_slots, args.d, seed
    )
    n_walks = args.n_walks
    maps = ortho_maps(n_walks, args.d, seed + 7)
    all_w = set(range(n_walks))
    train_w = set(range(0, n_walks, 2))
    held_w = all_w - train_w

    x, y, wid, *_rest = make_dataset(
        tok, maps, args.n_train + args.n_test, seed + 2, walk_allow=all_w
    )
    rng = np.random.default_rng(seed + 3)
    perm = rng.permutation(len(x))
    tr, te = perm[: args.n_train], perm[args.n_train : args.n_train + args.n_test]
    tr_half = tr[np.isin(wid[tr], list(train_w))]
    te_held = te[np.isin(wid[te], list(held_w))]
    te_seen = te[np.isin(wid[te], list(train_w))]

    # --- param match ---
    m_ref = EmbMiddle(args.d)
    tf_ref = ComposeTF(args.d, n_layers=2, n_heads=4, ff=192)
    param_info = {
        "emb_middle": count_params(m_ref),
        "compose_tf": count_params(tf_ref),
        "ratio_tf_over_middle": count_params(tf_ref) / max(1, count_params(m_ref)),
    }

    out: dict = {
        "assignment_rt": ameta["roundtrip_factorized"],
        "params": param_info,
        "n_held": int(len(te_held)),
        "n_seen": int(len(te_seen)),
        "n_tr_half": int(len(tr_half)),
    }

    # ========== BEST CASE (oracle W) — absolute ceiling for every arm ==========
    oracle_held = score(tok, oracle_predict(x[te_held], wid[te_held], maps), y[te_held])
    oracle_seen = score(tok, oracle_predict(x[te_seen], wid[te_seen], maps), y[te_seen])
    chance_held = score(tok, chance_predict(x[te_held], rng), y[te_held])
    out["best_case_oracle"] = {"held": oracle_held, "seen": oracle_seen}
    out["chance"] = {"held": chance_held}

    # ========== ARM all_sup ==========
    torch.manual_seed(seed + 17)
    m_all = EmbMiddle(args.d).to(device)
    train_middle(m_all, x[tr], y[tr], args.epochs, seed, device)
    pred = eval_middle_pred(m_all, x[te_held], device)
    geom_all = score(tok, pred, y[te_held])

    torch.manual_seed(seed + 18)
    tf_all = ComposeTF(args.d).to(device)
    train_tf_supervised(tf_all, x[tr], y[tr], args.epochs, seed, device)
    pred = eval_tf_supervised(tf_all, x[te_held], device)
    tf_all_s = score(tok, pred, y[te_held])

    out["all_sup"] = {
        "geom": geom_all,
        "tf": tf_all_s,
        "best_case_oracle": oracle_held,
        "best_case_arm": geom_all if geom_all["acc_cos80"] >= tf_all_s["acc_cos80"] else tf_all_s,
        "best_case_arm_who": "geom" if geom_all["acc_cos80"] >= tf_all_s["acc_cos80"] else "tf",
    }

    # ========== ARM half_sup ==========
    torch.manual_seed(seed + 19)
    m_half = EmbMiddle(args.d).to(device)
    train_middle(m_half, x[tr_half], y[tr_half], args.epochs, seed, device)
    pred = eval_middle_pred(m_half, x[te_held], device)
    geom_half = score(tok, pred, y[te_held])
    pred_seen = eval_middle_pred(m_half, x[te_seen], device)
    geom_half_seen = score(tok, pred_seen, y[te_seen])

    torch.manual_seed(seed + 20)
    tf_half = ComposeTF(args.d).to(device)
    train_tf_supervised(tf_half, x[tr_half], y[tr_half], args.epochs, seed, device)
    pred = eval_tf_supervised(tf_half, x[te_held], device)
    tf_half_s = score(tok, pred, y[te_held])
    pred_seen = eval_tf_supervised(tf_half, x[te_seen], device)
    tf_half_seen = score(tok, pred_seen, y[te_seen])

    out["half_sup"] = {
        "geom_held": geom_half,
        "tf_held": tf_half_s,
        "geom_seen": geom_half_seen,
        "tf_seen": tf_half_seen,
        "best_case_oracle": oracle_held,
        "best_case_arm": geom_half if geom_half["acc_cos80"] >= tf_half_s["acc_cos80"] else tf_half_s,
        "best_case_arm_who": "geom" if geom_half["acc_cos80"] >= tf_half_s["acc_cos80"] else "tf",
    }

    # ========== ARM half_icl ==========
    k = args.k_icl
    n_eps = args.n_icl_eps
    # Procrustes on held episodes (leave-one-out style pools from te_held)
    ep_held = build_episodes(x, y, wid, held_w, k, n_eps, np.random.default_rng(seed + 50))
    sx, sy, qx, qy = ep_held
    pred_p = eval_procrustes_episodes(sx, sy, qx)
    geom_icl = score(tok, pred_p, qy)

    # traps
    ep_noise = build_episodes(
        x, y, wid, held_w, k, n_eps, np.random.default_rng(seed + 51), corrupt="noise"
    )
    pred_n = eval_procrustes_episodes(*ep_noise[:3])
    geom_icl_noise = score(tok, pred_n, ep_noise[3])

    ep_wrong = build_episodes(
        x, y, wid, held_w, k, n_eps, np.random.default_rng(seed + 52), corrupt="wrong_walk"
    )
    pred_w = eval_procrustes_episodes(*ep_wrong[:3])
    geom_icl_wrong = score(tok, pred_w, ep_wrong[3])

    # Meta-train TF ICL on seen walks only, eval held
    torch.manual_seed(seed + 21)
    tf_icl = ComposeTF(args.d, max_len=2 * k + 1).to(device)
    # pretrain single-step on seen helps stability, then episode meta-train
    train_tf_supervised(tf_icl, x[tr_half], y[tr_half], max(5, args.epochs // 2), seed, device)
    train_tf_icl(
        tf_icl,
        x[tr_half],
        y[tr_half],
        wid[tr_half],
        train_w,
        k,
        args.icl_epochs,
        args.n_icl_train_eps,
        seed + 9,
        device,
    )
    pred_t = eval_tf_icl(tf_icl, sx, sy, qx, device)
    tf_icl_s = score(tok, pred_t, qy)

    pred_tn = eval_tf_icl(tf_icl, *ep_noise[:3], device)
    tf_icl_noise = score(tok, pred_tn, ep_noise[3])
    pred_tw = eval_tf_icl(tf_icl, *ep_wrong[:3], device)
    tf_icl_wrong = score(tok, pred_tw, ep_wrong[3])

    # ICL arm best-case under arm rules = better of Procrustes vs meta-TF on clean held
    if geom_icl["acc_cos80"] >= tf_icl_s["acc_cos80"]:
        arm_best, who = geom_icl, "geom_procrustes"
    else:
        arm_best, who = tf_icl_s, "tf_meta_icl"

    out["half_icl"] = {
        "k": k,
        "geom": geom_icl,
        "tf": tf_icl_s,
        "geom_noise": geom_icl_noise,
        "tf_noise": tf_icl_noise,
        "geom_wrong_walk": geom_icl_wrong,
        "tf_wrong_walk": tf_icl_wrong,
        "best_case_oracle": {
            "acc_cos80": 1.0,
            "acc_cos50": 1.0,
            "addr_acc": 1.0,
            "emb_cos": 1.0,
            "n": int(len(qy)),
            "note": "oracle applies true W; gold y is W x so ceiling is 1.0",
        },
        "best_case_arm": arm_best,
        "best_case_arm_who": who,
    }

    print(
        f"  all geom/tf @0.8={geom_all['acc_cos80']:.3f}/{tf_all_s['acc_cos80']:.3f} "
        f"half={geom_half['acc_cos80']:.3f}/{tf_half_s['acc_cos80']:.3f} "
        f"icl={geom_icl['acc_cos80']:.3f}/{tf_icl_s['acc_cos80']:.3f} "
        f"oracle={oracle_held['acc_cos80']:.3f}",
        flush=True,
    )
    return out


def mean_path(runs, path: str):
    keys = path.split(".")
    vals = []
    for r in runs:
        cur = r
        for k in keys:
            cur = cur[k]
        vals.append(float(cur))
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--n-vocab", type=int, default=20000)
    ap.add_argument("--n-cabinets", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-walks", type=int, default=8)
    ap.add_argument("--n-train", type=int, default=10000)
    ap.add_argument("--n-test", type=int, default=2500)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--icl-epochs", type=int, default=40)
    ap.add_argument("--k-icl", type=int, default=32)
    ap.add_argument("--n-icl-eps", type=int, default=256)
    ap.add_argument("--n-icl-train-eps", type=int, default=64)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_fair_tf_benchmark.json"),
    )
    args = ap.parse_args()
    device = torch.device("cpu")
    t0 = time.time()
    runs = [run_seed(args, s, device) for s in range(args.n_seeds)]

    summary = {
        "params_middle": mean_path(runs, "params.emb_middle"),
        "params_tf": mean_path(runs, "params.compose_tf"),
        "param_ratio": mean_path(runs, "params.ratio_tf_over_middle"),
        "assignment_rt": mean_path(runs, "assignment_rt"),
        "oracle_held_acc80": mean_path(runs, "best_case_oracle.held.acc_cos80"),
        "oracle_held_addr": mean_path(runs, "best_case_oracle.held.addr_acc"),
        "oracle_held_cos": mean_path(runs, "best_case_oracle.held.emb_cos"),
        "chance_held_acc80": mean_path(runs, "chance.held.acc_cos80"),
        "chance_held_addr": mean_path(runs, "chance.held.addr_acc"),
        "all_geom_acc80": mean_path(runs, "all_sup.geom.acc_cos80"),
        "all_tf_acc80": mean_path(runs, "all_sup.tf.acc_cos80"),
        "all_geom_acc50": mean_path(runs, "all_sup.geom.acc_cos50"),
        "all_tf_acc50": mean_path(runs, "all_sup.tf.acc_cos50"),
        "all_geom_addr": mean_path(runs, "all_sup.geom.addr_acc"),
        "all_tf_addr": mean_path(runs, "all_sup.tf.addr_acc"),
        "all_geom_cos": mean_path(runs, "all_sup.geom.emb_cos"),
        "all_tf_cos": mean_path(runs, "all_sup.tf.emb_cos"),
        "half_geom_acc80": mean_path(runs, "half_sup.geom_held.acc_cos80"),
        "half_tf_acc80": mean_path(runs, "half_sup.tf_held.acc_cos80"),
        "half_geom_addr": mean_path(runs, "half_sup.geom_held.addr_acc"),
        "half_tf_addr": mean_path(runs, "half_sup.tf_held.addr_acc"),
        "half_geom_cos": mean_path(runs, "half_sup.geom_held.emb_cos"),
        "half_tf_cos": mean_path(runs, "half_sup.tf_held.emb_cos"),
        "icl_geom_acc80": mean_path(runs, "half_icl.geom.acc_cos80"),
        "icl_tf_acc80": mean_path(runs, "half_icl.tf.acc_cos80"),
        "icl_geom_addr": mean_path(runs, "half_icl.geom.addr_acc"),
        "icl_tf_addr": mean_path(runs, "half_icl.tf.addr_acc"),
        "icl_geom_cos": mean_path(runs, "half_icl.geom.emb_cos"),
        "icl_tf_cos": mean_path(runs, "half_icl.tf.emb_cos"),
        "icl_geom_noise_acc80": mean_path(runs, "half_icl.geom_noise.acc_cos80"),
        "icl_tf_noise_acc80": mean_path(runs, "half_icl.tf_noise.acc_cos80"),
        "icl_geom_wrong_acc80": mean_path(runs, "half_icl.geom_wrong_walk.acc_cos80"),
        "icl_tf_wrong_acc80": mean_path(runs, "half_icl.tf_wrong_walk.acc_cos80"),
    }

    # Fairness / verifiability gates (not "we win" gates)
    checks = {
        "params_matched": abs(summary["param_ratio"] - 1.0) <= 0.05,
        "assignment_ok": summary["assignment_rt"] >= 0.95,
        "oracle_near_perfect": summary["oracle_held_acc80"] >= 0.95,
        "chance_near_floor": summary["chance_held_acc80"] <= 0.05,
        "all_above_half_geom": summary["all_geom_acc80"] >= summary["half_geom_acc80"] + 0.15,
        "icl_above_half_geom": summary["icl_geom_acc80"] >= summary["half_geom_acc80"] + 0.15,
        "icl_noise_hurts_geom": summary["icl_geom_noise_acc80"] <= summary["icl_geom_acc80"] - 0.15,
        "icl_wrong_hurts_geom": summary["icl_geom_wrong_acc80"] <= summary["icl_geom_acc80"] - 0.15,
        "comparable_protocol": True,  # same world/splits/metrics by construction
    }
    verd = {
        "overall": "FAIR_TF_BENCHMARK_OK" if all(checks.values()) else "FAIR_TF_BENCHMARK_PROTOCOL_FAIL",
        "protocol_ok": all(checks.values()),
        "summary": summary,
        "checks": checks,
        "reading": (
            "Matched-capacity ComposeTF (no vocab embed) vs EmbMiddle / Procrustes on the same "
            "open-English walk world. Headline = acc@cos≥0.8 (%). addr_acc kept as strict NN "
            "secondary (harsh on continuous Wx). best_case_oracle = true W. best_case_arm = "
            "better of geom vs tf under arm rules."
        ),
        "n_seeds": args.n_seeds,
        "elapsed": time.time() - t0,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"title": "Fair TF benchmark", "verdict": verd, "runs": runs},
            indent=2,
        )
    )
    print("\n=== FAIR TF BENCHMARK ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")
    raise SystemExit(0 if verd["protocol_ok"] else 1)


if __name__ == "__main__":
    main()
