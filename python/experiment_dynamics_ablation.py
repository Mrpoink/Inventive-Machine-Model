#!/usr/bin/env python3
"""
Dynamics ablation: candidate g(·) in emb / Idea space.
See PROBLEM_DYNAMICS.md and PHASE_DYNAMICS.md.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_phase1_real_emb import (
    build_sequences,
    choose_type_holdout,
    load_glove,
)
from experiment_phase2_text import build_vocab_glove, read_wikitext, tokens_to_windows
from ideas.pca_maps import build_mapper
from statsutil import mean_ci_95

DYN_ALL = [
    "nn1",
    "velocity",
    "residual_mlp",
    "convex_blend",
    "newton_secant",
    "linear_ss",
    "soft_idea",
]


def l2_nn_ids(
    queries: np.ndarray,
    table: np.ndarray,
    batch: int = 2048,
    exclude_ids: np.ndarray | None = None,
) -> np.ndarray:
    """For each query row, index of nearest table row (L2). Optionally exclude one id per row."""
    q = queries.astype(np.float32)
    t = table.astype(np.float32)
    t2 = (t ** 2).sum(axis=1)
    out = np.empty(len(q), dtype=np.int64)
    for i in range(0, len(q), batch):
        qb = q[i : i + batch]
        q2 = (qb ** 2).sum(axis=1, keepdims=True)
        d2 = q2 + t2 - 2 * (qb @ t.T)
        if exclude_ids is not None:
            ex = exclude_ids[i : i + batch]
            # mask excluded columns to +inf
            d2[np.arange(len(ex)), ex] = np.inf
        out[i : i + batch] = d2.argmin(axis=1)
    return out


def build_states(
    space: str,
    emb: np.ndarray,
    seq: np.ndarray,
    mapper: Any | None,
) -> np.ndarray:
    """(B, T, D) states aligned with tokens."""
    if space == "emb":
        return emb[seq].astype(np.float32)
    assert mapper is not None
    flat = emb[seq.reshape(-1)]
    enc = mapper.encode(flat)
    return enc.embedding.reshape(*seq.shape, -1).astype(np.float32)


def cabinet_centers(space: str, emb: np.ndarray, mapper: Any | None, n_c: int, seed: int) -> np.ndarray:
    if space == "idea":
        assert mapper is not None and mapper.mu is not None
        return mapper.mu.astype(np.float32)
    rng = np.random.default_rng(seed)
    # k-means-ish: random init + 8 iters
    v = emb.shape[0]
    n_c = min(n_c, v)
    mu = emb[rng.choice(v, size=n_c, replace=False)].astype(np.float32).copy()
    for _ in range(8):
        d2 = ((emb[:, None, :] - mu[None, :, :]) ** 2).sum(-1)
        lab = d2.argmin(1)
        for c in range(n_c):
            m = lab == c
            if m.any():
                mu[c] = emb[m].mean(0)
    return mu


def metrics_open_decode(
    hat: np.ndarray,
    gold: np.ndarray,
    emb: np.ndarray,
    holdout: set[int],
    clean_gold: np.ndarray | None = None,
    clean_hat: np.ndarray | None = None,
    exclude_ids: np.ndarray | None = None,
    clean_exclude: np.ndarray | None = None,
) -> dict[str, float]:
    """hat (N,D), gold (N,). exclude_ids: skip self-token when hat≈E[w] (nn1/S0)."""
    pred = l2_nn_ids(hat, emb, exclude_ids=exclude_ids)
    hold_m = np.isin(gold, list(holdout))
    seen_m = ~hold_m

    def acc(mask: np.ndarray) -> float:
        if int(mask.sum()) == 0:
            return float("nan")
        return float((pred[mask] == gold[mask]).mean())

    out = {
        "acc_seen": acc(seen_m),
        "acc_hold": acc(hold_m),
        "n_seen": float(seen_m.sum()),
        "n_hold": float(hold_m.sum()),
        "chance": 1.0 / emb.shape[0],
    }
    if clean_hat is not None and clean_gold is not None and len(clean_hat):
        cpred = l2_nn_ids(clean_hat, emb, exclude_ids=clean_exclude)
        # clean windows: gold never in holdout; FP = pred in holdout
        out["fp_hold"] = float(np.isin(cpred, list(holdout)).mean())
        out["clean_acc"] = float((cpred == clean_gold).mean())
    else:
        out["fp_hold"] = float("nan")
        out["clean_acc"] = float("nan")
    return out


def s0_in_space(
    states: np.ndarray,
    tokens: np.ndarray,
    emb: np.ndarray,
) -> float:
    """P(w_{t+1} == NN_{≠w_t}(state_t)). tokens (B,T); states aligned."""
    x = states[:, :-1].reshape(-1, states.shape[-1])
    cur_ids = tokens[:, :-1].reshape(-1)
    g = tokens[:, 1:].reshape(-1)
    pred = l2_nn_ids(x, emb, exclude_ids=cur_ids)
    return float((pred == g).mean())


# ---- dynamics implementations ----

def dyn_nn1(x_prev: np.ndarray, x_cur: np.ndarray, **_kw) -> np.ndarray:
    return x_cur


def dyn_velocity(x_prev: np.ndarray, x_cur: np.ndarray, alpha: float = 1.0, **_kw) -> np.ndarray:
    return x_cur + alpha * (x_cur - x_prev)


def dyn_newton_secant(x_prev: np.ndarray, x_cur: np.ndarray, emb: np.ndarray, alpha: float = 1.0, **_kw) -> np.ndarray:
    """Velocity proposal, then project onto emb table (manifold pull)."""
    prop = x_cur + alpha * (x_cur - x_prev)
    nn = l2_nn_ids(prop, emb)
    return emb[nn]


def dyn_convex_blend(
    x_prev: np.ndarray,
    x_cur: np.ndarray,
    centers: np.ndarray,
    alpha: float = 0.5,
    **_kw,
) -> np.ndarray:
    d2 = ((x_cur[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    c = d2.argmin(1)
    return (1.0 - alpha) * x_cur + alpha * centers[c]


class ResidualMLP(nn.Module):
    def __init__(self, dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x_prev: torch.Tensor, x_cur: torch.Tensor) -> torch.Tensor:
        return x_cur + self.net(torch.cat([x_prev, x_cur], dim=-1))


class LinearSS(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.A = nn.Linear(dim, dim, bias=False)
        self.B = nn.Linear(dim, dim, bias=True)

    def forward(self, x_prev: torch.Tensor, x_cur: torch.Tensor) -> torch.Tensor:
        return self.A(x_cur) + self.B(x_prev)


class SoftIdeaDyn(nn.Module):
    def __init__(self, dim: int, centers: np.ndarray, hidden: int = 128):
        super().__init__()
        self.register_buffer("mu", torch.tensor(centers, dtype=torch.float32))
        n_c = centers.shape[0]
        self.query = nn.Linear(dim, n_c)
        self.delta = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x_prev: torch.Tensor, x_cur: torch.Tensor) -> torch.Tensor:
        alpha = F.softmax(self.query(x_cur), dim=-1)
        base = alpha @ self.mu
        return base + self.delta(x_cur)


def train_learned(
    kind: str,
    x_prev: np.ndarray,
    x_cur: np.ndarray,
    x_next: np.ndarray,
    gold: np.ndarray,
    holdout: set[int],
    emb: np.ndarray,
    centers: np.ndarray,
    device: torch.device,
    epochs: int,
    seed: int,
    lr: float = 2e-3,
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    torch.manual_seed(seed)
    dim = x_cur.shape[-1]
    if kind == "residual_mlp":
        model: nn.Module = ResidualMLP(dim)
    elif kind == "linear_ss":
        model = LinearSS(dim)
    elif kind == "soft_idea":
        model = SoftIdeaDyn(dim, centers)
    else:
        raise ValueError(kind)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    allowed = ~np.isin(gold, list(holdout))
    if int(allowed.sum()) < 16:
        allowed = np.ones(len(gold), dtype=bool)
    xp = torch.tensor(x_prev[allowed], dtype=torch.float32)
    xc = torch.tensor(x_cur[allowed], dtype=torch.float32)
    xn = torch.tensor(x_next[allowed], dtype=torch.float32)
    loader = DataLoader(TensorDataset(xp, xc, xn), batch_size=256, shuffle=True)

    model.train()
    for _ in range(epochs):
        for a, b, c in loader:
            a, b, c = a.to(device), b.to(device), c.to(device)
            hat = model(a, b)
            loss = F.mse_loss(hat, c)
            # light open-decode pull toward gold emb among non-holdout (optional, small)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    model.eval()

    @torch.no_grad()
    def predict(prev: np.ndarray, cur: np.ndarray) -> np.ndarray:
        out = []
        for i in range(0, len(cur), 2048):
            a = torch.tensor(prev[i : i + 2048], dtype=torch.float32, device=device)
            b = torch.tensor(cur[i : i + 2048], dtype=torch.float32, device=device)
            out.append(model(a, b).cpu().numpy())
        return np.concatenate(out, axis=0)

    return predict


def flatten_pairs(states: np.ndarray, tokens: np.ndarray) -> tuple[np.ndarray, ...]:
    """From (B,T,*) build prev, cur, next states and gold token at next."""
    x_prev = states[:, :-2]
    x_cur = states[:, 1:-1]
    x_next = states[:, 2:]
    gold = tokens[:, 2:]
    return (
        x_prev.reshape(-1, states.shape[-1]),
        x_cur.reshape(-1, states.shape[-1]),
        x_next.reshape(-1, states.shape[-1]),
        gold.reshape(-1),
    )


def split_windows(
    seq: np.ndarray, train_frac: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Random window split so learned g is not scored on its train pairs."""
    n = len(seq)
    if n < 4:
        return seq, seq
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_tr = max(2, min(n - 1, int(round(n * train_frac))))
    return seq[idx[:n_tr]], seq[idx[n_tr:]]


def _predict_closed(
    dyn: str,
    x_prev: np.ndarray,
    x_cur: np.ndarray,
    emb: np.ndarray,
    centers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None]:
    if dyn == "nn1":
        return dyn_nn1(x_prev, x_cur), None  # exclude filled by caller
    if dyn == "velocity":
        return dyn_velocity(x_prev, x_cur), None
    if dyn == "newton_secant":
        return dyn_newton_secant(x_prev, x_cur, emb=emb), None
    if dyn == "convex_blend":
        return dyn_convex_blend(x_prev, x_cur, centers=centers), None
    raise ValueError(dyn)


def run_dyn_on_world(
    dyn: str,
    space: str,
    emb: np.ndarray,
    seq: np.ndarray,
    holdout: set[int],
    mapper: Any | None,
    centers: np.ndarray,
    device: torch.device,
    epochs: int,
    seed: int,
    clean_seq: np.ndarray | None,
    train_frac: float = 0.7,
) -> dict[str, float]:
    train_seq, eval_seq = split_windows(seq, train_frac, seed + 101)
    eval_states = build_states(space, emb, eval_seq, mapper)
    s0 = s0_in_space(eval_states, eval_seq, emb)

    x_prev, x_cur, x_next, gold = flatten_pairs(eval_states, eval_seq)
    cur_ids = eval_seq[:, 1:-1].reshape(-1)
    if len(gold) == 0:
        return {"error": 1.0, "acc_seen": float("nan"), "acc_hold": float("nan"), "s0": s0}

    predict = None
    exclude: np.ndarray | None = None
    if dyn in ("nn1", "velocity", "newton_secant", "convex_blend"):
        hat, _ = _predict_closed(dyn, x_prev, x_cur, emb, centers)
        if dyn == "nn1":
            exclude = cur_ids  # must skip self; otherwise NN is always w_t
    elif dyn in ("residual_mlp", "linear_ss", "soft_idea"):
        tr_states = build_states(space, emb, train_seq, mapper)
        tr_prev, tr_cur, tr_next, tr_gold = flatten_pairs(tr_states, train_seq)
        predict = train_learned(
            dyn,
            tr_prev,
            tr_cur,
            tr_next,
            tr_gold,
            holdout,
            emb,
            centers,
            device,
            epochs,
            seed,
        )
        hat = predict(x_prev, x_cur)
    else:
        raise ValueError(dyn)

    state_mse = float(((hat - x_next) ** 2).mean())

    clean_hat = clean_gold = clean_ex = None
    if clean_seq is not None and len(clean_seq):
        cst = build_states(space, emb, clean_seq, mapper)
        cp, cc, _cn, cg = flatten_pairs(cst, clean_seq)
        c_ids = clean_seq[:, 1:-1].reshape(-1)
        if dyn in ("nn1", "velocity", "newton_secant", "convex_blend"):
            clean_hat, _ = _predict_closed(dyn, cp, cc, emb, centers)
            if dyn == "nn1":
                clean_ex = c_ids
        elif dyn in ("residual_mlp", "linear_ss", "soft_idea"):
            assert predict is not None
            clean_hat = predict(cp, cc)
        clean_gold = cg

    m = metrics_open_decode(
        hat, gold, emb, holdout, clean_gold, clean_hat, exclude, clean_ex
    )
    m["s0"] = s0
    m["state_mse"] = state_mse
    m["n_train_windows"] = float(len(train_seq))
    m["n_eval_windows"] = float(len(eval_seq))
    m["dyn"] = dyn  # type: ignore[assignment]
    m["space"] = space  # type: ignore[assignment]
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--glove", default=str(root / "data" / "glove" / "glove.6B.50d.txt"))
    ap.add_argument("--wikitext-dir", default=str(root / "data" / "wikitext-2-raw"))
    ap.add_argument("--max-vocab", type=int, default=1000)
    ap.add_argument("--glove-max", type=int, default=40000)
    ap.add_argument("--min-freq", type=int, default=5)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--n-det-seq", type=int, default=2000)
    ap.add_argument("--max-windows", type=int, default=3000)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--fixed-cs", default="256,8")
    ap.add_argument("--pca-dim", type=int, default=16)
    ap.add_argument("--spaces", nargs="+", default=["emb", "idea"])
    ap.add_argument("--dyn", nargs="+", default=DYN_ALL)
    ap.add_argument("--worlds", nargs="+", default=["det_nn", "wiki"])
    ap.add_argument(
        "--train-frac",
        type=float,
        default=0.7,
        help="Fraction of windows used to fit learned g; rest for metrics",
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_dynamics_ablation.json"),
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"DYNAMICS ABLATION device={device} dyn={args.dyn} spaces={args.spaces}", flush=True)
    t0 = time.time()

    g_words, g_emb = load_glove(Path(args.glove), args.glove_max)
    wt = Path(args.wikitext_dir)
    train_toks = read_wikitext(wt / "wiki.train.raw")
    valid_toks = read_wikitext(wt / "wiki.valid.raw") if (wt / "wiki.valid.raw").exists() else []
    words, emb, stoi = build_vocab_glove(
        train_toks, g_words, g_emb, args.max_vocab, args.min_freq
    )
    print(f"vocab={len(words)}", flush=True)
    a, b = args.fixed_cs.split(",")
    fixed_cs = (int(a), int(b))

    all_runs: list[dict[str, Any]] = []
    for seed in range(args.n_seeds):
        holdout = choose_type_holdout(len(words), args.holdout_frac, seed)
        det_seq, det_meta = build_sequences(
            emb, args.n_det_seq, args.seq_len, seed + 7, "det_nn"
        )
        wiki_seq, wiki_meta = tokens_to_windows(
            train_toks + valid_toks,
            stoi,
            args.seq_len,
            args.stride,
            args.max_windows,
            seed=seed + 21,
        )
        # clean probe: windows without any holdout token
        hold_l = list(holdout)
        clean_mask = ~np.isin(wiki_seq, hold_l).any(axis=1)
        clean_seq = wiki_seq[clean_mask]
        if len(clean_seq) > 400:
            rng = np.random.default_rng(seed + 3)
            clean_seq = clean_seq[rng.choice(len(clean_seq), size=400, replace=False)]

        mapper = None
        if "idea" in args.spaces:
            mapper = build_mapper("pca_kmeans", fixed_cs[0], fixed_cs[1], pca_dim=args.pca_dim)
            mapper.fit(emb, seed=seed)
            print(
                f"seed {seed}: idea map cov={mapper.catalog_coverage(emb)['coverage']:.3f}",
                flush=True,
            )

        worlds = {
            "det_nn": (det_seq, float(det_meta["nn_baseline_acc"])),
            "wiki": (wiki_seq, float(wiki_meta.get("bigram_acc", float("nan")))),
        }
        print(
            f"seed {seed}: holdout={len(holdout)} det_nn_base={det_meta['nn_baseline_acc']:.3f} "
            f"wiki_bi={wiki_meta['bigram_acc']:.3f} clean={len(clean_seq)}",
            flush=True,
        )

        for space in args.spaces:
            centers = cabinet_centers(space, emb, mapper, fixed_cs[0], seed)
            for world in args.worlds:
                seq, world_base = worlds[world]
                cprobe = clean_seq if world == "wiki" else None
                for dyn in args.dyn:
                    # soft_idea / convex need centers; ok in both spaces
                    print(f"  {world}/{space}/{dyn}…", flush=True)
                    row = run_dyn_on_world(
                        dyn,
                        space,
                        emb,
                        seq,
                        holdout,
                        mapper if space == "idea" else None,
                        centers,
                        device,
                        args.max_epochs,
                        seed,
                        cprobe,
                        train_frac=args.train_frac,
                    )
                    row.update(
                        {
                            "seed": seed,
                            "world": world,
                            "space": space,
                            "dyn": dyn,
                            "world_baseline": world_base,
                            "n_vocab": float(len(words)),
                        }
                    )
                    print(
                        f"    s0={row['s0']:.4f} seen={row['acc_seen']:.3f} "
                        f"hold={row['acc_hold']:.3f} fp={row.get('fp_hold', float('nan')):.3f} "
                        f"mse={row['state_mse']:.4f}",
                        flush=True,
                    )
                    all_runs.append(row)

    by: dict[str, list] = {}
    for r in all_runs:
        key = f"{r['world']}|{r['space']}|{r['dyn']}"
        by.setdefault(key, []).append(r)
    keys_m = ["s0", "acc_seen", "acc_hold", "fp_hold", "clean_acc", "state_mse"]
    summary = {
        k: {
            m: mean_ci_95([float(x[m]) for x in rs if x.get(m) == x.get(m)])
            for m in keys_m
            if any(x.get(m) == x.get(m) for x in rs)
        }
        for k, rs in sorted(by.items())
    }

    def g(world: str, space: str, dyn: str, metric: str) -> float:
        key = f"{world}|{space}|{dyn}"
        if key not in summary or metric not in summary[key]:
            return float("nan")
        return summary[key][metric]["mean"]

    # Sanity claims
    nn1_det = g("det_nn", "emb", "nn1", "acc_seen")
    nn1_wiki = g("wiki", "emb", "nn1", "s0")
    # invent: best hold on wiki among dyn
    best_wiki_hold = max(
        (
            g("wiki", sp, dyn, "acc_hold")
            for sp in args.spaces
            for dyn in args.dyn
            if g("wiki", sp, dyn, "acc_hold") == g("wiki", sp, dyn, "acc_hold")
        ),
        default=float("nan"),
    )
    best_det_hold = max(
        (
            g("det_nn", sp, dyn, "acc_hold")
            for sp in args.spaces
            for dyn in args.dyn
            if g("det_nn", sp, dyn, "acc_hold") == g("det_nn", sp, dyn, "acc_hold")
        ),
        default=float("nan"),
    )
    verd = {
        "overall": (
            "DYN_WIKI_SIGNAL"
            if best_wiki_hold == best_wiki_hold and best_wiki_hold >= 0.05
            else "DYN_NO_WIKI_INVENT"
        ),
        "checks": {
            "det_nn_nn1_high": bool(nn1_det == nn1_det and nn1_det >= 0.9),
            "wiki_s0_low": bool(nn1_wiki == nn1_wiki and nn1_wiki < 0.05),
            "det_hold_some": bool(best_det_hold == best_det_hold and best_det_hold >= 0.2),
            "wiki_hold_ge_0.05": bool(best_wiki_hold == best_wiki_hold and best_wiki_hold >= 0.05),
        },
        "best_wiki_hold": best_wiki_hold,
        "best_det_hold": best_det_hold,
        "wiki_emb_s0": nn1_wiki,
        "det_emb_nn1_acc": nn1_det,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "title": "Dynamics g(·) ablation",
                "config": vars(args) | {"device": str(device)},
                "verdict": verd,
                "summary": summary,
                "runs": all_runs,
                "elapsed_seconds": time.time() - t0,
            },
            indent=2,
            default=str,
        )
    )
    print("\n=== VERDICT ===")
    print(json.dumps(verd, indent=2))
    print("=== wiki/emb highlights ===")
    for dyn in args.dyn:
        print(
            f"  {dyn:14s} s0={g('wiki','emb',dyn,'s0'):.4f} "
            f"seen={g('wiki','emb',dyn,'acc_seen'):.3f} "
            f"hold={g('wiki','emb',dyn,'acc_hold'):.3f} "
            f"fp={g('wiki','emb',dyn,'fp_hold'):.3f}"
        )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
