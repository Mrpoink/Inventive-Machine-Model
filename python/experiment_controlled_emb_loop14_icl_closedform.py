#!/usr/bin/env python3
"""
Loop 14 — Closed-form map-from-support ICL (Loop3 lesson, done honestly).

Inductive bias: walks are linear maps y ∝ W x (then L2-normalize).
From K support pairs, estimate W (ridge least squares), apply to query.

Compare to attention ICLMiddle (L13) on the same GeometryTokenizer pool.

Gates:
  - clean unlock on train maps
  - held-out map via support only (true in-context new mechanic)
  - fresh random map episodes
  - noise / shuffle / wrong-map support kill
  - K-shot curve
  - beats attention on hold/fresh
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiment_controlled_emb_loop12_english_icl_conf import ICLMiddle
from experiment_controlled_emb_loop13_icl_tokenizer import (
    apply_map,
    build_tok_for_icl,
    episode_batch,
    eval_episodes,
    ortho_maps,
    random_map,
    sample_lattice_states,
    train_icl_multimap,
)


def fit_linear_map(
    x_sup: np.ndarray,
    y_sup: np.ndarray,
    ridge: float = 1e-2,
    *,
    method: str = "procrustes",
) -> np.ndarray:
    """Estimate W s.t. y ≈ normalize(W x). procrustes = orthogonal; ridge = LS."""
    x = np.asarray(x_sup, dtype=np.float64)
    y = np.asarray(y_sup, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
        y = y[None, :]
    if method == "procrustes":
        m = y.T @ x
        u, _, vt = np.linalg.svd(m)
        return (u @ vt).astype(np.float32)
    if method == "ridge":
        d = x.shape[1]
        xtx = x.T @ x + ridge * np.eye(d)
        xty = x.T @ y
        try:
            a = np.linalg.solve(xtx, xty)
        except np.linalg.LinAlgError:
            a = np.linalg.pinv(xtx) @ xty
        return a.T.astype(np.float32)
    raise ValueError(method)


def predict_closedform(
    x_q: np.ndarray,
    x_sup: np.ndarray,
    y_sup: np.ndarray,
    ridge: float = 1e-2,
    *,
    method: str = "procrustes",
) -> np.ndarray:
    """x_q: (B,d) or (d,); support shared (K,d) or per-batch (B,K,d)."""
    x_q = np.asarray(x_q, dtype=np.float32)
    single = x_q.ndim == 1
    if single:
        x_q = x_q[None, :]
    if x_sup.ndim == 2:
        w = fit_linear_map(x_sup, y_sup, ridge=ridge, method=method)
        out = apply_map(x_q, w)
    else:
        outs = []
        for b in range(x_q.shape[0]):
            w = fit_linear_map(x_sup[b], y_sup[b], ridge=ridge, method=method)
            outs.append(apply_map(x_q[b : b + 1], w)[0])
        out = np.stack(outs, axis=0)
    return out[0] if single else out


def eval_closedform_episodes(
    x_pool: np.ndarray,
    maps: list[np.ndarray],
    k_ctx: int,
    n_eps: int,
    seed: int,
    *,
    corrupt: str | None = None,
    ridge: float = 1e-2,
    fresh_each: bool = False,
    method: str = "procrustes",
) -> float:
    rng = np.random.default_rng(seed)
    if fresh_each:
        maps = [random_map(x_pool.shape[-1], rng) for _ in range(max(4, n_eps // 8))]
    qx, qy, sx, sy = episode_batch(x_pool, maps, k_ctx, n_eps, rng, corrupt=corrupt)
    pred = predict_closedform(qx, sx, sy, ridge=ridge, method=method)
    p = pred / (np.linalg.norm(pred, axis=-1, keepdims=True) + 1e-8)
    g = qy / (np.linalg.norm(qy, axis=-1, keepdims=True) + 1e-8)
    return float((p * g).sum(-1).mean())


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--n-pool", type=int, default=4000)
    ap.add_argument("--n-vocab", type=int, default=8000)
    ap.add_argument("--n-maps", type=int, default=4)
    ap.add_argument("--n-maps-hold", type=int, default=1)
    ap.add_argument("--k-ctx", type=int, default=32)
    ap.add_argument("--n-eps", type=int, default=256)
    ap.add_argument("--ridge", type=float, default=1e-2)
    ap.add_argument("--method", default="procrustes", choices=["procrustes", "ridge"])
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_controlled_emb_loop14_icl_closedform.json"),
    )
    args = ap.parse_args()
    device = torch.device("cpu")
    t0 = time.time()
    runs = []

    for seed in range(args.n_seeds):
        print(f"seed {seed}", flush=True)
        tok = build_tok_for_icl(args.n_vocab, seed)
        d = tok.d
        x_pool, addrs = sample_lattice_states(tok, args.n_pool, seed + 2)
        maps = ortho_maps(args.n_maps, d, seed + 7)
        maps_train = maps[: args.n_maps - args.n_maps_hold]
        maps_hold = maps[args.n_maps - args.n_maps_hold :]
        rng = np.random.default_rng(seed + 3)
        uniq = np.unique(addrs)
        rng.shuffle(uniq)
        hold_addr = set(uniq[: max(1, len(uniq) // 5)].tolist())
        tr_mask = np.array([a not in hold_addr for a in addrs])
        te_mask = ~tr_mask
        x_tr, x_te = x_pool[tr_mask], x_pool[te_mask] if te_mask.any() else x_pool

        # Attention baseline (fixed maps) — same as L13 reuse arm
        torch.manual_seed(seed + 17)
        attn = ICLMiddle(d).to(device)
        train_icl_multimap(
            attn, x_tr, maps_train, args.epochs, seed, device, args.k_ctx, fresh_maps=False
        )

        def pack_attn(maps_eval, corrupt=None, fresh=False):
            if fresh:
                # attn wasn't trained for fresh; still eval for comparison
                maps_eval = [random_map(d, np.random.default_rng(seed + 99)) for _ in range(8)]
            return eval_episodes(
                attn, x_te, maps_eval, args.k_ctx, args.n_eps, seed + 50, device, corrupt=corrupt
            )

        attn_m = {
            "clean": pack_attn(maps_train),
            "hold": pack_attn(maps_hold),
            "fresh": eval_closedform_episodes(  # placeholder replaced below
                x_te, maps_train, args.k_ctx, args.n_eps, seed + 51, fresh_each=False
            ),
            "noise": pack_attn(maps_train, corrupt="noise"),
            "wrong": pack_attn(maps_train, corrupt="wrong_map"),
            "shuffle": pack_attn(maps_train, corrupt="shuffle"),
        }
        # real attn fresh: use eval_episodes with random maps each call batch
        attn_m["fresh"] = eval_episodes(
            attn,
            x_te,
            [random_map(d, np.random.default_rng(seed + 400 + i)) for i in range(16)],
            args.k_ctx,
            args.n_eps,
            seed + 52,
            device,
        )

        # Closed-form — no training
        meth = args.method
        cf = {"method": meth}
        for K in [1, 2, 4, 8, 16, 32]:
            cf[f"K{K}"] = eval_closedform_episodes(
                x_te, maps_train, K, args.n_eps, seed + 100 + K, ridge=args.ridge, method=meth
            )
        cf["clean"] = eval_closedform_episodes(
            x_te, maps_train, args.k_ctx, args.n_eps, seed + 200, ridge=args.ridge, method=meth
        )
        cf["hold"] = eval_closedform_episodes(
            x_te, maps_hold, args.k_ctx, args.n_eps, seed + 210, ridge=args.ridge, method=meth
        )
        cf["fresh"] = eval_closedform_episodes(
            x_te, maps_train, args.k_ctx, args.n_eps, seed + 220, ridge=args.ridge,
            fresh_each=True, method=meth,
        )
        cf["noise"] = eval_closedform_episodes(
            x_te, maps_train, args.k_ctx, args.n_eps, seed + 230, corrupt="noise",
            ridge=args.ridge, method=meth,
        )
        cf["wrong"] = eval_closedform_episodes(
            x_te, maps_train, args.k_ctx, args.n_eps, seed + 240, corrupt="wrong_map",
            ridge=args.ridge, method=meth,
        )
        cf["shuffle"] = eval_closedform_episodes(
            x_te, maps_train, args.k_ctx, args.n_eps, seed + 250, corrupt="shuffle",
            ridge=args.ridge, method=meth,
        )

        words = [w for w in tok.vocab if not w.startswith("<")][:200]
        rng.shuffle(words)
        x_en = tok.embed_tokens(words[:120], add_noise=True)
        x_en = x_en[~np.isnan(x_en).any(-1)]
        cf["english"] = eval_closedform_episodes(
            x_en, maps_hold if maps_hold else maps_train, args.k_ctx, min(128, args.n_eps),
            seed + 260, ridge=args.ridge, method=meth,
        )

        print(
            f"  CF  clean={cf['clean']:.3f} hold={cf['hold']:.3f} fresh={cf['fresh']:.3f} "
            f"noise={cf['noise']:.3f} wrong={cf['wrong']:.3f} shuf={cf['shuffle']:.3f}",
            flush=True,
        )
        print(
            f"  ATN clean={attn_m['clean']:.3f} hold={attn_m['hold']:.3f} fresh={attn_m['fresh']:.3f}",
            flush=True,
        )
        print(
            f"  CF K-curve: " + ", ".join(f"K{k}={cf[f'K{k}']:.3f}" for k in [1, 2, 4, 8, 16]),
            flush=True,
        )

        runs.append({"seed": seed, "closedform": cf, "attention": attn_m, "d": d})

    def mean(path):
        xs = []
        for r in runs:
            v = r
            for p in path.split("."):
                v = v[p]
            xs.append(float(v))
        return float(np.mean(xs))

    cf_clean = mean("closedform.clean")
    cf_hold = mean("closedform.hold")
    cf_fresh = mean("closedform.fresh")
    cf_noise = mean("closedform.noise")
    cf_wrong = mean("closedform.wrong")
    cf_shuf = mean("closedform.shuffle")
    cf_en = mean("closedform.english")
    at_hold = mean("attention.hold")
    at_fresh = mean("attention.fresh")
    at_clean = mean("attention.clean")

    # Transfer honesty: hold/fresh should match clean (not just beat attention)
    transfer_ok = abs(cf_hold - cf_clean) <= 0.08 and abs(cf_fresh - cf_clean) <= 0.08
    checks = {
        "cf_unlock": cf_clean >= 0.85,
        "cf_hold_map": cf_hold >= 0.85,
        "cf_fresh_map": cf_fresh >= 0.85,
        "cf_transfer_parity": transfer_ok,  # new maps as good as known maps
        "cf_noise_dead": cf_noise <= cf_clean - 0.3,
        "cf_wrong_follows_wrong": cf_wrong <= 0.5,
        "cf_beats_attn_hold": cf_hold >= at_hold + 0.3,
        "cf_beats_attn_fresh": cf_fresh >= at_fresh + 0.3,
        "cf_english_hold": cf_en >= 0.8,
        "cf_shuffle_hurts": cf_shuf <= cf_clean - 0.15,
    }
    core_new_map = (
        checks["cf_unlock"]
        and checks["cf_hold_map"]
        and checks["cf_fresh_map"]
        and checks["cf_transfer_parity"]
        and checks["cf_noise_dead"]
        and checks["cf_wrong_follows_wrong"]
        and checks["cf_beats_attn_hold"]
        and checks["cf_beats_attn_fresh"]
        and checks["cf_shuffle_hurts"]
    )
    if core_new_map and checks["cf_english_hold"]:
        overall = "CLOSED_FORM_ICL_PASS"
    elif core_new_map:
        overall = "CLOSED_FORM_ICL_PASS_EN_PARTIAL"
    elif transfer_ok and checks["cf_beats_attn_hold"] and cf_clean >= 0.6:
        overall = "CLOSED_FORM_ICL_PARTIAL"
    else:
        overall = "CLOSED_FORM_ICL_FAIL"

    verd = {
        "loop": 14,
        "overall": overall,
        "closedform": {
            "clean": cf_clean,
            "hold": cf_hold,
            "fresh": cf_fresh,
            "noise": cf_noise,
            "wrong": cf_wrong,
            "shuffle": cf_shuf,
            "english_hold": cf_en,
            "K1": mean("closedform.K1"),
            "K8": mean("closedform.K8"),
            "K16": mean("closedform.K16"),
            "K32": mean("closedform.K32"),
            "method": args.method,
        },
        "attention": {"clean": at_clean, "hold": at_hold, "fresh": at_fresh},
        "checks": checks,
        "reading": (
            "Bake in 'walks are linear maps'; context only fits W. "
            "This is the Loop3 inductive-bias lesson without the on-ring confound."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"title": "Loop14 closed-form ICL", "verdict": verd, "runs": runs,
             "config": vars(args), "elapsed": time.time() - t0},
            indent=2,
            default=str,
        )
    )
    print("\n=== LOOP14 ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
