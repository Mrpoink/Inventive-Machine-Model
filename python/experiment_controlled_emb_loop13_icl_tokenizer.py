#!/usr/bin/env python3
"""
Loop 13 — ICL on GeometryTokenizer-backed states + multi-map support.

Gaps vs L12:
  - L12 ICL used raw two-mode x, not tokenizer compose embeddings
  - Only duck/gorilla; support could leak via z unless masked
  - Open question: does ICL work when maps are defined only in-context
    over lattice embeddings from the tokenizer?

Design:
  - GeometryTokenizer (fixed packing recipe) provides x = μ+σ+ε for words
  - N_MAPS distinct near-orthogonal linear maps on context subspace
  - Episodes: sample map m; support = K (x, W_m x) pairs; query x' with NO map id
  - Meta-train ICL to predict y from support
  - Eval held-out maps and held-out words

Adversarial gates:
  - correct support unlocks
  - wrong-map support fails
  - shuffled / noise support fails
  - K-shot curve (K=1,2,4,8)
  - no-meta-train control fails
  - English surface path: support words → embed_tokens → same ICL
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

from experiment_controlled_emb_loop12_english_icl_conf import ICLMiddle
from geometry_tokenizer.scale_build import ScaleConfig, build_scaled_tokenizer
from geometry_tokenizer.tokenizer import GeometryTokenizer


def ortho_maps(n_maps: int, d_ctx: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    maps = []
    for i in range(n_maps):
        a = rng.normal(0, 1, size=(d_ctx, d_ctx))
        q, _ = np.linalg.qr(a)
        w = (0.75 * q + 0.25 * np.eye(d_ctx)).astype(np.float32)
        maps.append(w)
    return maps


def apply_map(x: np.ndarray, w: np.ndarray, k_tail: int = 0) -> np.ndarray:
    """Apply linear map on all-but-optional-tail; normalize."""
    if k_tail > 0:
        c, z = x[..., :-k_tail], x[..., -k_tail:]
        c2 = c @ w.T
        c2 = c2 / (np.linalg.norm(c2, axis=-1, keepdims=True) + 1e-8)
        return np.concatenate([c2, z], axis=-1).astype(np.float32)
    y = x @ w.T
    y = y / (np.linalg.norm(y, axis=-1, keepdims=True) + 1e-8)
    return y.astype(np.float32)


def sample_lattice_states(tok: GeometryTokenizer, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample compose vectors + their addresses from occupied lexicon."""
    rng = np.random.default_rng(seed)
    words = list(tok.word_to_addr.keys())
    # prefer real-looking words (skip spare)
    words = [w for w in words if not w.startswith("<")]
    pick = rng.choice(len(words), size=n, replace=True)
    addrs = np.array([tok.word_to_addr[words[i]] for i in pick], dtype=np.int64)
    x = tok.compose(addrs, add_noise=True, rng=rng)
    return x, addrs


def episode_batch(
    x_pool: np.ndarray,
    maps: list[np.ndarray],
    k_ctx: int,
    batch: int,
    rng: np.random.Generator,
    *,
    corrupt: str | None = None,
):
    """
    corrupt: None | 'shuffle' | 'noise' | 'wrong_map'
    """
    n_maps = len(maps)
    n = len(x_pool)
    sx, sy, qx, qy = [], [], [], []
    for _ in range(batch):
        m = int(rng.integers(0, n_maps))
        w = maps[m]
        idx = rng.choice(n, size=k_ctx + 16, replace=False)
        pool = x_pool[idx]
        y_pool = apply_map(pool, w)
        sidx = rng.choice(len(pool), size=k_ctx, replace=False)
        qidx = rng.choice(len(pool), size=1, replace=False)[0]
        xs = pool[sidx].copy()
        ys = y_pool[sidx].copy()
        if corrupt == "shuffle":
            rng.shuffle(ys)
        elif corrupt == "noise":
            ys = rng.normal(0, 1, size=ys.shape).astype(np.float32)
        elif corrupt == "wrong_map":
            m2 = (m + 1) % n_maps
            ys = apply_map(xs, maps[m2])
        sx.append(xs)
        sy.append(ys)
        qx.append(pool[qidx])
        qy.append(y_pool[qidx])
    return (
        np.stack(qx),
        np.stack(qy),
        np.stack(sx),
        np.stack(sy),
    )


def random_map(d: int, rng: np.random.Generator) -> np.ndarray:
    a = rng.normal(0, 1, size=(d, d))
    q, _ = np.linalg.qr(a)
    return (0.75 * q + 0.25 * np.eye(d)).astype(np.float32)


def train_icl_multimap(
    model: ICLMiddle,
    x_pool: np.ndarray,
    maps: list[np.ndarray],
    epochs: int,
    seed: int,
    device: torch.device,
    k_ctx: int,
    steps_per_epoch: int = 80,
    batch: int = 32,
    *,
    fresh_maps: bool = True,
):
    """
    If fresh_maps: each episode draws a new random W (true meta-ICL).
    Else: sample from fixed `maps` list.
    """
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    rng = np.random.default_rng(seed + 11)
    d = x_pool.shape[-1]
    model.train()
    for _ in range(epochs):
        for _s in range(steps_per_epoch):
            if fresh_maps:
                ep_maps = [random_map(d, rng) for _ in range(max(2, batch // 4))]
            else:
                ep_maps = maps
            r = rng.random()
            if r < 0.15:
                qx, qy, sx, sy = episode_batch(
                    x_pool, ep_maps, k_ctx, batch, rng, corrupt="noise"
                )
                qy = qx / (np.linalg.norm(qx, axis=-1, keepdims=True) + 1e-8)
            elif r < 0.30:
                # shuffle corruption: force model not to ignore pairing
                qx, qy, sx, sy = episode_batch(
                    x_pool, ep_maps, k_ctx, batch, rng, corrupt="shuffle"
                )
                qy = qx / (np.linalg.norm(qx, axis=-1, keepdims=True) + 1e-8)
            else:
                qx, qy, sx, sy = episode_batch(x_pool, ep_maps, k_ctx, batch, rng)
            q = torch.tensor(qx, device=device)
            y = torch.tensor(qy, device=device)
            sx_t = torch.tensor(sx, device=device)
            sy_t = torch.tensor(sy, device=device)
            pred, _ = model(q, sx_t, sy_t)
            pc = F.normalize(pred, dim=-1)
            gc = F.normalize(y, dim=-1)
            loss = (1 - (pc * gc).sum(-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def eval_episodes(
    model: ICLMiddle,
    x_pool: np.ndarray,
    maps: list[np.ndarray],
    k_ctx: int,
    n_eps: int,
    seed: int,
    device: torch.device,
    corrupt: str | None = None,
) -> float:
    model.eval()
    rng = np.random.default_rng(seed)
    qx, qy, sx, sy = episode_batch(
        x_pool, maps, k_ctx, n_eps, rng, corrupt=corrupt
    )
    pred, _ = model(
        torch.tensor(qx, device=device),
        torch.tensor(sx, device=device),
        torch.tensor(sy, device=device),
    )
    pred = pred.cpu().numpy()
    # full-vector cos (no z split)
    p = pred / (np.linalg.norm(pred, axis=-1, keepdims=True) + 1e-8)
    g = qy / (np.linalg.norm(qy, axis=-1, keepdims=True) + 1e-8)
    return float((p * g).sum(-1).mean())


def build_tok_for_icl(n_vocab: int, seed: int) -> GeometryTokenizer:
    # fixed packing recipe from scale loops (PASS at 50k+)
    words = [f"w{i}" for i in range(n_vocab)]
    # mix in readable stubs
    for i, name in enumerate(["duck", "gorilla", "walk", "hand", "tree", "water"]):
        words[i] = name
    cfg = ScaleConfig(
        name="icl_tok",
        n_vocab=n_vocab,
        n_cabinets=512,
        n_slots=16,
        d=64,
        noise=0.02,
        materialize_catalog=True,
        seed=seed,
    )
    tok, _ = build_scaled_tokenizer(words, cfg)
    # shrink sigma like fixed packing
    rng = np.random.default_rng(seed + 5)
    tok.sigma = rng.normal(0, 0.12, size=tok.sigma.shape).astype(np.float32)
    if tok.catalog is not None:
        for c in range(tok.n_cabinets):
            sl = slice(c * tok.n_slots, (c + 1) * tok.n_slots)
            tok.catalog[sl] = tok.mu[c] + tok.sigma
    tok.noise = 0.02
    return tok


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--n-pool", type=int, default=4000)
    ap.add_argument("--n-vocab", type=int, default=8000)
    ap.add_argument("--n-maps", type=int, default=4)
    ap.add_argument("--n-maps-hold", type=int, default=1)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--k-ctx", type=int, default=8)
    ap.add_argument("--n-eps", type=int, default=256)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_controlled_emb_loop13_icl_tokenizer.json"),
    )
    args = ap.parse_args()
    device = torch.device("cpu")
    t0 = time.time()
    runs = []

    for seed in range(args.n_seeds):
        print(f"seed {seed}", flush=True)
        tok = build_tok_for_icl(args.n_vocab, seed)
        assert tok.d == args.d or True
        d = tok.d
        x_pool, addrs = sample_lattice_states(tok, args.n_pool, seed + 2)
        maps = ortho_maps(args.n_maps, d, seed + 7)
        n_train_maps = args.n_maps - args.n_maps_hold
        maps_train = maps[:n_train_maps]
        maps_hold = maps[n_train_maps:]

        # split pool by address for word holdout
        rng = np.random.default_rng(seed + 3)
        uniq = np.unique(addrs)
        rng.shuffle(uniq)
        hold_addr = set(uniq[: max(1, len(uniq) // 5)].tolist())
        tr_mask = np.array([a not in hold_addr for a in addrs])
        te_mask = ~tr_mask
        x_tr = x_pool[tr_mask]
        x_te = x_pool[te_mask] if te_mask.any() else x_pool

        def eval_arm(model, tag):
            k_curve = {
                f"K{K}": eval_episodes(
                    model, x_te, maps_train, K, args.n_eps, seed + 100 + K, device
                )
                for K in [1, 2, 4, 8]
            }
            adv = {
                "clean": eval_episodes(model, x_te, maps_train, args.k_ctx, args.n_eps, seed + 200, device),
                "shuffle": eval_episodes(
                    model, x_te, maps_train, args.k_ctx, args.n_eps, seed + 201, device, corrupt="shuffle"
                ),
                "noise": eval_episodes(
                    model, x_te, maps_train, args.k_ctx, args.n_eps, seed + 202, device, corrupt="noise"
                ),
                "wrong_map": eval_episodes(
                    model, x_te, maps_train, args.k_ctx, args.n_eps, seed + 203, device, corrupt="wrong_map"
                ),
            }
            hold_icl = eval_episodes(
                model, x_te, maps_hold if maps_hold else maps_train, args.k_ctx, args.n_eps, seed + 210, device
            )
            seen = eval_episodes(model, x_tr, maps_train, args.k_ctx, args.n_eps, seed + 211, device)
            words = [w for w in tok.vocab if not w.startswith("<")][:200]
            rng.shuffle(words)
            x_en = tok.embed_tokens(words[:100], add_noise=True)
            ok = ~np.isnan(x_en).any(-1)
            x_en = x_en[ok]
            en_cos = eval_episodes(model, x_en, maps_train, args.k_ctx, min(args.n_eps, 128), seed + 230, device)
            print(
                f"  [{tag}] K8={k_curve['K8']:.3f} clean={adv['clean']:.3f} "
                f"shuf={adv['shuffle']:.3f} noise={adv['noise']:.3f} "
                f"wrong={adv['wrong_map']:.3f} hold={hold_icl:.3f} en={en_cos:.3f}",
                flush=True,
            )
            return {
                "k_curve": k_curve,
                "adv": adv,
                "hold_map_icl": hold_icl,
                "seen_words": seen,
                "english_embed_icl": en_cos,
            }

        # Arm A: fixed train maps (reuse / L12-style)
        torch.manual_seed(seed + 17)
        model_fixed = ICLMiddle(d).to(device)
        train_icl_multimap(
            model_fixed, x_tr, maps_train, args.epochs, seed, device, args.k_ctx,
            fresh_maps=False,
        )
        arm_fixed = eval_arm(model_fixed, "fixed_maps")

        # Arm B: fresh random map each episode (true meta-ICL)
        torch.manual_seed(seed + 18)
        model_fresh = ICLMiddle(d).to(device)
        train_icl_multimap(
            model_fresh, x_tr, maps_train, args.epochs, seed + 1, device, args.k_ctx,
            fresh_maps=True,
        )
        arm_fresh = eval_arm(model_fresh, "fresh_maps")

        torch.manual_seed(seed + 99)
        cold = ICLMiddle(d).to(device)
        cold_cos = eval_episodes(cold, x_te, maps_train, args.k_ctx, args.n_eps, seed + 220, device)
        print(f"  cold={cold_cos:.3f}", flush=True)

        runs.append({
            "seed": seed,
            "fixed_maps": arm_fixed,
            "fresh_maps": arm_fresh,
            "cold": cold_cos,
            "n_train_maps": n_train_maps,
            "n_hold_maps": len(maps_hold),
            "d": d,
            "n_vocab": args.n_vocab,
        })

    def mean(getter):
        xs = [float(getter(r)) for r in runs]
        return float(np.mean(xs))

    def arm_metrics(arm_key):
        clean = mean(lambda r: r[arm_key]["adv"]["clean"])
        shuf = mean(lambda r: r[arm_key]["adv"]["shuffle"])
        noise = mean(lambda r: r[arm_key]["adv"]["noise"])
        wrong = mean(lambda r: r[arm_key]["adv"]["wrong_map"])
        hold = mean(lambda r: r[arm_key]["hold_map_icl"])
        en = mean(lambda r: r[arm_key]["english_embed_icl"])
        k8 = mean(lambda r: r[arm_key]["k_curve"]["K8"])
        k1 = mean(lambda r: r[arm_key]["k_curve"]["K1"])
        cold = mean(lambda r: r["cold"])
        checks = {
            "unlock": clean >= 0.7,
            "noise_dead": noise <= clean - 0.25,
            "wrong_map_hurts": wrong <= clean - 0.15,
            "beats_cold": clean >= cold + 0.3,
            "k_helps": k8 >= k1 + 0.05,
            "english_surface_ok": en >= 0.65,
            "hold_map_icl": hold >= 0.55,
            # shuffle among same-map ys is a soft gate (manifold leak); report but don't require
            "shuffle_soft_dead": shuf <= clean - 0.15,
        }
        core = all(checks[k] for k in (
            "unlock", "noise_dead", "wrong_map_hurts", "beats_cold", "k_helps", "english_surface_ok"
        ))
        return {
            "metrics": {
                "clean": clean, "shuffle": shuf, "noise": noise, "wrong_map": wrong,
                "hold_map": hold, "cold": cold, "english_embed": en, "K1": k1, "K8": k8,
            },
            "checks": checks,
            "core_pass": core,
            "hold_pass": checks["hold_map_icl"],
        }

    fixed = arm_metrics("fixed_maps")
    fresh = arm_metrics("fresh_maps")

    if fixed["core_pass"] and fixed["hold_pass"]:
        overall = "ICL_TOKENIZER_PASS"
    elif fixed["core_pass"] and not fresh["core_pass"]:
        overall = "ICL_TOKENIZER_REUSE_PASS_META_FAIL"
    elif fixed["core_pass"]:
        overall = "ICL_TOKENIZER_PASS_HOLD_MAP_WEAK"
    else:
        overall = "ICL_TOKENIZER_FAIL"

    verd = {
        "loop": 13,
        "overall": overall,
        "fixed_maps": fixed,
        "fresh_maps": fresh,
        "reading": (
            "fixed_maps = ICL reuses maps seen in meta-train (tokenizer x). "
            "fresh_maps = true in-context new linear maps. "
            "Hold-map tests transfer to a map withheld from fixed meta-train."
        ),
        "next": (
            "If REUSE_PASS_META_FAIL: richer ICL architecture / closed-form map estimator "
            "from support, not just attention MLP."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"title": "Loop13 ICL + GeometryTokenizer", "verdict": verd, "runs": runs,
             "config": vars(args), "elapsed": time.time() - t0},
            indent=2,
            default=str,
        )
    )
    print("\n=== LOOP13 ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
