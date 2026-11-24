#!/usr/bin/env python3
"""
Fresh adversarial re-verification of Loop14 CLOSED_FORM_ICL_PASS.

Does not trust prior JSON. Extra stress beyond Loop14:
  - held-out map + held-out words
  - fresh maps
  - noise / wrong-map / shuffle
  - support K ablation
  - identity support (y=x) must not unlock a non-identity gold map
  - mismatched d-scale / constant support must fail
  - beats attention on hold/fresh
  - seed stability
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
from experiment_controlled_emb_loop14_icl_closedform import (
    eval_closedform_episodes,
    predict_closedform,
)


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--k-ctx", type=int, default=32)
    ap.add_argument("--n-eps", type=int, default=320)
    ap.add_argument("--epochs-attn", type=int, default=25)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_loop14_closedform_icl.json"),
    )
    args = ap.parse_args()
    device = torch.device("cpu")
    t0 = time.time()
    rows = []

    for seed in range(args.n_seeds):
        print(f"seed {seed}", flush=True)
        tok = build_tok_for_icl(8000, seed)
        d = tok.d
        x_pool, addrs = sample_lattice_states(tok, 4000, seed + 2)
        maps = ortho_maps(5, d, seed + 7)
        maps_train, maps_hold = maps[:4], maps[4:]
        rng = np.random.default_rng(seed + 3)
        uniq = np.unique(addrs)
        rng.shuffle(uniq)
        hold_addr = set(uniq[: max(1, len(uniq) // 5)].tolist())
        tr = np.array([a not in hold_addr for a in addrs])
        te = ~tr
        x_tr, x_te = x_pool[tr], x_pool[te] if te.any() else x_pool

        meth = "procrustes"
        cf = {
            "clean": eval_closedform_episodes(
                x_te, maps_train, args.k_ctx, args.n_eps, seed + 10, method=meth
            ),
            "hold": eval_closedform_episodes(
                x_te, maps_hold, args.k_ctx, args.n_eps, seed + 11, method=meth
            ),
            "fresh": eval_closedform_episodes(
                x_te, maps_train, args.k_ctx, args.n_eps, seed + 12,
                fresh_each=True, method=meth,
            ),
            "noise": eval_closedform_episodes(
                x_te, maps_train, args.k_ctx, args.n_eps, seed + 13,
                corrupt="noise", method=meth,
            ),
            "wrong": eval_closedform_episodes(
                x_te, maps_train, args.k_ctx, args.n_eps, seed + 14,
                corrupt="wrong_map", method=meth,
            ),
            "shuffle": eval_closedform_episodes(
                x_te, maps_train, args.k_ctx, args.n_eps, seed + 15,
                corrupt="shuffle", method=meth,
            ),
        }
        # identity support: y=x should not match a rotated gold map
        rng2 = np.random.default_rng(seed + 20)
        qx, qy, sx, _ = episode_batch(x_te, maps_hold, args.k_ctx, args.n_eps, rng2)
        sy_id = sx.copy()  # identity demos
        pred_id = predict_closedform(qx, sx, sy_id, method=meth)
        p = pred_id / (np.linalg.norm(pred_id, axis=-1, keepdims=True) + 1e-8)
        g = qy / (np.linalg.norm(qy, axis=-1, keepdims=True) + 1e-8)
        cf["identity_support"] = float((p * g).sum(-1).mean())

        # constant junk support
        sy_c = np.ones_like(sx)
        pred_c = predict_closedform(qx, sx, sy_c, method=meth)
        p = pred_c / (np.linalg.norm(pred_c, axis=-1, keepdims=True) + 1e-8)
        cf["const_support"] = float((p * g).sum(-1).mean())

        for K in [8, 16, 32]:
            cf[f"K{K}"] = eval_closedform_episodes(
                x_te, maps_hold, K, args.n_eps, seed + 30 + K, method=meth
            )

        # attention baseline
        torch.manual_seed(seed + 17)
        attn = ICLMiddle(d).to(device)
        train_icl_multimap(
            attn, x_tr, maps_train, args.epochs_attn, seed, device, min(8, args.k_ctx),
            fresh_maps=False,
        )
        at = {
            "clean": eval_episodes(attn, x_te, maps_train, 8, args.n_eps, seed + 40, device),
            "hold": eval_episodes(attn, x_te, maps_hold, 8, args.n_eps, seed + 41, device),
            "fresh": eval_episodes(
                attn,
                x_te,
                [random_map(d, np.random.default_rng(seed + 500 + i)) for i in range(16)],
                8,
                args.n_eps,
                seed + 42,
                device,
            ),
        }
        print(
            f"  CF hold={cf['hold']:.3f} fresh={cf['fresh']:.3f} "
            f"id={cf['identity_support']:.3f} noise={cf['noise']:.3f} | "
            f"ATN hold={at['hold']:.3f}",
            flush=True,
        )
        rows.append({"seed": seed, "cf": cf, "attn": at})

    def m(path):
        xs = []
        for r in rows:
            v = r
            for p in path.split("."):
                v = v[p]
            xs.append(float(v))
        return float(np.mean(xs))

    metrics = {
        "cf_clean": m("cf.clean"),
        "cf_hold": m("cf.hold"),
        "cf_fresh": m("cf.fresh"),
        "cf_noise": m("cf.noise"),
        "cf_wrong": m("cf.wrong"),
        "cf_shuffle": m("cf.shuffle"),
        "cf_identity_support": m("cf.identity_support"),
        "cf_const_support": m("cf.const_support"),
        "cf_K8_hold": m("cf.K8"),
        "cf_K16_hold": m("cf.K16"),
        "cf_K32_hold": m("cf.K32"),
        "attn_hold": m("attn.hold"),
        "attn_fresh": m("attn.fresh"),
        "attn_clean": m("attn.clean"),
    }
    checks = {
        "unlock": metrics["cf_clean"] >= 0.85,
        "hold": metrics["cf_hold"] >= 0.85,
        "fresh": metrics["cf_fresh"] >= 0.85,
        "transfer_parity": (
            abs(metrics["cf_hold"] - metrics["cf_clean"]) <= 0.08
            and abs(metrics["cf_fresh"] - metrics["cf_clean"]) <= 0.08
        ),
        "noise_dead": metrics["cf_noise"] <= metrics["cf_clean"] - 0.4,
        "wrong_dead": metrics["cf_wrong"] <= 0.4,
        "shuffle_dead": metrics["cf_shuffle"] <= metrics["cf_clean"] - 0.4,
        "identity_not_gold": metrics["cf_identity_support"] <= 0.5,
        "const_not_gold": metrics["cf_const_support"] <= 0.5,
        "beats_attn_hold": metrics["cf_hold"] >= metrics["attn_hold"] + 0.3,
        "beats_attn_fresh": metrics["cf_fresh"] >= metrics["attn_fresh"] + 0.3,
        "k_helps": metrics["cf_K32_hold"] >= metrics["cf_K8_hold"] + 0.2,
    }
    verified = all(checks.values())
    verd = {
        "overall": "CLOSED_FORM_ICL_VERIFIED" if verified else "CLOSED_FORM_ICL_SPURIOUS_OR_FAIL",
        "verified": verified,
        "metrics": metrics,
        "checks": checks,
        "n_seeds": args.n_seeds,
        "k_ctx": args.k_ctx,
        "elapsed": time.time() - t0,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"title": "Verify Loop14 closed-form ICL", "verdict": verd, "runs": rows}, indent=2))
    print("\n=== VERIFY L14 ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")
    raise SystemExit(0 if verified else 1)


if __name__ == "__main__":
    main()
