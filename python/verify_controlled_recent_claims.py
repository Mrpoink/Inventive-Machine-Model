#!/usr/bin/env python3
"""
Adversarial re-verification of recent controlled-emb claims (L10b / L11 / L12)
plus GeometryTokenizer self-check.

Does NOT trust prior JSON alone — re-runs gates fresh.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiment_controlled_emb_loop5_twomode import apply_f, eval_pack, make_world, sample_states
from experiment_controlled_emb_loop6_forced_flip import force_mode
from experiment_controlled_emb_loop8_moe_flip import ModeMoE, scramble_check
from experiment_controlled_emb_loop10_incomplete_demos import context_split, train_pairs
from experiment_controlled_emb_loop11_uncertainty_abstain import (
    ConfidentMoE,
    eval_conf,
    train_conf,
)
from experiment_controlled_emb_loop12_english_icl_conf import (
    ICLMiddle,
    eval_icl,
    graded_confidence_study,
    mask_query_z,
    train_icl_meta,
)
from geometry_tokenizer import GeometryTokenizer


def verify_tokenizer():
    tok = GeometryTokenizer(d=32, seed=0)
    g = tok.self_check()
    # extra adversarial: synonym drawer shares addr
    a_duck = tok.word_to_addr["duck"]
    syns = [w for w, a in tok.word_to_addr.items() if a == a_duck]
    drawer_ok = len(syns) >= 2
    # scramble word strings shouldn't keep encode_text working for gibberish
    junk = tok.encode_text("xqzt plorg")
    junk_ok = all(a is None for a in junk)
    g["drawer_synonyms"] = drawer_ok
    g["unknown_rejected"] = junk_ok
    g["passes"] = bool(g["passes"] and drawer_ok and junk_ok)
    return g


def verify_sparse(n_seeds=2, epochs=40, n=12000, demo_k=32, device=None):
    device = device or torch.device("cpu")
    rows = []
    for seed in range(n_seeds):
        w0, w1 = make_world(32, 4, seed)
        x = sample_states(n, 32, 4, seed + 2)
        y = apply_f(x, w0, w1, 4)
        z = x[:, -4:].mean(-1)
        m0, m1 = z < -0.4, z > 0.4
        train_c, held_c = context_split(x, 4, seed + 7)
        rng = np.random.default_rng(seed + 30)
        pick = rng.choice(np.where(m1)[0], size=min(demo_k, int(m1.sum())), replace=False)
        m1_train_c = np.where(m1 & train_c)[0]
        pick_half = rng.choice(m1_train_c, size=min(demo_k, len(m1_train_c)), replace=False)

        def run(xa, ya):
            torch.manual_seed(seed + 17)
            mid = ModeMoE(32, 4).to(device)
            train_pairs(mid, xa, ya, epochs, seed, device, True, 4)
            mid.eval()
            with torch.no_grad():
                pred, _ = mid(torch.tensor(x, device=device))
                pred = pred.cpu().numpy()
            return pred, mid

        x0, y0 = x[m0], apply_f(x[m0], w0, w1, 4)
        pred_p, _ = run(x0, y0)
        plain = eval_pack(pred_p, x, y, w0, w1, 4, m1)["held"]["cos_c"]

        xa = np.concatenate([x0, x[pick]])
        ya = np.concatenate([y0, apply_f(x[pick], w0, w1, 4)])
        pred_s, mid = run(xa, ya)
        sparse = eval_pack(pred_s, x, y, w0, w1, 4, m1)["held"]
        scr = scramble_check(mid, x, y, m1, 4, w0, w1, device, True)

        ya_sh = ya.copy()
        rng.shuffle(ya_sh)
        pred_sh, _ = run(xa, ya_sh)
        shuf = eval_pack(pred_sh, x, y, w0, w1, 4, m1)["held"]["cos_c"]

        xw = force_mode(x0[:demo_k].copy(), 4, 1)
        yw = apply_f(x0[:demo_k], w0, w1, 4)
        pred_w, _ = run(np.concatenate([x0, xw]), np.concatenate([y0, yw]))
        wrong = eval_pack(pred_w, x, y, w0, w1, 4, m1)["held"]["cos_c"]

        xa_h = np.concatenate([x0, x[pick_half]])
        ya_h = np.concatenate([y0, apply_f(x[pick_half], w0, w1, 4)])
        pred_h, _ = run(xa_h, ya_h)
        held = eval_pack(pred_h, x, y, w0, w1, 4, m1 & held_c)["held"]["cos_c"]
        seen = eval_pack(pred_h, x, y, w0, w1, 4, m1 & train_c)["held"]["cos_c"]

        rows.append({
            "plain": plain,
            "sparse": sparse["cos_c"],
            "mm": sparse["mode_match"],
            "scr": scr["vs_m1_gold"],
            "scr_f0": scr["vs_f0"],
            "shuf": shuf,
            "wrong": wrong,
            "held_c": held,
            "seen_c": seen,
            "n_m1": int(m1.sum()),
        })

    def m(k):
        return float(np.mean([r[k] for r in rows]))

    checks = {
        "plain_stuck": m("plain") <= 0.2,
        "unlock": m("sparse") >= 0.85 and m("sparse") >= m("plain") + 0.05,
        "mode_match": m("mm") >= 0.5,
        "uses_z": m("scr") <= m("sparse") - 0.2 and m("scr_f0") >= 0.5,
        "shuffle_dead": m("shuf") <= 0.15,
        "wrong_fails": m("wrong") <= m("plain") + 0.1,
        "context_invent": m("held_c") >= 0.85 and m("held_c") >= m("seen_c") - 0.15,
        "n_ok": m("n_m1") >= 500,
    }
    return {"metrics": {k: m(k) for k in rows[0]}, "checks": checks, "passes": all(checks.values())}


def verify_uncertainty(n_seeds=2, epochs=40, n=12000, device=None):
    device = device or torch.device("cpu")
    rows = []
    for seed in range(n_seeds):
        w0, w1 = make_world(32, 4, seed)
        x = sample_states(n, 32, 4, seed + 2)
        y = apply_f(x, w0, w1, 4)
        z = x[:, -4:].mean(-1)
        m0, m1 = z < -0.4, z > 0.4
        rng = np.random.default_rng(seed + 30)
        x0, y0 = x[m0], apply_f(x[m0], w0, w1, 4)
        n_ood = min(len(x0) // 4, int(m1.sum()))
        ood = rng.choice(np.where(m1)[0], n_ood, replace=False)
        xa = np.concatenate([x0, x[ood]])
        ya = np.concatenate([y0, apply_f(x[ood], w0, w1, 4)])
        known = np.concatenate([np.ones(len(x0), np.float32), np.zeros(n_ood, np.float32)])
        torch.manual_seed(seed + 17)
        mid = ConfidentMoE(32, 4).to(device)
        train_conf(mid, xa, ya, epochs, seed, device, 4, conf_known=known)
        ev = eval_conf(mid, x, y, w0, w1, 4, m0, m1, device)
        # graded
        mid.eval()
        with torch.no_grad():
            pred, _, conf = mid(torch.tensor(x, device=device))
            pred, conf = pred.cpu().numpy(), conf.cpu().numpy()
        thr = float(conf[m0].mean() * 0.85)
        g1 = graded_confidence_study(conf, pred, y, 4, m1, thr)
        g0 = graded_confidence_study(conf, pred, y, 4, m0, thr)
        rows.append({**ev, "g1": g1, "g0": g0})

    def m(path):
        xs = []
        for r in rows:
            v = r
            for p in path.split("."):
                v = v[p]
            xs.append(float(v))
        return float(np.mean(xs))

    checks = {
        "conf_gap": m("conf_mode0") - m("conf_mode1") >= 0.2,
        "abstain_m1": m("abstain_mode1") >= 0.7,
        "keep_m0": m("abstain_mode0") <= 0.3,
        "m1_wrong": m("mode1.cos_c") <= 0.2,
        "hard_cov_m1_low": m("g1.hard_coverage") <= 0.3,
        "hard_cov_m0_high": m("g0.hard_coverage") >= 0.7,
        "soft_m1_low": m("g1.soft_weighted_cos") <= 0.25,
    }
    return {
        "metrics": {
            "conf0": m("conf_mode0"),
            "conf1": m("conf_mode1"),
            "abs1": m("abstain_mode1"),
            "m1_cos": m("mode1.cos_c"),
            "hard_cov1": m("g1.hard_coverage"),
            "hard_cov0": m("g0.hard_coverage"),
            "soft1": m("g1.soft_weighted_cos"),
        },
        "checks": checks,
        "passes": all(checks.values()),
    }


def verify_icl(n_seeds=2, epochs=50, n=12000, k_ctx=8, device=None):
    device = device or torch.device("cpu")
    rows = []
    for seed in range(n_seeds):
        w0, w1 = make_world(32, 4, seed)
        x = sample_states(n, 32, 4, seed + 2)
        y = apply_f(x, w0, w1, 4)
        z = x[:, -4:].mean(-1)
        m0, m1 = z < -0.4, z > 0.4
        rng = np.random.default_rng(seed + 30)
        icl = ICLMiddle(32).to(device)
        train_icl_meta(icl, x, w0, w1, 4, m0, epochs, seed, device, k_ctx)
        m1_idx = np.where(m1)[0]
        pick = rng.choice(m1_idx, size=min(k_ctx, len(m1_idx)), replace=False)
        qmask = m1.copy()
        qmask[pick] = False
        x_q = mask_query_z(x[qmask], 4)
        y_q = y[qmask]
        x_sup, y_sup = x[pick], apply_f(x[pick], w0, w1, 4)
        y_wrong = apply_f(force_mode(x_sup.copy(), 4, 0), w0, w1, 4)
        y_noise = rng.normal(0, 1, size=y_sup.shape).astype(np.float32)
        x0 = x[m0]
        x_sup0 = x0[rng.choice(len(x0), size=k_ctx, replace=False)]
        y_sup0 = apply_f(x_sup0, w0, w1, 4)
        rows.append({
            "wrong_mode": eval_icl(icl, x_q, y_q, x_sup0, y_sup0, 4, device)["cos_c"],
            "gorilla": eval_icl(icl, x_q, y_q, x_sup, y_sup, 4, device)["cos_c"],
            "wrong_y": eval_icl(icl, x_q, y_q, x_sup, y_wrong, 4, device)["cos_c"],
            "noise": eval_icl(icl, x_q, y_q, x_sup, y_noise, 4, device)["cos_c"],
        })

    def m(k):
        return float(np.mean([r[k] for r in rows]))

    g, w, wy, nse = m("gorilla"), m("wrong_mode"), m("wrong_y"), m("noise")
    checks = {
        "unlock": g >= 0.5 and g >= w + 0.15,
        "uses_labels_wrong_y": wy <= g - 0.2,
        "uses_labels_noise": nse <= g - 0.2,
    }
    return {"metrics": {"gorilla": g, "wrong_mode": w, "wrong_y": wy, "noise": nse}, "checks": checks, "passes": all(checks.values())}


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_controlled_recent_claims.json"),
    )
    args = ap.parse_args()
    t0 = time.time()
    device = torch.device("cpu")

    print("=== tokenizer ===", flush=True)
    tok = verify_tokenizer()
    print(tok, flush=True)

    print("=== sparse L10b ===", flush=True)
    sparse = verify_sparse(args.n_seeds, args.epochs, args.n, device=device)
    print(sparse["passes"], sparse["checks"], flush=True)

    print("=== uncertainty L11 ===", flush=True)
    unc = verify_uncertainty(args.n_seeds, args.epochs, args.n, device=device)
    print(unc["passes"], unc["checks"], flush=True)

    print("=== ICL L12 ===", flush=True)
    icl = verify_icl(args.n_seeds, max(args.epochs, 50), args.n, device=device)
    print(icl["passes"], icl["checks"], flush=True)

    blocks = {
        "geometry_tokenizer": tok,
        "sparse_demos_l10b": sparse,
        "uncertainty_l11": unc,
        "icl_l12": icl,
    }
    all_pass = all(
        (blocks[k]["passes"] if isinstance(blocks[k].get("passes"), bool) else blocks[k].get("passes"))
        for k in blocks
    )
    verd = {
        "overall": "RECENT_CLAIMS_VERIFIED" if all_pass else "RECENT_CLAIMS_BROKEN",
        "all_pass": all_pass,
        "blocks": {
            "geometry_tokenizer": tok["passes"],
            "sparse_demos": sparse["passes"],
            "uncertainty_graded": unc["passes"],
            "icl": icl["passes"],
        },
        "detail": blocks,
        "elapsed": time.time() - t0,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(verd, indent=2, default=str))
    print("\n=== VERIFY ===")
    print(json.dumps({k: verd[k] for k in ("overall", "all_pass", "blocks")}, indent=2))
    print(f"Wrote {out}")
    raise SystemExit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
