#!/usr/bin/env python3
"""
Adversarial re-verify OPEN_ENGLISH_WALKS_PASS.

Fresh seeds + extra traps beyond the original experiment:
  - assignment RT / factorized
  - all ≫ half held; half+ICL ≫ half; all≈ICL (not night/day)
  - ICL noise demos dead
  - ICL wrong-walk demos (demos from a different held walk) hurt
  - shuffle middle dead
  - permute walk labels in train → held should collapse for all_walks
  - transformer still weak on emb_cos (sanity: task needs geometry bias)
  - inference-time token registration: alone does NOT unlock half;
    register + closed-form ICL on the new surface does
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiment_controlled_emb_loop13_icl_tokenizer import apply_map, ortho_maps
from experiment_controlled_emb_loop14_icl_closedform import predict_closedform
from experiment_open_english_walks_compare import (
    EmbMiddle,
    TinyTransformerLM,
    build_open_english_tokenizer,
    eval_middle_cos,
    eval_transformer,
    make_dataset,
    train_middle,
    train_transformer,
)


def icl_held_leave_one_out(x, y, wids, idx, k_icl, seed, held_walks, *, corrupt=None):
    rng = np.random.default_rng(seed)
    demos = {w: [] for w in held_walks}
    for i in idx:
        demos[int(wids[i])].append((x[i], y[i], i))
    preds, golds = [], []
    for i in idx:
        wid = int(wids[i])
        pool = [p for p in demos[wid] if p[2] != i]
        if len(pool) < k_icl:
            continue
        ch = rng.choice(len(pool), size=k_icl, replace=False)
        xs = np.stack([pool[j][0] for j in ch])
        ys = np.stack([pool[j][1] for j in ch])
        if corrupt == "noise":
            ys = rng.normal(0, 1, size=ys.shape).astype(np.float32)
        elif corrupt == "wrong_walk":
            # steal demos from another held walk
            others = [w for w in held_walks if w != wid and len(demos[w]) >= k_icl]
            if not others:
                continue
            w2 = int(rng.choice(others))
            pool2 = demos[w2]
            ch2 = rng.choice(len(pool2), size=k_icl, replace=False)
            xs = np.stack([pool2[j][0] for j in ch2])
            ys = np.stack([pool2[j][1] for j in ch2])
        preds.append(predict_closedform(x[i], xs, ys, method="procrustes"))
        golds.append(y[i])
    if not preds:
        return float("nan")
    pred, gold = np.stack(preds), np.stack(golds)
    p = pred / (np.linalg.norm(pred, axis=-1, keepdims=True) + 1e-8)
    g = gold / (np.linalg.norm(gold, axis=-1, keepdims=True) + 1e-8)
    return float((p * g).sum(-1).mean())


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--n-vocab", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--k-icl", type=int, default=32)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_open_english_walks.json"),
    )
    args = ap.parse_args()
    device = torch.device("cpu")
    t0 = time.time()
    rows = []

    for seed in range(args.n_seeds):
        print(f"seed {seed}", flush=True)
        tok, ameta = build_open_english_tokenizer(
            Path(args.words), args.n_vocab, 256, 16, 64, seed
        )
        n_walks = 8
        maps = ortho_maps(n_walks, 64, seed + 7)
        all_w = set(range(n_walks))
        train_w = set(range(0, n_walks, 2))
        held_w = all_w - train_w

        x, y, wid, tid, ntid, w2i, _ = make_dataset(
            tok, maps, 10000 + 2500, seed + 2, walk_allow=all_w
        )
        rng = np.random.default_rng(seed + 3)
        perm = rng.permutation(len(x))
        tr, te = perm[:10000], perm[10000:12500]
        tr_half = tr[np.isin(wid[tr], list(train_w))]
        te_seen = te[np.isin(wid[te], list(train_w))]
        te_held = te[np.isin(wid[te], list(held_w))]

        torch.manual_seed(seed + 17)
        m_all = EmbMiddle(64).to(device)
        train_middle(m_all, x[tr], y[tr], args.epochs, seed, device)
        all_held = eval_middle_cos(m_all, x[te_held], y[te_held], device)
        all_ov = eval_middle_cos(m_all, x[te], y[te], device)

        torch.manual_seed(seed + 18)
        m_half = EmbMiddle(64).to(device)
        train_middle(m_half, x[tr_half], y[tr_half], args.epochs, seed, device)
        half_held = eval_middle_cos(m_half, x[te_held], y[te_held], device)
        half_seen = eval_middle_cos(m_half, x[te_seen], y[te_seen], device)

        icl_held = icl_held_leave_one_out(
            x, y, wid, te_held, args.k_icl, seed + 99, held_w
        )
        icl_noise = icl_held_leave_one_out(
            x, y, wid, te_held, args.k_icl, seed + 100, held_w, corrupt="noise"
        )
        icl_wrong = icl_held_leave_one_out(
            x, y, wid, te_held, args.k_icl, seed + 101, held_w, corrupt="wrong_walk"
        )
        half_icl_ov = (half_seen * len(te_seen) + icl_held * len(te_held)) / max(
            1, len(te_seen) + len(te_held)
        )

        # shuffle
        y_sh = y[tr].copy()
        rng.shuffle(y_sh)
        torch.manual_seed(seed + 22)
        m_sh = EmbMiddle(64).to(device)
        train_middle(m_sh, x[tr], y_sh, max(5, args.epochs // 3), seed, device)
        shuf = eval_middle_cos(m_sh, x[te], y[te], device)

        y_perm = np.stack([
            apply_map(x[i : i + 1], maps[(int(wid[i]) + 1) % n_walks])[0] for i in tr
        ])
        torch.manual_seed(seed + 23)
        m_perm = EmbMiddle(64).to(device)
        train_middle(m_perm, x[tr], y_perm, args.epochs, seed, device)
        perm_held = eval_middle_cos(m_perm, x[te_held], y[te_held], device)

        # transformer half held
        torch.manual_seed(seed + 21)
        tf = TinyTransformerLM(len(w2i), 64).to(device)
        train_transformer(tf, tid[tr_half], ntid[tr_half], y[tr_half], args.epochs, seed, device)
        tf_held = eval_transformer(tf, tid[te_held], ntid[te_held], y[te_held], device)

        # --- inference-time token registration (same μ/σ, no middle retrain) ---
        # Register new surfaces on held-walk addresses; encode OK; half alone still weak;
        # closed-form ICL on the new surface recovers.
        n_reg = min(64, len(te_held))
        xs_new, ys_new, reg_hits = [], [], []
        for t in range(n_reg):
            ii = int(te_held[t])
            aa = int(tok.encode_vec(x[ii], method="factorized"))
            cc, ss = tok.split_addr(aa)
            name = f"session_tok_{seed}_{t}_{aa}"
            tok.add_word(name, cc, ss, canonical=False)
            xn = tok.embed_tokens([name], add_noise=True)[0]
            reg_hits.append(int(tok.encode_vec(xn, method="factorized")) == aa)
            xs_new.append(xn)
            ys_new.append(apply_map(xn[None, :], maps[int(wid[ii])])[0])
        xs_new = np.stack(xs_new)
        ys_new = np.stack(ys_new)
        reg_rt = float(np.mean(reg_hits))
        half_on_new = eval_middle_cos(m_half, xs_new, ys_new, device)
        # invent: prefer unused (c,s); else any on-manifold invent still encodes
        occ = set(tok.word_to_addr.values())
        invent_rt = False
        free = None
        for a_try in range(tok.n_addr - 1, -1, -1):
            if a_try not in occ:
                free = a_try
                break
        if free is None:
            free = int(tok.n_addr - 1)
        c_inv, s_inv = tok.split_addr(free)
        invent_name = f"invent_{seed}_{free}"
        if invent_name not in tok.word_to_addr:
            tok.add_word(invent_name, c_inv, s_inv, canonical=True)
        x_inv = tok.compose(free, add_noise=True, rng=rng)
        invent_rt = int(tok.encode_vec(x_inv, method="factorized")) == free
        # ICL on first new surface with same-walk demos
        i0 = int(te_held[0])
        demos = [
            (x[j], y[j])
            for j in te_held
            if int(wid[j]) == int(wid[i0]) and j != i0
        ]
        if len(demos) >= args.k_icl:
            preds, golds = [], []
            for t in range(n_reg):
                ii = int(te_held[t])
                pool = [
                    (x[j], y[j])
                    for j in te_held
                    if int(wid[j]) == int(wid[ii]) and j != ii
                ]
                if len(pool) < args.k_icl:
                    continue
                ch = rng.choice(len(pool), size=args.k_icl, replace=False)
                xs_d = np.stack([pool[j][0] for j in ch])
                ys_d = np.stack([pool[j][1] for j in ch])
                preds.append(predict_closedform(xs_new[t], xs_d, ys_d, method="procrustes"))
                golds.append(ys_new[t])
            if preds:
                pred, gold = np.stack(preds), np.stack(golds)
                p = pred / (np.linalg.norm(pred, axis=-1, keepdims=True) + 1e-8)
                g = gold / (np.linalg.norm(gold, axis=-1, keepdims=True) + 1e-8)
                reg_icl = float((p * g).sum(-1).mean())
            else:
                reg_icl = float("nan")
        else:
            reg_icl = float("nan")

        row = {
            "assignment_rt": ameta["roundtrip_factorized"],
            "all_held": all_held,
            "all_overall": all_ov,
            "half_held": half_held,
            "half_seen": half_seen,
            "icl_held": icl_held,
            "icl_noise": icl_noise,
            "icl_wrong_walk": icl_wrong,
            "half_icl_overall": half_icl_ov,
            "shuffle": shuf,
            "perm_walk_held": perm_held,
            "tf_half_held_emb": tf_held["emb_cos"],
            "tf_half_held_tok": tf_held["token_acc"],
            "reg_rt": float(reg_rt),
            "invent_rt": float(invent_rt),
            "half_on_new_token": half_on_new,
            "reg_plus_icl": reg_icl,
        }
        rows.append(row)
        print(
            f"  all_h={all_held:.3f} half_h={half_held:.3f} icl_h={icl_held:.3f} "
            f"noise={icl_noise:.3f} wrong={icl_wrong:.3f} perm={perm_held:.3f} "
            f"tf={tf_held['emb_cos']:.3f} reg_rt={reg_rt} half_new={half_on_new:.3f} "
            f"reg+icl={reg_icl:.3f}",
            flush=True,
        )

    def m(k):
        return float(np.mean([r[k] for r in rows]))

    metrics = {k: m(k) for k in rows[0]}
    gap_all_half = metrics["all_held"] - metrics["half_held"]
    gap_icl_half = metrics["icl_held"] - metrics["half_held"]
    gap_all_icl = metrics["all_held"] - metrics["icl_held"]

    checks = {
        "assignment_ok": metrics["assignment_rt"] >= 0.95,
        "all_beats_half": gap_all_half >= 0.15,
        "icl_beats_half": gap_icl_half >= 0.15,
        "icl_near_all": gap_all_icl <= 0.25,
        "expected_order": (
            metrics["all_held"] + 0.05 >= metrics["icl_held"]
            and metrics["icl_held"] >= metrics["half_held"] + 0.15
        ),
        "icl_noise_dead": metrics["icl_noise"] <= 0.35,
        "icl_wrong_walk_hurts": metrics["icl_wrong_walk"] <= metrics["icl_held"] - 0.25,
        "shuffle_dead": metrics["shuffle"] <= 0.25,
        "perm_walk_hurts": metrics["perm_walk_held"] <= metrics["all_held"] - 0.3,
        "tf_weak_on_held": metrics["tf_half_held_emb"] <= 0.35,
        # registration: encode works; alone does not unlock half; +ICL does
        "reg_encode_ok": metrics["reg_rt"] >= 0.95 and metrics["invent_rt"] >= 1.0,
        "reg_alone_no_help": metrics["half_on_new_token"] <= metrics["half_held"] + 0.15,
        "reg_plus_icl_helps": metrics["reg_plus_icl"] >= 0.55,
    }
    verified = all(checks.values())
    verd = {
        "overall": "OPEN_ENGLISH_WALKS_VERIFIED" if verified else "OPEN_ENGLISH_WALKS_SPURIOUS_OR_FAIL",
        "verified": verified,
        "metrics": metrics,
        "deltas": {
            "all_minus_half": gap_all_half,
            "icl_minus_half": gap_icl_half,
            "all_minus_icl": gap_all_icl,
        },
        "checks": checks,
        "n_seeds": args.n_seeds,
        "elapsed": time.time() - t0,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"title": "Verify open English walks", "verdict": verd, "runs": rows}, indent=2))
    print("\n=== VERIFY OPEN EN WALKS ===")
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")
    raise SystemExit(0 if verified else 1)


if __name__ == "__main__":
    main()
