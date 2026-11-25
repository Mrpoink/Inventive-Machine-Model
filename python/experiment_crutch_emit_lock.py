#!/usr/bin/env python3
"""
Crutch 1 — law+rebuild emit lock options (IMM-37).

Five mechanisms. Winner = best PASS by t1_addr (then t4); else NONE.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiment_constrained_emit_multistep import (
    free_snap_rollout,
    gold_rollout,
    snap_rebuild,
)
from experiment_emit_xprime_vs_lawid import (
    LAWS,
    CatalogEmitA,
    acc,
    apply_rebuild,
    build_word_table,
    catalog_matrix,
    encode_cs,
    make_law_batch,
    make_parent,
    pick_device,
    predict_addr,
    rebuild_tok,
    sample_addrs,
    train_emit_addr,
    word_ids_for_addrs,
)
from experiment_open_english_walks_compare import (
    EmbMiddle,
    build_open_english_tokenizer,
    train_middle,
)

MECHS = (
    "hard_law_rebuild",
    "soft_mix_snap_emit",
    "free_yhat_nn_snap",
    "law_id_table_emit",
    "procrustes_free_emit",
)

WIN_GATES = {
    "t1_addr": (">=", 0.90),
    "t4_addr": (">=", 0.75),
    "zero_addr": ("<=", 0.08),
    "shuffle_addr": ("<=", 0.20),
}


def check_gate(op: str, val: float, thr: float) -> bool:
    if op == ">=":
        return float(val) >= thr
    if op == "<=":
        return float(val) <= thr
    raise ValueError(op)


def soft_mix_rebuild(
    tok,
    parent,
    x0: np.ndarray,
    law_id: np.ndarray,
    T: int,
    middle: EmbMiddle,
    device: torch.device,
    temp: float = 0.5,
):
    """Soft energy mix over all laws each step (NO gold-k), then snap.

    Energy = −||ŷ − L_k(x)||; mix weights from softmax; snap to lattice.
    law_id is unused for weighting (kept for API symmetry).
    """
    del law_id
    x = x0
    a = None
    n_laws = len(LAWS)
    for _ in range(T):
        with torch.no_grad():
            yhat = middle(torch.tensor(x, device=device)).cpu().numpy().astype(np.float32)
        cand = []
        energies = []
        dummy = np.zeros(len(x), dtype=np.int64)
        for k in range(n_laws):
            xk, ak, _, _, _ = apply_rebuild(
                tok, parent, x, dummy, law_force=np.full(len(x), k, dtype=np.int64)
            )
            cand.append((xk, ak))
            # lower distance → higher energy
            d = np.linalg.norm(yhat - xk, axis=1)
            energies.append(-d)
        E = np.stack(energies, axis=1) / temp
        E = E - E.max(axis=1, keepdims=True)
        w = np.exp(E)
        w = w / (w.sum(axis=1, keepdims=True) + 1e-12)
        x_mix = np.zeros_like(x)
        for k in range(n_laws):
            x_mix += (w[:, k : k + 1].astype(np.float32)) * cand[k][0]
        x, a = snap_rebuild(tok, x_mix)
    assert a is not None
    return x, a


def procrustes_map(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Orthogonal Procrustes: find R minimizing ||XR - Y||."""
    A = X.T @ Y
    U, _, Vt = np.linalg.svd(A, full_matrices=False)
    R = U @ Vt
    return R.astype(np.float32)


def law_id_table_step(tok, parent, x0, law_id, T):
    """Skip geometry: encode → apply L on (c,s) integers → catalog addr (no x rebuild emit)."""
    a, c, s = encode_cs(tok, x0)
    for _ in range(T):
        # apply_rebuild for gold addresses only
        _, a, c, s, _ = apply_rebuild(tok, parent, rebuild_tok(tok, c, s), law_id)
    return rebuild_tok(tok, c, s), a


def run_seed(seed: int, args, device: torch.device) -> dict:
    rng = np.random.default_rng(seed)
    tok, _ = build_open_english_tokenizer(
        Path(args.words), args.n_vocab, args.n_cabinets, args.n_slots, args.d, seed
    )
    mu0, sig0 = tok.mu.copy(), tok.sigma.copy()
    parent = make_parent(tok.n_cabinets)
    words, w2i = build_word_table(tok)
    catalog = catalog_matrix(tok)

    n_duck = int(tok.n_cabinets * 0.75)
    ducks = np.arange(0, n_duck)
    train_slots = np.arange(0, max(1, tok.n_slots - 4))
    x_tr, law_tr, yaddr_tr, y_tr = make_law_batch(
        tok, ducks, train_slots, args.n_per_law, parent, rng
    )

    torch.manual_seed(seed)
    middle = EmbMiddle(tok.d, hidden=256).to(device)
    train_middle(middle, x_tr, y_tr, args.epochs_middle, seed, device)
    with torch.no_grad():
        yhat_tr = middle(torch.tensor(x_tr, device=device)).cpu().numpy().astype(np.float32)
    yhat_snap_tr, _ = snap_rebuild(tok, yhat_tr)
    train_x = np.concatenate([y_tr, yhat_snap_tr], axis=0)
    train_law = np.concatenate([law_tr, law_tr], axis=0)
    train_addr = np.concatenate([yaddr_tr, yaddr_tr], axis=0)

    torch.manual_seed(seed + 1)
    emit = CatalogEmitA(tok.d, catalog).to(device)
    train_emit_addr(emit, train_x, train_law, train_addr, args.epochs_emit, seed + 1, device, use_law=False)

    plus1 = LAWS.index("plus1")
    x0, _, _, _ = sample_addrs(tok, ducks, train_slots, args.n_eval, rng)
    lid = np.full(len(x0), plus1, dtype=np.int64)

    # gold rollouts
    x1, a1 = gold_rollout(tok, parent, x0, lid, 1)
    x4, a4 = gold_rollout(tok, parent, x0, lid, 4)

    arms = {}

    # 1 hard_law_rebuild
    pred1 = predict_addr(emit, x1, lid, device, False)
    pred4 = predict_addr(emit, x4, lid, device, False)
    z = np.zeros_like(x1)
    x_sh = x1.copy()
    rng.shuffle(x_sh)
    arms["hard_law_rebuild"] = {
        "t1_addr": acc(pred1, a1),
        "t4_addr": acc(pred4, a4),
        "zero_addr": acc(predict_addr(emit, z, lid, device, False), a1),
        "shuffle_addr": acc(predict_addr(emit, x_sh, lid, device, False), a1),
    }

    # 2 soft_mix_snap_emit (no gold-k in mix weights)
    xs1, as1 = soft_mix_rebuild(tok, parent, x0, lid, 1, middle, device)
    xs4, as4 = soft_mix_rebuild(tok, parent, x0, lid, 4, middle, device)
    # score emit from soft-mixed snapped x vs GOLD addresses
    arms["soft_mix_snap_emit"] = {
        "t1_addr": acc(predict_addr(emit, xs1, lid, device, False), a1),
        "t4_addr": acc(predict_addr(emit, xs4, lid, device, False), a4),
        "zero_addr": acc(predict_addr(emit, z, lid, device, False), a1),
        "shuffle_addr": acc(predict_addr(emit, xs1.copy()[rng.permutation(len(xs1))], lid, device, False), a1),
        "encode_match_t1": acc(as1, a1),
    }

    # 3 free_yhat_nn_snap
    with torch.no_grad():
        yhat = middle(torch.tensor(x0, device=device)).cpu().numpy().astype(np.float32)
    x_snap, a_snap = snap_rebuild(tok, yhat)
    x_free4, _ = free_snap_rollout(middle, tok, x0, 4, device)
    arms["free_yhat_nn_snap"] = {
        "t1_addr": acc(predict_addr(emit, x_snap, lid, device, False), a1),
        "t4_addr": acc(predict_addr(emit, x_free4, lid, device, False), a4),
        "zero_addr": acc(predict_addr(emit, z, lid, device, False), a1),
        "shuffle_addr": acc(predict_addr(emit, x_snap.copy()[rng.permutation(len(x_snap))], lid, device, False), a1),
        "encode_match_t1": acc(a_snap, a1),
    }

    # 4 law_id_table_emit — integer law on addresses; emit from rebuilt gold x' still
    #    (honest: this IS law+rebuild without soft geometry; should PASS like hard)
    xt1, at1 = law_id_table_step(tok, parent, x0, lid, 1)
    xt4, at4 = law_id_table_step(tok, parent, x0, lid, 4)
    arms["law_id_table_emit"] = {
        "t1_addr": acc(predict_addr(emit, xt1, lid, device, False), a1),
        "t4_addr": acc(predict_addr(emit, xt4, lid, device, False), a4),
        "zero_addr": acc(predict_addr(emit, z, lid, device, False), a1),
        "shuffle_addr": acc(predict_addr(emit, xt1.copy()[rng.permutation(len(xt1))], lid, device, False), a1),
        "note": "integer L on (c,s) then rebuild — still law+rebuild family",
    }

    # 5 procrustes_free_emit — fit R: yhat→y on train, apply to eval yhat
    R = procrustes_map(yhat_tr, y_tr)
    yhat_p = (yhat @ R).astype(np.float32)
    xp, ap = snap_rebuild(tok, yhat_p)
    # multi-step: iterative free middle then Procrustes+snap
    x_cur = x0
    for _ in range(4):
        with torch.no_grad():
            yh = middle(torch.tensor(x_cur, device=device)).cpu().numpy().astype(np.float32)
        x_cur, _ = snap_rebuild(tok, (yh @ R).astype(np.float32))
    arms["procrustes_free_emit"] = {
        "t1_addr": acc(predict_addr(emit, xp, lid, device, False), a1),
        "t4_addr": acc(predict_addr(emit, x_cur, lid, device, False), a4),
        "zero_addr": acc(predict_addr(emit, z, lid, device, False), a1),
        "shuffle_addr": acc(predict_addr(emit, xp.copy()[rng.permutation(len(xp))], lid, device, False), a1),
        "encode_match_t1": acc(ap, a1),
    }

    frozen = bool(np.allclose(tok.mu, mu0) and np.allclose(tok.sigma, sig0))
    return {
        "seed": seed,
        "metrics": {"arms": arms, "mu_sigma_frozen": frozen},
    }


def judge_arm(mean: dict, frozen: bool) -> dict:
    gates = {}
    for k, (op, thr) in WIN_GATES.items():
        val = mean[k]
        gates[k] = {"value": val, "op": op, "thr": thr, "pass": check_gate(op, val, thr)}
    gates["mu_sigma_frozen"] = {
        "value": 1.0 if frozen else 0.0,
        "op": "==",
        "thr": 1.0,
        "pass": bool(frozen),
    }
    verdict = "PASS" if all(g["pass"] for g in gates.values()) else "FAIL"
    return {"verdict": verdict, "gates": gates, "mean": mean}


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-vocab", type=int, default=8000)
    ap.add_argument("--n-cabinets", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-per-law", type=int, default=400)
    ap.add_argument("--n-eval", type=int, default=384)
    ap.add_argument("--epochs-middle", type=int, default=20)
    ap.add_argument("--epochs-emit", type=int, default=25)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_crutch_emit_lock.json"),
    )
    args = ap.parse_args()
    device = pick_device()
    t0 = time.time()
    print(f"device={device}", flush=True)

    runs = []
    for s in range(args.n_seeds):
        print(f"seed {s}", flush=True)
        runs.append(run_seed(s, args, device))
        arms = runs[-1]["metrics"]["arms"]
        print(" ", {a: round(arms[a]["t1_addr"], 3) for a in MECHS}, flush=True)

    frozen = all(r["metrics"]["mu_sigma_frozen"] for r in runs)
    results = {}
    for arm in MECHS:
        mean = {
            k: float(np.mean([r["metrics"]["arms"][arm][k] for r in runs]))
            for k in WIN_GATES
        }
        results[arm] = {
            "runs": [{"seed": r["seed"], "metrics": r["metrics"]["arms"][arm]} for r in runs],
            "judgment": judge_arm(mean, frozen),
        }

    passed = [
        (a, results[a]["judgment"]["mean"]["t1_addr"], results[a]["judgment"]["mean"]["t4_addr"])
        for a in MECHS
        if results[a]["judgment"]["verdict"] == "PASS"
    ]
    winner = None
    if passed:
        winner = max(passed, key=lambda x: (x[1], x[2]))[0]

    payload = {
        "title": "Crutch 1 — law+rebuild emit lock options",
        "crutch": "law+rebuild emit lock",
        "mechanisms": list(MECHS),
        "pre_registered_gates": {k: {"op": op, "thr": thr} for k, (op, thr) in WIN_GATES.items()},
        "results": results,
        "winner": winner,
        "public_beat_claim": False,
        "mode_bits_not_open_k": True,
        "device": str(device),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(
        json.dumps(
            {"winner": winner, "verdicts": {a: results[a]["judgment"]["verdict"] for a in MECHS}},
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
