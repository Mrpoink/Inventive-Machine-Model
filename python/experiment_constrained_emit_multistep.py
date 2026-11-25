#!/usr/bin/env python3
"""
Constrained multi-step emit (IMM-13).

Claim
  Under frozen shared σ + law-bank motion, emit is constrained by
    encode(x) → apply_law(k) → rebuild x'=μ_c+σ_{s'} → catalog emit.
  Free continuous ŷ emit is NOT a win — including after NN-snap to the lattice.
  Multi-step T=1..4 under law+rebuild+emit holds; ablations die.

  Revision note (run-0): naive snap(ŷ)→emit scored ~0.05 (same as raw ŷ).
  Constraint = law-mediated rebuild, not free-middle projection.

Arms
  A: free controls
      raw emit(ŷ); snap emit(rebuild(encode(ŷ))); free middle→snap rollout T=3
  B: law-constrained
      encode → apply_law(k) → rebuild → emit at T=1..4 (gold k=plus1)
  C: law multi-step rollout (same as B chain) vs free rollout contrast

Train
  EmbMiddle on gold law-rebuild (for free controls only).
  CatalogEmit / word emit on gold rebuilt x' (+ snapped ŷ for robustness).

PRE-REGISTERED GATES (frozen at this revision)
  B_t1_addr / B_t2_addr / B_t3_addr / B_t4_addr   >= 0.90 / 0.85 / 0.80 / 0.75
  B_t1_word / B_t4_word                           >= 0.70 / 0.50
  A_raw_yhat_addr                                 <= 0.40
  A_snap_yhat_addr                                <= 0.40
  A_free_rollout_t3_addr                          <= 0.40
  law_beats_raw                                   B_t1 - A_raw  >= 0.40
  law_beats_snap                                  B_t1 - A_snap >= 0.40
  B_zero_addr / B_shuffle_addr                    <= 0.08 / 0.20
  B_wrong_rebuild_addr                            <= 0.25
  mu_sigma_frozen                                 true

Verdict
  VERIFIED  — all gates on every seed
  PARTIAL   — core (B t1/t4, free controls fail, law beats, traps, freeze) pass; ≤2 soft fails
  NOT_VERIFIED — otherwise

continuity_with_published=false unless budget matches; no public beat claim.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiment_emit_xprime_vs_lawid import (
    LAWS,
    CatalogEmitA,
    SoftWordEmitA,
    acc,
    apply_rebuild,
    build_word_table,
    catalog_matrix,
    check_gate,
    encode_cs,
    make_law_batch,
    make_parent,
    pick_device,
    predict_addr,
    predict_word,
    rebuild_tok,
    registered_word_acc,
    sample_addrs,
    soft_word_acc,
    train_emit_addr,
    train_emit_word,
    word_ids_for_addrs,
)
from experiment_open_english_walks_compare import (
    EmbMiddle,
    build_open_english_tokenizer,
    train_middle,
)

GATES = {
    "B_t1_addr": ("B", "t1_addr", ">=", 0.90),
    "B_t2_addr": ("B", "t2_addr", ">=", 0.85),
    "B_t3_addr": ("B", "t3_addr", ">=", 0.80),
    "B_t4_addr": ("B", "t4_addr", ">=", 0.75),
    "B_t1_word": ("B", "t1_word", ">=", 0.70),
    "B_t4_word": ("B", "t4_word", ">=", 0.50),
    "A_raw_yhat_addr": ("A", "raw_yhat_addr", "<=", 0.40),
    "A_snap_yhat_addr": ("A", "snap_yhat_addr", "<=", 0.40),
    "A_free_rollout_t3_addr": ("A", "free_rollout_t3_addr", "<=", 0.40),
    "B_zero_addr": ("B", "zero_addr", "<=", 0.08),
    "B_shuffle_addr": ("B", "shuffle_addr", "<=", 0.20),
    "B_wrong_rebuild_addr": ("B", "wrong_rebuild_addr", "<=", 0.25),
}

CORE_GATES = [
    "B_t1_addr",
    "B_t4_addr",
    "A_raw_yhat_addr",
    "A_snap_yhat_addr",
    "A_free_rollout_t3_addr",
    "law_beats_raw",
    "law_beats_snap",
    "B_zero_addr",
    "B_shuffle_addr",
    "B_wrong_rebuild_addr",
    "mu_sigma_frozen",
]

SOFT_GATES = [
    "B_t2_addr",
    "B_t3_addr",
    "B_t1_word",
    "B_t4_word",
]


def snap_rebuild(tok, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, c, s = encode_cs(tok, x)
    return rebuild_tok(tok, c, s), a


def free_snap_rollout(middle: EmbMiddle, tok, x0: np.ndarray, T: int, device: torch.device):
    x = x0
    a = None
    for _ in range(T):
        with torch.no_grad():
            yhat = middle(torch.tensor(x, device=device)).cpu().numpy().astype(np.float32)
        x, a = snap_rebuild(tok, yhat)
    assert a is not None
    return x, a


def gold_rollout(tok, parent, x0: np.ndarray, law_id: np.ndarray, T: int):
    x = x0
    a = None
    for _ in range(T):
        x, a, _, _, _ = apply_rebuild(tok, parent, x, law_id)
    assert a is not None
    return x, a


def run_seed(seed: int, args, device: torch.device) -> dict:
    rng = np.random.default_rng(seed)
    tok, ameta = build_open_english_tokenizer(
        Path(args.words),
        args.n_vocab,
        args.n_cabinets,
        args.n_slots,
        args.d,
        seed,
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
    mid_cos = float(
        (
            (yhat_tr / (np.linalg.norm(yhat_tr, axis=1, keepdims=True) + 1e-8))
            * (y_tr / (np.linalg.norm(y_tr, axis=1, keepdims=True) + 1e-8))
        )
        .sum(1)
        .mean()
    )

    yhat_snap_tr, _ = snap_rebuild(tok, yhat_tr)
    train_x = np.concatenate([y_tr, yhat_snap_tr], axis=0)
    train_law = np.concatenate([law_tr, law_tr], axis=0)
    train_addr = np.concatenate([yaddr_tr, yaddr_tr], axis=0)

    word_ids = word_ids_for_addrs(tok, yaddr_tr, w2i)
    keep = word_ids >= 0
    yhat_snap_keep, _ = snap_rebuild(tok, yhat_tr[keep])
    train_word_x = np.concatenate([y_tr[keep], yhat_snap_keep], axis=0)
    train_word_law = np.concatenate([law_tr[keep], law_tr[keep]], axis=0)
    train_word_y = np.concatenate([word_ids[keep], word_ids[keep]], axis=0)

    torch.manual_seed(seed + 1)
    emit = CatalogEmitA(tok.d, catalog).to(device)
    train_emit_addr(emit, train_x, train_law, train_addr, args.epochs_emit, seed + 1, device, use_law=False)

    torch.manual_seed(seed + 2)
    word_emit = SoftWordEmitA(tok.d, len(words)).to(device)
    train_emit_word(
        word_emit, train_word_x, train_word_law, train_word_y, args.epochs_emit, seed + 2, device, use_law=False
    )

    plus1 = LAWS.index("plus1")
    wrong = LAWS.index("mirror")
    x0, _, _, _ = sample_addrs(tok, ducks, train_slots, args.n_eval, rng)
    lid = np.full(len(x0), plus1, dtype=np.int64)

    # --- Arm B: law-constrained multi-step ---
    B: dict = {}
    for t in (1, 2, 3, 4):
        x_g, a_g = gold_rollout(tok, parent, x0, lid, t)
        pred = predict_addr(emit, x_g, lid, device, use_law=False)
        B[f"t{t}_addr"] = acc(pred, a_g)
        wacc, wn = registered_word_acc(tok, pred, a_g)
        B[f"t{t}_word"] = wacc
        B[f"t{t}_word_n"] = wn
        pred_w = predict_word(word_emit, x_g, lid, device, use_law=False)
        sw, sn = soft_word_acc(tok, pred_w, a_g, words)
        B[f"t{t}_soft_word"] = sw
        B[f"t{t}_soft_word_n"] = sn

    x1, gold1 = gold_rollout(tok, parent, x0, lid, 1)
    z = np.zeros_like(x1)
    B["zero_addr"] = acc(predict_addr(emit, z, lid, device, False), gold1)
    x_sh = x1.copy()
    rng.shuffle(x_sh)
    B["shuffle_addr"] = acc(predict_addr(emit, x_sh, lid, device, False), gold1)
    x_wrong, _, _, _, _ = apply_rebuild(
        tok, parent, x0, lid, law_force=np.full(len(x0), wrong, dtype=np.int64)
    )
    B["wrong_rebuild_addr"] = acc(
        predict_addr(emit, x_wrong, np.full(len(x0), wrong, dtype=np.int64), device, False),
        gold1,
    )

    # --- Arm A: free controls ---
    with torch.no_grad():
        yhat = middle(torch.tensor(x0, device=device)).cpu().numpy().astype(np.float32)
    x_snap, a_snap = snap_rebuild(tok, yhat)
    x_free3, _ = free_snap_rollout(middle, tok, x0, 3, device)
    _, gold3 = gold_rollout(tok, parent, x0, lid, 3)

    A = {
        "raw_yhat_addr": acc(predict_addr(emit, yhat, lid, device, False), gold1),
        "snap_yhat_addr": acc(predict_addr(emit, x_snap, lid, device, False), gold1),
        "snap_encode_match_gold": acc(a_snap, gold1),
        "free_rollout_t3_addr": acc(predict_addr(emit, x_free3, lid, device, False), gold3),
        "middle_cos": mid_cos,
    }

    # --- Arm C: contrast summary ---
    C = {
        "law_t3_addr": B["t3_addr"],
        "law_t4_addr": B["t4_addr"],
        "free_t3_addr": A["free_rollout_t3_addr"],
        "law_minus_free_t3": B["t3_addr"] - A["free_rollout_t3_addr"],
    }

    frozen = bool(np.allclose(tok.mu, mu0) and np.allclose(tok.sigma, sig0))
    gap_raw = B["t1_addr"] - A["raw_yhat_addr"]
    gap_snap = B["t1_addr"] - A["snap_yhat_addr"]

    x_ex, c_ex, s_ex, a_ex = sample_addrs(tok, ducks, train_slots, 1, rng)
    lid_ex = np.array([plus1], dtype=np.int64)
    y_ex, ya_ex, yc_ex, ys_ex, _ = apply_rebuild(tok, parent, x_ex, lid_ex)
    with torch.no_grad():
        yh_ex = middle(torch.tensor(x_ex, device=device)).cpu().numpy().astype(np.float32)
    xs_ex, as_ex = snap_rebuild(tok, yh_ex)
    example = {
        "a_t": int(a_ex[0]),
        "c_t": int(c_ex[0]),
        "s_t": int(s_ex[0]),
        "word_t": tok.addr_to_canonical.get(int(a_ex[0])),
        "law": "plus1",
        "a_next_gold": int(ya_ex[0]),
        "word_next": tok.addr_to_canonical.get(int(ya_ex[0])),
        "a_snap_yhat": int(as_ex[0]),
        "pred_raw": int(predict_addr(emit, yh_ex, lid_ex, device, False)[0]),
        "pred_snap": int(predict_addr(emit, xs_ex, lid_ex, device, False)[0]),
        "pred_law": int(predict_addr(emit, y_ex, lid_ex, device, False)[0]),
        "x_head8": [float(v) for v in x_ex[0, :8]],
        "yhat_head8": [float(v) for v in yh_ex[0, :8]],
        "xsnap_head8": [float(v) for v in xs_ex[0, :8]],
        "y_head8": [float(v) for v in y_ex[0, :8]],
    }

    return {
        "seed": seed,
        "assignment_rt": ameta["roundtrip_factorized"],
        "n_registered_words": len(words),
        "middle_cos": mid_cos,
        "metrics": {
            "A": A,
            "B": B,
            "C": C,
            "mu_sigma_frozen": frozen,
            "law_beats_raw_gap": gap_raw,
            "law_beats_snap_gap": gap_snap,
        },
        "example": example,
    }


def judge(metrics_by_seed: list[dict]) -> dict:
    def mean_arm(arm: str, key: str) -> float:
        vals = []
        for m in metrics_by_seed:
            v = m[arm].get(key)
            if v is None:
                continue
            if isinstance(v, float) and v != v:
                continue
            vals.append(float(v))
        return float(np.mean(vals)) if vals else float("nan")

    mean = {
        "A": {k: mean_arm("A", k) for k in metrics_by_seed[0]["A"]},
        "B": {k: mean_arm("B", k) for k in metrics_by_seed[0]["B"]},
        "C": {k: mean_arm("C", k) for k in metrics_by_seed[0]["C"]},
        "mu_sigma_frozen": all(m["mu_sigma_frozen"] for m in metrics_by_seed),
        "law_beats_raw_gap": float(np.mean([m["law_beats_raw_gap"] for m in metrics_by_seed])),
        "law_beats_snap_gap": float(np.mean([m["law_beats_snap_gap"] for m in metrics_by_seed])),
    }

    results = {}
    for name, (arm, key, op, thr) in GATES.items():
        val = mean[arm][key]
        results[name] = {"value": val, "op": op, "thr": thr, "pass": check_gate(op, val, thr)}
    results["law_beats_raw"] = {
        "value": mean["law_beats_raw_gap"],
        "op": ">=",
        "thr": 0.40,
        "pass": mean["law_beats_raw_gap"] >= 0.40,
    }
    results["law_beats_snap"] = {
        "value": mean["law_beats_snap_gap"],
        "op": ">=",
        "thr": 0.40,
        "pass": mean["law_beats_snap_gap"] >= 0.40,
    }
    results["mu_sigma_frozen"] = {
        "value": float(mean["mu_sigma_frozen"]),
        "op": "==",
        "thr": 1.0,
        "pass": bool(mean["mu_sigma_frozen"]),
    }

    per_seed_ok = []
    for m in metrics_by_seed:
        ok = bool(m["mu_sigma_frozen"])
        for _, (arm, key, op, thr) in GATES.items():
            if not check_gate(op, m[arm][key], thr):
                ok = False
        if m["law_beats_raw_gap"] < 0.40 or m["law_beats_snap_gap"] < 0.40:
            ok = False
        per_seed_ok.append(ok)

    all_pass = all(r["pass"] for r in results.values()) and all(per_seed_ok)
    core_ok = all(results[k]["pass"] for k in CORE_GATES)
    soft_fail = sum(1 for k in SOFT_GATES if k in results and not results[k]["pass"])
    if all_pass:
        verdict = "VERIFIED"
    elif core_ok and soft_fail <= 2:
        verdict = "PARTIAL"
    else:
        verdict = "NOT_VERIFIED"
    return {
        "verdict": verdict,
        "gates": results,
        "per_seed_all_pass": per_seed_ok,
        "mean": mean,
        "soft_fail_count": soft_fail,
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-vocab", type=int, default=10000)
    ap.add_argument("--n-cabinets", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-per-law", type=int, default=600)
    ap.add_argument("--n-eval", type=int, default=512)
    ap.add_argument("--epochs-middle", type=int, default=30)
    ap.add_argument("--epochs-emit", type=int, default=40)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_constrained_emit_multistep.json"),
    )
    args = ap.parse_args()
    device = pick_device()
    t0 = time.time()
    print(f"device={device}", flush=True)

    continuity = (
        args.n_vocab == 20000
        and args.n_cabinets == 256
        and args.n_slots == 16
        and args.d == 64
        and Path(args.words).exists()
    )

    pre = {k: {"arm": a, "metric": m, "op": op, "thr": thr} for k, (a, m, op, thr) in GATES.items()}
    pre["law_beats_raw"] = {"arm": "B-A", "metric": "t1_minus_raw", "op": ">=", "thr": 0.40}
    pre["law_beats_snap"] = {"arm": "B-A", "metric": "t1_minus_snap", "op": ">=", "thr": 0.40}
    pre["mu_sigma_frozen"] = {"arm": "freeze", "metric": "mu_sigma_frozen", "op": "==", "thr": 1.0}

    runs = []
    for s in range(args.n_seeds):
        print(f"seed {s}", flush=True)
        runs.append(run_seed(s, args, device))
        m = runs[-1]["metrics"]
        print(
            " ",
            {
                "B_t1": round(m["B"]["t1_addr"], 3),
                "B_t4": round(m["B"]["t4_addr"], 3),
                "A_raw": round(m["A"]["raw_yhat_addr"], 3),
                "A_snap": round(m["A"]["snap_yhat_addr"], 3),
                "A_free_t3": round(m["A"]["free_rollout_t3_addr"], 3),
                "zero": round(m["B"]["zero_addr"], 3),
                "mid_cos": round(runs[-1]["middle_cos"], 3),
            },
            flush=True,
        )

    judgment = judge([r["metrics"] for r in runs])
    payload = {
        "title": "Constrained multi-step emit (law+rebuild, not free ŷ)",
        "claim": (
            "Emit is constrained by encode→apply_law(k)→rebuild→catalog emit under frozen σ. "
            "Free ŷ emit and NN-snap(ŷ) emit are not wins. Multi-step T=1..4 law+rebuild holds; "
            "ablations die."
        ),
        "claim_revision": (
            "run-0 showed snap(ŷ)≈raw≈0.05; revised constraint from free-middle snap to law-mediated rebuild."
        ),
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "laws": list(LAWS),
        "arms": {
            "A": "free controls: raw ŷ, snap(ŷ), free middle→snap rollout T=3",
            "B": "law-constrained encode→apply_law→rebuild→emit at T=1..4",
            "C": "law vs free multi-step contrast",
        },
        "budget": {
            "n_vocab": args.n_vocab,
            "n_cabinets": args.n_cabinets,
            "n_slots": args.n_slots,
            "d": args.d,
            "n_per_law": args.n_per_law,
            "epochs_middle": args.epochs_middle,
            "epochs_emit": args.epochs_emit,
            "n_seeds": args.n_seeds,
            "words": args.words,
        },
        "continuity_with_published": continuity,
        "continuity_reason": (
            "Same n_vocab=20k / cabinets / slots / d as open-walks published"
            if continuity
            else "Reduced or mismatched budget vs open-walks published — do not claim public beat"
        ),
        "public_beat_claim": False,
        "pre_registered_gates": pre,
        "runs": runs,
        "judgment": judgment,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(
        json.dumps(
            {
                "verdict": judgment["verdict"],
                "continuity_with_published": continuity,
                "public_beat_claim": False,
                "gates": {k: v["pass"] for k, v in judgment["gates"].items()},
                "mean_B_t1": judgment["mean"]["B"]["t1_addr"],
                "mean_B_t4": judgment["mean"]["B"]["t4_addr"],
                "mean_A_raw": judgment["mean"]["A"]["raw_yhat_addr"],
                "mean_A_snap": judgment["mean"]["A"]["snap_yhat_addr"],
                "mean_A_free_t3": judgment["mean"]["A"]["free_rollout_t3_addr"],
                "mean_gap_raw": judgment["mean"]["law_beats_raw_gap"],
                "mean_gap_snap": judgment["mean"]["law_beats_snap_gap"],
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
