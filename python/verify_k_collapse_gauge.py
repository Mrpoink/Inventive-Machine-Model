#!/usr/bin/env python3
"""
Adversarial verify of K-collapse context gauge (IMM-31).

1) Recompute collapse edges + equation-vs-empirical from saved JSON.
2) Fresh seed re-run of spine mean-pool at critical K points
   (K=0 chance, first_healthy, peak, max grid) — mode bits off.
3) Honesty traps at first_healthy K:
   zero/noise demos → chance band; wrong-law path dies.

Verdict
  VERIFIED     — recompute match + fresh statuses + honesty traps
  PARTIAL      — honesty ok but soft metric drift
  NOT_VERIFIED — recompute fail / fresh collapse / mode bits leak
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiment_context_conditioned_k import (
    LAWS,
    ICLDemoChooser,
    make_demo_batch,
    make_parent,
    path_metrics,
    path_with_k,
    pick_device,
    predict_icl,
    train_icl,
    gold_rollout,
    acc,
)
from experiment_k_collapse_gauge import (
    CHANCE_BAND,
    HEALTHY_K,
    HEALTHY_T1,
    HEALTHY_T4,
    find_collapse_edges,
    n_vec,
    run_k_seed,
    status_of,
)
from experiment_open_english_walks_compare import build_open_english_tokenizer


def recompute(payload: dict) -> dict:
    curves = payload["curves"]
    edges = {arm: find_collapse_edges(curves[arm]) for arm in curves}
    spine = "mean" if "mean" in edges else list(edges)[0]
    emp = edges[spine]
    eq_vs_emp = {
        "equation_predicts_lower_collapse_at_K": 0,
        "empirical_low_collapse_max_K": emp["low_collapse_max_K"],
        "equation_predicts_architectural_upper_K_max": None,
        "empirical_upper_status_drop_K": emp["upper_status_drop_K"],
        "empirical_k_acc_drop_ge_0p10_from_peak_K": emp["k_acc_drop_ge_0p10_from_peak_K"],
        "match_lower": emp["low_collapse_max_K"] == 0,
        "match_upper_no_arch_cap": emp["upper_status_drop_K"] is None,
        "first_healthy_K": emp["first_healthy_K"],
        "peak_K": emp["peak_K"],
        "peak_k_acc": emp["peak_k_acc"],
    }
    match = (
        edges == payload["collapse_edges"]
        and eq_vs_emp["match_lower"] == payload["equation_vs_empirical"]["match_lower"]
        and eq_vs_emp["match_upper_no_arch_cap"]
        == payload["equation_vs_empirical"]["match_upper_no_arch_cap"]
        and eq_vs_emp["first_healthy_K"] == payload["equation_vs_empirical"]["first_healthy_K"]
        and eq_vs_emp["empirical_low_collapse_max_K"]
        == payload["equation_vs_empirical"]["empirical_low_collapse_max_K"]
        and eq_vs_emp["empirical_upper_status_drop_K"]
        == payload["equation_vs_empirical"]["empirical_upper_status_drop_K"]
    )
    return {"match": bool(match), "edges": edges, "equation_vs_empirical": eq_vs_emp}


def honesty_traps(seed: int, args, device, k: int) -> dict:
    rng = np.random.default_rng(seed + 901)
    tok, _ = build_open_english_tokenizer(
        Path(args.words), args.n_vocab, args.n_cabinets, args.n_slots, args.d, seed
    )
    parent = make_parent(tok.n_cabinets)
    n_duck = int(tok.n_cabinets * 0.75)
    ducks = np.arange(0, n_duck)
    train_slots = np.arange(0, max(1, tok.n_slots - 4))

    dx_tr, dy_tr, qx_tr, law_tr, _ = make_demo_batch(
        tok, ducks, train_slots, parent, args.n_train, k, rng
    )
    dx_e, dy_e, qx_e, law_e, _ = make_demo_batch(
        tok, ducks, train_slots, parent, args.n_eval, k, rng
    )
    torch.manual_seed(seed + 55)
    model = ICLDemoChooser(tok.d).to(device)
    train_icl(model, dx_tr, dy_tr, qx_tr, law_tr, args.epochs_chooser, seed + 55, device)
    k_pred = predict_icl(model, dx_e, dy_e, qx_e, device)
    m = path_metrics(tok, parent, qx_e, law_e, k_pred)

    dx_z = np.zeros_like(dx_e)
    dy_z = np.zeros_like(dy_e)
    qx_z = np.zeros_like(qx_e)
    zero_k = float((predict_icl(model, dx_z, dy_z, qx_z, device) == law_e).mean())
    dy_noise = rng.normal(0, 1, size=dy_e.shape).astype(np.float32)
    dy_noise /= np.linalg.norm(dy_noise, axis=-1, keepdims=True) + 1e-8
    noise_k = float((predict_icl(model, dx_e, dy_noise, qx_e, device) == law_e).mean())

    wrong = (k_pred + 1 + np.arange(len(k_pred)) % (len(LAWS) - 1)) % len(LAWS)
    wrong = np.where(wrong == law_e, (wrong + 1) % len(LAWS), wrong)
    _, a_g1 = gold_rollout(tok, parent, qx_e, law_e, 1)
    _, a_w1 = path_with_k(tok, parent, qx_e, wrong, 1)
    wrong_addr = acc(a_w1, a_g1)

    traps = {
        "K": k,
        "mode_bits_at_test": False,
        "k_acc": float(m["k_acc"]),
        "t1_addr": float(m["t1_addr"]),
        "t4_addr": float(m["t4_addr"]),
        "status": status_of(m),
        "zero_k_acc": zero_k,
        "noise_demo_k_acc": noise_k,
        "wrong_law_addr": float(wrong_addr),
        "zero_in_chance_band": zero_k <= CHANCE_BAND,
        "noise_in_chance_band": noise_k <= CHANCE_BAND,
        "wrong_law_dies": wrong_addr <= 0.25,
        "healthy_clean": (
            m["k_acc"] >= HEALTHY_K and m["t1_addr"] >= HEALTHY_T1 and m["t4_addr"] >= HEALTHY_T4
        ),
    }
    traps["pass"] = bool(
        traps["zero_in_chance_band"]
        and traps["noise_in_chance_band"]
        and traps["wrong_law_dies"]
        and traps["healthy_clean"]
        and traps["mode_bits_at_test"] is False
    )
    return traps


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument(
        "--exp",
        default=str(root / "public" / "data" / "experiment_k_collapse_gauge.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_k_collapse_gauge.json"),
    )
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-vocab", type=int, default=10000)
    ap.add_argument("--n-cabinets", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-train", type=int, default=1500)
    ap.add_argument("--n-eval", type=int, default=512)
    ap.add_argument("--epochs-chooser", type=int, default=20)
    ap.add_argument("--fresh-seed", type=int, default=7)
    ap.add_argument("--attack-seed", type=int, default=11)
    args = ap.parse_args()

    payload = json.loads(Path(args.exp).read_text())
    device = pick_device()
    print(f"device={device}", flush=True)

    recomputed = recompute(payload)
    emp = payload["equation_vs_empirical"]
    critical = sorted(
        {
            0,
            int(emp["first_healthy_K"]) if emp["first_healthy_K"] is not None else 4,
            int(emp["peak_K"]),
            int(max(payload["k_grid"])),
        }
    )
    print(f"fresh critical K={critical}", flush=True)

    fresh = []
    for k in critical:
        p = run_k_seed(args.fresh_seed, args, device, k, "mean")
        fresh.append(
            {
                "K": k,
                "n_vec": n_vec(k),
                "k_acc": p["metrics"]["k_acc"],
                "t1_addr": p["metrics"]["t1_addr"],
                "t4_addr": p["metrics"]["t4_addr"],
                "status": p["metrics"]["status"],
                "mode_bits_at_test": p["metrics"]["mode_bits_at_test"],
                "mu_sigma_frozen": p["mu_sigma_frozen"],
            }
        )
        print(fresh[-1], flush=True)

    # Fresh statuses should match equation story: K=0 collapsed; healthy K healthy; max not upper-collapsed if eq says none
    fresh_by_k = {f["K"]: f for f in fresh}
    fresh_k0_collapsed = fresh_by_k[0]["status"] == "COLLAPSED_CHANCE"
    fh = emp["first_healthy_K"]
    fresh_healthy_ok = True
    if fh is not None and fh in fresh_by_k:
        fresh_healthy_ok = fresh_by_k[fh]["status"] == "HEALTHY"
    max_k = int(max(payload["k_grid"]))
    fresh_max_ok = True
    if emp["match_upper_no_arch_cap"] and max_k in fresh_by_k:
        fresh_max_ok = fresh_by_k[max_k]["status"] == "HEALTHY"

    trap_k = int(fh) if fh is not None else 4
    traps = honesty_traps(args.attack_seed, args, device, trap_k)
    print({"traps": traps}, flush=True)

    soft_fails = 0
    if abs(fresh_by_k[0]["k_acc"] - 0.2) > 0.15:
        soft_fails += 1
    if fh is not None and fh in fresh_by_k and fresh_by_k[fh]["k_acc"] < HEALTHY_K - 0.05:
        soft_fails += 1

    hard_ok = (
        recomputed["match"]
        and fresh_k0_collapsed
        and fresh_healthy_ok
        and fresh_max_ok
        and traps["pass"]
        and all(f["mode_bits_at_test"] is False for f in fresh)
        and all(f["mu_sigma_frozen"] for f in fresh)
    )

    if hard_ok and soft_fails == 0:
        verdict = "VERIFIED"
    elif hard_ok and soft_fails <= 2:
        verdict = "PARTIAL"
    else:
        verdict = "NOT_VERIFIED"

    out = {
        "title": "Verify K-collapse context gauge",
        "verdict": verdict,
        "recompute": recomputed,
        "fresh_seed": args.fresh_seed,
        "fresh": fresh,
        "fresh_checks": {
            "k0_collapsed": fresh_k0_collapsed,
            "first_healthy_ok": fresh_healthy_ok,
            "max_k_healthy_if_no_arch_cap": fresh_max_ok,
        },
        "honesty_traps": traps,
        "soft_fails": soft_fails,
        "mode_bits_banned": True,
        "equation_vs_empirical": payload["equation_vs_empirical"],
        "collapse_edges": payload["collapse_edges"],
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({"verdict": verdict, "out": args.out}, indent=2), flush=True)


if __name__ == "__main__":
    main()
