#!/usr/bin/env python3
"""
Crutch 4 — text traj ICL / k-cue options (IMM-37).

Five open mechanisms + controls. Mode bits NOT open-k.
Winner = best PASS open arm by k_acc; else NONE.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiment_ft_vs_icl_text import run_seed as run_ft_seed
from experiment_icl_semantic_motion import pick_device
from experiment_query_k_method_bakeoff import (
    OPEN_ARMS as QK_OPEN,
    arm_verdict as qk_arm_verdict,
    mean_nested,
    run_seed as run_qk_seed,
    score_gates as score_qk_gates,
)

MECHS = (
    "text_traj_icl",
    "ft_text_demo_vote",
    "task_mode_prefix",
    "unlabeled_window",
    "soft_mix_snap",
)


def ft_arm_pass(mean_ft: dict) -> bool:
    """ft_text PASS under F_* gates + mode bits banned."""
    m = mean_ft["ft_text"]
    ok = (
        m["k_acc"] >= 0.80
        and m["middle_cos"] >= 0.80
        and m["t1_addr"] >= 0.80
        and m.get("mode_bits_at_test") is False
        and mean_ft.get("mu_sigma_frozen", False)
    )
    return bool(ok)


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-vocab", type=int, default=8000)
    ap.add_argument("--n-cabinets", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=512)
    ap.add_argument("--epochs-chooser", type=int, default=25)
    ap.add_argument("--epochs-middle", type=int, default=20)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_crutch_text_traj_k.json"),
    )
    args = ap.parse_args()
    device = pick_device()
    t0 = time.time()
    print(f"device={device}", flush=True)

    qk_ns = SimpleNamespace(
        words=args.words,
        n_vocab=args.n_vocab,
        n_cabinets=args.n_cabinets,
        n_slots=args.n_slots,
        d=args.d,
        n_train=args.n_train,
        n_eval=args.n_eval,
        epochs_chooser=args.epochs_chooser,
        epochs_middle=args.epochs_middle,
    )
    ft_ns = SimpleNamespace(
        words=args.words,
        n_vocab=args.n_vocab,
        n_cabinets=args.n_cabinets,
        n_slots=args.n_slots,
        d=args.d,
        n_train=args.n_train,
        n_eval=args.n_eval,
        n_ft_eval=128,
        ft_steps=40,
        epochs_chooser=args.epochs_chooser,
        epochs_middle=args.epochs_middle,
    )

    qk_runs = []
    ft_runs = []
    for s in range(args.n_seeds):
        print(f"=== seed {s} query-k arms ===", flush=True)
        qk_runs.append(run_qk_seed(s, qk_ns, device))
        print(
            " ",
            {a: round(qk_runs[-1][a]["k_acc"], 3) for a in QK_OPEN},
            flush=True,
        )
        print(f"=== seed {s} ft_text ===", flush=True)
        ft_runs.append(run_ft_seed(s, ft_ns, device))
        print(
            " ",
            {
                "ft_k": round(ft_runs[-1]["ft_text"]["k_acc"], 3),
                "icl_k": round(ft_runs[-1]["icl_text"]["k_acc"], 3),
            },
            flush=True,
        )

    qk_mean = mean_nested(qk_runs)
    qk_gates = score_qk_gates(qk_mean)
    qk_verdicts = {a: qk_arm_verdict(qk_gates, a) for a in list(QK_OPEN) + ["query_only", "mode_bits"]}

    # FT mean
    ft_keys = ("ft_text", "icl_text", "word_only", "query_only", "mode_bits")
    ft_mean = {k: {} for k in ft_keys}
    for k in ft_keys:
        mks = [
            mk
            for mk in ft_runs[0][k]
            if isinstance(ft_runs[0][k][mk], (int, float, bool, np.floating, np.integer, np.bool_))
        ]
        for mk in mks:
            vals = [r[k][mk] for r in ft_runs]
            if isinstance(vals[0], (bool, np.bool_)):
                ft_mean[k][mk] = bool(all(vals))
            else:
                ft_mean[k][mk] = float(np.mean(vals))
    ft_mean["mu_sigma_frozen"] = all(r["shared"]["mu_sigma_frozen"] for r in ft_runs)
    ft_pass = ft_arm_pass(ft_mean)

    results = {}
    for arm in ("text_traj_icl", "task_mode_prefix", "unlabeled_window", "soft_mix_snap"):
        results[arm] = {
            "judgment": {
                "verdict": qk_verdicts[arm],
                "mean": qk_mean[arm],
            },
            "source": "query_k_bakeoff",
        }
    results["ft_text_demo_vote"] = {
        "judgment": {
            "verdict": "PASS" if ft_pass else "FAIL",
            "mean": ft_mean["ft_text"],
        },
        "source": "ft_vs_icl_text",
    }
    results["query_only"] = {
        "judgment": {"verdict": qk_verdicts["query_only"], "mean": qk_mean["query_only"]},
        "role": "control",
    }
    results["mode_bits"] = {
        "judgment": {"verdict": qk_verdicts["mode_bits"], "mean": qk_mean["mode_bits"]},
        "role": "oracle_not_open_k",
        "is_open_k": False,
    }

    passed = [
        (a, results[a]["judgment"]["mean"]["k_acc"])
        for a in MECHS
        if results[a]["judgment"]["verdict"] == "PASS"
    ]
    winner = max(passed, key=lambda x: x[1])[0] if passed else None
    # Prefer text_traj_icl on near-tie with ft/prefix
    if winner and len(passed) > 1:
        top = max(v for _, v in passed)
        tied = [a for a, v in passed if abs(v - top) < 0.02]
        if "text_traj_icl" in tied:
            winner = "text_traj_icl"

    payload = {
        "title": "Crutch 4 — text traj ICL / k-cue options",
        "crutch": "text traj ICL / k cues",
        "mechanisms": list(MECHS),
        "results": results,
        "winner": winner,
        "controls": {
            "query_only": qk_verdicts["query_only"],
            "mode_bits": qk_verdicts["mode_bits"],
            "mode_bits_is_open_k": False,
        },
        "qk_gates": qk_gates,
        "public_beat_claim": False,
        "mode_bits_not_open_k": True,
        "device": str(device),
        "elapsed_seconds": round(time.time() - t0, 2),
        "qk_runs_meta": [{"seed": r["seed"], "frozen": r["mu_sigma_frozen"]} for r in qk_runs],
        "ft_runs_meta": [
            {"seed": r["seed"], "frozen": r["shared"]["mu_sigma_frozen"]} for r in ft_runs
        ],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(
        json.dumps(
            {
                "winner": winner,
                "verdicts": {a: results[a]["judgment"]["verdict"] for a in MECHS},
                "k_acc": {a: results[a]["judgment"]["mean"]["k_acc"] for a in MECHS},
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
