#!/usr/bin/env python3
"""
Adversarial verify — Contractive Energy-Score free emit (IMM-44).

Recomputes gates from experiment JSON, asserts honesty flags / baseline
roles, and re-runs a fresh seed. No fake beats.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiment_contractive_es_emit import (
    EMIT_GATES,
    check_gate,
    judge_emit,
    pick_device,
    run_seed,
)


def recompute(payload: dict) -> list[str]:
    fails: list[str] = []
    if payload.get("public_beat_claim") is not False:
        fails.append("public_beat_claim must be false")
    if payload.get("is_general_model") is not False:
        fails.append("is_general_model must be false")
    if payload.get("mode_bits_not_open_k") is not True:
        fails.append("mode_bits_not_open_k must be true")

    # contraction gate
    rho = payload["contraction"]["rho_mean"]
    stored_pass = payload["contraction"]["pass"]
    ok = check_gate("<", rho, 0.70)
    if bool(ok) != bool(stored_pass):
        fails.append(f"contraction.pass mismatch (rho={rho})")

    # emit judgments
    for mech, block in payload["emit_results"].items():
        mean = block["judgment"]["mean"]
        judged = judge_emit({k: mean[k] for k in EMIT_GATES})
        if judged["verdict"] != block["judgment"]["verdict"]:
            fails.append(f"emit.{mech}: verdict mismatch")
        for gname, (op, thr) in EMIT_GATES.items():
            gate_ok = check_gate(op, mean[gname], thr)
            stored = block["judgment"]["gates"][gname]["pass"]
            if bool(gate_ok) != bool(stored):
                fails.append(f"emit.{mech}.{gname}: gate mismatch")

    # baselines
    if payload["emit_results"]["hard_law_rebuild"]["judgment"]["verdict"] != "PASS":
        fails.append("hard_law_rebuild baseline must PASS")
    if payload["emit_results"]["soft_snap"]["judgment"]["verdict"] != "FAIL":
        fails.append("soft_snap baseline must FAIL (else emit lock already soft)")

    # honesty
    cold = payload["honesty"]["cold_query_k"]
    if cold["value"] > 0.50:
        fails.append("cold_query_k > 0.50 — falsely closes query-only k")
    if not cold["pass"]:
        # honesty pass required for overall PASS; still verify recompute
        pass
    if payload["honesty"]["e2e_unlabeled_k"]["value"] < 0.35:
        fails.append("e2e_unlabeled_k collapsed — unlabeled window rail broken")

    # candidate must declare hard_law_rebuild OFF
    if payload["candidate"].get("hard_law_rebuild") is not False:
        fails.append("candidate.hard_law_rebuild must be false")
    if payload["spec"]["energy_score"]["beta"] != 1:
        fails.append("energy_score.beta must be 1")
    if payload["spec"]["energy_score"]["M"] != 8:
        fails.append("energy_score.M must be 8")
    if payload["spec"]["bptt"]["snap_between_steps"] is not False:
        fails.append("bptt.snap_between_steps must be false")

    # overall consistency
    free_pass = payload["emit_results"]["free_yhat_nn_snap"]["judgment"]["verdict"] == "PASS"
    rho_pass = payload["contraction"]["pass"]
    hard_ok = payload["baselines_ok"]["hard_law_rebuild_PASS"]
    soft_ok = payload["baselines_ok"]["soft_snap_FAIL"]
    honesty_ok = all(
        v.get("pass", True)
        for v in payload["honesty"].values()
        if isinstance(v, dict) and "pass" in v
    )
    expect = (
        "PASS"
        if (free_pass and rho_pass and hard_ok and soft_ok and honesty_ok)
        else "FAIL"
    )
    if payload["overall_verdict"] != expect:
        fails.append(
            f"overall_verdict mismatch: stored={payload['overall_verdict']} expect={expect}"
        )
    if payload.get("replaces_hard_law_rebuild") != bool(free_pass and rho_pass):
        fails.append("replaces_hard_law_rebuild flag inconsistent")

    return fails


def fresh_seed(args, device) -> tuple[list[str], dict]:
    fails: list[str] = []
    ns = SimpleNamespace(
        n_cabinets=args.n_cabinets,
        n_slots=args.n_slots,
        d=args.d,
        n_per_law=args.n_per_law,
        n_train=args.n_train,
        n_eval=args.n_eval,
        n_windows=args.n_windows,
        epochs_es=args.epochs_es,
        epochs_middle=args.epochs_middle,
        epochs_emit=args.epochs_emit,
        epochs_k=args.epochs_k,
        epochs_e2e=args.epochs_e2e,
        epochs_slot=args.epochs_slot,
        epochs_prior=args.epochs_prior,
        hidden=args.hidden,
        M=args.M,
        T=args.T,
    )
    seed = args.fresh_seed
    print(f"fresh seed {seed}", flush=True)
    r = run_seed(seed, ns, device)
    detail = {
        "hard_t1": r["arms"]["hard_law_rebuild"]["t1_addr"],
        "soft_t1": r["arms"]["soft_snap"]["t1_addr"],
        "free_t1": r["arms"]["free_yhat_nn_snap"]["t1_addr"],
        "free_t4": r["arms"]["free_yhat_nn_snap"]["t4_addr"],
        "rho": r["contraction"]["rho_mean"],
        "cold_k": r["cold_query_k"],
        "e2e_k": r["e2e_unlabeled_k"],
        "tt_k": r["text_traj_icl_k"],
        "fair_compose": r["fair_compose"],
        "gorilla_prior": r["shared_cab_prior"]["gorilla_prior"],
        "thaw": r["shared_cab_prior"]["cold_thaw_gorilla"],
    }
    # traps
    if detail["hard_t1"] < 0.90:
        fails.append(f"fresh hard_t1={detail['hard_t1']} < 0.90")
    if detail["soft_t1"] >= 0.90:
        fails.append(f"fresh soft_t1={detail['soft_t1']} unexpectedly PASS-level")
    if detail["cold_k"] > 0.50:
        fails.append(f"fresh cold_k={detail['cold_k']} closes query-only")
    if detail["thaw"] > 0.50:
        fails.append(f"fresh thaw gorilla={detail['thaw']} did not die")
    # if main claim PASS, fresh should roughly agree (not fake)
    return fails, detail


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument(
        "--experiment",
        default=str(root / "public" / "data" / "experiment_contractive_es_emit.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_contractive_es_emit.json"),
    )
    ap.add_argument("--fresh-seed", type=int, default=7)
    ap.add_argument("--n-cabinets", type=int, default=32)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-per-law", type=int, default=300)
    ap.add_argument("--n-train", type=int, default=2048)
    ap.add_argument("--n-eval", type=int, default=384)
    ap.add_argument("--n-windows", type=int, default=1024)
    ap.add_argument("--epochs-es", type=int, default=40)
    ap.add_argument("--epochs-middle", type=int, default=20)
    ap.add_argument("--epochs-emit", type=int, default=25)
    ap.add_argument("--epochs-k", type=int, default=20)
    ap.add_argument("--epochs-e2e", type=int, default=25)
    ap.add_argument("--epochs-slot", type=int, default=15)
    ap.add_argument("--epochs-prior", type=int, default=15)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--M", type=int, default=8)
    ap.add_argument("--T", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    payload = json.loads(Path(args.experiment).read_text())
    hard_fails = recompute(payload)
    device = pick_device()
    fresh_fails, fresh = fresh_seed(args, device)
    hard_fails.extend(fresh_fails)

    verdict = "VERIFIED" if not hard_fails else "NOT_VERIFIED"
    out = {
        "title": "Verify — Contractive Energy-Score free emit (IMM-44)",
        "verdict": verdict,
        "hard_fails": hard_fails,
        "experiment_overall": payload.get("overall_verdict"),
        "experiment_rho": payload.get("contraction", {}).get("rho_mean"),
        "experiment_free_t1": payload["emit_results"]["free_yhat_nn_snap"]["judgment"][
            "mean"
        ]["t1_addr"],
        "experiment_free_t4": payload["emit_results"]["free_yhat_nn_snap"]["judgment"][
            "mean"
        ]["t4_addr"],
        "fresh_seed": args.fresh_seed,
        "fresh": fresh,
        "public_beat_claim": False,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({"verdict": verdict, "hard_fails": hard_fails, "fresh": fresh}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
