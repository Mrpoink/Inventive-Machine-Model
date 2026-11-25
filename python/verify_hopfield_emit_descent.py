#!/usr/bin/env python3
"""
Adversarial verify — Hopfield emit descent gate (IMM-45).

Recomputes replace gates, asserts honesty (cold query-k, shared_cab_prior,
fair compose not tank), baselines (hard PASS / soft FAIL / 1-step ES FAIL),
and re-runs a fresh seed for traps.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

from experiment_hopfield_emit_descent import (
    REPLACE_GATES,
    check_gate,
    judge_replace,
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

    emit = payload["emit_results"]
    for mech, block in emit.items():
        mean = block["judgment"]["mean"]
        judged = judge_replace(mean, frozen=True)
        for gname, (op, thr) in REPLACE_GATES.items():
            if gname not in mean:
                continue
            ok = check_gate(op, mean[gname], thr)
            stored = block["judgment"]["gates"][gname]["pass"]
            if bool(ok) != bool(stored):
                fails.append(f"emit.{mech}.{gname}: gate mismatch")
        if judged["verdict"] != block["judgment"]["verdict"]:
            # tolerate extra keys (rho) in mean — verdict must still match replace set
            if any(
                not check_gate(op, mean[g], thr) if g in mean else False
                for g, (op, thr) in REPLACE_GATES.items()
            ) == (block["judgment"]["verdict"] == "PASS"):
                fails.append(f"emit.{mech}: verdict mismatch vs recomputed gates")

    if emit["hard_law_rebuild"]["judgment"]["verdict"] != "PASS":
        fails.append("hard_law_rebuild baseline must PASS")
    if emit["soft_mix_snap"]["judgment"]["verdict"] != "FAIL":
        fails.append("soft_mix_snap baseline must FAIL")
    if emit["energy_score_1step"]["judgment"]["verdict"] != "FAIL":
        fails.append("energy_score_1step baseline must FAIL (IMM-43 continuity)")

    cold = payload["cold_query_k"]
    if cold["cold_query_k_hopfield"] > 0.50:
        fails.append("cold_query_k_hopfield > 0.50 — falsely closes query-only k")
    if cold.get("hopfield_closes_cold_query_k") is not False:
        fails.append("hopfield_closes_cold_query_k flag must be false")

    if not payload["fair_compose"]["not_tank"]:
        fails.append("fair compose tanked")

    prior = payload["shared_cab_prior"]["mean"]
    if prior["shared_cab_prior_gorilla"] < 0.95:
        fails.append("shared_cab_prior gorilla collapsed")
    if prior["shared_cab_prior_sigma_cos"] < 0.99:
        fails.append("shared_cab_prior sigma cos collapsed")

    # Falsification consistency: replaces flag must match hopfield replace gates
    hop_pass = (
        emit["hopfield_descent"]["judgment"]["verdict"] == "PASS"
        or emit["hopfield_gd_descent"]["judgment"]["verdict"] == "PASS"
    )
    if bool(payload.get("hopfield_replaces_law_rebuild")) != bool(hop_pass):
        # replaces also requires soft FAIL + hard PASS — check softer consistency
        if payload.get("hopfield_replaces_law_rebuild") and not hop_pass:
            fails.append("hopfield_replaces_law_rebuild true but hopfield gates FAIL")

    return fails


def fresh_seed(args, device) -> tuple[list[str], dict]:
    fails: list[str] = []
    ns = SimpleNamespace(
        words=args.words,
        n_vocab=args.n_vocab,
        n_cabinets=args.n_cabinets,
        n_slots=args.n_slots,
        d=args.d,
        n_per_law=args.n_per_law,
        n_eval=args.n_eval,
        epochs_middle=args.epochs_middle,
        epochs_head=args.epochs_head,
        epochs_emit=args.epochs_emit,
        epochs_es=args.epochs_es,
        epochs_k=args.epochs_k,
        epochs_bptt=args.epochs_bptt,
        epochs_slot=args.epochs_slot,
        epochs_prior=args.epochs_prior,
        k_steps=args.k_steps,
        beta=args.beta,
        gamma=args.gamma,
        mem_n=args.mem_n,
    )
    seed = args.fresh_seed
    print(f"fresh seed {seed}", flush=True)
    r = run_seed(seed, ns, device)
    detail = {
        "hard_t1": r["arms"]["hard_law_rebuild"]["t1_addr"],
        "hop_t1": r["arms"]["hopfield_descent"]["t1_addr"],
        "hop_t4": r["arms"]["hopfield_descent"]["t4_addr"],
        "es_t1": r["arms"]["energy_score_1step"]["t1_addr"],
        "soft_t1": r["arms"]["soft_mix_snap"]["t1_addr"],
        "rho": r["arms"]["hopfield_descent"].get("rho_mean"),
        "cold_k_hop": r["cold_query_k_hopfield"],
        "fair_compose_cos": r["fair_compose"]["fair_compose_cos"],
        "prior_gorilla": r["shared_cab_prior"]["gorilla_plus1"],
    }
    if r["arms"]["hard_law_rebuild"]["t1_addr"] < 0.90:
        fails.append("fresh: hard_law_rebuild t1 collapsed")
    if r["arms"]["soft_mix_snap"]["t1_addr"] > 0.40:
        fails.append("fresh: soft_mix_snap unexpectedly strong")
    if r["arms"]["energy_score_1step"]["t1_addr"] > 0.40:
        fails.append("fresh: energy_score_1step unexpectedly strong")
    if r["cold_query_k_hopfield"] > 0.50:
        fails.append("fresh: Hopfield closes cold query-only k")
    if r["shared_cab_prior"]["gorilla_plus1"] < 0.95:
        fails.append("fresh: shared_cab_prior gorilla collapsed")
    if r["fair_compose"]["fair_compose_cos"] < 0.50 and r["fair_compose"]["fair_compose_delta_vs_middle"] < -0.20:
        fails.append("fresh: fair compose severely tanked")
    return fails, detail


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument(
        "--experiment",
        default=str(root / "public" / "data" / "experiment_hopfield_emit_descent.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_hopfield_emit_descent.json"),
    )
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-vocab", type=int, default=8000)
    ap.add_argument("--n-cabinets", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-per-law", type=int, default=320)
    ap.add_argument("--n-eval", type=int, default=256)
    ap.add_argument("--epochs-middle", type=int, default=18)
    ap.add_argument("--epochs-head", type=int, default=18)
    ap.add_argument("--epochs-emit", type=int, default=22)
    ap.add_argument("--epochs-es", type=int, default=22)
    ap.add_argument("--epochs-k", type=int, default=25)
    ap.add_argument("--epochs-bptt", type=int, default=8)
    ap.add_argument("--epochs-slot", type=int, default=18)
    ap.add_argument("--epochs-prior", type=int, default=12)
    ap.add_argument("--k-steps", type=int, default=8)
    ap.add_argument("--beta", type=float, default=8.0)
    ap.add_argument("--gamma", type=float, default=0.35)
    ap.add_argument("--mem-n", type=int, default=2048)
    ap.add_argument("--fresh-seed", type=int, default=7)
    ap.add_argument("--skip-fresh", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    payload = json.loads(Path(args.experiment).read_text())
    hard_fails = recompute(payload)
    soft_fails: list[str] = []
    fresh_detail: dict = {}

    if not args.skip_fresh:
        device = pick_device()
        fresh_fails, fresh_detail = fresh_seed(args, device)
        hard_fails.extend(fresh_fails)

    # Soft: if Hopfield somehow PASSes replace gates, note as surprising
    hop_v = payload["emit_results"]["hopfield_descent"]["judgment"]["verdict"]
    if hop_v == "PASS":
        soft_fails.append("unexpected: hopfield_descent PASSed replace gates — recheck claim")

    verdict = "VERIFIED" if not hard_fails else "NOT_VERIFIED"
    out = {
        "title": "Verify Hopfield emit descent (IMM-45)",
        "verdict": verdict,
        "hard_fails": hard_fails,
        "soft_fails": soft_fails,
        "fresh_seed": args.fresh_seed,
        "fresh_detail": fresh_detail,
        "experiment_overall": payload.get("overall_verdict"),
        "falsification": payload.get("falsification"),
        "public_beat_claim": False,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
