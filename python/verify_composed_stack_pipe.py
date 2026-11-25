#!/usr/bin/env python3
"""
Adversarial verify — Composed stack pipe (IMM-48).

Recomputes stack / emit / naming gates from experiment JSON, asserts honesty
flags and prior/best comparison consistency, then re-runs a fresh seed.
No fake beats.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

from experiment_composed_stack_pipe import (
    BEST_STACK,
    PRIOR_RAILS,
    STACK_GATES,
    check_gate,
    compare_vs_anchors,
    pick_device,
    run_seed,
    score_stack_gates,
)
from experiment_contractive_es_emit import EMIT_GATES, judge_emit
from experiment_delta_rule_binding import NAMING_GATES, judge_naming


def recompute(payload: dict) -> list[str]:
    fails: list[str] = []
    if payload.get("public_beat_claim") is not False:
        fails.append("public_beat_claim must be false")
    if payload.get("is_general_model") is not False:
        fails.append("is_general_model must be false")
    if payload.get("mode_bits_not_open_k") is not True:
        fails.append("mode_bits_not_open_k must be true")

    mean = payload["mean"]
    gates = score_stack_gates(mean)
    for name, g in gates.items():
        stored = payload["stack_gates"][name]
        if bool(g["pass"]) != bool(stored["pass"]):
            fails.append(f"stack_gate.{name}: pass mismatch")
        if abs(float(g["value"]) - float(stored["value"])) > 1e-9:
            fails.append(f"stack_gate.{name}: value mismatch")

    # emit free judgment
    free_mean = {
        "t1_addr": mean["free_t1"],
        "t4_addr": mean["free_t4"],
        "zero_addr": mean["free_zero_addr"],
        "shuffle_addr": mean["free_shuffle_addr"],
    }
    free_j = judge_emit(free_mean)
    if free_j["verdict"] != payload["emit_judgments"]["free_yhat_nn_snap"]["verdict"]:
        fails.append("free emit verdict mismatch")

    naming_mean = {
        "held_with_observe_bind": mean["held_with_bind"],
        "held_without_observe_bind": mean["held_without_bind"],
        "known_control": mean["known_control"],
        "coords_only_orthography": mean["coords_only"],
        "shuffle_trap": mean["shuffle_trap"],
    }
    delta_j = judge_naming(naming_mean)
    if delta_j["verdict"] != payload["naming_judgment"]["verdict"]:
        fails.append("naming verdict mismatch")

    cmp_ = compare_vs_anchors(mean)
    if bool(cmp_["composed_pass_vs_prior"]) != bool(payload["composed_pass_vs_prior"]):
        fails.append("composed_pass_vs_prior mismatch")
    if bool(cmp_["composed_pass_vs_best_stack"]) != bool(
        payload["composed_pass_vs_best_stack"]
    ):
        fails.append("composed_pass_vs_best_stack mismatch")

    # honesty traps
    if mean["cold_query_k"] > 0.50:
        fails.append("cold_query_k > 0.50 — falsely closes query-only k")
    if mean["held_without_bind"] > 0.15:
        fails.append("held_without_bind > 0.15 — open naming leak")
    if mean["thaw_gorilla"] > 0.50:
        fails.append("thaw_gorilla > 0.50 — ring honesty broken")

    # stack form
    stack = payload.get("stack", {})
    if stack.get("hard_law_rebuild_for_candidate") is not False:
        fails.append("hard_law_rebuild_for_candidate must be false")
    if stack.get("chooser") != "e2e_middle_Lk":
        fails.append("chooser must be e2e_middle_Lk")
    if stack.get("sigma") != "block_orth_cyclic":
        fails.append("sigma must be block_orth_cyclic")
    if stack.get("bind") != "normalized_delta_rule_observe_bind":
        fails.append("bind must be normalized_delta_rule_observe_bind")

    # overall consistency
    stack_ok = all(g["pass"] for g in gates.values())
    honesty_ok = (
        mean["cold_query_k"] <= 0.35
        and mean["held_without_bind"] <= 0.15
        and mean["coords_only"] <= 0.15
        and mean["thaw_gorilla"] <= 0.50
    )
    hard_ok = payload["emit_judgments"]["hard_law_rebuild"]["verdict"] == "PASS"
    soft_ok = payload["emit_judgments"]["soft_snap"]["verdict"] == "FAIL"
    expect = (
        "PASS"
        if (
            stack_ok
            and honesty_ok
            and hard_ok
            and soft_ok
            and free_j["verdict"] == "PASS"
            and delta_j["verdict"] == "PASS"
            and cmp_["composed_pass_vs_prior"]
            and cmp_["composed_pass_vs_best_stack"]
        )
        else "FAIL"
    )
    if payload["overall_verdict"] != expect:
        fails.append(
            f"overall_verdict mismatch: stored={payload['overall_verdict']} expect={expect}"
        )

    # anchors frozen
    if abs(PRIOR_RAILS["unlabeled_k_acc"] - 0.53515625) > 1e-9:
        fails.append("PRIOR_RAILS unlabeled_k drifted")
    if abs(BEST_STACK["unlabeled_k_acc"] - 0.6888020833333334) > 1e-9:
        fails.append("BEST_STACK unlabeled_k drifted")

    return fails


def fresh_seed(args, device) -> tuple[list[str], dict]:
    fails: list[str] = []
    ns = SimpleNamespace(
        words=args.words,
        n_known=args.n_known,
        n_held=args.n_held,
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
    st = r["stack"]
    detail = {
        "unlabeled_k": st["unlabeled_k"],
        "rho": st["rho"],
        "free_t1": st["free_t1"],
        "free_t4": st["free_t4"],
        "hard_t1": st["hard_t1"],
        "soft_t1": st["soft_t1"],
        "cold_k": st["cold_query_k"],
        "fair_compose": st["fair_compose"],
        "block_orth_gorilla": st["block_orth_gorilla"],
        "thaw_gorilla": st["thaw_gorilla"],
        "held_with": st["held_with_bind"],
        "held_without": st["held_without_bind"],
        "coords_only": st["coords_only"],
    }
    if detail["hard_t1"] < 0.90:
        fails.append(f"fresh hard_t1={detail['hard_t1']} < 0.90")
    if detail["soft_t1"] >= 0.90:
        fails.append(f"fresh soft_t1={detail['soft_t1']} unexpectedly PASS-level")
    if detail["cold_k"] > 0.50:
        fails.append(f"fresh cold_k={detail['cold_k']} closes query-only")
    if detail["thaw_gorilla"] > 0.50:
        fails.append(f"fresh thaw gorilla={detail['thaw_gorilla']} did not die")
    if detail["held_without"] > 0.15:
        fails.append(f"fresh held_without={detail['held_without']} open naming leak")
    if detail["block_orth_gorilla"] < 0.95:
        fails.append(f"fresh gorilla={detail['block_orth_gorilla']} < 0.95")
    return fails, detail


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument(
        "--experiment",
        default=str(root / "public" / "data" / "experiment_composed_stack_pipe.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_composed_stack_pipe.json"),
    )
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--fresh-seed", type=int, default=7)
    ap.add_argument("--n-known", type=int, default=20)
    ap.add_argument("--n-held", type=int, default=16)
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
        "title": "Verify — Composed stack pipe (IMM-48)",
        "verdict": verdict,
        "hard_fails": hard_fails,
        "experiment_overall": payload.get("overall_verdict"),
        "composed_pass_vs_prior": payload.get("composed_pass_vs_prior"),
        "composed_pass_vs_best_stack": payload.get("composed_pass_vs_best_stack"),
        "headline": payload.get("headline"),
        "fresh_seed": args.fresh_seed,
        "fresh": fresh,
        "public_beat_claim": False,
        "pre_registered_stack_gates": {
            k: {"op": op, "thr": thr} for k, (op, thr) in STACK_GATES.items()
        },
        "emit_gates": {k: {"op": op, "thr": thr} for k, (op, thr) in EMIT_GATES.items()},
        "naming_gates": {
            k: {"op": op, "thr": thr} for k, (op, thr) in NAMING_GATES.items()
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(
        json.dumps(
            {"verdict": verdict, "hard_fails": hard_fails, "fresh": fresh}, indent=2
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
