#!/usr/bin/env python3
"""
Adversarial verify — foundational-form bakeoff (IMM-43).

Recomputes gates from experiment JSON, asserts honesty flags, re-runs both
arms on a fresh seed, and checks traps (soft-snap stays weak; thaw dies;
without-bind / coords-only stay weak; ES does not close cold query-only k).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiment_foundational_form_bakeoff import (
    ARM_A_REPLACE_GATES,
    check_gate,
    judge_arm_a_mech,
    judge_hebb,
    judge_sigma,
    pick_device,
    run_arm_a,
    run_arm_b_hebb,
    run_arm_b_sigma,
)


def recompute(payload: dict) -> list[str]:
    fails: list[str] = []
    if payload.get("public_beat_claim") is not False:
        fails.append("public_beat_claim must be false")
    if payload.get("is_general_model") is not False:
        fails.append("is_general_model must be false")
    if payload.get("mode_bits_not_open_k") is not True:
        fails.append("mode_bits_not_open_k must be true")

    arm_a = payload["arm_a"]
    for mech, block in arm_a["emit_results"].items():
        mean = block["judgment"]["mean"]
        frozen = True  # stored judgment already baked frozen in
        # Re-judge replace gates only (same keys as ARM_A_REPLACE_GATES + frozen assumed)
        judged = judge_arm_a_mech(mean, frozen=True)
        if judged["verdict"] != block["judgment"]["verdict"]:
            # hard/soft may include residual keys — compare gate passes on replace set
            for gname, (op, thr) in ARM_A_REPLACE_GATES.items():
                ok = check_gate(op, mean[gname], thr)
                stored = block["judgment"]["gates"][gname]["pass"]
                if bool(ok) != bool(stored):
                    fails.append(f"arm_a.{mech}.{gname}: gate mismatch")

    # cold k honesty: ES must not close
    cold = arm_a["cold_query_k"]
    if cold["cold_query_k_es"] > 0.50:
        fails.append("cold_query_k_es > 0.50 — ES falsely closes query-only k")
    if arm_a["cold_k_honesty"]["es_closes_cold_query_k"] is not False:
        fails.append("es_closes_cold_query_k flag must be false")

    # baselines: hard PASS, soft FAIL
    if arm_a["emit_results"]["hard_law_rebuild"]["judgment"]["verdict"] != "PASS":
        fails.append("hard_law_rebuild baseline must PASS")
    if arm_a["emit_results"]["soft_mix_snap"]["judgment"]["verdict"] != "FAIL":
        fails.append("soft_mix_snap baseline must FAIL")

    arm_b = payload["arm_b"]
    for mech, block in arm_b["sigma_results"].items():
        mean = block["judgment"]["mean"]
        judged = judge_sigma(mean)
        if judged["verdict"] != block["judgment"]["verdict"]:
            fails.append(f"arm_b.sigma.{mech}: verdict mismatch")
    for mech, block in arm_b["hebb_results"].items():
        mean = block["judgment"]["mean"]
        judged = judge_hebb(mean)
        if judged["verdict"] != block["judgment"]["verdict"]:
            fails.append(f"arm_b.hebb.{mech}: verdict mismatch")

    # thaw must die; without-bind / coords must stay weak
    if arm_b["sigma_results"]["naked_thaw"]["judgment"]["verdict"] != "FAIL":
        fails.append("naked_thaw must FAIL")
    hebb_mean = arm_b["hebb_results"]["hebbian_outer"]["judgment"]["mean"]
    if hebb_mean["held_without_observe_bind"] > 0.15:
        fails.append("held_without_observe_bind honesty trap failed")
    if hebb_mean["coords_only_orthography"] > 0.15:
        fails.append("coords_only_orthography honesty trap failed")

    return fails


def fresh_seed(args, device) -> tuple[list[str], dict]:
    fails: list[str] = []
    detail: dict = {}
    ns = SimpleNamespace(
        words=args.words,
        n_vocab=args.n_vocab,
        n_cabinets=args.n_cabinets,
        n_slots=args.n_slots,
        d=args.d,
        n_per_law=args.n_per_law,
        n_eval=args.n_eval,
        epochs_middle=args.epochs_middle,
        epochs_emit=args.epochs_emit,
        epochs_es=args.epochs_es,
        epochs_k=args.epochs_k,
        epochs_slot=args.epochs_slot,
        epochs_prior=args.epochs_prior,
        n_known=args.n_known,
        n_held=args.n_held,
    )
    seed = args.fresh_seed
    print(f"fresh seed {seed} arm_a", flush=True)
    a = run_arm_a(seed, ns, device)
    detail["arm_a"] = {
        "hard_t1": a["arms"]["hard_law_rebuild"]["t1_addr"],
        "es_t1": a["arms"]["energy_score_emit"]["t1_addr"],
        "soft_t1": a["arms"]["soft_mix_snap"]["t1_addr"],
        "cold_k_es": a["cold_query_k_es"],
    }
    if a["arms"]["hard_law_rebuild"]["t1_addr"] < 0.90:
        fails.append("fresh: hard_law_rebuild t1 collapsed")
    if a["arms"]["soft_mix_snap"]["t1_addr"] > 0.40:
        fails.append("fresh: soft_mix_snap unexpectedly strong")
    if a["cold_query_k_es"] > 0.50:
        fails.append("fresh: ES closes cold query-only k")

    print(f"fresh seed {seed} arm_b_sigma", flush=True)
    b_s = run_arm_b_sigma(seed, ns, device)
    detail["arm_b_sigma"] = {
        k: b_s[k]["gorilla_plus1"]
        for k in ("shared_frozen", "naked_thaw", "block_orth_cyclic", "block_orth_on_thawed_sigma")
    }
    if b_s["shared_frozen"]["gorilla_plus1"] < 0.95:
        fails.append("fresh: frozen gorilla collapsed")
    if b_s["block_orth_cyclic"]["gorilla_plus1"] < 0.95:
        fails.append("fresh: block_orth gorilla collapsed")
    if b_s["naked_thaw"]["gorilla_plus1"] > 0.50:
        fails.append("fresh: naked thaw unexpectedly strong")

    print(f"fresh seed {seed} arm_b_hebb", flush=True)
    b_h = run_arm_b_hebb(seed, ns)
    h = b_h["hebbian_outer"]
    detail["arm_b_hebb"] = h
    if h["held_with_observe_bind"] < 0.40:
        fails.append("fresh: hebbian with-bind collapsed")
    if h["held_without_observe_bind"] > 0.15:
        fails.append("fresh: hebbian without-bind honesty failed")
    if h["coords_only_orthography"] > 0.15:
        fails.append("fresh: coords-only honesty failed")

    return fails, detail


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument(
        "--experiment",
        default=str(root / "public" / "data" / "experiment_foundational_form_bakeoff.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_foundational_form_bakeoff.json"),
    )
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-vocab", type=int, default=8000)
    ap.add_argument("--n-cabinets", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-per-law", type=int, default=320)
    ap.add_argument("--n-eval", type=int, default=256)
    ap.add_argument("--epochs-middle", type=int, default=18)
    ap.add_argument("--epochs-emit", type=int, default=22)
    ap.add_argument("--epochs-es", type=int, default=22)
    ap.add_argument("--epochs-k", type=int, default=25)
    ap.add_argument("--epochs-slot", type=int, default=18)
    ap.add_argument("--epochs-prior", type=int, default=12)
    ap.add_argument("--n-known", type=int, default=20)
    ap.add_argument("--n-held", type=int, default=16)
    ap.add_argument("--fresh-seed", type=int, default=7)
    ap.add_argument("--skip-fresh", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    payload = json.loads(Path(args.experiment).read_text())
    hard = recompute(payload)
    soft: list[str] = []
    fresh_detail = {}
    if not args.skip_fresh:
        device = pick_device()
        fresh_fails, fresh_detail = fresh_seed(args, device)
        hard.extend(fresh_fails)

    # Soft: ES should remain near soft-snap (not a silent free emit win)
    es_t1 = payload["arm_a"]["emit_results"]["energy_score_emit"]["judgment"]["mean"]["t1_addr"]
    soft_t1 = payload["arm_a"]["emit_results"]["soft_mix_snap"]["judgment"]["mean"]["t1_addr"]
    hard_t1 = payload["arm_a"]["emit_results"]["hard_law_rebuild"]["judgment"]["mean"]["t1_addr"]
    if payload["arm_a"]["replaces_law_rebuild"] and es_t1 < 0.90:
        soft.append("replaces_law_rebuild claimed but ES t1 < 0.90")
    if (not payload["arm_a"]["replaces_law_rebuild"]) and es_t1 >= hard_t1 - 0.05 and es_t1 >= 0.90:
        soft.append("ES looks near hard but replaces_law_rebuild=false — check gates")

    verdict = "VERIFIED" if not hard else "NOT_VERIFIED"
    out = {
        "title": "Verify foundational-form bakeoff",
        "verdict": verdict,
        "hard_fails": hard,
        "soft_fails": soft,
        "fresh_seed": args.fresh_seed,
        "fresh_detail": fresh_detail,
        "arm_a_verdict": payload["arm_a"]["verdict"],
        "arm_b_verdict": payload["arm_b"]["verdict"],
        "summary": payload.get("summary"),
        "holes": payload.get("holes"),
        "public_beat_claim": False,
        "is_general_model": False,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({"verdict": verdict, "hard_fails": hard, "soft_fails": soft}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
