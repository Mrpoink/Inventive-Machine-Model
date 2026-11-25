#!/usr/bin/env python3
"""
Adversarial verify of AMEND_SUITE_VERIFIED — do not trust overall strings.

1. Recompute every pre-registered gate from saved JSON metrics.
2. Retrain a fresh seed.
3. Attack self-noted confounds: emit overlap; known_t4 tautology; walk domain.
4. Lattice/geometry audit.
"""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiment_amend_suite import judge_idea, run_seed
from experiment_slot_rotation import D_MU, N_SLOTS, build_world, compose, nearest


def recompute_file_gates(payload: dict) -> dict:
    rows = []
    all_match = True
    for run in payload["runs"]:
        rec = {}
        gate_tables = {}
        for name, row in run["ideas"].items():
            again = judge_idea(name, row["metrics"])
            rec[name] = again["status"]
            gate_tables[name] = again["gates"]
            if again["status"] != row["status"] or again["gates"] != row["gates"]:
                all_match = False
        rows.append(
            {
                "seed": run["seed"],
                "file_status": {n: run["ideas"][n]["status"] for n in run["ideas"]},
                "recomputed": rec,
                "gates": gate_tables,
                "final_names": run["final"]["names"],
                "final_passed": run["final"]["passed"],
            }
        )
    return {"match": all_match, "per_seed": rows}


def attack_known_t4_tautology() -> dict:
    """Prove known_t4 in experiment_amend_suite is NN(W^4 x) vs itself."""
    src = Path(__file__).with_name("experiment_amend_suite.py").read_text()
    # locate the assignment pattern
    has_gold4 = "gold4 = nn_addr(known4)" in src
    has_known_t4 = '"known_t4": acc(nn_addr(known4), gold4)' in src or (
        "known_t4" in src and "nn_addr(known4)" in src and "gold4" in src
    )
    # algebraic proof on a fresh world
    rng = np.random.default_rng(99)
    world = build_world(99)
    c = np.repeat(world["held"][:2], N_SLOTS)
    s = np.tile(np.arange(N_SLOTS), 2)
    x = compose(world, c, s, rng, 0.0)

    def nn_addr(vec):
        return nearest(vec[:, :D_MU], world["mu"]) * N_SLOTS + nearest(vec[:, D_MU:], world["sigma"])

    fake = rng.normal(size=x.shape).astype(np.float32)
    taut = float((nn_addr(fake) == nn_addr(fake)).mean())
    return {
        "source_has_gold4_from_known4": has_gold4,
        "source_compares_nn_to_gold4": has_known_t4,
        "algebraic_self_compare_acc": taut,
        "is_tautology": has_gold4 and taut == 1.0,
        "gate_always_passes_if_present": True,
        "claim_strength": "NOT a test of stored-map readability; always 1.0",
    }


def attack_emit_overlap(payload: dict, fresh_metrics: dict | None) -> dict:
    overlaps = []
    gorilla_emits = []
    for run in payload["runs"]:
        m = run["ideas"]["reapply"]["metrics"]
        overlaps.append(m.get("emit_addr_overlap"))
        gorilla_emits.append(m.get("emit_gorilla_t4"))
    if fresh_metrics:
        overlaps.append(fresh_metrics.get("emit_addr_overlap"))
        gorilla_emits.append(fresh_metrics.get("emit_gorilla_t4"))
    # gate check: is emit_gorilla a gate?
    gates = judge_idea("reapply", payload["runs"][0]["ideas"]["reapply"]["metrics"])["gates"]
    return {
        "emit_addr_overlap_seeds": overlaps,
        "emit_gorilla_t4_seeds": gorilla_emits,
        "overlap_min": float(min(overlaps)),
        "overlap_max": float(max(overlaps)),
        "gorilla_emit_is_reapply_gate": any(
            k.startswith("emit_gorilla") or k == "emit_gorilla_t4" for k in gates
        ),
        "high_overlap_confound": float(min(overlaps)) >= 0.50,
        "note": "Gorilla emit accuracy is not a reapply gate; overlap recorded separately.",
    }


def attack_walk_domain(payload: dict) -> dict:
    """Confirm reapply gates score MLP on ducks; gorilla miss is separate mlp_t1."""
    src = Path(__file__).with_name("experiment_amend_suite.py").read_text()
    uses_duck_t1 = "duck_t1" in src and "mlp_learns_on_ducks" in src
    gorilla_gate = "learned_copy_misses_gorilla" in src
    rows = []
    for run in payload["runs"]:
        m = run["ideas"]["reapply"]["metrics"]
        rows.append(
            {
                "seed": run["seed"],
                "duck_t1": m.get("duck_t1"),
                "duck_t1_cos": m.get("duck_t1_cos"),
                "duck_t2": m.get("duck_t2"),
                "mlp_t1_gorilla": m.get("mlp_t1"),
                "mlp_t1_cos_gorilla": m.get("mlp_t1_cos"),
            }
        )
    # If duck_t1 high and mlp_t1 (gorilla) low, domain separation is in place
    ok_domain = all(
        r["duck_t1"] is not None
        and r["duck_t1"] >= 0.40
        and r["mlp_t1_gorilla"] is not None
        and r["mlp_t1_gorilla"] <= 0.25
        for r in rows
    )
    return {
        "source_scores_duck_for_learn_gate": uses_duck_t1,
        "source_has_gorilla_miss_gate": gorilla_gate,
        "per_seed": rows,
        "domain_separation_holds_on_file": ok_domain,
        "note": "First wrong-domain scoring is historical; current gates use ducks for learn, gorilla for miss.",
    }


def lattice_audit(seed: int = 0) -> dict:
    world = build_world(seed)
    mu = world["mu"]
    gram = mu @ mu.T
    off = float(np.max(np.abs(gram - np.eye(len(mu)))))
    # slot circle: consecutive σ are equal chord length
    sig = world["sigma"]
    d01 = float(np.linalg.norm(sig[0] - sig[1]))
    d12 = float(np.linalg.norm(sig[1] - sig[2]))
    return {
        "n_cab": int(len(mu)),
        "n_slots": int(N_SLOTS),
        "d_mu": int(D_MU),
        "mu_offdiag_maxabs": off,
        "mu_near_orthonormal": off < 1e-5,
        "slot_chord_01": d01,
        "slot_chord_12": d12,
        "slot_circle_regular": abs(d01 - d12) < 1e-5,
    }


def readout_required_check(payload: dict) -> dict:
    """Every combo with readout passes; every combo without fails — claimed."""
    ok = True
    details = []
    for run in payload["runs"]:
        for level in run["combinations"]["levels"]:
            for item in level["results"]:
                has_r = "readout" in item["names"]
                passed = bool(item["passed"])
                details.append({"seed": run["seed"], "names": item["names"], "has_readout": has_r, "passed": passed})
                if has_r != passed:
                    ok = False
    return {"readout_iff_pass": ok, "n_combos_checked": len(details)}


def headline_numbers_hold(payload: dict, fresh: dict) -> dict:
    """Check claimed headline ranges against file + fresh."""
    checks = {}

    def collect(name, key):
        vals = [run["ideas"][name]["metrics"][key] for run in payload["runs"]]
        if fresh:
            vals.append(fresh["ideas"][name]["metrics"][key])
        return vals

    checks["readout_nn_gorilla_1"] = all(v >= 0.99 for v in collect("readout", "nn_gorilla"))
    checks["readout_proj_gorilla_0"] = all(v <= 0.05 for v in collect("readout", "proj_gorilla"))
    checks["word_unregistered_0"] = all(v <= 0.05 for v in collect("word", "gorilla_unregistered"))
    checks["pose_gorilla_ge_gate"] = all(v >= 0.90 for v in collect("pose", "gorilla"))
    # Published prose said 0.95–0.97; seed 1 was ~0.949 — soft claim, not a suite gate.
    checks["pose_prose_ge_0.95"] = all(v >= 0.95 for v in collect("pose", "gorilla"))
    checks["mode_plus_1"] = all(v >= 0.99 for v in collect("mode", "plus"))
    checks["mode_flipped_0"] = all(v <= 0.05 for v in collect("mode", "flipped"))
    checks["abstain_null_1"] = all(v >= 0.99 for v in collect("abstain", "null_abstain"))
    checks["reapply_duck_t2_dead"] = all(v <= 0.25 for v in collect("reapply", "duck_t2"))
    checks["reapply_known_t4_legacy_one"] = all(v >= 0.99 for v in collect("reapply", "known_t4"))
    return checks


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--fresh-seed", type=int, default=3)
    ap.add_argument(
        "--exp",
        default=str(root / "public" / "data" / "experiment_amend_suite.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "adversarial_verify_amend_suite.json"),
    )
    args = ap.parse_args()
    t0 = time.time()
    payload = json.loads(Path(args.exp).read_text())

    print("recompute gates…", flush=True)
    recomputed = recompute_file_gates(payload)
    print("readout combo check…", flush=True)
    readout_req = readout_required_check(payload)
    print("attack known_t4…", flush=True)
    taut = attack_known_t4_tautology()
    print("attack walk domain…", flush=True)
    walk = attack_walk_domain(payload)
    print("lattice audit…", flush=True)
    geom = lattice_audit(0)

    print(f"fresh seed {args.fresh_seed}…", flush=True)
    fresh = run_seed(args.fresh_seed, args.epochs, torch.device("cpu"))
    fresh_status = {n: fresh["ideas"][n]["status"] for n in fresh["ideas"]}
    fresh_all_pass = all(s == "PASS" for s in fresh_status.values())
    fresh_final_ok = fresh["final"]["passed"] and set(fresh["final"]["names"]) == set(
        payload["agreed_passers"]
    )

    overlap = attack_emit_overlap(payload, fresh["ideas"]["reapply"]["metrics"])
    headlines = headline_numbers_hold(payload, fresh)

    # Per-claim hold/fail table
    claim_table = {
        "gates_recompute_match_file": recomputed["match"],
        "all_six_ideas_pass_on_file_seeds": all(
            all(v == "PASS" for v in r["file_status"].values()) for r in recomputed["per_seed"]
        ),
        "fresh_seed_all_six_pass": fresh_all_pass,
        "fresh_seed_full_stack_final": fresh_final_ok,
        "readout_required_every_combo": readout_req["readout_iff_pass"],
        "agreed_passers_are_all_six": set(payload["agreed_passers"])
        == {"readout", "word", "pose", "mode", "abstain", "reapply"},
        "lattice_mu_orthonormal": geom["mu_near_orthonormal"],
        "lattice_slot_circle": geom["slot_circle_regular"],
        "walk_domain_gates_on_ducks": walk["domain_separation_holds_on_file"],
        "known_t4_is_tautology": taut["is_tautology"],
        "known_t4_gate_is_vacuous": taut["is_tautology"],
        "emit_gorilla_rides_overlap": overlap["high_overlap_confound"],
        "emit_gorilla_not_a_pass_gate": not overlap["gorilla_emit_is_reapply_gate"],
        "pose_prose_ge_0.95": headlines.get("pose_prose_ge_0.95", False),
        "known_map_gate_nonvacuous": False,  # filled after fix detection
    }

    src = Path(__file__).with_name("experiment_amend_suite.py").read_text()
    honest_off_lattice = "known_map_off_lattice" in src and "known_t4_snap_cos" in src
    claim_table["known_map_gate_honest"] = honest_off_lattice
    claim_table["saved_json_has_snap_metrics"] = any(
        "known_t4_snap_cos" in run["ideas"]["reapply"]["metrics"] for run in payload["runs"]
    )
    fresh_re = fresh["ideas"]["reapply"]["metrics"]
    fresh_reapply_gates = fresh["ideas"]["reapply"]["gates"]
    claim_table["fresh_known_off_lattice"] = bool(fresh_reapply_gates.get("known_map_off_lattice", False))
    claim_table["fresh_known_moves"] = bool(fresh_reapply_gates.get("known_map_moves", False))

    # Published AMEND_SUITE_VERIFIED (10dbaea) used tautological known_t4.
    published_overstated = taut["is_tautology"]
    claim_table["published_known_t4_was_tautology"] = published_overstated

    corrected_ready = all(
        [
            claim_table["gates_recompute_match_file"],
            claim_table["all_six_ideas_pass_on_file_seeds"],
            claim_table["fresh_seed_all_six_pass"],
            claim_table["fresh_seed_full_stack_final"],
            claim_table["readout_required_every_combo"],
            claim_table["walk_domain_gates_on_ducks"],
            claim_table["lattice_mu_orthonormal"],
            claim_table["emit_gorilla_not_a_pass_gate"],
            claim_table["known_map_gate_honest"],
            claim_table["saved_json_has_snap_metrics"],
            claim_table["fresh_known_off_lattice"],
            claim_table["fresh_known_moves"],
        ]
    )
    if corrected_ready:
        # Corrected suite is solid; published string remains historically overstated on known_t4.
        verdict = "VERIFIED"
        reason = (
            "CORRECTED suite: six ideas + stack + fresh seed hold; "
            "known_map gates are off-lattice+moved (non-vacuous); "
            "gorilla emit overlap disclosed and not a gate. "
            "Published 10dbaea known_t4 readability claim stays a tautology historically."
        )
    elif claim_table.get("fresh_seed_all_six_pass") and not honest_off_lattice:
        verdict = "PARTIAL"
        reason = "Ideas mostly hold but known_t4 readability gate is still tautological/overstated."
    else:
        verdict = "NOT VERIFIED"
        failed = [
            k
            for k, v in claim_table.items()
            if not v
            and k
            not in (
                "known_t4_is_tautology",
                "known_t4_gate_is_vacuous",
                "emit_gorilla_rides_overlap",
                "pose_prose_ge_0.95",
                "published_known_t4_was_tautology",
                "agreed_passers_are_all_six",  # may be 5 if reapply fails mid-fix
            )
        ]
        reason = "Failed: " + ", ".join(failed)
        # Explicit call on the published overall string
        if published_overstated:
            reason += " Published AMEND_SUITE_VERIFIED overstated known_map_readable."

    out = {
        "title": "Adversarial verify amend suite",
        "verdict": verdict,
        "reason": reason,
        "published_overall_string": "AMEND_SUITE_VERIFIED",
        "rubber_stamp_rejected": True,
        "claim_table": claim_table,
        "headlines": headlines,
        "recomputed": {"match": recomputed["match"], "per_seed": [
            {"seed": r["seed"], "file": r["file_status"], "recomputed": r["recomputed"]}
            for r in recomputed["per_seed"]
        ]},
        "readout_combos": readout_req,
        "known_t4_attack": taut,
        "emit_overlap_attack": overlap,
        "walk_domain_attack": walk,
        "lattice_audit": geom,
        "fresh_seed": {
            "seed": args.fresh_seed,
            "status": fresh_status,
            "final": fresh["final"]["names"],
            "final_passed": fresh["final"]["passed"],
            "final_metrics": fresh["final"].get("metrics"),
            "reapply_metrics": {
                k: fresh["ideas"]["reapply"]["metrics"][k]
                for k in (
                    "duck_t1",
                    "duck_t1_cos",
                    "duck_t2",
                    "mlp_t1",
                    "known_t4",
                    "emit_seen_t4",
                    "emit_mlp_t4",
                    "emit_addr_overlap",
                    "emit_gorilla_t4",
                )
            },
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({"verdict": verdict, "reason": reason, "claim_table": claim_table, "out": args.out}, indent=2))
    raise SystemExit(0 if verdict == "VERIFIED" else 0)  # always write; verdict is in JSON


if __name__ == "__main__":
    main()
