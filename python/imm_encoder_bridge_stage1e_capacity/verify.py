"""Re-check a saved stage-1e capacity scorecard. This is the in-package audit.

It does not retrain unless `--rerun` is passed, and then it retrains the blind
seed only. The later independent verify is a different model.
"""

from __future__ import annotations

import json
import sys

from imm_encoder_bridge_stage1e_capacity.audit import audit_sources
from imm_encoder_bridge_stage1e_capacity.campaign import (
    PUBLIC_PATH,
    gate_hash,
    load_gates,
    load_locked_stage1d,
    oracle_ok,
    run_seed,
    world_identity,
)
from imm_encoder_bridge_stage1e_capacity.model import PARAM_MAX, PARAM_MIN, assert_capacity_band
from imm_encoder_bridge_stage1e_capacity.world import contains_held, memoryless_mixture, train_epoch

OUT = PUBLIC_PATH.with_name("verify_encoder_bridge_stage1e_capacity.json")


def main() -> None:
    gates = load_gates()
    payload = json.loads(PUBLIC_PATH.read_text())
    hard = list(payload["verdict"]["hard_fails"])
    if payload.get("gate_hash") != gate_hash(gates):
        hard.append("gate_hash")
    if audit_sources():
        hard.append("test_time_rebuild")
    if abs(memoryless_mixture() - float(gates["memoryless_mixture"])) > 1e-12:
        hard.append("mixture")
    oracle = oracle_ok(gates)
    if not oracle["pass"]:
        hard.append("oracle_below_099")
    identity = world_identity(gates)
    if not identity["world_matches_stage1"] or not identity["thought_matches_stage1"]:
        hard.append("world_changed")
    if not identity["world_matches_gates"] or not identity["thought_matches_gates"]:
        hard.append("world_hash")
    probe = train_epoch(int(gates["blind_seed"]), 0)
    if any(contains_held(ep["tokens"]) for ep in probe):
        hard.append("held_noun_in_train")
    locked = load_locked_stage1d(gates)
    if int(locked["params"]["split_trunk"]) != int(gates["capacity"]["reference_split_trunk_params"]):
        hard.append("locked_split_params")
    if int(locked["params"]["unfactored"]) != int(gates["capacity"]["reference_unfactored_55k_params"]):
        hard.append("locked_unfactored_params")
    blind = payload.get("blind")
    if blind is None:
        hard.append("blind_missing")
    else:
        arm = blind["arms"]["unfactored"]
        try:
            assert_capacity_band(int(arm["n_params"]), PARAM_MIN, PARAM_MAX)
        except RuntimeError:
            hard.append("params_out_of_band")
        if arm["ambient_dot"] > 1e-5:
            hard.append("placement_broken")
        if not arm["embedding_frozen"]:
            hard.append("held_embedding_moved")
        if not arm["future_stable"]:
            hard.append("future_peek")
        if arm["norms"]["held_train_gap"] > float(gates["norm_gap_max"]):
            hard.append("norm_parity")
    seeds = [row["seed"] for row in payload["seeds"] if not row.get("repeat")]
    if seeds != list(gates["scored_seeds"]):
        hard.append("seed_pool")
    rerun_gap = None
    if "--rerun" in sys.argv:
        again = run_seed(int(gates["blind_seed"]), gates, scored=True)
        rerun_gap = abs(
            again["arms"]["unfactored"]["held"]["primary"] - blind["arms"]["unfactored"]["held"]["primary"]
        )
        if rerun_gap > 1e-4:
            hard.append("repeat_mismatch")
    hard = sorted(set(hard))
    report = {
        "hard_fails": hard,
        "scorecard_hard_fails": payload["verdict"]["hard_fails"],
        "overall": payload["verdict"]["overall"],
        "n_params": payload["verdict"].get("n_params"),
        "oracle_min": oracle["min"],
        "world_matches_stage1": identity["world_matches_stage1"],
        "repeat_gap": payload.get("repeat_gap"),
        "rerun_gap": rerun_gap,
        "n_seeds": len(seeds),
        "public_beat_claim": False,
        "is_general_model": False,
    }
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps(report, indent=2))
    if hard:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
