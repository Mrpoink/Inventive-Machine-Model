"""Re-check a saved stage-1d scorecard. This is the in-package audit.

It does not retrain unless `--rerun` is passed, and then it retrains the blind
seed only. The later independent verify is a different model.
"""

from __future__ import annotations

import json
import sys

from imm_encoder_bridge_stage1d.audit import audit_sources
from imm_encoder_bridge_stage1d.campaign import (
    PUBLIC_PATH,
    gate_hash,
    load_gates,
    oracle_ok,
    run_seed,
    world_identity,
)
from imm_encoder_bridge_stage1d.world import contains_held, memoryless_mixture, train_epoch

OUT = PUBLIC_PATH.with_name("verify_encoder_bridge_stage1d.json")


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
    blind = payload.get("blind")
    winner = payload["verdict"]["winner"]
    if blind is None:
        hard.append("blind_missing")
    else:
        arm = blind["arms"][winner]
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
            again["arms"][winner]["held"]["primary"] - blind["arms"][winner]["held"]["primary"]
        )
        if rerun_gap > 1e-4:
            hard.append("repeat_mismatch")
    hard = sorted(set(hard))
    report = {
        "hard_fails": hard,
        "scorecard_hard_fails": payload["verdict"]["hard_fails"],
        "overall": payload["verdict"]["overall"],
        "winner": winner,
        "gate_0": payload["verdict"]["gate_0"],
        "gate_a": payload["verdict"]["gate_a"],
        "gate_b": payload["verdict"]["gate_b"],
        "gate_c": payload["verdict"]["gate_c"],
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
