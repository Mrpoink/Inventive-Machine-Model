"""Re-check the saved stage-1 run. This is the in-pass audit, not the later independent model.

It rebuilds the train stream for the blind seed, re-reads the gate hash, and
applies the trap rules already stored on the scorecard. `--rerun` trains seed 8 again.
"""

from __future__ import annotations

import json
import sys

import numpy as np

from imm_encoder_bridge_stage1.audit import audit_sources
from imm_encoder_bridge_stage1.campaign import PUBLIC_PATH, gate_hash, load_gates, run_seed
from imm_encoder_bridge_stage1.world import contains_held, memoryless_mixture, train_epoch

OUT = PUBLIC_PATH.with_name("verify_encoder_bridge_stage1.json")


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
    probe = train_epoch(int(gates["blind_seed"]), 0)
    if any(contains_held(ep["tokens"]) for ep in probe):
        hard.append("held_noun_in_train")
    blind = payload.get("blind")
    if blind is None:
        hard.append("blind_missing")
    else:
        dot = blind["arms"]["orthogonal"]["ambient_dot"]
        if dot > 1e-5:
            hard.append("orthogonality")
        if not blind["arms"]["orthogonal"]["embedding_frozen"]:
            hard.append("held_embedding_moved")
        if not blind["arms"]["orthogonal"]["future_stable"]:
            hard.append("future_peek")
    rerun_gap = None
    if "--rerun" in sys.argv:
        again = run_seed(int(gates["blind_seed"]), gates, scored=True)
        rerun_gap = abs(
            again["arms"]["orthogonal"]["held"]["primary"] - blind["arms"]["orthogonal"]["held"]["primary"]
        )
        if rerun_gap > 1e-4:
            hard.append("repeat_mismatch")
    hard = sorted(set(hard))
    # The pass reports the scorecard's own hard_fails. A new finding is added, not dropped.
    report = {
        "hard_fails": hard,
        "scorecard_hard_fails": payload["verdict"]["hard_fails"],
        "overall": payload["verdict"]["overall"],
        "gate_a": payload["verdict"]["gate_a"],
        "gate_b": payload["verdict"]["gate_b"],
        "gate_c": payload["verdict"]["gate_c"],
        "blind_seed": gates["blind_seed"],
        "rerun_gap": rerun_gap,
        "public_beat_claim": False,
        "is_general_model": False,
        "train_episodes_checked": len(probe),
        "empty_thought_absmax": None if blind is None else blind["empty_thought_absmax"],
    }
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps(report, indent=2))
    if hard != list(payload["verdict"]["hard_fails"]) and set(hard) - set(payload["verdict"]["hard_fails"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
