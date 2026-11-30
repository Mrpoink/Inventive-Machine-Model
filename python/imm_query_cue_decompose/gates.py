"""Pre-registered gates, arm table, and gate hash for the query-cue decompose run."""

from __future__ import annotations

import hashlib
import json

LAW_NAMES = ("plus1", "plus3", "mirror", "stay", "hypernym")
N_LAWS = len(LAW_NAMES)

WORLDS = ("canonical", "cued")

ARMS: dict[str, dict[str, object]] = {
    "law_axis_projection": {
        "role": "attempt",
        "eligible": True,
        "observation": "x",
        "family": "project x onto each law's principal action subspace, plus action norm and x·action",
    },
    "neighbor_jump": {
        "role": "attempt",
        "eligible": True,
        "observation": "x",
        "family": "decode x on the vocabulary, then per law: does the jump land in the vocabulary, does it move, target-cabinet fill",
    },
    "decompose_both": {
        "role": "attempt",
        "eligible": True,
        "observation": "x",
        "family": "law_axis_projection and neighbor_jump features concatenated",
    },
    "raw_x": {
        "role": "baseline",
        "eligible": False,
        "observation": "x",
        "family": "same chooser on raw x, no decomposition",
    },
    "constant_prior": {
        "role": "chance_control",
        "eligible": False,
        "observation": "none",
        "family": "majority train label",
    },
    "bayes_ceiling": {
        "role": "ceiling",
        "eligible": False,
        "observation": "x plus the true generator",
        "family": "posterior over k given the address under the data generator; best any f(x) can do",
    },
    "oracle_rebuild": {
        "role": "protocol_control",
        "eligible": False,
        "observation": "gold k",
        "family": "gold k, then law and rebuild",
    },
}

ELIGIBLE = tuple(name for name, spec in ARMS.items() if spec["eligible"])
CHOOSER_ARMS = ("law_axis_projection", "neighbor_jump", "decompose_both", "raw_x")

GATES: dict[str, object] = {
    "seeds": [0, 1, 2, 3],
    "fresh_seed": 7,
    "debug_seed_excluded": 100,
    "wrong_vocab_salt": 1000,
    "trap_salt": 11,
    "n_laws": N_LAWS,
    "law_names": list(LAW_NAMES),
    "d_mu": 56,
    "d_slot": 8,
    "n_slots": 16,
    "slot_scale": 0.35,
    "n_train_cab": 24,
    "n_held_cab": 8,
    "train_reps": 6,
    "test_reps": 8,
    "cued_occupancy": 0.5,
    "cued_min_slots_per_cab": 4,
    "cued_ask_rule": "k uniform over moving laws whose jump lands in the vocabulary; stay only if none land",
    "canonical_ask_rule": "k uniform over all five laws, independent of the address",
    "axis_rank": 4,
    "hidden": 64,
    "epochs": 40,
    "batch": 256,
    "lr": 0.003,
    "weight_decay": 0.0001,
    "path_steps": 4,
    "eval_split": "held_out_cabinets",
    "test_time_inputs": "x only; no after-state y, no mode bits, no demos",
    "chance_canonical": 0.2,
    "primary_world": "canonical",
    "primary_k_min": 0.30,
    "primary_wilson_lower_gt": 0.20,
    "primary_trap_k_max": 0.25,
    "secondary_world": "cued",
    "secondary_lift_over_prior_min": 0.10,
    "secondary_bayes_lift_fraction_min": 0.75,
    "secondary_trap_over_prior_max": 0.05,
    "bayes_slack": 0.03,
    "mi_gap_max_bits": 0.05,
    "n_mi_shuffles": 20,
    "constant_prior_canonical_max": 0.25,
    "oracle_t1_min": 1.0,
}


def gate_blob() -> str:
    return json.dumps({"arms": ARMS, "gates": GATES}, sort_keys=True, separators=(",", ":"))


def gate_hash() -> str:
    return hashlib.sha256(gate_blob().encode("utf-8")).hexdigest()
