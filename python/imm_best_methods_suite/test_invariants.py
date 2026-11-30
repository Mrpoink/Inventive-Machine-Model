"""Invariants for the stability suite. Seed 100 is excluded from the score."""

from __future__ import annotations

import unittest

import numpy as np

from imm_best_methods_suite.encoder import encode_history
from imm_best_methods_suite.protocol import COUNT_KEYS, judge_campaign, load_gates, run_seed
from imm_best_methods_suite.world import build_world


def _arm(**overrides) -> dict:
    row = {key: 0 for key in COUNT_KEYS}
    row["seed_k"] = []
    row["margins"] = []
    row.update(overrides)
    return row


def _passing(gates: dict) -> dict:
    arms = {}
    for meta in gates["arms"]:
        name = meta["name"]
        if name in ("known_law_emit", "frozen_sigma_decode", "invent_bind", "pooled_birth_far", "invent_no_bind", "pooled_birth_spike", "per_cabinet_sigma"):
            arms[name] = _arm()
        elif name == "label_shuffle":
            arms[name] = _arm(k_correct=2726, k_n=12800, seed_k=[0.213, 0.210, 0.208, 0.220, 0.214])
        else:
            arms[name] = _arm(
                k_correct=640,
                k_n=3200,
                nontie_correct=608,
                nontie_n=3040,
                tie_correct=32,
                tie_n=160,
                emit_correct=700,
                emit_n=3200,
                seed_k=[0.20, 0.20, 0.20, 0.20, 0.20],
            )
    arms["composed_two_step"] = _arm(
        k_correct=3120, k_n=3200, nontie_correct=3040, nontie_n=3040, tie_correct=80, tie_n=160,
        emit_correct=3200, emit_n=3200, seed_k=[0.975, 0.975, 0.975, 0.975, 0.975],
    )
    arms["one_step_factorized"] = _arm(
        k_correct=3120, k_n=3200, nontie_correct=3040, nontie_n=3040, tie_correct=80, tie_n=160,
        emit_correct=3200, emit_n=3200, seed_k=[0.975] * 5,
    )
    arms["rebuild_fit_after"] = _arm(
        k_correct=3120, k_n=3200, nontie_correct=3040, nontie_n=3040, tie_correct=80, tie_n=160,
        emit_correct=3200, emit_n=3200, seed_k=[0.975] * 5,
    )
    arms["frozen_unrolled"] = _arm(
        k_correct=3120, k_n=3200, nontie_correct=3040, nontie_n=3040, tie_correct=80, tie_n=160,
        emit_correct=3200, emit_n=3200, unroll_same=3200, unroll_n=3200, seed_k=[0.975] * 5,
    )
    arms["known_law_emit"] = _arm(emit_correct=3200, emit_n=3200, t1_correct=3200, t1_n=3200)
    arms["icl_demo_vote"] = _arm(
        k_correct=3200, k_n=3200, nontie_correct=3040, nontie_n=3040, tie_correct=160, tie_n=160,
        emit_correct=3200, emit_n=3200, seed_k=[1.0] * 5,
    )
    arms["frozen_sigma_decode"] = _arm(emit_correct=9600, emit_n=9600)
    arms["invent_bind"] = _arm(emit_correct=160, emit_n=160)
    arms["pooled_birth_far"] = _arm(emit_correct=80, emit_n=80)
    arms["two_step_argmax"] = _arm(
        k_correct=3120, k_n=3200, nontie_correct=3040, nontie_n=3040, tie_correct=80, tie_n=160,
        emit_correct=3200, emit_n=3200, seed_k=[0.975] * 5,
    )
    arms["invent_no_bind"] = _arm(emit_correct=0, emit_n=160)
    arms["pooled_birth_spike"] = _arm(emit_correct=0, emit_n=80)
    arms["per_cabinet_sigma"] = _arm(emit_correct=80, emit_n=3200)
    arms["free_ridge_emit"] = _arm(
        k_correct=640, k_n=3200, emit_correct=700, emit_n=3200, seed_k=[0.2] * 5,
        nontie_correct=608, nontie_n=3040, tie_correct=32, tie_n=160,
    )
    arms["copy_frame_emit"] = _arm(
        k_correct=640, k_n=3200, emit_correct=720, emit_n=3200, seed_k=[0.2] * 5,
        nontie_correct=608, nontie_n=3040, tie_correct=32, tie_n=160,
    )
    arms["icl_ridge_map"] = _arm(
        k_correct=700, k_n=3200, emit_correct=400, emit_n=3200, seed_k=[0.22] * 5,
        nontie_correct=640, nontie_n=3040, tie_correct=60, tie_n=160,
    )
    mechanism = {
        "decode_exact": True,
        "double_fit": True,
        "future_changes": 0,
        "cabinets_overlap": 0,
        "law_share_ok": True,
        "tie_set_ok": True,
        "birth_near_correct": 0,
        "birth_near_n": 80,
    }
    return {"arms": arms, "mechanism": mechanism}


class JudgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.gates = load_gates()

    def test_survive_keeps_query_only_open(self) -> None:
        judge = judge_campaign(_passing(self.gates), self.gates)
        self.assertEqual(judge["overall"], "SURVIVE")
        self.assertFalse(judge["query_only_open_k_fixed"])
        self.assertFalse(judge["public_beat_claim"])
        self.assertFalse(judge["is_general_model"])
        self.assertEqual(judge["arm_verdicts"]["single_frame"], "FAIL")
        self.assertEqual(judge["arm_verdicts"]["invent_no_bind"], "FAIL")
        self.assertEqual(judge["arm_verdicts"]["composed_two_step"], "SURVIVE")
        self.assertEqual(judge["voids"], [])

    def test_closed_hole_is_void_not_a_fix(self) -> None:
        pooled = _passing(self.gates)
        pooled["arms"]["single_frame"]["k_correct"] = 2000
        judge = judge_campaign(pooled, self.gates)
        self.assertEqual(judge["overall"], "VOID")
        self.assertEqual(judge["arm_verdicts"]["single_frame"], "VOID")
        self.assertFalse(judge["query_only_open_k_fixed"])

    def test_missed_two_step_fails(self) -> None:
        pooled = _passing(self.gates)
        pooled["arms"]["composed_two_step"]["k_correct"] = 1000
        pooled["arms"]["composed_two_step"]["nontie_correct"] = 900
        pooled["arms"]["composed_two_step"]["seed_k"] = [0.3] * 5
        pooled["arms"]["one_step_factorized"]["k_correct"] = 1000
        pooled["arms"]["one_step_factorized"]["seed_k"] = [0.3] * 5
        judge = judge_campaign(pooled, self.gates)
        self.assertEqual(judge["overall"], "FAIL")

    def test_side_rail_miss_is_partial(self) -> None:
        pooled = _passing(self.gates)
        pooled["arms"]["icl_demo_vote"]["k_correct"] = 400
        pooled["arms"]["icl_demo_vote"]["seed_k"] = [0.125] * 5
        judge = judge_campaign(pooled, self.gates)
        self.assertEqual(judge["overall"], "PARTIAL")
        self.assertIn("icl_demo", judge["rail_misses"])
        self.assertFalse(judge["query_only_open_k_fixed"])

    def test_above_ceiling_voids(self) -> None:
        pooled = _passing(self.gates)
        pooled["arms"]["composed_two_step"]["k_correct"] = 3200
        judge = judge_campaign(pooled, self.gates)
        self.assertEqual(judge["overall"], "VOID")
        self.assertIn("above_ceiling", judge["voids"])


class MechanismTests(unittest.TestCase):
    def test_encoder_rejects_the_future_frame(self) -> None:
        gates = load_gates()
        world = build_world(100, gates)
        history = np.zeros((2, 4, gates["d"]))
        with self.assertRaises(RuntimeError):
            encode_history(history, world, 2, float(gates["sigma_radius"]))

    def test_excluded_seed_decodes_and_keeps_the_tie(self) -> None:
        gates = load_gates()
        out = run_seed(100, gates, double_fit=True, shuffle=False)
        self.assertTrue(out["mechanism"]["decode_exact"])
        self.assertTrue(out["mechanism"]["tie_set_ok"])
        self.assertTrue(out["mechanism"]["double_fit"])
        self.assertEqual(out["mechanism"]["future_changes"], 0)
        self.assertEqual(out["mechanism"]["cabinets_overlap"], 0)
        self.assertEqual(out["arms"]["invent_bind"]["emit_correct"], out["arms"]["invent_bind"]["emit_n"])
        self.assertEqual(out["arms"]["invent_no_bind"]["emit_correct"], 0)
        self.assertEqual(out["arms"]["pooled_birth_spike"]["emit_correct"], 0)
        self.assertEqual(out["arms"]["pooled_birth_far"]["emit_correct"], out["arms"]["pooled_birth_far"]["emit_n"])
        self.assertEqual(out["mechanism"]["birth_near_correct"], 0)


if __name__ == "__main__":
    unittest.main()
