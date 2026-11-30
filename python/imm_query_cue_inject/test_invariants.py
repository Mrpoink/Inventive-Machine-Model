"""Geometry and gate-logic checks. This file does not fit the campaign."""

from __future__ import annotations

import ast
import copy
import inspect
import json
from pathlib import Path

import numpy as np

from imm_query_cue_inject.chooser import fit_linear, score_split
from imm_query_cue_inject.gates import EXPECTED_GATE_HASH, GATE_BLOB, load_gates
from imm_query_cue_inject.protocol import judge
from imm_query_cue_inject.world import LAW_KINDS, apply_law, build_world, queries, sample_rows

PREREGISTER = Path(
    "/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/docs/query-cue-inject-preregister.md"
)
PACKAGE = Path(__file__).resolve().parent


def test_preregister_matches_blob() -> None:
    text = PREREGISTER.read_text()
    assert EXPECTED_GATE_HASH in text
    assert "before any chooser fit" in text
    start = text.index("```json") + len("```json")
    body = text[start : text.index("```", start)]
    assert json.loads(body) == json.loads(GATE_BLOB)
    gates = load_gates()
    assert gates["alpha"] == 0.5
    assert gates["step_baseline"]["counts_as_win"] is False


def test_package_has_no_prior_campaign_imports() -> None:
    for path in PACKAGE.glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            for name in names:
                if name == "imm" or name.startswith("imm.") or name.startswith("experiment_"):
                    raise AssertionError(f"{path.name} imports {name}")


def test_laws_stay_inside_the_split() -> None:
    train = np.arange(0, 24, dtype=np.int64)
    held = np.arange(24, 32, dtype=np.int64)
    cabinets = np.array([15, 23, 0, 1, 8], dtype=np.int64)
    slots = np.array([15, 14, 1, 0, 3], dtype=np.int64)
    laws = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    out_c, out_s = apply_law(cabinets, slots, laws, train, 16)
    assert out_s.tolist() == [0, 1, 15, 0, 3]
    assert out_c.tolist() == [15, 23, 0, 1, 9]
    wrapped, _ = apply_law(np.array([23]), np.array([0]), np.array([4]), train, 16)
    assert wrapped.tolist() == [0]
    held_c = np.array([31, 24], dtype=np.int64)
    held_s = np.array([2, 2], dtype=np.int64)
    held_k = np.array([4, 3], dtype=np.int64)
    moved_c, moved_s = apply_law(held_c, held_s, held_k, held, 16)
    assert moved_c.tolist() == [24, 24]
    assert moved_s.tolist() == [2, 2]
    crossed = False
    try:
        apply_law(np.array([23]), np.array([0]), np.array([4]), held, 16)
    except KeyError:
        crossed = True
    assert crossed


def test_query_is_address_plus_tag() -> None:
    gates = load_gates()
    world = build_world(4, gates)
    rng = np.random.default_rng(4 + int(gates["rng_offset"]["train_k"]))
    cabinets, slots, laws = sample_rows(world.train_cabinets, 16, 1, 5, rng)
    tagged = queries(cabinets, slots, laws, world, 0.5)
    plain = queries(cabinets, slots, laws, world, 0.0)
    assert tagged.shape[1] == 24
    assert np.allclose(tagged - plain, 0.5 * world.directions[laws])
    assert np.allclose(np.linalg.norm(world.mu, axis=1), 1.0)
    assert np.allclose(np.linalg.norm(world.sigma, axis=1), gates["slot_scale"])
    assert tuple(gates["law_names"]) == LAW_KINDS


def test_toy_tags_are_linearly_separable() -> None:
    gates = load_gates()
    rng = np.random.default_rng(12345)
    basis, _ = np.linalg.qr(rng.normal(size=(24, 5)))
    directions = basis.T
    labels = np.tile(np.arange(5, dtype=np.int64), 40)
    features = directions[labels]
    weights, bias = fit_linear(features, labels, gates)
    scored = score_split(weights, bias, features, labels)
    assert weights.shape == (5, 24)
    assert scored["accuracy"] >= 0.99


def _clean():
    gates = load_gates()
    seeds = {}
    quiet = {
        "query_accuracy": 0.9,
        "alpha0_accuracy": 0.2,
        "shuffle_accuracy": 0.2,
        "cue_removed_accuracy": 0.2,
        "constant_accuracy": 0.2,
        "train_fraction": [0.2, 0.2, 0.2, 0.2, 0.2],
        "test_fraction": [0.2, 0.2, 0.2, 0.2, 0.2],
        "mi_gap": {key: 0.0 for key in ("train_cabinet", "train_slot", "test_cabinet", "test_slot")},
    }
    for seed in gates["seeds"]:
        seeds[int(seed)] = copy.deepcopy(quiet)
    pooled = {
        "query": {"accuracy": 0.9, "wilson_low": 0.8, "mean_margin": 0.4},
        "alpha0": {"accuracy": 0.2},
        "shuffle": {"accuracy": 0.2},
        "cue_removed": {"accuracy": 0.2},
    }
    return seeds, pooled, gates


def test_judge_survive_fail_and_void() -> None:
    assert "step" not in inspect.signature(judge).parameters
    seeds, pooled, gates = _clean()
    survived = judge(seeds, pooled, gates)
    assert survived["verdict"] == "SURVIVE"
    assert survived["winner"] == "query_cue_linear"
    assert survived["is_general_model"] is False
    assert survived["query_only_open_k"] is False
    assert survived["step_counts_as_win"] is False

    missed = copy.deepcopy(seeds)
    for row in missed.values():
        row["query_accuracy"] = 0.22
    missed_pool = copy.deepcopy(pooled)
    missed_pool["query"] = {"accuracy": 0.22, "wilson_low": 0.2, "mean_margin": 0.01}
    failed = judge(missed, missed_pool, gates)
    assert failed["verdict"] == "FAIL"
    assert failed["winner"] == "NONE"

    leaked = copy.deepcopy(seeds)
    leaked_pool = copy.deepcopy(pooled)
    leaked_pool["alpha0"] = {"accuracy": 0.8}
    voided = judge(leaked, leaked_pool, gates)
    assert voided["verdict"] == "VOID"
    assert voided["winner"] == "NONE"
    assert voided["fail_reasons"] == []


def main() -> None:
    test_preregister_matches_blob()
    test_package_has_no_prior_campaign_imports()
    test_laws_stay_inside_the_split()
    test_query_is_address_plus_tag()
    test_toy_tags_are_linearly_separable()
    test_judge_survive_fail_and_void()
    print("invariants ok")


if __name__ == "__main__":
    main()
