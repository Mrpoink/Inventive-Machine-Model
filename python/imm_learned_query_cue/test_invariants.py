"""Checks that do not score seeds 0, 1, 2, 3, or 7."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np

from imm_learned_query_cue.model import assert_eval_is_query_only, eval_marked_query, probe_gradients, writer_mark
from imm_learned_query_cue.protocol import judge_campaign, load_gate, wilson_low
from imm_learned_query_cue.world import make_bank, pair_rebuild_max_abs, sample_rows, stream

FORBIDDEN = (
    "imm_query_cue_inject",
    "imm_query_cue_distill",
    "imm_query_cue_decompose",
    "experiment_query_only",
    "law_scorer",
)


def _arm(correct: int, n: int, margin: float, demo: float | None) -> dict:
    return {
        "correct": correct,
        "n": n,
        "accuracy": correct / n,
        "mean_margin": margin,
        "margin_sum": margin * n,
        "train_accuracy": 0.5,
        "train_target_accuracy": 0.5,
        "confusion": [],
        "pred_hash": "x",
        "demo_head_accuracy": demo,
        "mark_mean_norm": 0.1,
        "mark_between_l2": 0.1,
    }


def _seed(writer_correct: int, control_correct: int, demo: float, prior: float, mi: float) -> dict:
    n = 512
    return {
        "learned_writer": _arm(writer_correct, n, 0.2 if writer_correct > 200 else 0.01, demo),
        "mark_dropped": _arm(control_correct, n, 0.01, demo),
        "no_writer": _arm(control_correct, n, 0.01, None),
        "shuffled": _arm(control_correct, n, 0.01, 0.2),
        "alpha0": _arm(control_correct, n, 0.01, demo),
        "class_fraction_train": [0.2, 0.2, 0.2, 0.2, 0.2],
        "class_fraction_test": [0.2, 0.2, 0.2, 0.2, 0.2],
        "pair_rebuild_max_abs": 0.0,
        "mi_gap": {"cabinet_train": mi, "slot_train": mi, "cabinet_test": mi, "slot_test": mi},
        "invariance_max_abs": 0.0,
        "mark_dropped_logit_gap": 0.0,
        "mark_vs_eval_max_abs": 0.0,
        "constant_prior_accuracy": prior,
    }


def _coupled(correct: int) -> dict:
    rec = _seed(correct, 100, 0.95, 0.25, 0.0)
    rec["mi_gap"] = {}
    rec["class_fraction_train"] = [0.25, 0.1875, 0.1875, 0.1875, 0.1875]
    rec["class_fraction_test"] = [0.25, 0.1875, 0.1875, 0.1875, 0.1875]
    return rec


def test_wilson_matches_published_inject_interval() -> None:
    low = wilson_low(2415, 2560, 1.959963984540054)
    if abs(low - 0.9337228842213556) > 1e-12:
        raise AssertionError(low)


def test_bank_is_orthonormal_and_splits_are_disjoint() -> None:
    gate = load_gate()
    bank = make_bank(0, gate)
    gram = bank.mu @ bank.mu.T
    if not np.allclose(gram, np.eye(bank.n_cab), atol=1e-8):
        raise AssertionError("cabinet bank is not orthonormal")
    cross = bank.mu[:24] @ bank.mu[24:].T
    if float(np.max(np.abs(cross))) > 1e-8:
        raise AssertionError("held-out cabinets overlap the train bank")
    train = sample_rows(bank, list(range(24)), 1, stream(0, 1101), coupled=False)
    test = sample_rows(bank, list(range(24, 32)), 1, stream(0, 1202), coupled=False)
    if pair_rebuild_max_abs(bank, train) > 1e-8 or pair_rebuild_max_abs(bank, test) > 1e-8:
        raise AssertionError("law image does not rebuild")
    if set(train["c"]).intersection(set(test["c"])):
        raise AssertionError("cabinet split overlaps")


def test_eval_signature_and_source() -> None:
    assert_eval_is_query_only()
    src = inspect.getsource(writer_mark) + inspect.getsource(eval_marked_query)
    for banned in ("Hd", "Ew1", "labels", "demo", "v_k", "mode"):
        if banned in src:
            raise AssertionError(f"eval source contains {banned}")


def test_no_prior_campaign_imports() -> None:
    root = Path(__file__).resolve().parent
    for path in root.glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                for banned in FORBIDDEN:
                    if banned in name:
                        raise AssertionError(f"{path.name} imports {name}")


def test_gradients() -> None:
    gap = probe_gradients(load_gate())
    if gap > 1e-5:
        raise AssertionError(f"grad gap {gap}")


def test_judge_fail_survive_void() -> None:
    gate = load_gate()
    fail = judge_campaign(
        [_seed(102, 100, 0.95, 0.2, 0.0) for _ in range(5)],
        [_coupled(480) for _ in range(5)],
        gate,
    )
    if fail["verdict"] != "FAIL" or fail["winner"] != "NONE":
        raise AssertionError(fail["verdict"])
    survive = judge_campaign(
        [_seed(400, 100, 0.95, 0.2, 0.0) for _ in range(5)],
        [_coupled(480) for _ in range(5)],
        gate,
    )
    if survive["verdict"] != "SURVIVE" or survive["winner"] != "learned_writer":
        raise AssertionError((survive["verdict"], survive["voids"], survive["survive_checks"]))
    leaked = judge_campaign(
        [_seed(400, 300, 0.95, 0.2, 0.0) for _ in range(5)],
        [_coupled(480) for _ in range(5)],
        gate,
    )
    if leaked["verdict"] != "VOID":
        raise AssertionError(leaked["verdict"])
    broken = judge_campaign(
        [_seed(102, 100, 0.95, 0.2, 0.0) for _ in range(5)],
        [_coupled(200) for _ in range(5)],
        gate,
    )
    if broken["verdict"] != "VOID":
        raise AssertionError(broken["verdict"])


def main() -> None:
    test_wilson_matches_published_inject_interval()
    test_bank_is_orthonormal_and_splits_are_disjoint()
    test_eval_signature_and_source()
    test_no_prior_campaign_imports()
    test_gradients()
    test_judge_fail_survive_void()
    print("invariants ok")


if __name__ == "__main__":
    main()
