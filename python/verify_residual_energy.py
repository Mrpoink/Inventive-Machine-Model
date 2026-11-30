#!/usr/bin/env python3
"""Independent recheck of the residual and energy bakeoff.

Recomputes the gate hash, re-sums the saved seed counts, and reruns blind
seed 2. A mismatch leaves the verdict unverified.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import sys
from pathlib import Path

from experiment_residual_energy import REPO_PREREGISTER, STORE_DOCS, run_seed
from imm.residual_energy_gates import GATES, gate_hash, read_preregister_hash

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT = ROOT / "public" / "data" / "experiment_residual_energy.json"
DEFAULT_OUT = ROOT / "public" / "data" / "verify_residual_energy.json"


def _hash_ok(path: Path, live: str, failures: list[str]) -> None:
    if not path.is_file():
        failures.append(f"missing {path}")
        return
    recorded = read_preregister_hash(path.read_text())
    if recorded != live:
        failures.append(f"hash mismatch at {path}")


def _arm_correct(record: dict[str, object], arm: str) -> tuple[int, str]:
    arms = record["arms"]
    if not isinstance(arms, dict):
        raise TypeError("arms missing")
    packed = arms[arm]
    if not isinstance(packed, dict):
        raise TypeError("arm missing")
    return int(packed["k_correct"]), str(packed["pred_sha256"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default=str(DEFAULT_EXPERIMENT))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    failures: list[str] = []
    live = gate_hash()
    _hash_ok(REPO_PREREGISTER, live, failures)
    store_pre = STORE_DOCS / "residual-energy-bakeoff-preregister.md"
    if STORE_DOCS.is_dir():
        _hash_ok(store_pre, live, failures)
    payload = json.loads(Path(args.experiment).read_text())
    if payload.get("gate_hash") != live:
        failures.append("experiment json hash drifted")
    seeds = payload["seeds"]
    if not isinstance(seeds, list):
        raise TypeError("seeds missing")
    scored = {int(seed) for seed in GATES["seeds"]}
    pooled = [record for record in seeds if int(record["seed"]) in scored]
    plain = sum(_arm_correct(record, "plain_ce")[0] for record in pooled)
    no_step = sum(_arm_correct(record, "no_step_ce")[0] for record in pooled)
    scorer = sum(_arm_correct(record, "law_scorer")[0] for record in pooled)
    n = sum(int(record["arms"]["law_scorer"]["n"]) for record in pooled)
    collisions = sum(int(record["arms"]["law_scorer"]["collision_n"]) for record in pooled)
    if plain != int(GATES["prior_ce_pooled_correct"]) or n != int(GATES["prior_ce_pooled_n"]):
        failures.append(f"plain CE re-sum {plain}/{n}")
    if no_step != int(GATES["no_step_pooled_correct"]):
        failures.append(f"one-frame re-sum {no_step}")
    if scorer != int(GATES["baseline_k_correct"]) or collisions != int(GATES["baseline_collision_n"]):
        failures.append(f"law_scorer re-sum {scorer} collisions {collisions}")
    fresh = [record for record in seeds if int(record["seed"]) == int(GATES["fresh_seed"])]
    if len(fresh) != 1 or _arm_correct(fresh[0], "law_scorer")[0] != int(GATES["baseline_fresh_k_correct"]):
        failures.append("fresh law_scorer re-sum drifted")
    saved = {int(record["seed"]): record for record in seeds}
    rerun = run_seed(2)
    saved_seed = saved[2]
    compared: dict[str, object] = {}
    for name in saved_seed["arms"]:
        got_k, got_hash = _arm_correct(rerun, name)
        old_k, old_hash = _arm_correct(saved_seed, name)
        match = got_k == old_k and got_hash == old_hash
        compared[name] = {"match": match, "k_correct": got_k}
        if not match:
            failures.append(f"seed 2 {name} {got_k} vs saved {old_k}")
    verdict = "VERIFIED" if not failures else "MISMATCH"
    out = {
        "cursor": {"subagentId": "bc-a61804ab-468d-560d-931d-ad334930228c"},
        "verdict": verdict,
        "gate_hash": live,
        "failures": failures,
        "seed": 2,
        "arms": compared,
        "plain_ce_pooled_correct": plain,
        "no_step_pooled_correct": no_step,
        "law_scorer_pooled_correct": scorer,
        "law_scorer_collisions": collisions,
    }
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n")
    if STORE_DOCS.is_dir():
        (STORE_DOCS / "residual-energy-bakeoff-verify.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"verdict": verdict, "failures": failures}, indent=2))
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
