#!/usr/bin/env python3
"""Recompute the repair campaign and reject re-injected defects.

Exits 0 only when the saved numbers match a fresh seed-2 run and every
mutated defect flips its guard.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from verified_repair.ces import CTX_IN, D, protocol_flags as ces_flags, run_ces_seed  # noqa: E402
from verified_repair.gates import judge_all  # noqa: E402
from verified_repair.gorilla import protocol_flags as gorilla_flags, run_gorilla_seed  # noqa: E402
from verified_repair.lattice import protocol_flags as lattice_flags, run_lattice_seed  # noqa: E402
from verified_repair.prereg import (  # noqa: E402
    GO_ANNEAL_DELTA_MIN,
    GO_MU_SWAP_MAX,
    SEEDS_EVAL,
    prereg_hash,
)

OUT = REPO / "public" / "data" / "verified_repair" / "campaign.json"
VERIFY_OUT = REPO / "public" / "data" / "verified_repair" / "verify.json"


def _fail(msg: str) -> None:
    raise SystemExit(msg)


def _check_saved_protocol(payload: dict) -> None:
    for seed in SEEDS_EVAL:
        row = payload["lattice"][str(seed)]
        flags = lattice_flags(row)
        if not all(flags.values()):
            _fail(f"lattice protocol failed on saved seed {seed}: {flags}")
        if row["same_address_demos"] != 0:
            _fail("saved lattice episodes kept a same-address demo")
        ces = payload["ces"][str(seed)]
        if ces["uncond_w1_in"] != D or ces["ctx_w1_in"] != CTX_IN:
            _fail(f"saved CES input width is not the pre-registered width on seed {seed}")
        if not all(ces_flags(ces).values()):
            _fail(f"ces protocol failed on saved seed {seed}: {ces_flags(ces)}")
        go = payload["gorilla"][str(seed)]
        if not all(gorilla_flags(go).values()):
            _fail(f"gorilla protocol failed on saved seed {seed}: {gorilla_flags(go)}")


def _mutations() -> dict:
    dishonest = run_lattice_seed(0, honest=False)
    credit = {
        "seed": 0,
        "honest": True,
        "same_address_demos": 0,
        "selected_family": "imm",
        "selected_component": "ridge",
        "selected_imm": "ridge",
        "train_walks": [0, 2, 4, 6],
        "held_walks": [1, 3, 5, 7],
        "control_addr": 1.0,
    }
    ces = run_ces_seed(0, mutation="law_id")
    gold = run_gorilla_seed(0, mutation="gold_cabinet")
    detached = run_gorilla_seed(0, mutation="detach_sigma")
    caught = {
        "same_address": (not lattice_flags(dishonest)["HI-P-HONEST"]) and dishonest["same_address_demos"] > 0,
        "ridge_labelled_imm": not lattice_flags(credit)["HI-P-CREDIT"],
        "ces_law_id": (not ces_flags(ces)["CE-P-NOLAW"]) and ces["ctx_w1_in"] != CTX_IN,
        "gold_cabinet": (not gorilla_flags(gold)["GO-P-SCORER"]) and gold["one_bit_mu_swap"] > GO_MU_SWAP_MAX,
        "detach_sigma": (not gorilla_flags(detached)["GO-P-GRAD"]) and detached["anneal"]["delta"] < GO_ANNEAL_DELTA_MIN,
    }
    return caught


def main() -> None:
    if not OUT.exists():
        _fail(f"missing {OUT}")
    payload = json.loads(OUT.read_text())
    if payload.get("prereg_hash") != prereg_hash():
        _fail("campaign JSON hash does not match the frozen gates")
    store = Path("/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/docs/verified-repair-preregister.md")
    if not store.exists() or prereg_hash() not in store.read_text():
        _fail("store prereg is missing or does not contain the gate hash")
    recomputed = judge_all(payload)
    if recomputed["claims"] != payload.get("claims"):
        _fail(f"claim table mismatch: {recomputed['claims']} vs {payload.get('claims')}")
    _check_saved_protocol(payload)
    fresh_lat = run_lattice_seed(2)
    saved_lat = payload["lattice"]["2"]
    if fresh_lat["test_acc80"] != saved_lat["test_acc80"] or fresh_lat["selected_imm"] != saved_lat["selected_imm"]:
        _fail("lattice seed 2 did not reproduce")
    fresh_go = run_gorilla_seed(2)
    saved_go = payload["gorilla"]["2"]
    if fresh_go["one_bit_bits"] != saved_go["one_bit_bits"] or fresh_go["zero_shot_bits"] != saved_go["zero_shot_bits"]:
        _fail("gorilla seed 2 did not reproduce")
    if abs(fresh_go["anneal"]["delta"] - saved_go["anneal"]["delta"]) > 1e-12:
        _fail("gorilla anneal seed 2 did not reproduce")
    fresh_ces = run_ces_seed(2)
    saved_ces = payload["ces"]["2"]
    if fresh_ces["ctx_bits"] != saved_ces["ctx_bits"] or fresh_ces["uncond_bits"] != saved_ces["uncond_bits"]:
        _fail("ces seed 2 did not reproduce")
    caught = _mutations()
    if not all(caught.values()):
        _fail(f"mutation escaped: {caught}")
    report = {
        "prereg_hash": prereg_hash(),
        "reproduced_seed": 2,
        "mutations_caught": caught,
        "claims": recomputed["claims"],
        "n_mutations": len(caught),
        "n_caught": sum(bool(v) for v in caught.values()),
    }
    VERIFY_OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
