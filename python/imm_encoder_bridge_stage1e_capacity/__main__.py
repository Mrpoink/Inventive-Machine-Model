"""Runner. Scored seeds refuse to start until the preregister names the gate hash.

Threads are 1. An independent replay has to use one thread as well. Only
Unfactored-84k is trained. SplitTrunk stays locked from stage 1d.
"""

from __future__ import annotations

import json
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import torch

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from imm_encoder_bridge_stage1e_capacity.audit import audit_sources
from imm_encoder_bridge_stage1e_capacity.campaign import (
    PREREG_PATH,
    PUBLIC_PATH,
    SEED_DIR,
    fit_arm,
    gate_hash,
    judge,
    load_gates,
    load_locked_stage1d,
    oracle_ok,
    pool_seeds,
    require_preregistered,
    run_seed,
    world_identity,
)
from imm_encoder_bridge_stage1e_capacity.model import (
    BASIN_TAU,
    FF,
    PARAM_MAX,
    PARAM_MIN,
    SlotDelta,
    UnfactoredEncoder,
    assert_capacity_band,
    embedding_unchanged,
    param_count,
    row_norm_report,
    train_unfactored,
)
from imm_encoder_bridge_stage1e_capacity.world import (
    CLAUSE_LEN,
    FRAME_POS,
    HELD_START,
    N_NOUNS,
    N_SLOTS,
    SUBJECT,
    apply_law,
    cabinet_codes,
    contains_held,
    mark_pos,
    memoryless_mixture,
    render,
    role_codes,
    scramble,
    train_epoch,
)


def _locked() -> bool:
    if not PREREG_PATH.exists():
        return False
    return gate_hash(load_gates()) in PREREG_PATH.read_text()


def selfcheck() -> None:
    gates = load_gates()
    mix = memoryless_mixture()
    if abs(mix - 17.0 / 64.0) > 1e-12:
        raise SystemExit(f"mixture {mix}")
    if abs(mix - float(gates["memoryless_mixture"])) > 1e-12:
        raise SystemExit("gates mixture drifted")
    identity = world_identity(gates)
    if not all(identity[key] for key in identity if key.startswith("world_matches") or key.startswith("thought_matches")):
        raise SystemExit(f"world identity {identity}")
    oracle = oracle_ok(gates)
    if not oracle["pass"]:
        raise SystemExit(f"oracle {oracle}")
    if abs(float(BASIN_TAU) - 0.0975) > 5e-4:
        raise SystemExit(f"basin tau {BASIN_TAU}")
    if int(gates["capacity"]["ff"]) != int(FF):
        raise SystemExit("ff drifted from gates")
    probe = train_epoch(51, 0)
    if any(contains_held(ep["tokens"]) for ep in probe):
        raise SystemExit("held token in train")
    bags = []
    for role in (0, 7, 8, 15):
        tokens = render(3, role, 1, 4, 5, 2)
        bags.append(tuple(sorted(int(tok) for tok in tokens)))
    if len(set(bags)) != 1:
        raise SystemExit("role changed the token bag")
    scrambled = scramble(probe[:4], 51)
    for raw, moved in zip(probe[:4], scrambled):
        if not np.array_equal(raw["tokens"][:, SUBJECT], moved["tokens"][:, SUBJECT]):
            raise SystemExit("scramble moved the subject")
    marks = [mark_pos(role) for role in range(N_SLOTS)]
    if len(set(marks)) != N_SLOTS or SUBJECT in marks or FRAME_POS in marks:
        raise SystemExit(f"mark positions {marks}")
    if audit_sources():
        raise SystemExit(f"audit {audit_sources()}")
    encoder = UnfactoredEncoder(ff=int(gates["capacity"]["ff"]))
    delta = SlotDelta(74, 64)
    n_params = param_count(encoder) + param_count(delta)
    assert_capacity_band(n_params, int(gates["capacity"]["param_min"]), int(gates["capacity"]["param_max"]))
    locked = load_locked_stage1d(gates)
    if int(locked["params"]["split_trunk"]) != int(gates["capacity"]["reference_split_trunk_params"]):
        raise SystemExit("locked split trunk params drifted")
    if int(locked["params"]["unfactored"]) != int(gates["capacity"]["reference_unfactored_55k_params"]):
        raise SystemExit("locked unfactored-55k params drifted")
    norms = encoder.emb.weight.detach().norm(dim=1)
    held_frac = (N_NOUNS - HELD_START) / N_NOUNS
    report = {
        "mixture": mix,
        "oracle": oracle,
        "world": identity,
        "train_episodes": len(probe),
        "unfactored_84k_params": n_params,
        "ff": int(FF),
        "param_band": [PARAM_MIN, PARAM_MAX],
        "locked_split_trunk_params": locked["params"]["split_trunk"],
        "locked_unfactored_55k_params": locked["params"]["unfactored"],
        "basin_tau": float(BASIN_TAU),
        "held_frac": held_frac,
        "row_norm_min": float(norms.min()),
        "row_norm_max": float(norms.max()),
        "gate_hash": gate_hash(gates),
        "audit": audit_sources(),
        "threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "epochs": int(gates["fit"]["epochs"]),
        "arms": gates["arms"],
    }
    print(json.dumps(report, indent=2))
    if held_frac != 0.25:
        raise SystemExit("held fraction")
    if abs(float(norms.min()) - float(norms.max())) > 1e-5:
        raise SystemExit("row norms are not tied")
    if apply_law("mirror", 0) != 0 or apply_law("plus1", 15) != 0:
        raise SystemExit("law")
    if int(gates["threads"]) != 1 or torch.get_num_threads() != 1:
        raise SystemExit("threads")
    if int(probe[0]["tokens"].shape[-1]) != CLAUSE_LEN:
        raise SystemExit("clause length")
    if int(gates["fit"]["epochs"]) != 48:
        raise SystemExit("epochs")
    if gates["arms"] != ["unfactored"]:
        raise SystemExit("arms must be unfactored only")


def terms() -> None:
    """Loss-term / one-epoch plumbing on seed 209. No accuracy. Refuses once locked."""
    if _locked():
        raise SystemExit("terms refused: preregister is locked")
    gates = load_gates()
    torch.manual_seed(10_000 * 209 + 3)
    encoder = UnfactoredEncoder(ff=int(gates["capacity"]["ff"]))
    delta = SlotDelta(74, 64)
    n_params = param_count(encoder) + param_count(delta)
    assert_capacity_band(n_params, int(gates["capacity"]["param_min"]), int(gates["capacity"]["param_max"]))
    snapshot = encoder.emb.weight.detach().clone()
    episodes = train_epoch(209, 0)[: int(gates["fit"]["batch_episodes"])]
    mu_codes = cabinet_codes(209)
    sigma_codes = role_codes()
    opt = torch.optim.Adam(
        list(encoder.parameters()) + list(delta.parameters()),
        lr=float(gates["fit"]["lr"]),
        betas=tuple(gates["fit"]["betas"]),
        eps=float(gates["fit"]["eps"]),
    )
    started = time.time()
    loss = train_unfactored(
        encoder,
        delta,
        episodes,
        mu_codes,
        sigma_codes,
        opt,
        int(gates["fit"]["batch_episodes"]),
        float(gates["invariance"]["cross_weight"]),
        float(gates["invariance"]["uniformity_weight"]),
    )
    elapsed = time.time() - started
    print(
        json.dumps(
            {
                "seed": 209,
                "n_params": n_params,
                "ff": int(gates["capacity"]["ff"]),
                "one_batch_seconds": elapsed,
                "one_batch_loss": float(loss),
                "basin_tau": float(BASIN_TAU),
                "norms": row_norm_report(encoder),
                "held_frozen": embedding_unchanged(encoder, snapshot),
                "accuracy": "not computed",
            },
            indent=2,
        )
    )


def _seed_path(seed: int, repeat: bool) -> os.PathLike:
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    name = f"seed_{seed}_repeat.json" if repeat else f"seed_{seed}.json"
    return SEED_DIR / name


def _write_seed(seed: int, repeat: bool) -> None:
    path = _seed_path(seed, repeat)
    if path.exists():
        print(f"already saved {path.name}", flush=True)
        return
    gates = require_preregistered()
    started = time.time()
    record = run_seed(seed, gates, scored=True)
    record["repeat"] = repeat
    record["seconds"] = time.time() - started
    path.write_text(json.dumps(record, indent=2, sort_keys=True))
    arm = record["arms"]["unfactored"]["held"]
    print(
        json.dumps(
            {
                "seed": seed,
                "repeat": repeat,
                "seconds": record["seconds"],
                "n_params": record["arms"]["unfactored"]["n_params"],
                "role": arm["role_acc"],
                "primary": arm["primary"],
                "step2": arm["step"]["2"],
            }
        ),
        flush=True,
    )


def assemble() -> None:
    gates = require_preregistered()
    records = []
    for seed in gates["scored_seeds"]:
        path = _seed_path(int(seed), False)
        if not path.exists():
            raise SystemExit(f"missing {path}")
        records.append(json.loads(path.read_text()))
    repeat_path = _seed_path(int(gates["repeat_seed"]), True)
    if not repeat_path.exists():
        raise SystemExit(f"missing {repeat_path}")
    repeat = json.loads(repeat_path.read_text())
    blind_path = SEED_DIR / f"seed_{int(gates['blind_seed'])}.json"
    if not blind_path.exists():
        raise SystemExit(f"missing {blind_path}")
    blind = json.loads(blind_path.read_text())
    locked = load_locked_stage1d(gates)
    pooled = pool_seeds(records)
    verdict = judge(pooled, records, gates)
    first = [row for row in records if row["seed"] == int(gates["repeat_seed"])][0]
    gap = abs(
        first["arms"]["unfactored"]["held"]["primary"] - repeat["arms"]["unfactored"]["held"]["primary"]
    )
    if gap > 1e-4:
        verdict["hard_fails"] = sorted(set(verdict["hard_fails"] + ["repeat_mismatch"]))
        verdict["overall"] = "FAIL"
    payload = {
        "gate_hash": gate_hash(gates),
        "torch": torch.__version__,
        "threads": 1,
        "basin_tau": float(BASIN_TAU),
        "oracle": oracle_ok(gates),
        "world": world_identity(gates),
        "seeds": records,
        "repeat": repeat,
        "repeat_gap": gap,
        "blind": blind,
        "pooled": pooled,
        "verdict": verdict,
        "locked_stage1d": {
            "gate_hash": locked.get("gate_hash"),
            "params": locked.get("params"),
            "split_trunk": locked["pooled"]["split_trunk"],
            "unfactored_55k": locked["pooled"]["unfactored"],
            "blind_split_trunk": locked.get("blind", {}).get("split_trunk"),
            "blind_unfactored": None,
        },
        "public_beat_claim": False,
        "is_general_model": False,
        "plumbing_excluded": True,
    }
    # Stage-1d blind stores per-arm under blind.pos_free / blind.split_trunk only;
    # unfactored blind is not in the stage-1d numbers top-level blind block.
    PUBLIC_PATH.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(json.dumps(verdict, indent=2))


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "selfcheck"
    if command == "selfcheck":
        selfcheck()
    elif command == "terms":
        terms()
    elif command == "seed":
        seed = int(sys.argv[2])
        repeat = len(sys.argv) > 3 and sys.argv[3] == "repeat"
        _write_seed(seed, repeat)
    elif command == "blind":
        _write_seed(int(load_gates()["blind_seed"]), False)
    elif command == "assemble":
        assemble()
    else:
        raise SystemExit(f"unknown {command}")


if __name__ == "__main__":
    main()
