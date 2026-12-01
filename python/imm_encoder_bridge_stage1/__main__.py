"""Runner. `scored` and `blind` refuse to start until the preregister names the gate hash."""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import torch

from imm_encoder_bridge_stage1.audit import audit_sources
from imm_encoder_bridge_stage1.campaign import (
    PUBLIC_PATH,
    fit_arm,
    gate_hash,
    judge,
    load_gates,
    memoryless_mixture,
    pool_seeds,
    require_preregistered,
    run_seed,
)
from imm_encoder_bridge_stage1.model import CausalPeer, FactoredEncoder, SlotDelta, UnfactoredEncoder, param_count
from imm_encoder_bridge_stage1.world import (
    CLAUSE_LEN,
    FRAME_POS,
    HELD_START,
    N_NOUNS,
    N_SLOTS,
    SUBJECT,
    apply_law,
    contains_held,
    mark_pos,
    scramble,
    train_epoch,
)


def selfcheck() -> None:
    gates = load_gates()
    mix = memoryless_mixture()
    if abs(mix - 17.0 / 64.0) > 1e-12:
        raise SystemExit(f"mixture {mix}")
    if abs(mix - float(gates["memoryless_mixture"])) > 1e-12:
        raise SystemExit("gates mixture drifted")
    probe = train_epoch(51, 0)
    if any(contains_held(ep["tokens"]) for ep in probe):
        raise SystemExit("held token in train")
    scrambled = scramble(probe[:4], 51)
    for raw, moved in zip(probe[:4], scrambled):
        if not np.array_equal(raw["tokens"][:, SUBJECT], moved["tokens"][:, SUBJECT]):
            raise SystemExit("scramble moved the subject")
    marks = [mark_pos(role) for role in range(N_SLOTS)]
    if len(set(marks)) != N_SLOTS or SUBJECT in marks or FRAME_POS in marks:
        raise SystemExit(f"mark positions {marks}")
    if audit_sources():
        raise SystemExit(f"audit {audit_sources()}")
    factored = param_count(FactoredEncoder(False)) + param_count(SlotDelta(12, 2))
    peer = param_count(CausalPeer())
    rel = abs(factored - peer) / max(factored, peer)
    tokens = probe[0]["tokens"]
    encoder = FactoredEncoder(False)
    with torch.no_grad():
        mu, sigma = encoder(torch.tensor(tokens, dtype=torch.long))
    dot = torch.sum(
        torch.cat([mu, torch.zeros_like(sigma)], dim=-1) * torch.cat([torch.zeros_like(mu), sigma], dim=-1),
        dim=-1,
    )
    peer_out = CausalPeer()(torch.tensor(tokens.reshape(1, -1), dtype=torch.long))
    held_frac = (N_NOUNS - HELD_START) / N_NOUNS
    print(
        json.dumps(
            {
                "mixture": mix,
                "train_episodes": len(probe),
                "factored_params": factored,
                "peer_params": peer,
                "param_rel": rel,
                "dot_max": float(dot.abs().max()),
                "peer_shape": list(peer_out.shape),
                "held_frac": held_frac,
                "unfactored_params": param_count(UnfactoredEncoder()) + param_count(SlotDelta(74, 64)),
                "gate_hash": gate_hash(gates),
                "audit": audit_sources(),
            },
            indent=2,
        )
    )
    if held_frac != 0.25:
        raise SystemExit("held fraction")
    if float(dot.abs().max()) > 1e-6:
        raise SystemExit("dot")
    if rel > float(gates["param_match_max_rel"]):
        raise SystemExit(f"param mismatch {rel}")
    # one law step identity
    if apply_law("mirror", 0) != 0 or apply_law("plus1", 15) != 0:
        raise SystemExit("law")


def smoke() -> None:
    gates = json.loads(json.dumps(load_gates()))
    gates["fit"]["epochs"] = 1
    gates["arms"] = ["orthogonal"]
    started = time.time()
    record = run_seed(209, gates, scored=False)
    elapsed = time.time() - started
    arm = record["arms"]["orthogonal"]
    print(
        json.dumps(
            {
                "seconds": elapsed,
                "loss_first": arm["loss_first"],
                "loss_last": arm["loss_last"],
                "role_acc": arm["held"]["role_acc"],
                "primary": arm["held"]["primary"],
                "frozen": arm["embedding_frozen"],
                "future": arm["future_stable"],
                "spike": arm["spike_rate"],
                "dot": arm["ambient_dot"],
            },
            indent=2,
        )
    )


def _dump(payload: dict) -> None:
    PUBLIC_PATH.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True))


def _load() -> dict:
    if PUBLIC_PATH.exists():
        return json.loads(PUBLIC_PATH.read_text())
    return {"seeds": [], "blind": None, "plumbing": None}


def _have(payload: dict, seed: int, repeat: bool) -> bool:
    return any(row["seed"] == seed and bool(row.get("repeat")) == repeat for row in payload["seeds"])


def scored() -> None:
    gates = require_preregistered()
    payload = _load()
    for seed in gates["scored_seeds"]:
        tag = int(seed)
        if _have(payload, tag, False):
            continue
        record = run_seed(tag, gates, scored=True)
        record["repeat"] = False
        payload["seeds"].append(record)
        _dump(payload)
        print(f"saved seed {tag}", flush=True)
    tag = int(gates["repeat_seed"])
    if not _have(payload, tag, True):
        record = run_seed(tag, gates, scored=True)
        record["repeat"] = True
        payload["seeds"].append(record)
        _dump(payload)
        print(f"saved repeat {tag}", flush=True)
    first = [row for row in payload["seeds"] if row["seed"] == int(gates["repeat_seed"]) and not row.get("repeat")]
    second = [row for row in payload["seeds"] if row["seed"] == int(gates["repeat_seed"]) and row.get("repeat")]
    if first and second:
        a = first[0]["arms"]["orthogonal"]["held"]["primary"]
        b = second[0]["arms"]["orthogonal"]["held"]["primary"]
        payload["repeat_gap"] = abs(a - b)
    mains = [row for row in payload["seeds"] if not row.get("repeat") and row["seed"] in gates["scored_seeds"]]
    payload["pooled"] = pool_seeds(mains)
    payload["verdict"] = judge(payload["pooled"], mains, gates)
    payload["gate_hash"] = gate_hash(gates)
    payload["public_beat_claim"] = False
    payload["is_general_model"] = False
    if payload.get("repeat_gap", 0.0) > 1e-4:
        payload["verdict"]["hard_fails"] = sorted(set(payload["verdict"]["hard_fails"] + ["repeat_mismatch"]))
        payload["verdict"]["overall"] = "FAIL"
    _dump(payload)
    print(json.dumps(payload["verdict"], indent=2))


def blind() -> None:
    gates = require_preregistered()
    payload = _load()
    payload["blind"] = run_seed(int(gates["blind_seed"]), gates, scored=True)
    payload["blind"]["seed"] = int(gates["blind_seed"])
    _dump(payload)
    arm = payload["blind"]["arms"]["orthogonal"]["held"]
    print(json.dumps({"blind_primary": arm["primary"], "blind_role": arm["role_acc"]}, indent=2))


def plumbing() -> None:
    gates = require_preregistered()
    payload = _load()
    payload["plumbing"] = run_seed(int(gates["plumbing_seed"]), gates, scored=True)
    payload["plumbing_excluded"] = True
    _dump(payload)
    print("plumbing saved", payload["plumbing"]["arms"]["orthogonal"]["held"]["primary"])


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "selfcheck"
    torch.set_num_threads(4)
    if command == "selfcheck":
        selfcheck()
    elif command == "smoke":
        smoke()
    elif command == "plumbing":
        plumbing()
    elif command == "scored":
        scored()
    elif command == "blind":
        blind()
    else:
        raise SystemExit(f"unknown {command}")


if __name__ == "__main__":
    main()
