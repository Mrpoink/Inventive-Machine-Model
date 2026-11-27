"""Turn saved seed rows into the pre-registered claim table.

Protocol failure VOIDs every hypothesis in that experiment. A hypothesis
that misses its number is FALSIFIED. Nothing here relabels a miss as a pass.
"""

from __future__ import annotations

import numpy as np

from verified_repair.ces import protocol_flags as ces_flags
from verified_repair.gorilla import protocol_flags as gorilla_flags
from verified_repair.lattice import protocol_flags as lattice_flags
from verified_repair.prereg import (
    CES_GAP_MAX,
    CES_LAWS,
    CES_N_HELD,
    CES_N_SLOTS,
    CES_RHO_MAX,
    CES_T4_MIN,
    CES_TRAP_MAX,
    GO_ANNEAL_DELTA_MIN,
    GO_ANNEAL_LIFT_MIN,
    GO_MU_SWAP_MAX,
    GO_TRANSFER_MIN,
    LAT_MARGIN,
    LAT_TRAP_MAX,
    SEEDS_BLIND,
    SEEDS_EVAL,
)
from verified_repair.util import micro


def _rows(block: dict, seeds: tuple[int, ...]) -> list[dict]:
    return [block[str(s)] for s in seeds]


def _cat(rows: list[dict], key: str, arm: str | None = None) -> np.ndarray:
    parts = []
    for row in rows:
        value = row[key] if arm is None else row[key][arm]
        parts.append(np.asarray(value, dtype=np.float64))
    return np.concatenate(parts)


def _acc(bits: np.ndarray) -> float:
    if bits.size == 0:
        return 0.0
    return float(bits.mean())


def _all_protocol(flags: list[dict[str, bool]]) -> bool:
    return all(all(item.values()) for item in flags)


def _verdict(protocol_ok: bool, hypothesis_ok: bool) -> str:
    if not protocol_ok:
        return "VOID"
    if hypothesis_ok:
        return "SURVIVE"
    return "FALSIFIED"


def _lattice_selected_bits(rows: list[dict]) -> np.ndarray:
    parts = []
    for row in rows:
        parts.append(np.asarray(row["test_acc80"][row["selected_imm"]], dtype=np.float64))
    return np.concatenate(parts)


def _lattice_trap(rows: list[dict], key: str, which: str) -> float:
    parts = []
    for row in rows:
        arm = row["selected_imm"] if which == "selected" else which
        parts.append(np.asarray(row[key][arm], dtype=np.float64))
    return _acc(np.concatenate(parts))


def judge_lattice(block: dict) -> dict:
    claims = {}
    for label, seeds in (("pooled", SEEDS_EVAL), ("blind", SEEDS_BLIND)):
        rows = _rows(block, seeds)
        flags = [lattice_flags(row) for row in rows]
        protocol = _all_protocol(flags)
        selected = _lattice_selected_bits(rows)
        nrls = _cat(rows, "test_acc80", "nrls")
        ridge = _cat(rows, "test_acc80", "ridge")
        gd = _cat(rows, "test_acc80", "gd8")
        bar = max(_acc(nrls), _acc(ridge))
        margin = _acc(selected) - bar
        tf_margin = _acc(selected) - _acc(gd)
        traps_ok = (
            _lattice_trap(rows, "trap_noise", "ridge") <= LAT_TRAP_MAX
            and _lattice_trap(rows, "trap_noise", "nrls") <= LAT_TRAP_MAX
            and _lattice_trap(rows, "trap_noise", "selected") <= LAT_TRAP_MAX
            and _lattice_trap(rows, "trap_wrong", "ridge") <= LAT_TRAP_MAX
            and _lattice_trap(rows, "trap_wrong", "nrls") <= LAT_TRAP_MAX
            and _lattice_trap(rows, "trap_wrong", "selected") <= LAT_TRAP_MAX
        )
        control = float(np.mean([row["control_addr"] for row in rows]))
        claims[label] = {
            "protocol": {name: all(flag[name] for flag in flags) for name in flags[0]},
            "protocol_ok": protocol,
            "selected_acc": _acc(selected),
            "nrls": _acc(nrls),
            "ridge": _acc(ridge),
            "gd8": _acc(gd),
            "margin_vs_textbook": margin,
            "margin_vs_gd": tf_margin,
            "control_addr": control,
            "traps_ok": traps_ok,
            "selected_by_seed": {str(row["seed"]): row["selected_imm"] for row in rows},
        }
    pooled = claims["pooled"]
    blind = claims["blind"]
    beat = pooled["margin_vs_textbook"] >= LAT_MARGIN and blind["margin_vs_textbook"] >= LAT_MARGIN
    tf = pooled["margin_vs_gd"] >= LAT_MARGIN and blind["margin_vs_gd"] >= LAT_MARGIN
    traps = pooled["traps_ok"] and blind["traps_ok"]
    protocol = pooled["protocol_ok"] and blind["protocol_ok"]
    return {
        "detail": claims,
        "claims": {
            "HI-LATTICE-BEATS-NRLS": _verdict(protocol, beat),
            "HI-TF-PEER": _verdict(protocol, tf),
            "HI-TRAPS": _verdict(protocol, traps),
        },
    }


def _ces_law_min(rows: list[dict], key: str) -> float:
    n_per = CES_N_HELD * CES_N_SLOTS
    worst = 1.0
    for i, _law in enumerate(CES_LAWS):
        parts = []
        for row in rows:
            bits = np.asarray(row[key], dtype=np.float64)
            parts.append(bits[i * n_per:(i + 1) * n_per])
        worst = min(worst, _acc(np.concatenate(parts)))
    return worst


def judge_ces(block: dict) -> dict:
    claims = {}
    for label, seeds in (("pooled", SEEDS_EVAL), ("blind", SEEDS_BLIND)):
        rows = _rows(block, seeds)
        flags = [ces_flags(row) for row in rows]
        protocol = _all_protocol(flags)
        uncond = _cat(rows, "uncond_bits")
        ctx = _cat(rows, "ctx_bits")
        hard = float(np.mean([row["hard_t4"] for row in rows]))
        claims[label] = {
            "protocol": {name: all(flag[name] for flag in flags) for name in flags[0]},
            "protocol_ok": protocol,
            "uncond": _acc(uncond),
            "uncond_min_law": _ces_law_min(rows, "uncond_bits"),
            "ctx": _acc(ctx),
            "ctx_min_law": _ces_law_min(rows, "ctx_bits"),
            "hard": hard,
            "rho_uncond": float(np.mean([row["rho_uncond"] for row in rows])),
            "rho_ctx": float(np.mean([row["rho_ctx"] for row in rows])),
            "shuffle": float(np.mean([row["shuffle_t4"] for row in rows])),
            "wrong": float(np.mean([row["wrong_t4"] for row in rows])),
            "closed": float(np.mean([row["closed_t4"] for row in rows])),
        }
    pooled, blind = claims["pooled"], claims["blind"]

    def acc_ok(detail: dict, prefix: str) -> bool:
        gap = detail["hard"] - detail[prefix]
        return (
            detail[prefix] >= CES_T4_MIN
            and gap <= CES_GAP_MAX
            and detail[f"{prefix}_min_law"] >= CES_T4_MIN
        )

    uncond_ok = acc_ok(pooled, "uncond") and acc_ok(blind, "uncond")
    uncond_ok = uncond_ok and pooled["rho_uncond"] < CES_RHO_MAX and blind["rho_uncond"] < CES_RHO_MAX
    ctx_ok = acc_ok(pooled, "ctx") and acc_ok(blind, "ctx")
    ctx_ok = ctx_ok and pooled["rho_ctx"] < CES_RHO_MAX and blind["rho_ctx"] < CES_RHO_MAX
    ctx_ok = ctx_ok and pooled["shuffle"] <= CES_TRAP_MAX and blind["shuffle"] <= CES_TRAP_MAX
    ctx_ok = ctx_ok and pooled["wrong"] <= CES_TRAP_MAX and blind["wrong"] <= CES_TRAP_MAX
    protocol = pooled["protocol_ok"] and blind["protocol_ok"]
    return {
        "detail": claims,
        "claims": {
            "CE-UNCOND-HELD": _verdict(protocol, uncond_ok),
            "CE-CONTEXT-HELD": _verdict(protocol, ctx_ok),
        },
    }


def judge_gorilla(block: dict) -> dict:
    claims = {}
    for label, seeds in (("pooled", SEEDS_EVAL), ("blind", SEEDS_BLIND)):
        rows = _rows(block, seeds)
        flags = [gorilla_flags(row) for row in rows]
        zero = _cat(rows, "zero_shot_bits")
        one = _cat(rows, "one_bit_bits")
        claims[label] = {
            "protocol": {name: all(flag[name] for flag in flags) for name in flags[0]},
            "protocol_ok": _all_protocol(flags),
            "zero_shot": _acc(zero),
            "one_bit": _acc(one),
            "mu_swap": float(np.mean([row["one_bit_mu_swap"] for row in rows])),
            "anneal_delta": float(np.mean([row["anneal"]["delta"] for row in rows])),
            "anneal_lift": float(np.mean([row["anneal"]["lift"] for row in rows])),
            "anneal_transfer": float(np.mean([row["anneal"]["transfer"] for row in rows])),
            "ridge_frame": float(np.mean([row["ridge_frame"] for row in rows])),
            "ridge_phase": float(np.mean([row["ridge_phase"] for row in rows])),
            "gauss": float(np.mean([row["gauss_one_bit"] for row in rows])),
            "phase_one_bit": float(np.mean([row["phase_one_bit"] for row in rows])),
            "duck_one_bit": float(np.mean([row["duck_one_bit"] for row in rows])),
        }
    pooled, blind = claims["pooled"], claims["blind"]
    protocol = pooled["protocol_ok"] and blind["protocol_ok"]
    zero_ok = pooled["zero_shot"] >= GO_TRANSFER_MIN and blind["zero_shot"] >= GO_TRANSFER_MIN
    one_ok = pooled["one_bit"] >= GO_TRANSFER_MIN and blind["one_bit"] >= GO_TRANSFER_MIN
    anneal_ok = (
        pooled["anneal_delta"] >= GO_ANNEAL_DELTA_MIN
        and blind["anneal_delta"] >= GO_ANNEAL_DELTA_MIN
        and pooled["anneal_lift"] >= GO_ANNEAL_LIFT_MIN
        and blind["anneal_lift"] >= GO_ANNEAL_LIFT_MIN
    )
    transfer_ok = pooled["anneal_transfer"] >= GO_TRANSFER_MIN and blind["anneal_transfer"] >= GO_TRANSFER_MIN
    # mu-swap is a protocol gate; repeat it beside the one-bit hypothesis.
    one_ok = one_ok and pooled["mu_swap"] <= GO_MU_SWAP_MAX and blind["mu_swap"] <= GO_MU_SWAP_MAX
    return {
        "detail": claims,
        "claims": {
            "GO-ZERO-SHOT": _verdict(protocol, zero_ok),
            "GO-ONE-BIT": _verdict(protocol, one_ok),
            "GO-ANNEAL": _verdict(protocol, anneal_ok),
            "GO-ANNEAL-TRANSFER": _verdict(protocol, transfer_ok),
        },
    }


def judge_all(payload: dict) -> dict:
    lattice = judge_lattice(payload["lattice"])
    ces = judge_ces(payload["ces"])
    gorilla = judge_gorilla(payload["gorilla"])
    claims = {}
    claims.update(lattice["claims"])
    claims.update(ces["claims"])
    claims.update(gorilla["claims"])
    return {
        "lattice": lattice,
        "ces": ces,
        "gorilla": gorilla,
        "claims": claims,
        "intervals": {
            "lattice_selected_pooled": micro(
                {str(s): payload["lattice"][str(s)]["test_acc80"][payload["lattice"][str(s)]["selected_imm"]] for s in SEEDS_EVAL},
                SEEDS_EVAL,
            ),
        },
    }


def campaign_status(claims: dict[str, str], *, verify_clean: bool) -> str:
    if not verify_clean:
        return "NOT_VERIFIED"
    if claims and all(value == "SURVIVE" for value in claims.values()):
        return "VERIFIED"
    return "PARTIAL"
