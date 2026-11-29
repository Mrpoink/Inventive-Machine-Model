"""Pre-registered gates for alternate orthogonal law geometries.

The hash covers this blob only. Scoring refuses to run until both
pre-register files contain the same hash.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import numpy as np

from imm.alt_geometry import (
    ARITH_ISO,
    ARITH_NAMES,
    BASE_ISO,
    BASE_NAMES,
    GEO_ISO,
    GEO_NAMES,
    KNOWN_TIES,
    MATCH_TOL,
    PLUS_FAMILY,
    POINT_FEATURE_STEMS,
    name_index,
    plugin_mi,
)

GATES: dict[str, Any] = {
    "claim": (
        "Pick k from an unlabeled address step by rebuild-fit. "
        "No mode bit, no law-name label, no oracle k. "
        "A single frame is not a claimed win. "
        "A bank survives only when every law in it is recovered."
    ),
    "n_slots": 16,
    "d_mu": 56,
    "d_slot": 8,
    "n_train_cab": 24,
    "n_held_cab": 8,
    "train_reps": 6,
    "test_reps": 8,
    "seeds": [0, 1, 2, 3],
    "blind_seeds": [2, 3],
    "fresh_seed": 7,
    "debug_seed_excluded": 100,
    "step_frames": 2,
    "slot_scale": 0.35,
    "match_tol": MATCH_TOL,
    "noise_trap_std": 1.0,
    "attack_salt": 11,
    "noise_rng_salt": 1011,
    "ridge_lambda": 0.01,
    "noise_streams": {
        "geometry": 0,
        "arithmetic": 1,
        "original": 2,
        "query_geometry": 3,
        "query_arithmetic": 4,
    },
    "k_draw_order": [
        "geometry_train",
        "arithmetic_train",
        "original_train",
        "geometry_test",
        "arithmetic_test",
        "original_test",
    ],
    "address_sample": "train_then_test_grid",
    "open_k_min": 0.50,
    "open_t1_min": 0.50,
    "open_t4_min": 0.40,
    "wrong_law_t1_max": 0.25,
    "wrong_label_max": 0.25,
    "trap_k_max": 0.35,
    "within_iso_pass_min": 0.60,
    "within_iso_fail_max": 0.45,
    "within_iso_trap_max": 0.40,
    "per_law_recall_min": 0.40,
    "margin_floors": {"explained_step": 0.50},
    "query_k_max": 0.35,
    "single_frame_k_max": 0.35,
    "constant_prior_k_max": 0.35,
    "original_k_min": 0.90,
    "original_t1_min": 0.90,
    "original_within_iso_min": 0.60,
    "mi_gap_max": 0.10,
    "n_mi_shuffles": 20,
    "plus_family_offdiag_max": 0,
    "emit": "law_on_decoded_lattice_point",
    "mu_sigma": "frozen",
    "k_sampling": "uniform_independent_of_address",
    "query_only_claimed": False,
    "mode_bits": "absent",
    "winner_order": ["geo_vector_step", "arith_step", "geo_address_step"],
    "eligible": ["geo_vector_step", "geo_address_step", "arith_step"],
    "query_controls": [
        "geo_single_frame",
        "arith_single_frame",
        "geo_query_ridge",
        "arith_query_ridge",
        "constant_prior",
    ],
    "collision_arms": [
        "geo_vector_step",
        "geo_address_step",
        "arith_step",
        "original_step",
    ],
    "flat_zero_arms": ["geo_single_frame", "arith_single_frame", "constant_prior"],
    "banks": {
        "geometry": {
            "laws": list(GEO_NAMES),
            "iso_laws": name_index(GEO_NAMES, GEO_ISO),
            "n_laws": len(GEO_NAMES),
        },
        "arithmetic": {
            "laws": list(ARITH_NAMES),
            "iso_laws": name_index(ARITH_NAMES, ARITH_ISO),
            "n_laws": len(ARITH_NAMES),
            "plus_family": name_index(ARITH_NAMES, PLUS_FAMILY),
        },
        "original": {
            "laws": list(BASE_NAMES),
            "iso_laws": name_index(BASE_NAMES, BASE_ISO),
            "n_laws": len(BASE_NAMES),
        },
    },
    "point_feature_dim": {
        "geometry": 2 + 4 * len(GEO_NAMES),
        "arithmetic": 2 + 4 * len(ARITH_NAMES),
    },
    "known_ties": {
        key: [[a, b, list(slots)] for a, b, slots in triples]
        for key, triples in KNOWN_TIES.items()
    },
}


def _arm(
    *,
    eligible: bool,
    observation: str,
    pick: str,
    native_score: str,
    frames: int,
    role: str,
    bank: str,
    compare: str,
    query_only: bool,
) -> dict[str, Any]:
    return {
        "eligible": eligible,
        "contains_k": False,
        "query_only": query_only,
        "observation": observation,
        "pick": pick,
        "native_score": native_score,
        "frames": frames,
        "role": role,
        "bank": bank,
        "compare": compare,
    }


def build_arm_spec() -> dict[str, dict[str, Any]]:
    return {
        "geo_vector_step": _arm(
            eligible=True,
            observation="unlabeled_step",
            pick="argmax",
            native_score="explained_step",
            frames=2,
            role="attempt",
            bank="geometry",
            compare="vector",
            query_only=False,
        ),
        "geo_address_step": _arm(
            eligible=True,
            observation="unlabeled_step",
            pick="argmax",
            native_score="explained_step",
            frames=2,
            role="attempt",
            bank="geometry",
            compare="address",
            query_only=False,
        ),
        "arith_step": _arm(
            eligible=True,
            observation="unlabeled_step",
            pick="argmax",
            native_score="explained_step",
            frames=2,
            role="attempt",
            bank="arithmetic",
            compare="address",
            query_only=False,
        ),
        "geo_single_frame": _arm(
            eligible=False,
            observation="single_frame",
            pick="argmax",
            native_score="explained_step",
            frames=1,
            role="single_frame_control",
            bank="geometry",
            compare="vector",
            query_only=True,
        ),
        "arith_single_frame": _arm(
            eligible=False,
            observation="single_frame",
            pick="argmax",
            native_score="explained_step",
            frames=1,
            role="single_frame_control",
            bank="arithmetic",
            compare="address",
            query_only=True,
        ),
        "geo_query_ridge": _arm(
            eligible=False,
            observation="x",
            pick="ridge_argmax",
            native_score="ridge_output",
            frames=1,
            role="query_control",
            bank="geometry",
            compare="none",
            query_only=True,
        ),
        "arith_query_ridge": _arm(
            eligible=False,
            observation="x",
            pick="ridge_argmax",
            native_score="ridge_output",
            frames=1,
            role="query_control",
            bank="arithmetic",
            compare="none",
            query_only=True,
        ),
        "original_step": _arm(
            eligible=False,
            observation="unlabeled_step",
            pick="argmax",
            native_score="explained_step",
            frames=2,
            role="harness",
            bank="original",
            compare="address",
            query_only=False,
        ),
        "constant_prior": _arm(
            eligible=False,
            observation="none",
            pick="constant_0",
            native_score="none",
            frames=0,
            role="chance_control",
            bank="geometry",
            compare="none",
            query_only=True,
        ),
    }


ARM_SPEC = build_arm_spec()


def gate_blob() -> dict[str, Any]:
    return {
        "arms": ARM_SPEC,
        "features": list(POINT_FEATURE_STEMS),
        "gates": GATES,
        "laws": {
            "geometry": list(GEO_NAMES),
            "arithmetic": list(ARITH_NAMES),
            "original": list(BASE_NAMES),
        },
    }


def gate_hash() -> str:
    raw = json.dumps(gate_blob(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def _tie_lines() -> str:
    lines = []
    for key, triples in KNOWN_TIES.items():
        for left, right, slots in triples:
            if list(slots) == list(range(16)):
                shown = "all 16"
            else:
                shown = ", ".join(str(slot) for slot in slots)
            lines.append(f"- `{key}`: {left} and {right} on slots {shown}.")
    return "\n".join(lines)


def preregister_markdown() -> str:
    blob = json.dumps(gate_blob(), sort_keys=True, indent=2)
    digest = gate_hash()
    ties = _tie_lines()
    return f"""# Alternate orthogonal law geometries — pre-registration

Written before seeds 0, 1, 2, 3 and fresh seed 7. Debug seed 100 is excluded.

gate_hash: `{digest}`

The hash is SHA-256 of the compact sorted JSON of the gate blob in code
(`gates`, `arms`, `features`, `laws`). It is not a hash of this markdown file.

## Claim

Pick the law index k from one unlabeled step. The observation has no mode
bit, no law-name label, and no oracle k. μ and σ stay frozen. Decode the
current frame to a lattice point, apply each candidate law to that point,
and pick the law that rebuilds the next frame. k is drawn uniformly and
independently of the address (c, s).

This file does not re-open query-only open-k. One frame has no step, so
every law scores 0. If a single-frame or query-only control clears 0.35,
the run is VOID. Query-only is never a pass.

Two scores read the same emission. Vector compare keeps the slot radius.
Address compare decodes the emission back to a cabinet and a slot. Two
positive radius scales share an angle, so they share a next address on
every slot. Lowest-index tie-break then never selects `radius_half`.
That address arm stays eligible. A failure there is a falsification of
address separability, not a reason to drop the arm.

## Banks

Geometry, six laws, chance 1/6. Isometries are rot90, rot180, rot270, and
axis_swap. radius2 and radius_half are not isometries.

- rot90, rot180, rot270: quarter turns of the slot plane (slot +4, +8, +12).
- radius2, radius_half: multiply σ by 2 or by 1/2. The angle stays.
- axis_swap: swap the two circle axes (slot → 4 − slot).

Arithmetic, ten laws, chance 1/10. The original plus1 and plus3 stay in the
bank. Added steps are plus2 and plus4 through plus7. Mirror, stay, and
hypernym stay too. Isometries are the seven translations and mirror.

Original five-law bank (plus1, plus3, mirror, stay, hypernym) is a harness
only. It is not eligible. Chance there is 1/5.

## Known ties

Lowest index wins. A tie is a definition of the maps, checked before seeds.

{ties}

Distinct plus-k maps are disjoint. A nonzero off-diagonal among plus1 through
plus7 is a broken decoder, and the run is VOID. Mirror against an even
translation, and mirror against stay on slots 0 and 8, are real ties.

The per-law floor is 0.40. Chance is at most 0.20. A law the scorer never
selects fails the floor. A higher-index law in a balanced collision can sit
near one half, and 0.40 leaves room for that sampling without calling a
collapsed law a separation. Within-isometry still has to clear 0.60.
Separating only "isometry versus scale" is not a pass.

## What a pass is

An eligible arm SURVIVES only when pooled seeds 0–3, blind seeds 2–3, and
fresh seed 7 all clear k≥0.50, t1≥0.50, t4≥0.40, wrong-law t1≤0.25,
wrong-label k≤0.25, zero/shuffle/noise k≤0.35, within-isometry ≥0.60,
within-isometry shuffle and noise ≤0.40, minimum per-law recall ≥0.40,
and explained-step margin ≥0.50.

The margin is the mean gap between the best score and the runner-up.
A flat score falsifies the arm even when argmax accuracy is above chance.

within-isometry above 0.45 while the shuffled step stays above 0.45 is VOID.
Winner is the surviving eligible arm with the highest pooled k. Ties follow
`winner_order`, which lists the vector geometry scorer first. If none
survive, the winner is NONE and the campaign is FAIL. If some survive and
some do not, the campaign is PARTIAL. PASS only if every eligible arm
survives. NONE is not a general model. PARTIAL is not a query-only recovery.

## Eligible

geo_vector_step, geo_address_step, arith_step.

Each one sees two frames of the hidden law and no law name. The pick is
argmax of the explained-step score.

## Not eligible

geo_single_frame and arith_single_frame (one frame), geo_query_ridge and
arith_query_ridge (features of x alone; the ridge is fit on train cabinets,
and the test vector has no law id), constant_prior, original_step.

There is no mode-bit arm and no oracle-k arm. A spec that carries either
voids the run.

## Traps

Shuffle re-pairs an item's continuation with another item. The first frame
stays. Noise adds N(0, 1) to every geometry vector, then rescores. Zero
replaces the geometry with zeros, then rescores. wrong-label is the fraction
of picks equal to k+1 (mod the bank size). wrong-law t1 rolls out the pick
and compares it to the rollout of k+1.

## Protocol VOID if

- clean decode of x is not exact, or the μ/σ hashes change during a seed
- the generating law does not explain its own clean step
- a single-frame pick is not the constant 0
- constant-prior k > 0.35 on pooled, blind, or fresh
- a single-frame or query-ridge k > 0.35 on pooled, blind, or fresh
- original-step pooled k < 0.90, t1 < 0.90, or within-isometry < 0.60
- plugin MI gap I(k; address) − I(k shuffled; address) on seeds 0–3 exceeds 0.10 bits, on either the geometry labels or the arithmetic labels
- plus1 through plus7 confuse each other on the clean arithmetic step
- an eligible step arm reports no score collisions
- an eligible arm has within-isometry > 0.45 and shuffled within-isometry > 0.45
- a scored record uses seed 100
- an eligible spec contains k, is marked query-only, or carries a mode bit or an oracle k
- the eligible list disagrees with the arm specs

## Gate blob

```json
{blob}
```
"""


def read_preregister_hash(text: str) -> str | None:
    match = re.search(r"gate_hash: `([0-9a-f]{64})`", text)
    if match is None:
        return None
    return match.group(1)


def pool_counts(records: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    pieces = [record["arms"][arm] for record in records]
    n_laws = len(pieces[0]["law_n"])
    confusion = np.zeros((n_laws, n_laws), dtype=np.int64)
    law_correct = np.zeros(n_laws, dtype=np.int64)
    law_n = np.zeros(n_laws, dtype=np.int64)
    summed: dict[str, int] = {}
    keys = (
        "k_correct",
        "t1_correct",
        "t4_correct",
        "wrong_t1_correct",
        "wrong_label_correct",
        "zero_correct",
        "shuffle_correct",
        "noise_correct",
        "n",
        "train_correct",
        "train_n",
        "iso_n",
        "iso_correct",
        "iso_shuffle_correct",
        "iso_noise_correct",
        "margin_sum_micro",
        "collision_n",
        "self_fit_correct",
        "nonzero_pick",
    )
    for piece in pieces:
        for key in keys:
            summed[key] = summed.get(key, 0) + int(piece[key])
        confusion += np.asarray(piece["confusion"], dtype=np.int64)
        law_correct += np.asarray(piece["law_correct"], dtype=np.int64)
        law_n += np.asarray(piece["law_n"], dtype=np.int64)
    summed["confusion"] = confusion.tolist()
    summed["law_correct"] = law_correct.tolist()
    summed["law_n"] = law_n.tolist()
    return summed


def per_law_recalls(counts: dict[str, Any]) -> list[float]:
    recalls = []
    for correct, total in zip(counts["law_correct"], counts["law_n"]):
        if int(total) <= 0:
            raise RuntimeError("a law has no rows")
        recalls.append(int(correct) / int(total))
    return recalls


def rates_from_counts(counts: dict[str, Any]) -> dict[str, float]:
    n = int(counts["n"])
    iso_n = int(counts["iso_n"])
    train_n = int(counts["train_n"])
    if n <= 0 or iso_n <= 0 or train_n <= 0:
        raise RuntimeError("empty split")
    recalls = per_law_recalls(counts)
    return {
        "k": int(counts["k_correct"]) / n,
        "t1": int(counts["t1_correct"]) / n,
        "t4": int(counts["t4_correct"]) / n,
        "wrong_law_t1": int(counts["wrong_t1_correct"]) / n,
        "wrong_label": int(counts["wrong_label_correct"]) / n,
        "zero_k": int(counts["zero_correct"]) / n,
        "shuffle_k": int(counts["shuffle_correct"]) / n,
        "noise_k": int(counts["noise_correct"]) / n,
        "train_label": int(counts["train_correct"]) / train_n,
        "within_iso": int(counts["iso_correct"]) / iso_n,
        "within_iso_shuffle": int(counts["iso_shuffle_correct"]) / iso_n,
        "within_iso_noise": int(counts["iso_noise_correct"]) / iso_n,
        "min_per_law_recall": float(min(recalls)),
        "margin": int(counts["margin_sum_micro"]) / n / 1_000_000,
        "n": float(n),
    }


def open_gate_failures(metrics: dict[str, float]) -> list[str]:
    checks = [
        ("k", metrics["k"] >= float(GATES["open_k_min"])),
        ("t1", metrics["t1"] >= float(GATES["open_t1_min"])),
        ("t4", metrics["t4"] >= float(GATES["open_t4_min"])),
        ("wrong_law_t1", metrics["wrong_law_t1"] <= float(GATES["wrong_law_t1_max"])),
        ("wrong_label", metrics["wrong_label"] <= float(GATES["wrong_label_max"])),
        ("zero_k", metrics["zero_k"] <= float(GATES["trap_k_max"])),
        ("shuffle_k", metrics["shuffle_k"] <= float(GATES["trap_k_max"])),
        ("noise_k", metrics["noise_k"] <= float(GATES["trap_k_max"])),
        ("within_iso", metrics["within_iso"] >= float(GATES["within_iso_pass_min"])),
        ("within_iso_shuffle", metrics["within_iso_shuffle"] <= float(GATES["within_iso_trap_max"])),
        ("within_iso_noise", metrics["within_iso_noise"] <= float(GATES["within_iso_trap_max"])),
        ("min_per_law_recall", metrics["min_per_law_recall"] >= float(GATES["per_law_recall_min"])),
    ]
    return [name for name, ok in checks if not ok]


def _split_maps(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    by_seed = {int(record["seed"]): record for record in records}
    voids: list[str] = []
    if int(GATES["debug_seed_excluded"]) in by_seed:
        voids.append("debug seed 100 was scored")
    needed = [int(seed) for seed in GATES["seeds"]] + [int(GATES["fresh_seed"])]
    missing = [seed for seed in needed if seed not in by_seed]
    if missing:
        voids.append("missing seeds " + ",".join(str(seed) for seed in missing))
    pooled = [by_seed[int(seed)] for seed in GATES["seeds"] if int(seed) in by_seed]
    blind = [by_seed[int(seed)] for seed in GATES["blind_seeds"] if int(seed) in by_seed]
    fresh_id = int(GATES["fresh_seed"])
    fresh = [by_seed[fresh_id]] if fresh_id in by_seed else []
    return pooled, blind, fresh, voids


def plus_offdiag(confusion_rows: list[list[int]]) -> int:
    table = np.asarray(confusion_rows, dtype=np.int64)
    index = [int(item) for item in GATES["banks"]["arithmetic"]["plus_family"]]
    block = table[np.ix_(index, index)]
    return int(block.sum() - np.trace(block))


def _banned_spec(name: str, spec: dict[str, Any]) -> str | None:
    blob = json.dumps(spec)
    markers = ("mode_bit", "mode bit", "oracle", "law_id", "law-id", "law_name")
    if any(marker in blob for marker in markers):
        return f"{name} carries a banned marker"
    if spec["eligible"] and (spec["contains_k"] or spec["query_only"]):
        return f"{name} is marked as a banned observation"
    if spec["eligible"] and spec["observation"] != "unlabeled_step":
        return f"{name} is eligible without an unlabeled step"
    return None


def _protocol_voids(
    records: list[dict[str, Any]],
    pooled: list[dict[str, Any]],
    blind: list[dict[str, Any]],
    fresh: list[dict[str, Any]],
) -> list[str]:
    voids: list[str] = []
    for record in records:
        if int(record["decode_correct"]) != int(record["decode_n"]):
            voids.append(f"decode failed on seed {record['seed']}")
        if record["mu_hash"] != record["mu_hash_after"] or record["sigma_hash"] != record["sigma_hash_after"]:
            voids.append(f"frozen bank moved on seed {record['seed']}")
        if int(record["seed"]) == int(GATES["debug_seed_excluded"]):
            voids.append("debug seed present")
        if int(record["plus_offdiag"]) > int(GATES["plus_family_offdiag_max"]):
            voids.append(f"plus family confused itself on seed {record['seed']}")
    if not pooled or not blind or not fresh:
        return voids
    eligible = {name for name, spec in ARM_SPEC.items() if spec["eligible"]}
    if set(GATES["eligible"]) != eligible:
        voids.append("eligible list drifted")
    for name, spec in ARM_SPEC.items():
        marker = _banned_spec(name, spec)
        if marker is not None:
            voids.append(marker)
    for name in GATES["flat_zero_arms"]:
        nonzero = sum(int(record["arms"][name]["nonzero_pick"]) for record in pooled + blind + fresh)
        if nonzero != 0:
            voids.append(f"{name} was not the constant 0")
    for name in GATES["collision_arms"]:
        collisions = sum(int(record["arms"][name]["collision_n"]) for record in pooled)
        if collisions <= 0:
            voids.append(f"{name} reported no score collisions")
    for name in list(GATES["eligible"]) + ["original_step"]:
        fitted = sum(int(record["arms"][name]["self_fit_correct"]) for record in pooled)
        total = sum(int(record["arms"][name]["n"]) for record in pooled)
        if fitted != total:
            voids.append(f"{name} missed its own step")
    original = rates_from_counts(pool_counts(pooled, "original_step"))
    if original["k"] < float(GATES["original_k_min"]):
        voids.append("original step k below the harness floor")
    if original["t1"] < float(GATES["original_t1_min"]):
        voids.append("original step t1 below the harness floor")
    if original["within_iso"] < float(GATES["original_within_iso_min"]):
        voids.append("original within-isometry below the harness floor")
    for name in GATES["query_controls"]:
        if name == "constant_prior":
            cap_key = "constant_prior_k_max"
        elif "single_frame" in name:
            cap_key = "single_frame_k_max"
        else:
            cap_key = "query_k_max"
        cap = float(GATES[cap_key])
        for group in (pooled, blind, fresh):
            rate = rates_from_counts(pool_counts(group, name))["k"]
            if rate > cap:
                voids.append(f"{name} k {rate:.3f} above {cap}")
    for name in GATES["eligible"]:
        row = rates_from_counts(pool_counts(pooled, name))
        if (
            row["within_iso"] > float(GATES["within_iso_fail_max"])
            and row["within_iso_shuffle"] > float(GATES["within_iso_fail_max"])
        ):
            voids.append(f"{name} within-iso survived shuffling")
    if plus_offdiag(pool_counts(pooled, "arith_step")["confusion"]) > int(GATES["plus_family_offdiag_max"]):
        voids.append("plus family off-diagonal is not zero")
    return voids


def _arm_row(
    pooled: list[dict[str, Any]],
    blind: list[dict[str, Any]],
    fresh: list[dict[str, Any]],
    name: str,
) -> dict[str, Any]:
    spec = ARM_SPEC[name]
    splits = {
        "pooled": rates_from_counts(pool_counts(pooled, name)),
        "blind": rates_from_counts(pool_counts(blind, name)),
        "fresh": rates_from_counts(pool_counts(fresh, name)),
    }
    recalls = {
        "pooled": per_law_recalls(pool_counts(pooled, name)),
        "blind": per_law_recalls(pool_counts(blind, name)),
        "fresh": per_law_recalls(pool_counts(fresh, name)),
    }
    native = str(spec["native_score"])
    floor = float(GATES["margin_floors"][native]) if native in GATES["margin_floors"] else None
    failed: dict[str, list[str]] = {}
    if spec["eligible"]:
        for split_name, metrics in splits.items():
            names = open_gate_failures(metrics)
            if floor is not None and metrics["margin"] < floor:
                names = ["margin", *names]
            if names:
                failed[split_name] = names
    if not spec["eligible"]:
        verdict = "CONTROL"
        reason = "not_eligible"
    elif any("min_per_law_recall" in names for names in failed.values()):
        verdict = "FALSIFIED"
        reason = "per_law_recall"
    elif any("margin" in names for names in failed.values()):
        verdict = "FALSIFIED"
        reason = "flat_margin"
    elif failed:
        verdict = "FALSIFIED"
        reason = "open_gates"
    else:
        verdict = "SURVIVE"
        reason = "pass"
    return {
        "verdict": verdict,
        "reason": reason,
        "eligible": bool(spec["eligible"]),
        "observation": spec["observation"],
        "pick": spec["pick"],
        "native_score": native,
        "bank": spec["bank"],
        "compare": spec["compare"],
        "margin_floor": floor,
        "failed_gates": failed,
        "pooled": splits["pooled"],
        "blind": splits["blind"],
        "fresh": splits["fresh"],
        "per_law_recalls": recalls,
        "confusion_pooled": pool_counts(pooled, name)["confusion"],
        "law_names": list(GATES["banks"][spec["bank"]]["laws"]),
    }


def _winner(arms: dict[str, Any], eligible: list[str]) -> str:
    survivors = [name for name in eligible if arms[name]["verdict"] == "SURVIVE"]
    if not survivors:
        return "NONE"
    order = {name: index for index, name in enumerate(GATES["winner_order"])}
    return max(survivors, key=lambda name: (arms[name]["pooled"]["k"], -order.get(name, 99)))


def judge_campaign(records: list[dict[str, Any]], mi_gap: float | None = None) -> dict[str, Any]:
    pooled, blind, fresh, voids = _split_maps(records)
    if pooled and blind and fresh:
        voids.extend(_protocol_voids(records, pooled, blind, fresh))
    if mi_gap is not None and mi_gap > float(GATES["mi_gap_max"]):
        voids.append(f"mi_gap {mi_gap:.4f} exceeds {GATES['mi_gap_max']}")
    arms: dict[str, Any] = {}
    if pooled and blind and fresh:
        for name in ARM_SPEC:
            arms[name] = _arm_row(pooled, blind, fresh, name)
    overall = "VOID"
    winner = "NONE"
    if not voids and arms:
        eligible = list(GATES["eligible"])
        verdicts = {name: arms[name]["verdict"] for name in eligible}
        if all(verdict == "SURVIVE" for verdict in verdicts.values()):
            overall = "PASS"
            winner = _winner(arms, eligible)
        elif any(verdict == "SURVIVE" for verdict in verdicts.values()):
            overall = "PARTIAL"
            winner = _winner(arms, eligible)
        else:
            overall = "FAIL"
            winner = "NONE"
    if voids:
        overall = "VOID"
        winner = "NONE"
    query_void = any("query" in item or "single_frame" in item or "constant" in item for item in voids)
    return {
        "overall": overall,
        "winner": winner,
        "voids": voids,
        "query_only_open_k": "VOID" if query_void else "FAIL",
        "is_general_model": False,
        "arms": arms,
    }


def mi_gap_from_seeds(records: list[dict[str, Any]], key: str, n_laws: int) -> dict[str, float]:
    scored = {int(seed) for seed in GATES["seeds"]}
    chosen = [record for record in records if int(record["seed"]) in scored]
    addr = np.concatenate([np.asarray(record["addr"], dtype=np.int64) for record in chosen])
    k = np.concatenate([np.asarray(record[key], dtype=np.int64) for record in chosen])
    n_addr = int(GATES["n_held_cab"]) * int(GATES["n_slots"])
    raw = plugin_mi(addr, k, n_addr, n_laws)
    rng = np.random.default_rng(int(GATES["attack_salt"]) + n_laws)
    shuffles = [
        plugin_mi(addr, rng.permutation(k), n_addr, n_laws) for _ in range(int(GATES["n_mi_shuffles"]))
    ]
    shuf_mean = float(np.mean(shuffles))
    return {"mi_bits": raw, "mi_shuffle_bits": shuf_mean, "mi_gap": raw - shuf_mean}
