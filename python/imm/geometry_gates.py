"""Pre-registered gates for the geometry-cue campaign.

The hash covers this blob only. Scoring code refuses to run until the
pre-register file contains the same hash.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import numpy as np

from imm.geometry_world import plugin_mi

LAW_NAMES: tuple[str, ...] = ("plus1", "plus3", "mirror", "stay", "hypernym")

SEQUENCE_FEATURE_NAMES: tuple[str, ...] = (
    "mean_wrapped_slot_step_norm",
    "mean_cabinet_step",
    "mean_cos_slot_step",
    "mean_sin_slot_step",
    "frac_cabinet_fixed",
    "frac_slot_fixed",
    "frac_mirror_relation",
    "frac_return_to_start_slot",
)

GATES: dict[str, Any] = {
    "claim": (
        "Pick k from query-side geometry. No mode bit, no law-name label, "
        "no oracle k. A single lattice point is not a claimed win."
    ),
    "chance": 0.20,
    "n_laws": 5,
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
    "n_views": 3,
    "traj_frames": 2,
    "public_slot_offsets": [0, 2, 5],
    "prototype_cabinet": 0,
    "softmax_temperature": 1.0,
    "ridge_lambda": 0.01,
    "slot_scale": 0.35,
    "noise_trap_std": 1.0,
    "attack_salt": 11,
    "noise_rng_salt": 1011,
    "softmax_salt": 17,
    "softmax_trap_offsets": [1, 2, 3, 4],
    "demo_salt": 23,
    "noise_streams": {
        "orbit": 0,
        "prototype_x": 1,
        "prototype_y": 2,
        "point": 3,
        "demo": 4,
    },
    "open_k_min": 0.50,
    "open_t1_min": 0.50,
    "open_t4_min": 0.40,
    "wrong_law_t1_max": 0.25,
    "wrong_label_max": 0.25,
    "trap_k_max": 0.35,
    "within_iso_pass_min": 0.60,
    "within_iso_fail_max": 0.45,
    "within_iso_trap_max": 0.40,
    "margin_floors": {
        "explained_step": 0.50,
        "neg_sqdist": 0.50,
        "ridge_output": 0.50,
    },
    "iso_laws": [0, 1, 2],
    "identity_law": 3,
    "cabinet_law": 4,
    "sequence_feature_dim": 8,
    "point_feature_dim": 27,
    "oracle_t1_min": 0.90,
    "oracle_wrong_t1_max": 0.25,
    "mode_bits_k_min": 0.95,
    "one_demo_k_min": 0.80,
    "constant_prior_k_max": 0.35,
    "point_k_max": 0.35,
    "public_k_max": 0.35,
    "mi_gap_max": 0.10,
    "n_mi_shuffles": 20,
    "emit": "law_rebuild",
    "mu_sigma": "frozen",
    "k_sampling": "uniform_independent_of_address",
    "query_only_claimed": False,
    "winner_order": [
        "law_scorer",
        "multi_view_orbit",
        "unlabeled_traj_stubs",
        "invariant_features",
        "law_prototypes_argmax",
        "law_prototypes_softmax",
    ],
    "eligible": [
        "multi_view_orbit",
        "law_prototypes_softmax",
        "law_prototypes_argmax",
        "unlabeled_traj_stubs",
        "invariant_features",
        "law_scorer",
    ],
}


def _arm(
    *,
    eligible: bool,
    observation: str,
    pick: str,
    native_score: str,
    frames: int,
    role: str,
) -> dict[str, Any]:
    return {
        "eligible": eligible,
        "contains_k": False,
        "query_only": False,
        "observation": observation,
        "pick": pick,
        "native_score": native_score,
        "frames": frames,
        "role": role,
    }


def build_arm_spec() -> dict[str, dict[str, Any]]:
    return {
        "multi_view_orbit": _arm(
            eligible=True,
            observation="law_orbit_frames",
            pick="argmax",
            native_score="explained_step",
            frames=3,
            role="attempt",
        ),
        "law_prototypes_softmax": _arm(
            eligible=True,
            observation="unlabeled_displacement",
            pick="softmax",
            native_score="neg_sqdist",
            frames=2,
            role="attempt",
        ),
        "law_prototypes_argmax": _arm(
            eligible=True,
            observation="unlabeled_displacement",
            pick="argmax",
            native_score="neg_sqdist",
            frames=2,
            role="attempt",
        ),
        "unlabeled_traj_stubs": _arm(
            eligible=True,
            observation="unlabeled_step",
            pick="argmax",
            native_score="explained_step",
            frames=2,
            role="attempt",
        ),
        "invariant_features": _arm(
            eligible=True,
            observation="address_free_step_features",
            pick="ridge_argmax",
            native_score="ridge_output",
            frames=3,
            role="attempt",
        ),
        "law_scorer": _arm(
            eligible=True,
            observation="law_orbit_frames",
            pick="argmax",
            native_score="explained_step",
            frames=3,
            role="attempt",
        ),
        "point_invariant": _arm(
            eligible=False,
            observation="x",
            pick="ridge_argmax",
            native_score="ridge_output",
            frames=1,
            role="point_control",
        ),
        "public_multiview": _arm(
            eligible=False,
            observation="public_slot_offsets",
            pick="argmax",
            native_score="explained_step",
            frames=3,
            role="camera_control",
        ),
        "constant_prior": _arm(
            eligible=False,
            observation="none",
            pick="constant_0",
            native_score="none",
            frames=0,
            role="chance_control",
        ),
        "mode_bits": {
            "eligible": False,
            "contains_k": True,
            "query_only": False,
            "observation": "x+mode",
            "pick": "argmax",
            "native_score": "one_hot",
            "frames": 1,
            "role": "banned_control",
        },
        "oracle_rebuild": {
            "eligible": False,
            "contains_k": True,
            "query_only": False,
            "observation": "oracle_k",
            "pick": "oracle",
            "native_score": "none",
            "frames": 0,
            "role": "banned_control",
        },
        "one_demo": _arm(
            eligible=False,
            observation="fresh_address_pair",
            pick="argmax",
            native_score="explained_step",
            frames=2,
            role="demo_control",
        ),
    }


ARM_SPEC = build_arm_spec()


def gate_blob() -> dict[str, Any]:
    return {
        "arms": ARM_SPEC,
        "features": list(SEQUENCE_FEATURE_NAMES),
        "gates": GATES,
        "laws": list(LAW_NAMES),
    }


def gate_hash() -> str:
    raw = json.dumps(gate_blob(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def preregister_markdown() -> str:
    blob = json.dumps(gate_blob(), sort_keys=True, indent=2)
    digest = gate_hash()
    return f"""# Geometry cue + law scorer — pre-registration

Written before seeds 0, 1, 2, 3 and fresh seed 7. Debug seed 100 is excluded.

gate_hash: `{digest}`

The hash is SHA-256 of the compact sorted JSON of the gate blob in code
(`gates`, `arms`, `features`, `laws`). It is not a hash of this markdown file.

## Claim

Pick the law index k from query-side geometry. The observation has no mode
bit, no law-name label, and no oracle k. μ and σ stay frozen. When a pick
exists, emit is that law, then rebuild. k is drawn uniformly and independently
of the address (c, s). Chance is 0.20 over five laws.

This file does not re-open query-only open-k. A single lattice point was
already FAIL (MI gap 0, k at chance). The point-invariant control is not
eligible. If its test k rises above 0.35, the run is VOID.

Shared slot isometries are plus1, plus3, and mirror. Stay is the identity.
Hypernym moves the cabinet. Mirror and stay agree on slots 0 and 8. A pass
may miss those ties. Separating only residual classes is not a pass:
within-isometry accuracy has to clear 0.60, and its shuffle and noise have
to fall to 0.40 or below.

## What a pass is

An eligible arm SURVIVES only when pooled seeds 0–3, blind seeds 2–3, and
fresh seed 7 all clear k≥0.50, t1≥0.50, t4≥0.40, wrong-law t1≤0.25,
wrong-label k≤0.25, zero/shuffle/noise k≤0.35, within-isometry ≥0.60, and
within-isometry shuffle and noise ≤0.40.

The same three splits must clear the margin floor of the arm's native score.
The margin is the mean gap between the best score and the runner-up.

- `explained_step` is the fraction of observed steps the candidate law rebuilds. Floor 0.50.
- `neg_sqdist` is negative squared distance to the nearest train exemplar. Floor 0.50 on that squared-distance scale. That is wider than one slot chord and narrower than a cabinet move.
- `ridge_output` is the linear prediction of a one-hot law. Floor 0.50 on that output scale.

If the margin is below the floor, the arm is FALSIFIED even when argmax
accuracy is above chance. Prototype softmax and prototype argmax share one
score array. A flat array falsifies both picks for that reason. Softmax is
one seeded draw at temperature 1 from those scores. It is not a second signal.

within-isometry above 0.45 while the shuffled features stay above 0.45 is VOID.
Winner is the surviving eligible arm with the highest pooled k. Ties follow
`winner_order`, which lists the graphed scorer first. If none survive, the
winner is NONE and the campaign is FAIL. If some survive and some do not, the
campaign is PARTIAL. PASS only if every eligible arm survives. NONE is not a
general model. PARTIAL is not a query-only recovery.

## Eligible

multi_view_orbit, law_prototypes_softmax, law_prototypes_argmax,
unlabeled_traj_stubs, invariant_features, law_scorer.

- Multi-view orbit: three frames of the hidden law, x, law(x), law²(x). Pick is argmax of s.
- Law prototypes: one unlabeled displacement exemplar per slot from cabinet 0, grouped by law. The query is the held item's own displacement. Softmax and argmax read the same scores.
- Unlabeled traj stubs: one (x→y) pair of the query item. No law name on the pair.
- Invariant features: eight summaries of the observed steps (signed slot step, cabinet step, sin/cos, fixed-set rates, mirror relation, return rate). A ridge map is fit on train cabinets only. The test vector has no law id.
- Graphed scorer: s(law | frames) = fraction of decoded steps that law rebuilds. Argmax, lowest index on a tie. The graph is this function on the three-frame orbits, and the same function on one frame (no step, s = 0).

## Not eligible

point_invariant (features of x alone), public_multiview (slot offsets 0, +2, +5, the same for every law), constant_prior, mode_bits, oracle_rebuild, one_demo (a pair on a fresh address; control only).

## Traps

Shuffle re-pairs an item's continuation with another item. The first frame stays. Prototype shuffle re-pairs y. Noise adds N(0, 1) to every geometry vector, then rescores. Zero replaces the geometry with zeros, then rescores. wrong-label is the fraction of picks equal to k+1 (mod 5). wrong-law t1 rolls out the pick and compares it to the rollout of k+1.

## Protocol VOID if

- clean decode of x is not exact, or the μ/σ hashes change during a seed
- oracle t1 < 0.90, or oracle wrong-law t1 > 0.25
- mode-bit k < 0.95, shuffled mode k > 0.35, zeroed mode k > 0.35, or geometry-noise with the mode channel kept < 0.95
- one-demo k < 0.80, or its zero/shuffle/noise k > 0.35
- constant-prior k > 0.35
- point-invariant test k > 0.35 on pooled, blind, or fresh
- public-multiview test k > 0.35 on pooled, blind, or fresh
- plugin MI gap I(k; address) − I(k shuffled; address) on seeds 0–3 exceeds 0.10 bits
- prototype softmax and argmax score hashes differ
- law_scorer and multi_view_orbit prediction hashes differ
- mirror/stay score collisions on the law scorer are zero
- an eligible arm has within-isometry > 0.45 and shuffled within-isometry > 0.45
- a scored record uses seed 100
- an eligible spec contains k, is marked query-only, or carries a mode observation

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


def _balanced(counts: dict[str, Any], suffix: str) -> float:
    recalls = []
    for cls in range(3):
        total = int(counts[f"class{cls}_n"])
        if total <= 0:
            raise RuntimeError(f"residual class {cls} has no rows")
        recalls.append(int(counts[f"class{cls}_{suffix}"]) / total)
    return float(np.mean(recalls))


def pool_counts(records: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    keys = [
        key
        for key in records[0]["arms"][arm]
        if key in {"n", "margin_sum_micro"} or key.endswith("_correct") or key.endswith("_n")
    ]
    pooled: dict[str, Any] = {}
    for key in keys:
        pooled[key] = int(sum(int(record["arms"][arm][key]) for record in records))
    conf = np.zeros((int(GATES["n_laws"]), int(GATES["n_laws"])), dtype=np.int64)
    for record in records:
        conf += np.asarray(record["arms"][arm]["confusion"], dtype=np.int64)
    pooled["confusion"] = conf.tolist()
    return pooled


def rates_from_counts(counts: dict[str, Any]) -> dict[str, float]:
    n = int(counts["n"])
    train_n = int(counts["train_n"])
    micro = int(counts["margin_sum_micro"]) if "margin_sum_micro" in counts else 0
    return {
        "k": int(counts["k_correct"]) / n,
        "t1": int(counts["t1_correct"]) / n,
        "t4": int(counts["t4_correct"]) / n,
        "wrong_law_t1": int(counts["wrong_t1_correct"]) / n,
        "zero_k": int(counts["zero_correct"]) / n,
        "shuffle_k": int(counts["shuffle_correct"]) / n,
        "noise_k": int(counts["noise_correct"]) / n,
        "train_label": int(counts["train_correct"]) / train_n,
        "wrong_label": int(counts["wrong_label_correct"]) / n,
        "within_iso": int(counts["iso_correct"]) / int(counts["iso_n"]),
        "within_iso_shuffle": int(counts["iso_shuffle_correct"]) / int(counts["iso_n"]),
        "within_iso_noise": int(counts["iso_noise_correct"]) / int(counts["iso_n"]),
        "class_balanced": _balanced(counts, "correct"),
        "margin": micro / n / 1_000_000,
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


def _protocol_voids(records: list[dict[str, Any]], pooled: list[dict[str, Any]], blind: list[dict[str, Any]], fresh: list[dict[str, Any]]) -> list[str]:
    voids: list[str] = []
    for record in records:
        if int(record["decode_correct"]) != int(record["decode_n"]):
            voids.append(f"decode failed on seed {record['seed']}")
        if record["mu_hash"] != record["mu_hash_after"] or record["sigma_hash"] != record["sigma_hash_after"]:
            voids.append(f"frozen bank moved on seed {record['seed']}")
        if int(record["seed"]) == int(GATES["debug_seed_excluded"]):
            voids.append("debug seed present")
    if not pooled or not blind or not fresh:
        return voids
    oracle = rates_from_counts(pool_counts(pooled, "oracle_rebuild"))
    if oracle["t1"] < float(GATES["oracle_t1_min"]):
        voids.append("oracle t1 below gate")
    if oracle["wrong_law_t1"] > float(GATES["oracle_wrong_t1_max"]):
        voids.append("oracle wrong-law t1 above gate")
    mode = rates_from_counts(pool_counts(pooled, "mode_bits"))
    if mode["k"] < float(GATES["mode_bits_k_min"]):
        voids.append("mode bits below gate")
    if mode["shuffle_k"] > float(GATES["trap_k_max"]):
        voids.append("shuffled mode channel stayed informative")
    if mode["zero_k"] > float(GATES["trap_k_max"]):
        voids.append("zeroed mode channel stayed informative")
    if mode["noise_k"] < float(GATES["mode_bits_k_min"]):
        voids.append("mode bits died under geometry noise")
    demo = rates_from_counts(pool_counts(pooled, "one_demo"))
    if demo["k"] < float(GATES["one_demo_k_min"]):
        voids.append("one-demo control below gate")
    for trap in ("zero_k", "shuffle_k", "noise_k"):
        if demo[trap] > float(GATES["trap_k_max"]):
            voids.append(f"one-demo {trap} above trap max")
    prior = rates_from_counts(pool_counts(pooled, "constant_prior"))
    if prior["k"] > float(GATES["constant_prior_k_max"]):
        voids.append("constant prior above chance gate")
    for name, limit_key, groups in (
        ("point_invariant", "point_k_max", (pooled, blind, fresh)),
        ("public_multiview", "public_k_max", (pooled, blind, fresh)),
    ):
        for group in groups:
            rate = rates_from_counts(pool_counts(group, name))["k"]
            if rate > float(GATES[limit_key]):
                voids.append(f"{name} k {rate:.3f} above {GATES[limit_key]}")
    if any(record["arms"]["law_prototypes_softmax"]["score_sha256"] != record["arms"]["law_prototypes_argmax"]["score_sha256"] for record in pooled):
        voids.append("prototype softmax and argmax saw different scores")
    if any(record["arms"]["law_scorer"]["pred_sha256"] != record["arms"]["multi_view_orbit"]["pred_sha256"] for record in pooled):
        voids.append("law scorer and multi-view predictions differ")
    collisions = sum(int(record["arms"]["law_scorer"]["collision_n"]) for record in pooled)
    if collisions <= 0:
        voids.append("law scorer reported no mirror/stay collisions")
    for name in GATES["eligible"]:
        spec = ARM_SPEC[name]
        if spec["contains_k"] or spec["query_only"] or spec["observation"] in {"x+mode", "oracle_k"}:
            voids.append(f"{name} is marked as a banned observation")
        row = rates_from_counts(pool_counts(pooled, name))
        if row["within_iso"] > float(GATES["within_iso_fail_max"]) and row["within_iso_shuffle"] > float(GATES["within_iso_fail_max"]):
            voids.append(f"{name} within-iso survived shuffling")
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
    native = str(spec["native_score"])
    floor = float(GATES["margin_floors"][native]) if native in GATES["margin_floors"] else None
    failed: dict[str, list[str]] = {}
    margin_ok = True
    if spec["eligible"]:
        for split_name, metrics in splits.items():
            names = open_gate_failures(metrics)
            if floor is not None and metrics["margin"] < floor:
                names = ["margin", *names]
                margin_ok = False
            if names:
                failed[split_name] = names
    if not spec["eligible"]:
        verdict = "CONTROL"
        reason = "not_eligible"
    elif failed and any("margin" in names for names in failed.values()):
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
        "margin_floor": floor,
        "margin_ok": margin_ok if spec["eligible"] else None,
        "failed_gates": failed,
        "pooled": splits["pooled"],
        "blind": splits["blind"],
        "fresh": splits["fresh"],
        "confusion_pooled": pool_counts(pooled, name)["confusion"],
    }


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
        eligible = [name for name in GATES["eligible"]]
        verdicts = {name: arms[name]["verdict"] for name in eligible}
        if any(verdict == "VOID" for verdict in verdicts.values()):
            overall = "VOID"
            winner = "NONE"
        elif all(verdict == "SURVIVE" for verdict in verdicts.values()):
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
    scorer = arms.get("law_scorer", {})
    return {
        "overall": overall,
        "winner": winner,
        "voids": voids,
        "query_only_open_k": "FAIL",
        "is_general_model": False,
        "scorer_separates": scorer.get("verdict") == "SURVIVE" and not voids,
        "arms": arms,
    }


def _winner(arms: dict[str, Any], eligible: list[str]) -> str:
    survivors = [name for name in eligible if arms[name]["verdict"] == "SURVIVE"]
    if not survivors:
        return "NONE"
    order = {name: index for index, name in enumerate(GATES["winner_order"])}
    best = max(survivors, key=lambda name: (arms[name]["pooled"]["k"], -order.get(name, 99)))
    return best


def mi_gap_from_seeds(records: list[dict[str, Any]]) -> dict[str, float]:
    scored = {int(seed) for seed in GATES["seeds"]}
    chosen = [record for record in records if int(record["seed"]) in scored]
    addr = np.concatenate([np.asarray(record["addr"], dtype=np.int64) for record in chosen])
    k = np.concatenate([np.asarray(record["k"], dtype=np.int64) for record in chosen])
    n_addr = int(GATES["n_held_cab"]) * int(GATES["n_slots"])
    raw = plugin_mi(addr, k, n_addr, int(GATES["n_laws"]))
    rng = np.random.default_rng(int(GATES["attack_salt"]))
    shuffles = [
        plugin_mi(addr, rng.permutation(k), n_addr, int(GATES["n_laws"]))
        for _ in range(int(GATES["n_mi_shuffles"]))
    ]
    shuf_mean = float(np.mean(shuffles))
    return {"mi_bits": raw, "mi_shuffle_bits": shuf_mean, "mi_gap": raw - shuf_mean}
