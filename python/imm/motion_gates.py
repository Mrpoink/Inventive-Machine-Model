"""Pre-registered gates for the motion-degree campaign.

The hash covers this blob only. Scoring code refuses to run until the
pre-register file contains the same hash.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import numpy as np

from imm.motion_world import plugin_mi

LAW_NAMES: tuple[str, ...] = ("plus1", "plus3", "mirror", "stay", "hypernym")

GATES: dict[str, Any] = {
    "claim": (
        "A continuous degree of an unlabeled step does not replace discrete "
        "rebuild unless it clears the same open gates, clears a margin floor, "
        "and is not worse than the discrete baseline. No mode bit, no fit on k, "
        "no oracle k in an eligible arm. Continuous MAE is not a pass."
    ),
    "campaign": "motion_degree_k",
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
    "slot_scale": 0.35,
    "noise_trap_std": 1.0,
    "attack_salt": 11,
    "noise_rng_salt": 1011,
    "softmax_salt": 17,
    "softmax_temperature": 1.0,
    "softmax_streams": {"scalar": 0, "signed": 1},
    "noise_streams": {"orbit": 0},
    "open_k_min": 0.50,
    "open_t1_min": 0.50,
    "open_t4_min": 0.40,
    "wrong_law_t1_max": 0.25,
    "wrong_label_max": 0.25,
    "trap_k_max": 0.35,
    "within_iso_pass_min": 0.60,
    "within_iso_fail_max": 0.45,
    "within_iso_trap_max": 0.40,
    "margin_floors": {"neg_sq_degree": 0.50, "explained_step": 0.50},
    "worse_than_discrete_tol": 0.0,
    "iso_laws": [0, 1, 2],
    "identity_law": 3,
    "cabinet_law": 4,
    "oracle_t1_min": 0.90,
    "oracle_wrong_t1_max": 0.25,
    "query_k_max": 0.35,
    "mi_gap_max": 0.10,
    "n_mi_shuffles": 20,
    "emit": "law_rebuild",
    "mu_sigma": "frozen",
    "k_sampling": "uniform_independent_of_address",
    "fit_on_k": False,
    "mae_is_a_pass": False,
    "mode_bits_banned": True,
    "baseline_arm": "discrete_rebuild",
    "query_arm": "query_only",
    "canonical_cabinet": 0,
    "winner_order": [
        "scalar_degree_argmax",
        "signed_degree_argmax",
        "scalar_degree_softmax",
        "signed_degree_softmax",
    ],
    "eligible": [
        "scalar_degree_argmax",
        "scalar_degree_softmax",
        "signed_degree_argmax",
        "signed_degree_softmax",
    ],
}

DEGREE_SPEC: dict[str, Any] = {
    "scalar": "mean_euclidean_chord_of_decoded_rebuilds",
    "signed_slot": "mean_signed_slot_step_div_half_ring",
    "signed_cabinet": "mean_signed_cabinet_step",
    "canonical": "unweighted_mean_over_slots_of_cabinet_0",
    "score": "neg_squared_error",
    "one_frame": "zero_degree",
    "fit_on_k": False,
    "mae_is_a_pass": False,
}


def _arm(
    *,
    eligible: bool,
    observation: str,
    pick: str,
    native_score: str,
    frames: int,
    role: str,
    family: str,
) -> dict[str, Any]:
    return {
        "eligible": eligible,
        "contains_k": False,
        "query_only": observation == "no_step",
        "observation": observation,
        "pick": pick,
        "native_score": native_score,
        "frames": frames,
        "role": role,
        "family": family,
    }


def build_arm_spec() -> dict[str, dict[str, Any]]:
    return {
        "scalar_degree_argmax": _arm(
            eligible=True,
            observation="unlabeled_step_degree",
            pick="argmax",
            native_score="neg_sq_degree",
            frames=3,
            role="attempt",
            family="scalar",
        ),
        "scalar_degree_softmax": _arm(
            eligible=True,
            observation="unlabeled_step_degree",
            pick="softmax",
            native_score="neg_sq_degree",
            frames=3,
            role="attempt",
            family="scalar",
        ),
        "signed_degree_argmax": _arm(
            eligible=True,
            observation="unlabeled_step_degree",
            pick="argmax",
            native_score="neg_sq_degree",
            frames=3,
            role="attempt",
            family="signed",
        ),
        "signed_degree_softmax": _arm(
            eligible=True,
            observation="unlabeled_step_degree",
            pick="softmax",
            native_score="neg_sq_degree",
            frames=3,
            role="attempt",
            family="signed",
        ),
        "discrete_rebuild": _arm(
            eligible=False,
            observation="law_orbit_frames",
            pick="argmax",
            native_score="explained_step",
            frames=3,
            role="baseline",
            family="discrete",
        ),
        "query_only": _arm(
            eligible=False,
            observation="no_step",
            pick="argmax",
            native_score="neg_sq_degree",
            frames=1,
            role="chance_control",
            family="scalar",
        ),
        "oracle_rebuild": {
            "eligible": False,
            "contains_k": True,
            "query_only": False,
            "observation": "oracle_k",
            "pick": "oracle",
            "native_score": "none",
            "frames": 0,
            "role": "banned_control",
            "family": "oracle",
        },
    }


ARM_SPEC = build_arm_spec()


def gate_blob() -> dict[str, Any]:
    return {
        "arms": ARM_SPEC,
        "degree": DEGREE_SPEC,
        "gates": GATES,
        "laws": list(LAW_NAMES),
    }


def gate_hash() -> str:
    raw = json.dumps(gate_blob(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def preregister_markdown() -> str:
    blob = json.dumps(gate_blob(), sort_keys=True, indent=2)
    digest = gate_hash()
    return f"""# Motion degree (continuous) — pre-registration

Written before seeds 0, 1, 2, 3 and fresh seed 7. Debug seed 100 is excluded.

gate_hash: `{digest}`

The hash is SHA-256 of the compact sorted JSON of the gate blob in code
(`gates`, `arms`, `degree`, `laws`). It is not a hash of this markdown file.

## Claim

A continuous degree of motion, read from an unlabeled step, is offered as a
law decision in place of a discrete law index. Map the degree to a law for
scoring, and report the continuous error. Softmax and argmax are two picks
from one score array. The discrete rebuild-fit scorer is the baseline. It is
not eligible to win. A step-free query is the chance control.

No mode bit is an arm or a feature. No law-name label is attached to the
query. The canonical degree is not fit on k. No eligible arm receives oracle
k. μ and σ stay frozen. k is drawn uniformly and independently of the address
(c, s). Chance is 0.20 over five laws.

## Degree

Decode the frames, then rebuild those addresses. A single frame has degree 0.
Each edge contributes a scalar Euclidean chord and a signed pair: slot step
divided by half the ring, and the raw signed cabinet step. The item's degree
is the mean of its edges. Three frames of one law are two copies of the same
step, so the mean is the one-step degree.

Each law's canonical degree is the mean of that degree over every slot of
cabinet 0. It is a property of the bank. It is not estimated from labeled rows.

The soft score is the negative squared error between the observed degree and
each canonical degree. Argmax, lowest index on a tie. Softmax is one seeded
draw at temperature 1. It is not a second signal. Scalar and signed are two
parameterizations. Each has an argmax arm and a softmax arm, and the pair
shares one score array.

Continuous MAE is the mean absolute error of the observed degree against the
true law's canonical degree. It is reported. It is not a pass. A low MAE can
sit next to a flat surface and a worse k than discrete rebuild. Mirror is not
a constant degree: its slot step depends on the start slot, and on slot 0 it
shares stay's chord and stay's signed origin.

## What a pass is

An eligible arm SURVIVES only when pooled seeds 0–3, blind seeds 2–3, and
fresh seed 7 all clear k≥0.50, t1≥0.50, t4≥0.40, wrong-law t1≤0.25,
wrong-label k≤0.25, zero/shuffle/noise k≤0.35, within-isometry ≥0.60,
within-isometry shuffle and noise ≤0.40, and the margin floor.

The margin is the mean gap between the best score and the runner-up.

- `neg_sq_degree` is negative squared error of the degree. Floor 0.50. On this scale, 0.50 is wider than one slot step and narrower than one cabinet step. A surface that separates only the cabinet move is flat.
- `explained_step` is the fraction of observed steps a candidate law rebuilds. Floor 0.50. This is the baseline's score. The baseline is not eligible.

If the margin is below the floor, the arm is FALSIFIED even when argmax
accuracy is above chance. Softmax and argmax that share a flat array are
falsified for that reason.

The same three splits must also have k at least the discrete baseline's k on
that split. A tie is allowed (`worse_than_discrete_tol` is 0). Worse than
discrete is FALSIFIED. The baseline cannot be the winner.

Within-isometry above 0.45 while the shuffled degree stays above 0.45 is VOID.

Winner is the surviving eligible arm with the highest pooled k. Ties follow
`winner_order`. If none survive, the winner is NONE and the campaign is FAIL.
If some survive and some do not, the campaign is PARTIAL. PASS only if every
eligible arm survives. NONE is not a general model. Continuous MAE does not
change that.

## Eligible

scalar_degree_argmax, scalar_degree_softmax, signed_degree_argmax,
signed_degree_softmax.

## Not eligible

discrete_rebuild (baseline), query_only (one frame, degree 0), oracle_rebuild
(banned protocol check that the true law rolls out). Mode bits are not an arm.

## Traps

Shuffle re-pairs later frames with another item. The first frame stays. Zero
replaces the frames with zeros, then the degree is read again. Noise adds
N(0, 1) to every frame coordinate, then the degree is read from the decoded
addresses. wrong-label is the fraction of picks equal to k+1 (mod 5).
wrong-law t1 rolls out the pick and compares it to the rollout of k+1.

## Protocol VOID if

- clean decode of x is not exact, or the μ/σ hashes change during a seed
- oracle t1 < 0.90, or oracle wrong-law t1 > 0.25
- query-only k > 0.35 on pooled, blind, or fresh
- the discrete baseline misses an open gate or its margin floor
- the discrete baseline reports no mirror/stay score collision on seeds 0–3
- scalar softmax and argmax score hashes differ, or the signed pair differs
- the scalar score hash equals the signed score hash
- plugin MI gap I(k; address) − I(k shuffled; address) on seeds 0–3 exceeds 0.10 bits
- an eligible arm has within-isometry > 0.45 and shuffled within-isometry > 0.45
- a scored record uses seed 100
- an eligible spec contains k, is marked query-only, or carries a mode or oracle observation
- an arm named mode_bits exists, or any observation name contains "mode"

## Prior

Soft mix over laws and ring-delta snap failed in the law-theory bake-off
(k ≈ 0.20). Discrete rebuild of an unlabeled step passed in the geometry-cue
campaign (k ≈ 0.977, with the known mirror/stay tie). This file does not
reopen either result. It asks whether a continuous degree replaces that scorer.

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


def _count_keys(record_arm: dict[str, Any]) -> list[str]:
    keys = []
    for key in record_arm:
        if key in {"n", "margin_sum_micro", "degree_mae_sum_micro", "degree_null_mae_sum_micro"}:
            keys.append(key)
        elif key.endswith("_correct") or key.endswith("_n"):
            keys.append(key)
    return keys


def pool_counts(records: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    keys = _count_keys(records[0]["arms"][arm])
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
    mae_micro = int(counts["degree_mae_sum_micro"]) if "degree_mae_sum_micro" in counts else 0
    null_micro = int(counts["degree_null_mae_sum_micro"]) if "degree_null_mae_sum_micro" in counts else 0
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
        "degree_mae": mae_micro / n / 1_000_000,
        "degree_null_mae": null_micro / n / 1_000_000,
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


def _worse(metrics: dict[str, float], baseline: dict[str, float]) -> bool:
    tol = float(GATES["worse_than_discrete_tol"])
    return metrics["k"] + tol < baseline["k"] - 1e-12


def _protocol_voids(
    records: list[dict[str, Any]],
    pooled: list[dict[str, Any]],
    blind: list[dict[str, Any]],
    fresh: list[dict[str, Any]],
) -> list[str]:
    voids: list[str] = []
    if "mode_bits" in ARM_SPEC:
        voids.append("mode bits arm is present")
    for name, spec in ARM_SPEC.items():
        if "mode" in str(spec["observation"]):
            voids.append(f"{name} carries a mode observation")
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
    query_name = str(GATES["query_arm"])
    for group, label in ((pooled, "pooled"), (blind, "blind"), (fresh, "fresh")):
        rate = rates_from_counts(pool_counts(group, query_name))["k"]
        if rate > float(GATES["query_k_max"]):
            voids.append(f"query-only k {rate:.3f} above {GATES['query_k_max']} on {label}")
    baseline_name = str(GATES["baseline_arm"])
    base_floor = float(GATES["margin_floors"]["explained_step"])
    for group, label in ((pooled, "pooled"), (blind, "blind"), (fresh, "fresh")):
        base = rates_from_counts(pool_counts(group, baseline_name))
        missed = open_gate_failures(base)
        if base["margin"] < base_floor:
            missed = ["margin", *missed]
        if missed:
            voids.append(f"discrete baseline missed {','.join(missed)} on {label}")
    collisions = sum(int(record["arms"][baseline_name]["collision_n"]) for record in pooled)
    if collisions <= 0:
        voids.append("discrete baseline reported no mirror/stay collisions")
    if any(
        record["arms"]["scalar_degree_softmax"]["score_sha256"] != record["arms"]["scalar_degree_argmax"]["score_sha256"]
        for record in pooled
    ):
        voids.append("scalar softmax and argmax saw different scores")
    if any(
        record["arms"]["signed_degree_softmax"]["score_sha256"] != record["arms"]["signed_degree_argmax"]["score_sha256"]
        for record in pooled
    ):
        voids.append("signed softmax and argmax saw different scores")
    if any(
        record["arms"]["scalar_degree_argmax"]["score_sha256"] == record["arms"]["signed_degree_argmax"]["score_sha256"]
        for record in pooled
    ):
        voids.append("signed degree collapsed onto the scalar score")
    for name in GATES["eligible"]:
        spec = ARM_SPEC[name]
        banned_obs = spec["observation"] in {"oracle_k", "x+mode"} or "mode" in str(spec["observation"])
        if spec["contains_k"] or spec["query_only"] or banned_obs:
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
    base_splits = {
        "pooled": rates_from_counts(pool_counts(pooled, str(GATES["baseline_arm"]))),
        "blind": rates_from_counts(pool_counts(blind, str(GATES["baseline_arm"]))),
        "fresh": rates_from_counts(pool_counts(fresh, str(GATES["baseline_arm"]))),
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
            if _worse(metrics, base_splits[split_name]):
                names.append("worse_than_discrete")
            if names:
                failed[split_name] = names
    if not spec["eligible"]:
        verdict = "CONTROL"
        reason = str(spec["role"])
    elif failed and any("margin" in names for names in failed.values()):
        verdict = "FALSIFIED"
        reason = "flat_margin"
    elif failed and any("worse_than_discrete" in names for names in failed.values()):
        verdict = "FALSIFIED"
        reason = "worse_than_discrete"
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
        "family": spec["family"],
        "native_score": native,
        "margin_floor": floor,
        "margin_ok": margin_ok if spec["eligible"] else None,
        "failed_gates": failed,
        "pooled": splits["pooled"],
        "blind": splits["blind"],
        "fresh": splits["fresh"],
        "confusion_pooled": pool_counts(pooled, name)["confusion"],
    }


def _winner(arms: dict[str, Any], eligible: list[str]) -> str:
    survivors = [name for name in eligible if arms[name]["verdict"] == "SURVIVE"]
    if not survivors:
        return "NONE"
    order = {name: index for index, name in enumerate(GATES["winner_order"])}
    best = max(survivors, key=lambda name: (arms[name]["pooled"]["k"], -order.get(name, 99)))
    return best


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
    baseline = arms.get(str(GATES["baseline_arm"]), {})
    query = arms.get(str(GATES["query_arm"]), {})
    flat = bool(arms) and all(arms[name]["reason"] == "flat_margin" for name in GATES["eligible"])
    return {
        "overall": overall,
        "winner": winner,
        "voids": voids,
        "query_only_open_k": "FAIL",
        "is_general_model": False,
        "mae_is_a_pass": False,
        "soft_surface_flat": flat and not voids,
        "baseline_separates": baseline.get("pooled", {}).get("k", 0.0) >= float(GATES["open_k_min"]) and not voids,
        "baseline_k": baseline.get("pooled", {}).get("k"),
        "query_k": query.get("pooled", {}).get("k"),
        "arms": arms,
    }


def mi_gap_from_seeds(records: list[dict[str, Any]]) -> dict[str, float]:
    scored = {int(seed) for seed in GATES["seeds"]}
    chosen = [record for record in records if int(record["seed"]) in scored]
    addr = np.concatenate([np.asarray(record["addr"], dtype=np.int64) for record in chosen])
    k = np.concatenate([np.asarray(record["k"], dtype=np.int64) for record in chosen])
    n_addr = int(GATES["n_held_cab"]) * int(GATES["n_slots"])
    raw = plugin_mi(addr, k, n_addr, int(GATES["n_laws"]))
    rng = np.random.default_rng(int(GATES["attack_salt"]))
    shuffles = [plugin_mi(addr, rng.permutation(k), n_addr, int(GATES["n_laws"])) for _ in range(int(GATES["n_mi_shuffles"]))]
    shuf_mean = float(np.mean(shuffles))
    return {"mi_bits": raw, "mi_shuffle_bits": shuf_mean, "mi_gap": raw - shuf_mean}
