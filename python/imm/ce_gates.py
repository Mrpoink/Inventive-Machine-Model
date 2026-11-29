"""Pre-registered gates for the CE step sidecar and known-step memory.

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

CE_FEATURES: tuple[str, ...] = (
    "linear_ce_on_unlabeled_delta",
    "mlp_ce_on_unlabeled_concat",
    "single_frame_ablation",
    "memory_attention_over_train_steps",
    "memory_values_are_train_k",
    "query_has_no_mode_bit",
    "query_has_no_law_id",
    "no_oracle_k_at_test",
    "lattice_frozen",
    "sidecar_only_train",
    "softmax_temperature_one",
    "adam_full_batch",
    "tie_break_lowest_index",
    "raw_scale_no_sqrt_d",
    "same_picks_not_a_new_win",
    "nontie_gain_required_to_beat_scorer",
)

GATES: dict[str, Any] = {
    "claim": (
        "Can a CE sidecar, or attention over steps already stored from training, "
        "recover law k from an unlabeled step better than rebuild-fit s? "
        "The query has no mode bit and no law id. A single frame is not a claimed win. "
        "The same picks as s are not a new win."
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
    "train_epochs": 300,
    "linear_lr": 0.05,
    "mlp_lr": 0.01,
    "mlp_hidden": 64,
    "l2": 0.0001,
    "init_scale": 0.02,
    "init_salt": 41,
    "adam_beta1": 0.9,
    "adam_beta2": 0.999,
    "adam_eps": 1e-8,
    "softmax_temperature": 1.0,
    "slot_scale": 0.35,
    "noise_trap_std": 1.0,
    "attack_salt": 11,
    "noise_rng_salt": 1011,
    "softmax_salt": 17,
    "softmax_trap_offsets": [1, 2, 3, 4],
    "fit_salt": {
        "ce_linear_delta": 0,
        "ce_mlp_concat": 1,
        "ce_linear_point": 2,
        "ce_mlp_point": 3,
    },
    "softmax_arm_salt": {
        "memory_attention_softmax": 0,
        "memory_point_softmax": 20,
    },
    "demo_salt": 23,
    "noise_streams": {
        "orbit": 0,
        "point": 3,
        "demo": 4,
        "step": 5,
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
        "ce_softmax_prob": 0.50,
        "memory_attention_mass": 0.50,
    },
    "iso_laws": [0, 1, 2],
    "identity_law": 3,
    "cabinet_law": 4,
    "oracle_t1_min": 0.90,
    "oracle_wrong_t1_max": 0.25,
    "mode_bits_k_min": 0.95,
    "one_demo_k_min": 0.80,
    "constant_prior_k_max": 0.35,
    "point_k_max": 0.35,
    "mi_gap_max": 0.10,
    "n_mi_shuffles": 20,
    "emit": "law_rebuild",
    "mu_sigma": "frozen",
    "train": "sidecar_only",
    "k_sampling": "uniform_independent_of_address",
    "query_only_claimed": False,
    "query_carries_k": False,
    "same_picks_rule": "same_prediction_hash_is_not_a_new_win",
    "new_win_rule": "strict_k_and_nontie_on_pooled_blind_fresh",
    "attention_scale": "raw_squared_euclidean",
    "baseline_k_correct": 4003,
    "baseline_n": 4096,
    "baseline_collision_n": 186,
    "baseline_fresh_k_correct": 994,
    "baseline_fresh_n": 1024,
    "winner_order": [
        "law_scorer",
        "ce_mlp_concat",
        "ce_linear_delta",
        "memory_attention_argmax",
        "memory_attention_softmax",
        "ce_linear_point",
        "ce_mlp_point",
        "memory_point_argmax",
        "memory_point_softmax",
    ],
    "eligible": [
        "ce_linear_delta",
        "ce_mlp_concat",
        "ce_linear_point",
        "ce_mlp_point",
        "memory_attention_argmax",
        "memory_attention_softmax",
        "memory_point_argmax",
        "memory_point_softmax",
        "law_scorer",
    ],
    "attempt_arms": [
        "ce_linear_delta",
        "ce_mlp_concat",
        "memory_attention_argmax",
        "memory_attention_softmax",
    ],
    "score_pairs": [
        ["memory_attention_softmax", "memory_attention_argmax"],
        ["memory_point_softmax", "memory_point_argmax"],
    ],
    "point_arms": [
        "ce_linear_point",
        "ce_mlp_point",
        "memory_point_argmax",
        "memory_point_softmax",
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
        "ce_linear_delta": _arm(
            eligible=True,
            observation="unlabeled_delta",
            pick="softmax_argmax",
            native_score="ce_softmax_prob",
            frames=2,
            role="attempt",
        ),
        "ce_mlp_concat": _arm(
            eligible=True,
            observation="unlabeled_concat",
            pick="softmax_argmax",
            native_score="ce_softmax_prob",
            frames=2,
            role="attempt",
        ),
        "ce_linear_point": _arm(
            eligible=True,
            observation="single_frame",
            pick="softmax_argmax",
            native_score="ce_softmax_prob",
            frames=1,
            role="ablation",
        ),
        "ce_mlp_point": _arm(
            eligible=True,
            observation="single_frame",
            pick="softmax_argmax",
            native_score="ce_softmax_prob",
            frames=1,
            role="ablation",
        ),
        "memory_attention_argmax": _arm(
            eligible=True,
            observation="memory_unlabeled_step",
            pick="argmax",
            native_score="memory_attention_mass",
            frames=2,
            role="attempt",
        ),
        "memory_attention_softmax": _arm(
            eligible=True,
            observation="memory_unlabeled_step",
            pick="softmax",
            native_score="memory_attention_mass",
            frames=2,
            role="attempt",
        ),
        "memory_point_argmax": _arm(
            eligible=True,
            observation="memory_single_frame",
            pick="argmax",
            native_score="memory_attention_mass",
            frames=1,
            role="ablation",
        ),
        "memory_point_softmax": _arm(
            eligible=True,
            observation="memory_single_frame",
            pick="softmax",
            native_score="memory_attention_mass",
            frames=1,
            role="ablation",
        ),
        "law_scorer": _arm(
            eligible=True,
            observation="law_orbit_frames",
            pick="argmax",
            native_score="explained_step",
            frames=3,
            role="baseline",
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
        "features": list(CE_FEATURES),
        "gates": GATES,
        "laws": list(LAW_NAMES),
    }


def gate_hash() -> str:
    raw = json.dumps(gate_blob(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def preregister_markdown() -> str:
    blob = json.dumps(gate_blob(), sort_keys=True, indent=2)
    digest = gate_hash()
    return f"""# CE step sidecar — pre-registration

Written before seeds 0, 1, 2, 3 and fresh seed 7. Debug seed 100 is excluded.

gate_hash: `{digest}`

The hash is SHA-256 of the compact sorted JSON of the gate blob in code
(`gates`, `arms`, `features`, `laws`). It is not a hash of this markdown file.

## Claim

Can a small cross-entropy sidecar, or attention over steps the model has
already stored, recover the law index k from an unlabeled step better than
rebuild-fit s? The query has no mode bit, no law-name label, and no oracle k.
μ and σ stay frozen. Training updates the sidecar only. When a pick exists,
emit is that law, then rebuild. k is drawn uniformly and independently of the
address (c, s). Chance is 0.20 over five laws.

Training may use k as the CE target. The memory bank may store that same
training k as the value of a step it has already seen. The stored vector is
the unlabeled step. The query never carries k, a mode channel, or a law name.
Test rows never enter the fit or the bank.

This file does not re-open query-only open-k. A single lattice point was
already FAIL. The single-frame arms are eligible ablations. If any of them
scores k above 0.35 on pooled seeds 0–3, blind seeds 2–3, or fresh seed 7,
the run is VOID.

Shared slot isometries are plus1, plus3, and mirror. Stay is the identity.
Hypernym moves the cabinet. Mirror and stay agree on slots 0 and 8. A pass
may miss those ties. Separating only residual classes is not a pass:
within-isometry accuracy has to clear 0.60, and its shuffle and noise have
to fall to 0.40 or below.

## Scores

- `ce_linear_delta`: multinomial logistic regression on Δ = after − before.
  Full-batch Adam, cross-entropy, the locked learning rate, epoch count, L2,
  and initialization. The pick is the mode of the temperature-1 softmax.
  The native score is that probability. Margin floor 0.50.
- `ce_mlp_concat`: one hidden ReLU layer on concat(before, after), same loss
  and the same softmax mode. Margin floor 0.50 on the probability.
- Single-frame ablations use the before frame alone, linear and MLP. Expected miss.
- `memory_attention`: keys are the training steps (Δ, or the before frame in
  the ablation). Values are the training k of those steps. The logit is raw
  −||query − key||² with no 1/√d factor. Softmax over keys uses temperature 1.
  The class score is the summed attention mass. Argmax breaks a tie toward the
  lowest law index. The softmax arm draws once from that same mass. Margin
  floor 0.50 on the mass.
- `law_scorer`: s on the three-frame orbit, the rebuild-fit baseline. Floor
  0.50. The baseline counts below are locked. A mismatch voids the run. Those
  counts were published before this file. They are not a target to fit.

There is no learned temperature and no feature standardization.

## What a pass is

An eligible arm SURVIVES only when pooled seeds 0–3, blind seeds 2–3, and
fresh seed 7 all clear k≥0.50, t1≥0.50, t4≥0.40, wrong-law t1≤0.25,
wrong-label k≤0.25, zero/shuffle/noise k≤0.35, within-isometry ≥0.60, and
within-isometry shuffle and noise ≤0.40.

The same three splits must clear the margin floor of the arm's native score.
The margin is the mean gap between the best score and the runner-up. If the
margin is below the floor, the arm is FALSIFIED even when accuracy is above
chance.

within-isometry above 0.45 while the shuffled features stay above 0.45 is VOID.
Winner is the surviving eligible arm with the highest pooled k, except that a
survivor which does not beat rebuild-fit does not outrank `law_scorer` when
the scorer also survives. Ties follow `winner_order`, which lists the rebuild
scorer first.

An arm whose prediction hash equals `law_scorer` on every scored seed is the
same pick. It cannot outrank `law_scorer`, and it is not a new win.

A new win over rebuild-fit requires all of the following. The arm's role is
`attempt`. It SURVIVES. Its picks differ from the scorer. Its k is strictly
higher than the scorer on pooled, blind, and fresh. On the rows where the
scorer's score is not tied, its accuracy is strictly higher than the scorer
on those same three splits. A gain that exists only on the mirror/stay tie
is not a new win. Margin numbers are not ranked across score families. Clearing
the native margin floor is already required to SURVIVE.

If none survive, the winner is NONE and the campaign is FAIL. If some survive
and some do not, the campaign is PARTIAL. PASS only if every eligible arm
survives. The single-frame arms are eligible and are expected to miss these
gates, so a step-specific result is PARTIAL. NONE is not a general model.
PARTIAL is not a query-only recovery and is not a new mechanism when the picks
match s or the nontie rows do not improve.

## Eligible

ce_linear_delta, ce_mlp_concat, ce_linear_point, ce_mlp_point,
memory_attention_argmax, memory_attention_softmax, memory_point_argmax,
memory_point_softmax, law_scorer.

## Not eligible

constant_prior, mode_bits, oracle_rebuild, one_demo (a pair on a fresh
address; control only). Mode bits and oracle k contain the law index. They
cannot win.

## Traps

Shuffle re-pairs an item's continuation with another item. The first frame
stays. The fitted sidecar and the memory bank stay as they were. Noise adds
N(0, 1) to every frame, then rescores. Zero replaces the frames with zeros,
then rescores. wrong-label is the fraction of picks equal to k+1 (mod 5).
wrong-law t1 rolls out the pick and compares it to the rollout of k+1.

## Protocol VOID if

- clean decode of x is not exact, or the μ/σ hashes change during a seed
- a sidecar input width is not the unlabeled geometry width
- oracle t1 < 0.90, or oracle wrong-law t1 > 0.25
- mode-bit k < 0.95, shuffled mode k > 0.35, zeroed mode k > 0.35, or the mode channel kept under geometry noise < 0.95
- one-demo k < 0.80, or its zero/shuffle/noise k > 0.35
- constant-prior k > 0.35
- any single-frame arm has test k > 0.35 on pooled, blind, or fresh
- plugin MI gap I(k; address) − I(k shuffled; address) on seeds 0–3 exceeds 0.10 bits
- a softmax arm and its argmax twin have different score hashes
- law_scorer on seeds 0–3 is not 4003/4096 correct, or its mirror/stay collisions are not 186
- law_scorer on fresh seed 7 is not 994/1024 correct
- an eligible arm has within-isometry > 0.45 and shuffled within-isometry > 0.45
- a scored record uses seed 100
- an eligible spec contains k, is marked query-only, or carries a mode or oracle observation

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
    nontie_n = int(counts["nontie_n"])
    if nontie_n <= 0:
        raise RuntimeError("scorer tie mask removed every row")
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
        "nontie_k": int(counts["nontie_correct"]) / nontie_n,
        "nontie_scorer_k": int(counts["nontie_scorer_correct"]) / nontie_n,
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


def _same_pick(records: list[dict[str, Any]], arm: str) -> bool:
    return all(
        record["arms"][arm]["pred_sha256"] == record["arms"]["law_scorer"]["pred_sha256"]
        for record in records
    )


def _protocol_voids(
    records: list[dict[str, Any]],
    pooled: list[dict[str, Any]],
    blind: list[dict[str, Any]],
    fresh: list[dict[str, Any]],
) -> list[str]:
    voids: list[str] = []
    width = int(GATES["d_mu"]) + int(GATES["d_slot"])
    for record in records:
        if int(record["decode_correct"]) != int(record["decode_n"]):
            voids.append(f"decode failed on seed {record['seed']}")
        if record["mu_hash"] != record["mu_hash_after"] or record["sigma_hash"] != record["sigma_hash_after"]:
            voids.append(f"frozen bank moved on seed {record['seed']}")
        if int(record["seed"]) == int(GATES["debug_seed_excluded"]):
            voids.append("debug seed present")
        feature_width = record.get("feature_width")
        if not isinstance(feature_width, dict):
            voids.append(f"feature width missing on seed {record['seed']}")
        elif int(feature_width["delta"]) != width or int(feature_width["point"]) != width or int(feature_width["concat"]) != width * 2:
            voids.append(f"sidecar width drifted on seed {record['seed']}")
        if int(record.get("train_test_cabinet_overlap", 1)) != 0:
            voids.append(f"held cabinets entered training on seed {record['seed']}")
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
    for name in GATES["point_arms"]:
        for group in (pooled, blind, fresh):
            rate = rates_from_counts(pool_counts(group, name))["k"]
            if rate > float(GATES["point_k_max"]):
                voids.append(f"{name} k {rate:.3f} above {GATES['point_k_max']}")
    for left, right in GATES["score_pairs"]:
        if any(record["arms"][left]["score_sha256"] != record["arms"][right]["score_sha256"] for record in pooled):
            voids.append(f"{left} and {right} saw different scores")
    baseline = pool_counts(pooled, "law_scorer")
    if int(baseline["k_correct"]) != int(GATES["baseline_k_correct"]) or int(baseline["n"]) != int(GATES["baseline_n"]):
        voids.append("law_scorer baseline does not match the geometry-cue campaign")
    collisions = sum(int(record["arms"]["law_scorer"]["collision_n"]) for record in pooled)
    if collisions != int(GATES["baseline_collision_n"]):
        voids.append("mirror/stay collisions do not match the geometry-cue campaign")
    fresh_base = pool_counts(fresh, "law_scorer")
    if int(fresh_base["k_correct"]) != int(GATES["baseline_fresh_k_correct"]) or int(fresh_base["n"]) != int(GATES["baseline_fresh_n"]):
        voids.append("fresh law_scorer baseline does not match the geometry-cue campaign")
    for name in GATES["eligible"]:
        spec = ARM_SPEC[name]
        banned_obs = spec["observation"] in {"x+mode", "oracle_k"}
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
        "role": spec["role"],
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
        "beats_rebuild_fit": False,
    }


def _beats(row: dict[str, Any], scorer: dict[str, Any]) -> bool:
    if row["verdict"] != "SURVIVE" or row["role"] != "attempt":
        return False
    if row.get("same_picks_as_scorer"):
        return False
    if scorer.get("verdict") != "SURVIVE":
        return False
    for split in ("pooled", "blind", "fresh"):
        if float(row[split]["k"]) <= float(scorer[split]["k"]):
            return False
        if float(row[split]["nontie_k"]) <= float(scorer[split]["nontie_k"]):
            return False
    return True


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
        scored = pooled + fresh
        for name in arms:
            arms[name]["same_picks_as_scorer"] = _same_pick(scored, name)
        scorer = arms["law_scorer"]
        for name in GATES["attempt_arms"]:
            arms[name]["beats_rebuild_fit"] = _beats(arms[name], scorer)
    overall = "VOID"
    winner = "NONE"
    claims_new_win = False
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
        claims_new_win = _claims_new_win(arms)
    if voids:
        overall = "VOID"
        winner = "NONE"
        claims_new_win = False
    scorer = arms.get("law_scorer", {})
    return {
        "overall": overall,
        "winner": winner,
        "claims_new_win": claims_new_win,
        "beats_rebuild_fit": claims_new_win,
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
    beaters = [name for name in survivors if arms[name].get("beats_rebuild_fit")]
    order = {name: index for index, name in enumerate(GATES["winner_order"])}
    pool = beaters if beaters else survivors
    best = max(pool, key=lambda name: (arms[name]["pooled"]["k"], -order.get(name, 99)))
    if not beaters and best != "law_scorer" and "law_scorer" in survivors:
        return "law_scorer"
    if best != "law_scorer" and arms[best].get("same_picks_as_scorer") and "law_scorer" in survivors:
        return "law_scorer"
    return best


def _claims_new_win(arms: dict[str, Any]) -> bool:
    return any(bool(arms[name].get("beats_rebuild_fit")) for name in GATES["attempt_arms"])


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
