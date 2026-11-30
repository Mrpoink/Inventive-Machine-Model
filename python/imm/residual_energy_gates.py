"""Pre-registered gates for the residual and energy bakeoff.

The hash covers this blob only. Scoring refuses to run until the
pre-register file contains the same hash. The attempts are unrolled
architectures. A frozen residual and the rebuild-fit scorer are controls.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import numpy as np

from imm.geometry_world import plugin_mi

LAW_NAMES: tuple[str, ...] = ("plus1", "plus3", "mirror", "stay", "hypernym")

FEATURES: tuple[str, ...] = (
    "unrolled_residual_steps_3",
    "residual_update_is_code_correlation",
    "shared_refinement_then_fixed_law_permutation",
    "energy_anchored_descent_steps_3",
    "anchor_lambda_1",
    "exact_gradient_includes_factor_2",
    "descent_update_clip_5",
    "positive_param_clip_8",
    "alpha_clip_4",
    "logits_are_negative_scale_times_energy",
    "scale_and_beta_and_eta_are_exp",
    "init_raw_zero",
    "fit_salt_does_not_enter_attempt",
    "adam_lr_0_05",
    "epochs_300",
    "l2_1e-4",
    "test_softmax_temperature_1",
    "distill_is_unweighted_hard_ce_plus_soft_s",
    "teacher_is_two_frame_rebuild_fit",
    "ceiling_is_three_frame_rebuild_fit",
    "learned_forward_does_not_call_decode",
    "attempts_are_not_a_concat_mlp",
    "five_scalar_parameters",
    "frozen_mu_sigma",
    "plain_ce_is_the_published_sidecar",
    "no_step_is_the_published_ablation",
    "frozen_residual_is_not_eligible",
    "same_picks_are_not_a_new_win",
    "gap_close_tolerance_0_01",
    "no_train_input_noise",
    "query_has_no_mode_bit",
    "query_has_no_law_id",
    "energy_central_difference_eps_1e-4",
    "softmax_tie_break_lowest_index",
)

GATES: dict[str, Any] = {
    "claim": (
        "Can an unrolled residual head, an anchored energy head, or soft-s "
        "distillation into the unrolled head read k from a clean unlabeled step "
        "closer to rebuild-fit s than a plain CE MLP does? The query has no mode "
        "bit and no law id. μ and σ stay frozen. The learned heads are five "
        "scalars on a fixed unroll. They are not a wider MLP and they are not a "
        "re-wrap of the scorer. Matching s is not a new win over s. A single "
        "frame is not a claimed win."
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
    "unroll_lr": 0.05,
    "unroll_steps": 3,
    "energy_steps": 3,
    "n_params": 5,
    "anchor_lambda": 1.0,
    "positive_clip": 8.0,
    "alpha_clip": 4.0,
    "descent_update_clip": 5.0,
    "fd_eps": 1e-4,
    "gap_close_tolerance": 0.01,
    "l2": 0.0001,
    "init_scale": 0.02,
    "init_salt": 41,
    "attempt_init": "raw_zero",
    "adam_beta1": 0.9,
    "adam_beta2": 0.999,
    "adam_eps": 1e-8,
    "softmax_temperature": 1.0,
    "train_input_noise": False,
    "slot_scale": 0.35,
    "noise_trap_std": 1.0,
    "attack_salt": 11,
    "noise_rng_salt": 1011,
    "demo_salt": 23,
    "noise_streams": {"orbit": 0, "point": 3, "demo": 4, "step": 5},
    "fit_salt": {
        "plain_ce": 1,
        "no_step_ce": 3,
        "unrolled_residual": 51,
        "energy_hopfield": 52,
        "unrolled_distill": 53,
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
    "margin_floors": {"explained_step": 0.50, "ce_softmax_prob": 0.50},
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
    "train": "head_only",
    "k_sampling": "uniform_independent_of_address",
    "query_only_claimed": False,
    "query_carries_k": False,
    "same_picks_rule": "same_prediction_hash_is_not_a_new_win",
    "new_win_rule": "strict_k_and_nontie_on_pooled_blind_fresh_and_different_picks",
    "beats_plain_ce_rule": "survive_and_plain_survives_and_strict_k_on_pooled_blind_fresh_and_different_picks",
    "gap_closed_rule": "survive_and_beat_plain_ce_and_same_picks_or_within_tolerance_on_pooled_blind_fresh",
    "prior_ce_pooled_correct": 2432,
    "no_step_pooled_correct": 802,
    "prior_ce_pooled_n": 4096,
    "baseline_k_correct": 4003,
    "baseline_n": 4096,
    "baseline_collision_n": 186,
    "baseline_fresh_k_correct": 994,
    "baseline_fresh_n": 1024,
    "winner_order": [
        "law_scorer",
        "unrolled_residual",
        "energy_hopfield",
        "unrolled_distill",
        "plain_ce",
        "no_step_ce",
    ],
    "eligible": [
        "unrolled_residual",
        "energy_hopfield",
        "unrolled_distill",
        "plain_ce",
        "no_step_ce",
        "law_scorer",
    ],
    "attempt_arms": ["unrolled_residual", "energy_hopfield", "unrolled_distill"],
    "point_arms": ["no_step_ce"],
    "diagnostic_arms": ["frozen_residual"],
}


def _arm(
    *,
    eligible: bool,
    role: str,
    observation: str,
    pick: str,
    native_score: str,
    frames: int,
    contains_k: bool,
    query_only: bool,
) -> dict[str, object]:
    return {
        "contains_k": contains_k,
        "eligible": eligible,
        "frames": frames,
        "native_score": native_score,
        "observation": observation,
        "pick": pick,
        "query_only": query_only,
        "role": role,
    }


ARM_SPEC: dict[str, dict[str, object]] = {
    "unrolled_residual": _arm(
        eligible=True,
        role="attempt",
        observation="unlabeled_step",
        pick="softmax_argmax",
        native_score="ce_softmax_prob",
        frames=2,
        contains_k=False,
        query_only=False,
    ),
    "energy_hopfield": _arm(
        eligible=True,
        role="attempt",
        observation="unlabeled_step",
        pick="softmax_argmax",
        native_score="ce_softmax_prob",
        frames=2,
        contains_k=False,
        query_only=False,
    ),
    "unrolled_distill": _arm(
        eligible=True,
        role="attempt",
        observation="unlabeled_step",
        pick="softmax_argmax",
        native_score="ce_softmax_prob",
        frames=2,
        contains_k=False,
        query_only=False,
    ),
    "plain_ce": _arm(
        eligible=True,
        role="baseline",
        observation="unlabeled_concat",
        pick="softmax_argmax",
        native_score="ce_softmax_prob",
        frames=2,
        contains_k=False,
        query_only=False,
    ),
    "no_step_ce": _arm(
        eligible=True,
        role="ablation",
        observation="unlabeled_point",
        pick="softmax_argmax",
        native_score="ce_softmax_prob",
        frames=1,
        contains_k=False,
        query_only=False,
    ),
    "law_scorer": _arm(
        eligible=True,
        role="ceiling",
        observation="unlabeled_orbit",
        pick="score_argmax",
        native_score="explained_step",
        frames=3,
        contains_k=False,
        query_only=False,
    ),
    "frozen_residual": _arm(
        eligible=False,
        role="diagnostic",
        observation="unlabeled_step",
        pick="score_argmax",
        native_score="squared_distance",
        frames=2,
        contains_k=False,
        query_only=False,
    ),
    "constant_prior": _arm(
        eligible=False,
        role="chance_control",
        observation="none",
        pick="constant_0",
        native_score="none",
        frames=0,
        contains_k=False,
        query_only=False,
    ),
    "mode_bits": _arm(
        eligible=False,
        role="banned_control",
        observation="x+mode",
        pick="score_argmax",
        native_score="none",
        frames=0,
        contains_k=True,
        query_only=False,
    ),
    "oracle_rebuild": _arm(
        eligible=False,
        role="banned_control",
        observation="oracle_k",
        pick="oracle",
        native_score="none",
        frames=0,
        contains_k=True,
        query_only=False,
    ),
    "one_demo": _arm(
        eligible=False,
        role="control",
        observation="fresh_address_pair",
        pick="score_argmax",
        native_score="explained_step",
        frames=2,
        contains_k=False,
        query_only=False,
    ),
}


def gate_blob() -> dict[str, object]:
    return {
        "arms": ARM_SPEC,
        "features": list(FEATURES),
        "gates": GATES,
        "laws": list(LAW_NAMES),
    }


def gate_hash() -> str:
    raw = json.dumps(gate_blob(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def read_preregister_hash(text: str) -> str | None:
    match = re.search(r"gate_hash: `([0-9a-f]{64})`", text)
    if match is None:
        return None
    return match.group(1)


def preregister_markdown() -> str:
    digest = gate_hash()
    return f"""# Residual and energy bakeoff — pre-registration

Written before seeds 0, 1, 2, 3 and fresh seed 7. Debug seed 100 is excluded.

gate_hash: `{digest}`

The hash is SHA-256 of the compact sorted JSON of the gate blob in code
(`gates`, `arms`, `features`, `laws`). It is not a hash of this markdown file.

## Claim

Can a learned head that unrolls a rebuild residual, or a learned head that
descends an anchored energy, recover the law index k from a clean unlabeled
step as well as rebuild-fit s does? Plain cross-entropy on the width-64
sidecar is the learned baseline. s is the ceiling. The query has no mode bit,
no law-name label, and no oracle k. μ and σ stay frozen. k is drawn uniformly
and independently of the address (c, s). Chance is 0.20 over five laws.

The attempts are not a wider MLP and not a new loss on the old MLP. Each
attempt has five scalar parameters, initialized at the zero vector, and a
fixed computation graph. The fit salts reserved for the attempts do not enter
the update. Training does not add noise to the frames.

A head that calls hard decode, or that returns the rebuild-fit scorer under
another name, is not an attempt. The frozen two-frame residual is scored so
the comparison is visible. It is not eligible. The same picks as s are not a
new win. A gain that exists only on the mirror/stay tie is not a new win.
Above-chance accuracy is not a pass.

On this sidecar the published counts, locked before this file, are plain CE
2432/4096 and the one-frame CE 802/4096. Rebuild-fit s is 4003/4096 with 186
mirror/stay collisions, and 994/1024 on fresh seed 7. A rerun that misses any
of those integers voids the campaign. The gate does not refit the recipe.

Shared slot isometries are plus1, plus3, and mirror. Stay is the identity.
Hypernym moves the cabinet. Mirror and stay agree on slots 0 and 8. A pass
may miss those ties. Within-isometry accuracy has to clear 0.60, and its
shuffle and noise have to fall to 0.40 or below.

## Architectures

The before frame is split into the cabinet block and the slot block. A soft
code is the softmax of minus beta times the squared distance to each frozen
atom. Beta is exp of a clipped scalar. The clip is 8, so beta stays in
[exp(-8), exp(8)].

`unrolled_residual`. Three iterations. Each iteration adds alpha times the
correlation of the reconstruction residual with the bank. Alpha is clipped to
[-4, 4]. The three alphas start at 0, so the first forward is one soft code
and no residual update. After the third iteration, each law is a fixed
permutation of that code: plus1 rolls the slot by 1, plus3 rolls by 3, mirror
sends slot s to -s, stay leaves the code, and hypernym rolls the cabinet by 1.
The energy is the squared distance from the rebuilt frame to the after frame.
The logit is minus scale times that energy. Scale is exp of a clipped scalar.
The loss is mean cross-entropy to k. The test score is the temperature-1
softmax. Probability floor 0.50.

`energy_hopfield`. The same soft code is the start for every law. Each law
then takes three gradient steps on its own energy. The energy is the squared
rebuild error of that law plus an anchor of coefficient 1 on the squared
distance from the code's reconstruction to the before frame. The gradient of
a squared Euclidean term includes the factor 2. Each coordinate of the update
is clipped to [-5, 5]. Step sizes are exp of clipped scalars and start at 1.
The reported energy, after the three steps, is the rebuild error without the
anchor. Logits, loss, test softmax, and the probability floor match the
unrolled head. The outer gradient is a central difference with step 1e-4.

`unrolled_distill`. The unrolled residual graph, with a different Adam state.
The loss is the unweighted sum of mean cross-entropy to k and mean
cross-entropy to soft-s. Soft-s is rebuild-fit on the clean two-frame training
pair, renormalized to sum to 1. There is no label smoothing. The test score
stays the temperature-1 softmax. The teacher is not a channel on the test query.

The ceiling `law_scorer` is s on the three-frame orbit. That is a different
readout from the two-frame teacher. Both stay frozen.

Plain CE is the published width-64 ReLU sidecar on concat(before, after):
full-batch Adam, learning rate 0.01, 300 epochs, L2 1e-4, init scale 0.02,
init salt 41, fit salt 1. The one-frame ablation uses fit salt 3. The attempts
use Adam at learning rate 0.05 for 300 epochs and L2 1e-4, from the zero
vector. There is no learned temperature at test and no feature standardization.

## What a pass is

An eligible arm SURVIVES only when pooled seeds 0–3, blind seeds 2–3, and
fresh seed 7 all clear k≥0.50, t1≥0.50, t4≥0.40, wrong-law t1≤0.25,
wrong-label k≤0.25, zero/shuffle/noise k≤0.35, within-isometry ≥0.60, and
within-isometry shuffle and noise ≤0.40.

The same three splits must clear the margin floor of the arm's native score.
The margin is the mean gap between the best score and the runner-up. Learned
heads and the CE sidecar use the temperature-1 probability, floor 0.50.
Rebuild-fit s uses its own score, floor 0.50. If the margin is below the
floor, the arm is FALSIFIED even when accuracy is above chance.

within-isometry above 0.45 while the shuffled features stay above 0.45 is VOID.
Winner is the surviving eligible arm with the highest pooled k, except that a
survivor which does not beat rebuild-fit does not outrank `law_scorer` when
the scorer also survives. An arm whose prediction hash equals `law_scorer` on
every scored seed, including fresh seed 7, cannot outrank it. Ties follow
`winner_order`, which lists the rebuild scorer first.

A new win over rebuild-fit requires all of the following. The arm's role is
`attempt`. It SURVIVES. Its picks differ from the scorer. Its k is strictly
higher than the scorer on pooled, blind, and fresh. On the rows where the
scorer's score is not tied, its accuracy is strictly higher than the scorer
on those same three splits.

An attempt beats plain CE when it SURVIVES, plain CE SURVIVES, its picks
differ from `plain_ce`, and its k is strictly higher on pooled, blind, and
fresh. Beating plain CE does not by itself beat s.

The gap is closed when an attempt SURVIVES, beats plain CE, and either its
picks match s on every scored seed or its k is at least the scorer's k minus
0.01 on pooled, blind, and fresh. Closing the gap is the architectural claim.
It is not a new win when the picks match s.

If every eligible arm survives, the campaign is PASS. If some survive and
some do not, the campaign is PARTIAL. If none survive, the winner is NONE and
the campaign is FAIL. The single-frame arm is eligible and is expected to
miss, so a step-specific result is PARTIAL. NONE is not a general model.
PARTIAL is not a query-only recovery. A head that matches s is not a new
mechanism beyond baking the residual into the architecture.

## Eligible

unrolled_residual, energy_hopfield, unrolled_distill, plain_ce, no_step_ce,
law_scorer.

## Not eligible

frozen_residual, constant_prior, mode_bits, oracle_rebuild, one_demo.
Mode bits and oracle k contain the law index. They cannot win. They are
scored so a leak is visible. The frozen residual is the hard two-frame
distance. It cannot win.

## Traps

Shuffle re-pairs an item's continuation with another item. The first frame
stays. The fitted head stays as it was. Trap noise adds N(0, 1) to every
test frame, then rescores. Zero replaces the frames with zeros, then
rescores. wrong-label is the fraction of picks equal to k+1 (mod 5).
wrong-law t1 rolls out the pick and compares it to the rollout of k+1.

## Protocol VOID if

- clean decode of x is not exact, or the μ/σ hashes change during a seed
- a sidecar input width is not the unlabeled geometry width
- an attempt does not read two frames, or it is marked as calling hard decode
- an attempt parameter count is not 5
- oracle t1 < 0.90, or oracle wrong-law t1 > 0.25
- mode-bit k < 0.95, shuffled mode k > 0.35, zeroed mode k > 0.35, or the mode channel kept under geometry noise < 0.95
- one-demo k < 0.80, or its zero/shuffle/noise k > 0.35
- constant-prior k > 0.35
- the no-step arm has test k > 0.35 on pooled, blind, or fresh
- plugin MI gap I(k; address) − I(k shuffled; address) on seeds 0–3 exceeds 0.10 bits
- law_scorer on seeds 0–3 is not 4003/4096 correct, or its mirror/stay collisions are not 186
- law_scorer on fresh seed 7 is not 994/1024 correct
- plain CE on seeds 0–3 is not 2432/4096, or the one-frame CE is not 802/4096
- train input noise is turned on, or an eligible observation names noise or a mode bit
- the unroll is not 3 steps, the energy descent is not 3 steps, the anchor is not 1, the attempt learning rate is not 0.05, or the clips are not 8, 4, and 5
- an eligible arm has within-isometry > 0.45 and shuffled within-isometry > 0.45
- a scored record uses seed 100
- an eligible spec contains k, is marked query-only, or carries a mode or oracle observation
- mode bits are marked eligible
- frozen residual is marked eligible
"""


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
        "k_correct": float(counts["k_correct"]),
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


def _same_pick(records: list[dict[str, Any]], arm: str, baseline: str) -> bool:
    return all(
        record["arms"][arm]["pred_sha256"] == record["arms"][baseline]["pred_sha256"]
        for record in records
    )


def _locked_recipe(voids: list[str]) -> None:
    if bool(GATES["train_input_noise"]):
        voids.append("train input noise is banned")
    if int(GATES["unroll_steps"]) != 3 or int(GATES["energy_steps"]) != 3:
        voids.append("unroll depth drifted")
    if int(GATES["n_params"]) != 5:
        voids.append("parameter count drifted")
    if float(GATES["anchor_lambda"]) != 1.0:
        voids.append("anchor coefficient drifted")
    if float(GATES["unroll_lr"]) != 0.05 or int(GATES["train_epochs"]) != 300:
        voids.append("attempt optimizer drifted")
    if float(GATES["positive_clip"]) != 8.0 or float(GATES["alpha_clip"]) != 4.0:
        voids.append("positive clip drifted")
    if float(GATES["descent_update_clip"]) != 5.0 or float(GATES["fd_eps"]) != 1e-4:
        voids.append("descent clip drifted")
    if float(GATES["gap_close_tolerance"]) != 0.01:
        voids.append("gap tolerance drifted")
    if float(GATES["mlp_lr"]) != 0.01 or int(GATES["mlp_hidden"]) != 64 or float(GATES["l2"]) != 0.0001:
        voids.append("sidecar recipe drifted")
    salts = GATES["fit_salt"]
    if not isinstance(salts, dict) or int(salts["plain_ce"]) != 1 or int(salts["no_step_ce"]) != 3:
        voids.append("published fit salt drifted")
    if str(GATES["attempt_init"]) != "raw_zero":
        voids.append("attempt init drifted")


def _protocol_voids(
    records: list[dict[str, Any]],
    pooled: list[dict[str, Any]],
    blind: list[dict[str, Any]],
    fresh: list[dict[str, Any]],
) -> list[str]:
    voids: list[str] = []
    width = int(GATES["d_mu"]) + int(GATES["d_slot"])
    if ARM_SPEC["mode_bits"]["eligible"] or not ARM_SPEC["mode_bits"]["contains_k"]:
        voids.append("mode bits are not a banned control")
    if ARM_SPEC["frozen_residual"]["eligible"]:
        voids.append("frozen residual is marked eligible")
    if ARM_SPEC["plain_ce"]["observation"] != "unlabeled_concat" or int(ARM_SPEC["plain_ce"]["frames"]) != 2:
        voids.append("plain CE control is not the unlabeled pair")
    if int(ARM_SPEC["no_step_ce"]["frames"]) != 1:
        voids.append("no-step ablation is not one frame")
    for name in GATES["attempt_arms"]:
        if int(ARM_SPEC[name]["frames"]) != 2:
            voids.append(f"{name} is not a two-frame step")
        if ARM_SPEC[name]["observation"] != "unlabeled_step":
            voids.append(f"{name} is not an unlabeled step")
    _locked_recipe(voids)
    for record in records:
        if int(record["decode_correct"]) != int(record["decode_n"]):
            voids.append(f"decode failed on seed {record['seed']}")
        if record["mu_hash"] != record["mu_hash_after"] or record["sigma_hash"] != record["sigma_hash_after"]:
            voids.append(f"frozen bank moved on seed {record['seed']}")
        if int(record["seed"]) == int(GATES["debug_seed_excluded"]):
            voids.append("debug seed present")
        if bool(record.get("head_calls_decode", True)):
            voids.append(f"learned head called decode on seed {record['seed']}")
        if int(record.get("attempt_n_params", 0)) != int(GATES["n_params"]):
            voids.append(f"attempt width drifted on seed {record['seed']}")
        feature_width = record.get("feature_width")
        if not isinstance(feature_width, dict):
            voids.append(f"feature width missing on seed {record['seed']}")
        elif (
            int(feature_width["delta"]) != width
            or int(feature_width["point"]) != width
            or int(feature_width["concat"]) != width * 2
        ):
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
    baseline = pool_counts(pooled, "law_scorer")
    if int(baseline["k_correct"]) != int(GATES["baseline_k_correct"]) or int(baseline["n"]) != int(GATES["baseline_n"]):
        voids.append("law_scorer baseline does not match the geometry-cue campaign")
    collisions = sum(int(record["arms"]["law_scorer"]["collision_n"]) for record in pooled)
    if collisions != int(GATES["baseline_collision_n"]):
        voids.append("mirror/stay collisions do not match the geometry-cue campaign")
    fresh_base = pool_counts(fresh, "law_scorer")
    if (
        int(fresh_base["k_correct"]) != int(GATES["baseline_fresh_k_correct"])
        or int(fresh_base["n"]) != int(GATES["baseline_fresh_n"])
    ):
        voids.append("fresh law_scorer baseline does not match the geometry-cue campaign")
    published = (
        ("plain_ce", "prior_ce_pooled_correct"),
        ("no_step_ce", "no_step_pooled_correct"),
    )
    for name, key in published:
        got = pool_counts(pooled, name)
        if int(got["k_correct"]) != int(GATES[key]) or int(got["n"]) != int(GATES["prior_ce_pooled_n"]):
            voids.append(f"{name} pooled count drifted from the published sidecar")
    for name in GATES["eligible"]:
        spec = ARM_SPEC[name]
        observation = str(spec["observation"])
        banned_obs = observation in {"x+mode", "oracle_k"} or "mode" in observation or "noise" in observation
        if spec["contains_k"] or spec["query_only"] or banned_obs:
            voids.append(f"{name} is marked as a banned observation")
        row = rates_from_counts(pool_counts(pooled, name))
        if row["within_iso"] > float(GATES["within_iso_fail_max"]) and row["within_iso_shuffle"] > float(
            GATES["within_iso_fail_max"]
        ):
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
    floors = GATES["margin_floors"]
    floor = float(floors[native]) if isinstance(floors, dict) and native in floors else None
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
        "beats_plain_ce": False,
        "gap_closed": False,
        "same_picks_as_scorer": False,
        "same_picks_as_plain_ce": False,
        "same_picks_as_frozen": False,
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


def _beats_plain(row: dict[str, Any], plain: dict[str, Any]) -> bool:
    if row["verdict"] != "SURVIVE" or row["role"] != "attempt":
        return False
    if row.get("same_picks_as_plain_ce"):
        return False
    if plain.get("verdict") != "SURVIVE":
        return False
    for split in ("pooled", "blind", "fresh"):
        if float(row[split]["k"]) <= float(plain[split]["k"]):
            return False
    return True


def _gap_closed(row: dict[str, Any], scorer: dict[str, Any]) -> bool:
    if row["verdict"] != "SURVIVE" or row["role"] != "attempt":
        return False
    if not row.get("beats_plain_ce"):
        return False
    if row.get("same_picks_as_scorer"):
        return True
    tol = float(GATES["gap_close_tolerance"])
    for split in ("pooled", "blind", "fresh"):
        if float(row[split]["k"]) < float(scorer[split]["k"]) - tol:
            return False
    return True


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
            arms[name]["same_picks_as_scorer"] = _same_pick(scored, name, "law_scorer")
            arms[name]["same_picks_as_plain_ce"] = _same_pick(scored, name, "plain_ce")
            arms[name]["same_picks_as_frozen"] = _same_pick(scored, name, "frozen_residual")
        scorer = arms["law_scorer"]
        plain = arms["plain_ce"]
        for name in GATES["attempt_arms"]:
            arms[name]["beats_rebuild_fit"] = _beats(arms[name], scorer)
            arms[name]["beats_plain_ce"] = _beats_plain(arms[name], plain)
            arms[name]["gap_closed"] = _gap_closed(arms[name], scorer)
    overall = "VOID"
    winner = "NONE"
    claims_new_win = False
    beats_plain = False
    gap_closed = False
    if not voids and arms:
        eligible = [str(name) for name in GATES["eligible"]]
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
        claims_new_win = any(bool(arms[name]["beats_rebuild_fit"]) for name in GATES["attempt_arms"])
        beats_plain = any(bool(arms[name]["beats_plain_ce"]) for name in GATES["attempt_arms"])
        gap_closed = any(bool(arms[name]["gap_closed"]) for name in GATES["attempt_arms"])
    if voids:
        overall = "VOID"
        winner = "NONE"
        claims_new_win = False
        beats_plain = False
        gap_closed = False
    if gap_closed:
        architecture = "CLOSED"
    elif beats_plain:
        architecture = "NARROWED"
    else:
        architecture = "OPEN"
    scorer_row = arms.get("law_scorer", {})
    return {
        "overall": overall,
        "winner": winner,
        "claims_new_win": claims_new_win,
        "beats_rebuild_fit": claims_new_win,
        "beats_plain_ce": beats_plain,
        "gap_closed": gap_closed,
        "architecture_claim": architecture,
        "voids": voids,
        "query_only_open_k": "FAIL",
        "is_general_model": False,
        "scorer_separates": scorer_row.get("verdict") == "SURVIVE" and not voids,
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
    shuffles = [
        plugin_mi(addr, rng.permutation(k), n_addr, int(GATES["n_laws"]))
        for _ in range(int(GATES["n_mi_shuffles"]))
    ]
    shuf_mean = float(np.mean(shuffles))
    return {"mi_bits": raw, "mi_shuffle_bits": shuf_mean, "mi_gap": raw - shuf_mean}
