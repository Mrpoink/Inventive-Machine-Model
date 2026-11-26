"""Pre-registered protocol and gates for the mechanism-claim fixes (IMM-54 review, Section 8).

Committed on its own, before any evaluation seed ran through the fixed code.
Seeds 0 and 1 are the seeds the original claims were published on (the review
already looked at them). Seeds 2 and 3 are blind. Seed 100 is for debugging
only and is never reported.

Every gate is judged on the pooled seeds 0-3 and again on the blind seeds 2-3
alone, and passes only if both pass. Reproduction gates (scope "published")
compare seeds 0-1 against the published JSON and are judged once.

kind
  protocol  the test is valid: published numbers reproduce, nothing leaks, the
            nonlinear law is nonlinear. A failure voids the experiment.
  fix       the fix is really in place: the scorer reads mu, P is live, the
            stable arm is a Householder write. A failure voids the experiment.
  claim     an original mechanism claim restated under the fixed protocol.
            All gates of a claim_id pass -> SURVIVES, any fails -> FALSIFIED.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

SEEDS = {"published": (0, 1), "blind": (2, 3), "dev": (100,)}
POOLED = SEEDS["published"] + SEEDS["blind"]

PROTOCOL = {
    "half_icl": {
        "world": (
            "build_open_english_tokenizer(words_alpha, 20000 words, 256 cabinets, 16 slots, d=64, seed); "
            "ortho_maps(8, 64, seed+7) with W = 0.75Q + 0.25I; walks 0,2,4,6 train, 1,3,5,7 held; "
            "make_dataset(n=12500, seed+2); split permutation seed+3 into 10000 train / 2500 test rows"
        ),
        "suite_label": "synthetic-lattice walks keyed by English words (formerly 'public / open-English walks')",
        "k_demos": 32,
        "published_episodes": {"n_per_seed": 64, "rng": "seed+50", "same_address_demos": "allowed, as published"},
        "honest_held_episodes": {
            "n_per_seed": 256,
            "rng": "seed+70",
            "rows": "all rows of held walks (no learned arm trains on any held row)",
            "exclude_demos_sharing_query_address": "x-address and y-address",
        },
        "noise_demo_episodes": {"n_per_seed": 256, "rng": "seed+71", "demo_y": "N(0,1) noise"},
        "wrong_walk_episodes": {"n_per_seed": 256, "rng": "seed+72", "demos": "another held walk"},
        "validation_episodes": {
            "n_per_seed": 256,
            "rng": "seed+80",
            "maps": "fresh W = 0.75Q + 0.25I per episode",
            "rows": "train-split rows of one train walk per episode",
            "exclude_demos_sharing_query_address": "x-address",
            "use": "the only data used to pick a 'best' arm; held episodes are never used for selection",
            "amended_after_dev_seed_100": (
                "first draft pooled rows of all four train walks; a walk owns 32 cabinets (cabinet mod 8), so pooled "
                "episodes span more dimensions than any held episode (GD-1024: 0.32 pooled vs 0.72 held on seed 100). "
                "Fixed before any evaluation seed ran; no gate changed."
            ),
        },
        "headline_metrics": ["acc_cos80", "addr_acc"],
        "families": {
            "textbook": "closed-form or classical online regression (ridge, Procrustes, NLMS, RLS, kNN copy)",
            "transformer": "a meta-trained Transformer peer",
            "imm": "uses a component introduced by IMM (lattice snap, law bank, invent/bind, mu birth) at inference",
        },
        "beat_claim_requires": "winner family 'imm' and margin >= 0.05 acc_cos80 over the best TF peer with McNemar p < 0.05",
    },
    "tf_icl": {
        "primary_peer": "lsa3_fresh",
        "token_format_lsa_and_deep": "context tokens [x_i; y_i], query [x_q; 0], prediction = y-half of the query token",
        "token_format_composetf": "IMM-49 interleaved x_1, y_1, ..., x_K, y_K, x_q",
        "peers": {
            "lsa3_fresh": {
                "arch": "3 linear self-attention layers, full W_KQ and W_PV in R^{128x128} per layer, residual",
                "params": 98304,
                "tasks": "fresh W = 0.75Q + 0.25I per episode, x rows from train-split rows of train walks",
                "steps": 20000,
            },
            "lsa3_fixed4": {"arch": "as lsa3_fresh", "params": 98304, "tasks": "the 4 train-walk maps", "steps": 20000},
            "composetf_fresh": {"arch": "IMM-49 ComposeTF (d=64, 2 layers, 4 heads, ff=192)", "params": 95936, "tasks": "fresh maps", "steps": 12000},
            "softmax_deep_fresh": {
                "arch": "ComposeTF(d=128, 4 layers, 4 heads, ff=512) on [x;y] tokens",
                "params": 830336,
                "tasks": "fresh maps",
                "steps": 4000,
                "note": "8.7x the params of ComposeTF and budget-limited on CPU; not param-matched",
            },
            "composetf_published": {"recipe": "IMM-49: train_tf_supervised 10 epochs, then train_tf_icl 8 steps on the 4 train maps"},
        },
        "optim": {"opt": "AdamW", "lr": 1e-3, "sched": "cosine", "clip": 1.0, "batch": 64, "loss": "1 - cos", "lsa_init_std": 0.02},
        "rng": {"torch": "seed+21", "batches": "seed+9"},
        "references": {"gd_steps": [1, 8, 64, 1024], "eta": "1/(1.05 lambda_max) of train-walk demo covariances (rng seed+31)"},
        "best_fair_tf": "the TF peer (not composetf_published) with the best validation acc_cos80",
    },
    "fused": {
        "rule": (
            "normalized RLS, one function for every task: k <- k/|k|; Pk = P k; g = Pk/(k^T P k); "
            "S <- S + beta (v - S k) g^T; P <- P - Pk Pk^T/(1 + k^T P k); P0 = I/lambda, lambda = 1e-2"
        ),
        "beta": "1 for ordinary writes (exact overwrite along k), 0.85 for beta01 overwrites as published, 2 for sign flips (exact flip along k)",
        "p_frozen_ablation": "P held at I/lambda: g = k, i.e. DeltaNet S <- S(I - beta k k^T) + beta v k^T",
        "coding": {"n_seq_per_seed": 24, "rng": "seed+77", "max_len": 40, "keys": "dynamic_depth", "regimes": ["beta01", "beta02"]},
        "polarity_decode_strict": "sign of y[POL_IDX], abstain (counted wrong) when |y[POL_IDX]| < 1e-3",
        "half_icl": "honest held episodes of half_icl; values y, keys x as published",
        "flip_beta_sweep": [1.25, 1.5, 1.75, 2.0],
        "p_live_comparison": (
            "NRLS minus P-frozen in the beta02 regime, per sequence, on nest / state / bracket / polarity_strict; "
            "min and max of the four mean deltas; paired t-test on the metric with the largest delta, "
            "Bonferroni over 4 metrics (p < 0.0125)"
        ),
    },
    "spectral": {
        "world": "OrthoNormLattice(32, 16, 64, seed), make_parent(32)",
        "stable_arm": "explicit Householder write S <- S(I - beta k k^T) + beta v k^T, unit keys and unit queries, beta = 1",
        "inbound_betas": [0.5, 1.0, 1.5, 2.0],
        "n_demos": 128,
        "n_queries": 128,
        "T": 4,
        "conditions": {
            "A": "hypernym_move (linear), 128 random demos bound once (rng seed+111)",
            "B": "parity gait (c even: s+1, c odd: s+2; experiment_slot_spine 'parity'), same demo sampling (rng seed+112)",
            "C": "hypernym_move, demos re-drawn per query from cabinets outside the query's 5-cabinet chain (rng seed+113)",
            "D": "parity gait, chain cabinets withheld (rng seed+114)",
        },
        "published_continuity": "review S_spectral replication: 48 queries, rng seed+11",
        "arms": ["householder beta in inbound_betas", "beta3_unit", "nonunit_beta1", "sm_rls_adaptive (published 'stable')", "batch_ridge", "nrls_beta1"],
        "margins": "t4 path cos of householder beta=1 minus that of beta3_unit / nonunit_beta1 (the published judge)",
    },
    "ces": {
        "world": "OrthoNormLattice(32, 16, 64, seed), LAWS = plus1, plus3, mirror, synonym_stay, hypernym_move",
        "train_cabinets": "0..23",
        "train_slots": "0..13",
        "readout": "parameter-free nearest-mu / nearest-sigma decode (lat.encode) for every arm",
        "arms": {
            "ces_candidate": "published recipe: ES beta=1, M=8, basin noise tau=0.25 d_min, free BPTT T=4, 40 epochs on 2048 sequences",
            "point_mse_lawid_free": "same EnergyScoreHead trunk, law-id input, MSE one-step on make_law_batch(300/law), 20 epochs, free rollout",
            "point_mse_lawid_snap": "same model, snap to lattice between steps",
            "ces_no_noise": "candidate with tau = 0",
            "ces_mse_bptt": "candidate with MSE on loc instead of the energy score",
            "ces_one_step": "candidate trained with T = 1",
        },
        "best_point_baseline": "point arm with the best t4 on validation starts (train cabinets x train slots, rng seed+302)",
        "metrics": "t1 / t4 = exact address after 1 / 4 free steps; McNemar over identical (start, law) items",
        "eval_sets": {
            "id": "384 starts from train cabinets x train slots (rng seed+300), every law",
            "ood_slot": "all 24 train cabinets x held slots 14, 15, every law",
            "ood_cab": "all 8 held cabinets 24..31 x 16 slots, every law",
        },
    },
    "gorilla": {
        "world": "experiment_slot_rotation.build_world(seed): 24 train, 8 held, 8 spawn cabinets; D_MU 56, D_SLOT 8; ring radius 0.35",
        "train": "train cabinets x TRAIN_SLOTS 0..11 x 16 reps, NOISE 0.01, target plus1",
        "held_eval": "held cabinets x all 16 slots, plus1, NOISE 0.01",
        "scorer": "full address: c_pred = nearest mu over all 40 cabinets from the predicted state's mu block; s_pred = nearest on c_pred's ring",
        "regressors": {
            "slotreg_sigma_only": "published SlotReg 8->64->8 on the sigma block; its cabinet is read from the input mu block",
            "fullx_mlp": "64 -> 256 -> 64 GELU MLP on the full x, MSE to the full next state",
            "fullx_residual": "x + MLP(x), same MLP, last layer zero-initialised (primary)",
        },
        "budget": {"epochs": 15, "lr": 1e-3, "batch": 256, "diagnostic_epochs": 60},
        "mu_overrides": ["zeroed", "random N(0,1)", "copied from train cabinet 0"],
        "max_mu_override_full_address": "max over the three regressors and the three overrides",
        "novel_sigma": "per held cabinet, random orthogonal rotation of the 8-dim slot block (rng seed+500); same law, unseen directions",
        "anneal": (
            "pretrain 15 epochs, then 15 full-batch joint steps over (regressor, sigma_p, prior_mu) with inputs built from "
            "sigma_p and mu + prior_mu inside the loop; loss = MSE + 5 mean((sigma_p - sigma0)^2) + 0.1 mean(prior_mu^2)"
        ),
    },
}


@dataclass(frozen=True)
class Gate:
    gid: str
    experiment: str
    kind: str
    claim_id: str
    claim: str
    metric: str
    op: str
    thr: float
    scope: str = "pooled+blind"


_G = Gate
GATES: tuple[Gate, ...] = (
    # half_icl -----------------------------------------------------------------
    _G("HI-P1", "half_icl", "protocol", "", "IMM-51 half_icl rows reproduce", "repro_max_abs_diff", "<=", 1e-6, "published"),
    _G("HI-P2", "half_icl", "protocol", "", "no honest demo shares the query's address", "honest_same_address_demos", "==", 0),
    _G("HI-P3", "half_icl", "protocol", "", "selection and training never touch held rows", "held_rows_used_for_selection", "==", 0),
    _G("HI-F1", "half_icl", "fix", "", "no textbook arm is labelled IMM", "n_textbook_arms_labeled_imm", "==", 0),
    _G("HI-F2", "half_icl", "fix", "", "closed forms use the demos (noise demos)", "max_closed_form_acc80_noise_demos", "<=", 0.05),
    _G("HI-F3", "half_icl", "fix", "", "closed forms use the demos (wrong walk)", "max_closed_form_acc80_wrong_walk", "<=", 0.05),
    _G("HI-C1", "half_icl", "claim", "HALF-ICL-IMM-BEAT", "IMM beats the fair Transformer on half_icl", "imm_margin_acc80_over_best_tf", ">=", 0.05),
    _G("HI-C2", "half_icl", "claim", "HALF-ICL-IMM-BEAT", "IMM beats the fair Transformer on half_icl", "imm_vs_best_tf_mcnemar_p", "<", 0.05),
    # TF fairness -----------------------------------------------------------------
    _G("TF-P1", "tf_icl", "protocol", "", "TF peers never train on held rows or held maps", "tf_held_rows_in_training", "==", 0),
    _G("TF-P2", "tf_icl", "protocol", "", "primary peer is param-matched to ComposeTF", "tf_primary_param_ratio_abs_dev", "<=", 0.05),
    _G("TF-P3", "tf_icl", "protocol", "", "IMM-49 ComposeTF recipe reproduces acc@0.8 = 0", "repro_composetf_published_acc80", "==", 0.0, "published"),
    _G("TF-F1", "tf_icl", "fix", "", "primary peer is at least one step of in-context GD", "tf_primary_minus_gd_t1_acc80", ">=", 0.0),
    _G("TF-F2", "tf_icl", "fix", "", "primary peer uses the demos", "tf_primary_acc80_noise_demos", "<=", 0.05),
    _G("TF-C1", "tf_icl", "claim", "TF-SCORES-ZERO", "a fair Transformer scores ~0 on half_icl (IMM-49 TF 0.0)", "best_fair_tf_acc80", "<=", 0.05),
    # fused layer -----------------------------------------------------------------
    _G("FU-P1", "fused", "protocol", "", "published fused coding reproduces (nest/state/bracket)", "repro_coding_max_abs_diff", "<=", 1e-12, "published"),
    _G("FU-P2", "fused", "protocol", "", "published fused half_icl reproduces", "repro_half_icl_max_abs_diff", "<=", 1e-6, "published"),
    _G("FU-P3", "fused", "protocol", "", "the P-frozen ablation is exactly DeltaNet", "p_frozen_vs_delta_max_abs_state_diff", "<=", 1e-9),
    _G("FU-F1", "fused", "fix", "", "one update rule: no branch in the step", "nrls_step_branch_nodes", "==", 0),
    _G("FU-F2", "fused", "fix", "", "the same step function serves both tasks", "same_step_fn_both_tasks", "==", 1),
    _G("FU-F3", "fused", "fix", "", "NaN-poisoned P changes coding", "nan_p_leaves_coding_unchanged", "==", 0),
    _G("FU-F4", "fused", "fix", "", "NaN-poisoned P changes half_icl", "nan_p_leaves_half_icl_unchanged", "==", 0),
    _G("FU-F5", "fused", "fix", "", "an erase is not scored as a sign read", "polarity_strict_beta01", "<=", 0.10),
    _G("FU-C1", "fused", "claim", "FUSED-PEERS-RIDGE", "the fused layer peers ridge on half_icl", "abs_nrls_minus_ridge_acc80", "<=", 0.03),
    _G("FU-C2", "fused", "claim", "FUSED-CODING", "the same layer clears the coding gates", "nest_beta01", ">=", 0.85),
    _G("FU-C3", "fused", "claim", "FUSED-CODING", "the same layer clears the coding gates", "state_beta01", ">=", 0.80),
    _G("FU-C4", "fused", "claim", "FUSED-CODING", "the same layer clears the coding gates", "polarity_strict_beta02", ">=", 0.90),
    _G("FU-C5", "fused", "claim", "FUSED-P-SERVES-CODING", "P changes and helps the coding writes", "p_live_min_metric_delta", ">=", -0.02),
    _G("FU-C6", "fused", "claim", "FUSED-P-SERVES-CODING", "P changes and helps the coding writes", "p_live_max_metric_delta", ">=", 0.02),
    _G("FU-C7", "fused", "claim", "FUSED-P-SERVES-CODING", "P changes and helps the coding writes", "p_live_max_metric_paired_p", "<", 0.0125),
    # spectral Householder path ---------------------------------------------------
    _G("SP-P1", "spectral", "protocol", "", "review S_spectral replication reproduces", "repro_review_spectral_max_abs_diff", "<=", 1e-9, "published"),
    _G("SP-P2", "spectral", "protocol", "", "parity gait is not linear on the lattice", "parity_gait_ls_rel_residual", ">=", 0.05),
    _G("SP-P3", "spectral", "protocol", "", "hypernym_move is linear on the lattice", "hypernym_ls_rel_residual", "<=", 1e-6),
    _G("SP-P4", "spectral", "protocol", "", "withheld demos never touch the chain", "withheld_demo_chain_overlap", "==", 0),
    _G("SP-F1", "spectral", "fix", "", "stable arm keys are unit norm", "stable_arm_max_key_norm_dev", "<=", 1e-9),
    _G("SP-F2", "spectral", "fix", "", "stable arm write op-norm <= 1", "stable_arm_max_write_opnorm", "<=", 1.0 + 1e-6),
    _G("SP-F3", "spectral", "fix", "", "stable arm makes only Householder writes", "stable_arm_non_householder_writes", "==", 0),
    _G("SP-F4", "spectral", "fix", "", "beta=3 writes exceed the bound", "beta3_min_write_opnorm", ">=", 1.5),
    _G("SP-C1", "spectral", "claim", "SPECTRAL-HOUSEHOLDER-STABLE", "unit-key Householder rollouts are stable (published judge)", "A_hh1_t4_path_cos", ">=", 0.85),
    _G("SP-C2", "spectral", "claim", "SPECTRAL-HOUSEHOLDER-STABLE", "unit-key Householder rollouts are stable (published judge)", "A_hh1_t4_addr", ">=", 0.75),
    _G("SP-C3", "spectral", "claim", "SPECTRAL-HOUSEHOLDER-STABLE", "unit-key Householder rollouts are stable (published judge)", "A_hh1_margin_vs_beta3", ">=", 0.15),
    _G("SP-C4", "spectral", "claim", "SPECTRAL-HOUSEHOLDER-STABLE", "unit-key Householder rollouts are stable (published judge)", "A_hh1_margin_vs_nonunit", ">=", 0.15),
    _G("SP-C5", "spectral", "claim", "SPECTRAL-BOUND-SUFFICIENT", "the spectral bound is what stabilises rollouts", "A_min_inbound_t4_addr", ">=", 0.75),
    _G("SP-C6", "spectral", "claim", "SPECTRAL-BOUND-SUFFICIENT", "the spectral bound is what stabilises rollouts", "A_min_inbound_t4_path_cos", ">=", 0.85),
    _G("SP-C7", "spectral", "claim", "SPECTRAL-NONLINEAR-LAW", "stable on an unseen nonlinear law", "B_hh1_t4_addr", ">=", 0.75),
    _G("SP-C8", "spectral", "claim", "SPECTRAL-NONLINEAR-LAW", "stable on an unseen nonlinear law", "B_hh1_t4_path_cos", ">=", 0.85),
    _G("SP-C9", "spectral", "claim", "SPECTRAL-UNCOVERED", "stable when demos never touch the chain", "C_hh1_t4_addr", ">=", 0.75),
    _G("SP-C10", "spectral", "claim", "SPECTRAL-UNCOVERED", "stable when demos never touch the chain", "C_hh1_t4_path_cos", ">=", 0.85),
    # CES law-id fairness ---------------------------------------------------------
    _G("CE-P1", "ces", "protocol", "", "every learned arm gets the law-id", "learned_arms_without_lawid", "==", 0),
    _G("CE-P2", "ces", "protocol", "", "OOD starts are disjoint from training starts", "ood_start_overlap_with_train", "==", 0),
    _G("CE-P3", "ces", "protocol", "", "review law-id point-MLP forensic reproduces", "repro_review_lawid_point_max_abs_diff", "<=", 1e-9, "published"),
    _G("CE-F1", "ces", "fix", "", "every learned arm reads its law-id", "max_wrong_lawid_t1_addr", "<=", 0.35),
    _G("CE-C1", "ces", "claim", "CES-RECIPE-ATTRIBUTION", "ES + noise + BPTT beats a law-id point MLP", "candidate_minus_best_point_t4_id", ">=", 0.05),
    _G("CE-C2", "ces", "claim", "CES-RECIPE-ATTRIBUTION", "ES + noise + BPTT beats a law-id point MLP", "candidate_vs_best_point_mcnemar_p_id", "<", 0.05),
    _G("CE-C3", "ces", "claim", "CES-REPLACES-HARD-LAW", "free emit stands in for hard law + rebuild off-distribution", "candidate_t4_ood_cab", ">=", 0.75),
    _G("CE-C4", "ces", "claim", "CES-REPLACES-HARD-LAW", "free emit stands in for hard law + rebuild off-distribution", "candidate_t4_ood_slot", ">=", 0.75),
    # gorilla ---------------------------------------------------------------------
    _G("GO-P1", "gorilla", "protocol", "", "review gold-mu scorer forensics reproduce", "repro_review_gorilla_max_abs_diff", "<=", 1e-9, "published"),
    _G("GO-F1", "gorilla", "fix", "", "the scorer depends on mu (overrides kill it)", "max_mu_override_full_address", "<=", 0.10),
    _G("GO-F2", "gorilla", "fix", "", "sigma_p gets a task gradient", "anneal_min_task_grad_sigma", ">=", 1e-8),
    _G("GO-F3", "gorilla", "fix", "", "prior_mu gets a task gradient", "anneal_min_task_grad_prior_mu", ">=", 1e-8),
    _G("GO-F4", "gorilla", "fix", "", "the annealed sigma actually moves", "anneal_max_sigma_move", ">=", 1e-3),
    _G("GO-C1", "gorilla", "claim", "GORILLA-TRANSFER", "shared sigma transfers plus1 to held cabinets", "fullx_residual_held_full_address", ">=", 0.95),
    _G("GO-C2", "gorilla", "claim", "GORILLA-ANNEAL", "annealing sigma keeps the held-cabinet transfer", "anneal_fullx_residual_held_full_address", ">=", 0.95),
)


# Re-inject each original defect; the named gates must then FAIL (verify.py).
MUTATIONS: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "half_icl": (
        ("IMM-49 labelling: ridge reported as best_imm", ("HI-F1",)),
        ("IMM-49 episodes: demos may share the query's address", ("HI-P2",)),
    ),
    "tf_icl": (("IMM-49 recipe (8 ICL steps on 4 maps) as the primary peer", ("TF-F1",)),),
    "fused": (
        ("IMM-51 step: if beta is None RLS else DeltaNet with P carried along", ("FU-F1", "FU-F3")),
        ("IMM-51 polarity decode: y >= 0 reads as +1", ("FU-F5",)),
    ),
    "spectral": (("IMM-51 'stable' arm: adaptive SM-RLS (beta=None)", ("SP-F3",)),),
    "ces": (("IMM-44 baseline: point middle trained without the law-id", ("CE-P1",)),),
    "gorilla": (
        ("IMM-41/44 scorer: gold cabinet id inserted into the scored address", ("GO-F1",)),
        ("IMM-44/anneal arm 4: sigma_p outside the task graph", ("GO-F2", "GO-F4")),
    ),
}


def _check(op: str, val, thr: float) -> bool:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return False
    v = float(val)
    if op == ">=":
        return v >= thr
    if op == "<=":
        return v <= thr
    if op == "<":
        return v < thr
    if op == ">":
        return v > thr
    if op == "==":
        return abs(v - thr) <= 1e-12
    raise ValueError(op)


def gates_for(experiment: str) -> list[Gate]:
    return [g for g in GATES if g.experiment == experiment]


def judge(experiment: str, metrics: dict[str, dict]) -> dict:
    """metrics: {"pooled": {...}, "blind": {...}, "published": {...}} keyed by gate metric names."""
    rows = []
    for g in gates_for(experiment):
        scopes = ("published",) if g.scope == "published" else ("pooled", "blind")
        vals = {s: metrics.get(s, {}).get(g.metric) for s in scopes}
        ok = {s: _check(g.op, v, g.thr) for s, v in vals.items()}
        rows.append({**asdict(g), "values": vals, "pass_by_scope": ok, "pass": all(ok.values())})
    void = [r["gid"] for r in rows if r["kind"] in ("protocol", "fix") and not r["pass"]]
    claims = {}
    for r in rows:
        if r["kind"] != "claim":
            continue
        c = claims.setdefault(r["claim_id"], {"claim": r["claim"], "gates": [], "all_pass": True})
        c["gates"].append(r["gid"])
        c["all_pass"] = c["all_pass"] and r["pass"]
    for c in claims.values():
        c["verdict"] = "VOID" if void else ("SURVIVES" if c["all_pass"] else "FALSIFIED")
    return {"experiment": experiment, "void_because": void, "gates": rows, "claims": claims}
