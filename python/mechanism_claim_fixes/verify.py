#!/usr/bin/env python3
"""Adversarial re-verification of the mechanism-claim fixes.

1. Mutation tests: re-inject each original bug (gates.MUTATIONS) and require every
   gate that guards it to FAIL, after checking the same gate PASSES on the real
   results (a mutation test on a gate that already fails proves nothing).
2. Independent recomputations of the headline numbers through different code paths.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import torch
from scipy.linalg import svd as scipy_svd
from scipy.stats import binomtest, ttest_rel

import fused_nrls
import gorilla_full_x as go
import half_icl_honest as hi
from ces_lawid_fair import uses_law_id
from gates import MUTATIONS, POOLED, SEEDS, judge
from half_icl_world import build_world, held_episodes, per_item, published_episodes, same_address_demos
from paths import out_path

from experiment_controlled_emb_loop14_icl_closedform import predict_closedform
from experiment_fair_tf_benchmark import score
from experiment_open_english_walks_compare import EmbMiddle
from experiment_shared_rls_delta_layer import fused_sm_delta_step
from experiment_slot_rotation import D_MU, N_SLOTS, NOISE, TRAIN_SLOTS, build_world as go_world, compose
from experiment_slot_spine import address, step_target

SCOPES = {"pooled": POOLED, "blind": SEEDS["blind"]}


def load(name: str) -> dict:
    return json.loads(out_path(name).read_text())


def per_seed(payload: dict) -> dict[int, dict]:
    return {int(k): v for k, v in payload["per_seed"].items()}


def gate_results(experiment: str, by_scope: dict, gids: tuple[str, ...]) -> dict:
    j = judge(experiment, by_scope)
    return {r["gid"]: {"pass": r["pass"], "values": r["values"]} for r in j["gates"] if r["gid"] in gids}


def baseline(saved: dict, gids: tuple[str, ...]) -> dict:
    return {r["gid"]: r["pass"] for r in saved["judgement"]["gates"] if r["gid"] in gids}


def mutation_metrics(experiment: str, mutation: str, saved: dict) -> dict:
    if experiment == "half_icl" and "ridge" in mutation:
        runs = per_seed(saved)

        def relabel(r: dict) -> dict:
            r = copy.deepcopy(r)
            r["labels"]["ridge"] = "imm"
            return r

        return {s: hi.metrics([relabel(runs[k]) for k in seeds], None) for s, seeds in SCOPES.items()}
    if experiment == "half_icl":
        counts = {}
        for k in POOLED:
            w = build_world(k)
            counts[k] = same_address_demos(w, held_episodes(w, 70, exclude_same_address=False))
        return {s: {"honest_same_address_demos": sum(counts[k] for k in seeds)} for s, seeds in SCOPES.items()}
    if experiment == "tf_icl":
        runs = {k: load(f"tf_icl_peers_seed{k}.json") for k in POOLED}

        def cat(arm: str, seeds) -> np.ndarray:
            return np.concatenate([np.asarray(runs[k]["arms"][arm]["honest"]["ok80"], dtype=bool) for k in seeds])

        return {s: {"tf_primary_minus_gd_t1_acc80": float(cat("composetf_published", seeds).mean() - cat("gd_T1", seeds).mean())} for s, seeds in SCOPES.items()}
    if experiment == "fused" and "step" in mutation:
        runs = per_seed(saved)
        return {
            s: {
                "nrls_step_branch_nodes": fused_nrls.branch_nodes(fused_sm_delta_step),
                "nan_p_leaves_coding_unchanged": int(any(runs[k]["published_nan_p_leaves_coding_unchanged"] for k in seeds)),
            }
            for s, seeds in SCOPES.items()
        }
    if experiment == "fused":
        runs = per_seed(saved)
        return {s: {"polarity_strict_beta01": float(np.mean([x for k in seeds for x in runs[k]["coding"]["nrls_beta01"]["per_seq"]["polarity"]]))} for s, seeds in SCOPES.items()}
    if experiment == "spectral":
        runs = per_seed(saved)
        return {
            s: {
                "stable_arm_non_householder_writes": sum(runs[k]["conditions"][c]["write_logs"]["sm_rls_adaptive"]["non_householder_writes"] for k in seeds for c in "ABCD"),
                "stable_arm_max_write_opnorm": max(runs[k]["conditions"][c]["write_logs"]["sm_rls_adaptive"]["max_opnorm"] for k in seeds for c in "ABCD"),
            }
            for s, seeds in SCOPES.items()
        }
    if experiment == "ces":
        runs = per_seed(saved)
        imm44_point_middle = not uses_law_id(EmbMiddle(64))
        return {s: {"learned_arms_without_lawid": sum(sum(not u for u in runs[k]["uses_law_id"].values()) + int(imm44_point_middle) for k in seeds)} for s, seeds in SCOPES.items()}
    if experiment == "gorilla" and "scorer" in mutation:
        runs = {k: go.run_seed(k, scorer="gold_cabinet") for k in POOLED}
        return {s: go.metrics([runs[k] for k in seeds]) for s, seeds in SCOPES.items()}
    if experiment == "gorilla":
        runs = {k: go.run_seed(k, live_anneal=False) for k in POOLED}
        return {s: go.metrics([runs[k] for k in seeds]) for s, seeds in SCOPES.items()}
    raise ValueError((experiment, mutation))


SAVED = {
    "half_icl": "half_icl_honest.json",
    "tf_icl": "tf_icl_peers.json",
    "fused": "fused_nrls.json",
    "spectral": "spectral_householder.json",
    "ces": "ces_lawid_fair.json",
    "gorilla": "gorilla_full_x.json",
}


def mutation_tests() -> list[dict]:
    rows = []
    for experiment, muts in MUTATIONS.items():
        saved = load(SAVED[experiment])
        for mutation, gids in muts:
            mutated = gate_results(experiment, mutation_metrics(experiment, mutation, saved), gids)
            base = baseline(saved, gids)
            rows.append(
                {
                    "experiment": experiment,
                    "mutation": mutation,
                    "gates": gids,
                    "baseline_pass": base,
                    "mutated": mutated,
                    "informative_gates": [g for g in gids if base[g] and not mutated[g]["pass"]],
                    "informative": any(base[g] and not mutated[g]["pass"] for g in gids),
                    "detected": all(not mutated[g]["pass"] for g in gids),
                }
            )
            print(experiment, "|", mutation, "| baseline", base, "| mutated", {g: v["pass"] for g, v in mutated.items()}, flush=True)
    return rows


def mcnemar_scipy(a: np.ndarray, b: np.ndarray) -> dict:
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    return {"only_a": only_a, "only_b": only_b, "p": 1.0 if n == 0 else float(binomtest(only_a, n, 0.5).pvalue)}


def recheck_half_icl_ridge(seed: int) -> dict:
    """Ridge through an augmented least-squares system instead of the normal equations."""
    w = build_world(seed)
    ep = held_episodes(w, 70)
    d = ep["sx"].shape[-1]
    preds = []
    for sx, sy, qx in zip(ep["sx"], ep["sy"], ep["qx"]):
        a = np.vstack((sx.astype(np.float64), np.sqrt(1e-2) * np.eye(d)))
        b = np.vstack((sy.astype(np.float64), np.zeros((d, d))))
        W = np.linalg.lstsq(a, b, rcond=None)[0]
        preds.append(qx @ W)
    mine = per_item(w["tok"], np.asarray(preds, dtype=np.float32), ep["qy"])["ok80"]
    ref = predict_closedform(ep["qx"], ep["sx"], ep["sy"], method="ridge")
    theirs = per_item(w["tok"], ref, ep["qy"])["ok80"]
    saved = np.asarray(load("half_icl_honest.json")["per_seed"][str(seed)]["arms"]["ridge"]["honest"]["ok80"], dtype=bool)
    return {"seed": seed, "lstsq_acc80": float(mine.mean()), "saved_acc80": float(saved.mean()), "item_agreement_vs_saved": float((mine == saved).mean()), "normal_eq_matches_saved": bool(np.array_equal(theirs, saved))}


def recheck_procrustes_ill_posed(seed: int) -> dict:
    """HI-P1 failed on Procrustes only: with K demos in d > K dimensions its polar factor is set by round-off on d - K directions."""
    w = build_world(seed)
    ep = published_episodes(w)
    sx, sy, qx, qy = ep["sx"], ep["sy"], ep["qx"], ep["qy"]
    noisy = sx + 1e-12 * np.random.default_rng(seed).standard_normal(sx.shape)

    def polar(driver: str) -> np.ndarray:
        preds = []
        for b in range(len(qx)):
            u, _s, vt = scipy_svd(sy[b].astype(np.float64).T @ sx[b].astype(np.float64), lapack_driver=driver)
            preds.append(qx[b] @ (u @ vt).T)
        return np.asarray(preds, dtype=np.float32)

    rows = {
        "numpy_svd": score(w["tok"], predict_closedform(qx, sx, sy, method="procrustes"), qy),
        "scipy_gesvd": score(w["tok"], polar("gesvd"), qy),
        "scipy_gesdd": score(w["tok"], polar("gesdd"), qy),
        "numpy_svd_demos_plus_1e-12": score(w["tok"], predict_closedform(qx, noisy, sy, method="procrustes"), qy),
    }
    ridge = [score(w["tok"], predict_closedform(qx, x, sy, method="ridge"), qy) for x in (sx, noisy)]
    metrics = ("acc_cos80", "addr_acc", "emb_cos")
    return {
        "seed": seed,
        "k_demos": int(sx.shape[1]),
        "d": int(sx.shape[2]),
        "max_rank_of_procrustes_fit": max(int(np.linalg.matrix_rank(sy[b].astype(np.float64).T @ sx[b].astype(np.float64))) for b in range(len(qx))),
        "procrustes": rows,
        "procrustes_spread": {m: max(r[m] for r in rows.values()) - min(r[m] for r in rows.values()) for m in metrics},
        "ridge_spread_plus_1e-12": {m: abs(ridge[0][m] - ridge[1][m]) for m in metrics},
    }


def recheck_tf() -> dict:
    runs = {k: load(f"tf_icl_peers_seed{k}.json") for k in POOLED}
    combined = load("tf_icl_peers.json")["pooled"]

    def cat(arm: str, s: str = "honest") -> np.ndarray:
        return np.concatenate([np.asarray(runs[k]["arms"][arm][s]["ok80"], dtype=bool) for k in POOLED])

    best = combined["best_fair_tf"]
    return {
        "best_fair_tf": best,
        "best_fair_tf_acc80_recomputed": float(cat(best).mean()),
        "best_fair_tf_acc80_saved": combined["best_fair_tf_acc80"],
        "primary_vs_gd_T1_mcnemar_scipy": mcnemar_scipy(cat("lsa3_fresh"), cat("gd_T1")),
        "primary_noise_acc80": float(cat("lsa3_fresh", "noise").mean()),
        "primary_wrong_walk_acc80": float(cat("lsa3_fresh", "wrong").mean()),
    }


def recheck_spectral() -> dict:
    runs = per_seed(load("spectral_householder.json"))
    logs = [runs[k]["conditions"][c]["write_logs"] for k in POOLED for c in "ABCD"]
    closed_form = {"householder_beta0.5": 1.0, "householder_beta1.0": 1.0, "householder_beta1.5": 1.0, "householder_beta2.0": 1.0, "beta3_unit": 2.0}
    return {
        arm: {"closed_form_opnorm": v, "logged_min": min(lg[arm]["min_opnorm"] for lg in logs), "logged_max": max(lg[arm]["max_opnorm"] for lg in logs)}
        for arm, v in closed_form.items()
    }


def recheck_ces() -> dict:
    saved = load("ces_lawid_fair.json")
    runs = per_seed(saved)
    best = saved["pooled"]["best_point_baseline"]

    def cat(arm: str, seeds=POOLED) -> np.ndarray:
        return np.concatenate([np.asarray(runs[k]["arms"][arm]["id"]["t4"], dtype=bool) for k in seeds])

    a, b = cat("ces_candidate"), cat(best)
    free_only = {
        f"{arm}_{scope}": {"margin": float(cat("ces_candidate", seeds).mean() - cat(arm, seeds).mean()), "mcnemar": mcnemar_scipy(cat("ces_candidate", seeds), cat(arm, seeds))}
        for arm in ("point_mse_lawid_free", "point_mse_lawid_seqdata_free")
        for scope, seeds in (("pooled", POOLED), ("blind", SEEDS["blind"]))
    }
    return {
        "best_point": best,
        "margin_recomputed": float(a.mean() - b.mean()),
        "margin_saved": saved["pooled"]["candidate_minus_best_point_t4_id"],
        "mcnemar_scipy": mcnemar_scipy(a, b),
        "candidate_vs_free_point_arms": free_only,
    }


def recheck_fused() -> dict:
    saved = load("fused_nrls.json")
    runs = per_seed(saved)
    top = saved["pooled"]["p_live_max_metric"]
    a = [x for k in POOLED for x in runs[k]["coding"]["nrls_beta02"]["per_seq"][top]]
    b = [x for k in POOLED for x in runs[k]["coding"]["p_frozen_beta02"]["per_seq"][top]]
    t = ttest_rel(a, b)
    return {"metric": top, "mean_delta": float(np.mean(a) - np.mean(b)), "scipy_ttest_rel_p": float(t.pvalue), "saved_p": saved["pooled"]["p_live_max_metric_paired_p"]}


def recheck_gorilla(seed: int) -> dict:
    """Joint nearest neighbour over all 40 x 16 full states instead of factorized mu-then-sigma decode."""
    rng = np.random.default_rng(seed)
    world = go_world(seed)
    c_tr = np.repeat(world["train"], len(TRAIN_SLOTS) * go.N_REP)
    s_tr = np.tile(np.repeat(TRAIN_SLOTS, go.N_REP), len(world["train"]))
    x_tr = compose(world, c_tr, s_tr, rng, NOISE)
    y_full = np.concatenate((world["mu"][c_tr], world["sigma"][step_target(s_tr, "plus1")]), axis=-1).astype(np.float32)
    torch.manual_seed(seed + 2)
    model = go.FullX(residual=True)
    go.train_full(model, x_tr, y_full, go.EPOCHS, seed + 2)
    c, s = go.held_items(world)
    r = np.random.default_rng(seed + 400)
    x = np.concatenate((world["mu"][c], world["sigma"][s]), axis=-1).astype(np.float32)
    x = x + r.normal(0, NOISE, size=x.shape).astype(np.float32)
    pred = go.predict(model, x)
    cat_c = np.repeat(np.arange(len(world["mu"])), N_SLOTS)
    cat_s = np.tile(np.arange(N_SLOTS), len(world["mu"]))
    catalog = np.concatenate((world["mu"][cat_c], world["sigma"][cat_s]), axis=-1)
    j = ((pred[:, None, :] - catalog[None]) ** 2).sum(-1).argmin(-1)
    joint_ok = address(cat_c[j], cat_s[j]) == address(c, step_target(s, "plus1"))
    saved = np.asarray(load("gorilla_full_x.json")["per_seed"][str(seed)]["held"]["fullx_residual"], dtype=bool)
    return {"seed": seed, "joint_decode_acc": float(joint_ok.mean()), "saved_factorized_acc": float(saved.mean()), "item_agreement": float((joint_ok == saved).mean()), "d_mu": D_MU}


def main() -> None:
    torch.set_num_threads(2)
    payload = {
        "title": "Adversarial re-verification of the mechanism-claim fixes",
        "mutation_tests": mutation_tests(),
        "rechecks": {
            "half_icl_ridge_lstsq": [recheck_half_icl_ridge(k) for k in SEEDS["blind"]],
            "half_icl_procrustes_ill_posed": [recheck_procrustes_ill_posed(k) for k in SEEDS["published"]],
            "tf_icl": recheck_tf(),
            "spectral_opnorm_closed_form": recheck_spectral(),
            "ces_margin": recheck_ces(),
            "fused_p_live": recheck_fused(),
            "gorilla_joint_decode": [recheck_gorilla(k) for k in SEEDS["blind"]],
        },
    }
    payload["all_mutations_detected"] = all(r["detected"] for r in payload["mutation_tests"])
    payload["uninformative_mutations"] = [f'{r["experiment"]}: {r["mutation"]}' for r in payload["mutation_tests"] if not r["informative"]]
    out_path("verify_mechanism_claim_fixes.json").write_text(json.dumps(fused_nrls.to_jsonable(payload), indent=1, default=float))
    print(json.dumps({k: payload[k] for k in ("all_mutations_detected", "uninformative_mutations")}, indent=1))
    print(json.dumps(payload["rechecks"], indent=1, default=float))


if __name__ == "__main__":
    main()
