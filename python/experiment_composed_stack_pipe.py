#!/usr/bin/env python3
"""
Composed stack pipe gate (IMM-48).

Compose as ONE stack:
  unlabeled e2e_middle_Lk
  → Contractive ES free emit (law-id conditioned; hard rebuild OFF for candidate)
  + block-orth cyclic σ (gorilla transfer)
  + Delta Rule observe-bind (naming)

Gate vs:
  prior rails  — IMM-41 prior_best_rails / hard-rebuild + freeze / invent+bind spine
  best-stack   — IMM-41 composed anneal wins

Metrics (pre-registered)
  unlabeled k · ρ / free t1/t4 (law-cond honesty) · gorilla · held 1.0/0.0 · fair compose

Honesty
  cold query-only k ~chance · mode bits banned as open-k · observe-bind still required
  public_beat_claim=false · is_general_model=false

Cross-refs (if present)
  contractive-es-emit · delta-rule-binding · foundational-form · sequence-delta
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiment_contractive_es_emit import (
    EMIT_GATES,
    judge_emit,
    pick_device,
    run_seed as run_ces_seed,
)
from experiment_delta_rule_binding import (
    NAMING_GATES,
    judge_naming,
    judge_stability,
    run_binding_seed,
)
from experiment_open_naming_levers import N_HELD, N_KNOWN

# ---------------------------------------------------------------------------
# Published anchors (IMM-41 best-stack bakeoff) — comparison only, not re-run.
# ---------------------------------------------------------------------------

PRIOR_RAILS = {
    "source": "docs/best-stack-bakeoff-numbers.json proxies / headline prior_best_rails",
    "unlabeled_k_acc": 0.53515625,
    "t4_addr": 0.8802083333333334,  # hard-rebuild rails t4
    "path_cos": 0.9423122406005859,
    "gorilla": 1.0,  # freeze
    "invent_with": 1.0,
    "invent_without": 0.0,
    "emit_form": "hard_law_rebuild",
    "sigma_form": "shared_frozen",
    "bind_form": "invent_bind_table",
}

BEST_STACK = {
    "source": "docs/best-stack-bakeoff-numbers.json composed_anneal_wins",
    "unlabeled_k_acc": 0.6888020833333334,
    "t4_addr": 0.9713541666666667,  # hard-rebuild + folds
    "path_cos": 0.9884214103221893,
    "gorilla": 1.0,  # shared_cab_prior
    "invent_with": 1.0,
    "invent_without": 0.0,
    "cold_thaw": 0.1484375,
    "emit_form": "hard_law_rebuild",
    "sigma_form": "shared_cab_prior",
    "bind_form": "invent_bind_table",
}

# Pre-registered composed-pipe gates
STACK_GATES = {
    "unlabeled_k": (">=", 0.50),
    "rho": ("<", 0.70),
    "free_t1": (">=", 0.90),
    "free_t4": (">=", 0.75),
    "cold_query_k": ("<=", 0.35),
    "fair_compose": (">=", 0.40),
    "block_orth_gorilla": (">=", 0.95),
    "thaw_gorilla": ("<=", 0.50),
    "held_with_bind": (">=", 0.90),
    "held_without_bind": ("<=", 0.15),
}


def check_gate(op: str, val, thr) -> bool:
    if op == ">=":
        return float(val) >= float(thr)
    if op == "<=":
        return float(val) <= float(thr)
    if op == "<":
        return float(val) < float(thr)
    if op == "==":
        return bool(val) == bool(thr)
    raise ValueError(op)


def ces_args(ns: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        n_cabinets=ns.n_cabinets,
        n_slots=ns.n_slots,
        d=ns.d,
        n_per_law=ns.n_per_law,
        n_train=ns.n_train,
        n_eval=ns.n_eval,
        n_windows=ns.n_windows,
        epochs_es=ns.epochs_es,
        epochs_middle=ns.epochs_middle,
        epochs_emit=ns.epochs_emit,
        epochs_k=ns.epochs_k,
        epochs_e2e=ns.epochs_e2e,
        epochs_slot=ns.epochs_slot,
        epochs_prior=ns.epochs_prior,
        hidden=ns.hidden,
        M=ns.M,
        T=ns.T,
    )


def bind_args(ns: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        words=ns.words,
        n_known=ns.n_known,
        n_held=ns.n_held,
    )


def run_seed(seed: int, args: argparse.Namespace, device) -> dict:
    """One composed-stack seed: CES emit + e2e + Delta bind + block-orth σ."""
    print(f"  CES emit / e2e (seed {seed})", flush=True)
    ces = run_ces_seed(seed, ces_args(args), device)
    print(f"  Delta bind / block-orth (seed {seed})", flush=True)
    bind = run_binding_seed(seed, bind_args(args))

    free = ces["arms"]["free_yhat_nn_snap"]
    hard = ces["arms"]["hard_law_rebuild"]
    soft = ces["arms"]["soft_snap"]
    delta = bind["mechanisms"]["normalized_delta_rule"]
    hebb = bind["mechanisms"]["hebbian_outer"]
    gorilla = bind["gorilla_context"]

    stack = {
        "unlabeled_k": float(ces["e2e_unlabeled_k"]),
        "cold_query_k": float(ces["cold_query_k"]),
        "text_traj_icl_k": float(ces["text_traj_icl_k"]),
        "rho": float(ces["contraction"]["rho_mean"]),
        "rho_median": float(ces["contraction"]["rho_median"]),
        "tau": float(ces["tau"]),
        "d_min": float(ces["d_min"]),
        "free_t1": float(free["t1_addr"]),
        "free_t4": float(free["t4_addr"]),
        "free_path_cos_t1": float(free["path_cos_t1"]),
        "free_path_cos_t4": float(free["path_cos_t4"]),
        "free_raw_path_cos_t1": float(free.get("raw_path_cos_t1", free["path_cos_t1"])),
        "free_raw_path_cos_t4": float(free.get("raw_path_cos_t4", free["path_cos_t4"])),
        "free_zero_addr": float(free["zero_addr"]),
        "free_shuffle_addr": float(free["shuffle_addr"]),
        "hard_t1": float(hard["t1_addr"]),
        "hard_t4": float(hard["t4_addr"]),
        "soft_t1": float(soft["t1_addr"]),
        "fair_compose": float(ces["fair_compose"]),
        "block_orth_gorilla": float(gorilla["block_orth_gorilla_plus1"]),
        "thaw_gorilla": float(gorilla["thaw_gorilla_plus1"]),
        "sigma_cos_to_init": float(gorilla["sigma_cos_to_init"]),
        "held_with_bind": float(delta["held_with_observe_bind"]),
        "held_without_bind": float(delta["held_without_observe_bind"]),
        "coords_only": float(delta["coords_only_orthography"]),
        "known_control": float(delta["known_control"]),
        "shuffle_trap": float(delta["shuffle_trap"]),
        "hebb_held_with": float(hebb["held_with_observe_bind"]),
        "hebb_held_without": float(hebb["held_without_observe_bind"]),
        "delta_norm_growth": float(
            bind["stability"]["normalized_delta_rule"]["weight_norm_growth_ratio"]
        ),
        "hebb_norm_growth": float(
            bind["stability"]["hebbian_outer"]["weight_norm_growth_ratio"]
        ),
        "delta_held_after_8": float(
            bind["stability"]["normalized_delta_rule"]["held_after_repeat_passes"]
        ),
        # stack form flags
        "emit_form": "contractive_es_free_law_cond",
        "sigma_form": "block_orth_cyclic",
        "bind_form": "normalized_delta_rule",
        "chooser_form": "e2e_middle_Lk",
        "hard_law_rebuild_for_candidate": False,
        "mode_bits_banned": True,
    }
    return {
        "seed": seed,
        "stack": stack,
        "ces": {
            "arms": ces["arms"],
            "contraction": ces["contraction"],
            "shared_cab_prior": ces["shared_cab_prior"],
        },
        "bind": {
            "mechanisms": bind["mechanisms"],
            "stability": bind["stability"],
            "gorilla_context": bind["gorilla_context"],
        },
    }


def mean_stack(runs: list[dict]) -> dict:
    keys = list(runs[0]["stack"].keys())
    out = {}
    for k in keys:
        vals = [r["stack"][k] for r in runs]
        if isinstance(vals[0], (bool, str)):
            # identical flags across seeds
            out[k] = vals[0]
        else:
            out[k] = float(np.mean(vals))
    return out


def score_stack_gates(mean: dict) -> dict:
    out = {}
    for name, (op, thr) in STACK_GATES.items():
        key = {
            "unlabeled_k": "unlabeled_k",
            "rho": "rho",
            "free_t1": "free_t1",
            "free_t4": "free_t4",
            "cold_query_k": "cold_query_k",
            "fair_compose": "fair_compose",
            "block_orth_gorilla": "block_orth_gorilla",
            "thaw_gorilla": "thaw_gorilla",
            "held_with_bind": "held_with_bind",
            "held_without_bind": "held_without_bind",
        }[name]
        val = mean[key]
        out[name] = {
            "metric": key,
            "op": op,
            "thr": thr,
            "value": val,
            "pass": check_gate(op, val, thr),
        }
    return out


def compare_vs_anchors(mean: dict) -> dict:
    """Gate composed pipe vs prior rails and best-stack published anchors."""
    wins_prior = []
    wins_best = []
    details: dict = {}

    # unlabeled k
    details["delta_unlabeled_k_vs_prior"] = mean["unlabeled_k"] - PRIOR_RAILS["unlabeled_k_acc"]
    details["delta_unlabeled_k_vs_best"] = mean["unlabeled_k"] - BEST_STACK["unlabeled_k_acc"]
    if mean["unlabeled_k"] >= 0.50 and mean["unlabeled_k"] >= PRIOR_RAILS["unlabeled_k_acc"] - 0.02:
        wins_prior.append("unlabeled_k")
    if mean["unlabeled_k"] >= 0.50 and mean["unlabeled_k"] >= BEST_STACK["unlabeled_k_acc"] - 0.02:
        wins_best.append("unlabeled_k")

    # free emit lock (law-cond) — peer of hard rebuild on CES gate, not raw t4 race
    free_emit_ok = (
        mean["free_t1"] >= 0.90
        and mean["free_t4"] >= 0.75
        and mean["rho"] < 0.70
        and mean["hard_t1"] >= 0.90  # baseline still PASS
        and mean["soft_t1"] < 0.90  # soft still FAIL
    )
    details["free_emit_ok"] = free_emit_ok
    if free_emit_ok:
        wins_prior.append("contractive_es_emit")
        wins_best.append("contractive_es_emit")

    # gorilla: block-orth peers freeze/prior
    if mean["block_orth_gorilla"] >= 0.95 and mean["thaw_gorilla"] <= 0.50:
        wins_prior.append("block_orth_gorilla")
        wins_best.append("block_orth_gorilla")

    # naming honesty 1.0/0.0 pattern
    naming_ok = mean["held_with_bind"] >= 0.90 and mean["held_without_bind"] <= 0.15
    details["naming_ok"] = naming_ok
    if naming_ok:
        wins_prior.append("delta_observe_bind")
        wins_best.append("delta_observe_bind")

    # fair compose must not tank
    if mean["fair_compose"] >= 0.40:
        wins_prior.append("fair_compose")
        wins_best.append("fair_compose")

    # cold query-only honesty
    if mean["cold_query_k"] <= 0.35:
        wins_prior.append("cold_k_honesty")
        wins_best.append("cold_k_honesty")

    # vs best hard t4: informational — free form may sit below hard rebuild t4
    details["free_t4_vs_best_hard_t4"] = mean["free_t4"] - BEST_STACK["t4_addr"]
    details["free_t4_vs_prior_hard_t4"] = mean["free_t4"] - PRIOR_RAILS["t4_addr"]

    required = {
        "unlabeled_k",
        "contractive_es_emit",
        "block_orth_gorilla",
        "delta_observe_bind",
        "fair_compose",
        "cold_k_honesty",
    }
    pass_vs_prior = required.issubset(set(wins_prior))
    pass_vs_best = required.issubset(set(wins_best))

    return {
        "wins_vs_prior": wins_prior,
        "wins_vs_best": wins_best,
        "n_wins_vs_prior": len(wins_prior),
        "n_wins_vs_best": len(wins_best),
        "composed_pass_vs_prior": bool(pass_vs_prior),
        "composed_pass_vs_best_stack": bool(pass_vs_best),
        "details": details,
        "prior_rails_anchor": PRIOR_RAILS,
        "best_stack_anchor": BEST_STACK,
    }


def sequence_delta_present(root: Path) -> dict:
    """Cross-ref sequence-delta if present in repo / known store docs."""
    candidates = [
        root / "RESULTS_SEQUENCE_DELTA.md",
        root / "public" / "data" / "experiment_sequence_delta.json",
        root / "python" / "experiment_sequence_delta.py",
    ]
    found = [str(p) for p in candidates if p.exists()]
    return {
        "present": bool(found),
        "paths": found,
        "note": (
            "sequence-delta artifact present — cross-ref in verdict"
            if found
            else "sequence-delta not present in this checkout; cross-ref omitted"
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-known", type=int, default=N_KNOWN)
    ap.add_argument("--n-held", type=int, default=N_HELD)
    ap.add_argument("--n-cabinets", type=int, default=32)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-per-law", type=int, default=300)
    ap.add_argument("--n-train", type=int, default=2048)
    ap.add_argument("--n-eval", type=int, default=384)
    ap.add_argument("--n-windows", type=int, default=1024)
    ap.add_argument("--epochs-es", type=int, default=40)
    ap.add_argument("--epochs-middle", type=int, default=20)
    ap.add_argument("--epochs-emit", type=int, default=25)
    ap.add_argument("--epochs-k", type=int, default=20)
    ap.add_argument("--epochs-e2e", type=int, default=25)
    ap.add_argument("--epochs-slot", type=int, default=15)
    ap.add_argument("--epochs-prior", type=int, default=15)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--M", type=int, default=8)
    ap.add_argument("--T", type=int, default=4)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_composed_stack_pipe.json"),
    )
    args = ap.parse_args()

    device = pick_device()
    t0 = time.time()
    print(f"device={device}", flush=True)

    runs = []
    for s in range(args.n_seeds):
        print(f"seed {s}", flush=True)
        r = run_seed(s, args, device)
        runs.append(r)
        st = r["stack"]
        print(
            " ",
            {
                "e2e_k": round(st["unlabeled_k"], 3),
                "free_t1": round(st["free_t1"], 3),
                "free_t4": round(st["free_t4"], 3),
                "rho": round(st["rho"], 3),
                "gorilla": round(st["block_orth_gorilla"], 3),
                "held": f"{st['held_with_bind']:.3f}/{st['held_without_bind']:.3f}",
                "fair": round(st["fair_compose"], 3),
            },
            flush=True,
        )

    mean = mean_stack(runs)
    gates = score_stack_gates(mean)
    cmp_ = compare_vs_anchors(mean)

    # Emit judgments on free / hard / soft (recompute from mean free metrics)
    free_mean = {
        "t1_addr": mean["free_t1"],
        "t4_addr": mean["free_t4"],
        "zero_addr": mean["free_zero_addr"],
        "shuffle_addr": mean["free_shuffle_addr"],
    }
    free_j = judge_emit(free_mean)
    # Use live hard/soft from runs for proper zero/shuffle
    hard_j = judge_emit(
        {
            "t1_addr": float(np.mean([r["ces"]["arms"]["hard_law_rebuild"]["t1_addr"] for r in runs])),
            "t4_addr": float(np.mean([r["ces"]["arms"]["hard_law_rebuild"]["t4_addr"] for r in runs])),
            "zero_addr": float(np.mean([r["ces"]["arms"]["hard_law_rebuild"]["zero_addr"] for r in runs])),
            "shuffle_addr": float(
                np.mean([r["ces"]["arms"]["hard_law_rebuild"]["shuffle_addr"] for r in runs])
            ),
        }
    )
    soft_j = judge_emit(
        {
            "t1_addr": float(np.mean([r["ces"]["arms"]["soft_snap"]["t1_addr"] for r in runs])),
            "t4_addr": float(np.mean([r["ces"]["arms"]["soft_snap"]["t4_addr"] for r in runs])),
            "zero_addr": float(np.mean([r["ces"]["arms"]["soft_snap"]["zero_addr"] for r in runs])),
            "shuffle_addr": float(
                np.mean([r["ces"]["arms"]["soft_snap"]["shuffle_addr"] for r in runs])
            ),
        }
    )

    naming_mean = {
        "held_with_observe_bind": mean["held_with_bind"],
        "held_without_observe_bind": mean["held_without_bind"],
        "known_control": mean["known_control"],
        "coords_only_orthography": mean["coords_only"],
        "shuffle_trap": mean["shuffle_trap"],
    }
    delta_j = judge_naming(naming_mean)
    stab_j = judge_stability(
        {
            "held_after_repeat_passes": mean["delta_held_after_8"],
            "weight_norm_growth_ratio": mean["delta_norm_growth"],
        }
    )

    stack_gates_ok = all(g["pass"] for g in gates.values())
    honesty_ok = (
        mean["cold_query_k"] <= 0.35
        and mean["held_without_bind"] <= 0.15
        and mean["coords_only"] <= 0.15
        and mean["thaw_gorilla"] <= 0.50
    )
    baselines_ok = hard_j["verdict"] == "PASS" and soft_j["verdict"] == "FAIL"

    overall = (
        "PASS"
        if (
            stack_gates_ok
            and honesty_ok
            and baselines_ok
            and free_j["verdict"] == "PASS"
            and delta_j["verdict"] == "PASS"
            and cmp_["composed_pass_vs_prior"]
            and cmp_["composed_pass_vs_best_stack"]
        )
        else "FAIL"
    )

    seq_delta = sequence_delta_present(root)

    payload = {
        "title": "Composed stack pipe — e2e_Lk + CES emit + block-orth σ + Delta bind (IMM-48)",
        "overall_verdict": overall,
        "verify_pending": True,
        "public_beat_claim": False,
        "is_general_model": False,
        "mode_bits_not_open_k": True,
        "composed_pass_vs_prior": cmp_["composed_pass_vs_prior"],
        "composed_pass_vs_best_stack": cmp_["composed_pass_vs_best_stack"],
        "stack": {
            "chooser": "e2e_middle_Lk",
            "emit": "contractive_es_free_law_cond",
            "sigma": "block_orth_cyclic",
            "bind": "normalized_delta_rule_observe_bind",
            "hard_law_rebuild_for_candidate": False,
        },
        "mean": mean,
        "stack_gates": gates,
        "emit_judgments": {
            "free_yhat_nn_snap": free_j,
            "hard_law_rebuild": hard_j,
            "soft_snap": soft_j,
        },
        "naming_judgment": delta_j,
        "stability_judgment": stab_j,
        "comparison": cmp_,
        "pre_registered_gates": {
            "stack": {k: {"op": op, "thr": thr} for k, (op, thr) in STACK_GATES.items()},
            "emit": {k: {"op": op, "thr": thr} for k, (op, thr) in EMIT_GATES.items()},
            "naming": {k: {"op": op, "thr": thr} for k, (op, thr) in NAMING_GATES.items()},
        },
        "cross_ref": {
            "contractive_es_emit": "docs/contractive-es-emit-verdict.md",
            "delta_rule_binding": "docs/delta-rule-binding-verdict.md",
            "foundational_form": "docs/foundational-form-bakeoff-verdict.md",
            "best_stack_bakeoff": "docs/best-stack-bakeoff-verdict.md",
            "sequence_delta": seq_delta,
        },
        "headline": {
            "unlabeled_k": mean["unlabeled_k"],
            "rho": mean["rho"],
            "free_t1": mean["free_t1"],
            "free_t4": mean["free_t4"],
            "cold_query_k": mean["cold_query_k"],
            "fair_compose": mean["fair_compose"],
            "block_orth_gorilla": mean["block_orth_gorilla"],
            "thaw_gorilla": mean["thaw_gorilla"],
            "held_with": mean["held_with_bind"],
            "held_without": mean["held_without_bind"],
            "prior_unlab_k": PRIOR_RAILS["unlabeled_k_acc"],
            "best_unlab_k": BEST_STACK["unlabeled_k_acc"],
        },
        "runs": [{"seed": r["seed"], "stack": r["stack"]} for r in runs],
        "device": str(device),
        "n_seeds": args.n_seeds,
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(
        json.dumps(
            {
                "overall_verdict": overall,
                "composed_pass_vs_prior": cmp_["composed_pass_vs_prior"],
                "composed_pass_vs_best_stack": cmp_["composed_pass_vs_best_stack"],
                "headline": payload["headline"],
                "wins_vs_prior": cmp_["wins_vs_prior"],
                "wins_vs_best": cmp_["wins_vs_best"],
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
