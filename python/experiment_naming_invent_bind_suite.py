#!/usr/bin/env python3
"""
Invent+bind naming suite (IMM-23): dedicated gate test of IMM-21 winners
plus fair_budget_walks public continuity (expect SIMILAR / no beat).

A) Own naming gates — arms under test:
     birth_beta_bind, birth_thin_register
   Honesty controls (expect FAIL):
     beta_from_mu_sigma, lexicon_register
   Metrics: held_soft_word, held_register_hit, known_control, shuffle_trap, birth_rate
   Gates (frozen, same as open-naming / hole gauge):
     held_soft/register >= 0.40; known >= 0.70; shuffle <= 0.15; μ/σ frozen

B) Public fair_budget_walks continuity:
   Invent+bind β/thin register is clothing/lexicon at invent time — it does NOT
   enter EmbMiddle / GeometryTokenizer walks or fair TF training. Expect
   SIMILAR headlines vs published; public_beat_claim=false unless a real
   fair-budget improve (never invent). Naming stack does not change public
   headlines by construction; this leg reuses/recomputes fair_budget_walks.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from experiment_open_naming_levers import (
    GATES,
    judge_arm,
    load_words,
    run_arm,
)

WINNERS = ("birth_beta_bind", "birth_thin_register")
CONTROLS = ("beta_from_mu_sigma", "lexicon_register")
SUITE_ARMS = WINNERS + CONTROLS


def run_naming(words: Path, n_known: int, n_held: int, n_seeds: int) -> dict:
    results = {}
    for arm in SUITE_ARMS:
        print(f"=== naming arm {arm} ===", flush=True)
        runs = []
        for seed in range(n_seeds):
            rng = np.random.default_rng(seed)
            vocab = load_words(words, n_known + n_held, seed)
            known, held = vocab[:n_known], vocab[n_known:]
            m = run_arm(arm, known, held, rng)
            runs.append({"seed": seed, "metrics": m})
            print(
                " ",
                {
                    "held_soft": round(m["held_soft_word"], 3),
                    "held_reg": round(m["held_register_hit"], 3),
                    "known": round(m["known_control"], 3),
                    "shuf": round(m["shuffle_trap"], 3),
                    "birth": round(m["birth_rate"], 3),
                },
                flush=True,
            )
        results[arm] = {
            "runs": runs,
            "judgment": judge_arm([r["metrics"] for r in runs]),
            "role": "winner" if arm in WINNERS else "control_expect_fail",
        }

    winner_pass = [
        a
        for a in WINNERS
        if results[a]["judgment"]["verdict"] == "PASS"
    ]
    controls_fail = all(
        results[a]["judgment"]["verdict"] == "FAIL" for a in CONTROLS
    )
    naming_ok = len(winner_pass) == len(WINNERS) and controls_fail
    return {
        "arms": list(SUITE_ARMS),
        "winners": list(WINNERS),
        "controls": list(CONTROLS),
        "pre_registered_gates": {
            k: {"metric": m, "op": op, "thr": thr} for k, (m, op, thr) in GATES.items()
        }
        | {"mu_sigma_frozen": {"metric": "mu_sigma_frozen", "op": "==", "thr": 1.0}},
        "results": results,
        "winner_arms_pass": winner_pass,
        "controls_failed_as_expected": controls_fail,
        "naming_suite_pass": naming_ok,
        "table": {
            a: {
                "verdict": results[a]["judgment"]["verdict"],
                "held_soft_word": results[a]["judgment"]["mean"]["held_soft_word"],
                "held_register_hit": results[a]["judgment"]["mean"]["held_register_hit"],
                "known_control": results[a]["judgment"]["mean"]["known_control"],
                "shuffle_trap": results[a]["judgment"]["mean"]["shuffle_trap"],
                "birth_rate": results[a]["judgment"]["mean"]["birth_rate"],
            }
            for a in SUITE_ARMS
        },
    }


def run_public(root: Path, skip_runs: bool, n_seeds: int) -> dict:
    """
    Fair_budget_walks continuity via clean public harness.
    Invent+bind does not modify that harness — headlines are continuity-only.
    """
    py = sys.executable
    data = root / "public" / "data"
    out = data / "experiment_clean_public_benchmark.json"
    cmd = [
        py,
        str(root / "python" / "experiment_clean_public_benchmark.py"),
        "--n-seeds",
        str(n_seeds),
        "--out",
        str(out),
    ]
    if skip_runs:
        cmd.append("--skip-runs")
    print("RUN", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)

    payload = json.loads(out.read_text())
    walks = payload.get("walks_fair_budget_comparisons") or []
    fair = payload.get("fair_comparisons") or []
    leak = payload.get("walks_leak_budget_comparisons") or []

    def row(metric: str, rows: list) -> dict | None:
        for r in rows:
            if r.get("metric") == metric:
                return r
        return None

    return {
        "protocol": "fair_budget_walks",
        "naming_stack_changes_public_headlines": False,
        "naming_public_coupling_note": (
            "birth_beta_bind / birth_thin_register write β clothing or a thin "
            "word→(c,s) map at invent time. Fair TF + open-English walks train "
            "EmbMiddle on GeometryTokenizer compose — they never call invent/"
            "bind. Therefore invent+bind cannot move public headlines; this leg "
            "is continuity-only (expect SIMILAR, public_beat_claim=false)."
        ),
        "overall": payload.get("overall"),
        "continuity_with_published": payload.get("continuity_with_published"),
        "public_beat_claim": payload.get("public_beat_claim"),
        "gates": payload.get("pre_registered_gates"),
        "fair_all_sup_geom_acc80": row("fair_all_sup_geom_acc80", fair),
        "fair_all_sup_tf_acc80": row("fair_all_sup_tf_acc80", fair),
        "walks_all_held_cos": row("walks_all_held_cos", walks),
        "walks_half_held_cos": row("walks_half_held_cos", walks),
        "walks_half_icl_held_cos": row("walks_half_icl_held_cos", walks),
        "walks_leak_all_held": row("walks_all_held_cos_LEAK_BUDGET", leak),
        "side_by_side_geom_vs_tf": payload.get("side_by_side_geom_vs_tf"),
        "artifact": str(out),
        "skip_runs": skip_runs,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-known", type=int, default=20)
    ap.add_argument("--n-held", type=int, default=16)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--skip-public-runs",
        action="store_true",
        help="Recompute fair_budget_walks from existing clean-public JSON only",
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_naming_invent_bind_suite.json"),
    )
    args = ap.parse_args()
    t0 = time.time()

    print("=== A) Invent+bind dedicated naming gate suite ===", flush=True)
    naming = run_naming(Path(args.words), args.n_known, args.n_held, args.n_seeds)

    print("=== B) Public fair_budget_walks continuity ===", flush=True)
    # Install words_20k for occupancy continuity if missing
    words_20k = Path("/tmp/words_20k.txt")
    repo_20k = root / "python" / "data" / "words_20k.txt"
    if not words_20k.exists() and repo_20k.exists():
        words_20k.write_bytes(repo_20k.read_bytes())
        print(f"Installed {words_20k} from {repo_20k}", flush=True)

    public = run_public(root, skip_runs=args.skip_public_runs, n_seeds=args.n_seeds)

    overall = (
        "PASS"
        if naming["naming_suite_pass"]
        and public.get("overall") in ("CLEAN_CONTINUITY", "PARTIAL")
        and public.get("public_beat_claim") is False
        and public.get("continuity_with_published") is True
        else "FAIL"
    )

    payload = {
        "title": "Invent+bind naming suite (IMM-23)",
        "imm21_source": "birth_beta_bind + birth_thin_register (open-naming levers)",
        "overall": overall,
        "naming": naming,
        "public": public,
        "caveat": (
            "PASS requires invent-time observe+bind; does not close unsupervised "
            "string→(c,s) without bind (hole-campaign mechs still FAIL that "
            "stricter hole). Naming stack does not change public headlines."
        ),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(
        json.dumps(
            {
                "overall": overall,
                "naming_pass": naming["naming_suite_pass"],
                "winner_verdicts": {
                    a: naming["table"][a]["verdict"] for a in WINNERS
                },
                "public_overall": public.get("overall"),
                "public_beat_claim": public.get("public_beat_claim"),
                "naming_stack_changes_public_headlines": public.get(
                    "naming_stack_changes_public_headlines"
                ),
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")
    raise SystemExit(0 if overall == "PASS" else 1)


if __name__ == "__main__":
    main()
