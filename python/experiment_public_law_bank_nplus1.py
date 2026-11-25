#!/usr/bin/env python3
"""
Public/fair harness: law-bank + n+1 birth at published budget + fair TF / open-walks recheck.

Expect equal or worse vs published fair/walks; flag any improvement as leak.
continuity_with_published only if same budget/wordlist.
public_beat_claim only if continuity AND no leak flags (never invent a beat on invent gates alone).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from experiment_english_law_bank_nplus1_birth import GATES as BIRTH_GATES
from experiment_english_law_bank_nplus1_birth import judge as judge_birth
from experiment_english_law_bank_nplus1_birth import pick_device, run_seed
from experiment_imm3_public_recheck import PUBLISHED

IMPROVE_EPS = 0.01
TOL_SIMILAR = 0.05


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def fair_means(payload: dict) -> dict:
    s = None
    if isinstance(payload.get("summary"), dict):
        s = payload["summary"]
    elif isinstance(payload.get("verdict"), dict) and isinstance(payload["verdict"].get("summary"), dict):
        s = payload["verdict"]["summary"]
    if s is None:
        return {}
    return {
        "all_sup_geom_acc80": s.get("all_geom_acc80"),
        "all_sup_tf_acc80": s.get("all_tf_acc80"),
        "half_sup_geom_acc80": s.get("half_geom_acc80"),
        "half_sup_tf_acc80": s.get("half_tf_acc80"),
        "half_icl_geom_acc80": s.get("icl_geom_acc80"),
        "half_icl_tf_acc80": s.get("icl_tf_acc80"),
    }


def walks_means(payload: dict) -> dict:
    t = None
    if isinstance(payload.get("table"), dict):
        t = payload["table"]
    elif isinstance(payload.get("verdict"), dict) and isinstance(payload["verdict"].get("table"), dict):
        t = payload["verdict"]["table"]
    if t is None:
        return {}
    return {
        "all_held_cos": t.get("all_held"),
        "half_held_cos": t.get("half_held"),
        "half_icl_held_cos": t.get("half_icl_held"),
    }


def cmp(name, now, pub, comparisons, surprises):
    if now is None:
        comparisons.append({"metric": name, "published": pub, "now": None, "status": "MISSING"})
        return
    delta = float(now) - float(pub)
    if delta > IMPROVE_EPS:
        status = "IMPROVED_LEAK?"
        surprises.append(name)
    elif delta < -TOL_SIMILAR:
        status = "WORSE"
    else:
        status = "SIMILAR"
    comparisons.append(
        {"metric": name, "published": pub, "now": now, "delta": round(delta, 4), "status": status}
    )


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--skip-fair-walks", action="store_true")
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--birth-epochs", type=int, default=12)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_public_law_bank_nplus1.json"),
    )
    args = ap.parse_args()
    t0 = time.time()
    py = sys.executable
    words = Path(PUBLISHED["fair_tf"]["budget"]["words"])
    bf = PUBLISHED["fair_tf"]["budget"]
    bw = PUBLISHED["open_walks"]["budget"]

    continuity = (
        words.exists()
        and args.n_seeds == bf["n_seeds"]
        and bf["n_vocab"] == 20000
        and bw["n_vocab"] == 20000
    )

    fair_out = root / "public" / "data" / "experiment_public_fair_tf_rerun.json"
    walks_out = root / "public" / "data" / "experiment_public_open_walks_rerun.json"
    birth_out = root / "public" / "data" / "experiment_public_law_bank_nplus1_birth.json"

    if not args.skip_fair_walks:
        print("=== Fair TF (published budget) ===", flush=True)
        subprocess.check_call(
            [
                py,
                str(root / "python" / "experiment_fair_tf_benchmark.py"),
                "--n-seeds",
                str(args.n_seeds),
                "--n-vocab",
                str(bf["n_vocab"]),
                "--n-cabinets",
                str(bf["n_cabinets"]),
                "--n-slots",
                str(bf["n_slots"]),
                "--d",
                str(bf["d"]),
                "--n-walks",
                str(bf["n_walks"]),
                "--n-train",
                str(bf["n_train"]),
                "--n-test",
                str(bf["n_test"]),
                "--epochs",
                str(bf["epochs"]),
                "--words",
                str(words),
                "--out",
                str(fair_out),
            ]
        )
        print("=== Open-English walks (published budget) ===", flush=True)
        subprocess.check_call(
            [
                py,
                str(root / "python" / "experiment_open_english_walks_compare.py"),
                "--n-seeds",
                str(args.n_seeds),
                "--n-vocab",
                str(bw["n_vocab"]),
                "--n-cabinets",
                str(bw["n_cabinets"]),
                "--n-slots",
                str(bw["n_slots"]),
                "--d",
                str(bw["d"]),
                "--n-walks",
                str(bw["n_walks"]),
                "--n-train",
                str(bw["n_train"]),
                "--n-test",
                str(bw["n_test"]),
                "--epochs",
                str(bw["epochs"]),
                "--words",
                str(words),
                "--out",
                str(walks_out),
            ]
        )

    fair = load_json(fair_out)
    walks = load_json(walks_out)
    fair_now = fair_means(fair)
    walks_now = walks_means(walks)

    comparisons, surprises = [], []
    pub_f, pub_w = PUBLISHED["fair_tf"], PUBLISHED["open_walks"]
    cmp("fair_all_sup_geom_acc80", fair_now.get("all_sup_geom_acc80"), pub_f["all_sup_geom_acc80"], comparisons, surprises)
    cmp("fair_all_sup_tf_acc80", fair_now.get("all_sup_tf_acc80"), pub_f["all_sup_tf_acc80"], comparisons, surprises)
    cmp("fair_half_sup_geom_acc80", fair_now.get("half_sup_geom_acc80"), pub_f["half_sup_geom_acc80"], comparisons, surprises)
    cmp("fair_half_icl_geom_acc80", fair_now.get("half_icl_geom_acc80"), pub_f["half_icl_geom_acc80"], comparisons, surprises)
    cmp("fair_half_icl_tf_acc80", fair_now.get("half_icl_tf_acc80"), pub_f["half_icl_tf_acc80"], comparisons, surprises)
    cmp("walks_all_held_cos", walks_now.get("all_held_cos"), pub_w["all_held_cos"], comparisons, surprises)
    cmp("walks_half_held_cos", walks_now.get("half_held_cos"), pub_w["half_held_cos"], comparisons, surprises)
    cmp("walks_half_icl_held_cos", walks_now.get("half_icl_held_cos"), pub_w["half_icl_held_cos"], comparisons, surprises)

    missing = [c for c in comparisons if c["status"] == "MISSING"]
    if missing:
        suite_verdict = "NOT_VERIFIED"
        suite_note = "Missing fair/walks metrics."
    elif surprises:
        suite_verdict = "PARTIAL"
        suite_note = f"Unexpected improvement(s) vs published (flag leakage): {surprises}"
    elif all(c["status"] in ("SIMILAR", "WORSE") for c in comparisons):
        suite_verdict = "VERIFIED"
        suite_note = "Equal or worse vs published; no suspicious gains."
    else:
        suite_verdict = "PARTIAL"
        suite_note = "Mixed fair/walks comparison."

    # --- Law-bank + n+1 birth at published vocab budget ---
    print("=== Law-bank + n+1 birth (published vocab budget) ===", flush=True)
    device = pick_device()
    birth_args = SimpleNamespace(
        words=str(words),
        n_vocab=20000,
        n_cabinets=256,
        n_slots=16,
        d=64,
        n_train_dist=2000,
        n_eval=512,
        n_far=64,
        n_per_law=400,
        epochs=args.birth_epochs,
    )
    birth_runs = []
    for s in range(args.n_seeds):
        print(f"birth seed {s}", flush=True)
        birth_runs.append(run_seed(s, birth_args, device))
        b = birth_runs[-1]["metrics"]["birth"]
        print(
            " ",
            {
                "legal": round(b["legal_birth_rate"], 4),
                "far": round(b["far_birth_rate"], 4),
                "cab_used": round(b["spawned_cab_used"], 4),
                "plus1": round(b["spawned_plus1_addr"], 4),
                "free": round(birth_runs[-1]["metrics"]["free"]["spawned_plus1_addr"], 4),
            },
            flush=True,
        )
    birth_judgment = judge_birth([r["metrics"] for r in birth_runs])
    birth_payload = {
        "title": "Public-budget English law-bank + n+1 birth",
        "budget": {
            "n_vocab": 20000,
            "n_cabinets": 256,
            "n_slots": 16,
            "d": 64,
            "n_seeds": args.n_seeds,
            "epochs": args.birth_epochs,
            "words": str(words),
        },
        "runs": birth_runs,
        "judgment": birth_judgment,
        "pre_registered_gates": {
            k: {"arm": a, "metric": m, "op": op, "thr": thr} for k, (a, m, op, thr) in BIRTH_GATES.items()
        },
    }
    birth_out.write_text(json.dumps(birth_payload, indent=2))

    # Beat hygiene: never claim beat without continuity AND zero leak flags
    public_beat_claim = bool(
        continuity and not surprises and suite_verdict == "VERIFIED" and False
    )  # invent task is not a walks race; always false beat claim

    # Overall: both arms must be clean
    if suite_verdict == "VERIFIED" and birth_judgment["verdict"] == "VERIFIED" and continuity:
        overall = "VERIFIED"
        note = "Fair/walks equal-or-worse; birth gates pass; continuity true; no beat claim."
    elif birth_judgment["verdict"] == "NOT_VERIFIED" or suite_verdict == "NOT_VERIFIED":
        overall = "NOT_VERIFIED"
        note = f"suite={suite_verdict}; birth={birth_judgment['verdict']}. {suite_note}"
    else:
        overall = "PARTIAL"
        note = (
            f"suite={suite_verdict}; birth={birth_judgment['verdict']}; "
            f"continuity={continuity}. {suite_note}"
        )

    payload = {
        "title": "Public/fair law-bank + n+1 birth suite",
        "verdict": overall,
        "note": note,
        "continuity_with_published": continuity,
        "continuity_reason": (
            "Same n_seeds=2, words_alpha, n_vocab=20000 / 256 / 16 / 64 as published fair+walks"
            if continuity
            else "Budget/wordlist mismatch — do not claim public beat"
        ),
        "public_beat_claim": public_beat_claim,
        "suite_verdict": suite_verdict,
        "suite_note": suite_note,
        "birth_verdict": birth_judgment["verdict"],
        "surprising_improvements": surprises,
        "comparisons": comparisons,
        "fair_now": fair_now,
        "walks_now": walks_now,
        "published": PUBLISHED,
        "birth_judgment": birth_judgment,
        "artifacts": {
            "fair": str(fair_out),
            "walks": str(walks_out),
            "birth": str(birth_out),
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(
        json.dumps(
            {
                "verdict": overall,
                "suite_verdict": suite_verdict,
                "birth_verdict": birth_judgment["verdict"],
                "continuity": continuity,
                "public_beat_claim": public_beat_claim,
                "surprises": surprises,
                "note": note,
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
