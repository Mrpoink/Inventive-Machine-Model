#!/usr/bin/env python3
"""
IMM-3: Re-run prior fair TF + open-English walks suite; compare to published numbers.

continuity_with_published = true only if same budget/wordlist as RESULTS_*.md.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


# Exact published numbers from last suite JSON (see RESULTS_FAIR_TF_BENCHMARK.md /
# RESULTS_OPEN_ENGLISH_WALKS.md for narrative). Do not round away continuity checks.
PUBLISHED = {
    "fair_tf": {
        "all_sup_geom_acc80": 0.9412173117078524,
        "all_sup_tf_acc80": 0.9182649266188804,
        "half_sup_geom_acc80": 0.0,
        "half_sup_tf_acc80": 0.0,
        "half_icl_geom_acc80": 0.5546875,
        "half_icl_tf_acc80": 0.0,
        "budget": {
            "n_vocab": 20000,
            "n_cabinets": 256,
            "n_slots": 16,
            "d": 64,
            "n_walks": 8,
            "n_train": 10000,
            "n_test": 2500,
            "epochs": 20,
            "n_seeds": 2,
            "words": "/tmp/words_alpha.txt",
        },
    },
    "open_walks": {
        "all_held_cos": 0.8725821673870087,
        "half_held_cos": 0.06415608711540699,
        "half_icl_held_cos": 0.7965584993362427,
        "budget": {
            "n_vocab": 20000,
            "n_cabinets": 256,
            "n_slots": 16,
            "d": 64,
            "n_walks": 8,
            "n_train": 12000,
            "n_test": 3000,
            "epochs": 25,
            "n_seeds": 2,
            "words": "/tmp/words_alpha.txt",
        },
    },
}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def extract_fair(payload: dict) -> dict:
    # support summary shape from experiment_fair_tf_benchmark
    if "summary" in payload:
        s = payload["summary"]
        return {
            "all_sup_geom_acc80": s.get("all_geom_acc80") or s.get("all_sup", {}).get("geom_acc80"),
            "all_sup_tf_acc80": s.get("all_tf_acc80"),
            "half_sup_geom_acc80": s.get("half_geom_acc80"),
            "half_sup_tf_acc80": s.get("half_tf_acc80"),
            "half_icl_geom_acc80": s.get("icl_geom_acc80"),
            "half_icl_tf_acc80": s.get("icl_tf_acc80"),
            "raw": s,
        }
    # try nested means
    v = payload.get("verdict") or payload
    out = {}
    # walk runs
    if "runs" in payload:
        def mean(path_keys):
            vals = []
            for r in payload["runs"]:
                cur = r
                for k in path_keys:
                    cur = cur[k]
                vals.append(float(cur))
            return float(sum(vals) / len(vals)) if vals else None

        # Discover structure from first run
        r0 = payload["runs"][0]
        # common keys from prior experiment
        for cand in (
            ("all_sup", "geom", "acc80"),
            ("all", "geom_acc80"),
        ):
            pass
        # Flexible: look for known names
        def dig_mean(name_geom, name_tf=None):
            gs, ts = [], []
            for r in payload["runs"]:
                blob = r
                if name_geom in r:
                    g = r[name_geom]
                    if isinstance(g, dict) and "acc80" in g:
                        gs.append(g["acc80"])
                    elif isinstance(g, dict) and "geom" in g:
                        gs.append(g["geom"].get("acc80", g["geom"].get("acc_cos80")))
                if name_tf and name_tf in r:
                    t = r[name_tf]
                    if isinstance(t, dict) and "acc80" in t:
                        ts.append(t["acc80"])
            return (float(sum(gs)/len(gs)) if gs else None, float(sum(ts)/len(ts)) if ts else None)

    # Parse from table-like summary written by experiment
    if "table" in payload:
        t = payload["table"]
        return {k: t.get(k) for k in PUBLISHED["fair_tf"] if k != "budget"}

    # Last resort: read metrics from mean_path style keys
    keys = payload.keys()
    return {"raw_keys": list(keys), "payload_excerpt": {k: payload[k] for k in list(keys)[:12]}}


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--skip-run", action="store_true", help="only compare existing JSON")
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_imm3_public_recheck.json"),
    )
    args = ap.parse_args()
    t0 = time.time()
    py = sys.executable
    fair_out = root / "public" / "data" / "experiment_imm3_fair_tf_rerun.json"
    walks_out = root / "public" / "data" / "experiment_imm3_open_walks_rerun.json"
    published_fair = root / "public" / "data" / "experiment_fair_tf_benchmark.published.json"
    if not published_fair.exists():
        published_fair = root / "public" / "data" / "experiment_fair_tf_benchmark.json"
    published_walks = root / "public" / "data" / "experiment_open_english_walks_compare.published.json"
    if not published_walks.exists():
        published_walks = root / "public" / "data" / "experiment_open_english_walks_compare.json"

    budget_fair = PUBLISHED["fair_tf"]["budget"]
    budget_walks = PUBLISHED["open_walks"]["budget"]
    words = Path(budget_fair["words"])
    continuity = words.exists() and args.n_seeds == budget_fair["n_seeds"]

    if not args.skip_run:
        print("Running fair TF benchmark (published budget)…", flush=True)
        subprocess.check_call(
            [
                py,
                str(root / "python" / "experiment_fair_tf_benchmark.py"),
                "--n-seeds",
                str(args.n_seeds),
                "--n-vocab",
                str(budget_fair["n_vocab"]),
                "--n-cabinets",
                str(budget_fair["n_cabinets"]),
                "--n-slots",
                str(budget_fair["n_slots"]),
                "--d",
                str(budget_fair["d"]),
                "--n-walks",
                str(budget_fair["n_walks"]),
                "--n-train",
                str(budget_fair["n_train"]),
                "--n-test",
                str(budget_fair["n_test"]),
                "--epochs",
                str(budget_fair["epochs"]),
                "--words",
                str(words),
                "--out",
                str(fair_out),
            ]
        )
        print("Running open-English walks…", flush=True)
        subprocess.check_call(
            [
                py,
                str(root / "python" / "experiment_open_english_walks_compare.py"),
                "--n-seeds",
                str(args.n_seeds),
                "--n-vocab",
                str(budget_walks["n_vocab"]),
                "--n-cabinets",
                str(budget_walks["n_cabinets"]),
                "--n-slots",
                str(budget_walks["n_slots"]),
                "--d",
                str(budget_walks["d"]),
                "--n-walks",
                str(budget_walks["n_walks"]),
                "--n-train",
                str(budget_walks["n_train"]),
                "--n-test",
                str(budget_walks["n_test"]),
                "--epochs",
                str(budget_walks["epochs"]),
                "--words",
                str(words),
                "--out",
                str(walks_out),
            ]
        )

    fair = load_json(fair_out)
    walks = load_json(walks_out)

    def fair_means(fair_payload):
        s = None
        if isinstance(fair_payload.get("summary"), dict):
            s = fair_payload["summary"]
        elif isinstance(fair_payload.get("verdict"), dict) and isinstance(
            fair_payload["verdict"].get("summary"), dict
        ):
            s = fair_payload["verdict"]["summary"]
        if s is None:
            return {
                "all_sup_geom_acc80": None,
                "all_sup_tf_acc80": None,
                "half_sup_geom_acc80": None,
                "half_sup_tf_acc80": None,
                "half_icl_geom_acc80": None,
                "half_icl_tf_acc80": None,
            }
        return {
            "all_sup_geom_acc80": s.get("all_geom_acc80"),
            "all_sup_tf_acc80": s.get("all_tf_acc80"),
            "half_sup_geom_acc80": s.get("half_geom_acc80"),
            "half_sup_tf_acc80": s.get("half_tf_acc80"),
            "half_icl_geom_acc80": s.get("icl_geom_acc80"),
            "half_icl_tf_acc80": s.get("icl_tf_acc80"),
        }

    def walks_means(walks_payload):
        t = None
        if isinstance(walks_payload.get("table"), dict):
            t = walks_payload["table"]
        elif isinstance(walks_payload.get("verdict"), dict) and isinstance(
            walks_payload["verdict"].get("table"), dict
        ):
            t = walks_payload["verdict"]["table"]
        if t is None:
            return {
                "all_held_cos": None,
                "half_held_cos": None,
                "half_icl_held_cos": None,
            }
        return {
            "all_held_cos": t.get("all_held"),
            "half_held_cos": t.get("half_held"),
            "half_icl_held_cos": t.get("half_icl_held"),
        }

    fair_now = fair_means(fair)
    walks_now = walks_means(walks)

    # If extraction failed, dump structure for debug in artifact
    comparisons = []
    surprises = []

    def cmp(name, now, pub, tol_similar=0.05, improve_eps=0.01, higher_is_better=True):
        """Equal-or-worse expected. Any gain > improve_eps is flagged as leakage risk."""
        if now is None:
            comparisons.append({"metric": name, "published": pub, "now": None, "status": "MISSING"})
            return
        delta = now - pub
        if higher_is_better:
            improved = delta > improve_eps
            worse = delta < -tol_similar
        else:
            improved = delta < -improve_eps
            worse = delta > tol_similar
        status = "IMPROVED_LEAK?" if improved else ("WORSE" if worse else "SIMILAR")
        if improved:
            surprises.append(name)
        comparisons.append(
            {
                "metric": name,
                "published": pub,
                "now": now,
                "delta": round(delta, 4),
                "status": status,
            }
        )

    pub_f = PUBLISHED["fair_tf"]
    cmp("fair_all_sup_geom_acc80", fair_now.get("all_sup_geom_acc80"), pub_f["all_sup_geom_acc80"])
    cmp("fair_all_sup_tf_acc80", fair_now.get("all_sup_tf_acc80"), pub_f["all_sup_tf_acc80"])
    cmp("fair_half_sup_geom_acc80", fair_now.get("half_sup_geom_acc80"), pub_f["half_sup_geom_acc80"])
    cmp("fair_half_icl_geom_acc80", fair_now.get("half_icl_geom_acc80"), pub_f["half_icl_geom_acc80"])
    cmp("fair_half_icl_tf_acc80", fair_now.get("half_icl_tf_acc80"), pub_f["half_icl_tf_acc80"])

    pub_w = PUBLISHED["open_walks"]
    cmp("walks_all_held_cos", walks_now.get("all_held_cos"), pub_w["all_held_cos"])
    cmp("walks_half_held_cos", walks_now.get("half_held_cos"), pub_w["half_held_cos"])
    cmp("walks_half_icl_held_cos", walks_now.get("half_icl_held_cos"), pub_w["half_icl_held_cos"])

    missing = [c for c in comparisons if c["status"] == "MISSING"]
    if missing:
        verdict = "NOT_VERIFIED"
        note = "Could not extract metrics from JSON schema; see raw artifacts."
    elif surprises:
        verdict = "PARTIAL"
        note = f"Unexpected improvement(s) vs published (flag leakage): {surprises}"
    elif all(c["status"] in ("SIMILAR", "WORSE") for c in comparisons):
        verdict = "VERIFIED"
        note = "Equal or worse vs published; no suspicious gains."
    else:
        verdict = "PARTIAL"
        note = "Mixed comparison."

    payload = {
        "title": "IMM-3 public/fair suite recheck",
        "verdict": verdict,
        "note": note,
        "continuity_with_published": bool(continuity),
        "continuity_reason": (
            "Same n_seeds and words_alpha path present"
            if continuity
            else "Reduced or missing wordlist — do not claim beat"
        ),
        "published": PUBLISHED,
        "fair_now": fair_now,
        "walks_now": walks_now,
        "comparisons": comparisons,
        "surprising_improvements": surprises,
        "artifacts": {"fair": str(fair_out), "walks": str(walks_out)},
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(json.dumps({"verdict": verdict, "continuity": continuity, "comparisons": comparisons, "note": note}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
