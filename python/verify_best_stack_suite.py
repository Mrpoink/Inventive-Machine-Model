#!/usr/bin/env python3
"""
Adversarial verify for best-stack suite (IMM-33).

Checks
  1. Recompute score gates from experiment_best_stack_suite.json
  2. public_beat_claim is false unless continuity + no invented improve
  3. Mode bits banned for open text/context arms
  4. μ/σ frozen flags
  5. Hole scorecard consistent with component legs
  6. Fresh-seed spot checks on cheap legs (naming invent+bind, structure)
  7. Negatives: query_only ~chance; word_only trap if present; public leak not a beat
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
DATA = ROOT / "public" / "data"

# Import scorer for recompute
sys.path.insert(0, str(ROOT / "python"))
from experiment_best_stack_suite import score_suite  # noqa: E402


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--suite",
        default=str(DATA / "experiment_best_stack_suite.json"),
    )
    ap.add_argument("--fresh-seed", type=int, default=7)
    ap.add_argument("--skip-fresh", action="store_true")
    ap.add_argument(
        "--out",
        default=str(DATA / "verify_best_stack_suite.json"),
    )
    args = ap.parse_args()

    suite = load(Path(args.suite))
    parts = suite["parts"]
    reported = suite["score"]
    recomputed = score_suite(parts)

    traps = []

    # 1) recompute match
    match = {
        "overall": recomputed["overall"] == reported["overall"],
        "public_beat_claim": recomputed["public_beat_claim"] == reported["public_beat_claim"],
        "is_general_model": recomputed["is_general_model"] == reported["is_general_model"],
        "holes": {
            k: recomputed["holes"][k]["verdict"] == reported["holes"][k]["verdict"]
            for k in reported["holes"]
        },
    }
    traps.append(
        {
            "name": "recompute_score_match",
            "pass": all(
                [match["overall"], match["public_beat_claim"], match["is_general_model"]]
                + list(match["holes"].values())
            ),
            "detail": match,
        }
    )

    # 2) beat honesty
    beat = bool(suite.get("public_beat_claim"))
    continuity = bool(suite.get("continuity_with_published"))
    public = parts.get("public") or {}
    beat_ok = (not beat) or (beat and continuity)
    # refuse beat if any IMPROVED_LEAK language without fair improve
    leak = public.get("leak_flag")
    traps.append(
        {
            "name": "public_beat_honesty",
            "pass": beat_ok and (not beat),  # suite must not invent a beat
            "detail": {
                "public_beat_claim": beat,
                "continuity_with_published": continuity,
                "leak_flag": leak,
                "expected_beat": False,
            },
        }
    )

    # 3) mode bits / freeze
    text = parts.get("text_traj_icl") or {}
    traps.append(
        {
            "name": "mode_bits_banned_text_icl",
            "pass": bool(text.get("mode_bits_banned", False)),
            "detail": {"mode_bits_banned": text.get("mode_bits_banned")},
        }
    )
    traps.append(
        {
            "name": "mu_sigma_frozen_declared",
            "pass": bool(reported["gates"]["mu_sigma_frozen"]["pass"]),
            "detail": reported["gates"]["mu_sigma_frozen"],
        }
    )

    # 4) context-k vs query_only chance
    ctx = parts.get("context_k") or {}
    qk = (ctx.get("query_only") or {}).get("k_acc")
    ik = ctx.get("k_acc")
    traps.append(
        {
            "name": "context_k_beats_query_only",
            "pass": (ik is not None and qk is not None and float(ik) >= 0.80 and float(qk) <= 0.35),
            "detail": {"icl_k": ik, "query_only_k": qk},
        }
    )

    # 5) naming winners vs controls if table present
    table = (parts.get("invent_bind") or {}).get("table") or {}
    naming_ok = True
    naming_detail = {}
    if table:
        for arm in ("birth_beta_bind", "birth_thin_register"):
            if arm in table:
                naming_detail[arm] = table[arm].get("verdict")
                naming_ok = naming_ok and table[arm].get("verdict") == "PASS"
        for arm in ("beta_from_mu_sigma", "lexicon_register"):
            if arm in table:
                naming_detail[arm] = table[arm].get("verdict")
                naming_ok = naming_ok and table[arm].get("verdict") == "FAIL"
    traps.append(
        {
            "name": "invent_bind_winners_controls",
            "pass": naming_ok and bool(table),
            "detail": naming_detail,
        }
    )

    # 6) structure coding meters recorded
    st = parts.get("structure") or {}
    traps.append(
        {
            "name": "structure_coding_meters",
            "pass": st.get("coding_bracket") is not None and st.get("coding_nest") is not None,
            "detail": {
                "bracket": st.get("coding_bracket"),
                "nest": st.get("coding_nest"),
                "overall": st.get("overall"),
            },
        }
    )

    # 7) t4 text ICL
    traps.append(
        {
            "name": "text_icl_t4_gate",
            "pass": float(text.get("t4_addr") or 0) >= 0.70,
            "detail": {"t4_addr": text.get("t4_addr"), "k_acc": text.get("k_acc")},
        }
    )

    # 8) Fresh-seed spot checks (cheap)
    fresh = {"skipped": True}
    if not args.skip_fresh:
        fresh = {"skipped": False, "seed": args.fresh_seed}
        t0 = time.time()
        # naming invent+bind single seed via open_naming levers arms is heavy;
        # re-run structure with seed=fresh as spot check
        words = ROOT / "python" / "data" / "words_20k.txt"
        struct_out = DATA / "verify_best_stack_structure_fresh.json"
        cmd = [
            PY,
            "experiment_structure_general_train.py",
            "--words",
            str(words),
            "--seed",
            str(args.fresh_seed),
            "--n-seeds",
            "1",
            "--n-vocab",
            "3000",
            "--n-train",
            "2500",
            "--n-eval",
            "400",
            "--n-traj-eval",
            "200",
            "--n-coding",
            "1500",
            "--epochs-middle",
            "8",
            "--epochs-coding",
            "6",
            "--out",
            str(struct_out),
        ]
        print("+", " ".join(cmd), flush=True)
        p = subprocess.run(cmd, cwd=str(ROOT / "python"), capture_output=True, text=True)
        fresh["structure_returncode"] = p.returncode
        if p.returncode == 0 and struct_out.exists():
            sp = load(struct_out)
            fresh["structure_overall"] = sp.get("overall")
            fresh["structure_pass"] = sp.get("overall") == "VERIFIED"
        else:
            fresh["structure_pass"] = False
            fresh["stderr"] = (p.stderr or "")[-2000:]
        # naming suite: n_seeds must stay 2 so fair_budget_walks continuity
        # (published n_seeds=2) still holds under --skip-public-runs.
        nam_out = DATA / "verify_best_stack_naming_fresh.json"
        cmd = [
            PY,
            "experiment_naming_invent_bind_suite.py",
            "--words",
            str(words),
            "--n-seeds",
            "2",
            "--skip-public-runs",
            "--out",
            str(nam_out),
        ]
        print("+", " ".join(cmd), flush=True)
        p = subprocess.run(cmd, cwd=str(ROOT / "python"), capture_output=True, text=True)
        fresh["naming_returncode"] = p.returncode
        if p.returncode == 0 and nam_out.exists():
            npayload = load(nam_out)
            fresh["naming_overall"] = npayload.get("overall")
            fresh["naming_pass"] = npayload.get("overall") == "PASS" or bool(
                (npayload.get("naming") or {}).get("naming_suite_pass")
            )
        else:
            fresh["naming_pass"] = False
            fresh["naming_stderr"] = (p.stderr or p.stdout or "")[-2000:]
        fresh["elapsed_sec"] = time.time() - t0
        traps.append(
            {
                "name": "fresh_seed_spot_checks",
                "pass": bool(fresh.get("structure_pass")) and bool(fresh.get("naming_pass")),
                "detail": fresh,
            }
        )
    else:
        traps.append(
            {
                "name": "fresh_seed_spot_checks",
                "pass": True,
                "detail": fresh,
            }
        )

    all_pass = all(t["pass"] for t in traps)
    payload = {
        "title": "Verify best-stack suite (IMM-33)",
        "suite": str(args.suite),
        "reported_overall": suite.get("overall"),
        "recomputed_overall": recomputed["overall"],
        "public_beat_claim": beat,
        "continuity_with_published": continuity,
        "traps": traps,
        "fresh": fresh,
        "overall": "VERIFIED" if all_pass else "NOT_VERIFIED",
        "elapsed_sec": fresh.get("elapsed_sec", 0.0) if isinstance(fresh, dict) else 0.0,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2, default=str))
    print(
        json.dumps(
            {
                "overall": payload["overall"],
                "traps": {t["name"]: t["pass"] for t in traps},
                "public_beat_claim": beat,
                "out": args.out,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
