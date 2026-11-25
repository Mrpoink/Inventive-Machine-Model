#!/usr/bin/env python3
"""Adversarial verify IMM-3: recompute comparisons; flag suspicious gains; continuity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment_imm3_public_recheck import PUBLISHED


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument(
        "--exp",
        default=str(root / "public" / "data" / "experiment_imm3_public_recheck.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_imm3_public_recheck.json"),
    )
    args = ap.parse_args()
    payload = json.loads(Path(args.exp).read_text())

    comparisons = []
    surprises = []
    improve_eps = 0.01
    tol_similar = 0.05

    def check(name, now, pub):
        if now is None:
            comparisons.append({"metric": name, "status": "MISSING", "published": pub, "now": None})
            return
        delta = float(now) - float(pub)
        status = (
            "IMPROVED_LEAK?"
            if delta > improve_eps
            else ("WORSE" if delta < -tol_similar else "SIMILAR")
        )
        if status == "IMPROVED_LEAK?":
            surprises.append(name)
        comparisons.append(
            {"metric": name, "published": pub, "now": now, "delta": round(delta, 4), "status": status}
        )

    fn = payload["fair_now"]
    wn = payload["walks_now"]
    pf, pw = PUBLISHED["fair_tf"], PUBLISHED["open_walks"]
    check("fair_all_sup_geom_acc80", fn.get("all_sup_geom_acc80"), pf["all_sup_geom_acc80"])
    check("fair_all_sup_tf_acc80", fn.get("all_sup_tf_acc80"), pf["all_sup_tf_acc80"])
    check("fair_half_sup_geom_acc80", fn.get("half_sup_geom_acc80"), pf["half_sup_geom_acc80"])
    check("fair_half_icl_geom_acc80", fn.get("half_icl_geom_acc80"), pf["half_icl_geom_acc80"])
    check("fair_half_icl_tf_acc80", fn.get("half_icl_tf_acc80"), pf["half_icl_tf_acc80"])
    check("walks_all_held_cos", wn.get("all_held_cos"), pw["all_held_cos"])
    check("walks_half_held_cos", wn.get("half_held_cos"), pw["half_held_cos"])
    check("walks_half_icl_held_cos", wn.get("half_icl_held_cos"), pw["half_icl_held_cos"])

    match_file = all(
        c["status"] == payload["comparisons"][i]["status"]
        for i, c in enumerate(comparisons)
        if i < len(payload.get("comparisons", []))
    )
    missing = [c for c in comparisons if c["status"] == "MISSING"]
    continuity = bool(payload.get("continuity_with_published"))

    if missing:
        verdict = "NOT_VERIFIED"
        note = "Missing metrics after recompute."
    elif surprises:
        verdict = "PARTIAL"
        note = f"Suspicious improvement(s): {surprises}"
    elif all(c["status"] in ("SIMILAR", "WORSE") for c in comparisons) and continuity:
        verdict = "VERIFIED"
        note = "Equal or worse vs published; continuity_with_published true."
    elif all(c["status"] in ("SIMILAR", "WORSE") for c in comparisons) and not continuity:
        verdict = "PARTIAL"
        note = "Numbers ok but continuity_with_published false — do not claim beat."
    else:
        verdict = "PARTIAL"
        note = "Mixed."

    out = {
        "title": "Verify IMM-3 public recheck",
        "verdict": verdict,
        "note": note,
        "continuity_with_published": continuity,
        "file_verdict": payload.get("verdict"),
        "comparisons_match_file": match_file,
        "recomputed_comparisons": comparisons,
        "surprising_improvements": surprises,
        "evidence": payload.get("artifacts"),
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({"verdict": verdict, "continuity": continuity, "surprises": surprises, "note": note}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
