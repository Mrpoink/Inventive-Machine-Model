#!/usr/bin/env python3
"""Adversarial verify public continuity campaign."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment_hole_campaign_public import MECHS, eval_mech, find_artifacts, load


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument(
        "--exp",
        default=str(root / "public" / "data" / "experiment_hole_campaign_public.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_hole_campaign_public.json"),
    )
    args = ap.parse_args()
    payload = json.loads(Path(args.exp).read_text())
    fair_p, walks_p, walks_fair_p, leak_p = find_artifacts(root)
    fair = load(fair_p)
    walks = load(walks_p)
    walks_fair = load(walks_fair_p) if walks_fair_p and walks_fair_p.exists() else None
    leak = load(leak_p) if leak_p and leak_p.exists() else None

    recompute = {m: eval_mech(m, fair, walks, walks_fair, leak) for m in MECHS}
    match = all(recompute[m]["verdict"] == payload["results"][m]["verdict"] for m in MECHS)

    traps = {
        "judgment_recompute_match": match,
        "matched_published_rerun_fails": recompute["matched_published_rerun"]["verdict"] == "FAIL",
        "raw_leak_still_flagged": "walks_all_held_cos"
        in recompute["matched_published_rerun"]["improved_leak_flags"],
        "no_beat_anywhere": all(not recompute[m]["public_beat_claim"] for m in MECHS),
        "winner_consistent": payload.get("winner") is None
        or payload["results"][payload["winner"]]["verdict"] == "PASS",
    }
    out = {
        "title": "Verify hole campaign public",
        "verdict": "VERIFIED" if all(traps.values()) else "NOT_VERIFIED",
        "traps": traps,
        "recompute_verdicts": {m: recompute[m]["verdict"] for m in MECHS},
        "winner": payload.get("winner"),
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
