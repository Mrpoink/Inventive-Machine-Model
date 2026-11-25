#!/usr/bin/env python3
"""Verify stack payload honesty."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment_hole_campaign_public import eval_mech, find_artifacts, load


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument(
        "--exp",
        default=str(root / "public" / "data" / "experiment_hole_campaign_stack.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_hole_campaign_stack.json"),
    )
    args = ap.parse_args()
    payload = json.loads(Path(args.exp).read_text())
    fair_p, walks_p, walks_fair_p, leak_p = find_artifacts(root)
    pub = eval_mech(
        "fair_budget_walks",
        load(fair_p),
        load(walks_p),
        load(walks_fair_p) if walks_fair_p.exists() else None,
        load(leak_p) if leak_p.exists() else None,
    )
    traps = {
        "no_beat": payload.get("public_beat_claim") is False,
        "not_general_model": payload.get("is_general_model") is False,
        "naming_none_matches": payload["winners"]["naming"] is None
        and payload["holes_scorecard"]["open_naming"] == "FAIL",
        "query_none_matches": payload["winners"]["query_k"] is None
        and payload["holes_scorecard"]["query_only_open_k"] == "FAIL",
        "public_winner_still_pass": pub["verdict"] == "PASS",
        "overall_fail_if_remaining": (
            payload["overall"] == "FAIL" if payload["remaining_holes"] else payload["overall"] == "PASS"
        ),
    }
    out = {
        "title": "Verify hole campaign stack",
        "verdict": "VERIFIED" if all(traps.values()) else "NOT_VERIFIED",
        "traps": traps,
        "payload_overall": payload["overall"],
        "winners": payload["winners"],
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
