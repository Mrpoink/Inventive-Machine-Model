#!/usr/bin/env python3
"""
Hole campaign Step 4 — stack winners into one model and verify.

Available winners from Steps 1–3:
  naming:   NONE
  query_k:  NONE
  public:   fair_budget_walks

Stack = VERIFIED spine + ICL open-k (gauge PASS, not query-only) + fair_budget_walks
public protocol. Confirm remaining holes still FAIL; no false beat; μ/σ frozen.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment_hole_campaign_public import eval_mech, find_artifacts, load
from experiment_imm3_public_recheck import PUBLISHED


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument(
        "--naming",
        default=str(root / "public" / "data" / "experiment_hole_campaign_naming.json"),
    )
    ap.add_argument(
        "--query-k",
        default=str(root / "public" / "data" / "experiment_hole_campaign_query_k.json"),
    )
    ap.add_argument(
        "--public",
        default=str(root / "public" / "data" / "experiment_hole_campaign_public.json"),
    )
    ap.add_argument(
        "--gauge",
        default=str(root / "public" / "data" / "experiment_general_model_hole_gauge.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_hole_campaign_stack.json"),
    )
    args = ap.parse_args()

    naming = json.loads(Path(args.naming).read_text())
    query = json.loads(Path(args.query_k).read_text())
    public = json.loads(Path(args.public).read_text())
    gauge = json.loads(Path(args.gauge).read_text()) if Path(args.gauge).exists() else {}

    winners = {
        "naming": naming.get("winner"),
        "query_k": query.get("winner"),
        "public": public.get("winner"),
    }

    # Re-verify public winner in stack
    fair_p, walks_p, walks_fair_p, leak_p = find_artifacts(root)
    fair = load(fair_p)
    walks = load(walks_p)
    walks_fair = load(walks_fair_p) if walks_fair_p and walks_fair_p.exists() else None
    leak = load(leak_p) if leak_p and leak_p.exists() else None
    pub_stack = eval_mech("fair_budget_walks", fair, walks, walks_fair, leak)

    gauge_holes = (gauge.get("judgment") or {}).get("holes") or {}
    icl_open_k = gauge_holes.get("open_law_k", {}).get("verdict")
    free_roll = gauge_holes.get("free_rollout", {}).get("verdict")
    query_only = (
        gauge_holes.get("open_law_k", {}).get("headline", {}).get("query_only_k_acc")
        if gauge_holes
        else None
    )

    stacked = {
        "spine": ["frozen_shared_sigma", "pooled_mu_birth", "law_rebuild_emit"],
        "include": {
            "icl_open_k_from_gauge": icl_open_k,
            "free_rollout_from_gauge": free_roll,
            "public_protocol": winners["public"],
            "naming_mechanism": winners["naming"],
            "query_only_mechanism": winners["query_k"],
        },
        "public_stack_check": pub_stack,
    }

    remaining = []
    if winners["naming"] is None:
        remaining.append("open_naming")
    if winners["query_k"] is None:
        remaining.append("query_only_open_k")
    # public winner closes the *protocol* hole if PASS
    public_closed = winners["public"] is not None and public["results"][winners["public"]]["verdict"] == "PASS"

    holes_scorecard = {
        "open_naming": "FAIL" if winners["naming"] is None else "PASS",
        "query_only_open_k": "FAIL" if winners["query_k"] is None else "PASS",
        "public_continuity_protocol": "PASS" if public_closed else "FAIL",
        "icl_open_k_gauge": icl_open_k or "UNKNOWN",
        "free_rollout_gauge": free_roll or "UNKNOWN",
    }

    closed = sum(1 for k in ("open_naming", "query_only_open_k", "public_continuity_protocol") if holes_scorecard[k] == "PASS")
    overall = "PASS" if closed == 3 else "FAIL"
    beat = bool(pub_stack.get("public_beat_claim"))
    assert beat is False

    payload = {
        "title": "Hole campaign stack verify",
        "winners": winners,
        "stacked": stacked,
        "holes_scorecard": holes_scorecard,
        "holes_closed": closed,
        "holes_total": 3,
        "overall": overall,
        "remaining_holes": remaining,
        "public_beat_claim": False,
        "is_general_model": False,
        "note": (
            "Only public protocol winner available. Naming + query-only still open. "
            "ICL open-k from gauge is NOT a query-only win. No beat claim."
        ),
        "published_reference": {
            "walks_all_held": PUBLISHED["open_walks"]["all_held_cos"],
            "fair_all_geom": PUBLISHED["fair_tf"]["all_sup_geom_acc80"],
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(json.dumps({k: payload[k] for k in ("overall", "winners", "holes_scorecard", "remaining_holes", "public_beat_claim")}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
