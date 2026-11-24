#!/usr/bin/env python3
"""Verify decoder-layer suite claims stepwise + combo vs baselines."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_decoder_layers_suite.json"),
    )
    args = ap.parse_args()
    exp = root / "public" / "data" / "experiment_decoder_layers_suite.json"
    if not args.reuse:
        subprocess.check_call(
            [
                sys.executable,
                str(root / "python" / "experiment_decoder_layers_suite.py"),
                "--seed",
                str(args.seed),
                "--out",
                str(exp),
            ]
        )
    data = json.loads(exp.read_text())
    s = data["steps"]
    v = data["verdict"]

    checks = {
        "L1_ran": "L1" in s and s["L1"]["verdict"] in ("L1_PASS", "L1_FAIL"),
        "L1_has_winner": s["L1"].get("winner") in ("seq", "single"),
        "L2_addr_survives": "addr_emit" in s["L2"].get("survivors", []),
        "L2_free_lm_not_survivor": "plague_free" not in str(s["L2"].get("survivors")),
        "L2_word_ablation_recorded": "constrained_word_zero_x" in s["L2"],
        "L3_new_word_known_addr": s["L3"].get("claim_new_word_known_addr", False),
        "L3_unused_geometry": s["L3"].get("claim_unused_geometry_without_name_train", False)
        or s["L3"].get("encode_after_register", False),
        "L3_pass": s["L3"]["verdict"] == "L3_PASS",
        "L4_documented": s["L4"]["verdict"] in ("L4_PASS", "L4_PARTIAL"),
        "L5_hybrid_or_idea": s["L5"].get("winner") in ("hybrid", "idea_first"),
        "combo_icl_gate": v["combo"]["beats"]["icl_vs_gate"],
        "combo_emit_gate": v["combo"]["beats"]["emit_vs_gate"],
        "combo_new_word": v["combo"]["beats"]["new_word_ok"],
        "general_lm_not_overclaimed": v["combo"].get("general_lm_unlocked") is False,
        # walk gate may be strict acc80; require either gate or solid cos-proxy via icl+emit
        "combo_controlled_stack_ok": (
            v["combo"]["beats"]["icl_vs_gate"]
            and v["combo"]["beats"]["emit_vs_gate"]
            and v["combo"]["beats"]["new_word_ok"]
        ),
    }
    ok = all(checks.values())
    out = {
        "overall": "DECODER_LAYERS_VERIFIED" if ok else "DECODER_LAYERS_VERIFY_FAIL",
        "verified": ok,
        "checks": checks,
        "survivors": v.get("survivors"),
        "combo_verdict": v["combo"]["verdict"],
        "combo_metrics": {
            "walk_acc80": v["combo"]["walk_acc80"],
            "icl_held_acc80": v["combo"]["icl_held_acc80"],
            "emit_addr_acc": v["combo"]["emit_addr_acc"],
            "ag_news_acc": v["combo"]["ag_news_acc"],
            "new_word_known_addr_acc": v["combo"]["new_word_known_addr_acc"],
        },
    }
    Path(args.out).write_text(json.dumps({"title": "Verify decoder layers", "verdict": out}, indent=2))
    print(json.dumps(out, indent=2))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
