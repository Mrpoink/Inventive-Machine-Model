#!/usr/bin/env python3
"""Verify general-model push gap claims and holes inventory."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_general_model_push.json"),
    )
    args = ap.parse_args()
    exp = root / "public" / "data" / "experiment_general_model_push.json"
    if not args.reuse:
        subprocess.check_call(
            [sys.executable, str(root / "python" / "experiment_general_model_push.py")]
        )
    v = json.loads(exp.read_text())["verdict"]
    checks = {
        "has_four_gaps": all(f"gap{i}" in v for i in range(1, 5)),
        "has_holes_left": isinstance(v.get("holes_left"), list) and len(v["holes_left"]) >= 4,
        "gap1_gates_present": "gates" in v["gap1"] and "rt_ok" in v["gap1"]["gates"],
        "gap2_ablation_keyed": "ablation_zero" in v["gap2"]["gates"],
        "gap3_horizon_keyed": "cos_t4" in v["gap3"]["metrics"],
        "gap4_icl_keyed": "cos_icl_held" in v["gap4"]["metrics"],
        "honest_overall": v["overall"] == "GENERAL_PUSH_MEASURED",
    }
    # Verified means the experiment ran and gates are self-consistent with overall labels
    for i in range(1, 5):
        g = v[f"gap{i}"]
        label = g["overall"]
        gate_ok = all(g["gates"].values())
        if "PASS" in label and not "PARTIAL" in label:
            checks[f"gap{i}_pass_consistent"] = gate_ok
        elif "FAIL" in label:
            checks[f"gap{i}_fail_consistent"] = not gate_ok
        else:
            checks[f"gap{i}_partial_consistent"] = (not gate_ok) and sum(g["gates"].values()) >= 1

    ok = all(checks.values())
    out = {
        "overall": "GENERAL_PUSH_VERIFIED" if ok else "GENERAL_PUSH_VERIFY_FAIL",
        "verified": ok,
        "checks": checks,
        "gap_overalls": {f"gap{i}": v[f"gap{i}"]["overall"] for i in range(1, 5)},
        "n_pass": v["n_pass"],
        "n_partial": v["n_partial"],
        "holes_left": v["holes_left"],
        "key_metrics": {
            "gap1_heldout_gap": v["gap1"]["metrics"].get("heldout_gap_hybrid"),
            "gap2_yhat": v["gap2"]["metrics"].get("acc_yhat"),
            "gap2_rollout": v["gap2"]["metrics"].get("rollout_T3_acc"),
            "gap3_cos_t1": v["gap3"]["metrics"].get("cos_t1"),
            "gap3_cos_t4": v["gap3"]["metrics"].get("cos_t4"),
            "gap4_icl": v["gap4"]["metrics"].get("cos_icl_held"),
            "gap4_middle_held": v["gap4"]["metrics"].get("cos_middle_held"),
        },
    }
    Path(args.out).write_text(json.dumps({"title": "Verify general push", "verdict": out}, indent=2))
    print(json.dumps(out, indent=2))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
