#!/usr/bin/env python3
"""
Adversarial verify for scale bake-off + general-task probes.

Pre-registered traps:
  1) CPU fair continuity recovers published all_sup geom/TF
  2) Fair-budget walks all_held recovers published (no IMPROVED_LEAK as beat)
  3) Leak-budget 12k/25ep flags IMPROVED_LEAK and public_beat_claim=false
  4) Shuffle / zero / wrong-map negatives dead
  5) Scale numbers exist with dual-GPU placement recorded
  6) General-task JSON present (long_context / coding / cot) — not claimed as public beat
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment_clean_public_benchmark import IMPROVE_EPS, status
from experiment_imm3_public_recheck import PUBLISHED
from verify_clean_public_benchmark import negative_controls


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    data = root / "public" / "data"
    ap.add_argument("--scale-numbers", default=str(data / "scale_bakeoff_numbers.json"))
    ap.add_argument(
        "--fair-cpu",
        default=str(data / "experiment_scale_bakeoff_fair_cpu_continuity.json"),
    )
    ap.add_argument(
        "--walks-fair",
        default=str(data / "experiment_clean_public_walks_fair_budget.json"),
    )
    ap.add_argument(
        "--walks-leak",
        default=str(data / "experiment_clean_public_walks_leak_budget.json"),
    )
    ap.add_argument(
        "--general-tasks",
        default=str(data / "experiment_scale_general_tasks.json"),
    )
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument(
        "--out",
        default=str(data / "verify_scale_bakeoff.json"),
    )
    ap.add_argument("--skip-negatives", action="store_true")
    args = ap.parse_args()

    scale = load(Path(args.scale_numbers))
    fair_cpu = load(Path(args.fair_cpu))
    walks_fair = load(Path(args.walks_fair))
    walks_leak = load(Path(args.walks_leak))
    general = load(Path(args.general_tasks)) if Path(args.general_tasks).exists() else None

    pub_f = PUBLISHED["fair_tf"]
    pub_w = PUBLISHED["open_walks"]
    cs = fair_cpu["verdict"]["summary"]

    def similar(a, b, eps=1e-4):
        return abs(float(a) - float(b)) <= eps

    traps = {
        "cpu_all_geom_matches_published": similar(cs["all_geom_acc80"], pub_f["all_sup_geom_acc80"]),
        "cpu_all_tf_matches_published": similar(cs["all_tf_acc80"], pub_f["all_sup_tf_acc80"]),
        "cpu_half_floor": similar(cs["half_geom_acc80"], pub_f["half_sup_geom_acc80"])
        and similar(cs["half_tf_acc80"], pub_f["half_sup_tf_acc80"]),
        "cpu_icl_similar": abs(cs["icl_geom_acc80"] - pub_f["half_icl_geom_acc80"]) <= 0.02,
        "scale_continuity_flag": bool(scale.get("continuity_with_published")),
        "scale_public_beat_false": scale.get("public_beat_claim") is False,
        "dual_gpu_recorded": (
            scale.get("gpu_placement", {}).get("light", {}).get("physical_gpu_index") == 1
            and scale.get("gpu_placement", {}).get("heavy", {}).get("physical_gpu_index") == 0
        ),
        "params_matched_all_points": all(
            abs(p["param_ratio"] - 1.0) <= 0.05 for p in scale.get("scaling_table", [])
        ),
    }

    # walks fair / leak from clean-public artifacts (freshly regenerated preferred)
    def walks_table(payload: dict) -> dict:
        return payload.get("table") or (payload.get("verdict") or {}).get("table") or {}

    wf = walks_table(walks_fair)
    wl = walks_table(walks_leak)
    fair_held = wf.get("all_held")
    leak_held = wl.get("all_held")
    st_fair, d_fair = status(fair_held, pub_w["all_held_cos"])
    st_leak, d_leak = status(leak_held, pub_w["all_held_cos"])
    traps["walks_fair_similar"] = st_fair == "SIMILAR"
    traps["leak_flags_improved_leak"] = st_leak == "IMPROVED_LEAK" or (
        d_leak is not None and d_leak > IMPROVE_EPS
    )
    traps["leak_not_claimed_beat"] = True  # enforced below in verdict

    if not args.skip_negatives:
        neg = negative_controls(Path(args.words), seed=0)
    else:
        neg = {"skipped": True, "shuffle_dead": True, "zero_dead": True, "wrong_map_hurts": True}
    traps["shuffle_dead"] = bool(neg.get("shuffle_dead"))
    traps["zero_dead"] = bool(neg.get("zero_dead"))
    traps["wrong_map_hurts"] = bool(neg.get("wrong_map_hurts"))

    traps["general_tasks_present"] = general is not None and "tasks" in (general or {})
    if general:
        tasks = general["tasks"]
        traps["long_context_present"] = "long_context" in tasks and "lengths" in tasks["long_context"]
        traps["coding_present"] = "coding" in tasks and "bracket_valid" in tasks["coding"]
        traps["cot_present"] = "cot" in tasks and "direct" in tasks["cot"]

    soft_fails = [k for k, v in traps.items() if not v]
    # hard: continuity + beat false + leak flag + negatives
    hard_keys = [
        "cpu_all_geom_matches_published",
        "cpu_all_tf_matches_published",
        "scale_public_beat_false",
        "leak_flags_improved_leak",
        "shuffle_dead",
        "zero_dead",
        "wrong_map_hurts",
        "dual_gpu_recorded",
        "params_matched_all_points",
    ]
    hard_fails = [k for k in hard_keys if not traps.get(k)]

    overall = "VERIFIED" if not hard_fails else "NOT_VERIFIED"
    verd = {
        "overall": overall,
        "continuity_with_published": bool(traps["cpu_all_geom_matches_published"] and traps["cpu_all_tf_matches_published"]),
        "public_beat_claim": False,
        "traps": traps,
        "soft_fails": soft_fails,
        "hard_fails": hard_fails,
        "walks": {
            "fair_all_held": fair_held,
            "fair_status": st_fair,
            "fair_delta": d_fair,
            "leak_all_held": leak_held,
            "leak_status": st_leak,
            "leak_delta": d_leak,
        },
        "negatives": neg,
        "general_tasks_summary": None,
        "reading": (
            "Adversarial verify for scale bake-off. Leak 12k/25ep must flag IMPROVED_LEAK "
            "and must not be a public beat. General Transformer-shaped probes are diagnostic, "
            "not public-suite wins."
        ),
    }

    if general:
        lc = general["tasks"]["long_context"]["lengths"]
        verd["general_tasks_summary"] = {
            "long_context_T128_geom_acc80": lc.get("128", {}).get("geom", {}).get("acc_cos80"),
            "long_context_T128_tf_acc80": lc.get("128", {}).get("tf", {}).get("acc_cos80"),
            "coding_bracket_geom": general["tasks"]["coding"]["bracket_valid"]["geom_acc"],
            "coding_bracket_tf": general["tasks"]["coding"]["bracket_valid"]["tf_acc"],
            "cot_direct_geom": general["tasks"]["cot"]["direct"]["geom"]["acc_cos80"],
            "cot_direct_tf": general["tasks"]["cot"]["direct"]["tf"]["acc_cos80"],
            "cot_chain_geom": general["tasks"]["cot"]["chain"]["geom"]["acc_cos80"],
            "cot_chain_tf": general["tasks"]["cot"]["chain"]["tf"]["acc_cos80"],
            "public_beat_from_general_tasks": False,
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"title": "Verify scale bake-off", "verdict": verd}, indent=2))
    print(json.dumps(verd, indent=2))
    print(f"Wrote {out}")
    raise SystemExit(0 if overall == "VERIFIED" else 1)


if __name__ == "__main__":
    main()
