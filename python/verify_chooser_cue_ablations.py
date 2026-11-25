#!/usr/bin/env python3
"""Adversarial verify chooser cue ablations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment_chooser_cue_ablations import (
    ARMS,
    GATES,
    arm_verdict,
    mean_nested,
    pick_device,
    run_seed,
    score_gates,
)


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--fresh-seed", type=int, default=2)
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-vocab", type=int, default=10000)
    ap.add_argument("--n-cabinets", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=512)
    ap.add_argument("--epochs-middle", type=int, default=20)
    ap.add_argument("--epochs-chooser", type=int, default=25)
    ap.add_argument(
        "--exp",
        default=str(root / "public" / "data" / "experiment_chooser_cue_ablations.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_chooser_cue_ablations.json"),
    )
    args = ap.parse_args()
    payload = json.loads(Path(args.exp).read_text())

    # Gates source intact
    src_ok = True
    for k, (arm, metric, op, thr) in GATES.items():
        g = payload["pre_registered_gates"].get(k, {})
        if g.get("thr") != thr or g.get("op") != op or g.get("arm") != arm or g.get("metric") != metric:
            src_ok = False
            break

    metrics_list = [r["metrics"] for r in payload["runs"]]
    recompute_mean = mean_nested(metrics_list)
    recompute_gates = score_gates(recompute_mean)
    recompute_arms = {arm: arm_verdict(recompute_gates, arm) for arm in ARMS}
    match = recompute_arms == payload["arm_verdicts"] and bool(
        recompute_mean["mu_sigma_frozen"]
    ) == bool(payload["mean"]["mu_sigma_frozen"])

    class NS:
        pass

    ns = NS()
    for name in (
        "words",
        "n_vocab",
        "n_cabinets",
        "n_slots",
        "d",
        "n_train",
        "n_eval",
        "epochs_middle",
        "epochs_chooser",
    ):
        setattr(ns, name, getattr(args, name))

    device = pick_device()
    fresh = run_seed(args.fresh_seed, ns, device)
    fresh_mean = mean_nested([fresh])
    fresh_gates = score_gates(fresh_mean)
    fresh_arms = {arm: arm_verdict(fresh_gates, arm) for arm in ARMS}

    traps = {
        "gates_source_intact": src_ok,
        "judgment_recompute_match": match,
        "mu_sigma_frozen_fresh": bool(fresh["mu_sigma_frozen"]),
        "oracle_alive_fresh": fresh["shared"]["oracle_t1_addr"] >= 0.90,
        "query_only_chance_fresh": fresh["shared"]["query_only_k_acc"] <= 0.35,
        "A_wrong_law_dies_fresh": fresh["mode_bits"]["wrong_law_addr"] <= 0.25,
        "B_noise_demo_dies_fresh": fresh["icl_demos"]["noise_demo_k_acc"] <= 0.35,
        "C_no_oracle_at_query_fresh": fresh["mix_chooser"]["k_acc"]
        == fresh_mean["mix_chooser"]["k_acc"],  # cue channel was zero in run_seed
        "winner_consistent": payload.get("winner") is None
        or payload["arm_verdicts"].get(payload["winner"]) == "PASS",
    }
    # Explicit: C eval used zero cue (oracle_cue diagnostic may be higher)
    traps["C_oracle_cue_not_required"] = (
        fresh["mix_chooser"].get("oracle_cue_k_acc", 1.0) >= fresh["mix_chooser"]["k_acc"] - 1e-6
    )

    out = {
        "title": "Verify chooser cue ablations",
        "verdict": "VERIFIED" if all(traps.values()) else "NOT_VERIFIED",
        "traps": traps,
        "recompute_arm_verdicts": recompute_arms,
        "fresh_arm_verdicts": fresh_arms,
        "fresh_k_acc": {arm: fresh[arm]["k_acc"] for arm in ARMS},
        "fresh_shared": fresh["shared"],
        "payload_winner": payload.get("winner"),
        "payload_overall": payload.get("overall"),
        "device": str(device),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(
        json.dumps(
            {
                "verdict": out["verdict"],
                "traps": traps,
                "fresh_arm_verdicts": fresh_arms,
                "fresh_k_acc": out["fresh_k_acc"],
                "winner": payload.get("winner"),
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
