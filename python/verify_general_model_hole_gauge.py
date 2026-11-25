#!/usr/bin/env python3
"""Adversarial verify general-model hole gauge: recompute gates; fresh seed; traps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from experiment_general_model_hole_gauge import (
    FREE_GATES,
    NAMING_GATES,
    OPEN_K_GATES,
    check_gate,
    judge,
    load_public_continuity,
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
    ap.add_argument("--n-per-law", type=int, default=400)
    ap.add_argument("--n-train-chooser", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=512)
    ap.add_argument("--epochs-chooser", type=int, default=25)
    ap.add_argument("--epochs-emit", type=int, default=30)
    ap.add_argument(
        "--exp",
        default=str(root / "public" / "data" / "experiment_general_model_hole_gauge.json"),
    )
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "verify_general_model_hole_gauge.json"),
    )
    args = ap.parse_args()
    payload = json.loads(Path(args.exp).read_text())
    public = load_public_continuity(root)
    recomputed = judge(payload["runs"], public)

    # Gate table source integrity
    src_ok = True
    for name, (arm, metric, op, thr) in {**OPEN_K_GATES, **NAMING_GATES, **FREE_GATES}.items():
        meta = payload["pre_registered_gates"].get(name)
        if meta is None or meta["arm"] != arm or meta["metric"] != metric or meta["op"] != op or meta["thr"] != thr:
            src_ok = False

    match = recomputed["overall"] == payload["judgment"]["overall"]
    hole_match = all(
        recomputed["holes"][h]["verdict"] == payload["judgment"]["holes"][h]["verdict"]
        for h in ("open_law_k", "open_naming", "public_continuity", "free_rollout")
    )

    ns = SimpleNamespace(
        words=args.words,
        n_vocab=args.n_vocab,
        n_cabinets=args.n_cabinets,
        n_slots=args.n_slots,
        d=args.d,
        n_per_law=args.n_per_law,
        n_train_chooser=args.n_train_chooser,
        n_eval=args.n_eval,
        epochs_chooser=args.epochs_chooser,
        epochs_emit=args.epochs_emit,
    )
    device = pick_device()
    fresh = run_seed(args.fresh_seed, ns, device)
    fm = fresh["metrics"]
    fresh_open = score_gates(OPEN_K_GATES, {"oracle": fm["oracle"], "open": fm["open"]})
    fresh_naming = score_gates(NAMING_GATES, {"naming": fm["naming"]})
    fresh_free = score_gates(FREE_GATES, {"free": fm["free"]})

    traps = {
        "gates_source_intact": src_ok,
        "judgment_recompute_match": match and hole_match,
        "mu_sigma_frozen": bool(fm["mu_sigma_frozen"]),
        "oracle_spine_alive": fm["oracle"]["t1_addr"] >= 0.90,
        "open_zero_dies": fm["open"]["zero_addr"] <= 0.08,
        "open_shuffle_dies": fm["open"]["shuffle_addr"] <= 0.20,
        "naming_shuffle_dies": fm["naming"]["shuffle_trap"] <= 0.15
        if fm["naming"]["shuffle_trap"] == fm["naming"]["shuffle_trap"]
        else False,
        "no_public_beat_without_clean": (not payload.get("public_beat_claim"))
        or (
            bool(payload.get("continuity_with_published"))
            and not payload.get("improved_leak_flags")
        ),
        "fresh_collapse_reported": fm["free"]["collapse_t"] == fm["free"]["collapse_t"],
        "public_leak_flag_honest": (
            ("walks_all_held_cos" in public.get("improved_leak_flags", []))
            or public.get("status") == "PASS"
            or not public.get("continuity_with_published")
        ),
    }

    # Fresh does not need to close holes — it must remain honest (oracle alive, traps die)
    fresh_honest = (
        traps["mu_sigma_frozen"]
        and traps["oracle_spine_alive"]
        and traps["open_zero_dies"]
        and traps["open_shuffle_dies"]
        and traps["no_public_beat_without_clean"]
    )

    verify_ok = all(traps.values()) and fresh_honest and src_ok and match and hole_match
    out = {
        "title": "Verify general-model hole gauge",
        "verdict": "VERIFIED" if verify_ok else "NOT_VERIFIED",
        "note": (
            "Verify checks honesty of the gauge (recompute, traps, no false beat), "
            "not that holes are closed."
        ),
        "traps": traps,
        "fresh_seed": args.fresh_seed,
        "fresh_hole_verdicts": {
            "open_law_k": "PASS" if all(g["pass"] for g in fresh_open.values()) else "FAIL",
            "open_naming": "PASS" if all(g["pass"] for g in fresh_naming.values()) else "FAIL",
            "free_rollout": "PASS" if all(g["pass"] for g in fresh_free.values()) else "FAIL",
        },
        "fresh_headlines": {
            "oracle_t1": fm["oracle"]["t1_addr"],
            "open_t1": fm["open"]["t1_addr"],
            "open_t4": fm["open"]["t4_addr"],
            "k_acc": fm["open"]["k_acc"],
            "held_soft": fm["naming"]["held_out_soft_word"],
            "collapse_t": fm["free"]["collapse_t"],
        },
        "recomputed_overall": recomputed["overall"],
        "payload_overall": payload["judgment"]["overall"],
        "public": {
            "continuity": public["continuity_with_published"],
            "leaks": public["improved_leak_flags"],
            "beat": public["public_beat_claim"],
            "status": public["status"],
        },
        "device": str(device),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("verdict", "traps", "fresh_hole_verdicts", "fresh_headlines", "public")}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
