"""Entry point. Set one thread before NumPy so refits can match bitwise."""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import json
from pathlib import Path

from imm_learned_query_cue.model import probe_gradients
from imm_learned_query_cue.protocol import assert_registered, load_gate, run_campaign, run_world

PREREGISTER = Path(
    "/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/docs/learned-query-cue-preregister.md"
)


def _line(name: str, arm: dict) -> str:
    demo = arm["demo_head_accuracy"]
    demo_s = "none" if demo is None else f"{demo:.3f}"
    return (
        f"{name:16} test {arm['correct']:4d}/{arm['n']:<4d} {arm['accuracy']:.3f}"
        f"  train {arm['train_accuracy']:.3f}  margin {arm['mean_margin']:.3f}"
        f"  demo {demo_s}"
    )


def _show(title: str, rec: dict) -> None:
    print(title)
    for name in ("learned_writer", "mark_dropped", "no_writer", "shuffled", "alpha0"):
        print(" ", _line(name, rec[name]))
    loss = rec["final_loss"]
    print(
        f"  loss ce {loss['ce']:.4f} match {loss['match']:.4f} demo {loss['demo_ce']:.4f}"
        f"  prior {rec['constant_prior_accuracy']:.3f}"
        f"  rebuild {rec['pair_rebuild_max_abs']:.2e}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Learned query-cue campaign")
    parser.add_argument("--debug-only", action="store_true")
    parser.add_argument("--official", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--preregister", type=Path, default=PREREGISTER)
    args = parser.parse_args()
    gate = load_gate()
    if args.debug_only:
        gap = probe_gradients(gate)
        print(f"grad_gap {gap:.3e}")
        if gap > 1e-5:
            raise SystemExit("analytic gradients disagree with finite differences")
        seed = int(gate["debug_seed_excluded"])
        canonical = run_world(seed, gate, coupled=False)
        coupled = run_world(seed, gate, coupled=True)
        _show(f"canonical seed {seed}", canonical)
        _show(f"coupled seed {seed}", coupled)
        return
    if args.official:
        if int(gate["debug_seed_excluded"]) in gate["seeds"]:
            raise SystemExit("debug seed is in the scored list")
        digest = assert_registered(gate, args.preregister)
        result = run_campaign(gate, [int(s) for s in gate["seeds"]])
        result["gate_hash"] = digest
        text = json.dumps(result, indent=2, sort_keys=True)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n")
        judge = result["judge"]
        print(judge["verdict"], "winner", judge["winner"], "wilson", f"{judge['wilson_low']:.4f}")
        print("voids", judge["voids"])
        writer = judge["canonical"]["learned_writer"]
        print(
            "canonical",
            f"{writer['correct']}/{writer['n']}",
            f"{writer['accuracy']:.4f}",
            "margin",
            f"{writer['mean_margin']:.4f}",
        )
        return
    raise SystemExit("pass --debug-only or --official")


if __name__ == "__main__":
    main()
