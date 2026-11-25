#!/usr/bin/env python3
"""
Adversarial: is walks all_held +0.017 a LEAK, REAL_NOISE, REAL_SIGNAL, or UNRESOLVED?

Attacks from adversarial-leak-brief.md:
  1) Recompute deltas; confirm only walks_all_held exceeds improve eps
  2) Fresh open-walks rerun (published budget) — does +0.017 reproduce?
  3) Ablate: fair-budget (10k/20ep), seed offset, shuffle y, wrong wordlist, reduced vocab
  4) Code-path note: fair emb_cos bit-matches published walks held
  5) Birth gates: recompute + fresh seed
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from experiment_english_law_bank_nplus1_birth import GATES as BIRTH_GATES
from experiment_english_law_bank_nplus1_birth import check_gate, judge as judge_birth
from experiment_english_law_bank_nplus1_birth import pick_device, run_seed
from experiment_imm3_public_recheck import PUBLISHED

IMPROVE_EPS = 0.01


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def walks_table(payload: dict) -> dict:
    v = payload.get("verdict") or payload
    return v.get("table") or {}


def run_walks(py: str, root: Path, out: Path, **kwargs) -> dict:
    cmd = [
        py,
        str(root / "python" / "experiment_open_english_walks_compare.py"),
        "--out",
        str(out),
    ]
    for k, v in kwargs.items():
        cmd.extend([f"--{k.replace('_', '-')}", str(v)])
    print("RUN", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)
    return load(out)


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "adversarial_verify_walks_all_held_leak.json"),
    )
    ap.add_argument("--n-seeds", type=int, default=2)
    args = ap.parse_args()
    t0 = time.time()
    py = sys.executable
    data = root / "public" / "data"

    # --- Attack 1: recompute deltas ---
    suite = load(data / "experiment_public_law_bank_nplus1.json")
    pub_w = PUBLISHED["open_walks"]
    pub_f = PUBLISHED["fair_tf"]
    comparisons = suite["comparisons"]
    only_walks_flagged = [
        c for c in comparisons if c["status"] == "IMPROVED_LEAK?"
    ]
    attack1 = {
        "comparisons": comparisons,
        "only_improved_leak_metrics": [c["metric"] for c in only_walks_flagged],
        "only_walks_all_held_flagged": only_walks_flagged == [
            c for c in comparisons if c["metric"] == "walks_all_held_cos"
        ]
        and len(only_walks_flagged) == 1,
        "walks_all_held_delta": next(
            c["delta"] for c in comparisons if c["metric"] == "walks_all_held_cos"
        ),
        "improve_eps": IMPROVE_EPS,
    }

    # Bit-match clue: fair geom emb_cos == published walks held per seed
    fair_pub = load(data / "experiment_fair_tf_benchmark.published.json")
    walks_pub = load(data / "experiment_open_english_walks_compare.published.json")
    fair_emb = [r["all_sup"]["geom"]["emb_cos"] for r in fair_pub["runs"]]
    walks_held = [r["results"]["all_walks"]["held_cos"] for r in walks_pub["runs"]]
    attack4 = {
        "fair_published_all_geom_emb_cos": fair_emb,
        "walks_published_all_held_cos": walks_held,
        "fair_emb_cos_bitmatch_walks_held": fair_emb == walks_held,
        "note": (
            "Published walks all_held per-seed floats are bit-identical to fair TF "
            "all_sup.geom.emb_cos, despite documented walks budget (12k/25ep) vs "
            "fair (10k/20ep). Suggests published walks headline was shared with / "
            "derived from the fair geom arm, or an older aligned run."
        ),
        "walks_code_still_defaults": {
            "n_train": 12000,
            "n_test": 3000,
            "epochs": 25,
            "words": "/tmp/words_alpha.txt",
            "words_20k_preferred_if_present": True,
        },
    }

    bw = pub_w["budget"]
    words = bw["words"]

    # --- Attack 2: fresh published-budget walks ---
    fresh_pub = run_walks(
        py,
        root,
        data / "adversarial_walks_fresh_published_budget.json",
        n_seeds=args.n_seeds,
        n_vocab=bw["n_vocab"],
        n_cabinets=bw["n_cabinets"],
        n_slots=bw["n_slots"],
        d=bw["d"],
        n_walks=bw["n_walks"],
        n_train=bw["n_train"],
        n_test=bw["n_test"],
        epochs=bw["epochs"],
        words=words,
    )
    fresh_all = walks_table(fresh_pub)["all_held"]
    prior_rerun_all = walks_table(load(data / "experiment_public_open_walks_rerun.json"))[
        "all_held"
    ]
    attack2 = {
        "fresh_all_held": fresh_all,
        "prior_public_rerun_all_held": prior_rerun_all,
        "published_all_held": pub_w["all_held_cos"],
        "delta_vs_published": round(fresh_all - pub_w["all_held_cos"], 4),
        "matches_prior_rerun": abs(fresh_all - prior_rerun_all) < 1e-9,
        "bump_reproduces": (fresh_all - pub_w["all_held_cos"]) > IMPROVE_EPS,
    }

    # --- Attack 3: ablations ---
    # 3a fair budget (10k train / 20 epochs) — hypothesis: recovers published ~0.873
    fair_budget_walks = run_walks(
        py,
        root,
        data / "adversarial_walks_fair_budget.json",
        n_seeds=args.n_seeds,
        n_vocab=20000,
        n_cabinets=256,
        n_slots=16,
        d=64,
        n_walks=8,
        n_train=10000,
        n_test=2500,
        epochs=20,
        words=words,
    )
    fair_budget_all = walks_table(fair_budget_walks)["all_held"]

    # 3b seed offset (seeds 2,3 via running with n_seeds=2 but we need offset —
    #    use a one-off: call with modified by running seeds 0..1 is default;
    #    instead reduce and use env — simplest: run n_seeds=4 and take seeds 2,3 mean from file if written
    #    Script only runs range(n_seeds). Run n_seeds=4 and average last two.
    seed_swap = run_walks(
        py,
        root,
        data / "adversarial_walks_seeds_0to3.json",
        n_seeds=4,
        n_vocab=bw["n_vocab"],
        n_cabinets=bw["n_cabinets"],
        n_slots=bw["n_slots"],
        d=bw["d"],
        n_walks=bw["n_walks"],
        n_train=bw["n_train"],
        n_test=bw["n_test"],
        epochs=bw["epochs"],
        words=words,
    )
    seed_held = [r["results"]["all_walks"]["held_cos"] for r in seed_swap["runs"]]
    seed01 = float(sum(seed_held[:2]) / 2)
    seed23 = float(sum(seed_held[2:]) / 2)

    # 3c reduced vocab
    reduced = run_walks(
        py,
        root,
        data / "adversarial_walks_reduced_vocab.json",
        n_seeds=args.n_seeds,
        n_vocab=8000,
        n_cabinets=256,
        n_slots=16,
        d=64,
        n_walks=8,
        n_train=bw["n_train"],
        n_test=bw["n_test"],
        epochs=bw["epochs"],
        words=words,
    )
    reduced_all = walks_table(reduced)["all_held"]

    # 3d wrong wordlist: empty-ish custom list if exists, else /tmp/words_alpha with tiny vocab
    # Create a scrambled wordlist copy
    wrong_path = Path("/tmp/words_alpha_scrambled_for_leak_test.txt")
    alpha = Path(words).read_text().splitlines()
    wrong_path.write_text("\n".join(reversed(alpha)) + "\n")
    # Without words_20k preference confound: temporarily the builder still prefers words_20k!
    # Ablate by renaming words_20k aside during this run.
    words_20k = Path("/tmp/words_20k.txt")
    words_20k_bak = Path("/tmp/words_20k.txt.leak_bak")
    moved_20k = False
    if words_20k.exists():
        words_20k.rename(words_20k_bak)
        moved_20k = True
    try:
        no_20k = run_walks(
            py,
            root,
            data / "adversarial_walks_no_words20k.json",
            n_seeds=args.n_seeds,
            n_vocab=bw["n_vocab"],
            n_cabinets=bw["n_cabinets"],
            n_slots=bw["n_slots"],
            d=bw["d"],
            n_walks=bw["n_walks"],
            n_train=bw["n_train"],
            n_test=bw["n_test"],
            epochs=bw["epochs"],
            words=words,
        )
        no_20k_all = walks_table(no_20k)["all_held"]
        wrong_wl = run_walks(
            py,
            root,
            data / "adversarial_walks_scrambled_wordlist.json",
            n_seeds=args.n_seeds,
            n_vocab=bw["n_vocab"],
            n_cabinets=bw["n_cabinets"],
            n_slots=bw["n_slots"],
            d=bw["d"],
            n_walks=bw["n_walks"],
            n_train=bw["n_train"],
            n_test=bw["n_test"],
            epochs=bw["epochs"],
            words=str(wrong_path),
        )
        wrong_all = walks_table(wrong_wl)["all_held"]
    finally:
        if moved_20k and words_20k_bak.exists():
            words_20k_bak.rename(words_20k)

    # 3e shuffle control already in walks harness (shuffle_dead) — read from fresh_pub
    shuffle_dead = walks_table(fresh_pub).get("shuffle_dead")

    attack3 = {
        "fair_budget_10k_20ep_all_held": fair_budget_all,
        "fair_budget_delta_vs_published": round(fair_budget_all - pub_w["all_held_cos"], 4),
        "fair_budget_recovers_published": abs(fair_budget_all - pub_w["all_held_cos"]) < IMPROVE_EPS,
        "seed01_mean_all_held": seed01,
        "seed23_mean_all_held": seed23,
        "seed23_still_above_published": (seed23 - pub_w["all_held_cos"]) > IMPROVE_EPS,
        "reduced_vocab_8k_all_held": reduced_all,
        "no_words20k_all_held": no_20k_all,
        "no_words20k_delta_vs_fresh_pub_budget": round(no_20k_all - fresh_all, 4),
        "scrambled_wordlist_all_held": wrong_all,
        "shuffle_dead_from_fresh": shuffle_dead,
        "shuffle_dead_collapsed": shuffle_dead is not None and shuffle_dead < 0.15,
    }

    # --- Attack 5: birth gates ---
    birth = load(data / "experiment_public_law_bank_nplus1_birth.json")
    birth_re = judge_birth([r["metrics"] for r in birth["runs"]])
    device = pick_device()
    ns = SimpleNamespace(
        words=birth["budget"]["words"],
        n_vocab=birth["budget"]["n_vocab"],
        n_cabinets=birth["budget"]["n_cabinets"],
        n_slots=birth["budget"]["n_slots"],
        d=birth["budget"]["d"],
        n_train_dist=2000,
        n_eval=512,
        n_far=64,
        n_per_law=400,
        epochs=birth["budget"]["epochs"],
    )
    fresh_birth = run_seed(3, ns, device)  # fresh seed not used in suite (0,1) or verify (2)
    fresh_birth_ok = all(
        check_gate(op, fresh_birth["metrics"][arm][key], thr)
        for _, (arm, key, op, thr) in BIRTH_GATES.items()
    )
    if (
        fresh_birth["metrics"]["birth"]["spawned_plus1_addr"]
        - fresh_birth["metrics"]["free"]["spawned_plus1_addr"]
        < 0.40
    ):
        fresh_birth_ok = False
    attack5 = {
        "birth_recomputed_verdict": birth_re["verdict"],
        "fresh_seed": 3,
        "fresh_birth_ok": fresh_birth_ok,
        "fresh_spawned_cab_used": fresh_birth["metrics"]["birth"]["spawned_cab_used"],
        "fresh_free": fresh_birth["metrics"]["free"]["spawned_plus1_addr"],
        "independent_of_walks_bump": birth_re["verdict"] == "VERIFIED" and fresh_birth_ok,
    }

    # --- Verdict rule ---
    # If fair-budget recovers published → published walks headline was fair-aligned;
    # documented 12k/25ep rerun is higher → ARTIFACT/LEAK vs published comparison framing.
    # If bump reproduces on published budget and also under seed swap → not random noise,
    # but still not a "signal" win if tied to harness/budget mismatch with published floats.
    if (
        attack1["only_walks_all_held_flagged"]
        and attack2["bump_reproduces"]
        and attack2["matches_prior_rerun"]
        and attack3["fair_budget_recovers_published"]
        and attack4["fair_emb_cos_bitmatch_walks_held"]
    ):
        verdict = "LEAK"
        cause = (
            "Published walks all_held bit-matches fair TF geom emb_cos; "
            "12k/25ep rerun stably ~+0.017 while fair-budget (10k/20ep) recovers published — "
            "comparison leak/artifact, not a real beat."
        )
    elif attack2["bump_reproduces"] and attack3["seed23_still_above_published"] and not attack3[
        "fair_budget_recovers_published"
    ]:
        if abs(seed23 - seed01) < 0.01:
            verdict = "REAL_SIGNAL"
            cause = "Bump stable across seeds and not explained by fair-budget recovery."
        else:
            verdict = "REAL_NOISE"
            cause = "Bump present but seed-sensitive."
    elif not attack2["bump_reproduces"]:
        verdict = "REAL_NOISE"
        cause = "Bump did not reproduce on fresh published-budget rerun."
    else:
        verdict = "UNRESOLVED"
        cause = "Attacks disagree; need more isolation."

    # Still no beat claim
    public_beat_claim = False

    payload = {
        "title": "Adversarial verify walks all_held +0.017 leak",
        "verdict": verdict,
        "cause": cause,
        "public_beat_claim": public_beat_claim,
        "attack1_recompute_deltas": attack1,
        "attack2_fresh_published_budget": attack2,
        "attack3_ablations": attack3,
        "attack4_code_path": attack4,
        "attack5_birth": attack5,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(json.dumps({"verdict": verdict, "cause": cause, "attack2": attack2, "attack3_fair_budget": fair_budget_all, "attack5": attack5["birth_recomputed_verdict"]}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
