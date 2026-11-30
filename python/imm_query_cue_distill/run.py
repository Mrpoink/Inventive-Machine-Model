"""Run the pre-registered query-cue distill experiment.

    python -m imm_query_cue_distill.run [--seeds 0 1 2 3 7] [--out results/numbers.json]

(run from the python/ directory)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from .head import QueryOnlyChooser, logits_for, train_head
from .teacher import mean_entropy, rebuild_residuals, soft_targets, teacher_argmax
from .world import (
    N_LAWS, N_SLOTS, TEST_REPS, TRAIN_REPS, Pairs, build_world, make_pairs, make_slot_assign,
)

HERE = Path(__file__).parent
CHANCE = 1.0 / N_LAWS
GATE = json.loads((HERE / "gate.json").read_text())
GATE_HASH = hashlib.sha256((HERE / "gate.json").read_bytes()).hexdigest()
FRESH_SEED = GATE["fresh_seed"]
ALL_SEEDS = GATE["seeds"] + [FRESH_SEED]


def predict_query_only(head: QueryOnlyChooser, pairs: Pairs) -> np.ndarray:
    """Chooser entry point: only `pairs.x` is read; y and k never reach the head."""
    return logits_for(head, pairs.x)


def accuracy(logits: np.ndarray, k: np.ndarray) -> float:
    return float((logits.argmax(1) == k).mean())


def kl_to_teacher(q: np.ndarray, logits: np.ndarray) -> float:
    z = logits - logits.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return float((q * (np.log(q + 1e-12) - logp)).sum(1).mean())


def plugin_mi(address: np.ndarray, k: np.ndarray) -> float:
    n = len(k)
    joint = Counter(zip(address.tolist(), k.tolist()))
    pa, pk = Counter(address.tolist()), Counter(k.tolist())
    return float(sum(
        (c / n) * np.log2((c / n) / ((pa[a] / n) * (pk[kk] / n))) for (a, kk), c in joint.items()
    ))


def mi_shuffle_gap(address: np.ndarray, k: np.ndarray, rng: np.random.Generator) -> dict:
    real = plugin_mi(address, k)
    shuf = [plugin_mi(address, rng.permutation(k)) for _ in range(20)]
    return {"mi_bits": real, "mi_shuffled_mean_bits": float(np.mean(shuf)),
            "gap_bits": real - float(np.mean(shuf))}


def run_world(seed: int, k_mode: str) -> dict:
    world = build_world(seed)
    rng = np.random.default_rng(20_000 + seed + (0 if k_mode == "independent" else 500))
    slot_assign = make_slot_assign(rng)
    train = make_pairs(world, world.train_cabs, TRAIN_REPS, rng, k_mode, slot_assign)
    held = make_pairs(world, world.held_cabs, TEST_REPS, rng, k_mode, slot_assign)
    seen = make_pairs(world, world.train_cabs, TEST_REPS, rng, k_mode, slot_assign)

    # teacher: train pairs only
    q_train = soft_targets(rebuild_residuals(world, train.x, train.y, world.train_cabs))
    teacher_entropy = mean_entropy(q_train)

    head = train_head(train.x, q_train, seed)
    logits_held = predict_query_only(head, held)
    logits_seen = predict_query_only(head, seen)

    out = {
        "k_mode": k_mode,
        "n_held": len(held.k),
        "distill_correct": int((logits_held.argmax(1) == held.k).sum()),
        "distill_acc": accuracy(logits_held, held.k),
        "distill_seen_address_acc": accuracy(logits_seen, seen.k),
        "teacher_entropy_nats": teacher_entropy,
        "train_soft_argmax_vs_gold": float((q_train.argmax(1) == train.k).mean()),
    }

    q_held = soft_targets(rebuild_residuals(world, held.x, held.y, world.held_cabs))
    out["heldout_kl_head_to_teacher"] = kl_to_teacher(q_held, logits_held)
    out["heldout_kl_uniform_to_teacher"] = kl_to_teacher(q_held, np.zeros_like(logits_held))
    out["teacher_oracle_acc"] = float((teacher_argmax(world, held.x, held.y, world.held_cabs) == held.k).mean())

    # y-invariance: the chooser must give identical logits when y is junk
    junk = Pairs(x=held.x, y=rng.standard_normal(held.y.shape).astype(np.float32) * 5,
                 k=held.k, cab=held.cab, slot=held.slot)
    out["y_invariance_max_abs_logit_diff"] = float(
        np.abs(predict_query_only(head, junk) - logits_held).max()
    )

    if k_mode == "independent":
        hard = train_head(train.x, train.k, seed)
        out["hard_ce_acc"] = accuracy(predict_query_only(hard, held), held.k)

        perm = np.random.default_rng(30_000 + seed).permutation(len(q_train))
        shuf = train_head(train.x, q_train[perm], seed)
        out["shuffled_target_correct"] = int((predict_query_only(shuf, held).argmax(1) == held.k).sum())
        out["shuffled_target_acc"] = out["shuffled_target_correct"] / len(held.k)

        prior = int(np.bincount(train.k, minlength=N_LAWS).argmax())
        out["constant_prior_correct"] = int((held.k == prior).sum())
        out["constant_prior_acc"] = out["constant_prior_correct"] / len(held.k)

        address = train.cab * N_SLOTS + train.slot
        out["train_address_mi"] = mi_shuffle_gap(address, train.k, np.random.default_rng(40_000 + seed))
    return out


def binom_p(correct: int, n: int) -> float:
    return float(binomtest(correct, n, CHANCE, alternative="greater").pvalue)


def verdict(per_seed: dict, coupled: dict) -> dict:
    seeds = list(per_seed)
    ind = [per_seed[s]["independent"] for s in seeds]
    n = sum(r["n_held"] for r in ind)
    correct = sum(r["distill_correct"] for r in ind)
    pooled = correct / n
    p = binom_p(correct, n)
    above = sum(r["distill_acc"] > CHANCE for r in ind)
    g, c = GATE["gate"], GATE["controls"]

    shuf_correct = sum(r["shuffled_target_correct"] for r in ind)
    const_correct = sum(r["constant_prior_correct"] for r in ind)
    shuf_pooled, const_pooled = shuf_correct / n, const_correct / n
    shuf_clears = (shuf_pooled >= CHANCE + g["pooled_margin_min"]) and binom_p(shuf_correct, n) < g["pooled_binom_p_max"]
    coupled_acc = float(np.mean([coupled[s]["distill_acc"] for s in seeds]))
    teacher_acc = float(np.mean([r["teacher_oracle_acc"] for r in ind]))
    y_diff = max(r["y_invariance_max_abs_logit_diff"] for r in ind + list(coupled.values()))

    void = []
    if y_diff > c["y_invariance_max_abs_logit_diff"]:
        void.append("y_invariance violated")
    if coupled_acc < c["coupled_world_distill_min"]:
        void.append(f"coupled_world distill {coupled_acc:.3f} < {c['coupled_world_distill_min']}")
    if teacher_acc < c["teacher_oracle_min"]:
        void.append(f"teacher_oracle {teacher_acc:.3f} < {c['teacher_oracle_min']}")
    if shuf_clears:
        void.append("shuffled-target also clears pooled gate")

    gate_checks = {
        "pooled_margin": pooled >= CHANCE + g["pooled_margin_min"],
        "pooled_binom_p": p < g["pooled_binom_p_max"],
        "seeds_above_chance": above >= g["seeds_above_chance_min"],
    }
    status = "VOID" if void else ("PASS" if all(gate_checks.values()) else "FAIL")
    return {
        "status": status, "void_reasons": void, "gate_checks": gate_checks,
        "pooled_acc": pooled, "pooled_correct": correct, "pooled_n": n, "binom_p_one_sided": p,
        "seeds_above_chance": above, "seeds_total": len(seeds),
        "per_seed_acc": {s: per_seed[s]["independent"]["distill_acc"] for s in seeds},
        "hard_ce_pooled": float(np.mean([r["hard_ce_acc"] for r in ind])),
        "shuffled_target_pooled": shuf_pooled, "constant_prior_pooled": const_pooled,
        "coupled_world_distill_mean": coupled_acc, "teacher_oracle_mean": teacher_acc,
        "seen_address_acc_mean": float(np.mean([r["distill_seen_address_acc"] for r in ind])),
        "heldout_kl_head": float(np.mean([r["heldout_kl_head_to_teacher"] for r in ind])),
        "heldout_kl_uniform": float(np.mean([r["heldout_kl_uniform_to_teacher"] for r in ind])),
        "teacher_entropy_nats": float(np.mean([r["teacher_entropy_nats"] for r in ind])),
        "mi_gap_bits_mean": float(np.mean([r["train_address_mi"]["gap_bits"] for r in ind])),
        "y_invariance_max_abs_logit_diff": y_diff,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=ALL_SEEDS)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "numbers.json")
    args = ap.parse_args()
    per_seed: dict = {}
    for s in args.seeds:
        per_seed[str(s)] = {m: run_world(s, m) for m in ("independent", "coupled")}
        r = per_seed[str(s)]
        print(f"seed {s}: independent distill={r['independent']['distill_acc']:.3f} "
              f"hard={r['independent']['hard_ce_acc']:.3f} shuf={r['independent']['shuffled_target_acc']:.3f} "
              f"| coupled={r['coupled']['distill_acc']:.3f}", flush=True)
    coupled = {s: v["coupled"] for s, v in per_seed.items()}
    result = {"gate_hash": GATE_HASH, "seeds": args.seeds, "per_seed": per_seed,
              "verdict": verdict(per_seed, coupled)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result["verdict"], indent=2))


if __name__ == "__main__":
    main()
