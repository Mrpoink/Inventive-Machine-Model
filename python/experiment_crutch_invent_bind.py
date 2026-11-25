#!/usr/bin/env python3
"""
Crutch 3 — invent+bind naming options (IMM-37).

Five mechanisms. Winner = best PASS by held_register_hit; else NONE.
Mode bits N/A. No public beat.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from experiment_open_naming_levers import (
    D_BIT,
    GATES,
    N_HELD,
    N_KNOWN,
    N_SLOTS,
    POOL_K,
    calibrate_tau,
    check_frozen,
    compose_entry,
    hypernym_slot,
    invent_held,
    judge_arm,
    load_words,
    make_far_residual,
    mu_distance,
    normalize_word,
    pack_x,
    pool_far,
    scan_beta_addr,
    scramble_bindings,
    seed_known_bank,
    soft_hit,
    thin_lookup,
    word_key,
    char_residual_mu,
)

MECHS = (
    "birth_beta_bind",
    "birth_thin_register",
    "string_hash_slot_bind",
    "delayed_second_sight",
    "char_cs_probe",
)


def compose_entry_no_beta(mu: np.ndarray, sigma: np.ndarray, s: int) -> np.ndarray:
    zeros = np.zeros(D_BIT, dtype=np.float32)
    sem = np.concatenate((mu, sigma[s]), axis=-1).astype(np.float32)
    return pack_x(sem[None, :], zeros[None, :])[0]


def invent_hash_bind(bank: dict, held: list[str], thr: float, rng: np.random.Generator) -> dict:
    """Invent μ; slot=hash; thin register only; β channel zeroed."""
    gold_c = np.zeros(len(held), dtype=np.int64)
    gold_s = np.zeros(len(held), dtype=np.int64)
    born = np.zeros(len(held), dtype=bool)
    for i, w in enumerate(held):
        hist: list[float] = []
        far_dirs = []
        for _ in range(POOL_K):
            far = make_far_residual(bank, w, rng)
            far_dirs.append(far)
            hist.append(mu_distance(bank["mu"], far))
        allow = pool_far(hist, thr)
        s = hypernym_slot(w)
        if allow:
            mu_new = far_dirs[-1]
            c_new = int(len(bank["mu"]))
            bank["mu"] = np.concatenate([bank["mu"], mu_new[None, :]], axis=0)
            bank["x_entries"].append(compose_entry_no_beta(mu_new, bank["sigma"], s))
            bank["lexicon"][word_key(w)] = (c_new, s)
            born[i] = True
            gold_c[i] = c_new
            gold_s[i] = s
        else:
            q = char_residual_mu(w, rng)
            c_near = int(((bank["mu"] - q[None, :]) ** 2).sum(axis=1).argmin())
            bank["x_entries"].append(compose_entry_no_beta(bank["mu"][c_near], bank["sigma"], s))
            bank["lexicon"][word_key(w)] = (c_near, s)
            gold_c[i] = c_near
            gold_s[i] = s
    return {"gold_c": gold_c, "gold_s": gold_s, "born": born}


def invent_delayed(bank: dict, held: list[str], thr: float, rng: np.random.Generator) -> dict:
    """
    First sight: invent μ + β clothing but do NOT write thin lexicon.
    Second sight: write thin lexicon from β scan (bind on reuse).
    Eval uses thin lexicon after second sight.
    """
    gold_c = np.zeros(len(held), dtype=np.int64)
    gold_s = np.zeros(len(held), dtype=np.int64)
    born = np.zeros(len(held), dtype=bool)
    # first sight
    for i, w in enumerate(held):
        hist: list[float] = []
        far_dirs = []
        for _ in range(POOL_K):
            far = make_far_residual(bank, w, rng)
            far_dirs.append(far)
            hist.append(mu_distance(bank["mu"], far))
        allow = pool_far(hist, thr)
        s = hypernym_slot(w)
        if allow:
            mu_new = far_dirs[-1]
            c_new = int(len(bank["mu"]))
            bank["mu"] = np.concatenate([bank["mu"], mu_new[None, :]], axis=0)
            bank["x_entries"].append(compose_entry(mu_new, bank["sigma"], s, w))
            born[i] = True
            gold_c[i] = c_new
            gold_s[i] = s
        else:
            q = char_residual_mu(w, rng)
            c_near = int(((bank["mu"] - q[None, :]) ** 2).sum(axis=1).argmin())
            bank["x_entries"].append(compose_entry(bank["mu"][c_near], bank["sigma"], s, w))
            gold_c[i] = c_near
            gold_s[i] = s
    # second sight: bind thin from β
    for w in held:
        hit = scan_beta_addr(bank, w)
        if hit is not None:
            bank["lexicon"][word_key(w)] = hit
    return {"gold_c": gold_c, "gold_s": gold_s, "born": born}


def train_char_cs(known: list[str], gold_a: np.ndarray) -> dict[str, int]:
    """Memorize char-bigram → addr on known only (probe; expect no held transfer)."""
    table: dict[str, list[int]] = {}
    for w, a in zip(known, gold_a):
        nw = normalize_word(w)
        for i in range(len(nw) - 1):
            bg = nw[i : i + 2]
            table.setdefault(bg, []).append(int(a))
    # majority vote
    out: dict[str, int] = {}
    for bg, addrs in table.items():
        vals, counts = np.unique(addrs, return_counts=True)
        out[bg] = int(vals[int(np.argmax(counts))])
    return out


def predict_char_cs(table: dict[str, int], words: list[str]) -> np.ndarray:
    out = np.full(len(words), -1, dtype=np.int64)
    for i, w in enumerate(words):
        nw = normalize_word(w)
        votes: list[int] = []
        for j in range(len(nw) - 1):
            a = table.get(nw[j : j + 2])
            if a is not None:
                votes.append(a)
        if votes:
            vals, counts = np.unique(votes, return_counts=True)
            out[i] = int(vals[int(np.argmax(counts))])
    return out


def predict_addr(arm: str, bank: dict, words: list[str], rng: np.random.Generator, extra=None) -> np.ndarray:
    out = np.full(len(words), -1, dtype=np.int64)
    for i, w in enumerate(words):
        hit = None
        if arm == "birth_beta_bind":
            hit = scan_beta_addr(bank, w)
        elif arm == "birth_thin_register":
            hit = thin_lookup(bank["lexicon"], w) or scan_beta_addr(bank, w)
        elif arm == "string_hash_slot_bind":
            hit = thin_lookup(bank["lexicon"], w)
        elif arm == "delayed_second_sight":
            hit = thin_lookup(bank["lexicon"], w)
        elif arm == "char_cs_probe":
            assert extra is not None
            pred = predict_char_cs(extra, [w])
            out[i] = int(pred[0])
            continue
        else:
            raise ValueError(arm)
        if hit is not None:
            out[i] = int(hit[0]) * N_SLOTS + int(hit[1])
    return out


def run_arm(arm: str, known: list[str], held: list[str], rng: np.random.Generator) -> dict:
    bank = seed_known_bank(known, rng)
    thr = calibrate_tau(bank["mu"], known, rng)
    known_gold = np.array(
        [bank["lexicon"][word_key(w)][0] * N_SLOTS + bank["lexicon"][word_key(w)][1] for w in known],
        dtype=np.int64,
    )
    extra = None
    if arm == "birth_beta_bind":
        inv = invent_held(bank, held, thr, rng, write_thin=False)
    elif arm == "birth_thin_register":
        inv = invent_held(bank, held, thr, rng, write_thin=True)
    elif arm == "string_hash_slot_bind":
        inv = invent_hash_bind(bank, held, thr, rng)
    elif arm == "delayed_second_sight":
        inv = invent_delayed(bank, held, thr, rng)
    elif arm == "char_cs_probe":
        inv = {"gold_c": np.full(len(held), -1), "gold_s": np.zeros(len(held), dtype=np.int64), "born": np.zeros(len(held), dtype=bool)}
        # held gold unused for soft hit vs invent; use impossible gold so held fails unless probe transfers
        held_gold = (10_000 + np.arange(len(held))) * N_SLOTS
        extra = train_char_cs(known, known_gold)
        birth_rate = 0.0
        pred_h = predict_addr(arm, bank, held, rng, extra)
        pred_k = predict_addr(arm, bank, known, rng, extra)
        # For shuffle: scramble known table keys
        keys = list(extra.keys())
        vals = [extra[k] for k in keys]
        rng.shuffle(vals)
        shuf_table = {k: vals[i] for i, k in enumerate(keys)}
        pred_shuf = predict_char_cs(shuf_table, held)
        return {
            "held_soft_word": soft_hit(pred_h, held_gold),
            "held_register_hit": soft_hit(pred_h, held_gold),
            "known_control": soft_hit(pred_k, known_gold),
            "shuffle_trap": soft_hit(pred_shuf, held_gold),
            "mu_sigma_frozen": check_frozen(bank),
            "birth_rate": birth_rate,
            "held_spell_rt": 0.0,
            "tau": thr,
            "n_known": len(known),
            "n_held": len(held),
            "n_mu_final": int(len(bank["mu"])),
        }
    else:
        raise ValueError(arm)

    held_gold = inv["gold_c"] * N_SLOTS + inv["gold_s"]
    birth_rate = float(inv["born"].mean())
    pred_h = predict_addr(arm, bank, held, rng, extra)
    pred_k = predict_addr(arm, bank, known, rng, extra)
    bank_shuf = scramble_bindings(bank, rng)
    pred_shuf = predict_addr(arm, bank_shuf, held, rng, extra)
    return {
        "held_soft_word": soft_hit(pred_h, held_gold),
        "held_register_hit": soft_hit(pred_h, held_gold),
        "known_control": soft_hit(pred_k, known_gold),
        "shuffle_trap": soft_hit(pred_shuf, held_gold),
        "mu_sigma_frozen": check_frozen(bank),
        "birth_rate": birth_rate,
        "held_spell_rt": float(
            sum(scan_beta_addr(bank, w) is not None for w in held) / max(1, len(held))
            if arm in ("birth_beta_bind", "delayed_second_sight")
            else 0.0
        ),
        "tau": thr,
        "n_known": len(known),
        "n_held": len(held),
        "n_mu_final": int(len(bank["mu"])),
    }


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-known", type=int, default=N_KNOWN)
    ap.add_argument("--n-held", type=int, default=N_HELD)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_crutch_invent_bind.json"),
    )
    args = ap.parse_args()
    t0 = time.time()
    pre = {k: {"metric": m, "op": op, "thr": thr} for k, (m, op, thr) in GATES.items()}
    pre["mu_sigma_frozen"] = {"metric": "mu_sigma_frozen", "op": "==", "thr": 1.0}

    results = {}
    for arm in MECHS:
        print(f"=== {arm} ===", flush=True)
        runs = []
        for seed in range(args.n_seeds):
            rng = np.random.default_rng(seed)
            words = load_words(Path(args.words), args.n_known + args.n_held, seed)
            known, held = words[: args.n_known], words[args.n_known :]
            m = run_arm(arm, known, held, rng)
            runs.append({"seed": seed, "metrics": m})
            print(
                " ",
                {
                    "held_soft": round(m["held_soft_word"], 3),
                    "held_reg": round(m["held_register_hit"], 3),
                    "known": round(m["known_control"], 3),
                    "shuf": round(m["shuffle_trap"], 3),
                    "birth": round(m["birth_rate"], 3),
                },
                flush=True,
            )
        results[arm] = {
            "runs": runs,
            "judgment": judge_arm([r["metrics"] for r in runs]),
        }

    passed = [
        (a, results[a]["judgment"]["mean"]["held_register_hit"])
        for a in MECHS
        if results[a]["judgment"]["verdict"] == "PASS"
    ]
    winner = max(passed, key=lambda x: x[1])[0] if passed else None
    # Prefer birth_beta_bind on ties with thin/delayed
    if winner and len(passed) > 1:
        top = max(v for _, v in passed)
        tied = [a for a, v in passed if abs(v - top) < 1e-9]
        if "birth_beta_bind" in tied:
            winner = "birth_beta_bind"

    payload = {
        "title": "Crutch 3 — invent+bind naming options",
        "crutch": "invent+bind naming",
        "mechanisms": list(MECHS),
        "pre_registered_gates": pre,
        "results": results,
        "winner": winner,
        "replacement_found": winner is not None,
        "public_beat_claim": False,
        "mode_bits_not_open_k": True,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(json.dumps({"winner": winner, "verdicts": {a: results[a]["judgment"]["verdict"] for a in MECHS}}, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
