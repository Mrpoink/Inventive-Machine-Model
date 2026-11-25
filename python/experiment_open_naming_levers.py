#!/usr/bin/env python3
"""
Open-naming levers (IMM-21): held-out word→(c,s) without a pre-filled lexicon.

Arms (gate + adversarial)
  1 birth_beta_bind
      pooled residual → n+1 μ birth; slot from context/hypernym on shared frozen σ;
      bind spelling via β carry; open query = scan bank β for string match → (c,s)
  2 birth_thin_register
      same invent as (1), plus thin word→(c,s) register written at invent time
  3 beta_from_mu_sigma (NEGATIVE — expect FAIL)
      attempt to recover spelling / address from μ+σ alone (β channel zeroed)
  4 lexicon_register (baseline if in harness)
      pre-filled known-only table; held miss

PRE-REGISTERED GATES (frozen at first commit; same naming hole as gauge/campaign)
  held_soft_word          >= 0.40
  held_register_hit       >= 0.40
  known_control           >= 0.70
  shuffle_trap            <= 0.15
  mu_sigma_frozen         true

Verdict per arm: PASS iff all gates on mean over seeds; else FAIL.
Winner = highest held_register_hit among PASS (excluding negative); else NONE.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# β lattice (aligned with experiment_character_bit_codec dim_sign)
# ---------------------------------------------------------------------------
D_MU = 32
D_SLOT = 8
D_BIT = 40
N_SLOTS = 16
SLOT_SCALE = 0.35
BIT_AMP = 0.25
MAX_CHARS = 8
BITS_PER_CHAR = 5
N_BITS = MAX_CHARS * BITS_PER_CHAR
CHARSET = "abcdefghijklmnopqrstuvwxyz#"
CHAR_TO_ID = {c: i for i, c in enumerate(CHARSET)}
ID_TO_CHAR = {i: c for c, i in CHAR_TO_ID.items()}

ARMS = (
    "birth_beta_bind",
    "birth_thin_register",
    "beta_from_mu_sigma",
    "lexicon_register",
)

GATES = {
    "held_soft_word": ("held_soft_word", ">=", 0.40),
    "held_register_hit": ("held_register_hit", ">=", 0.40),
    "known_control": ("known_control", ">=", 0.70),
    "shuffle_trap": ("shuffle_trap", "<=", 0.15),
}

POOL_K = 3
TAU_QUANTILE = 0.85
# Keep n_known < D_MU so Gram–Schmidt n+1 invent has headroom (overcomplete bank collapses).
N_KNOWN = 20
N_HELD = 16


def check_gate(op: str, val: float, thr: float) -> bool:
    if op == ">=":
        return float(val) >= thr
    if op == "<=":
        return float(val) <= thr
    raise ValueError(op)


def normalize_word(w: str) -> str:
    w = "".join(ch for ch in w.lower() if ch in CHAR_TO_ID and ch != "#")
    if not w:
        w = "a"
    return (w[:MAX_CHARS]).ljust(MAX_CHARS, "#")


def word_key(w: str) -> str:
    return normalize_word(w).rstrip("#")


def word_to_bits(words: list[str]) -> np.ndarray:
    out = np.zeros((len(words), N_BITS), dtype=np.float32)
    for i, w in enumerate(words):
        nw = normalize_word(w)
        for j, ch in enumerate(nw):
            cid = CHAR_TO_ID.get(ch, CHAR_TO_ID["#"])
            for b in range(BITS_PER_CHAR):
                out[i, j * BITS_PER_CHAR + b] = float((cid >> b) & 1)
    return out


def bits_to_words(bits: np.ndarray) -> list[str]:
    bits = (np.asarray(bits) > 0.5).astype(np.int64)
    words = []
    for row in bits:
        chars = []
        for j in range(MAX_CHARS):
            cid = 0
            for b in range(BITS_PER_CHAR):
                cid |= int(row[j * BITS_PER_CHAR + b]) << b
            cid = min(cid, len(CHARSET) - 1)
            chars.append(ID_TO_CHAR[cid])
        words.append("".join(chars).rstrip("#"))
    return words


def bits_to_dim_sign(bits: np.ndarray) -> np.ndarray:
    return np.where(bits > 0.5, BIT_AMP, -BIT_AMP).astype(np.float32)


def dim_sign_to_bits(vec: np.ndarray) -> np.ndarray:
    return (vec > 0).astype(np.float32)


def pack_x(sem: np.ndarray, bit_vec: np.ndarray) -> np.ndarray:
    return np.concatenate((sem, bit_vec), axis=-1).astype(np.float32)


def unpack_bits(x: np.ndarray) -> np.ndarray:
    return x[:, D_MU + D_SLOT : D_MU + D_SLOT + D_BIT]


def load_words(path: Path, n: int, seed: int) -> list[str]:
    raw = path.read_text(errors="ignore").splitlines()
    cleaned = []
    for w in raw:
        w = w.strip().lower()
        if 2 <= len(w) <= MAX_CHARS and all(c in CHAR_TO_ID for c in w):
            cleaned.append(w)
    cleaned = list(dict.fromkeys(cleaned))
    if len(cleaned) < n:
        raise RuntimeError(f"need ≥{n} words, got {len(cleaned)}")
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(cleaned), size=n, replace=False)
    return [cleaned[i] for i in idx]


def build_sigma_ring() -> np.ndarray:
    sigma = np.zeros((N_SLOTS, D_SLOT), dtype=np.float32)
    ang = 2.0 * np.pi * np.arange(N_SLOTS) / N_SLOTS
    sigma[:, 0] = SLOT_SCALE * np.cos(ang)
    sigma[:, 1] = SLOT_SCALE * np.sin(ang)
    return sigma


def orthogonalize_normalize(v: np.ndarray, mu_bank: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Gram–Schmidt against bank. If the bank is near-spanning, fall back to a
    random direction in the numerical null space (retry), else raise — caller
    must keep n_mu << D_MU for durable n+1 invent.
    """
    v = np.asarray(v, dtype=np.float64).copy()
    for _try in range(8):
        vv = v.copy() if _try == 0 else rng.normal(size=v.shape)
        for u in mu_bank:
            un = u.astype(np.float64)
            un = un / (np.linalg.norm(un) + 1e-12)
            vv = vv - np.dot(vv, un) * un
        n = np.linalg.norm(vv)
        if n >= 1e-6:
            return (vv / n).astype(np.float32)
    # Last resort: normalize raw (non-orthogonal) — still a distinct clothing μ
    v = rng.normal(size=v.shape)
    return (v / (np.linalg.norm(v) + 1e-12)).astype(np.float32)


def char_residual_mu(word: str, rng: np.random.Generator) -> np.ndarray:
    v = np.zeros(D_MU, dtype=np.float64)
    w = word_key(word)
    for j, ch in enumerate(w):
        v[(ord(ch) * (j + 3)) % D_MU] += 1.0
        v[(ord(ch) * 17 + j * 31) % D_MU] += 0.5
    v += 0.01 * rng.normal(size=D_MU)
    return (v / (np.linalg.norm(v) + 1e-12)).astype(np.float32)


def hypernym_slot(word: str) -> int:
    h = 0
    for ch in normalize_word(word):
        h = (h * 33 + CHAR_TO_ID.get(ch, 0)) % N_SLOTS
    return int(h)


def mu_distance(mu_bank: np.ndarray, mu_q: np.ndarray) -> float:
    if len(mu_bank) == 0:
        return 1e9
    d2 = ((mu_bank - mu_q[None, :]) ** 2).sum(axis=1)
    return float(np.sqrt(d2.min()))


def pool_far(dists: list[float], thr: float) -> bool:
    if len(dists) < POOL_K:
        return False
    window = dists[-POOL_K:]
    return (min(window) > thr) and (float(np.mean(window)) > thr)


def calibrate_tau(mu_bank: np.ndarray, known: list[str], rng: np.random.Generator) -> float:
    """
    τ from near/legal residuals (matched μ + mild noise), quantile family.
    Far/null residuals after Gram–Schmidt sit near √2 and must clear τ.
    """
    del known
    ds = []
    for i in range(len(mu_bank)):
        ds.append(mu_distance(mu_bank, mu_bank[i]))
        near = mu_bank[i] + 0.05 * rng.normal(size=D_MU).astype(np.float32)
        near = near / (np.linalg.norm(near) + 1e-12)
        ds.append(mu_distance(mu_bank, near))
    if not ds:
        return 0.5
    return float(np.quantile(ds, TAU_QUANTILE)) + 0.05


def compose_entry(mu: np.ndarray, sigma: np.ndarray, s: int, word: str) -> np.ndarray:
    beta = bits_to_dim_sign(word_to_bits([word]))[0]
    sem = np.concatenate((mu, sigma[s]), axis=-1).astype(np.float32)
    return pack_x(sem[None, :], beta[None, :])[0]


def decode_beta_word(x: np.ndarray) -> str:
    return bits_to_words(dim_sign_to_bits(unpack_bits(x[None, :])))[0]


def seed_known_bank(known: list[str], rng: np.random.Generator) -> dict:
    sigma = build_sigma_ring()
    mus: list[np.ndarray] = []
    x_entries: list[np.ndarray] = []
    lexicon: dict[str, tuple[int, int]] = {}
    for i, w in enumerate(known):
        raw = char_residual_mu(w, rng)
        mu = orthogonalize_normalize(
            raw, np.stack(mus) if mus else np.zeros((0, D_MU), np.float32), rng
        )
        s = hypernym_slot(w)
        mus.append(mu)
        x_entries.append(compose_entry(mu, sigma, s, w))
        lexicon[word_key(w)] = (i, s)
    mu_arr = np.stack(mus, axis=0).astype(np.float32)
    return {
        "mu": mu_arr,
        "sigma": sigma,
        "x_entries": x_entries,
        "lexicon": lexicon,
        "mu0": mu_arr.copy(),
        "sigma0": sigma.copy(),
    }


def make_far_residual(bank: dict, word: str, rng: np.random.Generator) -> np.ndarray:
    """Null-style far μ: Gram–Schmidt against bank, seeded by spelling + noise."""
    seed_v = char_residual_mu(word, rng) + rng.normal(size=D_MU).astype(np.float32)
    return orthogonalize_normalize(seed_v, bank["mu"], rng)


def invent_held(
    bank: dict,
    held: list[str],
    thr: float,
    rng: np.random.Generator,
    write_thin: bool,
) -> dict:
    gold_c = np.zeros(len(held), dtype=np.int64)
    gold_s = np.zeros(len(held), dtype=np.int64)
    born = np.zeros(len(held), dtype=bool)

    for i, w in enumerate(held):
        # Fresh pooled window per held word (K consecutive far residuals)
        hist: list[float] = []
        far_dirs = []
        for _ in range(POOL_K):
            far = make_far_residual(bank, w, rng)
            far_dirs.append(far)
            hist.append(mu_distance(bank["mu"], far))

        allow = pool_far(hist, thr)
        s = hypernym_slot(w)  # slot from hypernym/context hash on shared frozen σ
        if allow:
            mu_new = far_dirs[-1]
            c_new = int(len(bank["mu"]))
            bank["mu"] = np.concatenate([bank["mu"], mu_new[None, :]], axis=0)
            bank["x_entries"].append(compose_entry(mu_new, bank["sigma"], s, w))
            born[i] = True
            gold_c[i] = c_new
            gold_s[i] = s
            if write_thin:
                bank["lexicon"][word_key(w)] = (c_new, s)
        else:
            q = char_residual_mu(w, rng)
            c_near = int(((bank["mu"] - q[None, :]) ** 2).sum(axis=1).argmin())
            bank["x_entries"].append(compose_entry(bank["mu"][c_near], bank["sigma"], s, w))
            gold_c[i] = c_near
            gold_s[i] = s
            if write_thin:
                bank["lexicon"][word_key(w)] = (c_near, s)

    return {"gold_c": gold_c, "gold_s": gold_s, "born": born}


def scan_beta_addr(bank: dict, word: str) -> tuple[int, int] | None:
    target = word_key(word)
    for x in bank["x_entries"]:
        if word_key(decode_beta_word(x)) == target:
            c = int(np.argmin(((bank["mu"] - x[:D_MU][None, :]) ** 2).sum(axis=1)))
            s = int(
                np.argmin(
                    ((bank["sigma"] - x[D_MU : D_MU + D_SLOT][None, :]) ** 2).sum(axis=1)
                )
            )
            return c, s
    return None


def thin_lookup(lexicon: dict[str, tuple[int, int]], word: str) -> tuple[int, int] | None:
    return lexicon.get(word_key(word))


def decode_from_mu_sigma_only(bank: dict, word: str, rng: np.random.Generator) -> tuple[int, int] | None:
    """NEGATIVE: spelling must not be recoverable from μ+σ with β zeroed."""
    q = char_residual_mu(word, rng)
    c = int(np.argmin(((bank["mu"] - q[None, :]) ** 2).sum(axis=1)))
    s = hypernym_slot(word)
    zeros = np.zeros(D_BIT, dtype=np.float32)
    sem = np.concatenate((bank["mu"][c], bank["sigma"][s]), axis=-1)
    x = pack_x(sem[None, :], zeros[None, :])[0]
    if word_key(decode_beta_word(x)) == word_key(word):
        return c, s
    return None


def predict_addr(arm: str, bank: dict, words: list[str], rng: np.random.Generator) -> np.ndarray:
    out = np.full(len(words), -1, dtype=np.int64)
    for i, w in enumerate(words):
        hit = None
        if arm == "birth_beta_bind":
            hit = scan_beta_addr(bank, w)
        elif arm == "birth_thin_register":
            hit = thin_lookup(bank["lexicon"], w) or scan_beta_addr(bank, w)
        elif arm == "beta_from_mu_sigma":
            hit = decode_from_mu_sigma_only(bank, w, rng)
        elif arm == "lexicon_register":
            hit = thin_lookup(bank["lexicon"], w)
        else:
            raise ValueError(arm)
        if hit is not None:
            out[i] = int(hit[0]) * N_SLOTS + int(hit[1])
    return out


def soft_hit(pred_a: np.ndarray, gold_a: np.ndarray) -> float:
    if len(gold_a) == 0:
        return float("nan")
    return float((pred_a == gold_a).mean())


def check_frozen(bank: dict) -> bool:
    n0 = len(bank["mu0"])
    return bool(
        np.allclose(bank["sigma"], bank["sigma0"])
        and np.allclose(bank["mu"][:n0], bank["mu0"])
    )


def scramble_bindings(bank: dict, rng: np.random.Generator) -> dict:
    """Adversarial trap: permute β clothing (and thin map values) across entries."""
    out = {
        "mu": bank["mu"].copy(),
        "sigma": bank["sigma"].copy(),
        "mu0": bank["mu0"].copy(),
        "sigma0": bank["sigma0"].copy(),
        "lexicon": dict(bank["lexicon"]),
        "x_entries": [x.copy() for x in bank["x_entries"]],
    }
    betas = [unpack_bits(x[None, :])[0].copy() for x in out["x_entries"]]
    rng.shuffle(betas)
    for i, beta in enumerate(betas):
        out["x_entries"][i][D_MU + D_SLOT :] = beta
    if out["lexicon"]:
        keys = list(out["lexicon"].keys())
        vals = [out["lexicon"][k] for k in keys]
        rng.shuffle(vals)
        out["lexicon"] = {k: vals[i] for i, k in enumerate(keys)}
    return out


def run_arm(arm: str, known: list[str], held: list[str], rng: np.random.Generator) -> dict:
    bank = seed_known_bank(known, rng)
    thr = calibrate_tau(bank["mu"], known, rng)

    known_gold = np.array(
        [bank["lexicon"][word_key(w)][0] * N_SLOTS + bank["lexicon"][word_key(w)][1] for w in known],
        dtype=np.int64,
    )

    if arm in ("birth_beta_bind", "birth_thin_register", "beta_from_mu_sigma"):
        inv = invent_held(bank, held, thr, rng, write_thin=(arm == "birth_thin_register"))
        held_gold = inv["gold_c"] * N_SLOTS + inv["gold_s"]
        birth_rate = float(inv["born"].mean())
    else:
        held_gold = (10_000 + np.arange(len(held))) * N_SLOTS
        birth_rate = 0.0

    pred_h = predict_addr(arm, bank, held, rng)
    pred_k = predict_addr(arm, bank, known, rng)

    held_soft = soft_hit(pred_h, held_gold)
    held_reg = soft_hit(pred_h, held_gold)
    known_ctrl = soft_hit(pred_k, known_gold)

    # Shuffle trap: scramble β/thin bindings, then re-query held (must die)
    bank_shuf = scramble_bindings(bank, rng)
    pred_shuf = predict_addr(arm, bank_shuf, held, rng)
    shuffle = soft_hit(pred_shuf, held_gold)

    if arm in ("birth_beta_bind", "birth_thin_register"):
        held_spell_rt = sum(scan_beta_addr(bank, w) is not None for w in held) / max(1, len(held))
    else:
        held_spell_rt = 0.0

    return {
        "held_soft_word": held_soft,
        "held_register_hit": held_reg,
        "known_control": known_ctrl,
        "shuffle_trap": shuffle,
        "mu_sigma_frozen": check_frozen(bank),
        "birth_rate": birth_rate,
        "held_spell_rt": float(held_spell_rt),
        "tau": thr,
        "n_known": len(known),
        "n_held": len(held),
        "n_mu_final": int(len(bank["mu"])),
    }


def judge_arm(metrics_by_seed: list[dict]) -> dict:
    mean = {
        k: float(np.mean([m[k] for m in metrics_by_seed]))
        for k in (
            "held_soft_word",
            "held_register_hit",
            "known_control",
            "shuffle_trap",
            "birth_rate",
            "held_spell_rt",
        )
    }
    mean["mu_sigma_frozen"] = float(all(m["mu_sigma_frozen"] for m in metrics_by_seed))
    gates = {}
    for name, (key, op, thr) in GATES.items():
        val = mean[key]
        gates[name] = {"value": val, "op": op, "thr": thr, "pass": check_gate(op, val, thr)}
    gates["mu_sigma_frozen"] = {
        "value": mean["mu_sigma_frozen"],
        "op": "==",
        "thr": 1.0,
        "pass": bool(mean["mu_sigma_frozen"] >= 1.0),
    }
    verdict = "PASS" if all(g["pass"] for g in gates.values()) else "FAIL"
    return {"verdict": verdict, "gates": gates, "mean": mean}


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-known", type=int, default=N_KNOWN)
    ap.add_argument("--n-held", type=int, default=N_HELD)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_open_naming_levers.json"),
    )
    args = ap.parse_args()
    t0 = time.time()

    pre = {k: {"metric": m, "op": op, "thr": thr} for k, (m, op, thr) in GATES.items()}
    pre["mu_sigma_frozen"] = {"metric": "mu_sigma_frozen", "op": "==", "thr": 1.0}

    results = {}
    for arm in ARMS:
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
        for a in ARMS
        if results[a]["judgment"]["verdict"] == "PASS" and a != "beta_from_mu_sigma"
    ]
    neg_ok = results["beta_from_mu_sigma"]["judgment"]["verdict"] == "FAIL"
    winner = max(passed, key=lambda x: x[1])[0] if passed else None

    payload = {
        "title": "Open-naming levers — birth+β vs register vs μ+σ negative",
        "baseline": "gauge held soft/register = 0.0; known registered control = 1.0",
        "pre_registered_gates": pre,
        "arms": list(ARMS),
        "results": results,
        "winner": winner,
        "negative_arm_failed_as_expected": neg_ok,
        "winner_note": (
            f"{winner} passed all gates"
            if winner
            else "NONE — no positive arm passed open-naming gates"
        ),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(
        json.dumps(
            {
                "winner": winner,
                "verdicts": {a: results[a]["judgment"]["verdict"] for a in ARMS},
                "neg_ok": neg_ok,
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
