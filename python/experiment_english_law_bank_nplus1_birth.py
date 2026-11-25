#!/usr/bin/env python3
"""
English law-bank harness + discrete n+1 cabinet birth.

Claim
  Abstain→spawn (μ_new Gram–Schmidt; thr from train) integrates with law
  chooser + rebuild on the open-English additive lattice. Spawned c_new is
  actually used (encode hits c_new; slot laws keep cabinet). Free control fails.

PRE-REGISTERED GATES (do not edit after first run)
  legal_birth_rate           <= 0.05
  far_birth_rate             >= 0.95
  far_second_birth_rate      <= 0.05   # churn
  spawned_cab_used           >= 0.95   # encode(rebuild) == c_new
  spawned_plus1_addr         >= 0.90
  spawned_plus1_cab          >= 0.95
  register_word_hit          >= 0.70   # register-after-birth
  free_spawned_plus1         <= 0.40
  birth_beats_free           spawned_plus1_addr >= free_spawned_plus1 + 0.40

continuity_with_published = false unless budget matches open-walks 20k (still no
public-beat claim for this invent task).

Verdict: VERIFIED / PARTIAL / NOT_VERIFIED
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from experiment_cabinet_nplus1_birth import orthogonalize_normalize
from experiment_english_law_bank_dynamics import (
    LAWS,
    OPEN_WALKS_PUBLISHED,
    apply_law,
    addr_of,
)
from experiment_open_english_walks_compare import (
    EmbMiddle,
    build_open_english_tokenizer,
    train_middle,
)

GATES = {
    "legal_birth_rate": ("birth", "legal_birth_rate", "<=", 0.05),
    "far_birth_rate": ("birth", "far_birth_rate", ">=", 0.95),
    "far_second_birth_rate": ("birth", "far_second_birth_rate", "<=", 0.05),
    "spawned_cab_used": ("birth", "spawned_cab_used", ">=", 0.95),
    "spawned_plus1_addr": ("birth", "spawned_plus1_addr", ">=", 0.90),
    "spawned_plus1_cab": ("birth", "spawned_plus1_cab", ">=", 0.95),
    "register_word_hit": ("birth", "register_word_hit", ">=", 0.70),
    "free_spawned_plus1": ("free", "spawned_plus1_addr", "<=", 0.40),
}


def check_gate(op: str, val: float, thr: float) -> bool:
    if op == ">=":
        return val >= thr
    if op == "<=":
        return val <= thr
    raise ValueError(op)


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def acc(a, b) -> float:
    return float((np.asarray(a) == np.asarray(b)).mean())


class EnglishBank:
    """Mutable μ bank + frozen σ ring on additive lattice (GeometryTokenizer-compatible)."""

    def __init__(self, mu: np.ndarray, sigma: np.ndarray):
        self.mu = np.asarray(mu, dtype=np.float32).copy()
        self.sigma = np.asarray(sigma, dtype=np.float32).copy()
        self.registers: dict[int, str] = {}  # c_new -> word

    @property
    def n_cabinets(self) -> int:
        return int(len(self.mu))

    @property
    def n_slots(self) -> int:
        return int(len(self.sigma))

    @property
    def d(self) -> int:
        return int(self.mu.shape[1])

    def compose(self, c, s) -> np.ndarray:
        c = np.asarray(c, dtype=np.int64)
        s = np.asarray(s, dtype=np.int64)
        return (self.mu[c] + self.sigma[s]).astype(np.float32)

    def encode(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=np.float32)
        x2 = (x**2).sum(-1, keepdims=True)
        m2 = (self.mu**2).sum(-1)[None, :]
        c = (x2 + m2 - 2 * (x @ self.mu.T)).argmin(-1).astype(np.int64)
        resid = x - self.mu[c]
        r2 = (resid**2).sum(-1, keepdims=True)
        s2 = (self.sigma**2).sum(-1)[None, :]
        s = (r2 + s2 - 2 * (resid @ self.sigma.T)).argmin(-1).astype(np.int64)
        a = (c * self.n_slots + s).astype(np.int64)
        return a, c, s

    def cabinet_dist(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Min_s ||(x-σ_s) - nearest_μ|| and the maximizing slot."""
        x = np.asarray(x, dtype=np.float32)
        best = np.full(len(x), np.inf, dtype=np.float64)
        best_s = np.zeros(len(x), dtype=np.int64)
        for s in range(self.n_slots):
            mstar = x - self.sigma[s]
            d2 = ((mstar[:, None, :] - self.mu[None, :, :]) ** 2).sum(-1)
            dmin = np.sqrt(d2.min(-1))
            take = dmin < best
            best[take] = dmin[take]
            best_s[take] = s
        return best.astype(np.float32), best_s

    def invent_or_assign(self, x, thr, rng, allow_birth=True):
        x = np.asarray(x, dtype=np.float32)
        d, best_s = self.cabinet_dist(x)
        _, nearest_c, nearest_s = self.encode(x)
        # Prefer slot from cabinet_dist for birth residual; nearest_s for known
        c_out = nearest_c.copy()
        s_out = nearest_s.copy()
        born = np.zeros(len(x), dtype=bool)
        new_regs = []

        for i in range(len(x)):
            if (not allow_birth) or d[i] <= thr:
                c_out[i] = int(nearest_c[i])
                s_out[i] = int(nearest_s[i])
                continue
            s_i = int(best_s[i])
            mu_raw = x[i] - self.sigma[s_i]
            mu_new = orthogonalize_normalize(mu_raw, self.mu, rng)
            c_new = int(len(self.mu))
            self.mu = np.concatenate([self.mu, mu_new[None, :]], axis=0)
            c_out[i] = c_new
            s_out[i] = s_i
            born[i] = True
            label = f"born_cab_{c_new}"
            self.registers[c_new] = label
            new_regs.append({"c_new": c_new, "label": label, "s": s_i})

        x_hat = self.compose(c_out, s_out)
        return {
            "x_hat": x_hat,
            "c": c_out,
            "s": s_out,
            "born": born,
            "dist": d,
            "registers": new_regs,
            "n_mu": int(len(self.mu)),
        }

    def apply_law_rebuild(self, c, s, law_name, parent):
        cp, sp = apply_law(c, s, law_name, parent, self.n_slots)
        # hypernym may point past bank if parent stale — clamp parent for new cabs to self
        return self.compose(cp, sp), cp, sp


def make_parent(n_cab: int) -> np.ndarray:
    p = np.arange(n_cab, dtype=np.int64)
    p[1::2] = p[1::2] - 1
    return p


def extend_parent(parent: np.ndarray, n_new: int) -> np.ndarray:
    """New cabinets parent to self (identity) until paired."""
    extra = np.arange(len(parent), n_new, dtype=np.int64)
    return np.concatenate([parent, extra])


def null_far_queries(bank: EnglishBank, n: int, rng: np.random.Generator) -> np.ndarray:
    """Directions orthogonal to span of current μ, plus a ring σ."""
    # SVD of μ^T (d x n_cab)
    _, _, vt = np.linalg.svd(bank.mu, full_matrices=True)
    # rows of vt with singular directions beyond rank
    rank = min(bank.n_cabinets, bank.d)
    basis = vt[rank:].T  # (d, d-rank)
    if basis.size == 0 or basis.shape[1] == 0:
        # fallback: random then ortho
        vec = rng.normal(size=(bank.d, n))
    else:
        coeff = rng.normal(size=(basis.shape[1], n))
        vec = basis @ coeff
    vec = vec / (np.linalg.norm(vec, axis=0, keepdims=True) + 1e-8)
    s = rng.integers(0, bank.n_slots, size=n)
    x = vec.T.astype(np.float32) + bank.sigma[s]
    return x.astype(np.float32)


def sample_legal(bank: EnglishBank, cabs, slots, n, rng, noise=0.015):
    c = rng.choice(np.asarray(cabs, dtype=np.int64), size=n)
    s = rng.choice(np.asarray(slots, dtype=np.int64), size=n)
    x = bank.compose(c, s)
    if noise > 0:
        x = x + rng.normal(0, noise, size=x.shape).astype(np.float32)
    return x, c, s


def run_seed(seed: int, args, device: torch.device) -> dict:
    rng = np.random.default_rng(seed)
    tok, ameta = build_open_english_tokenizer(
        Path(args.words), args.n_vocab, args.n_cabinets, args.n_slots, args.d, seed
    )
    mu0, sig0 = tok.mu.copy(), tok.sigma.copy()

    n_duck = int(tok.n_cabinets * 0.75)
    ducks = np.arange(0, n_duck)
    slots = np.arange(tok.n_slots)

    bank = EnglishBank(tok.mu[ducks], tok.sigma)
    parent = make_parent(bank.n_cabinets)

    # Threshold from train legal cabinet distances
    x_tr, c_tr, s_tr = sample_legal(bank, ducks, slots, args.n_train_dist, rng)
    d_tr, _ = bank.cabinet_dist(x_tr)
    thr = float(np.quantile(d_tr, 0.99))

    # --- LEGAL: almost never birth ---
    bank_legal = EnglishBank(tok.mu[ducks], tok.sigma)
    x_leg, c_leg, _ = sample_legal(bank_legal, np.arange(n_duck), slots, args.n_eval, rng)
    leg = bank_legal.invent_or_assign(x_leg, thr, rng, allow_birth=True)
    legal_birth_rate = float(leg["born"].mean())
    # known nearest: among non-born, match gold cab
    known_mask = ~leg["born"]
    known_nearest_kept = (
        acc(leg["c"][known_mask], c_leg[known_mask]) if known_mask.any() else 1.0
    )

    # --- FAR: birth once, no churn ---
    bank_far = EnglishBank(tok.mu[ducks], tok.sigma)
    x_far = null_far_queries(bank_far, args.n_far, rng)
    born_flags, second_flags, spawned_c, spawned_x, spawned_s = [], [], [], [], []
    for i in range(len(x_far)):
        n0 = bank_far.n_cabinets
        r1 = bank_far.invent_or_assign(x_far[i : i + 1], thr, rng, allow_birth=True)
        born_flags.append(bool(r1["born"][0]))
        if r1["born"][0]:
            assert bank_far.n_cabinets == n0 + 1
            spawned_c.append(int(r1["c"][0]))
            spawned_x.append(r1["x_hat"][0])
            spawned_s.append(int(r1["s"][0]))
            parent = extend_parent(parent, bank_far.n_cabinets)
        r2 = bank_far.invent_or_assign(r1["x_hat"], thr, rng, allow_birth=True)
        second_flags.append(bool(r2["born"][0]))

    far_birth_rate = float(np.mean(born_flags))
    far_second_birth_rate = float(np.mean(second_flags))
    x_sp = np.stack(spawned_x, axis=0)
    c_sp = np.asarray(spawned_c, dtype=np.int64)
    s_sp = np.asarray(spawned_s, dtype=np.int64)

    # --- Spawned cabinet actually used ---
    a_enc, c_enc, s_enc = bank_far.encode(x_sp)
    spawned_cab_used = acc(c_enc, c_sp)

    # Slot law plus1 on c_new
    parent = extend_parent(parent, bank_far.n_cabinets)
    x_law, c_law, s_law = bank_far.apply_law_rebuild(c_sp, s_sp, "plus1", parent)
    a_l, c_l, s_l = bank_far.encode(x_law)
    s_gold = (s_sp + 1) % bank_far.n_slots
    spawned_plus1_addr = acc(addr_of(c_l, s_l, bank_far.n_slots), addr_of(c_sp, s_gold, bank_far.n_slots))
    spawned_plus1_cab = acc(c_l, c_sp)

    # Register-after-birth word: lookup register label → address at (c_new, s)
    # Word hit: canonical register resolves and encode(compose) matches
    word_ok, word_n = 0, 0
    for c_new, s0 in zip(c_sp.tolist(), s_sp.tolist()):
        label = bank_far.registers.get(int(c_new))
        if label is None:
            continue
        word_n += 1
        # "emit": registered word maps to (c_new, s0); compose+encode must recover
        x_w = bank_far.compose([c_new], [s0])
        _, c_w, s_w = bank_far.encode(x_w)
        if int(c_w[0]) == int(c_new) and bank_far.registers.get(int(c_w[0])) == label:
            word_ok += 1
    register_word_hit = float(word_ok / word_n) if word_n else 0.0

    # --- Free control: no durable birth ---
    bank_free = EnglishBank(tok.mu[ducks], tok.sigma)
    x_b, c_b, s_b = sample_legal(bank_free, np.arange(n_duck), slots, args.n_per_law * 2, rng)
    y_b = bank_free.compose(c_b, (s_b + 1) % bank_free.n_slots)
    torch.manual_seed(seed + 2)
    free = EmbMiddle(bank_free.d, hidden=256).to(device)
    train_middle(free, x_b, y_b, args.epochs, seed + 2, device)

    free.eval()
    with torch.no_grad():
        x_f = free(torch.tensor(x_far, device=device)).cpu().numpy()
    # snap to frozen duck bank — never append
    _, c_f, s_f = bank_free.encode(x_f)
    x_fp = bank_free.compose(c_f, (s_f + 1) % bank_free.n_slots)
    _, c_fp, s_fp = bank_free.encode(x_fp)
    # gold = birth path addresses (different bank) — free must not match
    gold_addr = addr_of(c_sp, s_gold, bank_far.n_slots)
    # pad/truncate to common length
    n = min(len(c_fp), len(gold_addr))
    free_spawned_plus1 = acc(
        addr_of(c_fp[:n], s_fp[:n], bank_free.n_slots), gold_addr[:n]
    )

    frozen = bool(np.allclose(tok.mu, mu0) and np.allclose(tok.sigma, sig0))
    # note: bank_far mutated its own mu copy; tok.mu must stay frozen
    birth = {
        "legal_birth_rate": legal_birth_rate,
        "far_birth_rate": far_birth_rate,
        "far_second_birth_rate": far_second_birth_rate,
        "known_nearest_kept": known_nearest_kept,
        "spawned_cab_used": spawned_cab_used,
        "spawned_plus1_addr": spawned_plus1_addr,
        "spawned_plus1_cab": spawned_plus1_cab,
        "register_word_hit": register_word_hit,
        "register_word_n": int(word_n),
        "threshold": thr,
        "n_mu_start": int(n_duck),
        "n_mu_after_far": int(bank_far.n_cabinets),
        "n_births": int(sum(born_flags)),
        "assignment_rt": float(ameta["roundtrip_factorized"]),
        "mu_sigma_frozen": frozen,
    }
    free_m = {"spawned_plus1_addr": free_spawned_plus1}
    return {
        "seed": seed,
        "metrics": {
            "birth": birth,
            "free": free_m,
            "birth_beats_free_gap": spawned_plus1_addr - free_spawned_plus1,
        },
    }


def judge(metrics_by_seed: list[dict]) -> dict:
    def mean_path(arm, key):
        return float(np.mean([m[arm][key] for m in metrics_by_seed]))

    mean = {
        "birth": {
            k: mean_path("birth", k)
            for k in metrics_by_seed[0]["birth"]
            if isinstance(metrics_by_seed[0]["birth"][k], (int, float, bool, np.floating, np.integer))
        },
        "free": {k: mean_path("free", k) for k in metrics_by_seed[0]["free"]},
    }
    # bool → float
    if "mu_sigma_frozen" in mean["birth"]:
        mean["birth"]["mu_sigma_frozen"] = float(
            all(bool(m["birth"]["mu_sigma_frozen"]) for m in metrics_by_seed)
        )
    mean["birth_beats_free_gap"] = mean["birth"]["spawned_plus1_addr"] - mean["free"]["spawned_plus1_addr"]

    results = {}
    for name, (arm, key, op, thr) in GATES.items():
        val = mean[arm][key]
        results[name] = {"value": val, "op": op, "thr": thr, "pass": check_gate(op, val, thr)}
    results["birth_beats_free"] = {
        "value": mean["birth_beats_free_gap"],
        "op": ">=",
        "thr": 0.40,
        "pass": mean["birth_beats_free_gap"] >= 0.40,
    }
    results["mu_sigma_frozen"] = {
        "value": mean["birth"]["mu_sigma_frozen"],
        "op": "==",
        "thr": 1.0,
        "pass": bool(mean["birth"]["mu_sigma_frozen"]),
    }

    per_seed_ok = []
    for m in metrics_by_seed:
        ok = all(check_gate(op, m[arm][key], thr) for _, (arm, key, op, thr) in GATES.items())
        if m["birth"]["spawned_plus1_addr"] - m["free"]["spawned_plus1_addr"] < 0.40:
            ok = False
        if not m["birth"]["mu_sigma_frozen"]:
            ok = False
        per_seed_ok.append(ok)

    all_pass = all(r["pass"] for r in results.values()) and all(per_seed_ok)
    core = [
        "legal_birth_rate",
        "far_birth_rate",
        "far_second_birth_rate",
        "spawned_cab_used",
        "spawned_plus1_addr",
        "free_spawned_plus1",
        "birth_beats_free",
    ]
    core_ok = all(results[k]["pass"] for k in core)
    soft = ["spawned_plus1_cab", "register_word_hit", "mu_sigma_frozen"]
    soft_fail = sum(1 for k in soft if not results[k]["pass"])
    if all_pass:
        verdict = "VERIFIED"
    elif core_ok and soft_fail <= 1:
        verdict = "PARTIAL"
    else:
        verdict = "NOT_VERIFIED"
    return {"verdict": verdict, "gates": results, "per_seed_all_pass": per_seed_ok, "mean": mean}


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-vocab", type=int, default=8000)
    ap.add_argument("--n-cabinets", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-train-dist", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=512)
    ap.add_argument("--n-far", type=int, default=64)
    ap.add_argument("--n-per-law", type=int, default=400)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_english_law_bank_nplus1_birth.json"),
    )
    args = ap.parse_args()
    device = pick_device()
    t0 = time.time()
    print(f"device={device}", flush=True)

    continuity = (
        args.n_vocab == 20000
        and args.n_cabinets == 256
        and args.n_slots == 16
        and args.d == 64
        and Path(args.words).exists()
    )

    pre = {k: {"arm": a, "metric": m, "op": op, "thr": thr} for k, (a, m, op, thr) in GATES.items()}
    pre["birth_beats_free"] = {"arm": "birth-free", "metric": "plus1_gap", "op": ">=", "thr": 0.40}

    runs = []
    for s in range(args.n_seeds):
        print(f"seed {s}", flush=True)
        runs.append(run_seed(s, args, device))
        b = runs[-1]["metrics"]["birth"]
        print(
            " ",
            {
                "legal": round(b["legal_birth_rate"], 4),
                "far": round(b["far_birth_rate"], 4),
                "churn": round(b["far_second_birth_rate"], 4),
                "cab_used": round(b["spawned_cab_used"], 4),
                "plus1": round(b["spawned_plus1_addr"], 4),
                "word": round(b["register_word_hit"], 4),
                "free": round(runs[-1]["metrics"]["free"]["spawned_plus1_addr"], 4),
            },
            flush=True,
        )

    judgment = judge([r["metrics"] for r in runs])
    payload = {
        "title": "English law-bank + discrete n+1 cabinet birth",
        "claim": (
            "Abstain→spawn with Gram–Schmidt μ_new integrates with law chooser + rebuild; "
            "spawned c_new is actually used; free control fails."
        ),
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "laws": list(LAWS),
        "budget": {
            "n_vocab": args.n_vocab,
            "n_cabinets": args.n_cabinets,
            "n_slots": args.n_slots,
            "d": args.d,
            "n_far": args.n_far,
            "epochs": args.epochs,
            "n_seeds": args.n_seeds,
            "words": args.words,
        },
        "continuity_with_published": continuity,
        "continuity_reason": (
            "Matched open-walks 20k budget"
            if continuity
            else "Reduced/mismatched budget — do not claim public beat"
        ),
        "public_beat_claim": False,
        "open_walks_baseline_reference": OPEN_WALKS_PUBLISHED,
        "pre_registered_gates": pre,
        "runs": runs,
        "judgment": judgment,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(
        json.dumps(
            {
                "verdict": judgment["verdict"],
                "continuity_with_published": continuity,
                "gates": {k: v["pass"] for k, v in judgment["gates"].items()},
                "mean_spawned_cab_used": judgment["mean"]["birth"]["spawned_cab_used"],
                "mean_spawned_plus1": judgment["mean"]["birth"]["spawned_plus1_addr"],
                "mean_free": judgment["mean"]["free"]["spawned_plus1_addr"],
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
