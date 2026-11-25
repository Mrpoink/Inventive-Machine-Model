#!/usr/bin/env python3
"""
Spectral stability vs CES-optional readout (follow-on to IMM-51 fuse PASS).

Claim:
  1) Recurrent spectral stability (unit-norm keys, β∈[0,2]) controls rollout
     drift on *unseen* laws — fused SM-RLS/Delta layer alone, no CES.
  2) CES remains an *optional* readout stabilizer for *known discrete* laws
     only — not required for unseen-law drift control; without discrete law-id
     CES does not rescue unseen rollouts.

Pre-registered gates (frozen before first run).
Mode bits banned. public_beat_claim=false. is_general_model=false.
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

from experiment_contractive_es_emit import (
    LAWS,
    OrthoNormLattice,
    apply_law_cs,
    cos_mean,
    energy_score_beta1,
    make_parent,
)
from experiment_shared_rls_delta_layer import (
    RIDGE_LAMBDA,
    fused_sm_delta_step,
    init_fused_state,
    unit,
)

# ---------------------------------------------------------------------------
# Pre-registered gates
# ---------------------------------------------------------------------------

SPECTRAL_OPNORM_MAX = 1.0 + 1e-6  # ||I−βkkᵀ||₂ ≤ 1 for unit k, β∈[0,2]
UNSEEN_T4_PATH_COS_MIN = 0.85
UNSEEN_T4_ADDR_MIN = 0.75
UNSTABLE_MARGIN = 0.15  # stable must beat β>2 / non-unit by this on path cos
KNOWN_CES_T1_MIN = 0.90  # optional CES on known discrete laws
UNSEEN_CES_NO_LAW_MAX = 0.35  # CES without discrete law-id must not fake unseen


def check_gate(op: str, val: float, thr: float) -> bool:
    if op == ">=":
        return float(val) >= thr
    if op == "<=":
        return float(val) <= thr
    if op == "<":
        return float(val) < thr
    if op == ">":
        return float(val) > thr
    raise ValueError(op)


# ---------------------------------------------------------------------------
# Spectral lemma
# ---------------------------------------------------------------------------


def write_jacobian_opnorm(beta: float, k: np.ndarray) -> float:
    """‖I − β k kᵀ‖₂ for (possibly non-unit) key k."""
    k = np.asarray(k, dtype=np.float64).reshape(-1)
    d = k.shape[0]
    M = np.eye(d) - float(beta) * np.outer(k, k)
    return float(np.linalg.norm(M, ord=2))


def spectral_scan(rng: np.random.Generator, d: int = 32, n_trials: int = 48) -> dict:
    """Unit-norm + β∈[0,2] stay ≤1; violations exceed."""
    betas_ok = [0.0, 0.5, 1.0, 1.5, 2.0]
    betas_bad = [2.5, 3.0]
    unit_ok, unit_bad, nonunit = [], [], []
    for _ in range(n_trials):
        k = rng.normal(size=d)
        ku = unit(k)
        kn = k / (0.3 + abs(rng.normal()))  # deliberately non-unit scale
        for b in betas_ok:
            unit_ok.append(write_jacobian_opnorm(b, ku))
        for b in betas_bad:
            unit_bad.append(write_jacobian_opnorm(b, ku))
        nonunit.append(write_jacobian_opnorm(1.0, kn))
        nonunit.append(write_jacobian_opnorm(2.0, kn))

    max_unit_ok = float(np.max(unit_ok))
    min_unit_bad = float(np.min(unit_bad))
    min_nonunit = float(np.min(nonunit))
    lemma_pass = (
        max_unit_ok <= SPECTRAL_OPNORM_MAX
        and min_unit_bad > 1.0 + 1e-3
        and min_nonunit > 1.0 + 1e-3
    )
    return {
        "max_opnorm_unit_beta02": max_unit_ok,
        "min_opnorm_unit_beta_gt2": min_unit_bad,
        "min_opnorm_nonunit_beta12": min_nonunit,
        "mean_opnorm_unit_beta02": float(np.mean(unit_ok)),
        "lemma_pass": bool(lemma_pass),
        "n_trials": n_trials,
        "d": d,
    }


# ---------------------------------------------------------------------------
# Fused recurrent law map + rollout
# ---------------------------------------------------------------------------


def bind_law_demos_fused(
    sx: np.ndarray,
    sy: np.ndarray,
    *,
    beta: float | None = None,
    unit_keys: bool = True,
    ridge: float = RIDGE_LAMBDA,
) -> np.ndarray:
    """
    Bind (x→y) demos into fused S. Default beta=None → adaptive SM-RLS
    (spectral-stable under unit keys). Explicit β used for Householder /
    adversarial β>2 stress. unit_keys=False scales keys off the unit sphere.
    """
    d = sx.shape[-1]
    S, P = init_fused_state(d, d, ridge=ridge)
    for i in range(len(sx)):
        k = sx[i].astype(np.float64)
        v = sy[i].astype(np.float64)
        if unit_keys:
            S, P = fused_sm_delta_step(
                S, P, k, v, beta=beta, normalize_key=True
            )
        else:
            # Adversarial: scale key away from unit to break spectral bound.
            k = k * (2.5 + float(i % 3))
            b = 1.0 if beta is None else float(beta)
            S, P = fused_sm_delta_step(
                S, P, k, v, beta=b, normalize_key=False
            )
    return S


def rollout_with_S(
    S: np.ndarray,
    x0: np.ndarray,
    *,
    T: int,
    unit_query: bool = True,
) -> np.ndarray:
    """Free recurrent rollout ŷ_{t+1} = S @ q(x_t); returns (T+1, d) including x0."""
    xs = [x0.astype(np.float64).copy()]
    cur = xs[0]
    for _ in range(T):
        q = unit(cur) if unit_query else cur
        nxt = S @ q
        n = float(np.linalg.norm(nxt)) + 1e-12
        cur = nxt / n
        xs.append(cur)
    return np.stack(xs, axis=0)


def addr_of(lat: OrthoNormLattice, x: np.ndarray) -> int:
    a, _c, _s = lat.encode(x.astype(np.float32)[None, :])
    return int(a[0])


def eval_rollout_arm(
    lat: OrthoNormLattice,
    parent: np.ndarray,
    law_id: int,
    *,
    n_demos: int,
    n_queries: int,
    T: int,
    rng: np.random.Generator,
    beta: float | None,
    unit_keys: bool,
) -> dict:
    """Bind demos under one law; rollout T steps from held starts; score path/addr."""
    cabs = np.arange(lat.n_cabinets)
    slots = np.arange(lat.n_slots)
    # demos
    demo_c = rng.choice(cabs, size=n_demos)
    demo_s = rng.choice(slots, size=n_demos)
    sx = lat.pack(demo_c, demo_s)
    # apply_law_cs is per-scalar in CES — vectorize manually
    sy_c = np.empty_like(demo_c)
    sy_s = np.empty_like(demo_s)
    for i in range(n_demos):
        sy_c[i], sy_s[i] = apply_law_cs(
            int(demo_c[i]), int(demo_s[i]), LAWS[law_id], parent, lat.n_slots
        )
    sy = lat.pack(sy_c, sy_s)
    S = bind_law_demos_fused(sx, sy, beta=beta, unit_keys=unit_keys)

    path_cos_t = {t: [] for t in range(1, T + 1)}
    addr_ok_t = {t: [] for t in range(1, T + 1)}
    for _ in range(n_queries):
        c0 = int(rng.choice(cabs))
        s0 = int(rng.choice(slots))
        x0 = lat.pack(np.array([c0]), np.array([s0]))[0]
        # Adaptive RLS map uses raw x (half_icl orientation); unit query for β writes.
        unit_query = beta is not None
        pred = rollout_with_S(S, x0, T=T, unit_query=unit_query)
        # gold rollout
        cur_c, cur_s = c0, s0
        gold = [x0]
        for t in range(T):
            cur_c, cur_s = apply_law_cs(cur_c, cur_s, LAWS[law_id], parent, lat.n_slots)
            gold.append(lat.pack(np.array([cur_c]), np.array([cur_s]))[0])
            path_cos_t[t + 1].append(
                cos_mean(pred[t + 1][None, :], gold[t + 1][None, :])
            )
            addr_ok_t[t + 1].append(
                int(addr_of(lat, pred[t + 1]) == cur_c * lat.n_slots + cur_s)
            )

    out = {
        "beta": None if beta is None else float(beta),
        "unit_keys": bool(unit_keys),
        "law": LAWS[law_id],
        "law_id": int(law_id),
        "bind_mode": "adaptive_sm_rls" if beta is None else f"explicit_beta_{beta}",
    }
    for t in range(1, T + 1):
        out[f"t{t}_path_cos"] = float(np.mean(path_cos_t[t]))
        out[f"t{t}_addr"] = float(np.mean(addr_ok_t[t]))
    return out


# ---------------------------------------------------------------------------
# Optional CES on known discrete laws
# ---------------------------------------------------------------------------


class DiscreteLawCES(nn.Module):
    """Small CES head conditioned on discrete law-id (known laws only)."""

    def __init__(self, d: int, n_laws: int, hidden: int = 128):
        super().__init__()
        self.law_emb = nn.Embedding(n_laws, d)
        self.trunk = nn.Sequential(
            nn.Linear(d * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.loc = nn.Linear(hidden, d)
        self.log_scale = nn.Linear(hidden, d)

    def forward(self, x: torch.Tensor, law_id: torch.Tensor):
        h = self.trunk(torch.cat((x, self.law_emb(law_id)), dim=-1))
        return self.loc(h), self.log_scale(h).clamp(-4.0, 1.0)

    def sample(self, x, law_id, n_samples: int):
        loc, log_s = self.forward(x, law_id)
        scale = torch.exp(log_s)
        eps = torch.randn(loc.shape[0], n_samples, loc.shape[1], device=loc.device)
        return loc.unsqueeze(1) + scale.unsqueeze(1) * eps

    def predict(self, x, law_id):
        loc, _ = self.forward(x, law_id)
        return loc


def train_known_ces(
    model: DiscreteLawCES,
    x: np.ndarray,
    y: np.ndarray,
    law_id: np.ndarray,
    *,
    epochs: int,
    seed: int,
    device: torch.device,
    M: int = 8,
) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    xt = torch.tensor(x, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    lt = torch.tensor(law_id, dtype=torch.long)
    model.train()
    for _ in range(epochs):
        loader = DataLoader(
            TensorDataset(xt, yt, lt), batch_size=128, shuffle=True, generator=g
        )
        for xb, yb, lb in loader:
            xb, yb, lb = xb.to(device), yb.to(device), lb.to(device)
            samp = model.sample(xb, lb, M)
            loss = energy_score_beta1(samp, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def eval_ces_addr(
    model: DiscreteLawCES,
    lat: OrthoNormLattice,
    x: np.ndarray,
    y_addr: np.ndarray,
    law_id: np.ndarray | None,
    device: torch.device,
) -> float:
    model.eval()
    xt = torch.tensor(x, dtype=torch.float32, device=device)
    if law_id is None:
        # no discrete law — zero embedding index spam via invalid: use -1 clamped → 0
        # Better: feed zeros by averaging all law embeddings via uniform mix of ids
        # Honesty stress: random law ids (no gold)
        lb = torch.zeros(len(x), dtype=torch.long, device=device)
    else:
        lb = torch.tensor(law_id, dtype=torch.long, device=device)
    pred = model.predict(xt, lb).cpu().numpy()
    ok = 0
    for i in range(len(pred)):
        ok += int(addr_of(lat, pred[i]) == int(y_addr[i]))
    return float(ok / max(len(pred), 1))


# ---------------------------------------------------------------------------
# Judges
# ---------------------------------------------------------------------------


def judge_spectral(lemma: dict) -> dict:
    passed = bool(lemma["lemma_pass"])
    return {
        "verdict": "PASS" if passed else "FAIL",
        "max_opnorm_unit_beta02": lemma["max_opnorm_unit_beta02"],
        "min_opnorm_unit_beta_gt2": lemma["min_opnorm_unit_beta_gt2"],
        "min_opnorm_nonunit": lemma["min_opnorm_nonunit_beta12"],
        "gates": {
            "unit_beta02_le_1": {
                "value": lemma["max_opnorm_unit_beta02"],
                "thr": SPECTRAL_OPNORM_MAX,
                "pass": lemma["max_opnorm_unit_beta02"] <= SPECTRAL_OPNORM_MAX,
            },
            "beta_gt2_gt_1": {
                "value": lemma["min_opnorm_unit_beta_gt2"],
                "thr": 1.0,
                "pass": lemma["min_opnorm_unit_beta_gt2"] > 1.0 + 1e-3,
            },
            "nonunit_gt_1": {
                "value": lemma["min_opnorm_nonunit_beta12"],
                "thr": 1.0,
                "pass": lemma["min_opnorm_nonunit_beta12"] > 1.0 + 1e-3,
            },
        },
    }


def judge_unseen_drift(stable: dict, unstable_beta: dict, unstable_key: dict) -> dict:
    t4_cos = float(stable["t4_path_cos"])
    t4_addr = float(stable["t4_addr"])
    cos_ok = t4_cos >= UNSEEN_T4_PATH_COS_MIN
    addr_ok = t4_addr >= UNSEEN_T4_ADDR_MIN
    beat_beta = t4_cos >= float(unstable_beta["t4_path_cos"]) + UNSTABLE_MARGIN
    beat_key = t4_cos >= float(unstable_key["t4_path_cos"]) + UNSTABLE_MARGIN
    passed = bool(cos_ok and addr_ok and beat_beta and beat_key)
    return {
        "verdict": "PASS" if passed else "FAIL",
        "stable_t4_path_cos": t4_cos,
        "stable_t4_addr": t4_addr,
        "unstable_beta_t4_path_cos": float(unstable_beta["t4_path_cos"]),
        "unstable_key_t4_path_cos": float(unstable_key["t4_path_cos"]),
        "gates": {
            "t4_path_cos": {"value": t4_cos, "thr": UNSEEN_T4_PATH_COS_MIN, "pass": cos_ok},
            "t4_addr": {"value": t4_addr, "thr": UNSEEN_T4_ADDR_MIN, "pass": addr_ok},
            "beats_beta_gt2": {
                "value": t4_cos - float(unstable_beta["t4_path_cos"]),
                "thr": UNSTABLE_MARGIN,
                "pass": beat_beta,
            },
            "beats_nonunit_keys": {
                "value": t4_cos - float(unstable_key["t4_path_cos"]),
                "thr": UNSTABLE_MARGIN,
                "pass": beat_key,
            },
        },
    }


def judge_ces_optional(known_ces_t1: float, unseen_ces_no_law: float) -> dict:
    known_ok = known_ces_t1 >= KNOWN_CES_T1_MIN
    unseen_honest = unseen_ces_no_law <= UNSEEN_CES_NO_LAW_MAX
    # CES optional: known PASS possible; unseen without law-id stays weak
    passed = bool(known_ok and unseen_honest)
    return {
        "verdict": "PASS" if passed else "FAIL",
        "known_ces_t1_addr": float(known_ces_t1),
        "unseen_ces_no_law_id_addr": float(unseen_ces_no_law),
        "gates": {
            "known_ces_optional_works": {
                "value": known_ces_t1,
                "thr": KNOWN_CES_T1_MIN,
                "pass": known_ok,
            },
            "unseen_ces_without_law_weak": {
                "value": unseen_ces_no_law,
                "thr": UNSEEN_CES_NO_LAW_MAX,
                "pass": unseen_honest,
            },
        },
        "reading": (
            "CES stabilizes known discrete laws optionally; "
            "without law-id it does not control unseen rollouts — "
            "spectral fused path carries unseen drift."
        ),
    }


# ---------------------------------------------------------------------------
# Seed
# ---------------------------------------------------------------------------


def run_seed(args, seed: int, device: torch.device) -> dict:
    print(f"seed {seed}", flush=True)
    rng = np.random.default_rng(seed)
    lat = OrthoNormLattice(args.n_cabinets, args.n_slots, args.d, seed)
    parent = make_parent(args.n_cabinets)

    lemma = spectral_scan(rng, d=args.d, n_trials=args.n_spectral_trials)

    # Hold out last law as unseen; train CES on the rest (known discrete).
    unseen_law = len(LAWS) - 1  # hypernym_move
    known_laws = list(range(unseen_law))

    # --- Unseen-law fused rollouts ---
    # Stable: adaptive SM-RLS under unit-norm keys (spectral regime).
    stable = eval_rollout_arm(
        lat,
        parent,
        unseen_law,
        n_demos=args.n_demos,
        n_queries=args.n_queries,
        T=args.T,
        rng=np.random.default_rng(seed + 11),
        beta=None,
        unit_keys=True,
    )
    # Unstable: β>2 Householder-overshoot on unit keys.
    unstable_beta = eval_rollout_arm(
        lat,
        parent,
        unseen_law,
        n_demos=args.n_demos,
        n_queries=args.n_queries,
        T=args.T,
        rng=np.random.default_rng(seed + 11),
        beta=3.0,
        unit_keys=True,
    )
    # Unstable: non-unit keys (spectral violation) with β=1 writes.
    unstable_key = eval_rollout_arm(
        lat,
        parent,
        unseen_law,
        n_demos=args.n_demos,
        n_queries=args.n_queries,
        T=args.T,
        rng=np.random.default_rng(seed + 11),
        beta=1.0,
        unit_keys=False,
    )

    # --- Optional CES on known laws ---
    xs, ys, lids, yaddr = [], [], [], []
    for li in known_laws:
        c = rng.integers(0, args.n_cabinets, size=args.n_ces_train // len(known_laws))
        s = rng.integers(0, args.n_slots, size=len(c))
        x = lat.pack(c, s)
        yc = np.empty_like(c)
        ys_ = np.empty_like(s)
        for i in range(len(c)):
            yc[i], ys_[i] = apply_law_cs(int(c[i]), int(s[i]), LAWS[li], parent, lat.n_slots)
        y = lat.pack(yc, ys_)
        xs.append(x)
        ys.append(y)
        lids.append(np.full(len(c), li, dtype=np.int64))
        yaddr.append(yc * lat.n_slots + ys_)
    x_tr = np.concatenate(xs)
    y_tr = np.concatenate(ys)
    law_tr = np.concatenate(lids)
    addr_tr = np.concatenate(yaddr)

    ces = DiscreteLawCES(args.d, n_laws=len(LAWS), hidden=args.hidden).to(device)
    train_known_ces(
        ces, x_tr, y_tr, law_tr, epochs=args.ces_epochs, seed=seed + 3, device=device
    )

    # known eval
    te_n = args.n_ces_eval
    te_li = rng.choice(known_laws, size=te_n)
    te_c = rng.integers(0, args.n_cabinets, size=te_n)
    te_s = rng.integers(0, args.n_slots, size=te_n)
    te_x = lat.pack(te_c, te_s)
    te_yc = np.empty(te_n, dtype=np.int64)
    te_ys = np.empty(te_n, dtype=np.int64)
    for i in range(te_n):
        te_yc[i], te_ys[i] = apply_law_cs(
            int(te_c[i]), int(te_s[i]), LAWS[int(te_li[i])], parent, lat.n_slots
        )
    te_addr = te_yc * lat.n_slots + te_ys
    known_ces_t1 = eval_ces_addr(ces, lat, te_x, te_addr, te_li, device)

    # unseen eval without discrete law-id (zeros) — must stay weak
    ue_c = rng.integers(0, args.n_cabinets, size=te_n)
    ue_s = rng.integers(0, args.n_slots, size=te_n)
    ue_x = lat.pack(ue_c, ue_s)
    ue_yc = np.empty(te_n, dtype=np.int64)
    ue_ys = np.empty(te_n, dtype=np.int64)
    for i in range(te_n):
        ue_yc[i], ue_ys[i] = apply_law_cs(
            int(ue_c[i]), int(ue_s[i]), LAWS[unseen_law], parent, lat.n_slots
        )
    ue_addr = ue_yc * lat.n_slots + ue_ys
    unseen_ces_no_law = eval_ces_addr(ces, lat, ue_x, ue_addr, None, device)

    # honesty: cold fused without demos → chance-ish
    S_cold, _ = init_fused_state(args.d, args.d)
    cold_ok = 0
    for i in range(min(te_n, 64)):
        pred = rollout_with_S(S_cold, ue_x[i], T=1)[1]
        cold_ok += int(addr_of(lat, pred) == int(ue_addr[i]))
    cold_addr = float(cold_ok / max(min(te_n, 64), 1))

    return {
        "seed": seed,
        "spectral": lemma,
        "unseen_law": LAWS[unseen_law],
        "known_laws": [LAWS[i] for i in known_laws],
        "rollout_stable": stable,
        "rollout_unstable_beta3": unstable_beta,
        "rollout_unstable_nonunit": unstable_key,
        "ces_known_t1_addr": known_ces_t1,
        "ces_unseen_no_law_id_addr": unseen_ces_no_law,
        "cold_fused_no_demos_addr": cold_addr,
        "ces_optional_for_known_only": True,
        "mode_bits_banned": True,
    }


def aggregate(runs: list[dict]) -> dict:
    lemma = {
        "max_opnorm_unit_beta02": float(
            np.mean([r["spectral"]["max_opnorm_unit_beta02"] for r in runs])
        ),
        "min_opnorm_unit_beta_gt2": float(
            np.mean([r["spectral"]["min_opnorm_unit_beta_gt2"] for r in runs])
        ),
        "min_opnorm_nonunit_beta12": float(
            np.mean([r["spectral"]["min_opnorm_nonunit_beta12"] for r in runs])
        ),
        "lemma_pass": all(r["spectral"]["lemma_pass"] for r in runs),
    }
    spectral_j = judge_spectral(lemma)

    def mean_rollout(key: str) -> dict:
        keys = [k for k in runs[0][key] if k.startswith("t")]
        out = {k: float(np.mean([r[key][k] for r in runs])) for k in keys}
        out["beta"] = runs[0][key]["beta"]
        out["unit_keys"] = runs[0][key]["unit_keys"]
        out["law"] = runs[0][key]["law"]
        return out

    stable = mean_rollout("rollout_stable")
    ub = mean_rollout("rollout_unstable_beta3")
    uk = mean_rollout("rollout_unstable_nonunit")
    unseen_j = judge_unseen_drift(stable, ub, uk)

    known_ces = float(np.mean([r["ces_known_t1_addr"] for r in runs]))
    unseen_ces = float(np.mean([r["ces_unseen_no_law_id_addr"] for r in runs]))
    ces_j = judge_ces_optional(known_ces, unseen_ces)

    cold = float(np.mean([r["cold_fused_no_demos_addr"] for r in runs]))
    cold_ok = cold <= 0.20  # ~chance on large catalog

    overall = (
        "PASS"
        if (
            spectral_j["verdict"] == "PASS"
            and unseen_j["verdict"] == "PASS"
            and ces_j["verdict"] == "PASS"
            and cold_ok
        )
        else "FAIL"
    )
    return {
        "overall": overall,
        "spectral": {"mean": lemma, "judge": spectral_j},
        "unseen_rollout": {
            "stable": stable,
            "unstable_beta3": ub,
            "unstable_nonunit": uk,
            "judge": unseen_j,
        },
        "ces_optional": {
            "known_t1_addr": known_ces,
            "unseen_no_law_id_addr": unseen_ces,
            "judge": ces_j,
        },
        "cold_fused_no_demos_addr": cold,
        "cold_honesty_pass": cold_ok,
        "public_beat_claim": False,
        "is_general_model": False,
        "mode_bits_banned": True,
        "depends_on_fuse": "IMM-51 shared RLS-Delta PASS",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--n-cabinets", type=int, default=32)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--T", type=int, default=4)
    ap.add_argument("--n-demos", type=int, default=128)
    ap.add_argument("--n-queries", type=int, default=48)
    ap.add_argument("--n-spectral-trials", type=int, default=48)
    ap.add_argument("--n-ces-train", type=int, default=2048)
    ap.add_argument("--n-ces-eval", type=int, default=256)
    ap.add_argument("--ces-epochs", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument(
        "--out",
        default=str(
            root / "public" / "data" / "experiment_spectral_stability_ces_optional.json"
        ),
    )
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cpu")
    runs = [run_seed(args, seed, device) for seed in range(args.n_seeds)]
    agg = aggregate(runs)
    payload = {
        "title": "Spectral stability + CES-optional readout (IMM-51 follow-on)",
        "elapsed_sec": time.time() - t0,
        "args": vars(args),
        "runs": runs,
        "aggregate": agg,
        "cross_ref": {
            "shared_rls_delta": "docs/shared-rls-delta-layer-verdict.md",
            "contractive_es": "docs/contractive-es-emit-verdict.md",
            "rls_ces_walk_bridge": "docs/rls-ces-walk-bridge-verdict.md",
            "sequence_delta": "docs/sequence-delta-dynamics-verdict.md",
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(
        json.dumps(
            {
                "wrote": str(out),
                "overall": agg["overall"],
                "spectral": agg["spectral"]["judge"]["verdict"],
                "unseen_drift": agg["unseen_rollout"]["judge"]["verdict"],
                "ces_optional": agg["ces_optional"]["judge"]["verdict"],
                "stable_t4_cos": agg["unseen_rollout"]["judge"]["stable_t4_path_cos"],
                "stable_t4_addr": agg["unseen_rollout"]["judge"]["stable_t4_addr"],
                "known_ces_t1": agg["ces_optional"]["known_t1_addr"],
                "unseen_ces_no_law": agg["ces_optional"]["unseen_no_law_id_addr"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
