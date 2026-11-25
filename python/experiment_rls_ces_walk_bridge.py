#!/usr/bin/env python3
"""
RLS / CES walk-bridge two-lever gate (IMM-50).

Lever 1 — Pre-whitened keys or Sherman–Morrison RLS vs plain LMS
  Claim: online ridge-equivalent in one sequential pass.
  Metrics: half_icl acc@0.8 / emb_cos vs ridge and Delta-LMS (IMM-49 anchors).

Lever 2 — Condition Contractive ES head on continuous context state/operator
  from e2e_Lk (pooled continuous features) or seq-Delta (S_t @ x), not discrete
  gold-k.
  Claim: puts CES onto public fair walks (not gold-k only).
  Metrics: fair walks held cos, all_sup, half_icl; cold honesty.

Mode bits banned. public_beat_claim false unless earned. is_general_model=false.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_controlled_emb_loop13_icl_tokenizer import ortho_maps
from experiment_controlled_emb_loop14_icl_closedform import predict_closedform
from experiment_fair_tf_benchmark import (
    build_episodes,
    eval_middle_pred,
    eval_procrustes_episodes,
    score,
)
from experiment_imm3_public_recheck import PUBLISHED
from experiment_open_english_walks_compare import (
    EmbMiddle,
    build_open_english_tokenizer,
    make_dataset,
    train_middle,
)

# ---------------------------------------------------------------------------
# Lever 1 — online ridge forms
# ---------------------------------------------------------------------------

RIDGE_LAMBDA = 1e-2
RIDGE_ANCHOR_ACC = 0.7265625  # IMM-49 half_icl ridge
DELTA_LMS_ANCHOR_ACC = 0.6328125
PROCRUSTES_ANCHOR_ACC = 0.5546875
# PASS if one-pass online form matches ridge within this absolute acc gap
LEVER1_RIDGE_MATCH_EPS = 0.03
# and closes most of the ridge−Delta gap (or beats Delta)
LEVER1_CLOSE_FRAC = 0.70


def _normalize_rows(p: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(p, axis=-1, keepdims=True) + 1e-8
    return (p / n).astype(np.float32)


def delta_lms_predict(
    sx: np.ndarray,
    sy: np.ndarray,
    qx: np.ndarray,
    *,
    n_passes: int = 4,
    eta: float = 1.0,
) -> np.ndarray:
    """Plain normalized LMS / Delta: W ← W + η (y−Wx) xᵀ / ‖x‖²."""
    b, k, d = sx.shape
    out = np.zeros((b, d), dtype=np.float32)
    for bi in range(b):
        w = np.zeros((d, d), dtype=np.float64)
        for _ in range(n_passes):
            for i in range(k):
                x = sx[bi, i].astype(np.float64)
                y = sy[bi, i].astype(np.float64)
                xn2 = float(x @ x) + 1e-12
                err = y - (w @ x)
                w += float(eta) * np.outer(err, x) / xn2
        pred = (w @ qx[bi].astype(np.float64)).astype(np.float32)
        out[bi] = pred
    return _normalize_rows(out)


def whitened_lms_one_pass(
    sx: np.ndarray,
    sy: np.ndarray,
    qx: np.ndarray,
    *,
    ridge: float = RIDGE_LAMBDA,
) -> np.ndarray:
    """
    ZCA-whiten support keys, then a single LMS pass in published-ridge
    orientation (pred = x @ θ) on whitened keys. Query whitened the same way.
    """
    b, k, d = sx.shape
    out = np.zeros((b, d), dtype=np.float32)
    eye = np.eye(d, dtype=np.float64)
    for bi in range(b):
        X = sx[bi].astype(np.float64)  # (K,d)
        Y = sy[bi].astype(np.float64)
        cov = (X.T @ X) / max(k, 1) + ridge * eye
        evals, evecs = np.linalg.eigh(cov)
        evals = np.clip(evals, 1e-8, None)
        white = (evecs * (1.0 / np.sqrt(evals))) @ evecs.T
        Xw = X @ white.T
        qw = (white @ qx[bi].astype(np.float64))
        theta = np.zeros((d, d), dtype=np.float64)
        for i in range(k):
            x = Xw[i]
            y = Y[i]
            xn2 = float(x @ x) + 1e-12
            err = y - (x @ theta)
            theta += np.outer(x, err) / xn2
        pred = (qw @ theta).astype(np.float32)
        out[bi] = pred
    return _normalize_rows(out)


def sherman_morrison_rls_one_pass(
    sx: np.ndarray,
    sy: np.ndarray,
    qx: np.ndarray,
    *,
    ridge: float = RIDGE_LAMBDA,
) -> np.ndarray:
    """
    One sequential pass of matrix RLS matching published ridge ICL orientation.

    Published ridge (loop14): θ = (XᵀX + λI)^{-1} XᵀY, pred = q @ θ
    (same as apply_map with W=θᵀ). Online Sherman–Morrison:

      P ← (Σ xxᵀ + λI)^{-1}   (init P = I/λ)
      θ ← θ + (P x) errᵀ / (1 + xᵀ P x)   where err = y − θᵀ x, pred=x@θ
      P ← P − (P x)(P x)ᵀ / (1 + xᵀ P x)

    After one pass over K demos this equals batch ridge (same λ).
    """
    b, k, d = sx.shape
    out = np.zeros((b, d), dtype=np.float32)
    for bi in range(b):
        p = np.eye(d, dtype=np.float64) / float(ridge)
        theta = np.zeros((d, d), dtype=np.float64)
        for i in range(k):
            x = sx[bi, i].astype(np.float64)
            y = sy[bi, i].astype(np.float64)
            px = p @ x
            den = 1.0 + float(x @ px)
            err = y - (x @ theta)
            theta = theta + np.outer(px, err) / den
            p = p - np.outer(px, px) / den
        pred = (qx[bi].astype(np.float64) @ theta).astype(np.float32)
        out[bi] = pred
    return _normalize_rows(out)


def judge_lever1(metrics: dict) -> dict:
    ridge = float(metrics["ridge"]["acc_cos80"])
    delta = float(metrics["delta_lms_4pass"]["acc_cos80"])
    rls = float(metrics["sm_rls_1pass"]["acc_cos80"])
    whitened = float(metrics["whitened_lms_1pass"]["acc_cos80"])
    plain1 = float(metrics["delta_lms_1pass"]["acc_cos80"])

    gap = max(ridge - delta, 1e-9)
    best_online = max(rls, whitened)
    best_who = "sm_rls_1pass" if rls >= whitened else "whitened_lms_1pass"
    match_ridge = abs(best_online - ridge) <= LEVER1_RIDGE_MATCH_EPS
    closes = (best_online - delta) >= LEVER1_CLOSE_FRAC * gap
    beats_plain1 = best_online > plain1 + 0.01
    # Claim is online ridge-equivalent in ONE sequential pass — match ridge is load-bearing
    passed = bool(match_ridge and (closes or best_online >= ridge - 1e-9) and beats_plain1)
    return {
        "verdict": "PASS" if passed else "FAIL",
        "best_online_who": best_who,
        "best_online_acc80": best_online,
        "ridge_acc80": ridge,
        "delta_lms_4pass_acc80": delta,
        "delta_lms_1pass_acc80": plain1,
        "sm_rls_1pass_acc80": rls,
        "whitened_lms_1pass_acc80": whitened,
        "abs_gap_to_ridge": abs(best_online - ridge),
        "match_ridge": match_ridge,
        "closes_ridge_delta_gap": closes,
        "beats_plain_1pass": beats_plain1,
        "gates": {
            "ridge_match_eps": LEVER1_RIDGE_MATCH_EPS,
            "close_frac": LEVER1_CLOSE_FRAC,
        },
    }


# ---------------------------------------------------------------------------
# Lever 2 — continuous-context CES on public fair walks
# ---------------------------------------------------------------------------


def energy_score_beta1(samples: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    term1 = torch.linalg.norm(samples - y.unsqueeze(1), dim=-1).mean(dim=1)
    diff = samples.unsqueeze(2) - samples.unsqueeze(1)
    pairwise = torch.linalg.norm(diff, dim=-1)
    m = samples.shape[1]
    mask = ~torch.eye(m, dtype=torch.bool, device=samples.device)
    term2 = pairwise[:, mask].view(samples.shape[0], m, m - 1).mean(dim=(1, 2))
    return (term1 - 0.5 * term2).mean()


class ContinuousContextES(nn.Module):
    """
    Contractive-ES style head conditioned on a continuous context vector
    (e2e pooled features or seq-Delta operator applied to x), NOT discrete gold-k.
    """

    def __init__(self, d: int, hidden: int = 256):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(d * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.loc = nn.Linear(hidden, d)
        self.log_scale = nn.Linear(hidden, d)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor):
        h = self.trunk(torch.cat((x, ctx), dim=-1))
        return self.loc(h), self.log_scale(h).clamp(-4.0, 1.0)

    def sample(self, x: torch.Tensor, ctx: torch.Tensor, n_samples: int) -> torch.Tensor:
        loc, log_s = self.forward(x, ctx)
        scale = torch.exp(log_s)
        eps = torch.randn(loc.shape[0], n_samples, loc.shape[1], device=loc.device)
        return loc.unsqueeze(1) + scale.unsqueeze(1) * eps

    def predict(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        loc, _ = self.forward(x, ctx)
        return loc


def seq_delta_operator_ctx(sx: np.ndarray, sy: np.ndarray, qx: np.ndarray) -> np.ndarray:
    """
    Build continuous context = S @ q from one-pass seq-Delta / LMS state on demos.
    S plays the role of a continuous walk operator (IMM-47 spirit).
    """
    b, k, d = sx.shape
    out = np.zeros((b, d), dtype=np.float32)
    for bi in range(b):
        s = np.eye(d, dtype=np.float64)  # start as identity operator
        for i in range(k):
            x = sx[bi, i].astype(np.float64)
            y = sy[bi, i].astype(np.float64)
            xn2 = float(x @ x) + 1e-12
            # Delta: S ← S(I − β xxᵀ/‖x‖²) + β y xᵀ/‖x‖²  with β=1
            # equivalent write toward map y ≈ S x
            err = y - (s @ x)
            s = s + np.outer(err, x) / xn2
        ctx = (s @ qx[bi].astype(np.float64)).astype(np.float32)
        n = float(np.linalg.norm(ctx)) + 1e-8
        out[bi] = ctx / n
    return out


def e2e_pooled_ctx(sx: np.ndarray, sy: np.ndarray, qx: np.ndarray) -> np.ndarray:
    """
    e2e_Lk continuous spirit: pool demo transitions + query as continuous state
    (no discrete argmax-k). ctx = normalize(mean(sy−sx) + mean(sy) + q).
    """
    dy = (sy - sx).mean(axis=1)
    pooled_y = sy.mean(axis=1)
    ctx = dy + pooled_y + qx
    return _normalize_rows(ctx)


def train_ces_walk(
    model: ContinuousContextES,
    x: np.ndarray,
    y: np.ndarray,
    ctx: np.ndarray,
    epochs: int,
    seed: int,
    device: torch.device,
    *,
    m_samples: int = 8,
    tau: float = 0.05,
) -> None:
    """ES β=1 + small basin noise on x (contractive spirit) for walk map fit."""
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    model.train()
    xt = torch.tensor(x, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    ct = torch.tensor(ctx, dtype=torch.float32)
    for _ in range(epochs):
        loader = DataLoader(
            TensorDataset(xt, yt, ct), batch_size=128, shuffle=True, generator=g
        )
        for xb, yb, cb in loader:
            xb, yb, cb = xb.to(device), yb.to(device), cb.to(device)
            if tau > 0:
                xb = xb + tau * torch.randn_like(xb)
            samples = model.sample(xb, cb, m_samples)
            loss = energy_score_beta1(samples, yb)
            # mild normalize pull
            loc = model.predict(xb, cb)
            pc = F.normalize(loc, dim=-1)
            gc = F.normalize(yb, dim=-1)
            loss = loss + 0.25 * (1 - (pc * gc).sum(-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def eval_ces_pred(model: ContinuousContextES, x, ctx, device) -> np.ndarray:
    model.eval()
    pred = model.predict(
        torch.tensor(x, device=device), torch.tensor(ctx, device=device)
    ).cpu().numpy()
    return _normalize_rows(pred)


def make_sup_ctx_identity(x: np.ndarray) -> np.ndarray:
    """Supervised continuous prior: ctx = x (state-as-operator seed; no gold-k)."""
    return _normalize_rows(x.copy())


def make_sup_ctx_zero(x: np.ndarray) -> np.ndarray:
    return np.zeros_like(x, dtype=np.float32)


def judge_lever2(metrics: dict, emb_all: dict, emb_walks: float | None) -> dict:
    """
    PASS only if continuous-CES (e2e or seq-Delta ctx, not gold-k) lands on
    public fair walk headlines, with cold honesty intact.

    Load-bearing: half_icl with continuous operator/state ctx must clear the
    prior Procrustes fair floor — that is the non-gold-k public compose path.
    all_sup / walks must also peer EmbMiddle (capacity under continuous ctx).
    """
    ces_all = float(metrics["all_sup"]["ces_e2e_ctx"]["acc_cos80"])
    ces_icl_sd = float(metrics["half_icl"]["ces_seq_delta_ctx"]["acc_cos80"])
    ces_icl_e2e = float(metrics["half_icl"]["ces_e2e_ctx"]["acc_cos80"])
    ces_icl = max(ces_icl_sd, ces_icl_e2e)
    ces_walks = metrics["walks_fair"].get("ces_held_cos")
    emb_acc = float(emb_all["acc_cos80"])
    cold_icl = float(metrics["half_icl"]["ces_zero_ctx"]["acc_cos80"])
    cold_ok = cold_icl <= 0.15  # must tank without context (honesty)

    all_sup_ok = ces_all >= max(0.85, emb_acc - 0.05)
    walks_ok = (
        ces_walks is not None
        and emb_walks is not None
        and float(ces_walks) >= max(0.80, float(emb_walks) - 0.05)
    )
    # Prior clean Procrustes half_icl floor; continuous CES must at least peer it
    icl_ok = ces_icl >= 0.55
    # Claim = onto public fair walks via continuous ctx — need ICL compose AND
    # supervised/walks peer (not gold-k only controlled emit).
    composes = bool(icl_ok and (all_sup_ok or walks_ok) and cold_ok)
    return {
        "verdict": "PASS" if composes else "FAIL",
        "composes_into_public_fair_walks": composes,
        "all_sup_ces_acc80": ces_all,
        "all_sup_emb_acc80": emb_acc,
        "all_sup_ok": all_sup_ok,
        "half_icl_ces_best_acc80": ces_icl,
        "half_icl_ces_seq_delta_acc80": ces_icl_sd,
        "half_icl_ces_e2e_acc80": ces_icl_e2e,
        "half_icl_ok": icl_ok,
        "walks_ces_held_cos": None if ces_walks is None else float(ces_walks),
        "walks_emb_held_cos": None if emb_walks is None else float(emb_walks),
        "walks_ok": walks_ok,
        "cold_zero_ctx_icl_acc80": cold_icl,
        "cold_honesty_ok": cold_ok,
        "uses_gold_k": False,
        "reading": (
            "Continuous e2e/seq-Delta conditioning replaces discrete gold-k; "
            "PASS requires fair-walk composition + cold honesty."
            if composes
            else "Continuous conditioning did not put CES onto public fair walks."
        ),
    }


# ---------------------------------------------------------------------------
# Seed runners
# ---------------------------------------------------------------------------


def run_lever1_seed(args, seed: int, tok, x, y, wid, held_w) -> dict:
    k = args.k_icl
    n_eps = args.n_icl_eps
    ep = build_episodes(x, y, wid, held_w, k, n_eps, np.random.default_rng(seed + 50))
    sx, sy, qx, qy = ep

    methods = {
        "procrustes": eval_procrustes_episodes(sx, sy, qx),
        "ridge": predict_closedform(qx, sx, sy, method="ridge", ridge=RIDGE_LAMBDA),
        "delta_lms_4pass": delta_lms_predict(sx, sy, qx, n_passes=4),
        "delta_lms_1pass": delta_lms_predict(sx, sy, qx, n_passes=1),
        "whitened_lms_1pass": whitened_lms_one_pass(sx, sy, qx),
        "sm_rls_1pass": sherman_morrison_rls_one_pass(sx, sy, qx),
    }
    scored = {name: score(tok, pred, qy) for name, pred in methods.items()}

    # negatives on best online
    best_online = max(
        ("sm_rls_1pass", "whitened_lms_1pass"),
        key=lambda n: scored[n]["acc_cos80"],
    )
    ep_noise = build_episodes(
        x, y, wid, held_w, k, n_eps, np.random.default_rng(seed + 51), corrupt="noise"
    )
    ep_wrong = build_episodes(
        x, y, wid, held_w, k, n_eps, np.random.default_rng(seed + 52), corrupt="wrong_walk"
    )
    if best_online == "sm_rls_1pass":
        pn = sherman_morrison_rls_one_pass(*ep_noise[:3])
        pw = sherman_morrison_rls_one_pass(*ep_wrong[:3])
    else:
        pn = whitened_lms_one_pass(*ep_noise[:3])
        pw = whitened_lms_one_pass(*ep_wrong[:3])
    scored["best_online_noise"] = score(tok, pn, ep_noise[3])
    scored["best_online_wrong_walk"] = score(tok, pw, ep_wrong[3])
    scored["best_online_who"] = best_online  # type: ignore[assignment]
    return scored


def _same_walk_demo_ctx(
    x: np.ndarray,
    y: np.ndarray,
    wid: np.ndarray,
    idxs: np.ndarray,
    *,
    k: int,
    rng: np.random.Generator,
    mode: str,
) -> np.ndarray:
    """
    Build continuous ctx for each index from K other same-walk pairs
    (e2e unlabeled-window / seq-Delta operator spirit — no discrete gold-k).
    """
    pools: dict[int, list[int]] = {}
    for i in range(len(x)):
        pools.setdefault(int(wid[i]), []).append(i)
    out = np.zeros((len(idxs), x.shape[-1]), dtype=np.float32)
    for j, ii in enumerate(idxs):
        w = int(wid[ii])
        pool = [p for p in pools.get(w, []) if p != int(ii)]
        if len(pool) < 2:
            out[j] = _normalize_rows(x[ii : ii + 1])[0]
            continue
        take = rng.choice(pool, size=min(k, len(pool)), replace=False)
        sx = x[take][None, :, :]
        sy = y[take][None, :, :]
        qx = x[ii : ii + 1]
        if mode == "e2e":
            out[j] = e2e_pooled_ctx(sx, sy, qx)[0]
        else:
            out[j] = seq_delta_operator_ctx(sx, sy, qx)[0]
    return out


def run_lever2_seed(args, seed: int, device, tok, x, y, wid, maps, train_w, held_w, tr, te_held) -> dict:
    """Train continuous-CES on fair budget; score all_sup / half_icl / walks proxy."""
    # --- all_sup: EmbMiddle baseline ---
    torch.manual_seed(seed + 17)
    emb = EmbMiddle(args.d).to(device)
    train_middle(emb, x[tr], y[tr], args.epochs, seed, device)
    emb_all = score(tok, eval_middle_pred(emb, x[te_held], device), y[te_held])

    # all_sup / walks: continuous state seed ctx=normalize(x) — no gold-k, no held-label
    # demo leak. e2e/seq-Delta operator conditioning is the half_icl load-bearing path.
    ctx_tr = make_sup_ctx_identity(x[tr])
    torch.manual_seed(seed + 31)
    ces_e2e = ContinuousContextES(args.d, hidden=args.hidden).to(device)
    train_ces_walk(
        ces_e2e, x[tr], y[tr], ctx_tr, args.epochs, seed + 31, device, tau=0.05
    )
    ctx_te = make_sup_ctx_identity(x[te_held])
    ces_e2e_all = score(tok, eval_ces_pred(ces_e2e, x[te_held], ctx_te, device), y[te_held])

    # Probe: train-walk demo operator ctx at train; at held test use zero demos
    # substituted by emb-pred operator image (no held y leak into ctx).
    k_ctx = min(16, args.k_icl)
    ctx_tr_sd = _same_walk_demo_ctx(
        x, y, wid, tr, k=k_ctx, rng=np.random.default_rng(seed + 13), mode="seq_delta"
    )
    with torch.no_grad():
        emb_te_pred = eval_middle_pred(emb, x[te_held], device)
    ctx_te_sd = _normalize_rows(emb_te_pred)
    torch.manual_seed(seed + 32)
    ces_sd = ContinuousContextES(args.d, hidden=args.hidden).to(device)
    train_ces_walk(
        ces_sd, x[tr], y[tr], ctx_tr_sd, args.epochs, seed + 32, device, tau=0.05
    )
    ces_sd_all = score(tok, eval_ces_pred(ces_sd, x[te_held], ctx_te_sd, device), y[te_held])

    # zero-ctx honesty on all_sup
    zero_te = make_sup_ctx_zero(x[te_held])
    ces_zero_all = score(tok, eval_ces_pred(ces_e2e, x[te_held], zero_te, device), y[te_held])

    # --- half_icl ---
    k = args.k_icl
    n_eps = args.n_icl_eps
    ep = build_episodes(x, y, wid, held_w, k, n_eps, np.random.default_rng(seed + 60))
    sx, sy, qx, qy = ep
    ctx_e2e = e2e_pooled_ctx(sx, sy, qx)
    ctx_sd = seq_delta_operator_ctx(sx, sy, qx)
    ctx_z = np.zeros_like(qx)

    # Dedicated ICL CES heads — one per continuous ctx source (no gold-k).
    # More episodes + epochs, tau=0: ICL must absorb walk operator from ctx.
    n_tr_eps = max(args.n_icl_train_eps, 256)
    icl_epochs = max(args.epochs, 24)
    ep_tr = build_episodes(
        x, y, wid, train_w, k, n_tr_eps, np.random.default_rng(seed + 61)
    )
    torch.manual_seed(seed + 33)
    ces_icl_e2e = ContinuousContextES(args.d, hidden=args.hidden).to(device)
    ces_icl_sd = ContinuousContextES(args.d, hidden=args.hidden).to(device)
    if ep_tr is not None:
        stx, sty, qtx, qty = ep_tr
        c_e2e = e2e_pooled_ctx(stx, sty, qtx)
        c_sd = seq_delta_operator_ctx(stx, sty, qtx)
        train_ces_walk(
            ces_icl_e2e, qtx, qty, c_e2e, icl_epochs, seed + 33, device, tau=0.0
        )
        train_ces_walk(
            ces_icl_sd, qtx, qty, c_sd, icl_epochs, seed + 34, device, tau=0.0
        )

    icl = {
        "procrustes": score(tok, eval_procrustes_episodes(sx, sy, qx), qy),
        "ridge": score(tok, predict_closedform(qx, sx, sy, method="ridge"), qy),
        "ces_e2e_ctx": score(tok, eval_ces_pred(ces_icl_e2e, qx, ctx_e2e, device), qy),
        "ces_seq_delta_ctx": score(tok, eval_ces_pred(ces_icl_sd, qx, ctx_sd, device), qy),
        "ces_zero_ctx": score(
            tok, eval_ces_pred(ces_icl_sd, qx, ctx_z, device), qy
        ),
    }

    # --- walks fair held cos (same te_held geom emb_cos as all_sup meter) ---
    walks = {
        "emb_held_cos": float(emb_all["emb_cos"]),
        "ces_held_cos": float(ces_e2e_all["emb_cos"]),
        "ces_seq_delta_held_cos": float(ces_sd_all["emb_cos"]),
        "ces_zero_held_cos": float(ces_zero_all["emb_cos"]),
        "note": "fair-budget held emb_cos; same split as all_sup (protocol-aligned proxy)",
    }

    return {
        "all_sup": {
            "emb_middle": emb_all,
            "ces_e2e_ctx": ces_e2e_all,
            "ces_seq_delta_ctx": ces_sd_all,
            "ces_zero_ctx": ces_zero_all,
        },
        "half_icl": icl,
        "walks_fair": walks,
        "mode_bits_banned": True,
        "gold_k_used": False,
    }


def mean_path(runs: list[dict], path: str):
    keys = path.split(".")
    vals = []
    for r in runs:
        cur: object = r
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return None
            cur = cur[k]
        if isinstance(cur, (int, float)):
            vals.append(float(cur))
        elif isinstance(cur, dict) and "acc_cos80" in cur:
            vals.append(float(cur["acc_cos80"]))
        else:
            return None
    return float(np.mean(vals)) if vals else None


def run_seed(args, seed: int, device) -> dict:
    print(f"seed {seed}", flush=True)
    tok, ameta = build_open_english_tokenizer(
        Path(args.words), args.n_vocab, args.n_cabinets, args.n_slots, args.d, seed
    )
    maps = ortho_maps(args.n_walks, args.d, seed + 7)
    all_w = set(range(args.n_walks))
    train_w = set(range(0, args.n_walks, 2))
    held_w = all_w - train_w

    x, y, wid, *_ = make_dataset(
        tok, maps, args.n_train + args.n_test, seed + 2, walk_allow=all_w
    )
    rng = np.random.default_rng(seed + 3)
    perm = rng.permutation(len(x))
    tr = perm[: args.n_train]
    te = perm[args.n_train : args.n_train + args.n_test]
    te_held = te[np.isin(wid[te], list(held_w))]

    lever1 = run_lever1_seed(args, seed, tok, x, y, wid, held_w)
    lever2 = run_lever2_seed(
        args, seed, device, tok, x, y, wid, maps, train_w, held_w, tr, te_held
    )
    return {
        "seed": seed,
        "assignment_rt": ameta["roundtrip_factorized"],
        "lever1_half_icl": lever1,
        "lever2": lever2,
    }


def aggregate(runs: list[dict]) -> dict:
    # lever 1 mean scores
    l1_keys = [
        "procrustes",
        "ridge",
        "delta_lms_4pass",
        "delta_lms_1pass",
        "whitened_lms_1pass",
        "sm_rls_1pass",
        "best_online_noise",
        "best_online_wrong_walk",
    ]
    l1_mean = {}
    for k in l1_keys:
        accs = [float(r["lever1_half_icl"][k]["acc_cos80"]) for r in runs]
        coss = [float(r["lever1_half_icl"][k]["emb_cos"]) for r in runs]
        l1_mean[k] = {
            "acc_cos80": float(np.mean(accs)),
            "emb_cos": float(np.mean(coss)),
        }
    l1_judge = judge_lever1(l1_mean)

    # lever 2
    def avg_score(path: tuple) -> dict:
        accs, coss = [], []
        for r in runs:
            cur: object = r
            for p in path:
                cur = cur[p]  # type: ignore[index]
            accs.append(float(cur["acc_cos80"]))  # type: ignore[index]
            coss.append(float(cur["emb_cos"]))  # type: ignore[index]
        return {"acc_cos80": float(np.mean(accs)), "emb_cos": float(np.mean(coss))}

    l2_mean = {
        "all_sup": {
            "emb_middle": avg_score(("lever2", "all_sup", "emb_middle")),
            "ces_e2e_ctx": avg_score(("lever2", "all_sup", "ces_e2e_ctx")),
            "ces_seq_delta_ctx": avg_score(("lever2", "all_sup", "ces_seq_delta_ctx")),
            "ces_zero_ctx": avg_score(("lever2", "all_sup", "ces_zero_ctx")),
        },
        "half_icl": {
            "procrustes": avg_score(("lever2", "half_icl", "procrustes")),
            "ridge": avg_score(("lever2", "half_icl", "ridge")),
            "ces_e2e_ctx": avg_score(("lever2", "half_icl", "ces_e2e_ctx")),
            "ces_seq_delta_ctx": avg_score(("lever2", "half_icl", "ces_seq_delta_ctx")),
            "ces_zero_ctx": avg_score(("lever2", "half_icl", "ces_zero_ctx")),
        },
        "walks_fair": {
            "ces_held_cos": float(
                np.mean([r["lever2"]["walks_fair"]["ces_held_cos"] for r in runs])
            ),
            "emb_held_cos": float(
                np.mean([r["lever2"]["walks_fair"]["emb_held_cos"] for r in runs])
            ),
            "ces_seq_delta_held_cos": float(
                np.mean([r["lever2"]["walks_fair"]["ces_seq_delta_held_cos"] for r in runs])
            ),
            "ces_zero_held_cos": float(
                np.mean([r["lever2"]["walks_fair"]["ces_zero_held_cos"] for r in runs])
            ),
        },
    }
    l2_judge = judge_lever2(
        l2_mean,
        l2_mean["all_sup"]["emb_middle"],
        l2_mean["walks_fair"]["emb_held_cos"],
    )

    overall = "PASS" if l1_judge["verdict"] == "PASS" and l2_judge["verdict"] == "PASS" else "FAIL"
    # Partial: report per-lever; overall PASS only if both
    return {
        "overall": overall,
        "lever1": {"mean": l1_mean, "judge": l1_judge},
        "lever2": {"mean": l2_mean, "judge": l2_judge},
        "anchors_imm49": {
            "ridge_half_icl": RIDGE_ANCHOR_ACC,
            "delta_lms_half_icl": DELTA_LMS_ANCHOR_ACC,
            "procrustes_half_icl": PROCRUSTES_ANCHOR_ACC,
        },
        "public_beat_claim": False,
        "is_general_model": False,
        "mode_bits_banned": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    bf = PUBLISHED["fair_tf"]["budget"]
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--n-vocab", type=int, default=bf["n_vocab"])
    ap.add_argument("--n-cabinets", type=int, default=bf["n_cabinets"])
    ap.add_argument("--n-slots", type=int, default=bf["n_slots"])
    ap.add_argument("--d", type=int, default=bf["d"])
    ap.add_argument("--n-walks", type=int, default=bf["n_walks"])
    ap.add_argument("--n-train", type=int, default=bf["n_train"])
    ap.add_argument("--n-test", type=int, default=bf["n_test"])
    ap.add_argument("--epochs", type=int, default=bf["epochs"])
    ap.add_argument("--k-icl", type=int, default=32)
    ap.add_argument("--n-icl-eps", type=int, default=64)
    ap.add_argument("--n-icl-train-eps", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--words", type=str, default=bf["words"])
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_rls_ces_walk_bridge.json"),
    )
    args = ap.parse_args()

    words = Path(args.words)
    if not words.exists():
        raise SystemExit(f"Missing wordlist {words}")
    w20 = Path("/tmp/words_20k.txt")
    repo20 = root / "python" / "data" / "words_20k.txt"
    if not w20.exists() and repo20.exists():
        w20.write_bytes(repo20.read_bytes())

    t0 = time.time()
    device = torch.device("cpu")
    runs = [run_seed(args, seed, device) for seed in range(args.n_seeds)]
    agg = aggregate(runs)
    payload = {
        "title": "RLS / CES walk-bridge two-lever gate (IMM-50)",
        "elapsed_sec": time.time() - t0,
        "args": vars(args),
        "runs": runs,
        "aggregate": agg,
        "cross_ref": {
            "public_best_method": "docs/public-best-method-benchmark-verdict.md",
            "contractive_es": "docs/contractive-es-emit-verdict.md",
            "sequence_delta": "docs/sequence-delta-dynamics-verdict.md",
            "composed_stack": "docs/composed-stack-pipe-verdict.md",
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps({"wrote": str(out), "aggregate": agg}, indent=2))
    print(
        f"Lever1={agg['lever1']['judge']['verdict']} "
        f"Lever2={agg['lever2']['judge']['verdict']} "
        f"overall={agg['overall']}  ({payload['elapsed_sec']:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
